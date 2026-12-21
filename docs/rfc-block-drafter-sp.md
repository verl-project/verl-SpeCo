# SpeCo 训练块式草稿模型时，怎样让多张卡一起训练一个长序列

## 开发进度（2026-12-17）

本地分支 `drafter-cp-sp` 基于 `block-drafter-cp` 的 `61b5053`。前三步已实现并做了 CPU 测试。后文仍是设计说明，完整训练入口暂由 StandaloneRayTrainer 拦截。

1. Scheduler 已按 CP 组数规划 epoch，支持 Ulysses、按文档和窗口计费的 Split-KV LPT、组内 block 均分以及恢复身份。CP=1 沿用旧计划。
2. DSpark、DFlash、DFlash2 共用 prepare_cp_batches。CPU 整包读取、清洗、采样一次，再切 context、block 和对应监督行。
3. 每组只有组长创建预取池。组员通过 Linux memfd 接收分片，组长通过池结果取回本卡分片。in_order 控制派发前的就绪选择，各 rank 按派发顺序消费。

验证记录：Windows 相关调度、数据准备和隔离测试 58 项通过，另有 13 项预取相关测试通过。WSL 的 CP 分发与共享内存测试 31 项通过，双进程 Gloo 测试用 CPU clone 模拟锁页拷贝。完整训练依赖 verl 和 Ray，尚未做加速卡训练或性能测试。

下次从第四步继续，先接三个模型的 rank 侧输入、CP 进程组、全局位置、监督和 FSDP2 梯度归约，避免重复清洗和采样。随后实现 Ulysses、Split-KV attention。训练路径接通后再移除入口保护。父分支 PR 修改后需同步最新代码。

**首版采用组内只读一次、CPU 切分、同机分发的方案。** 每个 CP 组共用一个 CPU 预取进程池，多个 worker 可以同时准备不同的包。每个包只交给一个 worker，它沿用现有流程读取文件、做 packing、清洗数据，再统一采样 anchor，按各卡分工把结果切好。每个训练进程只把自己那一份传到设备上。

```text
一个 CP 组，共用一份样本列表
          ↓
组内空闲的 worker 接手这个包，读一次、拼一次、清洗一次
          ↓
选一次 anchor，计算每张卡负责的 context 和 block
          ↓
     在 CPU 内存中切分
    ┌─────┬─────┬─────┐
   卡 0  卡 1  卡 2  卡 3
```

这里的“一次”按每个包中每次出现的样本计算。包里有三份文件，就各读一遍。到了下一轮训练，同一份离线文件可以再次使用。读取重试另计。

如果只想了解训练过程，读第 1 到 5 节。第 6 节开始讲如何改代码、处理异常和验证结果。

## 1. 先看一个 batch 怎么分

假设有 8 张训练卡，每 4 张卡组成一个 CP 组。CP 是 context parallelism，意思是让多张卡分担同一个包里的计算。两组之间做数据并行，各训各的包，最后一起更新一次模型。

```text
本次 optimizer step
├── 包 A，最多 128K 个 context token → 卡 0、1、2、3
└── 包 B，最多 128K 个 context token → 卡 4、5、6、7
```

包 A 可以是一条 128K 的样本，也可以是三条长度分别为 64K、48K、16K 的样本。后一种情况下，在线 Producer 仍分别向 vLLM 发三条请求。离线 Producer 则找到三份已有的文件引用。训练时把它们排在一起，每条样本仍然只能看到自己的上下文。

包 A 装满时，每卡负责约 32K 行 context。假如整个包采了 256 个 anchor，每个 block 长 8，那么每卡负责 64 个 block，共 512 个 draft 位置。这里有两份互相独立的分工。

| 要分的东西 | 解决什么问题 | 怎么分 |
| --- | --- | --- |
| 原始上下文里的连续片段，叫 chunk | 谁读取哪些目标模型特征、计算哪些 K/V | Ulysses 连续均分，Split-KV 按预计计算量分 |
| 每个 anchor 生成的一组草稿位置，叫 block | 谁负责这个 block 的预测、标签和 loss | 按完整 block 均分，数量不整除时补无效 block |

**拿到某个 block 的卡，不需要同时拿到 anchor 所在的 chunk。** 下面用一条很短的样本把这件事算一遍。

## 2. 一个完整的包怎样切给四张卡

### 2.1 先选出四个 anchor

为了能手算，假设文件里有一条 64 个 token 的样本，位置从 0 到 63。每个 block 长 4。假设这次 DSpark 按原有监督规则选到了 12、28、44、59 四个 anchor。所有位置都从 0 开始计数，表里的范围包含两端。

以 anchor 12 为例。草稿模型输入一个已知 token 和三个 mask。它能看见原文第 0–11 行，还能看见自己 block 里的草稿位置。按当前 DSpark 的标签对齐规则，它预测第 13–16 个位置的 token。若要用目标模型的分布算 loss，就需要目标模型最后一层第 12–15 行的输出，因为第 12 行用来预测第 13 个 token。

文件里有两类用途不同的 hidden states。

- **辅助层特征**用来算 context 的 K/V。下面按 chunk 分配。
- **最后一层特征**用来给预测结果打分。下面按 block 分配。只用真实 token 算 CE 且没有其他依赖目标分布的损失时，可以省去这部分读取。

### 2.2 为什么前面的 chunk 更忙

把 64 行分成 8 个 chunk，每个 8 行。为方便演示，每卡只拿两块。先忽略滑动窗口。每个 anchor 都只能看它之前的原文，所以越靠前的行通常被看得越多。

| chunk | 原文行号 | anchor 12 看几行 | 28 | 44 | 59 | 合计 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| C0 | 0–7 | 8 | 8 | 8 | 8 | 32 |
| C1 | 8–15 | 4 | 8 | 8 | 8 | 28 |
| C2 | 16–23 | 0 | 8 | 8 | 8 | 24 |
| C3 | 24–31 | 0 | 4 | 8 | 8 | 20 |
| C4 | 32–39 | 0 | 0 | 8 | 8 | 16 |
| C5 | 40–47 | 0 | 0 | 4 | 8 | 12 |
| C6 | 48–55 | 0 | 0 | 0 | 8 | 8 |
| C7 | 56–63 | 0 | 0 | 0 | 3 | 3 |

例如 C1 里只有 8–11 在 anchor 12 之前，所以第一列是 4。每个 block 都有 4 个 query，表中合计再乘 4 就是有效的 query 与 context key 配对数。为了比较负载，可以先省去这个公因子。实际耗时还取决于内核能否跳过被遮住的部分。

如果按连续区间分，四张卡的工作量分别是 60、44、28、11。卡 3 早就算完了，仍得等卡 0。LPT 的做法是先排最重的 chunk，每次给当前最空且还有名额的卡。第一轮四张卡各拿一个，第二轮先把 C4 给负载最小的卡 3，再分 C5、C6、C7。

### 2.3 CPU 从完整的包中切出这四份数据

| 卡 | 分到的 chunk | 分到的辅助层行号 | 预计负载 | 负责的 anchor | 分到的最后一层行号 |
| --- | --- | --- | ---: | ---: | --- |
| 0 | C0、C7 | 0–7、56–63 | 35 | 12 | 12–15 |
| 1 | C1、C6 | 8–15、48–55 | 36 | 28 | 28–31 |
| 2 | C2、C5 | 16–23、40–47 | 36 | 44 | 44–47 |
| 3 | C3、C4 | 24–39 | 36 | 59 | 59–62 |

以卡 0 为例。CPU 从已经拼好的包里取出第 0–7 和 56–63 行的辅助层，再取出第 12–15 行的最后一层，放进卡 0 的那份数据里。卡 0 不用重新打开文件，也不用等卡 1 传来监督数据。

那么 anchor 12 还需要的 8–11 行上下文怎么办？Split-KV 在每一层都会把这组 query 发给所有卡。卡 0 用 0–7 算一部分，卡 1 用 8–11 算另一部分，最后把贡献合起来。卡 2 和卡 3 对这个 block 的原文贡献为零。第 5 节解释为什么不能直接把两份结果取平均。

### 2.4 一个包里有多篇文档，后面的 anchor 可能更轻

仍然用 64 行、每个 chunk 8 行、每个 block 4 个 query 的例子。这次把文档 A 放在 0–43，文档 B 放在 44–63。假设采到两个有效 anchor，暂不开滑动窗口。

| anchor 在包里的位置 | 所属文档起点 | 能看到的原文 | 原文行数 | query 与原文的配对数 |
| --- | ---: | --- | ---: | ---: |
| 36 | 0 | 0–35 | 36 | 144 |
| 46 | 44 | 44–45 | 2 | 8 |

位置 46 靠后，但它只看到 B 的开头两行。C5 覆盖 40–47，正好跨越两篇文档。对 anchor 36，40–43 已经超出它能看的范围。对 anchor 46，40–43 属于上一篇，也看不到。因此 C5 只有 44–45 两行贡献计算量。C4 覆盖 32–39，贡献 4 行。再往前的 C0 到 C3 各贡献 8 行。最终 C0 到 C7 的成本依次为 32、32、32、32、16、8、0、0。

预取 worker 拿到全包 anchor 后，调用 scheduler 中的纯函数算成本。参照[作者的区间求交实现](https://github.com/zxgx/verl/blob/300c431de72ef52c338ab738d13efea2d19f410e/verl/models/transformers/dflash/sp_patterns.py#L1069)，每个有效 anchor 都带上自己所属文档的包内起点。下面的区间右端不包含在内。

```python
left = doc_start if window is None else max(doc_start, anchor - window)
overlap = max(0, min(chunk_end, anchor) - max(chunk_start, left))
chunk_cost += overlap * block_size
```

只累计有效 block，排除文档间 padding。每个 chunk 加完所有 anchor 的贡献后再按成本排序做 LPT。即使下一篇文档开头的 chunk 比上一篇结尾更忙，也无需调整算法。分块可以跨文档，attention 仍按原文档边界隔离。开发测试用上表的成本向量对照单卡 mask 计数，正常训练不额外构建 mask 来验证成本。

### 2.5 LPT 代码放在哪里，由谁调用

**分配规则写在 scheduler 里，负责这个包的预取 worker 在本地调用。** 训练中有两次分配，分别发生在采样前和采样后。

| 要决定的事 | 规则写在哪里 | 谁在什么时候调用 |
| --- | --- | --- |
| 哪些样本组成一个包，这一步每个 CP 组拿哪个包 | 沿用 [epoch_batching.py](../verl_speco/data/epoch_batching.py) 的装箱逻辑和 [scheduler/epoch_pipeline.py](../verl_speco/trainer/scheduler/epoch_pipeline.py) 的就绪选择、组分配逻辑 | Ray Driver 根据已准备好的长度和就绪情况派发任务，此时还没有 anchor |
| 一个包里的哪些 chunk 和 block 分给哪张卡 | 新增 `verl_speco/trainer/scheduler/context_parallel.py` | 组内接到任务的预取 worker 完成 packing、清洗和 anchor 采样后调用一次 |

新模块只放几个纯函数，不需要新增 Scheduler 类。输入是位置、长度和组大小，输出是每个组内 rank 负责的范围或编号。函数不读文件、不搬 hidden，也不保存跨 batch 的状态。

- `plan_block_ranges` 把补齐后的完整 draft block 均分给各个 rank，两种方法共用。
- `plan_ulysses_chunks` 按补齐后的 context 长度和 CP 大小返回连续区间。
- `estimate_chunk_costs` 用第 2.4 节的公式，根据 chunk 范围、anchor、文档起点、keep、block 大小和各层窗口计算每个 chunk 的成本。
- `plan_split_kv_chunks` 根据成本做第 2.2 节的 LPT 分配，返回每个 rank 的 chunk 编号。例如第 2.3 节里卡 0 拿到的是 C0 和 C7。

执行端在 [standalone_batch_prepare.py](../verl_speco/trainer/standalone_batch_prepare.py) 里按返回的编号切出辅助层、监督行和对应位置，再由 [reference_batch_prefetch.py](../verl_speco/trainer/reference_batch_prefetch.py) 分发。整个组共用这次计算结果。worker 直接导入函数调用，省去把 anchor 发回 Ray Driver 再等它下发分配表的一次往返。

## 3. 为什么 SpeCo 能省下一次通信

作者的 [DFlash 训练入口](https://github.com/zxgx/verl/blob/300c431de72ef52c338ab738d13efea2d19f410e/verl/models/transformers/dflash/online.py#L1726) 接收的是已经按序列切好的张量。作者的 [独立性能脚本](https://github.com/zxgx/verl/blob/300c431de72ef52c338ab738d13efea2d19f410e/examples/rl_spec/profiling/bench_draft_sp.py#L196) 用随机张量模拟这种输入，并没有在这段测试中运行目标模型。对他们来说，做 LPT 时数据已经在卡上了。

沿用上面的例子，假设卡 0 原先持有 C0、C1。做完 LPT，它要把 C1 送给卡 1，再从卡 3 收到 C7。各卡同时交换这些特征，就形成一次 All-to-All。

SpeCo 在 CPU 上还保留着完整的包。此时已经知道卡 0 最终要 C0 和 C7，就直接把这两块放到卡 0 的输出缓冲区。这样可以省掉把 context 先连续分给各卡、再用一次 All-to-All 重新排列的步骤。监督所需的最后一层也从完整包中一起取出。

这仍然有 CPU 拷贝、进程间传输和从主机到设备的开销。Ulysses 每层交换头和序列、Split-KV 每层收集 query 和合并结果、FSDP2 同步参数和梯度的通信都照常进行。

## 4. 从准备数据到开始训练，谁来做每一步

### 第一步，Producer 照旧发布样本

保留现有 prepare 目录、单样本截断和过滤规则。在线 Producer 对每条样本请求一次目标服务，离线 Producer 找到已有文件。两者都发布引用。无需在 prepare 时固定 anchor，也不用生成每张卡各自的数据文件。

### 第二步，scheduler 给每组派一个包

开启 in_order 就按原计划顺序选包，关闭时在同一 epoch 内先选已经就绪的完整包。scheduler 从组内选一个管理预取池的 rank，下面称为组长。首版取组内编号为 0 的 rank。组长启动并管理组内唯一的预取池，组长的训练卡和其他卡一样只训练自己的分片。

例如一台机器上有 8 张卡，CP 大小为 4。卡 0 的预取池准备包 A，服务卡 0–3。卡 4 的预取池准备包 B，服务卡 4–7。两组可同时工作。executor 把完整文件清单只发给各组组长，组员收到计划编号、组长编号和自己的分片编号。其他卡没有文件清单，依然要等待分片，不能被原有逻辑当成无数据的空卡。

### 第三步，每个 CP 组共用几个 worker

沿用 `training.transfer_queue` 下的两个参数。CP 大小为 1 时，一个组就是一个 rank，原来的配置和执行方式保持不变。

| 配置 | 开启 CP 后的含义 |
| --- | --- |
| `consumer_batch_workers` | 每组最多启动多少个负责读取、packing、采样和切分的 CPU 进程 |
| `consumer_prefetch_batches` | 每组最多提前准备多少个包。正在读、正在分发、已就绪但尚未取走的包都占名额。一个包切成四份仍只算一个 |

例如 8 张卡、CP=4、workers=2、prefetch_batches=4，整机两个池，共 4 个整包 worker。每组可同时准备两个包，另有名额容纳排队或已就绪的包。一个 worker 服务整个组，worker 数不需要和卡数相同。

```text
卡 0–3 共用同一个池
  worker 0 → 准备第 10 步的包 A → A0 给卡 0，A1 给卡 1，A2 给卡 2，A3 给卡 3
  worker 1 → 准备第 11 步的包 B → B0 给卡 0，B1 给卡 1，B2 给卡 2，B3 给卡 3
```

空闲 worker 接下一个已派发的包。增加 worker 可以让多个包同时准备，不能缩短单个包内一条长样本的读取时间。进程池大小取配置的 worker 数和主机内存限制后的有效预取深度两者中的较小值。深度为 1 时，配置 4 个 worker 也只启动 1 个。若显式关闭进程预取，沿用原有配置许可范围，由组长在本进程处理并分发，其他 rank 不另起整包读取任务。

#### 每个 worker 如何准备自己接到的包

1. 复用已有文件读取、重试、右截断、窗口选择、文档对齐和 packing。多条样本保持计划中的顺序。即使包里只有一条 128K 样本，也只由接单的 worker 读一次。整包指裁剪后当前训练需要的内容，不要求加载文件中已被裁掉的行。
2. 将 [训练前清洗](../verl_speco/trainer/base_trainer.py#L5411) 中影响采样的规则抽成 CPU 和原路径共用的张量函数。处理 NaN、Inf、超限行和关联标签，保留原始文档编号和位置。需要在模型内做的 verifier norm 和后续监督检查留在原位置。已清洗过的分片不能再按局部相邻行做一次清洗，否则会把 C0 和 C7 当成相邻原文。
3. 用清洗后的全包 loss mask 调用原 backend 的候选筛选和采样逻辑。先排除跨文档和标签不全的位置，保留 next-token 对齐及按文档加权规则。整组只采样一次。建议用训练 seed、epoch、稳定的 local_batch 编号派生 CPU 随机种子，避免预取先后改变结果。CPU 和设备随机数未必一致，验证时固定同一张 anchor 表。
4. 负责这个包的 worker 调用 scheduler 中的纯函数算出分工，executor 照表切张量。这样不用把整包传回 Ray Driver。预取进程可以在训练第一个包时准备第二个包，前提是还有足够的主机内存。

#### 每项检查只在需要它的地方做一次

**worker 切好分片后，rank 直接使用。** 切片、重排、共享内存映射和同类型设备拷贝都不会改变数值。沿途不再扫描 hidden，不重新筛选 anchor，也不为验证分片而拼回完整包。

| 处理位置 | 在这里做什么 | 后续省掉什么 |
| --- | --- | --- |
| worker 读文件、写入训练缓冲区 | 沿用 epoch 的文件对齐和异常恢复规则。结合选行、类型转换和写入，生成辅助层坏行标记并按阈值裁剪。用同一份标记更新掩码 | 不在 packing 完成后再扫一遍整包。分片送到设备后跳过已做过的辅助层清洗 |
| worker 采样 | 按清洗后的监督掩码和文档边界选出互不重复的有效 anchor，生成 keep 和分工 | 内部生成的 CP 分片不再调用 [预选 anchor 校验](../verl_speco/backends/dspark_trainer_backend.py#L388) 重查边界、监督和唯一性。其他来源沿用原入口 |
| DSpark 算监督 | 原始最后一层只在选中行经过 verifier norm 后处理归一化产生的异常，并更新 eval_mask | 分布损失直接复用有效位，不再对只做了 reshape 和索引的 active_target_hidden 调用 isfinite |

当前有两处重叠，开发 CP 时一起处理。

- [CPU 读入检查](../verl_speco/trainer/target_feature_replay.py#L426) 会检查原始数据，[设备清洗](../verl_speco/trainer/base_trainer.py#L8122) 又检查了其中的辅助层。实现时区分原文件的 NaN/Inf 和有限但超阈值的行。前者沿用[样本重试](../verl_speco/trainer/standalone_batch_prepare.py#L1171)，后者按行裁剪和屏蔽。若[类型转换](../verl_speco/trainer/standalone_batch_prepare.py#L1020) 可能溢出，在转换时处理新异常。普通 max_steps 路径没有相同的 epoch 检查，保持原行为。
- [归一化后的清洗](../verl_speco/backends/dspark_trainer_backend.py#L1170) 已经处理过目标行，可以省去[分布损失里的重复检查](../verl_speco/backends/dspark_trainer_backend.py#L1470)。新算出的 loss 仍可能产生异常，保留原有处理。

### 第四步，在 CPU 内存里切分

- **原文**。Ulysses 按原顺序连续均分。Split-KV 用第 2 节的 LPT，按作者默认每卡最多 8 个 chunk，从 8 向下找能整除每卡补齐长度的最大值。只统计同一文档的可见行，开启滑动窗口时计入窗口限制。混合窗口按层数加权。成本相同时按块号和卡号确定顺序。
- **草稿 block**。按完整 block 均分。10 个 block 分给四张卡时补到 12 个槽，每卡 3 个，补出的两个不计 loss。不能因为 context 切开了就截断 block。
- **监督数据**。由全局标签下标推导所需的最后一层行号，按本卡 block 顺序从整包取出。保留原先的有效位和标签对齐。只传需要的行，不把整包最后一层复制给每张卡。
- **小张量**。每卡拿到同一份全局 anchor 表、文档边界和必要的 token、掩码，以及自己每一行对应的原文位置。只在组内复制这些小数据。每个分片写入独立紧凑的 CPU 缓冲区，避免小切片一直引用整包底层内存。

### 第五步，通过同机共享内存分发

**每个 rank 只收分片句柄和少量元数据。** worker 把结果直接写入同机共享的 CPU 张量，沿用 PyTorch 张量共享方式。独立 Ray 进程之间用本地 Unix socket 传递共享内存文件描述符。收端按描述映射张量，随后走原有锁页和设备预取。只核对任务归属和映射所需的长度、偏移等元数据。

现有节点模式的 [encode_local_frame](../verl_speco/trainer/reference_shared_frame.py#L81) 会将张量序列化为 bytes 并计算 SHA256，[接收端](../verl_speco/trainer/reference_shared_frame.py#L178) 又逐段读完数据核对摘要。CP 分发跳过这套编解码，收发两端都不做整包或分片 SHA256，也不换成另一种全量校验。可复用本地套接字、超时和进程退出处理。旧节点模式保持原样。

[现有节点预取](../verl_speco/trainer/reference_batch_prefetch.py#L164) 只支持一个 worker、一个预取包。CP 按组管理进程池，复用现有任务顺序和回执，不增加切分后的验证步骤或额外的全组同步。

1. executor 将 scheduler 已经派发的每个组任务投递一次。组长只维护任务和状态，整包保留在接单的 worker 内。worker 直接把各 rank 的紧凑分片写入各自的共享内存，向各 rank 发送句柄和少量描述信息。组长自己的训练进程也只取本卡分片。其他 rank 沿用接收、锁页和设备预取，不再启动整包 worker 池。
2. 按本次派发的 token、plan_id、组号、目标 rank 区分分片，按任务记录实际 worker，避免不同 worker 的结果混在一起。接收端允许先接到后续计划的分片，按计划号暂存。接收和训练取用分开，避免所有 worker 都卡在等待发送后续包，导致前一个包迟迟不能完成。
3. 即使 B 先完成，四张卡也必须先训练 A 再训练 B。in_order=false 允许 scheduler 在派发前按就绪情况选包。派发后所有 rank 遵守同一训练顺序，不能各自挑最先到的分片。
4. 所有 rank 都取走相应分片后归还该包的预取名额。共享内存按实际引用单独回收。worker 意外退出时标记受影响的计划失败，通知组内等待者，清理未交付分片，不能让进程池悄悄补一个进程后永久等待旧任务。

首版要求同一 CP 组内的 rank 位于同一台 Linux 主机，且能够共享本地通信资源。可以多机训练，每台机器上安排完整的 CP 组。启动时用实际节点信息确认分组，不能只看全局 rank 是否连续。跨节点的单个 CP 组需要另外设计网络分发，不能直接使用这个共享内存通道。

### 第六步，分清什么时候可以释放什么

| 资源 | 释放时机 |
| --- | --- |
| 单个 worker 的完整 CPU 包 | 所有分片已独立存放，最后一个分片也不再引用整包 |
| 分片共享内存 | 发送方完成句柄交接后关闭自己的句柄，接收方完成独立拷贝才释放映射。若异步传输还在读这块内存，要等传输完成 |
| 在线文件 | 沿用现有 Driver 回执流程。8 卡分两组仍需 8 份有效回执，按唯一 key 释放一次。组长禁止提前删除，离线文件继续保留 |
| 已消费记录 | optimizer 更新成功后才提交。预取完成或文件已释放都不能代替训练提交 |

worker 读失败时沿用原有重试和不可用样本处理，全组共享同一个结果。若组长或组员中途退出，等待方收到失败或超时后退出本次计划，回收缓冲区并让训练进程统一处理错误。不能让部分 rank 先进入 attention 通信。恢复时重新准备未提交的包。

### 主机内存要按峰值算

128K 行、每层宽度 2048、5 层辅助特征加 1 层最后特征、BF16，单份完整 hidden 约 3 GiB。四个 rank 分别准备会产生约 12 GiB 的整包数据。组内只准备一次，完整输入约 3 GiB，切出的辅助层合计约 2.5 GiB，另外还有监督行、清洗临时张量、共享内存和锁页缓冲。

因此 3 GiB 只是输入大小。组内所有活跃 worker 的整包和临时内存要累加，再加上排队分片和各卡锁页缓冲。例如两个 worker 同时各准备一个这样的包，仅完整输入就约 6 GiB。沿用预取字节上限，提交任务前预留整包和分发空间，容量不足时减少同时准备的包数。建议先从每组预取 1 个包开始，测过峰值后再提高深度。不能在主机内存不足时悄悄退回每卡各读一遍。

## 5. 数据读完以后，两种 attention 怎样算

### Ulysses 让每张卡负责一部分头

继续用 4 张卡、64 行原文、4 个 block 的例子。假设有 8 个查询头。开始时每卡有 16 行原文、4 个草稿位置和全部 8 个头。通过 All-to-All，每卡变成持有 64 行原文、16 个草稿位置和 2 个查询头。这样每卡负责的头都能直接看到全部可见位置。算完再交换回来，每卡继续处理原来那一个 block。

实现时单独交换 Q、原文 K/V、草稿 K/V，再把全部原文放在全部草稿前面。若先拼起来再交换，原文和草稿会按卡交错，mask 会指向错误位置。查询头数必须能被组大小整除。若 KV 头不能均分，且查询头数是 KV 头数的整数倍，可按作者实现复制 KV 头再分，代价是多传数据。

### Split-KV 让每张卡负责一部分原文

仍用表里的分工。每张卡保留自己的 K/V，收集所有 block 的 Q，各自计算这些 Q 对本地 K/V 的结果。最后把结果合并并交回负责这个 block 的卡。

为什么要加权？假设一个 query 只看两段原文。第一段的 attention 权重在归一化前加起来是 9，局部结果是 10。第二段权重加起来是 1，局部结果是 20。正确结果是 (9×10 + 1×20) / 10 = 11。直接平均会得到 15。LSE 就是记录这份权重总和的对数，让各卡能稳定地算出自己的占比。

实现时对每个 query 的每个头单独算占比，再拼头、做输出投影和 reduce-scatter。每张卡拿回自己的 block，继续跑后面的 MLP 和 loss。Split-KV 用 LPT 能否提速还取决于 attention 内核能否跳过不可见区域。

### 两种方法都要保持的位置规则

- 原文只允许看同一篇文档、anchor 之前、滑动窗口以内的位置。草稿部分只能看同一个 block 的草稿 key。
- 卡 0 把 0–7、56–63 拼在一起后，本地第 8 行对应原文 56。判断可见性要查原来的行号。RoPE 也使用原训练逻辑给这一行的位置，不能按本地行号重新编号。
- 不可见的局部行贡献为零。无效 block 按原规则保留安全的自注意位置，排除损失。即使一张卡没有有效标签，也要参与同一轮通信和反向传播。

## 6. 配置和代码改动

建议在 `actor_rollout_ref.rollout.drafter.training` 增加两个字段，默认 `context_parallel_size=1`、`context_parallel_method=ulysses`。下面示例让四张训练卡一起处理一个包。

```yaml
num_epochs: 2
max_packed_tokens: 131072
context_parallel_size: 4       # 默认 1
context_parallel_method: split_kv  # 也可选 ulysses
strategy: fsdp2
```

记训练卡数为 W，每组卡数为 P，每步取包数为 W/P。P 必须是 W 的正整数因子。组号为 rank // P，组内编号为 rank % P。服务卡不算训练卡，vLLM 的 TP 大小独立设置。两张卡起服务、两张卡训练时，设 P=2 即可让两张训练卡合训一个包。

`max_packed_tokens` 约束每组的原文预算。草稿位置、补齐和通信缓冲另占显存。若原来 8 张卡每卡 32K，改成 4 卡一组后每组 128K，可维持每步约 256K 的原文预算。实际样本数和每轮步数仍可能改变。Producer 的单请求长度限制继续生效。

首版同时接入 DSpark、DFlash 和 DFlash2，覆盖 standalone Ray 的 num_epochs + max_packed_tokens、FSDP2、在线文件引用和离线 saved_hidden。DFlash2 沿用 DFlash 的采样和标签位置，worker 只切辅助层。训练侧同时验证 DFlash2 的 selector 损失归一化和卷积边界。三个模型都要覆盖 Ulysses 和 Split-KV。P=1 保留原有训练行为和 checkpoint 身份。按条数的 max_steps、cotrain、DSV4 的 MoE 和 EAGLE3 各自需要额外适配，暂时只在 P>1 且组合未支持时提示。

| 改动处 | 具体要改什么 |
| --- | --- |
| [epoch_pipeline.py](../verl_speco/trainer/scheduler/epoch_pipeline.py) | configure_epoch_pipeline 把 num_replicas 设为 W/P。Producer 和 Driver 用同一 recipe。沿用 select_ready、尾部策略、步数计算和队列额度。增加组长选择和组映射 |
| 新增 `trainer/scheduler/context_parallel.py` | 按第 2.5 节提供组内 block 均分、Ulysses 连续切分、Split-KV 成本估算和 LPT 分配函数，供预取 worker 本地调用 |
| [standalone_ray_runtime.py](../verl_speco/standalone_ray_runtime.py) 与 [reference_sample_source.py](../verl_speco/trainer/reference_sample_source.py) | submit_training_command 给组长下发引用，给组员下发接收计划。更新 rank_local_batch、空槽判断、清理逻辑和预取入口。按全局唯一 key 记账，关闭单卡提前清理 |
| [standalone_batch_prepare.py](../verl_speco/trainer/standalone_batch_prepare.py) | 组内 worker 复用 _stream_plan、_pack 和 _read_reference_chunk 准备完整 CPU 包，清洗和采样后按计划切分。设备侧只接收本卡分片 |
| [DSpark backend](../verl_speco/backends/dspark_trainer_backend.py) 与 [target_hidden.py](../verl_speco/backends/target_hidden.py) | 复用 _sample_anchor_positions 的候选规则、_build_label_tensors 及 label_indices−1 对齐。内部 CP 分片直接使用 worker 选好的 anchor 和 keep，最后一层使用 CPU 已经对齐好的局部张量，避免再次按全局下标取值。Markov 使用的前一 token 随本地 block 保留 |
| [draft_training_loop.py](../verl_speco/trainer/draft_training_loop.py) 与 [base_trainer.py](../verl_speco/trainer/base_trainer.py) | 现有 (1,W) 的 FSDP2 mesh 不能代表实际 CP 分组。保留参数分片配置，按相同顺序创建 P 卡子组。维持梯度同步覆盖 W 卡，避免旧通用 SP 再切一次输入 |
| [DFlash backend](../verl_speco/backends/dflash_trainer_backend.py) 与 [DFlashAttention](../verl_speco/models/dflash/modeling_dflash.py) | DSpark 继承这套骨干。沿 _forward_anchor_blocks、draft model、decoder 传递一份布局，含原文坐标、全局 block 表和本地范围。复用投影、norm、RoPE、残差和 MLP。只在 attention 内选择两种通信方式 |

沿用现有 scheduler、executor、预取 worker 和训练循环。CPU worker 不调用设备通信。训练进程沿用现有就绪等待，按计划顺序做 attention 和梯度同步。激活重算沿用已确认的布局，不能重复采样或读文件。

## 7. 如何确认训练目标没有变

比较时固定包和 anchor。例如 8 卡、每组 4 卡，就和 2 卡各自完整训练一个相同的包比较。若拿 8 卡各训一包当参照，样本已经不同。

### 不要直接平均每张卡的 loss

假设同一包里，卡 0 有 9 个有效预测，平均损失为 1，卡 1 只有 1 个有效预测，平均损失为 3。整个包的平均损失是 1.2，直接平均两张卡会得到 2。DSpark 的 CE、L1、LK 和 confidence 还可能各有自己的权重和，所以要分项计算。

对包 g、分量 k、组内卡 p，记可微分子为 n[g,p,k]，权重和为 d[g,p,k]。在 CP 组内一次 SUM 归约 detached 的各项权重，得到 D[g,k]。令 C[g]=D[g,CE]。先按下面的方式得到各卡应贡献的损失，再交给现有 trainer。

```text
local_ploss_sum[g,p] = C[g] × Σ_k alpha[k] × n[g,p,k] / clamp(D[g,k], min=1e-6)
local_num_tokens[g,p] = d[g,p,CE]
global_loss = Σ_g,p local_ploss_sum[g,p] / clamp(Σ_g C[g], min=1e-6)
```

在分子仍带梯度的位置接入，不能从已 detach 的 diagnostics 重建。复用已有 preselected scale 思路时逐项核对是否已经乘过 CE 权重。DFlash 按自身 token sum/count 规则单独验证。若方法包含额外按文档归一化的权重，先从全局 block 表生成再切分。

`_reduce_loss_statistics` 覆盖 W 个训练 rank 一次，分母传本地份额。若 FSDP2 最终按 W 平均梯度，保留 base trainer 的 W 倍补偿，不再额外除 P。若使用分层复制和分片，先核对实际梯度同步覆盖同一 W，禁止仅在 D 维平均。检查 fc、Q/K/V/O、MLP、Markov、confidence 参数及裁剪前梯度范数。冻结的 teacher 不反传。

有的卡可能没有有效监督，仍须通过零权重的图参与相同的 attention、反向和 FSDP collective。全局分母为零时所有卡共同执行现有空批策略，不得单卡提前返回。accuracy、top-k、接受长度和位置指标分别归约分子及计数。按样本计数先在组内对文档有效位取 OR，再由一张卡计数。日志按组记录 context、有效 block 和 padding，按物理卡记录读入字节及耗时。


### Split-KV 的反向传播

1. 按作者 `_finish` 用 FP32 做稳定合并。M=MAX_p(detach(l_p))，全空时把 M 替为 0。w_p=exp(l_p−M)，无效项取 0。Z=SUM_p(w_p)，每头贡献为 O_p×w_p/Z，Z=0 时贡献取 0。只有 MAX 可脱离计算图。SUM 和 l_p 必须保留梯度。
2. 每头加权后才能展平。先用无 bias 的 o_proj 权重投影，再按 query 行做 SUM reduce-scatter，每卡恢复 T 行，最后加一次 bias。作者也提供先 reduce-scatter 再投影的路径。建议用后者作正确性对照，测量头宽、输出宽度和额外投影开销后选优化路径。
3. 反向中 reduce-scatter 对应 all-gather dY，分母 SUM 对应 SUM all-reduce，Q gather 对应 SUM reduce-scatter dQ。每卡本地得到 dK/dV。不能把 share 当常数，否则前向正确但 Q/K 梯度错误。先用同步可微算子，通过梯度对照后再引入 `sp_comm.py` 的 start/wait、查询分块流水和融合。每次 forward 独立保存通信句柄。


### 断点恢复

- 保持 prepared 文件和源数据身份独立于 CP。P>1 将 W、P、D、method、采样与布局版本纳入训练计划身份，复用原 `_epoch_pipeline` 和 `_standalone_training_plan` 校验。P=1 不给旧哈希追加默认字段。
- 只记录已提交的逻辑 occurrence。in_order=false 仍按完整 local batch 集合恢复，允许包间有空洞。重启清除未提交的 dispatch 和回执，重新发布未消费引用。乱序模式下未来各包的配对可能改变，不承诺逐步数值复现。
- 同配置恢复检查 epoch、epoch batch、optimizer step、LR、已消费集合及下一包采样。保留 epoch 和 step 保存命名。改变 P 或拓扑时首版拒绝直接续训，允许显式只加载模型权重重新规划。


## 8. 建议的开发和验证顺序

以下对照只在开发测试中运行。正常训练不拼回分片、不比对张量内容。测试覆盖原始 NaN/Inf、超阈值、转换溢出和归一化异常，并对比重试次数、监督掩码、anchor 和 loss。

1. **先验证调度。** 用 4 卡、每组 2 卡验证一次只取两个包，收到四份有效回执才清理。覆盖乱序、最后不足一组、重复回执、断点恢复以及 P=1 兼容。
2. **只验证读数。** 把第 2 节的表做成小样本，按位置拼回各卡读到的特征，与原来完整读取逐行比较。再测多文档、非连续 feature_positions、右截断、坏行清洗后采样、anchor 少于卡数。统计每组每包只 prepare 一次。用两个 worker 刻意让后一个包先完成，检查各卡的计划号和分片是否一致，检查非组长没有整包进程池。再测 worker 退出、组员迟到、退出、组长超时、同机多组以及共享内存回收。
3. **先接 Ulysses。** 固定输入和 anchor，比较一张卡与 2、4 张卡的 attention 输出、各项 loss、参数梯度及一步更新。覆盖 GQA 复制、混合滑动窗口、空监督卡。先离线，再在线。
4. **再接 Split-KV。** 先用连续分片验证跨卡合并，再换 CPU 上的 LPT 切分。两者应有相同训练结果。单测重点检查局部全空、Q/K/V 梯度、bias 和重算。先用小规模 FP32 做参照，再测 BF16。
5. **最后测速度。** 固定包、anchor、模型和精度。比较逐卡整包读取和组内只读一次的开销。记录 NAS 读取量、CPU 峰值、切分和分发耗时、loader_batch_prepare_time、batch_ready_wait_time、train_time、峰值显存及每秒有效监督 token。

### CUDA 和昇腾的取舍

当前 SpeCo 在 CUDA 上使用 FlexAttention，其余设备走 dense mask + SDPA。作者的 `_flex_with_lse` 兼容 AuxRequest 与 return_lse 两种接口。接入前先以小张量验证 LSE 的单位、空行和反向传播。CUDA 再评估按 4096 行分桶减少编译，额外行只做内核补齐。

昇腾优先验证 HCCL 的 all-to-all、all-gather、reduce-scatter 和反向传播，先跑 Ulysses 小规模等价性。Split-KV 可用分块 matmul、稳定 logsumexp 和可微合并作小规模参考。长序列需能处理同文档前缀加同 block 的稀疏 kernel，并提供可反传的 LSE 或自定义 backward。若只提供不可微 softmax 统计量，须在 backward 依据全局归一化重算局部概率。禁止长序列静默退回完整 Q×S dense mask。论文 CUDA 性能不能直接外推到当前 NPU 环境。


## 9. 对照论文源码

[论文第 4 节](https://arxiv.org/html/2611.05926v1#S4) 指向 [zxgx/verl 的 rl_spec_release 分支](https://github.com/zxgx/verl/tree/300c431de72ef52c338ab738d13efea2d19f410e)。以下链接固定在本次核对的提交 `300c431d`。作者在 verl 的 DFlash 模型里实现算法。SpeCo 可以复用张量变换和通信算子，继续使用自己的训练入口和参数管理。

| 作者代码及调用点 | 移植到 SpeCo 的内容 |
| --- | --- |
| [online.py](https://github.com/zxgx/verl/blob/300c431de72ef52c338ab738d13efea2d19f410e/verl/models/transformers/dflash/online.py#L1597) 的 `dflash_train_forward`、`_sample_anchor_blocks`、[分片入口](https://github.com/zxgx/verl/blob/300c431de72ef52c338ab738d13efea2d19f410e/verl/models/transformers/dflash/online.py#L1715) | 参考全局采样、补齐、局部 owner 和全局 mask 的分工。保留 SpeCo 的监督规则、权重和失败占位 |
| [usp.py](https://github.com/zxgx/verl/blob/300c431de72ef52c338ab738d13efea2d19f410e/verl/models/transformers/dflash/usp.py#L54) 的 `usp_block_partition`、`DFlashUlyssesContext` 和 [dflash_model.py](https://github.com/zxgx/verl/blob/300c431de72ef52c338ab738d13efea2d19f410e/verl/models/transformers/dflash/dflash_model.py#L236) | 复用等长 block 切分、GQA 回退和五个独立的序列到头变换，接到 `DFlashAttention.forward` |
| [sp_patterns.py](https://github.com/zxgx/verl/blob/300c431de72ef52c338ab738d13efea2d19f410e/verl/models/transformers/dflash/sp_patterns.py#L647) 的 `DFlashSplitKVContext.attend`、`_finish`、`_kv_descriptors` | 复用投影后聚合 Q、局部 attention、跨卡 softmax 合并和输出分发，改用 SpeCo 的位置和文档信息 |
| [sp_comm.py](https://github.com/zxgx/verl/blob/300c431de72ef52c338ab738d13efea2d19f410e/verl/models/transformers/dflash/sp_comm.py) | 提取可反传的 gather、reduce-scatter、SUM all-reduce。首版不需要变长 all-to-all 来重排 context。剥离 ring 通信和外部运行时依赖 |
| [负载规划](https://github.com/zxgx/verl/blob/300c431de72ef52c338ab738d13efea2d19f410e/verl/models/transformers/dflash/sp_patterns.py#L978) 的 `rebalance_split_kv_context`、`_lpt_bundles`、`_place_for_locality` | 提取成本估算和分配逻辑。组内 worker 在 CPU 上按计划切分，省掉原版的设备间重排。原版 `split_kv` 默认 cost_lpt，`split_kv_nobal` 可作内部对照 |
| [mask_arith.py](https://github.com/zxgx/verl/blob/300c431de72ef52c338ab738d13efea2d19f410e/verl/models/transformers/dflash/mask_arith.py)、[merge_kernels.py](https://github.com/zxgx/verl/blob/300c431de72ef52c338ab738d13efea2d19f410e/verl/models/transformers/dflash/merge_kernels.py)、[flex_compile.py](https://github.com/zxgx/verl/blob/300c431de72ef52c338ab738d13efea2d19f410e/verl/models/transformers/dflash/flex_compile.py) | 优先实现正确的索引 mask 和 eager 加权，再评估算术构建稀疏 mask、融合和编译缓存 |
| [性能脚本](https://github.com/zxgx/verl/blob/300c431de72ef52c338ab738d13efea2d19f410e/examples/rl_spec/profiling/bench_draft_sp.py)、[Ulysses 测试](https://github.com/zxgx/verl/blob/300c431de72ef52c338ab738d13efea2d19f410e/tests/models/test_dflash_usp.py)、[并行模式测试](https://github.com/zxgx/verl/blob/300c431de72ef52c338ab738d13efea2d19f410e/tests/models/test_dflash_sp_patterns.py) | 参考算子等价性和计时方法，另补 SpeCo 文件读取、调度和 DSpark 梯度测试 |


作者的 `usp` 对应本文的 `ulysses`。复制源码时保留版权、许可证和出处。本方案依据代码审阅编写，尚未执行性能或数值实验。
