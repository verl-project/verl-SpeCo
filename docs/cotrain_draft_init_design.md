> 当前范围：co-train 只加载已有草稿或显式随机初始化 GQA/MLA。结构 target、旧 target/mla 亲和和 target_init 仅用于独立训练。Mamba Block 已移除。

# Co-train 无草稿权重启动与 Attention 选型

基于当前仓库工作区，沿用[草稿 Attention 总体设计](../../draft_attention_adaptation_concise.md)。

已接入四种后端的共用原生建模接口、SFT 空路径放行，以及传统和 V1 在线入口的初始模型导出。在线初始化在恢复之后执行，导出后通过训练加载器逐参数核对，再回填运行时路径。多节点部署需要共享输出目录。设备端引擎加载、采样和热更新仍待实际环境验收。

## 1. 用户行为

开启联合训练时，用户只需准备目标模型，选择草稿算法及其结构参数。省略草稿权重时，系统按显式 GQA/MLA 结构随机初始化草稿模型。在线投机解码从首批请求起就使用这份初始权重，后续沿用现有训练和发布流程。随机初始化阶段接受率可能较低，启动成功不代表立即获得加速。

以下是对现有 DSpark 在线训练配置的局部覆盖。省略 `model_path` 与显式传入 `null` 等价。

```yaml
actor_rollout_ref:
  rollout:
    drafter:
      enable: true
      enable_drafter_training: true
      speculative_algorithm: DSPARK
      model_path: null
      training:
        dspark_draft_attn: gqa
        dspark_num_key_value_heads: 4
```

KV 头数须与实际草稿头数和部署并行度兼容。选择 MLA 时，移除上述 GQA 参数，将同一层的 training 配置换成以下内容，保留其余训练参数。

```yaml
dspark_draft_attn: mla
dspark_mla_preset: glm5
dspark_mla_q_lora_rank: 2048
dspark_mla_kv_lora_rank: 512
```

MLA 示例表达结构选择，在线运行还要求引擎能加载并更新该结构。SFT 使用 `rollout.drafter` 前缀，沿用同名 training 字段。这里的 attention 指草稿网络结构，与推理内核选择无关。

## 2. 现状与复用边界

| 位置（相对 verl-SpeCo/verl_speco） | 已有行为 | 设计改动 |
| --- | --- | --- |
| `backends/{dflash,dspark,dflash2,domino}_trainer_backend.py` | `build_model` 在无 config.json 时调用各自的 `_build_fallback_config` | 抽出可在 CPU 上独立调用的建模部分，保留各算法归一化、共享权重及冻结规则 |
| `backends/dflash_trainer_backend.py`、`models/dflash/draft_attention/selection.py` | `_resolve_draft_attention` 调用 `select_draft_attention`，处理算法前缀、旧参数、维度及窗口 | 独立训练与 co-train 共用这一条调用链，不新增 co-train 选型字段 |
| `trainer/draft_training_loop.py` | `_rewrite_standalone_block_runtime_config` 写出引擎配置并保留训练配置，独立训练可保存 training_only 产物 | 抽出模型导出逻辑，复用后端权重映射，跳过优化器、数据游标及续训标记 |
| `trainer/speco_ray_trainer.py`、`trainer/v1/speco_mixin.py` | 先解析续训，再配置引擎并创建 worker | 在两者之间调用同一个初始化函数 |
| `integration/{vllm,sglang}_runtime.py` | 引擎启动依赖可加载的模型目录，vLLM 还可能把 checkpoint_path 当输入 | 在进入适配器前提供有效路径，保留引擎原有校验 |
| `run_sft_co_train.py` | 将占位符转为空串后直接报错 | 支持的算法放行空路径，完成训练参数填充后再建模 |

## 3. 先确定权重来源

保留现有启用条件。仅对需要训练草稿模型的 co-train 生效。纯 rollout、collect_only、独立训练和关闭 drafter 的作业保持原行为。

1. 将缺省值、null、空白及示例中的 `/path/to/*` 视作未提供。兼容已有显式模型路径别名。保存根目录 `checkpoint_path` 只参与保存和既有续训解析，不能因目录存在就选作初始模型。
2. 先执行现有 resume 逻辑，包括 V1 联合清单和步数一致性检查。命中时直接使用恢复结果。需要恢复草稿状态却缺失或损坏时保留原有错误，禁止悄悄随机重建。显式关闭草稿恢复时按新初始化处理。
3. 若提供预训练模型，沿用原加载流程。非空路径解析失败、配置缺失或权重不全时明确报错，避免误入 backend 的 fallback。预训练和恢复路径均以保存的结构为准，冲突参数走既有告警，禁止按新 attention 重解释旧权重。
4. 只有确认为新初始化且无模型输入时才调用独立训练建模逻辑。输出日志记录来源、算法、最终 attention、关键维度、辅助层、种子与实际路径。

## 4. 在线 co-train 启动顺序

**由协调进程生成一次初始模型，训练端和 rollout 读取同一份产物。** 仅删除路径校验会让引擎在训练 worker 建模前失败。各进程分别随机建模也无法保证首轮采样与训练使用相同参数。

建议在 `trainer/drafter_initialization.py` 提供 `prepare_initial_drafter(config)`。在传统 `init_workers` 和 V1 `_setup` 的续训处理之后、首次调用 `configure_*_runtime_from_config` 之前执行。不要放进续训函数内部，该函数在关闭恢复或没有历史步数时会提前返回。

1. **解析结构。** 读取目标模型 HF 配置，复用对应 backend 的 fallback、normalize 和运行时校验。按独立训练规则解析辅助层、块大小、头数、RoPE、窗口及 MLA rank。显式选型优先，允许目标 MLA 配草稿 GQA，反向组合也先按草稿配置构造。无新旧选型参数时默认 GQA。
2. **检查能力。** 分开判断训练、引擎加载和在线更新能力。使用现有 `draft_attention_runtime.py` 与引擎适配器检查。能在建模前确认的不兼容组合直接报错，依赖实际权重的检查在导出后完成。错误包含算法、attention、引擎和缺失能力。不可静默切换到 GQA 或关闭投机解码。
3. **初始化一次。** 在隔离的随机数上下文使用训练种子，在 CPU 构造原生草稿模块。按原逻辑加载并冻结目标 embedding，处理算法要求的共享参数。避免启动完整独立训练任务或加载完整目标模型。训练专用的 target lm_head、损失、优化器和分布式包装留在 worker 侧。导出后释放临时模块。
4. **写出初始目录。** 使用作业共享输出目录下的 `drafter_init/<run_id>/`，先写同文件系统的临时目录，再原子重命名。复用独立训练的原生保存、`pretrained_export_weights`（适用时）及 runtime 配置转换。保留 `speco_training_config.json`、引擎 `config.json`、权重及导出状态。按现有加载器验证两端可读，核对 attention、层号、维度与权重键。若导出映射不能被训练端反向加载，则在同一次初始化中分存训练和引擎目录，分别传给对应消费者，禁止二次初始化。
5. **分发路径。** 通常将完整目录回填到运行时 `drafter.model_path`，再派生引擎配置和 worker 配置。双目录时主配置保留训练路径，仅在引擎适配器构造参数时替换模型路径。多机需确认所有节点可读，缺少共享存储时使用已有分发能力或在启动前明确报错。重试复用本次作业已完成且配置一致的产物。
6. **进入正常训练。** 初始目录不命名为 `draft_step_0`，不写入 latest 或联合恢复清单，不恢复优化器或调度器。首轮采样、训练和首次发布沿用当前版本协议。初始目录保留至作业结束，以支持引擎重启。

### SFT 路径

SFT 从训练前向采集特征，无需为此启动推理引擎。移除支持算法的空路径硬校验，复用训练 backend 的无权重分支，按现有分布式初始化机制同步初值。若各 rank 独立建模且未同步，需在分片前广播初始参数。仅在确实创建投机 rollout 时执行上述在线导出流程。示例脚本同步去掉必填路径检查，保留显式传参能力。

## 5. 支持范围与验收

首批以 DSpark、DFlash 的 GQA 在线闭环为验收基线。DFlash2、Domino 复用已有 GQA 建模，按各引擎现有能力开放。DSpark、DFlash 的 MLA 复用独立训练选型，在线必须通过加载与更新检查。当前 [MLA 更新记录](p22_mla_weight_updates.md) 不能证明设备端已可用。`training_only` 仅适用于无需部署的训练流程。EAGLE 系列和 DSV4 专用初始化沿用各自逻辑。

| 验证层次 | 用例与通过条件 |
| --- | --- |
| 配置单测 | 缺省、null、空串、占位符均走新建。错误路径报错。有效 checkpoint 覆盖冲突选型。纯推理不触发新建 |
| 独立训练对照 | 相同目标配置、种子和参数下比较两种入口的最终配置、参数形状及固定输入 logits。覆盖反向选型、MLA preset/rank 覆盖、非法头数和未知类型 |
| 启动顺序 | 传统与 V1 分别覆盖 fresh、resume、关闭恢复。断言首个 runtime 配置调用前产物已完整，只有一个写入者，恢复时新建次数为零 |
| 导出与故障 | 训练端重载后对齐可训练参数和 logits。模拟导出失败、目录不可见、引擎只支持加载不支持更新，均不得开始采样或污染续训目录 |
| SFT | 空路径运行至首次草稿参数更新，检查跨 rank 初值一致、保存及续训，无引擎依赖 |
| 真机在线 | 从空目录完成首次投机采样、草稿反向、发布、第二次采样、保存与重启。核对首轮参数一致，发布后引擎版本推进，恢复后结构与步数不变。按引擎和 attention 分别记录结果 |

实施顺序建议先抽取建模和导出函数，用独立训练回归锁定行为，再接入 SFT、传统及 V1 入口，最后验证设备端加载和热更新。无需改动独立训练的数据生产、调度和断点格式。

## 6. 本地验证记录

后续补充了真实三进程 CPU/Gloo 训练、发布和恢复闭环，并修复了全新 DDP 优化器恢复时缺失动量的问题，见 [CPU / Gloo 验证记录](cotrain_cpu_gloo_validation.md)。

CPU 环境采用 Python 3.11、PyTorch 2.12.0+cpu，使用本机上游 verl 源码。以下回归共 335 项通过、2 项跳过，修改文件的 Ruff 检查和 git diff 空白检查通过。

```bash
python -m pytest tests/unit/test_cotrain_drafter_initialization.py tests/unit/draft_attention tests/unit/test_p01_attention_training.py tests/v1/test_speco_v1_mixin.py tests/unit/test_speco_sft_ordering.py -q
```

新增用例实际构造四种 GQA 草稿模块，加载本地目标 embedding、保存并重载，覆盖固定种子、KV 头数、空路径、别名、导出失败清理和缺失恢复权重。构造测试替换了需要设备及推理引擎的能力探测。V1 顺序用例检查恢复、初始化、引擎配置和 worker 创建的先后关系。CPU 结果不能替代多机共享路径、设备端引擎加载和热更新验收。
