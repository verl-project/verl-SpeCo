# verl-SpeCo 草稿模型初始化与目标状态复用实施方案

实施进度：一次性权重继承及 AdamW 继承参数独立学习率已实现，默认关闭继承、倍率 1.0。原主训练脚本保持不变，按需追加 target_init 参数。配置与验证说明见 [使用文档](target_weight_initialization.md)。后文的独立学习率步骤已完成，GPU 与实际接受率实验、动态状态复用仍待实施。

基线为 `attention-affinity` 分支 3eb9f14 加当前工作区改动，包括 packed Mamba、standalone TQ 和 Mooncake。依据为用户补充的讨论、H-Spec（2609.24197v1，§3.3、附录 B）和 LinearSpec（2612.02985v1，§4、表 5、附录 B 和 F.3）。新增字段和模块均为设计建议，尚未实现。

## 0. 先补充 GDN 草稿主干的结构实验

LinearSpec 图 2、§4.1–4.2（PDF 第 3–4 页）的主干是 GDN → GDN → GDN → full attention，每层仍有相应的归一化、残差与 MLP。主干之后另有一个顺序 GDN 预测头。论文的收益同时涉及结构、权重继承、目标 GDN 状态与 KV 读取、入口投影和上下文查找，不能据此断言把现有草稿 attention 换成 GDN 就会得到相同收益。

建议先在当前 Qwen3-8B + DSpark 环境增加独立的 GDN 结构实验，再决定是否进入完整 LinearSpec。GDN 参数随机初始化，仍消费现有融合教师 hidden，保持 Markov 头与损失设置相同。Qwen3-8B 没有可直接继承的目标 GDN 层或状态，所以本轮由草稿自行编码历史。GDN 的固定大小状态和 delta rule 值得与当前 Mamba 历史编码直接对照。

| 组别 | 草稿 token mixing 模块 | 检验的问题 |
|---|---|---|
| S0 | 当前 GQA | 同期重跑基线 |
| S1 | 当前 mamba2_block | 与已有状态压缩实现比较 |
| S2 | 每层改为 GDN | GDN 独立承担上下文与块内建模的效果 |
| S3 | GDN 与 GQA 混合 | 保留精确历史检索能否改善接受率和长文本表现 |

先做 S0/S2，用相同层数、hidden size、MLP、训练 token 和种子，列出实际参数量。预算允许再补参数量近似匹配的版本。S3 在现有层数下保留一层 GQA，其余用 GDN；若当前草稿恰为四层，采用三 GDN 加一 GQA。若另做四层布局，增加同深度四层 GQA 对照。S1 自带块内局部 attention，须标明差异，不能把它视作纯 Mamba 对纯 GDN 的严格消融。MLA 可沿用现有实验脚本补为次要对照。

**GDN 数据语义。** 每层用该层可获得的历史表示计算 K/V、门控和卷积输入，按文档从零态扫描到 anchor 之前的确认前缀。若历史行与草稿块位置存在重叠，按实际 block_layout 只处理一次。每个 anchor 克隆前缀矩阵与卷积历史，在独立临时区依次处理 anchor 和 mask 槽，产生块表示。块内可用 chunk 算法并行计算，但所有槽的状态都必须与因果递推参考一致。预测头的真值标签只进入现有监督路径。

这种“先读历史、再在块内推进”的实现需要明确历史与草稿的投影/门控参数是否共享，并为 GDN-only 和混合组保持一致。若采用仅从历史态读取各个块查询、块内不更新状态的简化版，应另列消融，它与 LinearSpec 的 GDN 运算不同。不能沿用 Mamba 的加性状态更新来冒充 gated delta rule。

**代码接入。** 新增 `gdn_block.py` 并注册配置，扩展 DSpark 后端目前只识别 `mamba2_block` 的 block_layout 分支。混合组逐层构建 GDN/GQA，并为 GQA 提供正确的历史 mask。优先完成单卡参考实现、packed 文档隔离和多 anchor 梯度检查，再接 chunk kernel 与现有 DDP 训练。状态扫描先用 FP32，另测混合精度误差。避免为每个 anchor 保存整段状态，按需取样并评估重算成本。全历史 GDN 与窗口 GQA 的差别需在报告中注明，如做窗口 GDN 必须显式重算窗口状态。

先观察相同有效训练预算下每位置接受率和 free-running AL，并测训练时间、峰值显存。GDN 矩阵字节数为头数×key 维度×value 维度×元素字节数，另外计卷积状态和临时区，固定大小不代表一定更小。通过质量检查后再接推理 adapter，测包含草稿历史预填充与状态更新的端到端延迟。新结构需要对应推理实现，目前训练结果不能直接用原 GQA 推理路径部署。

本轮检验 GDN 草稿本身是否适合当前任务，不预设它会消除草稿预填充。独立 GDN 仍须编码历史并维护自己的状态。后续可再测 hidden 投影初态和 Qwen3.5 目标状态复用，并把顺序 GDN head 作为单独实验。

## 1. 独立验证一次性 Attention 权重继承

先在 Qwen3-4B + DFlash GQA 上做随机初始化与权重继承的配对实验，再在现有 Qwen3-8B + DSpark 训练环境复验。先保留 MLP 的现有初始化。首期成功即可单独交付，无须等待后续引擎改造。

| 机制 | 执行时点 | 首期范围 |
|---|---|---|
| 结构对齐 | 构造草稿模型时 | 两组沿用相同草稿结构，核验目标 GQA 配置；如需调整结构，两组一起调整并重跑基线 |
| 权重继承 | 无草稿 checkpoint 的冷启动 | 从目标 checkpoint 一次性复制兼容参数，此后独立训练 |
| 状态复用 | 对每个输入、每轮生成动态更新 | 保留现有教师 hidden 数据流，不新增目标 KV 或 GDN 传输。草稿 KV 仍存在 |

读取投影权重无须教师前向；获得某条样本的 KV 需要实际计算。H-Spec 的 Mamba 初态也要随前缀重新生成。首期保持模型前向、损失、Mooncake、TQ、导出权重格式及推理接口不变。

### 1.1 论文能支持什么结论

LinearSpec 表 5 在 75K prompts 设置下，继承组短文本服务平均提交长度（AL）为 4.14，随机组为 4.08。随机组相对继承组短、长文本速度分别低 1.5% 和 5.3%。表中相对 DFlash 的长文本总增益 28.8% 包含结构、缓存和预测头等变化，不能归给初始化。

附录 F.3 图 10（PDF 第 38 页）按 496 条提示汇总，继承组在 8 个检查点中的 7 个领先约 2%–4%，其中 3 个的 95% 置信区间排除零。每组仅一个种子，差距大致恒定，8K/16K 子集未见显著优势。两组都使用目标状态，比较的是第 28–31 层整体初始化。**单独复制 Attention 能否节省训练成本、提高最终 AL，均需本项目独立验证。**

### 1.2 冷启动接入点与参数映射

1. 在 [DFlash 后端](../verl_speco/backends/dflash_trainer_backend.py) 和 [DSpark 后端](../verl_speco/backends/dspark_trainer_backend.py) 各自的 `build_model()` 中，仅在新建模型分支、`load_embedding()` 前调用同一个初始化函数。DSpark 继承了后端类但重写了构建方法。两组继续加载并冻结目标 embedding、使用目标 LM head。基线的“随机”只指草稿骨干。
2. 在 [训练器](../verl_speco/trainer/base_trainer.py) 构建模型前解析恢复来源。优先级为完整恢复、已有草稿权重、显式冷启动继承、原始随机初始化。指定的恢复路径损坏时直接报错。恢复和已有草稿权重路径跳过复制并记录原因，避免重新覆盖训练结果。当前后端检测到草稿目录下的 config.json 就进入加载分支，不能把仅含配置的目录当作冷启动开关。
3. 建议在 `rollout.drafter.training.target_init` 下新增 `enabled=false`、`modules=[attention]`、`layer_map=top`、`lr_scale=1.0`。关闭时不增加骨干权重读取。目标 N 层、草稿 D 层时，草稿 i 取目标 N−D+i（从 0 开始）。36→5 对应 31–35，仅作示例。也支持长度 D 的显式升序列表，拒绝重复、越界或层类型不匹配。保持 `target_layer_ids` 不变，它控制教师特征抽取。
4. 新增 `verl_speco/backends/target_init.py`。首版按 safetensors 索引或单文件按需读取，预检后在 no_grad 下向已有参数 copy_，按目标草稿参数 dtype 转换。检查 hidden size、Q/KV 头数、head_dim、投影布局、bias、QK norm、RoPE 和每个键的形状。缺键或不支持的量化、融合布局、MLA、Mamba 均明确报错。记录来源版本、层映射、键名、复制参数量、dtype 和校验摘要，不把目标权重额外保存到草稿中。

| 模块组 | 目标层 j → 草稿层 i 的同名后缀 | 策略 |
|---|---|---|
| attention | `self_attn.{q_proj,k_proj,v_proj,o_proj,q_norm,k_norm}` | 第一轮复制，可训练。Q/K norm 计入此组 |
| layer_norm | `input_layernorm`、`post_attention_layernorm` | 第二轮单独加，排除融合层归一化与最终 norm |
| mlp | `mlp.{gate_proj,up_proj,down_proj}` | 可选，核对中间维度和激活函数后再做 |
| 草稿特有模块 | `fc`、`hidden_norm`、Markov 与置信度头等 | 沿用原初始化，同种子逐参数核对 |

**最值得补做的消融是分开看 Q/O 和 K/V。** [DFlashAttention.forward](../verl_speco/models/dflash/modeling_dflash.py) 的 Q 只接收草稿表示，K/V 同时处理融合上下文和草稿块。两路共享投影，输入分布与目标层不同。若全部复制表现下降，固定层映射，分别只复制 Q/O + q_norm、只复制 K/V + k_norm。记录两路投影输出 RMS、注意力分给前缀的概率质量和各层梯度范数，定位失配。首期允许 K/V 更新，LinearSpec 冻结 K/V 的依据是直接读取目标缓存。

### 1.3 实验与放行条件

| 组别 | 复制内容 | 学习率 | 用途 |
|---|---|---|---|
| A | 无 | 统一 | 原始基线 |
| B | attention | 统一 | 与 A 配对，首轮唯一变量 |
| C | B + layer_norm | 统一 | 与 B 比较层归一化 |
| D | C + mlp | 统一 | 与 C 比较 MLP，后置 |
| E | attention | 仅复制组 0.1× | 与 B 比较学习率 |
| F | 无 | 随机 attention 0.1× | 与 E 对比，排除低学习率本身的影响 |

先跑 A/B。固定数据顺序、教师版本、anchor、随机种子、优化器、有效训练 token 和验证长度。优先回放相同样本，在线运行需核对消费样本 ID。保存 step 0、100、500 和预算终点，正式比较建议至少 3 个配对种子。分别报告以下结果。

- **训练成本**。先用独立基线确定 AL 门槛，记录连续两次评估达标所需步数、有效 token 和 GPU 时，计入读权重的时间。未达标标记为未达到，禁止外推节省比例。
- **最终质量**。固定预算比较服务 AL 与逐位置条件接受率，按短文本、聊天、长文本拆分。在同一提示上做配对 bootstrap，另报每种子的差值。早期 loss 和教师强制命中率仅用于诊断。
- **上线收益**。同引擎、并发和提示集测输出 tokens/s 和 P95 TPOT。若仅更早达标，结论限定为训练节省。若 AL 持续领先但耗时无改善，只报告质量差异。若多种子结果不稳定，继续保留默认关闭。

E/F 再改 [AdamW 构建](../verl_speco/backends/optimizers.py) 和 [调度验证](../verl_speco/backends/lr_scheduler.py)。当前 AdamW 只有一组可训练参数，训练器的 current_lr 只记第 0 组。按参数归属稳定分组，检查无重复、无遗漏，分别记录两组 LR，验证 warmup、衰减及恢复后的比例。恢复时从保存的分组元数据重建参数组，即使跳过权重复制也须保留分组。

**第一批交付**。初始化函数、两个后端入口、配置、复制清单和 A/B 脚本。用小型分片 checkpoint 验证映射、关闭开关的逐参数一致性、未选模块不变、缺键和维度错误、源权重不共享存储。再跑单卡 5 步保存与第 6 步恢复对齐、多卡初始化摘要一致、旧格式导出重载与推理冒烟。只做 A/B 时可沿用现有优化器。

## 后续独立路线：动态状态复用

以下 P0–P4 仅用于动态状态复用项目，首期权重继承实验不依赖这些步骤。

1. **质量能否保住？** 先用现有 Qwen3-8B 训练链路做 H-Spec。固定同一批前缀，对比 DSpark、只读目标 KV、只用末位隐状态、两者结合。先看第 1 至 7 个草稿位置的接受率和连续接受长度，再扩大训练。
2. **服务是否真的省内存、提吞吐？** 单独验证引擎能否直接读目标 KV 页，省掉草稿模型的历史预填充和持久 KV。离线复制 KV 只用于验证数值。训练显存、传输量与线上每请求缓存要分别计量。

LinearSpec 先并行做状态读取可行性验证，完整实现排在共享接口稳定之后。它依赖混合目标模型真实的 Gated DeltaNet（GDN）状态，建议另开 Qwen3.5-4B 实验组。Qwen3-8B 只跑 H-Spec 路线，两组各自和相同目标模型的 DSpark 比较。

## 2. 代码改动边界

| 当前入口 | 已有行为 | 计划改动 |
|---|---|---|
| [DSpark 后端](../verl_speco/backends/dspark_trainer_backend.py) | `forward` 在采样前做整段 `extract_context_feature`，再通过 `_forward_anchor_blocks` 分流 | 新路径先确定有效 anchor，再取状态。复用预选 anchor 校验、标签构造和指标。把新数据从 `preprocess_individual_items` 经 `compute_loss` 传到模型 |
| [DFlash 主干](../verl_speco/models/dflash/modeling_dflash.py) 与 [DSpark 模型](../verl_speco/models/dspark/modeling_dspark.py) | 多层 hidden 拼接后经 fc 和 norm，DSpark 继承主干并增加预测头 | 新增独立 backbone 工厂，保留旧模型参数名。H-Spec 复用 Markov 头，LinearSpec 单独实现顺序头 |
| [mamba2_block](../verl_speco/models/dflash/draft_attention/mamba2_block.py) | 写入历史、并行读块，默认 state size 64，禁止 SWA 和 serving | 保留作训练对照。新建初态注入与块内扫描模块，不放宽原校验，不复用历史写入逻辑 |
| [Producer](../verl_speco/standalone_tq_producer.py)、[Launcher](../verl_speco/standalone_tq_training_launcher.py) | 当前协议以 hidden_states 和 last_hidden_states 为主 | 增加独立状态载荷、层号及位置校验。先跑离线回放，再扩展教师采集端、存储和 TQ 消费端 |
| [配置](../verl_speco/config/speco_base.yaml)、[运行时](../verl_speco/draft_attention_runtime.py) | draft_attn 控制既有 attention 类型 | 建议新增 `draft_backbone=legacy|hspec|linearspec`，缺省 legacy。构建、导出、加载、推理均校验版本和目标层映射 |

新增实现建议放在 `verl_speco/models/target_memory/`，按接口、H-Spec、LinearSpec 分文件。新主干与旧 MLA、mamba2_block 覆盖参数冲突时启动即报错。首版只开固定长度、单卡、非量化、无 OPD 路径。逐项验证后再开放 TP、量化 KV 和动态验证。

## 3. 先锁定数据和位置语义

约定 a 是已知 anchor token 的位置，目标模型刚处理完 a−1。以序列 A B C D E 为例，C 是 anchor，历史只含 A B，末位特征取 B，第一项监督是 D。训练时即使教师已扫完整段，也必须强制这一边界。

| 拟新增字段 | 布局与约束 |
|---|---|
| layout | 每个有效块保存 sample_id、doc_id、物理行号、文档内 a、position_ids、keep。无同文档前驱的块跳过，尾部按有效标签截断 |
| last_features | H-Spec 每块取 a−1 的 L 层特征，形状 [有效块数,L,H]。与分布损失所用的 target_last_hidden_states 分开 |
| prefix_kv | 每层每文档共享一份 [T,KV头数,头维] 的 K 和 V，记录旋转状态、位置、dtype、分片和有效范围。线上换成页表及只读句柄 |
| recurrent | LinearSpec 每个 anchor 对应三层 a−1 的递归矩阵和卷积历史，附目标版本与状态布局。禁止用整段最终状态替代 |
| supervision | 标签、有效位、教师分布或特征监督独立存放，预测路径无权读取未来监督 |

**槽位适配。** 现有 `_build_label_tensors` 默认取 a+1+i。新模型内部构造 K+1 个槽，槽 0 输入 anchor，返回槽 1…K 与后端 K 个标签配对。H-Spec 取 K=7，LinearSpec 取 K=15。新路径独立构造位置和输入，避免复用旧噪声布局后再次偏移。对齐 next_token_ids 时用行 a+i 的下一词，分布监督取产生该词的教师行。用手算样例同时测试两种标签来源。

**采集顺序。** 首先用冻结教师逐前缀前向建立小样本真值，保存层输入、输出和实际 K/V。再验证整段因果前向切片与真值一致。明确定义 decoder 层编号、embedding 偏移和最终 norm，逐层张量对照后固化映射。在线训练若只传末位特征或 GDN 快照，必须先选 anchor 并随数据发送，消费端不得重采样。若生成时尚未知 anchor，先保留 token，生成结束后选点并回放教师。记录回放 GPU 时间。

**容量估算。** 两个 KV 张量的字节数为 2×层数×T×KV头数×头维×元素字节数。按 3 层、8192 行、8 个 KV 头、128 维、BF16 举例，每条约 96 MiB。禁止按 anchor 复制全前缀。先用单进程回放测带宽，再决定跨机传 KV 或消费侧重算。后者必须有准确的目标层输入和冻结权重，普通融合 hidden 无法直接还原 KV。TQ 重试需按样本、模型版本和 anchor 表匹配，消费完成后释放载荷。

## 4. H-Spec 主线

1. **先通 KV-only。** 为每层提供目标前缀 KV 和本块临时 KV。前缀仅允许同文档且位置小于 a，块内仅允许本块槽位不晚于当前槽。按查询位置施加 2048 窗口。目标 K 已做 RoPE，只对新 Q/K 按目标参数和连续位置旋转。先写小规模 dense 参考，再做分块或分页实现。
2. **增加初态。** 论文 Qwen3-8B 选层为 1、9、17、25、34，后三层依次给三个 attention 模块。末位五层拼接，经共享的两级投影得到每块一个初态，秩 4096，reshape 为 [48,64,4]。每个混合层都从该初态独立开始，卷积历史按块清零。先做逐步递推参考，再核对并行 scan 的输出及初态梯度。
3. **组成三层 Mamba-2 → causal attention → MLP**，各子层独立残差和归一化。按附录 B 设卷积宽度 4、组数 4、Markov rank 256。训练用前一真值，评测顺序回填模型自己的预测。先沿用仓库损失做等条件对照，再独立比较论文的 0.1 CE + 0.9 TV，位置权重 exp(−(k−1)/4)。使用 TV 前校验教师分布和词表映射，不能把现有其他散度直接命名为 TV。
4. **区分消融。** 只用末位特征时关闭目标前缀读取，保留块内注意力。只用 KV 时把注入初态置零，保留同一主干。另列现有 GQA、MLA、mamba2_block 训练结果，记录参数量、词表和窗口差异。论文的 32K 词表裁剪单独开组。

## 5. LinearSpec 扩展

1. **可行性先验收。** 用 Qwen3.5-4B 文本前缀验证层 28–30 的 GDN 矩阵、卷积历史和层 31 KV 可以读取。将真实层 28 输入送入冻结的末四层副本，对照目标模型续算 logits。失败时先修复状态方向、卷积边界、位置或层号，暂停训练。其他模型按实际层类型重新选层。
2. **入口估计。** 拼接 anchor embedding、层 27/31 在 a−1 的旋转前 K 和 V，以及三层最新卷积行。单独采集旋转前 K 或验证逆旋转。仅用训练集拟合标准化统计和岭回归，分解为共享 rank-256 编码器与逐槽解码器，保存统计量。记录留出集槽 0 和其余槽的重建误差。
3. **继承主干。** 复制目标末四层权重，在临时副本推进三个 GDN 层，层 31 读取完整前缀并做块内因果注意力。冻结 embedding、末层 attention 的输入 norm、K/V 投影、K norm、最终 norm 和 LM head。继承层学习率取新增模块的 0.1 倍。先比较直接输出，再加入以层 30 状态初始化的顺序 GDN 头。现有 active-token Markov 路径会丢失序列依赖，需先按块递推再筛有效位。
4. **训练与长上下文。** 按附录 B.1 用教师贪心标签、D-PACE 位置权重和 anchor 特征辅助损失。短文本通过后，再做长文本、文档图片和多模态位置对齐。将 successor read 和 context pointer 分别作为消融项，单列扫描耗时。没有完成多模态阶段时只报告文本结果。

## 6. 引擎接入与验收顺序

| 阶段 | 交付物 | 进入下一阶段的条件 |
|---|---|---|
| P0 | 固定样本、教师回放文件、基线日志、状态协议测试 | 改动未来 token 或相邻文档不影响当前块预测。packed 与逐文档一致。旧配置回归通过 |
| P1 | H-Spec 参考模型、四组消融、小样本训练 | FP32 参考与优化实现输出及梯度建议 atol 1e−5、rtol 1e−4。单批可过拟合，初态投影有梯度，教师无梯度 |
| P2 | standalone 接入、保存恢复、独立实验脚本 | 单卡 5 步后保存恢复，第 6 步与连续训练对齐。再用现有 4+4 拓扑测队列等待、传输字节、峰值显存与有效块吞吐 |
| P3 | vLLM 只读适配器、固定长度验证和基准报告 | 贪心逐 token 对齐目标模型，全部拒绝、部分接受、全部接受、缓存命中、请求取消及页复用均无状态污染 |
| P4 | LinearSpec 独立模型、顺序头和长文档报告 | 状态续算通过后才接入真实引擎。若 vLLM 无法暴露已提交 GDN 快照，保留离线验证，另评估论文使用的 SGLang |

**服务事务。** 每轮验证前绑定请求、已提交长度和页版本，草稿只能读历史，所有更新写临时区。由目标引擎验证并提交接受部分，拒绝后丢弃临时区。GDN 必须恢复到实际提交边界，不能只缩短 KV 长度。用拒绝后的下一轮 logits 对比从头重放。无法保证生命周期时关闭新路径，回退目标模型普通解码。

**实验口径。** 使用[现有在线实验说明](attention_comparison_gpu.md)固定硬件、数据、种子、有效训练 token、采样和验证长度。先跑 2K/8K，再按模型支持扩至 32K/128K，并发从 1、8 到容量上限。预热后至少重复三次。报告每位置条件接受率、每轮接受草稿数、含额外目标 token 的平均提交长度、草稿与验证耗时、TTFT、P50/P95 TPOT、输出 tokens/s、每请求持久显存及临时峰值。教师强制命中率只作训练诊断。

**建议决策线。** 相同验证长度下，若平均提交长度低于 DSpark 的 95%，先查位置、层映射和后半块退化。若达到该线，进入服务测量。至少一个预先选定的长上下文负载吞吐提升 5% 或同等 P95 延迟下可承载并发提升 10%，且没有新增随前缀增长的草稿持久缓存，才考虑默认启用。以上为项目建议值，未做实测。

**第一批开发任务。** 先交付 `tests/unit/test_target_memory_layout.py`、`tools/replay_target_memory.py` 和 `tests/unit/test_hspec_reference.py`，覆盖位置、隔离、旋转与梯度。回归保留 `test_mamba_block.py`、`test_mamba_packed_memory.py`、`test_tq_producer.py` 和 `test_standalone_tq_training_launcher.py`。启动多卡前按[保存问题记录](attention_checkpoint_comparison.md)重新检查磁盘空间和完整 checkpoint，历史日志不能证明当前可用容量。
