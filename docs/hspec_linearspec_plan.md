> 当前范围：结构亲和和一次性权重初始化仅用于 standalone。co-train 使用已有草稿 checkpoint 或显式随机 GQA/MLA，不执行主模型继承。

# 独立训练草稿初始化与结构实验

实施进度：独立训练的一次性权重初始化及 AdamW 继承参数独立学习率已实现，默认关闭继承、倍率 1.0。使用现有 standalone 脚本追加 target_init 参数，见[使用文档](target_weight_initialization.md)。GPU 正式质量实验与接受率实验仍待执行。目标动态状态复用计划已撤下。

本文保留独立训练初始化的验证与实验安排，以及随机 GDN 草稿的结构探索。Mamba Block 不再提供训练实现。H-Spec/LinearSpec 的目标 KV、递归状态和主干复用不再属于本项目开发计划。

## 0. 随机 GDN 草稿结构实验

后续仅考虑独立训练的随机 GDN 或 GDN/GQA 混合草稿，继续消费教师 hidden 特征。与相同深度、参数预算和训练 token 的 GQA/MLA 草稿比较。GDN 自行编码确认历史并维护自己的状态，不读取或继承主模型的递归状态、KV 或主干。先完成因果递推参考、packed 文档隔离、梯度和保存恢复，再考虑 chunk kernel。该实验尚未实现。

Mamba Block 草稿 Attention 已移除，不再列入实验组。H-Spec 的目标 KV/初态复用、LinearSpec 的目标 GDN 状态读取与末层主干继承方案不再列为开发任务。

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
