# P0/P1 草稿 Attention 实现与本地验证

2026-12-17，依据[开发计划 v1.5](../../draft_attention_development_plan.md)。基线为 `70d57a1` 和原有工作区改动。本次没有安装或调用 Speculators，沿用 SpeCo 自研 MLA。

## 已实现

- 四算法的 `*_draft_attn` 脚本入口，默认 GQA，显式选择跳过主模型结构识别。算法前缀优先于共享 `dflash_` 字段，GQA 不解析 MLA 参数。
- DFlash、DSpark 的 `default` / `glm5` MLA 预设和独立 Q/KV Rank 覆盖。非法 Rank 明确报错，不按设备静默改写。旧 `target_aware_attn` 仅保留迁移兼容。
- DFlash MLA 复用共享解码层与实际 `DFlashTrainingModel`，无需 Markov 或 confidence 头。DSpark 保留自己的头部和损失。训练不要求安装推理引擎。
- checkpoint 结构优先于脚本参数。重载 MLA 时检查投影、norm、骨干和 Markov 权重，防止缺失或形状不匹配的权重被跳过。新增空配置不改变旧续训指纹，加载已有 checkpoint 时忽略从零构建字段。
- 外部格式单向读取，使用本地 JSON 与小权重验证。辅助层输出索引减一转换为 decoder 层号；根据 QK 减 NoPE 恢复被覆盖的 RoPE 宽度。不支持的词表、窗口、bias、dropout 和 causal 语义明确报错。
- 缺少部署绑定时保存完整训练产物并继续，`runtime_export.json` 单独记录 `training_only` 和原因。其他写入错误仍使 checkpoint 保持未完成。成功导出也不声明引擎数值验证已通过。
- 防止 HF 保存时覆盖 MLA 架构名。DFlash MLA 保存为 `DFlashMLATrainingModel`，不会被识别为 DSpark；DSpark MLA 保留 `Glm5DSparkForCausalLM`。

## 验证方法

环境为 Windows、Python 3.11.9、PyTorch 2.12.0+cpu、Transformers 5.12.1。CUDA 不可用，未安装 vLLM，未使用 NPU。

最终 P0/P1 验收为 **427 通过、3 跳过、0 失败**，跳过项均为 CUDA/Triton 前反向。另跑 vLLM 接口契约回归 **204 通过、1 跳过、0 失败**，跳过项需要未安装的 `zmq`，不计为通过。Ruff、格式检查、三个 shell 脚本的 `bash -n` 和 `git diff --check` 通过。

本次本地记录为[验收 XML](../.pytest_cache/p01_verified/tests.xml)、[运行时接口 XML](../.pytest_cache/p01_runtime_contract.xml)和[最终训练汇总](../.pytest_cache/p01_training_verified/summary.json)。加强随机采样续训检查后，另跑[训练矩阵回归](../.pytest_cache/p01_rng_resume.xml)，12 组均恢复 RNG 后继续实际采样，下一步与连续训练一致。这些 `.pytest_cache` 产物不提交到仓库，可按下方命令重新生成。

CPU 短训工具在本地随机初始化一个四层 Qwen3 主模型，hidden size 16、两查询头、词表 32。读取 decoder 层 1 对应的 HF hidden-state 输出 2，保存主模型 embedding / LM head，然后调用实际训练后端的 `build_model()`、优化器和调度器。每种算法完成下列 6 组配置，每组 8 步 AdamW，种子 73，FP32，草稿一层。MLA 两个预设保留完整 Rank 与头维度，仅缩小 hidden size、头数和词表。

| 配置 | Q Rank | KV Rank | DFlash loss 起点 → 第 8 步 | DSpark loss 起点 → 第 8 步 |
| --- | ---: | ---: | --- | --- |
| GQA | — | — | 3.565708 → 3.272877 | 0.881086 → 0.772649 |
| MLA default | 1536 | 512 | 3.462497 → 3.262221 | 0.697045 → 0.616705 |
| MLA glm5 | 2048 | 512 | 3.473519 → 3.293515 | 0.620530 → 0.562831 |
| MLA 只改 Q | 12 | 512 | 3.500692 → 3.206572 | 0.650750 → 0.572752 |
| MLA 只改 KV | 1536 | 6 | 3.416918 → 3.248922 | 0.699322 → 0.627736 |
| MLA 同时改 Q/KV | 12 | 6 | 3.429146 → 3.244308 | 0.821550 → 0.731631 |

两种算法的损失定义不同，表内数值不能用于算法效果比较。固定批次与采样锚点仅用于验证可优化性，不代表真实数据效果或接受长度。

每组检查所有可训练参数的梯度存在且有限，参数确实更新，embedding 冻结。保存后重载，固定输入逐 token logits 最大误差为 0；恢复优化器、调度器和 RNG 后，下一步 loss、全部模型参数及优化器状态与连续训练逐位一致。checkpoint、训练状态、参考输入、logits、完整 loss 序列和 SHA-256 留存在验证目录。

另有手写 softmax / 旋转数值参考，比较 RoPE、YaRN、interleaved / NeoX、压缩或未压缩 Q 的输出和梯度。两个预设比较真实 CPU FlexAttention 前向与 SDPA。PyTorch 不支持 CPU FlexAttention backward，CUDA 生成内核的前反向测试保留为设备测试。

分布式测试使用两个真实 CPU 进程和 Gloo，覆盖 Attention 的 DDP/FSDP2，以及 DFlash、DSpark 完整训练模型的两步更新。一个 rank 无监督数据时仍与单进程参考一致，梯度与参数最大绝对误差小于 `1e-5`。这不包含推理 TP。

四算法旧 GQA 与冻结参考比较模块顺序、权重名、初始化、严格加载及确定性输出，DSV4 保持独立。窗口测试检查块起点边界、块内双向、跨文档隔离及导出的 `is_causal=false`。缓存估算覆盖 TP 1、4、8。

## 复跑

在仓库根目录执行。上游 verl 若未安装，指定现有本地源码，不需要安装推理引擎或下载主模型。

```powershell
./tools/run_draft_attention_p01_cpu.ps1 -Python D:/Python311/python.exe `
  -Upstream D:/workspace/verl_spec/verl -Out .pytest_cache/p01-new-run
```

脚本使用 `uv`，启用 `HF_HUB_OFFLINE=1`。输出目录必须是新目录。测试报告写入 `tests.xml`，短训汇总写入 `training/summary.json`。Gloo 需要本机回环通信；沙箱禁止该通信时需在允许本地端口的环境运行。

也可单独生成训练产物。

```bash
python -m tools.validate_draft_attention_training --out .pytest_cache/p01-new-training
```

真实特征训练可使用 [run_draft_attention_standalone.sh](../examples/run_draft_attention_standalone.sh)，设置 `DRAFT_ALGORITHM=dflash|dspark`、`DRAFT_ATTN=gqa|mla`、`MLA_PRESET` 和两个 Rank 环境变量，配合已有特征服务或 saved_hidden 数据源。

## 尚待设备验收

P0.2 的 GPU 探测未执行。没有 CUDA 驱动/硬件、vLLM 版本、实际算子、推理 TP 或设备峰值显存的测量结果。本次短训工具将 GPU/NPU 推理明确记为 `not_tested`。

GPU/NPU 的实际训练内核、完整 Ray standalone launcher、真实大模型特征采集、设备断点恢复仍需实测。CPU 测试覆盖实际模型与后端训练、优化器和 checkpoint 收尾，不覆盖完整分布式启动与数据游标事务。

GPU vLLM 的原生/补丁加载、prefill、decode、回滚和数值对齐进入 P2.1。NPU 复用已有 Ascend PR 做回归。DFlash MLA 部署绑定和两算法设备在线更新尚未完成，不作为本次独立训练验收结论。
