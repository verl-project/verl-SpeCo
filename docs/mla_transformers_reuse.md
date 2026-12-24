# MLA 复用 Transformers

DFlash、DSpark 共用的 `DFlashMLAAttention` 现在继承 `DeepseekV3Attention`，调用父类初始化和完整 forward。Q/KV 低秩投影、RMSNorm、旋转位置编码应用和 YaRN attention scaling 由 Transformers 实现，频率生成使用 `DeepseekV3RotaryEmbedding`。不保留原先独立实现作为另一分支，不引入 Speculators。

本地适配器负责将 context/draft hidden states 和位置拼接，并注册 `speco_mla` AttentionInterface：仅取草稿 query，使用既有块掩码的 FlexAttention 或非因果 SDPA。该接口是训练语义适配，不改变全局其他模型的 attention 选择。父类仍负责 Q/K/V 构造和最终输出投影。

父类归一化构造器默认 epsilon 为 1e-6；适配器将其设置为草稿配置的 rms_norm_eps。参数名、形状及外部 DSpark/DFlash 配置格式保持不变，rotary buffer 不写入 checkpoint。可选依赖 `.[mla]` 声明 Transformers >=5.10.4,<6，本次使用 5.10.4；未宣称覆盖所有其他版本。

## 验证

本地功能回归 247 项通过、14 项排除（two_rank/CUDA）。包含 GQA/MLA checkpoint、packed loss/gradient、结构选择、standalone scope 和 target 初始化；新增 8 组原生 Transformers 完整序列对照，覆盖 interleaved/NeoX、压缩/非压缩 Q、YaRN/default，比较输出及输入/参数梯度。既有独立数学参考和 CPU Flex/SDPA 对照保留。JUnit：工作区 `.test-output/transformers-mla.xml`。

另有 P2.1 latent-cache 推理与 P2.2 权重更新 22 项通过（JUnit：`.test-output/transformers-mla-reference.xml`）；其 RoPE 接口同步改为调用 Transformers。合计 269 项通过。Ruff 和 git diff --check 通过。

## 成本与待验收项

父类对拼接序列计算 Q，因此多计算了无用的 context Q；kernel 只计算 draft query 的 attention。适配器为上下文输出补零，父类仍执行这些行的输出投影，最后丢弃上下文输出。该额外计算与临时张量开销尚未做 GPU 性能评估。

历史 GPU 报告对应原先实现，不构成本实现的 GPU 证据。双卡 NCCL、CUDA Flex kernel、GPU vLLM 加载/推理/在线更新及 NPU 均须重新验收。此变更不改变 target 结构/权重继承仅限独立训练的范围。

本轮 4090 实测及 BF16 修复见 [GPU 验证报告](mla_transformers_gpu_validation.md)。GPU vLLM 仍待验收。
