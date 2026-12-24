# 主模型 Attention 结构继承的 CPU/Gloo 验证

`dspark_draft_attn: target` 已恢复为正式入口。DFlash 共用相同选择路径。默认仍为 GQA，显式 `gqa` / `mla` 可自由选择。`target` 继承结构配置，草稿仍独立初始化；可选的主模型权重复制由 `target_init` 单独控制。

本地环境为 Windows、Python 3.11、PyTorch 2.12.0+cpu、Transformers 5.12.1，Gloo 可用，无 CUDA 设备。所有模型与输入在本地随机生成，无下载，无 Speculators 依赖。

## 继承结果

使用真实 Transformers 教师实现，缩小 hidden、层数、头数、词表及 MLP，保留 DeepSeek/GLM 的实际 MLA 投影秩和头维度。教师分别为 `Qwen3ForCausalLM`、`DeepseekV3ForCausalLM`、`GlmMoeDsaForCausalLM`。GLM 教师实际运行 DSA indexer。教师为随机小模型，不代表已训练大模型的质量。

| 教师与配置 | 草稿结构 | Q Rank | KV Rank | NoPE | RoPE | V |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 | GQA，KV 头数 1、头维度 16 | — | — | — | — | — |
| DeepSeek-V3 | MLA | 1536 | 512 | 128 | 64 | 128 |
| GLM DSA | MLA | 2048 | 512 | 192 | 64 | 256 |
| GLM DSA，显式覆盖 Rank | MLA | 12 | 6 | 192 | 64 | 256 |

四组均完成两个独立 CPU 进程的 Gloo/DDP 训练，每组 3 步，各 rank 使用不同 token。正式 DSpark 后端从 `dspark_draft_attn=target` 构建草稿、读取教师 embedding 和 LM head。教师真实计算 hidden states，草稿执行真实损失、反向、Gloo 梯度归约和 AdamW 更新。使用后端的独立训练模式，不替换模型数学计算或选择器，也不启动 Ray/vLLM。

每组验证结果如下。

- 草稿实际类型和结构参数符合教师配置。MLA 覆盖 Rank 后仍保留教师的 NoPE/RoPE/V 头维度。
- 三步训练的梯度和最终参数与逐 rank 输入累积梯度的单进程参考对齐，实测最大误差均为 0。
- 两 rank 最终权重摘要相同，且与初始摘要不同。loss 与所有可训练参数梯度有限。
- rank 0 保存，两个 rank 均通过正式后端重载。重载后的全部权重和固定输入 logits 完全一致。
- 即使重载时给出非法的从零选型和 Rank，仍使用 checkpoint 中保存的实际结构。保存值为 `gqa` 或 `mla`，不是 `target`。
- 教师保持冻结，训练前后权重摘要不变。

4 项 Gloo 测试通过，耗时 48.64 秒。包含 8 份 rank 结果、损失和权重摘要的[原始记录](experiments/target_attention_cpu_gloo/summary.json)已保留。

## 边界与回归

相关回归 227 项通过、2 项跳过，耗时 20.30 秒。跳过项为需要 CUDA 的两组编译版 FlexAttention 反向测试。Ruff 检查通过。边界测试覆盖以下行为。

- DFlash、DSpark 对真实 Qwen3、DeepSeek-V3、GLM DSA 配置均可继承。
- GLM-5.3-Flash 的混合配置跳过线性层，继承 MLA，主模型 RoPE 为 0 时草稿补 64 维，原始配置不被修改。这项是配置与构建验证，没有运行完整 GLM-5.3-Flash/KDA 教师。
- 全未知层警告并回退 GQA。全线性、DSV4、同类维度不一致、多候选、非法维度及错误层数均明确报错。
- `target` 与 MLA 预设混用时报错，避免预设覆盖继承值。Q/KV Rank 可在继承后独立覆盖。
- 旧 `*_target_aware_attn=target` 提示迁移并执行同一规则，不再静默放弃继承。显式 `gqa` / `mla` 保留自由选择，不扫描主模型层标签。
- 原有 GQA、显式 MLA、单向导入、保存续训、独立训练流程及 co-train 初始化回归通过。

## 复现

在仓库根目录、已有依赖的环境运行。本机命令如下。

```powershell
$env:UV_CACHE_DIR='D:\workspace\attention-affinity\.uv-cache'
$env:PYTHONPATH='D:\workspace\attention-affinity\.test-deps;D:\workspace\attention-affinity\verl-SpeCo;D:\workspace\verl_spec\verl'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:HF_HUB_OFFLINE='1'
uv run --no-project --offline --python D:\Python311\python.exe python -m pytest tests/unit/test_target_attention_inheritance.py -q -k two_rank --tb=short --basetemp D:\workspace\attention-affinity\.test-output\target-attention-gloo --junitxml=D:\workspace\attention-affinity\.test-output\target-attention-gloo.xml
uv run --no-project --offline --python D:\Python311\python.exe python -m pytest tests/unit/draft_attention tests/unit/test_target_attention_inheritance.py tests/unit/test_p01_attention_training.py tests/unit/test_standalone_workflows.py tests/unit/test_cotrain_drafter_initialization.py -q -k 'not two_rank' --tb=short --basetemp D:\workspace\attention-affinity\.test-output\target-attention-regression --junitxml=D:\workspace\attention-affinity\.test-output\target-attention-regression.xml
```

该结果验证 CPU/Gloo 下结构继承和训练保存链路。GPU/NCCL、NPU、大模型质量、接受率和 vLLM 实际推理仍需对应设备验收。MLA 继续使用 SpeCo 自研实现，GPU vLLM 适配与 NPU 复用 Ascend PR 的方向不变。
