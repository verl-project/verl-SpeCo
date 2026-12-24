# 主模型 Attention 继承的 GPU 验证

> 历史快照：本报告对应切换到 Transformers MLA 之前的实现。当前 MLA 已复用上游，须重新执行 GPU、FlexAttention 及 vLLM 验收；下述 GPU 结果不能直接视为新实现的通过证据。

使用两张 NVIDIA RTX PRO 6000 Blackwell Server Edition，PyTorch 2.13.0+cu130、Transformers 5.10.4，执行 BF16、双进程 NCCL/DDP 验证。当前工作区同步到服务器独立目录 `/root/autodl-tmp/attention-inheritance-validation/verl-SpeCo`，复用现有环境，没有下载主模型权重或引入 Speculators。

## 官方配置与模拟范围

三个原始 `config.json` 保存在 [ci/fixtures/target_attention_official](../ci/fixtures/target_attention_official)，提交号和文件 SHA256 见 [sources.json](../ci/fixtures/target_attention_official/sources.json)。

| 模型 | 固定官方提交 |
| --- | --- |
| Qwen3-8B | [b968826](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json) |
| GLM-5.3 | [ba32f8c](https://huggingface.co/zai-org/GLM-5.3/blob/ba32f8c19c8738e2c57c71798c601d477a7bf844/config.json) |
| DeepSeek-V4-Flash | [60d8d70](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/config.json) |

测试逐字节核对原始配置文件，不修改主模型 JSON。后端使用完整原始配置解析 `dspark_draft_attn=target`。通过继承选择后，构建一层真实 DSpark 草稿，保留原始 hidden、词表、Attention 头数和维度，MLP 也使用后端推导的原始宽度。上下文采样一层，使用与主模型 hidden 宽度一致的随机特征、随机 LM head 和随机草稿权重。没有实例化完整 GLM/DeepSeek 教师，也没有将缩小配置冒充原始配置。

另加一组真实随机小型 Qwen3 教师，在 GPU 上实际计算 hidden states，覆盖教师特征、草稿训练和保存重载链路。该组明确使用缩小配置。

## 验证结果

| 场景 | 结果 | 单卡峰值已分配显存 |
| --- | --- | ---: |
| 真实小型 Qwen3，`target` | GQA，训练和 checkpoint 重载通过 | 0.063 GiB |
| Qwen3-8B 原始配置，`target` | GQA，32 个 Q 头、8 个 KV 头、头维度 128 | 5.064 GiB |
| GLM-5.3 原始配置，`target` | MLA，Q/KV Rank 为 2048/512，NoPE/RoPE/V 为 192/64/256 | 9.391 GiB |
| GLM-5.3，`target` 加 Rank 覆盖 | Q/KV Rank 为 1024/256，其他头维度和 RoPE 配置保持继承值 | 9.033 GiB |
| DeepSeek-V4 原始配置，`target` | 按设计明确拒绝，无通用亲和类型，没有静默回退 | 未构建草稿 |
| DeepSeek-V4 原始配置，显式 `gqa` 对照 | 模拟特征下训练通过，64 个 Q 头、1 个 KV 头、头维度 512 | 12.157 GiB |

每个可训练场景在两个独立 GPU 进程中各运行两步。实际执行 DSpark 损失、反向、NCCL 梯度归约和 AdamW 更新，所有可训练参数都有有限梯度，loss 有限。两 rank 的完整可训练参数 SHA256 一致，且与初始值不同。该短训检查功能和通信，不要求随机数据上的两步 loss 单调下降。

主矩阵使用 dense 掩码和 CUDA SDPA。真实小型 Qwen3 组通过正式 checkpoint loader 重载，全部权重以及固定输入的训练 loss 完全一致。为减少磁盘和时间消耗，原始尺寸的草稿不保存大权重文件，仅保存解析后的配置、训练结果与权重摘要。完整结果见[原始报告](experiments/target_attention_gpu/summary.json)。

DeepSeek-V4 的显式 GQA 对照仅说明独立草稿在指定宽度的模拟特征下能训练。没有模拟真实四路 mHC 特征采集，也没有验证 vLLM 辅助层导出或特征投影适配。该结果不能声明支持真实 DeepSeek-V4 co-train。此路径还会提示 GQA 当前没有继承主模型 YaRN 缩放，本次短序列测试不验证长上下文对齐。

## CUDA 算子补测

额外运行 GQA 短块与 MLA 的 CUDA FlexAttention 前反向对照。GQA 使用 32 个 Q 头、8 个 KV 头、头维度 128、56 个草稿 token 和 568 个 K/V token，对齐 dense 参考。

补测首次发现通用 MLA 预设的 FP32 FlexAttention 在该 Blackwell 上超出单块共享内存上限。生成核需要 147456 字节，硬件上限为 101376 字节；GLM 预设的原测试通过。修复在 SpeCo 自研 MLA 中限制 CUDA、FP32、宽头路径的 forward tile 为 32、backward tile 为 16，使用单流水阶段，保持模型结构、Rank 和权重布局不变。原始失败日志保留供追踪。该修复不改变上述 BF16/NCCL 矩阵使用的 CUDA SDPA 分支。

最终结果为 MLA 两组 CUDA 前反向对照通过，耗时 25.71 秒；GQA CUDA 对照通过，耗时 14.25 秒。服务器相关回归 188 项通过，耗时 9.36 秒。最终所有测试退出码为 0，两张卡的显存占用均归零，保留日志和配置文件。本地与服务器的六个关键代码文件 SHA256 完全一致，包括选择器、后端、自研 MLA 和验证脚本。修复后的本地 CPU MLA 回归另外通过 31 项。未引入 Speculators。

## 复现

服务器同步目录内运行，依赖复用现有安装。

```bash
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1
timeout 240s uv run --no-project --offline --python /root/miniconda3/bin/python \
  python -m torch.distributed.run --standalone --nproc_per_node=2 \
  --module tools.validate_target_attention_gpu \
  --out /root/autodl-tmp/attention-inheritance-validation/results

# CUDA kernel 对照与功能回归均单独限时运行
timeout 150s uv run --no-project --offline --python /root/miniconda3/bin/python \
  python -m pytest tests/unit/draft_attention/test_mla.py -q \
  -k 'preset_flex_matches_dense and cuda'
timeout 150s uv run --no-project --offline --python /root/miniconda3/bin/python \
  python -m pytest tests/unit/test_dflash_flex_attention.py -q -k logged_short_gqa
timeout 150s uv run --no-project --offline --python /root/miniconda3/bin/python \
  python -m pytest tests/unit/draft_attention tests/unit/test_target_attention_inheritance.py \
  -q -k 'not two_rank and not preset_flex_matches_dense'
```

验证脚本为 [validate_target_attention_gpu.py](../tools/validate_target_attention_gpu.py)。只读取本地固定配置，不访问模型仓库。脚本要求 CUDA，支持一或两个 torchrun rank。

此轮验证结构继承和 GPU 训练。未验证 vLLM 静态推理、在线更新、真实大模型质量和接受率。GPU vLLM 适配及 NPU 复用已有 Ascend PR 的任务继续独立验收。
