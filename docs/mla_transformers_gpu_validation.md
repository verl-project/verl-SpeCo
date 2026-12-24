# Transformers MLA：4090 GPU 验证

## 结论

在两张 NVIDIA GeForce RTX 4090（每卡约 48 GiB）上验证提交 `56462bd` 的 Transformers MLA 适配，并修复本轮发现的两处问题。环境 Python 3.12.11、PyTorch 2.13.0+cu130、Transformers 5.10.4。

| 验证 | 结果 |
| --- | --- |
| 结构选择、双卡 BF16 DDP/NCCL，5 个训练场景各两步 | 通过，两个 rank 参数摘要一致且更新 |
| GLM-5.3 原始 config 的 MLA | 通过，Q/KV Rank 2048/512 |
| GLM-5.3 Rank Override | 通过，Q/KV Rank 1024/256 |
| 小型真实随机 Qwen3 教师、保存重载 | 通过，权重和固定输入 loss 完全一致 |
| Qwen3-8B 原始 config 的 GQA | 通过 |
| DeepSeek-V4 target / 显式 GQA 对照 | 前者预期拒绝；后者模拟特征训练通过 |
| Qwen3-1.7B 真实权重 + AIME 数据，DSpark MLA | BF16 两步前反向及 AdamW 更新通过（SDPA） |
| 相同教师特征和数据，DFlash MLA | BF16 两步前反向及 AdamW 更新通过（CUDA Flex） |
| MLA default/glm5 × FP32/BF16，CUDA Flex 对照 SDPA | 4 项输出/输入梯度/参数梯度对照通过 |
| MLA、latent cache、权重更新回归 | 最终 66 项通过，4 项 CUDA 排除后单独执行 |

真实教师读取 `/workspace/model/Qwen3-1.7B`，取 `/workspace/dataset/aime-2024.parquet` 第一条 prompt 经 tokenizer 编码后的前 32 token。教师冻结，实际前向计算 hidden states 后释放教师主体，保留 embedding、LM head 和特征用于两种草稿的短训。草稿一层，Q/KV Rank 256/128，NoPE/RoPE/V=128/64/128。此组是显式 MLA，不是从 GQA 教师自动选择 MLA。草稿权重随机初始化；loss 有限、所有可训练参数梯度有限、参数发生更新，不以两步 loss 下降评价质量。

## 发现与修复

1. DFlash 的 BF16 CE loss 写入 FP32 逐 token 缓冲区时发生 dtype 错误。赋值时显式转换为目标缓冲区 dtype；新增 full_vocab、restricted_ce、sampled_ce 三组显式 BF16 无 autocast 回归。本地三项和服务器回归均通过。
2. 4090 上宽头 BF16 Flex backward 需要 114688 字节共享内存，设备上限 101376 字节。原先 tile 限制只覆盖 FP32；现在 CUDA 宽头路径统一使用 forward tile 32、backward tile 16、num_stages=1。MLA 投影、归一化、RoPE 和完整 forward 仍复用 Transformers。

环境准备还遇到服务器预装 kernels 0.19.3 与 Transformers 导入冲突（LayerRepository 要求 revision/version）。仅在验证目录 deps 中隔离安装 kernels 0.12.1，设置 USE_HUB_KERNELS=NO；未替换预装 kernels。补装轻量 uv/pytest 工具，没有下载模型权重或重装 PyTorch。

首次双卡运行停在配置 SHA 校验：Windows core.autocrlf 使 git archive 导出的 JSON 变成 CRLF。恢复本地哈希匹配的官方原始字节后通过；`.gitattributes` 增加官方 fixture JSON 的 eol=lf，并验证三份 git archive 导出文件 SHA256。另一次真实教师测试脚本误给 DFlash 传入 DSpark 专用参数，修正包装器调用后重跑；这些初始失败日志与模型失败日志一并保留。

## 证据与边界

原始结果见 [summary.json](experiments/mla_transformers_gpu/summary.json)，其中保存各 rank 的解析配置、loss、完整可训练参数摘要和显存峰值。双卡矩阵在原始提交的 SDPA 分支执行；之后修改的是 DFlash CE 和 Flex 分支，最终真实教师及 CUDA 回归包含修复。

本地完整日志归档：`../.test-output/mla-transformers-gpu-report.tar.gz`。服务器代码和报告在 `/workspace/mla-validation-56462bd`，复现入口 `run.sh`、`code/real_teacher_mla.py`，依赖隔离路径为 `deps`。该目录中的代码是提交快照加上述两处修复，服务器原工程 `/workspace/verl-SpeCo` 未覆盖。

大模型配置组仍使用原始维度的一层草稿、随机权重和随机教师特征，未下载 GLM/DeepSeek 大权重。没有测试完整训练启动器、长上下文、收敛/接受率、vLLM 推理或在线更新、NPU。不能据此宣称 DeepSeek-V4 自动继承或 GPU vLLM 已支持。

结束后无测试训练进程，两卡均约 1–4 MiB / 0% 利用率；实例未关机。
