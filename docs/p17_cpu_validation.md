# P1.7 CPU 验证

在 Windows CPU 环境使用 PyTorch 2.12.0+cpu、Transformers 5.12.1、Python 3.11 执行。无需下载主模型权重。

2026-12-16 的最终执行结果为新增训练和分布式测试 9 项通过，Attention 回归测试 96 项通过，共 105 项通过，无失败或跳过。新增测试耗时 135.37 秒，Attention 回归耗时 11.88 秒。Ruff 检查、格式检查和 `git diff --check` 通过。

## 覆盖范围

| 测试 | 验证内容 |
| --- | --- |
| `tests/unit/test_p17_mla_cpu.py` | 三种配置的真实 DSpark MLA 训练，覆盖 CE、分布损失、vanilla Markov 头和置信度头 |
| 同上 | 两步 AdamW 更新后保存模型、优化器、调度器和 CPU RNG，再恢复并验证下一步与连续训练逐位一致 |
| 同上 | 调用实际导出钩子与配置改写逻辑，检查权重名称、形状、块大小、辅助层索引以及 AutoConfig 读取，重载训练模型后比较输出 |
| `tests/unit/test_mla_cpu_distributed.py` | 两个 CPU 进程通过真实 Gloo 通信，覆盖 MLA Attention 的 DDP/FSDP2 梯度与 SGD 参数更新 |
| 同上 | 完整 DSparkTrainingModel 连续两步训练，一个 rank 没有监督数据，分别启用和关闭置信度头，与单进程参考比较 |
| `tests/unit/draft_attention` | 稠密 softmax 参考与 MLA 输出、梯度比较，FlexAttention 掩码、位置偏移、YaRN、零 RoPE 补偿、配置选择和 GQA 兼容性 |

三种训练配置分别为小型 MLA、GLM MLA 维度和零 RoPE 主模型补偿。后两者保留 Q 压缩 2048、KV 压缩 512、非 RoPE 头维度 192、草稿 RoPE 64 和 V 头维度 256，将 hidden_size 缩至 8、查询头数缩至 2、层数缩至 1、词表缩至 16。它们使用随机权重和合成特征。

模型级续训测试显式保存 AdamW、StepLR 和 RNG 状态。它覆盖模型和训练状态的数值恢复，没有启动完整 standalone launcher，也没有覆盖 checkpoint 管理器的全部事务和数据游标恢复流程。

## 运行方式

在仓库根目录执行。若上游 verl 尚未安装，将 `VERL_SPECO_UPSTREAM_ROOT` 设为本地上游源码路径。

```powershell
$env:OMP_NUM_THREADS = "1"
uv run --no-project --python D:/Python311/python.exe python -m pytest -q --tb=short tests/unit/test_p17_mla_cpu.py tests/unit/test_mla_cpu_distributed.py --junitxml=.pytest_cache/p17_cpu_training.xml
uv run --no-project --python D:/Python311/python.exe python -m pytest -q --tb=short tests/unit/draft_attention --junitxml=.pytest_cache/p17_attention_reference.xml
```

## 验收边界

CPU 验证使用真实 PyTorch 计算和多进程通信。导出后通过 SpeCo 加载器映射回训练权重，并比较训练模型输出。它尚未验证 vLLM-Ascend 或 GPU vLLM 的实际执行。

NPU/CUDA 专用算子、NCCL/HCCL 通信、图捕获、实际 KV 分配、真实主模型特征采集、接受长度和吞吐仍需设备验收。两进程 DDP/FSDP2 测试也不包含推理 TP 的切分与合并。
