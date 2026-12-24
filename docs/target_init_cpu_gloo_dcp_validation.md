# 权重继承和独立学习率的 CPU/Gloo 验证

环境：Windows、Python 3.11、PyTorch 2.12.0+cpu、Transformers 5.12.1。实测 CUDA 不可用、CUDA 设备数为 0、Gloo 可用。

测试使用真实小型 Qwen3 教师及 DFlash/DSpark 草稿，在两个独立 CPU 进程上进行 DDP 训练。教师实际计算 hidden，各 rank 消费不同 token。仅替换要求设备引擎的能力探测，模型前向、损失、反向、梯度归约、AdamW、调度器与 DCP 存储均执行真实代码。

八组配置为 DFlash/DSpark × FP32/BF16 autocast × 继承参数学习率倍率 1.0/0.1。基准学习率 1e-3，global_cosine 调度，warmup 两步，衰减步数 10。

每组检查：

- 两 rank 冷启动权重一致；继承内容与教师对应层逐参数比对由单进程测试覆盖。
- 首步 DDP 更新与两批输入分别反向、平均梯度的单进程参考一致。
- 五步训练后两 rank 权重摘要相同，loss 和所有可训练参数梯度有限。
- 调用生产 `_save_optimizer_checkpoint` 保存 AdamW 和调度状态，通过 `_load_optimizer_checkpoint` 恢复到全新 DDP 模型及原本为空的优化器。
- 恢复后的第六步与连续训练逐字节一致，包括模型权重及 AdamW 步数和动量；两组学习率和调度器一致，倍率为 0.1 时保持该比例。
- 正式后端重载草稿 pretrained 权重后逐参数相同，教师保持冻结、权重不变。

运行命令（仓库根目录，预先安装依赖）：

```powershell
$env:UV_CACHE_DIR='D:\workspace\attention-affinity\.uv-cache'
$env:PYTHONPATH='D:\workspace\attention-affinity\.test-deps;D:\workspace\attention-affinity\verl-SpeCo;D:\workspace\verl_spec\verl'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
uv run --no-project --offline --python D:\Python311\python.exe python -m pytest tests/unit/test_target_initialization.py -q -k two_rank --basetemp D:\workspace\attention-affinity\.test-output\target-lr-gloo-production-dcp
uv run --no-project --offline --python D:\Python311\python.exe python -m pytest tests/unit/test_target_init_learning_rates.py tests/unit/test_target_initialization.py tests/unit/test_drafter_optimizers.py tests/unit/test_drafter_scheduler.py -q -k 'not two_rank' --basetemp D:\workspace\attention-affinity\.test-output\target-lr-unit-production-dcp
```

双进程 Gloo：8 项通过，耗时 116.64 秒。单进程回归：95 项通过、3 项跳过，耗时 18.78 秒。跳过项为此 CPU 环境无法运行的 FSDP1 测试。双进程结果详见[运行数据](experiments/target_init_dcp_cpu_gloo/summary.json)，包含 16 份 rank 结果、实际学习率、六步损失和初末权重摘要。Ruff 和 git diff 空白检查通过。

该验证覆盖 CPU/DDP 下的功能与续训数值一致性。未启动 vLLM/Ray，没有验证 GPU/NCCL/FSDP2、大模型训练质量、接受率或端到端吞吐。
