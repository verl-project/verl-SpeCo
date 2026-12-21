# Co-train CPU / Gloo 验证

测试入口为 `tests/unit/test_cotrain_gloo_lifecycle.py`。本机无显卡，使用 Python 3.11、PyTorch 2.12.0+cpu 和 Windows Gloo 后端。

本次运行的三进程闭环测试 4 项通过，双进程 MLA 测试 2 项通过，相关常规回归 360 项通过、5 项跳过。Ruff 和 git diff 空白检查通过。四个闭环场景的初始权重摘要、各 rank loss 和发布版本见[结果文件](experiments/cotrain_cpu_gloo/summary.json)。

每个场景启动三个独立进程。rank 0 和 rank 1 在独立 Gloo 子进程组内通过 DDP 训练真实小型 Llama 目标模型及草稿模型。两者使用不同 token 样本，更新目标模型后重新采集其真实中间层特征。rank 2 使用原生 CPU 草稿模块模拟 rollout 接收端，接收参数并执行前向。

覆盖 DSpark、DFlash 各自的 FP32 和 CPU BF16 autocast，共四种组合。草稿结构显式选择 GQA。初始化使用正式的 `prepare_initial_drafter`，仅由 rank 0 生成一次 checkpoint，再通过 Gloo 广播路径。

测试检查以下行为。

- 三个进程加载相同初始参数，作业目录中只有一份初始化产物。
- 两个训练进程使用不同样本，更新后的目标模型及草稿参数逐字节一致。
- 首步 DDP 更新与单进程逐样本计算、平均梯度后的更新一致，容差为 `atol=1e-6, rtol=1e-5`。
- 草稿 embedding 保持冻结，真实可训练参数拥有有限梯度，发布后接收端参数确实变化。
- 初始版本和三次更新均经真实 Gloo tensor broadcast 传输。传输缓冲区立即清零后，接收端 logits 仍与发送端逐元素完全一致。
- 保存并通过正式 DCP 接口恢复草稿 AdamW 状态。向全新优化器加载后，动量、步数及参数完全一致。固定各 rank 的下一步随机种子，恢复训练与连续训练的下一步参数和优化器状态完全一致。
- 恢复时故意传入非法 attention 选型，确认采用 checkpoint 保存的结构。

测试发现并修复了 DDP 恢复缺陷。全新 AdamW 的 `state_dict` 不含尚未创建的动量张量，DCP 按这个空模板加载时会漏掉动量。现在在 DDP 恢复前通过 PyTorch 的公开 `get_optimizer_state_dict` 接口创建惰性状态，再使用现有数值索引格式恢复，保留 checkpoint 格式。

另外运行 `test_p22_mla_gloo_lifecycle.py` 中的双进程 MLA 数值发布和缺桶失败用例。前者覆盖真实 MLA 张量的 A/B/A 更新、缓存失效和冷重载对照，后者确认不完整更新后接收端保持停止服务。该测试使用已有 CPU MLA reference。

以下命令需要环境已经能导入本仓库及上游 verl。可通过 `PYTHONPATH` 指向本机上游源码。

```bash
python -m pytest tests/unit/test_cotrain_gloo_lifecycle.py -q
python -m pytest tests/unit/test_p22_mla_gloo_lifecycle.py -q -k 'two_rank_streaming or (receiver_failure and missing)'
```

这些测试执行真实进程、通信、模型计算、反向传播、优化器更新和 DCP 保存恢复。设备能力探测由测试替换，rollout 使用原生 CPU 模型，未启动 Ray、vLLM 或 SGLang。当前验证不覆盖多机网络、推理引擎 IPC、设备图和完整投机解码接受率，也不改变 MLA 设备端热更新的能力限制。
