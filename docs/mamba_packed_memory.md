> 历史验证记录：Mamba Block 实现和启动入口已移除，本文不代表当前支持范围。

# Mamba packed 训练与显存修复

2026-12-17。修复前检查点提交：`3eb9f14`。本文区分本地 CPU 数值验证与尚待完成的真实 GPU 训练复测。

## 问题与修复

旧比较脚本为 Mamba 强制关闭 packing。原后端按张量行采样锚点，因此每卡四条样本在默认 baseline 中组成一个 packed row，预算为 512 个锚点；Mamba 却产生四行，预算最多 2048 个。全词表 logits、Markov bias 与草稿激活随之放大。Mamba 新增参数的 Adam 状态在首次更新后常驻，进一步增加后续步显存。

现在三组统一保留 **packing=true、anchors=512、batch_size_per_gpu=4、block_size=8**，层数、隐藏宽度、学习率、损失项、损失权重和训练样本数均不因 OOM 调低。

- Mamba 接收后端已有的 document_ids，在每篇文档边界同时重置 SSM 状态和因果卷积历史。只扫描该文档的特征，padding 不进入状态；块内 GQA 仍按独立块执行。文档 ID 不连续复用或有效锚点落在 padding 时明确报错。
- 整个 Mamba decoder layer 在反向重计算，覆盖历史投影、读出、块内 attention 和 MLP；已有分段扫描不 detach 状态或截断梯度。
- 正式入口默认 `dspark_loss_chunk_size=256`，对应环境变量 `DSPARK_LOSS_CHUNK_SIZE`。全词表 CE/Markov 与 L1/LK/confidence 分别分块、重计算，避免保存所有监督位置的完整词表矩阵。CE 与分布损失会重新投影 logits，以计算时间换显存。
- CE 和辅助项的分子、分母沿用整个 batch 的定义，不按 chunk 平均。D-PACE 按原文档统计处理；adaptive-hybrid LK 的权重先按整个 batch 计算，再供各块使用，不变成每块独立权重。target-argmax CE 也分块生成标签。

执行分块默认用于普通 full-vocab DSpark CE；VAT/Draft-OPD 的全词表 CE 保留原路径，本文不承诺这些额外目标的 CE 峰值也已消除。Mamba 仍不支持 response windows、co-train 或 vLLM 绑定。本次没有新增 Speculators、mamba-ssm 或定制内核依赖。

## 本地验证

2026-12-17，Windows / Python 3.11 / CPU：以下回归集 **505 passed、9 skipped**，耗时 414.65 秒。跳过项包含 CUDA 设备测试。Ruff format/check、git diff --check 通过；Git Bash 语法和模拟入口验证三组均传入 packing=true、anchors=512、batch=4、loss chunk=256，且保持 Mooncake。

```bash
python -m pytest -q --tb=short tests/unit/test_mamba_packed_memory.py tests/unit/test_mamba_block.py tests/unit/draft_attention tests/unit/test_dspark_window_sampling.py tests/unit/test_dspark_confidence_detach.py tests/unit/test_dspark_fused_loss_capability.py tests/unit/test_standalone_batch_prepare.py tests/unit/test_compare_dspark_attention.py tests/unit/test_mla_cpu_distributed.py
```

`tests/unit/test_mamba_packed_memory.py` 验证：

- packed 输出及输入/参数梯度与逐文档逐 token 参考实现一致，覆盖不同卷积宽度、乱序/重复锚点、空前缀、无效块和 padding。
- 扰动其他文档、padding 和本锚点之后的特征，不改变该块输出。空监督时所有可训练参数都获得零梯度。
- GQA/MLA/Mamba 的 FP32、BF16、数据标签/target-argmax 路径，分块与参考路径比较 loss、指标及全部可训练参数梯度；同时覆盖 D-PACE 和三种 LK 目标。
- 保留四篇文档、512 anchors、块长 8，只缩小隐藏宽度/词表，验证 loss 和梯度一致，且反向保留的独立张量存储低于未优化参考的 65%。这是 CPU 存储测量，不是 H800 峰值显存结论。
- `test_mamba_block.py` 的两进程 Gloo/DDP 验证 packed + chunked + 重计算与单进程全批参考连续两步的梯度及更新后参数一致。

Windows 本地使用匹配的上游 verl：

```powershell
$env:UV_CACHE_DIR="$PWD/.pytest_cache/uv"
$env:PYTHONPATH="D:/workspace/verl_spec/verl;$PWD;$PWD/tests/unit"
$env:VERL_SPECO_UPSTREAM_ROOT='D:/workspace/verl_spec/verl'
$env:OMP_NUM_THREADS='1'
uv run --no-project --python D:/Python311/python.exe python -m pytest -q -s tests/unit/test_mamba_packed_memory.py tests/unit/test_mamba_block.py
```

## GPU 复测

### 首步 BF16 dtype 报错修正

`tmp_log - 2026-12-17T195533.134.txt` 在第一步报 `index_copy_(): self and source expected to have the same dtype`，尚未完成训练更新。packed 输出此前由输入 `blocks` 创建为 FP32，但 autocast 下 `_sequence` 的投影输出为 BF16。现改为按首个实际文档读出创建输出缓冲区；空监督路径也沿用 dummy 读出的 dtype，保留全部参数的零梯度连接，不将读出升为 FP32。

新增 FP32 输入 / BF16 autocast 的专门回归，对照独立文档计算，检查输出 dtype、数值及输入/全部参数梯度，覆盖开启/关闭重计算与空监督。CPU 的 `index_copy` 在 autocast 下可能自动提升 dtype，先前只比较数值的 CPU 测试没有捕获 CUDA 上的报错；新增测试明确检查 BF16 输出，并包含同配置 CUDA 用例。本机无 CUDA，CUDA 项仍需在训练机器运行。

本次重跑 `tests/unit/test_mamba_packed_memory.py tests/unit/test_mamba_block.py`：**37 passed、6 skipped**（跳过项均为 CUDA），包括 loss/梯度对照和两进程 DDP；Ruff format/check 通过。上述 505/9 是本次 dtype 修正前的完整回归记录。

先在已有项目环境跑 CUDA 的 eager/native-fused 数值对照及显存测量；无需联网安装新依赖。若当前环境没有 CUDA 或 native fused loss，相关项会明确 skip。

```bash
python3 -m pytest -q -s tests/unit/test_mamba_packed_memory.py -k cuda
```

沿用现有 Mooncake 教师、模型路径、数据和输出目录配置，从仓库根目录用原正式入口跑五步：

```bash
TRAIN_DEVICES=1,2 \
BATCH_SIZE_PER_GPU=4 DSPARK_NUM_ANCHORS=512 \
MAX_STEPS=5 SAVE_INTERVAL_STEPS=5 \
DSPARK_DEBUG_LOG=true TRAIN_LOGGERS='["console"]' \
bash examples/attention_comparison/train_mamba.sh
```

脚本不会再追加 packing=false。baseline/MLA 使用各自原包装脚本及相同参数；默认 loss chunk 256 对三组一致生效。调试日志可核对 packed input_shape、有效锚点和 loss_tokens。显存改善仍需用真实 Qwen3-8B 权重和 H800 环境确认，不能由本地小模型结果推断已消除所有 OOM。

## 五步训练后保存失败的排查记录

`tmp_log - 2026-12-17T200443.427.txt` 显示双 rank Mamba 在 packing=true、anchors=512、batch=4 下完成五步，`successful_steps=5`，没有 OOM 或 dtype 异常。失败发生在 step 5 的 `_save_optimizer_checkpoint -> dcp.save -> torch.save -> write_end_of_file`，报 `unexpected pos 704 vs 598`，两 rank 的 DCP 写入均失败。该次只能确认五步训练通过，不能将 `draft_step_5` 当作保存成功的 checkpoint。

该日志没有提供 ENOSPC、配额或更早的写入异常，暂不能确定是 NAS 空间/配额、I/O、当前 PyTorch 序列化还是其他原因。保存端沿用 DCP writer，未针对该报错改变模型、训练参数或关闭优化器保存。

后续服务器 `df` 已确认 `/nas/disk6` 使用率 100%、仅余 1.0M；两个未完成的 distcp 文件合计约 3.28 GiB。空间耗尽是此次完整保存的明确阻塞。三组保存链、Mamba 状态范围及扩展后的恢复测试见 [checkpoint 保存流程对比](attention_checkpoint_comparison.md)。先为目标挂载点恢复充足空间，再做完整保存复测；不要在满盘继续运行下面的 NAS 临时目录测试。

新增 `tests/unit/test_mamba_checkpoint.py`：真实 packed Mamba + BF16 autocast + 分块/重计算，两进程 DDP 训练并初始化 Adam 状态，调用正式 trainer 优化器保存方法，再恢复并逐项精确比较状态；分别覆盖默认 DCP writer 与开启 retention 的 writer。两项与已有 optimizer layout 测试本地共 **3 passed**，Ruff 与 diff 检查通过。本地 CPU / PyTorch 环境与服务器不同，未复现该写入异常。

服务器上先检查目标挂载点，保留失败现场：

```bash
CKPT_ROOT=/nas/disk6/model_training/80393066/verl_speco/mamba2_block
df -h "$CKPT_ROOT"
df -i "$CKPT_ROOT"
quota -s
find "$CKPT_ROOT/draft_step_5" -maxdepth 2 -type f -printf '%s %p\n'
python3 -c 'import torch; print(torch.__version__)'
```

若服务器有 pytest，可将新 roundtrip 测试的临时目录放在相同 NAS 上复测。测试只使用 pytest 自动创建的独立目录，不覆盖现有 checkpoint；小模型写入通过仍不能排除大文件空间、配额或 I/O 问题：

```bash
PYTHONPATH="$PWD/tests/unit${PYTHONPATH:+:$PYTHONPATH}" \
TMPDIR="$CKPT_ROOT" \
python3 -m pytest -q -s tests/unit/test_mamba_checkpoint.py
```

此外日志显示未安装 swanlab，但程序在记录初始化错误后继续完成了训练；它不是这次保存失败的直接触发点。离线环境可沿用 `TRAIN_LOGGERS='["console"]'`。
