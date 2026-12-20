# Baseline、MLA 与 Mamba checkpoint 保存对比

2026-12-17。比较范围为当前 attention_comparison 的正式 online standalone / DDP / AdamW 流程。

## 结论

当前没有发现 Mamba 独有的优化器保存分支、重复注册优化器参数、将文档历史状态写入 checkpoint 或恢复后更新不一致的问题。三组使用相同保存和恢复方法，区别主要是参数集合及权重导出格式。Mamba 多出的可训练投影等参数会增加 Adam 状态和权重体积。

服务器 `/nas/disk6` 的实际输出为 16T 已用、仅余 1.0M、使用率 100%。同一次 step 5 留下的两个 `optimizer.incomplete/*.distcp` 文件合计 3,518,036,257 字节（约 3.28 GiB），不是完整 checkpoint 的大小。五步训练已完成，但优化器文件写入失败，尚未执行成功的完整权重导出和完成发布。

空间耗尽已经是本次保存无法完成的明确阻塞，不能靠改序列化格式、降低训练参数或关闭保存解决。恢复足够的可写空间后仍需复测，不能由此排除所有 PyTorch 版本或文件系统问题。baseline/MLA 先前保存成功，也不能证明当前剩余空间足够。

## 调用链与差异

| 阶段 | Baseline（GQA） | MLA | Mamba |
| --- | --- | --- | --- |
| 正式入口 | standalone_common → 原 standalone 脚本 | 同左，设置 MLA attention/rank | 同左，设置 mamba2_block |
| 优化器构造 | build_drafter_optimizer，只选 requires_grad 参数 | 同左 | 同左 |
| 保存入口 | _save_standalone_checkpoint_across_ranks → save_checkpoint | 同左 | 同左 |
| 优化器快照 | _save_optimizer_checkpoint → _DrafterOptimizerState → DCP | 同左 | 同左 |
| DDP 状态来源 | 原 optimizer.state_dict() | 同左 | 同左 |
| 临时文件 | optimizer.incomplete，DCP 管理各 rank shard | 同左 | 同左 |
| 优化器发布 | 写 trainer_state.pt，目录改名为 optimizer | 同左 | 同左 |
| 草稿导出 | 解包 draft_model，save_pretrained 保存完整草稿权重/config | 同左；可用运行时绑定时做 MLA 权重名转换 | 同 GQA，保存 Mamba 参数和配置 |
| 最终发布 | standalone sidecar、数据进度等完成后才设置 complete=true | 同左 | 同左；runtime_export 标为 training_only |
| 优化器恢复 | _load_optimizer_checkpoint → DCP → optimizer.load_state_dict | 同左 | 同左 |

MLA 的权重名转换发生在 pretrained 导出阶段，不会重写 DCP 优化器参数 ID。Mamba 的 training_only 运行时标记与完整训练 checkpoint 保存兼容，不会跳过优化器状态。

实现位置：

- `examples/attention_comparison/standalone_common.sh`
- `verl_speco/backends/optimizers.py::build_drafter_optimizer`
- `verl_speco/trainer/base_trainer.py::_DrafterOptimizerState`
- `verl_speco/trainer/base_trainer.py::_save_optimizer_checkpoint`、`_load_optimizer_checkpoint`、`_save_pretrained_checkpoint_async`、`save_checkpoint`
- `verl_speco/backends/dspark_trainer_backend.py::pretrained_export_weights`
- `verl_speco/trainer/draft_training_loop.py::_finalize_standalone_checkpoint_files`

## 保存哪些状态

三组 AdamW 都对每个已获得梯度的可训练参数保存 step、exp_avg、exp_avg_sq 和参数组超参。冻结 embedding 不进入优化器，但完整 pretrained 草稿权重包含 embedding。冻结的教师 lm_head 不属于草稿优化器。

Mamba 的 SSM state、卷积 history、各文档扫描中间结果由 initial_state / _sequence 创建，是 forward 局部张量，不是 Parameter 或持久 buffer。分块/重计算不会额外复制这些历史到 optimizer.state_dict。Mamba 额外的 in_proj、卷积、a_log、dt_bias、offset、read_proj、norm、out_proj 等是模型参数，其可训练部分需要正常保存 Adam 状态。

同 hidden_size=4096、5 个草稿层的当前默认 Mamba 相对 GQA 增加 255,879,360 个可训练参数：若权重和 Adam moments 为 FP32，完整权重约多 0.95 GiB，两份 moment 约多 1.91 GiB，合计约多 2.86 GiB，不含序列化开销。这是参数结构推算，不是服务器文件实测值。MLA 大小还取决于 Q/KV rank 和头维度。

DDP 每个 rank 在训练时持有优化器副本；DCP planner 负责组织保存，两个 distcp 文件不等于人为把完整优化器多保存一遍。当前项目不手工将每个 rank 的完整 state_dict 各写一套。

## 本地验证与服务器复测

`tests/unit/test_mamba_checkpoint.py` 已扩展为三组 × 默认/retention writer，共 6 项：

1. 用正式 optimizer builder 构造 AdamW，断言参数不重复、恰好覆盖全部可训练参数。
2. 两进程 DDP，在 packed 输入、BF16 autocast、loss 分块下连续训练两步。
3. 断言两个 moment 的元素数各等于可训练参数元素数。
4. 调用正式优化器保存和恢复方法，先清零状态，再精确比较恢复后的全部状态和步数。
5. 比较恢复路径与未中断参考的下一步 loss、更新后权重和优化器状态。

测试覆盖 Mamba 的整层重计算。CPU 小模型测试不能证明服务器大文件写入成功，也不能复现当前已满 NAS 的实际 I/O 条件。完整保存继续启用，未增加权重-only 或跳过优化器的降级路径。

本地 Windows / Python 3.11 / CPU 最终结果：上述三组保存/恢复及下一步更新测试 **6 passed**，耗时 71.26 秒；相关 `test_backend_export.py` 与 `test_explicit_selection.py` **82 项通过**（先前与扩展测试合跑共 88 项通过）。Ruff format/check 和 git diff --check 通过。本次新增/扩展测试与排查文档，没有修改生产保存格式或关闭任何保存阶段。

服务器应先为输出目录恢复足够空间，或将 `EXPERIMENT_ROOT` 指向有足够空间的挂载点，再运行相同三组脚本。单个 checkpoint 要同时容纳完整草稿权重、优化器和附属状态；应为多个 checkpoint 及其他任务并发写入预留余量。不要把 `optimizer.incomplete` 当作可恢复 checkpoint。

```bash
PYTHONPATH="$PWD/tests/unit${PYTHONPATH:+:$PYTHONPATH}" \
python3 -m pytest -q -s tests/unit/test_mamba_checkpoint.py
```

上述服务器测试也可通过 TMPDIR 指向已有充足空间的同一目标挂载点，以检查其实际写入；不要在仅剩 1 MB 的 disk6 上继续执行。
