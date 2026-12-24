# 草稿继承范围与 Mamba Block 移除

当前仅独立训练支持 `*_draft_attn=target` 结构亲和，以及 `target_init.enabled=true` 一次性权重初始化。独立训练的旧 `*_target_aware_attn=target/mla` 别名仍可迁移使用。

co-train 协调器和训练后端均拒绝上述继承请求，启动时给出 standalone 指引。显式 `gqa` / `mla` 继续使用各自参数配置，已有草稿 checkpoint 仍可加载。可先独立训练，再将保存的草稿交给 co-train。显式新字段优先于旧亲和字段。

Mamba Block 的类型注册、模块、block-layout 分支、decoder 重算分支和启动脚本已删除。对显式 `mamba2_block` / `mamba_block`，以及只有旧 Mamba 结构字段的 checkpoint，明确报错，避免静默当作 GQA。实验入口仅保留 GQA/MLA。历史实验报告与绘图读取保留，不能据此启动 Mamba 训练。

[H-Spec/LinearSpec 计划](hspec_linearspec_plan.md)已删去目标 KV、递归状态和末层主干复用方案，仅保留独立训练初始化及随机 GDN 草稿的结构探索。GDN 尚未实现。

验证包含 co-train 启动拒绝、独立训练继承、权重复制与隔离、checkpoint 优先级、差分学习率、四算法 GQA、DSpark/DFlash MLA、packed 损失与梯度、GQA/MLA DCP 保存恢复，以及模型比较和绘图工具。功能回归 287 项通过；独立训练结构/权重继承的两进程 Gloo 验证 12 项通过（233.62 秒）。

GQA/MLA packed 文档与 DCP 覆盖从原 Mamba 测试文件中保留，迁移到 `test_attention_packed_memory.py` 和 `test_attention_checkpoint.py`。本次没有重新运行 GPU/vLLM 验证。
