> 当前范围：`target` 和 `target_init` 仅支持独立训练。co-train 显式选型或加载草稿 checkpoint。Mamba Block 已移除，旧配置明确拒绝。

# 草稿 Attention 选择与 KV 估算

## 从零训练

在 `actor_rollout_ref.rollout.drafter.training` 下选择。`target` 继承主模型的兼容 Attention 结构，也可显式指定与主模型不同的结构。缺省使用 GQA。

```yaml
actor_rollout_ref:
  rollout:
    drafter:
      training:
        dspark_draft_attn: target
        dspark_mla_q_lora_rank: 1024
        dspark_mla_kv_lora_rank: 256
```

| 取值 | 行为 |
| --- | --- |
| `null` 或不填 | 默认 GQA。算法专用字段为空时读取共享 `dflash_draft_attn` |
| `target` | 扫描主模型逐层配置，继承唯一兼容结构及维度。全部未知时警告并用 GQA，已识别却无候选、多候选或同类维度冲突时明确报错 |
| `gqa` | 四种算法均支持，读取旧 GQA 标量维度，可用 `*_num_key_value_heads` 调整 KV 头数 |
| `mla` | DFlash、DSpark 共用 Transformers DeepseekV3Attention 适配层，不扫描主模型的层标签 |

DFlash、DFlash2、DSpark、Domino 分别使用 `dflash_`、`dflash2_`、`dspark_`、`domino_` 前缀，算法专用字段优先，未设置才读共享的 `dflash_` 字段。先选择类型，再解析该类型的参数。显式 `gqa` 会覆盖共享的 `mla`。GQA 的 `sliding_window` 使用相同的前缀优先级。MLA 不支持窗口。DSV4-DSpark 使用独立实现。

| `*_mla_preset` | Q Rank | KV Rank | NoPE | RoPE | V |
| --- | ---: | ---: | ---: | ---: | ---: |
| `default` 或不填 | 1536 | 512 | 128 | 64 | 128 |
| `glm5` | 2048 | 512 | 192 | 64 | 256 |

`*_mla_q_lora_rank` 和 `*_mla_kv_lora_rank` 可独立覆盖，须为正整数。显式 MLA 使用草稿预设，`target` 先继承主模型维度再应用 Rank 覆盖。`target` 不接受 `*_mla_preset`，使用预设时显式选择 `mla`。GQA 不读取 MLA Rank 参数。解析日志记录最终维度及字段来源。

Qwen3 等 GQA 主模型继承 KV 头数和头维度。DeepSeek-V3、GLM-5 系继承 Q/KV Rank、NoPE/RoPE/V 头维度和 RoPE 参数，草稿使用稠密 MLA，不带入稀疏索引。GLM-5.3-Flash 混合配置跳过线性层，仅继承 MLA，主模型 RoPE 为 0 时草稿补 64 维。DSV4 暂无通用亲和类型，`target` 报错，可显式选 GQA 或使用独立 DSV4-DSpark 路径。

结构继承不复制主模型权重，不改变 Transformers DeepseekV3Attention 适配层 实现。可选权重初始化由独立的 `target_init` 控制。

旧 `*_target_aware_attn` 仍可读取并提示迁移。旧 `target` 与正式 `*_draft_attn=target` 执行相同规则，不再对匹配失败静默回退。旧 `mla` 无法读取一致的主模型维度时使用通用预设。新字段优先，显式 `gqa` / `mla` 跳过主模型匹配。

如果初始草稿目录已有 `config.json`，训练后端沿用其中的结构，并对忽略的结构开关给出警告。改变训练开关不会转换已有权重。

脚本入口为 [run_draft_attention_standalone.sh](../examples/run_draft_attention_standalone.sh)。它复用现有独立训练的 Producer/Consumer 流程，支持在线特征或 `DATA_SOURCE=saved_hidden`。

```bash
DRAFT_ALGORITHM=dflash DRAFT_ATTN=mla MLA_PRESET=default \
MLA_Q_LORA_RANK=1024 MLA_KV_LORA_RANK=256 \
bash examples/run_draft_attention_standalone.sh

# 主模型结构继承，不设置 MLA_PRESET
DRAFT_ALGORITHM=dspark DRAFT_ATTN=target \
bash examples/run_draft_attention_standalone.sh
```

同时配置 `MODEL_PATH`、`TRAIN_FILE`、`DRAFT_CKPTS_DIR` 和特征源，详见所复用的脚本。DSpark 的原入口增加 `DSPARK_DRAFT_ATTN`、`DSPARK_MLA_PRESET` 和两个 Rank 环境变量。GLM 示例显式使用 `mla` / `glm5`，可自行覆盖。

## 外部 checkpoint 单向读取

保留 DSpark 外部格式读取，不需要 Speculators 包或仓库，也不提供反向转换。直接读取原始 JSON 中的嵌套投影与 RoPE 参数。若旋转宽度被覆盖，用完整 QK 宽度减 NoPE 宽度恢复并记录日志。外部 `aux_hidden_state_layer_ids` 是 HF/vLLM 的 hidden-state 输出索引，减一得到 SpeCo 的 decoder 层号。两种层号同时存在时必须一致。

不支持的 bias、dropout、激活、缩小词表、窗口方向及 causal 语义会明确报错。MLA 重载时检查骨干与 Markov 权重是否完整且形状匹配，避免随机投影参与续训。embedding 仍由主模型加载，允许按已有规则新建 confidence 头。

## 导出与平台限制

`export_platform` 可设为 `vllm` 或 `vllm_ascend`，留空按设备判断。它只控制独立训练导出。在线训练按实际设备检查推理实现。

DSpark MLA 的 NPU 绑定面向 vLLM-Ascend。GPU 有实验性上游补丁，仅当完整适配模块可导入时启用绑定。两端架构名为 `Glm5DSparkForCausalLM`。需要正数的 Q/KV 压缩维度、交错 RoPE、vanilla Markov 头和匹配的上下文层数。独立训练导出检查配置，实际加载还需要推理环境提供对应模块。导出使用标准的 deepseek_v2 配置类，避免自定义 model_type 无法被 AutoConfig 识别，以及引擎将 deepseek_v3 自动改写成 MTP。MLA co-train 当前明确拒绝，CPU 权重更新协议与派生权重刷新入口已实现，设备在线更新保持关闭。静态推理仍待 NPU 端到端验证。

DFlash MLA 训练已开放，无需 Markov 或 confidence 头，当前尚无 GPU/NPU 部署绑定。保存的架构标为 `DFlashMLATrainingModel`。

缺少平台绑定时，独立训练构建会警告，保存完整训练 checkpoint 和续训信息后继续训练。`runtime_export.json` 记录 `training_only` 和原因。有绑定且配置导出成功时记录 `exported`，仍明确 `inference_verified=false`。其他写入失败仍按未完成 checkpoint 处理。

## 估算每卡草稿 KV

在仓库根目录运行，传入草稿配置文件或含该文件的 checkpoint 目录。

```bash
python -m verl_speco.tools.estimate_draft_kv /path/to/draft/config.json --context-len 32768 --tp 1 4 8 --dtype-bytes 2
```

结果包含一条序列、全部草稿层在单个 TP rank 的逻辑 KV 字节数。默认每个元素 2 字节。GQA 每卡至少保留一个 KV 头。MLA 每卡保存完整的压缩 KV 和 RoPE 分量。窗口估算假定引擎会回收窗口外缓存。实际显存还受分页、对齐、预分配和缓存回收策略影响。

旧 checkpoint 中缺失的新增 Attention 开关与显式 null 等价，不会改变默认续训指纹。KV 工具支持 Speculators 的 transformer_layer_config。窗口估算要求 use_sliding_window 为 true，与训练侧一致。

P1.7 的本地测试范围与运行命令见 [CPU 验证说明](p17_cpu_validation.md)。

v1.5 新接口、两种算法的真实短训及分布式结果见 [P0/P1 验证](p01_attention_training.md)。本地验证工具为 `python -m tools.validate_draft_attention_training --out <新目录>`，生成 checkpoint、优化器状态、逐 token logits 和权重摘要。无需下载主模型或安装推理引擎。

v1.6 的 `target` 继承、真实小型教师与双进程 Gloo 实训见[主模型结构继承验证](target_attention_cpu_gloo_validation.md)。

两卡 Blackwell 上的官方 Qwen3-8B、GLM-5.3 和 DeepSeek-V4 配置检查、BF16/NCCL 训练及 CUDA 算子补测见[GPU 验证记录](target_attention_gpu_validation.md)。原始配置模拟训练与真实 vLLM 推理分别验收。

GPU 实验性补丁、限制和应用方法见 [GPU 适配说明](../tools/vllm_glm5_dspark/README.md)。CPU 的 DSparkMLAReference 仅作数值参考，不用于生产推理。

MLA 更新事务、分桶接收控制流程、缓存失效规则和设备限制见 [P2.2 权重更新说明](p22_mla_weight_updates.md)。实验性两阶段 SHM 发布、调度器暂停/缓存失效及提交 RPC 已接入，当前限定同主机、单发布者拥有全部 worker。GPU/NPU 真实设备验收、NPU 专用在线 loader 和部署侧 worker 重建仍待完成，在线更新保持关闭。

MLA 当前实现及验证边界见 [Transformers 复用说明](mla_transformers_reuse.md)。
