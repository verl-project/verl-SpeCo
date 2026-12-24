# 草稿骨干的目标权重初始化

实现仅为 DFlash、DSpark 独立训练的冷启动增加一次性权重复制和可配置的继承参数学习率。支持本地、未量化、标准 RoPE 的 Qwen3 safetensors checkpoint，以及结构兼容的 GQA 草稿模型。模型训练后继续使用现有 hidden 特征、损失、TQ、Mooncake 和推理接口。不再规划 H-Spec、LinearSpec 的目标状态复用。

## 使用

原主训练脚本保持不变，通过已有的末尾参数转发启用功能。配置默认关闭。需要时在原命令后追加参数。

| 配置后缀（training.target_init 下） | 默认值 | 含义 |
|---|---|---|
| enabled | false | 是否在冷启动时继承主模型权重 |
| modules | [attention] | 复制的模块组，支持 qo、kv、layer_norm、mlp |
| layer_map | top | 顶部连续选层，或显式的零起算层号列表 |
| lr_scale | 1.0 | 继承参数相对基础学习率的倍率，必须为有限正数 |

例如，在现有 DSpark standalone 脚本中开启完整 Attention 继承。

```bash
bash examples/run_qwen3-8b_drafter_dspark_separate_training.sh \
  actor_rollout_ref.rollout.drafter.training.target_init.enabled=true \
  'actor_rollout_ref.rollout.drafter.training.target_init.modules=[attention]' \
  actor_rollout_ref.rollout.drafter.training.target_init.layer_map=top
```

仅继承 K/V，并显式指定五层来源时，将上述 modules 参数改为 '[kv]'，layer_map 改为 '[20,24,28,32,35]'。列表长度须与草稿层数一致。冷启动需让 DRAFTER_PATH 保持空值，已有草稿 checkpoint 会优先加载。不传任何 target_init 参数时，保持默认关闭。

单独新增的 A/B 脚本可选用，TARGET_INIT_VARIANT=inherited 默认开启，random 默认关闭。该包装脚本还接受 TARGET_INIT_ENABLED、TARGET_INIT_MODULES 和 TARGET_INIT_LAYER_MAP 环境变量，将其转成原脚本末尾的 Hydra 参数。直接追加的 Hydra 参数优先级最高。原主脚本无需设置这些环境变量。

在现有启动命令后添加 Hydra 参数。

```bash
actor_rollout_ref.rollout.drafter.model_path=null \
actor_rollout_ref.rollout.drafter.training.target_init.enabled=true \
'actor_rollout_ref.rollout.drafter.training.target_init.modules=[attention]' \
actor_rollout_ref.rollout.drafter.training.target_init.layer_map=top
```

默认关闭。modules 支持 attention、qo、kv、layer_norm、mlp。qo 包括 Q/O 投影和 Q norm，kv 包括 K/V 投影和 K norm。layer_norm 对应每层的输入及 attention 后 RMSNorm，mlp 对应 gate/up/down。除所选参数外，其他骨干、融合层与草稿预测头继续使用原始初始化。Embedding 和 LM head 继续沿用原有目标权重加载路径。

top 从目标顶部连续取与草稿深度相同的层。例如目标 36 层、草稿 5 层时，复制零起算的 31–35 层。也可指定显式升序列表，例如 layer_map=[20,24,28,32,35]。该映射与教师 hidden 特征的 target_layer_ids 独立。

已有草稿 checkpoint 优先加载，target_init 不再覆盖其参数。model_path 指向无效目录时会报错。co-train 拒绝开启 target_init 或 target 结构继承。需要继承时先独立训练，再将已有草稿 checkpoint 交给 co-train。FSDP 的跳过加载 rank 继续依赖既有广播流程，此项未做设备验证。

初始化前检查配置、所有被选源参数、形状和浮点类型，通过后才开始写入。支持单文件和索引分片，按需读取选中参数。复制保留原 nn.Parameter 对象，源和草稿分别持有参数存储。config.json 中的 target_init_manifest 记录层映射、参数键、形状、类型、参数量、学习率倍率和源张量 SHA256，并随 save_pretrained 保存。

例如，基础学习率为 1e-4，继承 Attention 使用 1e-5，其他可训练参数使用 1e-4。

```bash
LEARNING_RATE=1e-4 bash examples/run_qwen3-8b_drafter_dspark_separate_training.sh \
  actor_rollout_ref.rollout.drafter.training.target_init.enabled=true \
  actor_rollout_ref.rollout.drafter.training.target_init.lr_scale=0.1
```

倍率仅作用于实际复制的参数，冻结参数不会加入优化器。AdamW 按参数身份分组，日志中的 drafter/lr_default 和 drafter/lr_inherited 分别显示两组学习率；warmup 和衰减同时应用于两组，维持倍率。倍率为 1.0 时沿用原来的单组 AdamW。差分学习率支持 DDP 和保留参数身份的 FSDP2 路径，FSDP2 尚未做 GPU 验证，Muon 与 FSDP1 暂不支持。

checkpoint 中保存的倍率优先，恢复时即使不再启用 target_init，也会按保存的清单重建参数组，再加载优化器与调度状态。新启动参数不会覆盖已有清单中的倍率。没有倍率字段的旧继承清单采用当前配置，默认 1.0。没有继承清单时设置非 1.0 倍率会报错，避免对随机参数应用错误分组。

[A/B 启动脚本](../examples/run_qwen3_target_init_ab.sh) 复用现有 Qwen3-8B DSpark standalone 启动器。分别设置 TARGET_INIT_VARIANT=random 或 inherited，使用相同 MODEL_PATH、TRAIN_FILE 和训练预算启动两个作业。真实质量比较还需固定并核对消费样本、教师版本、anchor 和种子。

```bash
TARGET_INIT_VARIANT=random bash examples/run_qwen3_target_init_ab.sh
TARGET_INIT_VARIANT=inherited bash examples/run_qwen3_target_init_ab.sh
```

## 本地 CPU 验证

独立学习率补充验证覆盖 20 项测试，包括参数归属、无重复遗漏、0.1/0.5/2.0 倍率、默认单组兼容、四种调度器、非法倍率、训练包装模块和正式 DCP 接口的优化器及调度状态恢复。另有八组双进程 Gloo 验证，组合为 DFlash/DSpark × FP32/BF16 × 1.0/0.1 倍率，使用两步 warmup 的 global_cosine 调度。两 rank 更新一致，首步更新与平均梯度参考一致，第 5 步保存后恢复第 6 步的权重、AdamW 状态和学习率一致。八组[结果 JSON](experiments/target_init_lr_cpu_gloo/summary.json)记录实际学习率和权重摘要。

```powershell
uv run --no-project --offline --python D:\Python311\python.exe python -m pytest tests/unit/test_target_init_learning_rates.py -q
```

环境为 Windows、Python 3.11、PyTorch 2.12.0+cpu、Transformers 5.12.1。新增测试 25 项通过，其中单进程 21 项、双进程 Gloo 4 项。既有 test_cotrain_drafter_initialization.py 的 22 项也通过。Ruff 检查和 git diff 空白检查通过。

新增单进程测试覆盖两种后端、单文件/分片、参数隔离、未选择模块保持原值、BF16 复制、显式多层映射、无效映射、缺键、维度错误、头数/RoPE 不兼容、关闭开关、损坏路径、已有 checkpoint 优先以及协调器物化后重载。预检失败时参数保持原值。

Gloo 启动两个独立 CPU 进程，分别测试 DFlash/DSpark × FP32/BF16 autocast。教师为八层小型真实 Qwen3，冻结后提取真实 hidden，草稿为一层 GQA，各 rank 使用不同 token 输入。仅替换需要设备引擎的能力探测，前向、反向、DDP 通信与 AdamW 更新均为真实计算。

- 独立冷启动的两 rank 权重摘要相同。
- 首步 DDP 更新与单进程对两批样本分别计算并平均梯度的参考一致，atol=1e-6、rtol=1e-5。
- 连续训练 5 步后，两 rank 权重逐字节一致，训练损失与可训练参数梯度有限。
- 保存草稿 pretrained 权重以及完整模型/AdamW 状态，通过正式后端重载 pretrained 权重，逐参数一致。
- 将模型和 AdamW 恢复进新的 DDP 实例，第 6 步与连续训练的参数及 AdamW 步数、动量逐字节一致。
- 教师权重摘要保持不变，教师无梯度。

初版结果含各 rank 的六步损失及初末权重摘要，保存于[JSON 结果](experiments/target_init_cpu_gloo/summary.json)。初版使用 torch.save/torch.load 恢复状态；后续双进程测试已改为调用 DrafterBaseTrainer 的生产 DCP 优化器保存、加载接口，在全新模型和空优化器中恢复 AdamW 及调度器状态。模型权重另存为 PyTorch 文件，草稿权重另经 save_pretrained 和正式后端重载。最新运行见[双进程 DCP 测试报告](target_init_cpu_gloo_dcp_validation.md)。

仓库根目录运行以下命令。需要预先安装测试依赖，并将本仓库和上游 verl 放入 PYTHONPATH。上游源码可通过 VERL_SPECO_UPSTREAM_ROOT 指定。

```powershell
$env:UV_CACHE_DIR='D:\workspace\attention-affinity\.uv-cache'
$env:PYTHONPATH='D:\workspace\attention-affinity\.test-deps;D:\workspace\attention-affinity\verl-SpeCo;D:\workspace\verl_spec\verl'
uv run --no-project --offline --python D:\Python311\python.exe python -m pytest tests/unit/test_target_initialization.py -q
uv run --no-project --offline --python D:\Python311\python.exe python -m pytest tests/unit/test_cotrain_drafter_initialization.py -q
```

本次未启动 vLLM/Ray 或执行 GPU、多机、量化、真实大模型训练与服务接受率评估。CPU 测试验证初始化和分布式训练数值行为，尚无数据证明继承权重能改善接受长度或降低训练成本。

另有 test_target_init_script.py 的六项脚本执行测试通过。使用真实 Bash 运行主脚本和 A/B 脚本，以参数记录器替代 Python 训练入口，验证默认关闭、开启继承、自定义模块和层映射、A/B 默认值、显式开关覆盖及末尾 Hydra 参数优先级。测试不启动服务或训练。
