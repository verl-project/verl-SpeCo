> 历史验证记录：Mamba Block 实现和启动入口已移除，本文不代表当前支持范围。

# DSpark 三组离线实验 M1～M3

2026-12-17。以下命令均从 verl-SpeCo 根目录执行。使用已安装本项目依赖的 Python 和匹配的上游 verl。若上游只有源码，设置 VERL_SPECO_UPSTREAM_ROOT 指向包含 verl/ 的目录。

## 1. 已交付范围

| 编号 | 代码 | CPU 验证 | 设备验收 |
|---|---|---|---|
| M1 | [三组共用的特征与锚点](../tools/compare_dspark_attention.py)，从零生成 GQA、MLA、mamba2_block 配置，复制共享模块初值 | 合成数据、随机小型 Qwen3、Qwen3.5 均跑通 | 实际权重待测 |
| M2 | [Mamba-2 历史分支与块内 GQA](../verl_speco/models/dflash/draft_attention/mamba2_block.py)，分段扫描、逐步追加、只读预测、固定状态估算 | FP32 输出和梯度对齐，覆盖空前缀、未来扰动、乱序重复锚点及无效块 | GPU、NPU 待测 |
| M3 | [DSpark 训练后端](../verl_speco/backends/dspark_trainer_backend.py)、训练权重保存回读、离线对比 | [两进程 Gloo/DDP](../tests/unit/test_mamba_block.py) 与单进程全批连续两步比较梯度、参数。另有 [JSONL 全流程测试](../tests/unit/test_compare_dspark_attention.py) | GPU、NPU 待测 |

参考 [Speculators DFlash Dense MLA](https://github.com/vllm-project/speculators/blob/83fb3e614429ca216a7554c8ad6cb06c8fe3aa2c/src/speculators/models/dflash/mla.py) 的非对称 Q/K 输入和旋转位置处理。B 复用 [SpeCo 现有 MLA](../verl_speco/models/dflash/draft_attention/mla.py)，未引入 Speculators 运行依赖，也未验证其权重互换。C 是选择性状态写入和独立查询读出的混合变体，不依赖 mamba-ssm 或定制核。

## 2. 本机复现

2026-12-17 在 Windows、Python 3.11 和 CPU 上执行下方 PowerShell 脚本列出的测试集，共 128 项通过，17 条警告，耗时 95.34 秒。覆盖原有 Attention、MLA CPU 与分布式、DSpark 窗口采样及新增测试。另跑合成三组，每组训练和评估各 64 个 token。未运行真实 8B 权重或设备测试。

Windows PowerShell 使用本机路径，执行回归和合成对比。

```powershell
.\tools\run_dspark_m123_cpu.ps1 -Python D:/Python311/python.exe -Upstream D:/workspace/verl_spec/verl
```

仅跑新测试和离线演示可以使用以下命令。Gloo 测试由 pytest 自动 spawn 两个进程，无需 torchrun。

```bash
export OMP_NUM_THREADS=1
export PYTHONPATH="${VERL_SPECO_UPSTREAM_ROOT:-.}:$PWD:${PYTHONPATH:-}"
python -m pytest -q tests/unit/test_mamba_block.py tests/unit/test_compare_dspark_attention.py
python -m tools.compare_dspark_attention --synthetic --out runs/abc-demo
```

合成模式使用 64 维随机特征、随机 embedding 和 LM head，缩小了 MLA 维度。默认两步、两条评估样本、每条四个锚点、块长 8。此模式仅用于检查流程与数值，不据其准确率选择架构。

## 3. 单卡 Qwen3 / Qwen3.5

分别启动 baseline、MLA、Mamba 并冻结对比参数，请使用新增的 [GPU 独立对比脚本说明](attention_comparison_gpu.md)。教师缓存准备和三个训练进程分开，支持任意顺序运行。GPU 仍需设备实测。

输入为本地 Hugging Face Qwen3 或 dense Qwen3.5 模型目录和两个 JSONL 文件。支持 model_type 为 qwen3、qwen3_5_text、qwen3_5。Qwen3.5 的嵌套文本配置用于草稿构建，带视觉模块的 checkpoint 经 AutoModelForImageTextToText 加载，仅调用 model.language_model 提取文本特征。当前不接收图片和视频，也未扩展 MoE。每行一个独立文档，例如下方格式。训练集与验证集分开，分词截断后至少 K+1 个 token。脚本按文件顺序取前 STEPS 和 EVAL_SAMPLES 行，拒绝跨集合完全相同的 token 序列。全篇监督，不自动套聊天模板或过滤 prompt。

```json
{"text":"请解释矩阵乘法的结合律，并举一个两行两列矩阵的具体例子。"}
```

```bash
export TARGET=/models/Qwen3-8B
export TRAIN=/data/train.jsonl
export EVAL=/data/eval.jsonl
export DEVICE=cuda:0
export OUT=runs/qwen3-abc-17
bash examples/run_dspark_m123.sh
```

Qwen3.5 使用相同启动脚本，例如 `TARGET=/models/Qwen3.5-9B OUT=runs/qwen35-abc-17 bash examples/run_dspark_m123.sh`。环境需提供 Transformers 的 Qwen3.5 实现。带视觉模块的 checkpoint 会加载视觉权重，需为其预留内存。草稿仍比较 GQA、MLA 和 Mamba 混合结构，Qwen3.5 主模型的 DeltaNet 混合层保持原结构。

Ascend 在配置好 torch_npu 的环境中用 `DEVICE=npu:0 OUT=runs/qwen3-npu-17 bash examples/run_dspark_m123.sh`。输出目录必须是新目录。以上默认是两步冒烟测试。通过后可增加样本并用不同种子重复。

```bash
for seed in 17 29 41; do
  SEED=$seed STEPS=100 EVAL_SAMPLES=20 ANCHORS=16 MAX_LENGTH=2048 \
    OUT="runs/qwen3-100-$seed" bash examples/run_dspark_m123.sh || exit 1
done
```

- 默认 BLOCK_SIZE=8、LAYERS=2、LR=0.0001、TP=1、每步一条样本。用主模型的冻结 embedding 和输出头，取 5 层 decoder 输出，以及最终归一化后的 hidden 做分布监督。先缓存特征并释放主模型，再串行训练三组。训练采用 AdamW、梯度裁剪 1.0、CE 0.1、L1 0.9、置信度 0.2、vanilla Markov。设备上主模型 BF16，草稿 FP32 权重配 BF16 自动混合精度。CPU 默认 FP32。
- 设备需能单卡加载主模型、单独容纳草稿和 AdamW 状态。基线强制使用稠密掩码以减少对 FlexAttention 编译环境的依赖。显存不足可先调小 ANCHORS 和 MAX_LENGTH。此脚本不做模型分片。
- 缓存包含 token、主模型特征和权重，只保存在本地。Qwen3-8B 的 6 份 BF16 特征每条 2048 token 约 96 MiB，另需为共享权重、初值和三份草稿预留磁盘。长训练先估算空间。
- 三组训练 token 数相同，可训练参数量不同。离线锚点由同一个随机数生成器无放回抽取，只选有完整标签的块。每条样本最多 ANCHORS 个，块可重叠。每组用相同的预选锚点，训练和评估均调用 DSparkTrainingModel。

## 4. 查看结果与限制

| 文件 | 内容 |
|---|---|
| manifest.json | 运行参数、特征层、样本 token 哈希、长度和锚点 |
| train-*.pt、eval-*.pt、shared.pt、common_init.pt | 共用特征、冻结权重以及非 attention 的共享初值 |
| 各组 initial/、checkpoint/、metrics.json | 初始配置、训练模型权重和配置、单组记录。未保存优化器或数据游标 |
| comparison.json | 三组的参数量、逐步 loss、训练秒数、设备峰值分配字节数、评估 token 数、逐位置命中率和离线前缀长度 |

accuracy 是对数据标签的命中率。position_accuracy 是各位置边际命中率。offline_prefix 是从首位置起连续命中标签的平均长度，包含零命中块，使用真实前一 token 条件。它不能代替主模型在线验证的接受长度。train_seconds 包含前反向和优化器更新，不含特征采集、磁盘读写和数据传输。logical_cache_bytes 按两字节 KV/卷积历史和 FP32 状态估算所有层每请求的理论字节，没有测量引擎分配。

原生显式配置开关为 `actor_rollout_ref.rollout.drafter.training.dspark_draft_attn=mamba2_block`，仅从零构建时生效。旧 checkpoint 按自身配置加载。限 DSpark、无窗口，禁止 response window 和 co-train。现已支持 packed documents：按文档分别初始化 SSM 和卷积历史，并排除 padding；见 [packed 训练与显存修复](mamba_packed_memory.md)。C 默认 I=H、P=64、N=64、W=4，每段最多 64 个历史位置，按锚点排序读取后还原顺序，段间保留梯度。只写入同文档锚点之前的主模型特征。块内 GQA 使用相对块首的 0 到 K−1 位置，重复 mask 用可学习的偏移区分。

当前脚本直接使用训练后端的配置构建和训练模型，绕开 Ray、生产者和服务导出环节。P0/P1 已将缺少运行时绑定的 standalone checkpoint 标记为 training_only 并保留训练产物，不再因缺少绑定中断训练；完整 Ray 流程仍待设备验收。请用本页或新增的独立对比脚本做 M3。M4/M5 的调度、引擎状态管理、真实接受长度、吞吐和在线换权都未覆盖。

## 5. Qwen3.5 CPU 模拟验证

2026-12-17 使用本机 Transformers 5.12.1 的真实 Qwen3.5 模型类，测试纯文本和带视觉模块两种 checkpoint 布局。模型随机初始化，hidden_size=64、8 层，其中 6 层 DeltaNet、2 层全 attention，head_dim=32、4 查询头，覆盖总头宽与隐藏宽不同的情形。教师保留 partial RoPE 和 MRoPE 参数。文本提取阶段逐项比较缓存特征与原模型直接前向，要求逐位一致。

每种布局分别完成三组草稿各两步 AdamW 训练、保存重载、两条验证样本评估。每组训练和评估各 64 个有效 token，共 8 个评估块。Qwen3 对照、上述两种布局、新 Mamba 测试（含两进程 Gloo）和原有 Attention 回归共 106 项通过、0 失败、0 跳过，耗时 20.53 秒。模拟只验证流程和数值，实际权重效果及 GPU/NPU 仍待验收。

```bash
python -m pytest -q tests/unit/test_compare_dspark_attention.py -k qwen3_5
```

该命令会在 pytest 临时目录生成教师 checkpoint、JSONL、主模型特征和三组比较结果，无需下载模型。设定 `--basetemp=.pytest_cache/qwen35-simulation` 可以指定结果位置，pytest 会管理并清理该临时目录。
