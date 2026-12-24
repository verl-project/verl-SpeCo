# 默认在线 standalone + Mooncake 三组实验

baseline 直接复用原 `examples/run_qwen3-8b_drafter_dspark_separate_training.sh` 默认训练配置：在线 Producer/Consumer、DDP、packing=true、原学习率/损失/调度/checkpoint 参数。不再注入 saved_hidden、关闭窗口或改变 seed/loggers 的对比配置。

三组共用 Mooncake 链路：教师隐藏状态使用 SpecoMooncakeHiddenStatesConnector，TQ 使用 MooncakeStore。原教师服务脚本已支持 SPECO_VLLM_HIDDEN_STATES_STORE=mooncake；未指定时仍保留其原文件模式。

## 启动

先在项目环境准备好 CUDA PyTorch、vLLM、Ray、TransferQueue、Mooncake 和 hs_connectors。以下为单机 TCP 示例，需先启动可达的 mooncake_master（默认 127.0.0.1:50051，按安装版本的启动配置监听该地址）。脚本使用现有 launcher 的 master 预检查，不自动启动或假定服务已就绪。

教师终端，从仓库根目录执行：

```bash
export MODEL_PATH=/models/Qwen3-8B
export SPECO_TQ_MOONCAKE_MASTER=127.0.0.1:50051
VLLM_DEVICES=0 VLLM_TP=1 bash examples/attention_comparison/start_teacher.sh
```

训练终端：

```bash
export MODEL_PATH=/models/Qwen3-8B
export TRAIN_FILE=/data/train.jsonl
export SPECO_TQ_MOONCAKE_MASTER=127.0.0.1:50051
export SPECO_VLLM_ENDPOINTS='[http://127.0.0.1:8000/v1]'
export TRAIN_DEVICES=1,2
export TRAIN_GPUS=2
export EXPERIMENT_ROOT=/checkpoints/attention-comparison

bash examples/attention_comparison/train_baseline.sh
bash examples/attention_comparison/train_mla.sh
bash examples/attention_comparison/train_mamba.sh
```

教师和训练的 Mooncake master、metadata、protocol 配置必须一致，均由 mooncake_env.sh 提供。跨机器请改用双方可达地址并按网络配置 local_hostname；RDMA 环境需显式配置协议和 device_name。不要使用同一块 GPU 同时放教师与训练进程。

默认教师输出层 [1,9,17,25,33,36]，训练辅助层 [1,9,17,25,33]；其他主模型需同步调整两侧的隐藏层设置。原训练日志默认 console+swanlab，可按原脚本要求配置 SwanLab。训练参数仍用原环境变量覆盖，如 MAX_STEPS、BATCH_SIZE_PER_GPU、LEARNING_RATE、DSPARK_NUM_HIDDEN_LAYERS，三组保持同一环境。

## 对比边界

baseline 保留原默认 GQA（draft_attn=null），MLA 只切换 attention/preset/ranks；两组沿用原 packing=true 等训练设置。输出目录和实验名称分别区分。MLA 默认 preset=default，可用 MLA_PRESET、MLA_Q_LORA_RANK、MLA_KV_LORA_RANK 覆盖。

Mamba 是 mamba2_block 历史状态分支加块内 GQA。三组现在统一沿用 packing=true、DSPARK_NUM_ANCHORS=512、BATCH_SIZE_PER_GPU=4。Mamba 按 document_ids 分文档扫描，每篇文档重新初始化 SSM 状态和卷积历史，不读取其他文档或对齐 padding。512 是每个 packed row 的锚点预算，与原 baseline 的语义一致；不再为 Mamba 强制关闭 packing。

三组使用相同的 DSPARK_LOSS_CHUNK_SIZE=256，将全词表 CE、Markov bias 和分布损失按监督位置分块并在反向重计算。这只改变执行方式，不减少样本、锚点、词表或损失项；各块先累计加权损失和分母，再按原目标归一化。Mamba 另对整个 decoder layer 重计算，包括历史投影、块内 GQA、读出和 MLP。不要将此变量与 DSPARK_NUM_ANCHORS 混淆。DSPARK_LOSS_CHUNK_SIZE=0 是用于 loss/梯度对照的未分块参考路径，不建议用于正式大模型训练。

修复说明、本地数值验证与设备复测命令见 [Mamba packed 训练与显存修复](mamba_packed_memory.md)。Mamba 仍只支持独立训练，不支持 response-window sampling 或 vLLM 服务绑定。

不使用离线 prepare.sh，不引入 Speculators。在线生成和异步调度不保证逐条数据一致。首次结构对比请不设置 DRAFTER_PATH，因为已有 checkpoint 的结构优先于 scratch attention 选择。已有模型恢复按原脚本机制操作。

本地可检查脚本语法、launcher 参数及 Mooncake 配置生成；本机无 GPU/Mooncake 服务，完整在线设备训练尚未实测通过。

## 8B 综合入口：默认两卡推理 + 两卡训练、20000 步

```bash
cd /model/ljh/attention-affinity/verl-SpeCo
MODEL_PATH=/nas/disk1/model_inference/Qwen3-8B MAX_STEPS=20000 \
nohup bash examples/attention_comparison/run_qwen3_8b_4plus4.sh \
  > examples/attention_comparison/run_qwen3_8b_4plus4.log 2>&1 &
```

8B 综合脚本默认每组训练 20000 步，使用 `MAX_STEPS` 覆盖。不再按 EPOCHS
换算，不生成额外数据文件。三组沿用原数据循环、过滤和洗牌规则。

脚本保留历史文件名 `run_qwen3_8b_4plus4.sh`，现在默认推理 GPU 4、5，
各一个 TP=1 的完整 teacher（HTTP 8100、8101）；训练 GPU 6、7，
每卡 batch=2、全局 batch=4；packing=true、anchors=512。
支持用 `VLLM_DEVICES`、`VLLM_TP`、`TRAIN_DEVICES`、`TRAIN_GPUS` 覆盖；
如需原 4+4 配置，显式设置 `VLLM_DEVICES=0,1,2,3 VLLM_TP=4 TRAIN_DEVICES=4,5,6,7 TRAIN_GPUS=4`。
两个 TP1 teacher 默认全局请求并发=2、每服务并发=1，训练端同时配置两个地址。
抓层按实际模型深度生成。启动时输出实验组、全局 batch 和最终 step 数。
训练日志依然显示 step，训练达到该 step 数后执行最终保存。
综合入口强制 `SAVE_INTERVAL_STEPS=0`、`SAVE_FINAL_CHECKPOINT=true`，
即每组仅训练结束时保存一次，中途不保存。

综合入口默认 pending=12、low=8、high=12、vLLM 请求并发等于服务数、输入队列=8、
发布队列=2，隐藏状态 Mooncake 内存段为每客户端 16 GiB。这是已验证配置的
容量绕过方案，未修复 Mooncake 自动淘汰未消费数据的生命周期缺口。
端口仍为 HTTP 8100、Mooncake RPC 51051。输出目录默认
`/model/ljh/speco_experiments/qwen3_8b_时间戳/`，各组日志在其 `logs/` 中。

`run_qwen3_8b_4plus4.sh` 是完整独立入口，不调用 32B 脚本。已有运行环境
只需同步这个入口文件；它直接复用仓库原有 teacher 和 standalone 训练脚本，
使用与三组包装脚本一致的结构选择。Mooncake 模式继续读取 Mooncake 环境配置。

综合入口支持 `TRANSFER_BACKEND=mooncake|file`，默认保留 `mooncake`。
`file` 模式不启动 Mooncake master，也不要求存在该命令；teacher 使用
`ExampleHiddenStatesConnector`，隐藏状态放在本次输出目录的
`teacher_hidden_states/service-0/`、`service-1/`（每服务独立目录），训练端使用同机共享文件和 TQ SimpleStorage。
文件传输仍是在线 standalone 训练，不修改 Python 框架。输出目录应位于本地 SSD，
并保持对所有训练进程可见；脚本不会自动清空隐藏状态目录。

跳过 baseline、用文件传输分别训练 MLA 和 Mamba 20000 步：

```bash
cd /model/ljh/attention-affinity/verl-SpeCo
MODEL_PATH=/nas/disk1/model_inference/Qwen3-8B \
TRAIN_FILE=/nas/disk6/xyr/speco_paper/data/opb-cmb_zh-mix-qwen3-8b.jsonl \
TRANSFER_BACKEND=file RUN_KINDS="mla mamba" MAX_STEPS=20000 \
MEMORY_SAMPLE_INTERVAL=1 \
nohup bash examples/attention_comparison/run_qwen3_8b_4plus4.sh \
  > examples/attention_comparison/run_qwen3_8b_file_mla_mamba.log 2>&1 &
```

两种模式保持相同训练参数、最终保存和显存采样。文件模式启动输出必须包含
`Transfer: backend=file hidden_states=file TQ=SimpleStorage`。由于后端影响吞吐，
正式性能比较需让三组使用同一种传输模式。本地只验证脚本语法和配置分支，
文件模式的 GPU 在线长训仍需在运行设备验证。

8B 综合入口强制导出 `MC_TCP_ENABLE_CONNECTION_POOL=0`，让新启动的教师和
本地训练进程继承，避免跨实验复用 TCP 连接池。此为连接生命周期问题的绕过
验证配置，未修改框架或 Mooncake 实现；设备上的实际效果仍需运行验证。
默认 `RUN_KINDS="baseline mla mamba"`。要跳过已完成的 baseline，使用：

```bash
MODEL_PATH=/nas/disk1/model_inference/Qwen3-8B \
RUN_KINDS="mla mamba" MAX_STEPS=20000 MEMORY_SAMPLE_INTERVAL=1 \
nohup bash examples/attention_comparison/run_qwen3_8b_4plus4.sh \
  > examples/attention_comparison/run_qwen3_8b_mla_mamba.log 2>&1 &
```

也支持 `RUN_KINDS=mla,mamba`；按给定顺序执行。空列表、未知或重复名称会在
服务启动前报错。每组单独训练 20000 步并仅在结束时保存，显存采样仅为选中组
生成对应文件。默认创建新输出目录，不影响已有 baseline checkpoint 和日志。

8B 入口还内嵌 nvidia-smi 显存采样器，默认每秒一次，每组分别生成教师和训练
CSV：`logs/memory_<baseline|mla|mamba>_<teacher|training>.csv`。启动前检查
nvidia-smi 可用；采样覆盖该组训练进程初始化至最终 checkpoint 保存后退出。
使用 `MEMORY_SAMPLE_INTERVAL` 调整周期。采样是整卡实际使用量，采样峰值可能
低于瞬时峰值，不是 draft KV cache 实测；详见 [日志对比说明](attention_log_comparison.md)。
