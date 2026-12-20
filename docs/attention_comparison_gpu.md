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

## 8B、4 卡推理 + 4 卡训练、5 epoch 综合入口

```bash
cd /model/ljh/attention-affinity/verl-SpeCo
MODEL_PATH=/nas/disk1/model_inference/Qwen3-8B EPOCHS=5 \
nohup bash examples/attention_comparison/run_qwen3_8b_4plus4.sh \
  > examples/attention_comparison/run_qwen3_8b_4plus4.log 2>&1 &
```

脚本统计原 JSONL 的非空行数 N，按 `MAX_STEPS=ceil(N * EPOCHS / global_batch)`
换算训练预算；当前 global_batch=4×2=8，EPOCHS 默认 5。三组使用相同的预算，
不复制数据文件，不修改 Producer、launcher 或 trainer。原数据循环按需重新
遍历并按原规则洗牌。过滤、请求失败、packing 等会影响真实输入遍历量，因此
EPOCHS 表示按原始数据量折算的名义轮数，并非严格的输入遍历次数。
旧终端里的 MAX_STEPS 会被计算结果覆盖。单组入口仍使用原 step 模式。

推理 GPU 0–3、TP=4；训练 GPU 4–7、每卡 batch=2；packing=true、anchors=512。
抓层按实际模型深度生成。启动时输出原始样本数、全局 batch 和最终 step 数。
训练日志依然显示 step，训练达到该 step 数后执行最终保存。
综合入口强制 `SAVE_INTERVAL_STEPS=0`、`SAVE_FINAL_CHECKPOINT=true`，
即每组仅训练结束时保存一次，中途不保存。

综合入口默认 pending=12、low=8、high=12、vLLM 请求并发=1、输入队列=8、
发布队列=2，隐藏状态 Mooncake 内存段为每客户端 16 GiB。这是已验证配置的
容量绕过方案，未修复 Mooncake 自动淘汰未消费数据的生命周期缺口。
端口仍为 HTTP 8100、Mooncake RPC 51051。输出目录默认
`/model/ljh/speco_experiments/qwen3_8b_时间戳/`，各组日志在其 `logs/` 中。

`run_qwen3_8b_4plus4.sh` 是完整独立入口，不调用 32B 脚本。已有运行环境
只需同步这个入口文件；它仍复用仓库现有的教师启动脚本、三组训练入口和
Mooncake 环境配置。

8B 入口还内嵌 nvidia-smi 显存采样器，默认每秒一次，每组分别生成教师和训练
CSV：`logs/memory_<baseline|mla|mamba>_<teacher|training>.csv`。启动前检查
nvidia-smi 可用；采样覆盖该组训练进程初始化至最终 checkpoint 保存后退出。
使用 `MEMORY_SAMPLE_INTERVAL` 调整周期。采样是整卡实际使用量，采样峰值可能
低于瞬时峰值，不是 draft KV cache 实测；详见 [日志对比说明](attention_log_comparison.md)。
