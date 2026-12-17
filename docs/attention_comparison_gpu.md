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

Mamba 是 mamba2_block 历史状态分支加块内 GQA，目前不支持 packing，因此该组单独设置 packing=false 并打印提示。**Mamba 与默认 baseline 目前不是完全等条件实验。** 要严格保持默认 baseline，需后续实现 Mamba packed-document 状态隔离及边界验证；本次不通过改变 baseline 掩盖该限制。

不使用离线 prepare.sh，不引入 Speculators。在线生成和异步调度不保证逐条数据一致。首次结构对比请不设置 DRAFTER_PATH，因为已有 checkpoint 的结构优先于 scratch attention 选择。已有模型恢复按原脚本机制操作。

本地可检查脚本语法、launcher 参数及 Mooncake 配置生成；本机无 GPU/Mooncake 服务，完整在线设备训练尚未实测通过。
