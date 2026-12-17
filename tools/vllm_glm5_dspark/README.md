# 实验性 GPU GLM DSpark 适配

此目录提供上游 vLLM 补丁源码及补丁生成器。它没有安装进本机 vLLM，也没有经过 GPU 验收。

实现基于 [Kimi K3 DSpark](https://github.com/vllm-project/vllm/blob/main/vllm/models/kimi_k3/nvidia/dspark_mla.py) 和 [K3 MLA](https://github.com/vllm-project/vllm/blob/main/vllm/models/kimi_k3/nvidia/mla.py)。2026-12-16 核对的 DSpark 文件 blob 为 `8b3118b25f638f090e11d3416e32133c8d7d7319`，registry blob 为 `79e20ee2030a76e4190526a3fde69eb1a2a77d59`。生成器会检查修改位置，遇到接口不匹配时停止。

## 改动

- 在 K3 结构中加入 Attention、DecoderLayer、Model 的类选择入口，保持原有默认类。
- 注册独立架构 `Glm5DSparkForCausalLM`，继承原生 DSpark speculator 接口。
- 上下文投影输入宽度按 `target_hidden_size * num_context_layers` 计算，避免将主模型总层数误当辅助层数。
- 用普通 PyTorch 操作替换新 token 和分块上下文 prefill 的 K3 专用拼接算子，支持 GLM 的 QK 256、V 256 头维度。prefill Attention 仍交给 vLLM backend。
- 保留 K3 的压缩 KV 缓存、decode 路径及辅助特征写入接口。
- 处理 `fc`、`hidden_norm`、`norm` 名称映射，继续使用原生 stacked 权重加载与 context KV 权重复制。
- 补齐词表和 RoPE 默认值，保留 SpeCo 的 confidence-with-Markov 拓扑。
- GLM 草稿默认独立使用 `auto` KV 精度，避免继承主模型的压缩缓存布局。

## 当前支持范围

初版用于静态推理，要求 vanilla Markov 头、交错 RoPE、完整目标词表，以及与目标模型相同的 embedding/LM-head 宽度。支持未量化草稿权重及 `auto`、`bfloat16`、`float16` 草稿 KV 精度。

FP8 等量化缓存、量化草稿权重、缩减词表的 `d2t/t2d` 映射、不同 embedding 宽度、上下文并行尚未实现，会明确报错。设备在线热更新保持关闭，CPU 更新协议和派生权重刷新入口见 [P2.2 说明](../../docs/p22_mla_weight_updates.md)。设备端可能还有兼容问题，不能据 CPU 测试宣称 GPU 推理已跑通。

## 应用方式

在准备好的 vLLM 源码 checkout 中先检查并应用 `vllm-glm5-dspark.patch`，随后按该 checkout 的正常流程构建和安装。以下命令在 vLLM checkout 根目录执行，将补丁路径替换为本目录的绝对路径。

```powershell
git apply --check D:/workspace/attention-affinity/verl-SpeCo/tools/vllm_glm5_dspark/vllm-glm5-dspark.patch
git apply D:/workspace/attention-affinity/verl-SpeCo/tools/vllm_glm5_dspark/vllm-glm5-dspark.patch
```

也可以从兼容的本地 vLLM checkout 重新生成补丁。在 SpeCo 根目录执行，生成器只读取上游 checkout。

```powershell
uv run --no-project python tools/vllm_glm5_dspark/build_patch.py /path/to/vllm
```

SpeCo 在实际 GPU 适配模块可导入时才返回实验性 GPU MLA 绑定。未安装补丁时仍会拒绝 GPU MLA 导出和加载。模块导入还会检查完整 K3 扩展入口，避免只复制新模块却继续调用原始 K3 Attention。在线训练始终受 `online_update=False` 限制。

## 本地验证

本轮 CPU 数值和运行时兼容性回归为 316 项通过、1 项跳过。生成的补丁已在本地上游源码副本上实际应用，更新后涉及的 6 个 Python 文件通过语法编译。未安装或启动真实 vLLM 引擎。

`tests/unit/test_p21_mla_reference.py` 对实际 DSpark 模型比较稠密 Attention 与压缩缓存推理，覆盖上下文分块追加、回滚、重复投机、Markov logits、GLM 维度、零 RoPE 补偿、多层和 YaRN。

`tests/unit/test_p21_gpu_adapter.py` 在 CPU 上执行适配器实际 prefill 方法的算术，使用引擎接口替身提供 metadata、缓存写入和 Attention backend，比较新 token 和分块上下文合并后的结果。它没有实例化真实 vLLM 模型，也没有执行 CUDA decode 算子。

```powershell
$env:OMP_NUM_THREADS = "1"
uv run --no-project --python D:/Python311/python.exe python -m pytest -q tests/unit/test_p21_mla_reference.py tests/unit/test_p21_gpu_adapter.py
```

设备验收还需覆盖实际权重加载、prefill/decode 混合批次、分页 KV 写入和回收、不同 TP、图捕获，以及与 CPU 数值参考的对比。

补丁中的刷新工具和分桶控制器使用与 SpeCo 同一份 draft_weight_update.py 源码生成。`begin_weight_update` 提供开始、收桶、提交和中断入口，完整参数清单由 GLM 配置推导。它在每桶加载后调用外部同步函数，完整刷新和缓存失效成功后才提交版本。失败后要求重建 worker。它还没有连接 SpeCo 设备 IPC，暂停调度器、停止图重放、真实设备同步、跨 rank 协调和调度器缓存失效必须由将来的设备调用方提供，在线训练保持关闭。详见 [P2.2](../../docs/p22_mla_weight_updates.md)。
