# P2.2 MLA 权重更新的 CPU 验证

## 当前实现

`DSparkMLAReference` 提供 `begin_weight_update(revision)`，通过 `add_bucket(weights)` 分批暂存参数，再由 `commit()` 提交。也可以通过 `update_weights(weights, revision)` 一次提交。

暂存会复制输入张量，因此传输侧可以在该调用返回后复用源缓冲区。参数名接受训练侧、导出侧和常用训练包装前缀。`fc`、`hidden_norm`、`norm` 的映射与训练 checkpoint 导出共用名称表。

提交要求包含全部可训练参数，检查重复、未知、形状、精度、设备及非有限值，并拒绝旧版本及基于过期版本的事务。校验失败不会改变模型、KV 缓存或已提交版本。可以用 `abort()` 丢弃暂存。

提交前计算新的 `W_UK_T`、`W_UV`、融合上下文 KV 投影及归一化权重，随后原地更新，保持模型参数和派生张量的对象及地址稳定。成功提交会清空旧 KV，并阻止预测，直到调用 `append_context()` 使用新权重重建上下文。若业务确实没有上下文，可以显式追加零长度上下文。意外复制失败会使参考实例失效，需从完整 checkpoint 重建实例。

该事务是 CPU 数值参考实现，会暂存整次更新，不能直接用作大模型设备 IPC 接收器。调用者还需保证更新和推理互斥。

## GPU 补丁中的刷新入口

`tools/vllm_glm5_dspark` 的上游补丁加入 `refresh_after_weight_update(invalidate_cache)`。它刷新各 Attention 的派生权重及融合上下文元数据，然后调用外部缓存失效回调。回调必须真正处理调度器、prefix cache 和活跃请求的缓存状态。仅将 KV 内存置零不能完成这项工作。

`verl_speco/ops/draft_weight_update.py` 提供原地刷新工具，同时包含到生成的上游补丁中。工具保留已有 Parameter、buffer 和直接 tensor 属性的对象、存储和 stride，处理替换对象及重新绑定 `.data`，包括同一分配上的转置视图，遇到结构变化时报错。它要求调用前停止推理，失败后保持停止状态。

此工具也可用于验证直接 tensor 属性形式的 PROLOG 派生权重存储约束，但当前测试使用合成属性，没有执行 Ascend 的 PROLOG_V3 派生算子。

## 分桶接收控制流程

`StreamingWeightUpdate` 补齐设备接收器需要的控制流程，GPU 模型通过 `begin_weight_update(revision, synchronize=..., invalidate_cache=...)` 提供入口。该入口尚未连接 SpeCo 的实际设备 IPC。它直接消费当前桶，不暂存完整模型，也不跨回调保留传输张量。

流程为暂停推理、开始版本更新、逐桶校验和加载、同步、完整性检查、刷新派生权重、同步、使缓存失效、再同步、提交版本。开始调用前必须由外部停止调度与所有模型执行。每桶返回前同步，包括 loader 抛错和部分加载的情况，之后传输侧才可以复用源缓冲区。分桶对象本身不提供更新锁或跨 rank 共识，接收协调器提供下述准备与投票流程。

完整性要求来自 GLM 配置推导的全部源参数名称及形状，覆盖每个 Decoder 层、上下文投影和 norm、Markov 头以及启用的 confidence 头。输入必须是完整未分片参数，精度和设备与上下文投影权重一致。共享且冻结的目标 embedding/LM head 不接受更新。融合 gate/up、Q/KV 投影和复制到融合 context KV 投影的加载结果都需要确认。不能用一个不完整的本次发送列表充当完整模型参数清单。

任何中断、缺权重、重复、加载/同步/刷新/缓存失效失败都不提交版本，并禁用实例。与 CPU 暂存事务不同，此时已有桶可能写入，不能回滚或重试恢复服务，必须重建 worker。成功后继续保留参数对象和存储地址。vLLM 预处理共享权重模式被拒绝，避免其跳过派生权重重算或修改共享分配。

未来接收器调用形式如下，示例中的暂停、同步及缓存失效必须接入真实引擎才能使用。

```python
# Caller has stopped scheduler execution and all graph replay on every rank.
update = model.begin_weight_update(
    revision, synchronize=synchronize_device, invalidate_cache=invalidate_scheduler_cache,
)
try:
    receiver.receive_weights(
        on_bucket_received=lambda weights, _is_last=False: update.add_bucket(weights)
    )
    update.commit()
except BaseException:
    update.abort()
    raise  # Keep serving stopped and rebuild the worker.
```

GPU 模型的 Python 推理入口也会检查更新状态，覆盖 forward、上下文 KV 写入、特征投影、embedding、logits、Markov 和 confidence。该检查不能拦截已经捕获的 CUDA graph 直接重放，因此仍必须由调用方暂停引擎。当前 `online_update=False` 与 IPC 拒绝逻辑保持生效。

## Receiver 协调与跨 rank 准备

`StreamingWeightUpdate.prepare()` 完成完整性检查、派生权重刷新和缓存失效，但保持模型无效且不提交版本。准备后不允许继续收桶。单实例调用 `commit()` 时仍兼容原先的直接提交方式。

`verl_speco/integration/mla_weight_update.py` 的 `receive_mla_weight_update()` 对接 `receiver.receive_weights(on_bucket_received=...)` 回调协议。它先收桶并准备，再调用所有 rank 的 `agree(revision, base_revision, prepared)`，只有一致成功才提交。收桶或准备失败的 rank 也会参加失败投票，原始错误会继续抛出。投票失败或异常会使实例失效，不更新版本。

`gloo_revision_agreement()` 使用真实 Gloo `all_gather_object` 比较全部 rank 的版本、基础版本和准备结果。它要求已初始化且设有有限超时的 Gloo 进程组，可用于 CPU 控制面验证。它不替代 GPU/NPU TP 通信组，也没有实现进程崩溃后的恢复或持久化分布式提交。若进程丢失或某个 worker 提交后退出，外部发布者必须保持整个引擎暂停并重建 worker，不能仅依据一个 rank 的成功恢复推理。

Worker 的 `_speco_receive_mla_draft_weights()` 为早期 CPU/Gloo 接收接口，检查 worker 与模型基础版本一致。设备接入使用下述独立的两阶段 RPC，原有 GQA `update_draft_weights_from_ipc()` 对 MLA 的拒绝保持生效。

## 两阶段设备发布入口

`verl_speco/integration/mla_publish.py` 新增发布端协调器及 Worker 会话。显式入口为 `await adapter.update_draft_weights(weights, mla_revision=revision, timeout_s=300, bucket_mb=64)`。它不修改目标模型 `global_steps`。现有自动 co-train 调用和 `online_update=False` 不变。

该实现要求同主机、一个发布者拥有整个 server 的全部 worker，输入为可重复迭代的完整未分片可训练权重（dict/list/tuple）。不支持用一次性生成器依次向多个 worker 发送。跨主机 SHM、现有多 adapter 并发发布不在该入口支持范围内。

1. `mla_update_preflight` 检查模型、单调版本、待提交会话和实现能力，返回各 rank、基础版本及独立 IPC 通道。只有引擎类声明 `supports_speco_mla_online_update=True` 才能继续。随仓库提供的实验性 GPU 类仍为 false，NPU 类尚未提供该协议。
2. HTTP server 的 `speco_pause_mla_update` 关闭请求准入，直接调用引擎 `pause_generation` 并等待已有请求退出。不使用可能吞掉错误的通用 abort 返回值。缺失必要接口会失败。
3. `prepare_mla_weights_from_ipc` 使用实际 verl `BucketedWeightReceiver` 收 SHM 桶，设置接收/发送超时及 LINGER=0，并调用设备同步和 `prepare_weights()`。刷新完成后保持模型无效，不提交版本。发布者逐通道发送，限制同时暂存的桶数量，ACK 等待有截止时间。
4. 发布者校验所有 rank 的准备回执、基础版本及新版本一致，随后调用 `speco_clear_mla_cache`。引擎必须确认 `reset_prefix_cache(reset_connector=True)` 成功，才允许继续。该 API 不兼容的引擎版本会失败，不能静默降级。
5. `commit_mla_weight_update(cache_invalidated=True)` 确认缓存 epoch、完成同步、提交版本并记录权重来源。收齐全部提交回执后调用 `speco_resume_mla_update`，恢复引擎并重新开放请求准入。
6. 暂停尝试之后的失败、超时或回执不全会尝试 `abort_mla_weight_update` 禁用所有可达模型，发布者设置 `recreation_required`，禁止再次发布，不恢复生成。已经提交的可达 worker 也会被禁用。预检阶段拒绝不触碰正在服务的模型。无法到达的 worker 必须由外部部署监督器结束并重建；本仓库没有接入部署系统的自动重建 API。

总发布过程和失败清理有有限等待时间，但异步超时无法抢占挂死的原生设备调用。源程序已接入设备 API，当前测试仍只使用 CPU/接口替身，没有执行真实 SHM、Ray 服务、GPU/NPU 同步、图重放或 Ascend PROLOG 刷新。因此本节为有能力门槛的实验性实现，不能据此标记 P2.2 双平台验收完成，也不能直接开启自动 co-train。

### NPU 的具体阻塞

核对的 [Ascend GLM DSpark 源码](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/glm5_dspark.py) blob 为 `a599a37210a4046261dfe10b7c041136ff8fba09`。它的 `load_weights()` 每次根据本批权重重设 `has_own_embed_tokens`、`has_own_lm_head` 和 `enable_confidence_head`。因此不能直接以训练侧分桶多次调用这个冷加载入口，需要单独的在线 loader，保持这些拓扑标记不变。

[Ascend MLA 刷新实现](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/mla_v1.py) blob 为 `10be3b474e2043b47df8b277ef993dbb96931c86`，已包含派生 BMM 和私有 PROLOG 权重的刷新逻辑，但依赖 NPU 的格式转换、NZ 存储和算子环境。CPU 测试没有验证这些行为。NPU 专用在线 loader、实际 TP 分片/格式加载、PROLOG 刷新及图重放仍需在对应源码与 NPU 环境中接入、验收，当前未声明在线更新能力。

接收器中途出错时，其他 rank 可能仍在等待传输，因此真实调用方还必须提供传输失败传播及有限超时。新增 Gloo 测试在第一桶后注入中断、进程退出和停止响应，验证存活端能有界退出。测试将张量传输与版本投票放在独立进程组，避免中断后的不同 collective 在同一个组中混淆。这些结果不涵盖 SHM/CUDA IPC 的断连处理。

## 设备限制

GPU 和 NPU 的 `online_update` 仍为 false。训练构建检查继续拒绝 MLA co-train。旧 IPC 方法拒绝 MLA，新两阶段方法要求硬件验收后的引擎能力声明，避免误入 GQA 的内部模型加载路径。

尚未验证真实 vLLM/Ascend 权重加载、TP 切分、异步设备同步、图捕获和调度器缓存失效。不能据此开启生产热更新。

## 测试

`tests/unit/test_p22_mla_weight_update.py` 使用实际小型 DSpark MLA 模型，覆盖小维度及 GLM 零 RoPE 补偿配置。连续两次更新后，与完整重载比较派生权重、稠密 Attention、Markov logits 和置信度输出，同时检查原有参数和派生权重地址。

失败场景覆盖缺失、重复、未知、形状或精度错误、非有限值、过期版本、外部参数修改、提交复制故障和缓存失效回调失败。

`tests/unit/test_p22_streaming_weight_update.py` 追加分桶控制流程测试。用实际 DSpark 小模型和 GLM 头维度执行 A → B → A 三次流式更新，与冷加载比较全部参数、派生权重、logits 和 confidence，检查参数地址及源缓冲区可复用。另覆盖单层/多层参数清单、融合权重确认、每个同步阶段的失败、传输中断、重复版本、失败后禁止服务和预处理共享权重拒绝。GPU 接口测试仍使用引擎替身，没有执行真实 vLLM loader、TP 分片或 CUDA 算子。

`tests/unit/test_p22_mla_receiver.py` 执行两个真实 Gloo 进程，广播小型 Linear 模型参数，覆盖 A → B → A、单 rank 缺参数、加载失败、缓存失效失败、版本或基础版本不一致，以及接收回调报错。两端均验证失败时版本不变且禁止服务。它验证接收与共识协议，未模拟 MLA TP 分片。另在 CPU 上执行实际 Worker 接收方法，检查只有完整提交后才记录运行时版本。

`tests/unit/test_p22_mla_publish.py` 追加两阶段发布、暂停错误、缺权重、传输/准备/缓存失效失败、提交回执不全、超时和错误缓存确认等测试。在 CPU 上执行实际 HTTP 生命周期、Worker IPC 准备/提交及逐通道发布方法，设备、Ray 和传输接口使用替身。单独检查默认引擎能力门槛仍关闭。

`tests/unit/test_p22_mla_gloo_lifecycle.py` 将真实 DSpark MLA 模型接入 Gloo 张量传输和接收协调器。两个 rank 各持完整模型，依次测试小维度与 GLM 头维度（目标零 RoPE 补为 64）的 A → B → A。每次暂停、逐桶收权、刷新派生权重、清除旧上下文、投票、收齐提交回执后恢复，并重建上下文。对照冷加载检查全部参数、派生张量、logits、confidence，以及对象、地址和 stride 稳定性。每桶返回后立即覆盖源缓冲区。暂停和恢复由 CPU 引擎替身提供，没有执行真实 vLLM 调度器或 MLA TP 分片。

故障场景包括单 rank 缺最后一桶、第一桶之后抛错、子进程直接退出，以及接收端停止响应。故障模型使用真实小型 MLA，失败时检查版本不变、保持暂停、预测被拒绝。进程启动 rendezvous 超时为 45 秒，与故障数据组的 4 秒超时独立；控制组超时为 8 秒。存活端更新耗时要求小于 30 秒，不包含 Windows 启动 Python/导入模型的时间。停止响应端由父进程在观察到另一端失败后释放，退出进程由父进程监督回收。

本机测试曾在销毁超时 Gloo 组时观察到 Windows 原生进程异常。中断、退出及停止响应场景按 fail-stop 方式测试：存活进程先完成版本和禁用状态断言、刷新结果队列，然后直接退出，父进程检查结果与退出码。这里验证的是故障后停止并重建 worker 的策略，没有验证损坏通信组的正常销毁、原地恢复或重新服务。缺桶场景的通信组未损坏，仍正常清理。设备运行时还需落实对应的 worker 监督和重建流程。

源参数到融合权重的确认规则核对了 [vLLM AutoWeightsLoader](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/utils.py)，2026-12-16 blob 为 `aba1f3e3ad5299b4d72f5f6a8fdf7287d3bc95ab`。预处理共享权重限制来自 [K3 MLA 刷新逻辑](https://github.com/vllm-project/vllm/blob/main/vllm/models/kimi_k3/nvidia/mla.py)，blob 为 `1fff6be4057bc6d047de55f39f9d879264eaff4b`。

```powershell
$env:OMP_NUM_THREADS = "1"
uv run --no-project --python D:/Python311/python.exe python -m pytest -q tests/unit/test_p22_mla_receiver.py tests/unit/test_p22_streaming_weight_update.py tests/unit/test_p22_mla_weight_update.py tests/unit/test_p21_mla_reference.py tests/unit/test_p21_gpu_adapter.py
```

真实 MLA 多进程数值与故障测试可以单独运行，避免重复启动全部分布式测试。

```powershell
$env:VERL_SPECO_UPSTREAM_ROOT = "D:/workspace/verl_spec/verl"
$env:OMP_NUM_THREADS = "1"
uv run --no-project --python D:/Python311/python.exe python -m pytest -q tests/unit/test_p22_mla_gloo_lifecycle.py
```

如未安装上游 verl，需要将 `VERL_SPECO_UPSTREAM_ROOT` 指向本地源码。

2026-12-16 加入 Receiver 协调与 Gloo 投票后的 CPU 数值及相关运行时回归结果为 506 项通过、2 项跳过、无失败，报告位于 `.pytest_cache/p22_receiver_regression.xml`。跳过项分别需要 zmq 和 CUDA/NPU。Ruff 检查、格式检查和 git diff --check 通过。更新后的上游补丁在独立 Git 目录中的源码副本上成功检查并实际应用，6 个 Python 文件通过语法编译，且其中的更新控制器与 SpeCo 源码一致。没有安装或启动真实引擎。

随后新增的真实 MLA + Gloo 生命周期测试已全部验证通过。最终分别运行数值/缺桶场景（2 项通过，报告 `.pytest_cache/p22_gloo_numerical.xml`）及中断/进程退出/停止响应场景（3 项通过，报告 `.pytest_cache/p22_gloo_faults.xml`）。新增文件的 Ruff、格式检查和 git diff --check 通过。本轮仅增加测试与说明，未重复运行前述 506 项回归，也未开启设备在线更新。

接入两阶段发布后重新运行完整相关回归（包含真实 MLA Gloo 生命周期），结果为 524 项通过、2 项跳过，报告 `.pytest_cache/p22_final_regression.xml`。最后修正预检拒绝不禁用现有模型的行为，并新增保护测试后，发布与运行时专项回归为 218 项通过、1 项跳过，报告 `.pytest_cache/p22_publish_final.xml`。Ruff、格式检查和 git diff --check 通过。更新后的上游补丁在独立目录实际应用，6 个 Python 文件编译通过，派生权重工具与 SpeCo 源文件一致。
