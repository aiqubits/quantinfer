# Qwen3-0.6B x86 causal attention

Runtime 的 GQA 计算现在经过 `KernelBackend::causal_attention`。默认实现保持原参考行为；CPU SIMD 对独立 QK key 行做 AVX2 向量化，AV 复用已有 ScaledAdd。此批真实模型范围为 Qwen3-0.6B Dense / x86 CPU。

## 后端契约与内存

`CausalAttention` 验证 F32 query、KV 长度、head shape、GQA 整除、因果范围和整数溢出，借用已填充的 F32 KV 前缀。Runtime 继续拥有 KV cache、F16 解码和一条 score workspace。共享 helper 负责因果 mask、GQA head 选择、scale、softmax 与 AV 的 key 顺序，backend 的 QK callback 只能收到当前 query 的因果前缀。

QK 的八个 SIMD lane 分别累加八个独立 key；各 dot 按原 head dimension 顺序、从 `sum::<f32>()` 的 signed-zero seed 累加，使用独立乘法和加法。AV 保持原 key 累加顺序。没有增加完整 attention matrix、线程 scratch 或 attention 线程池；缓存、MemoryPlan、RoPE、量化格式和原验收门槛保持不变。

Avx2/Avx512 全局配置都选择实测 AVX2 QK rows8，AV 使用原有配置支持的 ISA。其它配置使用默认参考实现。CLI `--profile` 的 `cpu_execution.attention_dispatch` 分别报告实际 QK/AV ISA、kernel，以及 scalar softmax 和 attention 线程数1；全局 requested/effective ISA、线程字段继续保留。当前本地实际执行 Avx2，未声称本机执行 Avx512。

## 相位观测

固定模型 revision `c1899de289a04d12100db370d81485cdf75e47ca`，native Q8 产物 SHA256 `f34a14953c3566271001e6396c490e4e68bd08d8105846eeb61890217ab5142d`。协议在 [qwen3-attention/protocol.json](../../tests/fixtures/qwen3-attention/protocol.json)：chunk128、4次 decode forward、每配置1次预热与3次测量，参考/CPU交错顺序固定。

参考相位源码 `70e3551948448c29538a44c6cd1207f9c188a069`，16次观测；配对优化源码 `e1e68a94ac22874a785199396352b6ca3dde6071`，32次观测。下表为三次测量的中位数，不丢弃样本；比值为优化路径/同进程参考路径的完整 forward wall time。

| 配置 | 参考 attention / prefill | 参考 attention / decode | 配对 prefill 比 | 配对 decode 比 |
| --- | ---: | ---: | ---: | ---: |
| 26 token / t1 / F32 KV | 0.81% | 0.73% | 0.9991 | 0.9930 |
| 256 token / t4 / F32 KV | 23.22% | 11.99% | 0.9357 | 1.0002 |
| 2048 token / t4 / F32 KV | 74.68% | 50.10% | 0.7804 | 0.8714 |
| 2048 token / t4 / F16 KV | 75.99% | 43.78% | 0.7574 | 0.8676 |

全部返回 logits、生成 token、28层最终解码 KV 的完整字节摘要一致；独立审计核对了原始报告、顺序、调用数、二进制与输入身份。报告保存摘要，不声称归档未序列化的完整激活数组。F16 观测检查相对于原 F16 路径的一致性，不构成新的 Q8+F16 精度质量认证。

最终 dispatch 源码 `eff3e9ae3615e4b367f560472c4578e7c1d0d618` 移除了未用于本机测量的 QK rows16 分支，统一复用实测 rows8。共享 helper、实际 AVX2 QK、runtime、AV 与完整 harness/protocol 对应字节保持一致；配对计时仍归属于 e1e68a9。

## 最终 CLI 增量对照

另用原 `benches/workload.py`、原预热/3次交错测量和原延迟/RSS/spread/steal门槛，比较最终 eff3e9a 与 attention 前的 SIMD CLI `7f7497a9ca9e3bd7b94f46d8f2297d73d0e3ea33`。后者的 Rust、构建、benchmark 字节与 PR58 head a26b88c 相同。3配置共24个独立进程全部通过，生成 token 一致。

| 配置 | prefill 延迟比 | profile decode 延迟比 | peak RSS 比 |
| --- | ---: | ---: | ---: |
| 26 token / t1 | 1.0099 | 0.9905 | 0.99997 |
| 256 token / t4 | 0.9094 | 0.8881 | 0.99997 |
| 2048 token / t4 | 0.7242 | 0.8171 | 1.00005 |

该 CLI 使用8个生成 token，profile decode 为7次 forward；相位 harness 使用4次 forward，二者绝对时间不能混合。主机为 i7-12700/Linux，affinity 0,2,4,6，非独占、缓存未控制；这些是指定产物/主机上的观测，不推断其它硬件收益。KV 和 score workspace 的分配与参考相同。

## 验证与验收身份

Workspace tests、workspace clippy、SIMD CPU tests/clippy、fmt、46项 benchmark Python 和8项 conformance Python 检查通过；最终 eff3e9a 的 SIMD/ASan 检查另行完成。ASan覆盖 strided key、非对齐、尾行、signed zero、抵消、subnormal与边界拒绝。既有其它 backend 软件/fixture CI 保留。

[本地证据清单](evidence/qwen3-cpu-attention-2026-12/manifest.json)绑定原始相位记录、24个进程的 profile/stdout/process、软件日志、驱动及独立审计。不含模型权重或执行二进制。原固定3c591e6回归、完整15产物/19用例矩阵、公开质量、校准、服务和F16门禁仍按各自协议运行；本地附加观测不能替代远端最终 head 验收。

发布前将 main ff0ea01 合入，唯一额外源码差异为已验证 PR59 的 CI APT 源选择修复；attention 生产、测试与采样协议保持 eff3e9a 字节。远端作业、实际 checkout 和最终合入结果应以 PR 的实际记录为准，不预记成功。首次 Q8 混合构建失败、旧 APT403及历史 Smol GPTQ 失败均保持原结论。
