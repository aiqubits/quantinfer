# Qwen3-0.6B x86 F16 KV profile

通过 `quantinfer-cli generate --kv-cache-dtype f16` 显式选择物理 F16 KV；
默认 F32。当前真实模型验收使用 Qwen3-0.6B、F32 权重、native SINGLE-none、
x86_64 Linux。其它模型、权重组合或硬件不计入该 profile 的验收结果。

`KvCache::set_storage(KvStorage::F16)` 仅允许空 cache 切换类型。每层 K/V
实际使用 F16 Vec。启用 CPU SIMD 且支持 AVX2 时，16 个查询头、8 个 KV 头、
头维度 128 的注意力按块转换当前头的数据，尾部逐行解码。其他布局和后端可
复用一对单层 F32 解码缓冲区。append 在修改数据前检查有限 F16
可表示性，超出范围返回错误。分块/重用、clear/clone 和 batch 失败回滚保持一致。

`keys()/values()` 显式返回解码后的 F32 Tensor；旧 `key_values()/value_values()`
仍返回借用的 F32 slice，在 F16 storage 上报错并提示使用解码接口。
`memory_bytes/allocated_bytes/capacity_bytes` 统计 K/V payload；
`workspace_allocated_bytes` 另含 attention scores 和保留的单层解码缓冲。
这些计数不含对象头和 allocator 元数据。MemoryPlan 的 F16 generation 构造器
将 KV 容量减半，并保守计入回退路径的完整单层 F32 解码工作区。CLI 预算使用相同计划。
每块至少四个查询时，以上 GQA 布局另按每个可见位置八个 F32 值预留分数。
超过 4096 个位置时，还为最多八组并发解码各预留两行堆缓冲。
实际进程 RSS 独立测量，不能把 KV payload 减半说成整个进程 RSS 减半。

协议 `tests/fixtures/qwen3-kv/protocol.json` 在首次真实 F16 评分之前提交：
英文、中文历史、thinking 和 2048-token 长输入，F32 对独立参考误差 ≤0.001；
F16 对 F32 的 logits 最大误差 ≤0.05、概率 KL ≤0.0005、Top-10 重合 ≥8。
英文稳定样本保持相同 greedy token/EOS，完整与分块 F16 logits/全部 KV 逐位相同。
F16 KV 加解码工作区的实际分配不超过 F32 的60%；其它输入的跨精度生成 token
允许差异，仍需满足数值质量门槛。

引入分块转换前的本地完整四输入检查通过（448.71秒）：最大 logits 差异0.02163935，
2K 差异0.01092815，KV 加工作区分配为 F32 的53.5722%。该记录只证明所列
数值与 allocation 检查；RSS/性能须由下述独立进程门禁另行验收。

配对脚本固定单核、一对已记录预热及三对交替测量，保留全部样本。每种 storage
必须自行确定性生成四个 token。分别核对两种存储的预填充向量化行数，其余
CPU 调度、配置、输入、权重和二进制须匹配。EOS override 151935 仅维持配对负载，英文另以官方 EOS 151645 验证。
冻结门槛：驻留 RSS 比率 ≤0.98、峰值 RSS ≤1.02、延迟 ≤1.35、吞吐 ≥0.70、
计时最大/最小 ≤1.25。共享主机若不稳定即失败，不自动重试或丢弃样本。

`Qwen3 F16 KV Acceptance` 在相关 PR、手动和每周执行并保留报告、原始日志及
源码/可执行文件/模型/协议摘要。只有数值、分配和进程配对全部通过才接受该 profile。
