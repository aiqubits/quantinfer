# Qwen3 推理期间的堆分配审计

`qwen3_memory_audit` 是单独的测试进程，以包装 System allocator 的计数器记录
Rust 请求的存活字节及高水位。unsafe 仅用于此测试的 GlobalAlloc 转发；Core、
Kernel、Runtime 和生产二进制的 allocator 不变。计数包含 Tensor/Vec/Arc 等
经过 Rust allocator 的临时分配，不仅是缓存 API 暴露的保留容量。

`tests/fixtures/qwen3-memory/protocol.json` 固定了 F32 native SINGLE-none
的文件摘要、F32 KV、x86_64 Linux 和单线程。26 token 英文输入按 26、7、1
分块，2048 token 输入按 32、64、128 分块。加载模型、参考数据和创建空 cache 在窗口外，
prefill、teacher-forced decode 和释放最后 logits 在窗口内。每个 workload 再清空
cache 重复一次，基线加回已保留的 KV/attention 容量，避免复用缓存使结果虚降。
两次均核对独立参考 logits、greedy token 和完整 KV 状态。报告中每层的键、值
各有一份 SHA-256 摘要，覆盖实际序列中的所有 F32 小端字节。长输入的两个
新分块还必须逐层匹配同一进程的 32 行结果。哈希计算在测量窗口外执行。

在 AVX2 和 AVX‑512 上，`ordered_gqa_rows` 仅统计提示词中有序 SIMD 内核
完成的行数，`wide_gqa_rows` 是其中由 AVX‑512 宽内核完成的部分。三组长输入
均需完成 2048 × 28 行。可见前缀达到 128 后，AVX‑512 的 32、64、128 行
分块须分别命中宽内核 1952 × 28、1984 × 28 和 2048 × 28 行。F32 每个工作
线程的独立分数区从 8 列扩到 16 列，最多两个线程。多个分块共享键值时仍按原有
每工作线程 2 MiB 预算逐步减少同时处理的分块数量。
单块 26 token 每层有 24 行命中，其余两种短分块不命中预填充分块内核。
手动执行 `qwen3-memory.yml` 时可指定 `avx2_only=true` 验证窄内核。
此时缺少 AVX2 会直接失败。默认仍按主机能力选择指令集。

实际请求峰值须小于非权重 generation MemoryPlan 加固定 64 KiB 元数据余量；
结束时存活分配与 KV/工作区容量计数的差值也不得超过该余量。失败结果保留在
JSON 中并返回非零。报告记录源码、测试可执行文件、计数器源码、模型、协议与
参考摘要。独立 `Qwen3 Memory Plan Audit` 在相关 PR、手动和每周执行；完整
Model Conformance 同样执行此测试并保留 JSON/日志，push smoke 不执行。

此测量不是进程 RSS 或严格 OOM 上限：allocator 元数据、realloc 内部复制、非 Rust
分配、模型加载和系统/其它进程不在计数内。原子计数覆盖本进程全部 Rust 线程，
因此模型测试须单独以单线程执行，不和其它测试或请求混跑。本批范围不包括其它
精度、KV 类型、布局、模型或多请求调度；RSS、F16 KV 与性能各有独立门禁。
首轮 `3ac6b3f` 的六次实际测量通过原协议，但 7-token 分块的请求峰值
7,421,451 bytes 高于原 MemoryPlan 7,374,444 bytes，消耗了约 47 KiB 余量。
源码核对发现 decode 的上一轮 logits 与新 logits 同时存活，旧 generation 计划
只计算了一行。现将输出预算改为两行，并检查乘法溢出；此前仅够一行的预算明确拒绝。
新增同一英文输入的 1-token 分块边界，原模型、参考与误差/余量门槛不变。
首轮 2K/32-token 的两次请求峰值为 471,915,951 和 472,785,487 bytes，
保留量 470,687,760 bytes 与 KV/工作区 payload 计数一致；这些是首轮源码的证据，
修改预算后仍须重新执行扩展矩阵并核对远端 CI。
