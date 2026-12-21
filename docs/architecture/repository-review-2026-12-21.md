# 远端仓库复核与下一轮重点

审查对象为远端 `aiqubits/quantinfer` 的 main
`97bb8baa44b6c461106c553de3db60ed5289806b`，Git tree
`39aa1f9d6f8ee312355b467e0577f59fc8bc6988`。2026-12-21（上海时间）
获取远端分支、开放 PR/issue 和最近 main 工作流后，确认本地审查副本与远端一致。
当时没有开放 PR，只有基于旧源码 `7a88664` 的 [issue #1](https://github.com/aiqubits/quantinfer/issues/1)。
该讨论中的硬件测量、功能状态和执行建议是历史材料，不能直接作为当前性能结论或操作授权。

本轮继续限定 **x86 CPU / Qwen3-0.6B Dense**。已有其它模型、ARM 和可选后端的软件
回归继续保留，不增加新的 checkpoint 或厂商硬件验收。原验收协议、参考实现、模型
revision、输入、留出、量化参数、采样顺序/数量和通过门槛保持不变。

## 审查覆盖与现状

远端快照包含 33 个 workspace package、18 个工作流、3743 个跟踪文件；排除归档
证据后的 Rust/Python/JavaScript/C/header 源文件共 389 个。本轮完成各层依赖、公开
入口、关键执行路径与现有 CI/验收证据的对照，重点核查 CPU 矩阵乘法、attention/KV、
生成/session/scheduler、HTTP admission 与 C ABI。该覆盖不等同于逐行审计所有历史
报告，也不构成对所有输入或平台的无缺陷证明。

| 层次 | 当前结论与实际依据 | 后续影响 |
| --- | --- | --- |
| core / kernel / model | Shape、量化块、语义模型及 kernel contracts 已分层；core 保持无 unsafe 的边界。CPU 的配置和实际 dispatch 可观测 | 优化放在 CPU backend，避免把 ISA 或厂商 SDK 引入模型和 core |
| Dense runtime | Qwen3/Llama 共享 attention、KV、generation 与 session/scheduler；现有完整 Qwen3 回归和 heap/服务证据保留 | 性能改动必须同时检查长短 prefill、decode、KV 与生成结果 |
| QIF / GGUF / SafeTensors | QIF core profile、分片、别名、压缩、增量验证、跨语言与有界 GGUF 转码已有实现和执行证据 | 当前不需要再扩展 wire 或新增容器来推进 CPU 性能 |
| quantization / converter | GPTQ、AWQ、AutoRound、K、mixed precision 和相关离线入口已有源码及 Qwen3 实测；不能再依据旧 issue/旧报告称为只有 import | 本轮不修改算法、校准集或量化产物，不把算法质量问题与 kernel 调度混为一谈 |
| CPU / SIMD | worker pool、按输出划分 decode、原生 Q4 块更新、Q4/Q8 output-row SIMD、K 分块解码及 F32 优化已存在；原生 Scalar Q8 仍逐元素取值 | 首先优化这一明确且局部的热路径；不能重复实现旧 issue 已建议、现在已存在的输出分区 |
| HTTP / Studio | 已有请求/队列/KV 配额、超时、SSE、重载、量化任务和 profiles/package 工作流；默认监听 loopback | 维持现有服务门禁，不把已完成的在线能力列为下一轮缺失功能 |
| bindings / targets / adapters | C ABI 有显式 pointer contract 和错误边界；Python/C/WASM/WASI-NN、LoRA/Candle 等有独立软件路径 | 保留回归，当前不新增部署目标或硬件声明 |
| 可选硬件后端 | CUDA、Metal、WGPU、Ascend、T-MAC、KleidiAI 与 core/runtime 的边界保持独立；原软件或既有 fixture CI 不等于本轮新增硬件验收 | 不扩大当前硬件范围 |
| CI / 文档 / 证据 | [PR #57](https://github.com/aiqubits/quantinfer/pull/57) 的最终 head 与实际 main CI 已核验；[交付核验](qwen3-x86-delivery-audit.md)按源码区分原始报告与发布提交。新核查确认 workload 比较器没有检查两个二进制之间的全局 ISA/线程配置是否一致 | 先补齐比较身份校验；保留当前证据，不重写旧失败、不借 CI 名称扩大实际测试范围 |

原始 main `299284e` 的 Model Conformance 仍因既有 SmolLM2 GPTQ 失败而为 failed：
holdout 1 的 KL=0.6397892039456728>0.5、Top-10=5<6，见
[原作业](https://github.com/aiqubits/quantinfer/actions/runs/50629582213/job/156225095278)。
它与更早 main 的完整子进程日志逐字节相同；不能声称整个仓库的所有模型门禁全绿。
本轮 Qwen3 限定验收已完成，新增该 checkpoint 不在当前范围；既有失败继续保留。

## 下一轮优先级

| 顺序 | 工作 | 选择理由与验收边界 |
| --- | --- | --- |
| 1，先修复 | 性能比较的执行身份校验 | 原 `compare()` 只检查每个二进制自己的三次样本配置稳定，没有比较两边的 requested/effective ISA 和线程数。合法但不同的配置可被当作同一回归实验。新增缺失/非法身份拒绝及跨二进制相等检查；保持计时/RSS 阈值、原始样本和采样顺序不变 |
| 2，同轮实施 | 原生 row-major Scalar Q8_0 按块更新 | `matmul_q8_0` 的 fallback 经 `matmul_rows_with` 对每个权重调用 fallible accessor，重复计算块/块内索引并检查边界。复用已有 32 元素块更新器可去除完整块上的这部分开销；保留首尾元素回退、线程分区和逐输出内积顺序 |
| 3 | attention 的后端优化边界与实测 | `runtime::attention::gqa_attention` 仍直接执行共享标量 QK/softmax/AV，未通过 backend 的 ISA dispatch。先测各相位比例，再设计保持因果/GQA/F16-KV/数值契约的实现，避免仅凭长上下文直觉改写归约顺序 |
| 4 | 补充可对照的 CPU 性能分母 | 当前固定 QuantInfer reference 门禁用于回归，GGUF/llama.cpp token parity 用于互操作；它们不能代替同机、同模型、同量化和线程数下的吞吐对照。可增加单独标识的观测，保持原参考和门槛 |
| 5 | 发布与支持矩阵整理 | 正式版本发布前单列已有 SmolLM2 GPTQ 失败、实际验收平台和 API/包版本；不能通过取消失败任务、放宽阈值或移除旧回归来获得全绿 |

未确认新的 P0 阻断项。身份校验是已复现的 P1 验证缺口；Scalar Q8 是性能机会，
不把先前一次 Q8 Decode 延迟比 1.169410
直接归因到某条代码；该比值是旧 runner 相对旧参考的观测。优化收益必须来自本轮
同机比较，并保留失败、未测量项和测量范围。

## 首轮实现和验证方法

Scalar Q8_0 复用 `matmul_rows_blocks`：一次借用完整量化块，保持
`left * (scale * code)` 的计算次序，以及每个输出按 inner dimension 的累加顺序。
已有 SIMD 分支、output-row 布局、Q4/K/F32、模型产物和 wire 均不改动。

新增回归使用独立逐元素内积作为 oracle，覆盖 11 个形状、跨 RHS 行的块、窄输出、
非 32/256 整数倍的尾部、并行 decode 与 prefill 行分组；对 Scalar/AVX2/AVX512
请求和 1/2/4 线程逐位比较。未提供 SIMD 的构建或 CPU 保留原 Scalar 回退，不计为
实际执行了缺失 ISA。另运行 release SIMD、workspace 软件检查及针对 Qwen3 的真实
模型检查；只有已经结束并核对原始报告的任务才计通过。

真实性能使用原采样器、固定输入、预热和三次交错样本、物理核 affinity、spread/steal
与延迟/RSS 门槛。针对 Q8 的部分运行必须明确标为部分范围，不能声称完成全部
15 产物/19 用例/152 进程矩阵。新旧二进制使用独立构建目录并记录 SHA-256；
参考报告继续保留其实际源码身份，不改写成新的文档或优化提交。

本轮首次部分运行完整保留为 failed，原比较器因一次 decode 波动而拒绝。随后核对
发现该次当前二进制未启用 `cpu-simd`，实际为 Scalar，而原固定参考实际为 AVX2；
这不符合原 SIMD workload 的构建配置，不能拿其比值评价本次 kernel 改动。
配置不一致也不能用来证明该次波动的原因。缺少跨二进制身份校验的两个回归测试在
旧比较器上实际失败，修复后还要验证同一全局 ISA 下允许具体 kernel 实现变化。
原始失败、二进制 hash、两边实际 dispatch 和旧 sampler 身份均保留；历史报告不会
被新比较器覆盖或改写为通过。后续分别使用匹配的 Scalar 构建衡量本次增量，以及
原协议要求的 SIMD 构建执行固定参考的部分门禁，保持两个比较的目的与身份独立。

本报告的审查基线固定为上面的远端 main。后续实现、测量与合入状态以对应提交和
PR 的实际检查/报告为准，不预填自身未来的运行结果。
