# 剩余实施与验收记录

当前 Qwen3-0.6B / x86 交付状态与按优先级的剩余门禁，见
[交付复核](qwen3-x86-delivery-audit.md)。下文按源码批次保留历史结论；
某个批次的“待执行”或“已完成”不能代替最终候选源码的验收状态。

## x86_64 CPU / Qwen3 Dense 专项（2026-12-19 起）

本轮从 `2aa20f6` 开始，继续完成收敛后的实施与验收。下方历史记录的“完成”对应
其当时的软件范围和提交，不代表本轮新增的模型、执行效率与工作负载要求已经验收。
本轮保留既有其它模型和可选后端的回归，新增验收集中于 x86_64、Qwen3-0.6B Dense 和
冻结的 QIF v2 core。2026-12-19 用户明确当前仅验收 Qwen3-0.6B。明确延期的 wire 扩展不计入本轮交付。

| 要求 | 当前实施与验收状态 |
| --- | --- |
| 当前提交的支持与交付矩阵 | 初始源码基线 275 passed / 0 failed / 7 ignored；CPU/Prefill 批次 workspace 289 passed / 0 failed / 10 ignored；Packed 批次 291 passed / 0 failed / 11 ignored；共享 head 批次 295 passed / 0 failed / 11 ignored，默认与 CPU SIMD Clippy 通过。Packed 阶段另通过可选校准 feature 检查、两个 xtask smoke 和 5 项 benchmark 工具测试。完整产物清单、目标性能与远端证据继续更新 |
| Qwen3 默认 SafeTensors → QIF 主链路 | 新增 `qwen3_qif_conformance`，覆盖六种 native 精度、两 profile、三 codec、所有 tensor 数据、官方模板 token、逐步 logits/生成和完整 KV 对照。全部 36 组已实际通过，完整测试 3476.96 秒，报告 `qwen3-native-qif-quality.json`；push/定时覆盖范围分别声明 |
| 独立参考与上下文状态 | 新增固定 Torch 2.11.0+cpu / Transformers 4.57.6 的独立 cache 参考，英文 26 token、中文多轮 46 token、Thinking 15 token、长输入 256 token，共 14 个位置。F32 QIF 的最大 logits 误差 0.00013041496（门槛 0.001）；完整与分块输入的 logits 和 KV 一致，初始用例耗时 89.90 秒。另已通过 2048-token 的完整/分块独立对照，长用例最大误差 0.0000629425，完整测试 1105.27 秒；这批 2K 计时先于整个 prompt 仅投影一次的后续改动，不当作最新性能基线 |
| 模型绑定的官方模板 | 新增显式 `--tokenizer-config` 发布原始配置及 SHA-256；CLI 和 HTTP 从 artifact 加载模板，支持结构化 messages/tools。配置负例、六种 QIF 发布组合、CLI prompt token、官方模板 golden 已通过。真实 Qwen3 HTTP 的中英文并发/SSE、原始 token 一致性、3 类错误输入拒绝，以及 KV 配额、504 超时、限流、SSE 断开后请求槽/KV 预留回收、失败/成功 registry 重载均已通过；不扩大为长时间压力或重载中的请求穷举 |
| x86 执行覆盖与线程效率 | 已增加原生 row-major Q8_0/Q4_0 的 AVX2/AVX-512 更新内核、Decode 输出通道并行、最多缓存四种配置的线程池、4 行 × 256 通道 Prefill 分块，以及 CLI `--threads` / `cpu_execution` 诊断。16 项 CPU 与 3 项 SIMD 专项通过；本机 F32（每配置三次）、Q8_0 和 Q4_0（每配置一次）的 Scalar/AVX2 × 1/4 线程、26/256-token 用例的 logits、token 和 KV 全部一致，最大差异 0。K-quant 已加入有界块解码，output-row K 点积仍是标量；本机不具备 AVX-512，未计作硬件验收。Q4_0 的报告对应“每个 prompt 仅投影一次”的最新路径 |
| 最后位置 logits / 分块 Prefill | 已增加 `forward_last`、`prefill_last`、`generate_stream_with_prefill`，接入 facade、CLI、流式 API 与 DecodeSession；MemoryPlan 区分完整 forward 和最后位置生成，CLI 接受 `--prefill-chunk-size`。Dense 分块 Prefill 已进一步改为整个 prompt 仅投影最后一行一次，专项 spy 验证通过；最新路径的 26/46/15/256-token 独立参考已通过（136.62 秒，含并发开发负载），logits 最大误差仍为 0.00013041496；2K 参考另列于上行 |
| 常驻权重和内存效率 | 已限制 KV 的几何增长不超出非 2 次幂的逻辑容量，并增加 retained KV / attention workspace 的实际分配量及 CLI profile 字段，13-token 容量回归通过。CPU 已接入 Q4_0 packed 常驻表示，单块 36 → 20 字节；所有 196 投影从 472.5 → 262.5 MiB，两个提示的全 logits、生成和 KV 逐位一致，原生 QIF/旧 GGUF 均通过。Linux 三次独立进程的加载后 RSS 中位数 1722.2 → 1521.9 MiB（-11.6%），预先设置的 ≤0.95 比值通过；峰值约 1842 MiB，未降低。新增 CLI 权重估计/加载后 RSS 字段。后续共享 tied head 已通过单独验收：避免 593.5 MiB 的独立 F32 head，两个 Q4 提示的全 logits/生成/KV 逐位一致；F32 四类独立参考误差仍不超过 0.00013041496。三次配对进程 RSS 中位数 1558380 → 950640 KiB（-39.0%），峰值 1886208 → 1278604 KiB（-32.2%），预声明 RSS/峰值/延迟/吞吐门槛均通过。其它工作区计量继续推进 |
| 目标工作负载性能门禁 | 现有短提示/单线程基线保留；多上下文、线程、实际 ISA、QIF profile/codec 与 K-quant 的质量/性能/RSS矩阵仍待扩展 |
| Qwen3 高级量化与 mixed precision | GPTQ 逐层激活复用已通过与全模型重放的两架构/布局/位宽逐位对照。13 条校准（319 rows）和 6 条固定留出（153 rows）的阈值仍为 KL ≤0.5、Top-10 ≥6。pre-EOS GPTQ 本地 196 投影通过（3073.91 秒，最大 KL 0.0577044，最小 Top-10=6）；pre-EOS AutoRound 远端通过（740.51 秒，最大 KL 0.139568，最小 Top-10=8）。AWQ 20 点 profile 在第 5 条 Top-10=5 失败，旧 CI 的 tee 曾吞掉退出码；已补 pipefail，并采用含旧候选的 40 点校准搜索待复验。发现评估器从未填 EOS 的 architecture spec 取值，已改读 artifact tokenizer，补回归和 EOS 记录；质量失败保留诊断但不发布模型。最终 EOS/新搜索 profile 的真实验收、mixed precision、任务/困惑度仍待完成 |
| 后续 CPU 与服务工作 | GQA/RoPE/工作区优化、KV 低精度、大 GGUF 流式转码仍待实施与测量。Qwen3 基础生命周期及 native Q4 的有界压力/重载已实测：服务 ready 后持续 308.41 秒，4 并发共 152 个请求、38 次断开，所有 token 对照 CLI 且每轮配额回收。预热/最终 RSS 中位数 1024260 → 1026696 KiB，增加约 2.4 MiB，满足预声明的 ≤1.10×warm +32 MiB。512-token 流跨失败/成功 registry reload 逐位一致，交换时 finished=0、已生成 20 token；新别名有效、旧别名拒绝新请求。CI 新增同一 gate：普通 300 秒、每周 900 秒；本批远端尚待执行，其它工作区/复杂资源组合继续按实际覆盖记录 |

本轮构建、下载和参考环境位于当前 workspace 与 `/tmp/quantinfer-qwen3-acceptance`；
未将模型权重加入仓库。Qwen3 来源始终使用 `model-zoo/manifests/qwen3-0.6b.json`
中的 revision、大小及逐文件 SHA-256。未执行的 ignored 测试不计为通过。

本轮 CPU 实测按 artifact hash 留存原始样本；它们运行于共享开发机，不将单次延迟、
并发负载下的峰值或配置间比值当作稳定性能门禁。F32 的完整线程/ISA 矩阵报告为
`/tmp/quantinfer-qwen3-acceptance/qwen3-f32-cpu-execution.json`，Q8_0 为
`/tmp/quantinfer-qwen3-acceptance/qwen3-q8_0-cpu-execution.json`。以上报告先于
“整个 prompt 只投影一次”的后续改动；后续改动单列回归，不改写已有计时样本。
Q4_0 报告 `/tmp/quantinfer-qwen3-acceptance/qwen3-q4_0-cpu-execution.json`
来自后续路径，同样完成 Scalar/AVX2 × 1/4 线程的全部 logits、token 和 KV 精确对照。

本轮原始证据包括 `/tmp/quantinfer-implementation-workspace-tests.log`、
`/tmp/quantinfer-implementation-clippy.log`、
`/tmp/quantinfer-implementation-simd-clippy.log`、
`/tmp/quantinfer-qwen3-acceptance/qwen3-sequence-quality.json` 和
`/tmp/quantinfer-qwen3-acceptance/qwen3-http-chat-quality.json`、
`/tmp/quantinfer-qwen3-acceptance/qwen3-sequence-current-quality.json` 和
`/tmp/quantinfer-qwen3-acceptance/qwen3-http-lifecycle-quality.json`。
默认 QIF 的 36 组最终报告已完成。Packed 阶段另外验证了新的驻留表示，不改写前一阶段的计时。已经接入 CI 的配置
不自动记为这批修改的远端执行成功。CPU/Packed 阶段已提交为 `766d41c` 并推送至 PR #34；该提交的 push CI 和 PR CI 均已实际通过，Qwen3 专项模型验收仍在运行。共享 head 是后续独立批次。

Packed 阶段的原始证据为 `/tmp/quantinfer-packed-q4-workspace-tests.log`、
`/tmp/quantinfer-packed-q4-clippy.log`、
`/tmp/quantinfer-qwen3-acceptance/qwen3-packed-q4-quality.json`、
`/tmp/quantinfer-qwen3-acceptance/qwen3-packed-q4-legacy-quality.json` 和
`/tmp/quantinfer-qwen3-acceptance/qwen3-packed-q4-memory.json`。
RSS 驱动 `/tmp/quantinfer-qwen3-acceptance/compare-q4-resident.py` 按 source reader 的 FD 关闭
采样，保留每次 CLI 结构化报告、stdout、二进制与 artifact SHA；采样覆盖原生 SINGLE/none、
26-token、单线程与 8-token decode，不扩大为所有 QIF profile/codec 的 RSS 门禁。
CPU/Prefill 阶段源码快照另存于 `/tmp/quantinfer-qwen3-acceptance/cpu-stage-source.tar.gz`。
Packed 阶段快照为 `packed-stage-source.tar.gz`；`acceptance-index.json` 记录各报告的大小、
SHA-256、父提交和源码阶段，均位于同一临时目录。

共享 head 阶段证据为 `qwen3-shared-head-q4-quality.json`、
`qwen3-shared-head-f32-quality.json`、`qwen3-shared-head-memory.json` 和
`compare-shared-head-resident.py`，均位于上述临时目录。独立参考检查覆盖 26/46/15/256 token；
共享 head 的 2K 与完整容器组合待后续远端验收，不将前一阶段证据自动转记。
内存配对以固定 Packed CLI 为基线，运行三个交替进程对；原始数据保存 binary/artifact SHA。
该报告缓存状态未受控，且同机存在其它开发负载；短输入配对门槛通过不等于通用性能基线。
共享 Tensor 的平坦访问可物化兼容转置，CPU 算子直接消费共享布局；不同值的显式 head 保持独立。
CLI 加载后估算扣除实际共享量，加载前的预算仍保守计入独立 head。

本轮全部七个依赖 PR 已审查并合入主分支：

| PR | 审查结论与验证 | 合入提交 |
| --- | --- | --- |
| [#26](https://github.com/aiqubits/quantinfer/pull/26) | setup-node 7.2.0 的官方 tag 与固定 SHA 一致，Node 22 输入未变；实际 CI 六项作业通过 | `e17e800` |
| [#27](https://github.com/aiqubits/quantinfer/pull/27) | 核对 rust-toolchain 上游全部差异；固定 Rust/nightly 版本未变，实际 CI 六项作业通过 | `0c2f9a7` |
| [#29](https://github.com/aiqubits/quantinfer/pull/29) | 复现并修复 WGPU 31 的 Option submission index 编译问题；新增 native CI 编译步骤。本地 Clippy 和两个 x86 llvmpipe 软件契约测试通过，修复后 13 checks 全通过 | `020a975` |
| [#30](https://github.com/aiqubits/quantinfer/pull/30) | 核对 serde_json lock 变更，追查原 fuzz 5 秒超时；保留 221-byte 输入。升级后重放 100 次和 ASan 285432 次/61 秒通过，原因仍无法确定；新增种子后 13 checks 全通过，未放宽超时 | `d4a46c6` |
| [#31](https://github.com/aiqubits/quantinfer/pull/31) | cc/find-msvc-tools 的 lock 更新，核对本地构建覆盖和两事件全部 13 checks | `59306c7` |
| [#32](https://github.com/aiqubits/quantinfer/pull/32) | Tokio 补丁 lock 更新，核对服务编译/回归及两事件全部 13 checks | `0e20819` |
| [#33](https://github.com/aiqubits/quantinfer/pull/33) | 核对 Wasmtime/Cranelift patch 图，补跑可选 host 契约及 Clippy，并加入 PR CI；补齐后的 13 checks 全通过 | `c48b713` |

其它后端保留软件回归，不扩大厂商硬件验收。真实模型仅验收 Qwen3-0.6B。
`aa21068` 的 ARM CI 曾失败于短任务必须由多个线程执行的调度断言；
`1e717d4` 改为检查分片覆盖、线程池内执行与池复用，且涵盖单 CPU 路径。
本地 1/2 CPU affinity 检查及远端两次 ARM 回归均已通过。后续默认 CI 自动取消同一 ref/event 的旧提交，
模型 CI 的手动阶段验收使用独立 group 保留各批证据。最新主分支依赖整合后，本地 workspace 295 passed / 0 failed / 11 ignored、默认和 SIMD Clippy 通过；可选 Wasmtime host 的隔离构建/契约通过。WGPU 的两个 x86 llvmpipe 软件契约也已在独立 target 通过。`1e717d4` 的全部 13 项远端 checks 已通过；本次依赖/CI 整合提交仍核对自身远端状态。
跨 worktree 复用 target 曾读取旧 Core 缓存而发生未解析导出错误；使用当前 checkout 的独立 target 重验，不将混合缓存的构建结果作为最终证据。


服务压力的新证据为 `qwen3-service-final-quality.json`、`qwen3-service-final-quality.samples/`
及 `/tmp/quantinfer-qwen3-service-final.log`，均位于当前验收临时目录。
脚本固定 EOS override 为词表内的保留 ID，以保证 8/512-token 的有界负载；
官方 EOS 语义由独立聊天/生成门禁验证，不用压力计时替代质量判断。
报告保留 driver/helper、reference、CLI/server 二进制和 artifact 的 SHA-256。
初轮压力通过后，reload 因测试夹具重复 context 参数终止；修复 helper 并单独重验后，
已重新完成整个组合，最终 `passed=true`。有界压力不代表任意时长、精度、codec 或部署环境均已验收。

### 当前后续优先级

AWQ 完整块裁剪修复的 `74c1c6a` 远端整模型仍失败：六条 Top-10 为
7/9/8/9/5/7，第五条 KL=0.00026048034814000397、Top-10=5<6；两层 FFN
裁剪回退已生效，但不能代替整模型质量验收。后续独立合成反例确认，Gate/Up
缩放搜索保留浮点 Down 时所选候选的实际量化 MSE 为 41.40139，同一 40 点网格中
量化 Down 下的最优候选为 40.09022。当前修正为搜索时使用量化的 Output/Down
配套投影；浮点参考、831 行输入、4-bit/32 分组、40 点网格和六条留出门槛保持不变。
该修正的真实模型结果另行验收。

K output-row SIMD 批次已加入有界 256-element AVX2/AVX-512 乘法与原序累加，
以及 GGML K 导出与非方形 tensor 坐标回归。初版横向归约在真实 Qwen3-0.6B
256-token 用例产生 0.0035362244 的 KV 差异，超过固定 0.001 门槛，因此未验收；
后续原序累加保留跨 block accumulator，CPU 单元恢复逐位检查。真实三种 K 格式
的 logits/token/全 KV 对照及新增 15-artifact/19-workload 门禁仍按本批结果核对。

新增的 `Qwen3 CPU Workload Matrix` 使用固定共享 head 批次 `3c591e6` 作为同机配对
基线，两侧都以 release + cpu-simd 构建。矩阵覆盖六种精度、原生/GGML 布局、全部
六种 QIF profile/codec、26/256/2048-token 输入和单/多线程；维度按代表场景组合，
不声称完整笛卡尔积。固定 physical-core affinity、每侧一次预热、三次交替进程，
保留实际 dispatch、完整 payload inventory 与原始报告。沿用延迟 ≤1.35、吞吐 ≥0.70、
RSS ≤1.10 的固定比值，新增样本最大/最小 ≤1.25 和 CPU steal ≤1% 的稳定性门禁。
工具回归已通过；真实模型矩阵和远端结果仍须按本批 SHA 核对，未以接入 CI 代替验收。

AWQ `bfbbb779` 的 831 行校准输入在本地 AVX2 和远端均未通过固定留出门禁：
首个提示 KL=0.09899110218、Top-10=5；本地另一提示 Top-10=3。失败报告保留且不发布。
新增显式 `--refine-group-scales` 模式，在实际 F16 网格上以四个固定初值、最多四次
最小二乘更新选择 signed group scale；仅接受权重重建 SSE 更低的候选，clipping 和
生产编码共用此量化器。独立 Torch 完整 40 点搜索、clipping、loss 与 codes 已对照，
默认旧 profile 保留。整模型复验仍使用相同 831 行输入、六条留出及 KL≤0.5 / Top-10≥6，
此时尚无新 profile 的整模型通过结论。

四初值 F16 scale 拟合 `c6adf786` 的本地整模型复验完成后仍失败（5416.07 秒，
exit 101）：六条 Top-10 为 8/8/9/10/5/6，数组 sample 4（第 5 条）
KL=0.0002681228678311022，但 Top-10=5 < 6，未发布产物。独立 Torch 合成
反例又确认：三个完整投影的裁剪误差各自下降时，完整量化 SwiGLU 的 MSE 仍可从
0.0060410555 升到 0.0061900541。新增完整 attention/FFN 的 packed 执行检查，
只保留不增加固定校准输入重建误差的裁剪；记录投影及完整块两级判据，并在评估
失败时恢复浮点权重。此修复不能提前算作 Qwen3 留出验收通过，数据与门槛保持不变。

AWQ `fa25eaa` 的本地 40 点配置实际失败：第 5 个验证提示（报告 sample 4）
Top-10 重合 4 < 6，KL 0.0001435996421；完整失败报告与原始日志已保留，未发布模型。
后续找到独立的裁剪目标反例：两组误差的交叉项使 group-local loss 下降时，完整投影
MSE 可从约 0.05536 上升至 0.06644。当前增加最终 F16 码表的完整投影重建检查，
仅接受不增加校准投影 MSE 的裁剪，并在报告中保留候选 loss 与实际采用标记。
该修复不能直接声称解决 Qwen3 留出失败；固定数据、40 点配置及 KL/Top-10 门槛不变，
仍须重新执行整模型验收。

同一 `fa25eaa` 的远端 AWQ 40 点配置实际通过（2382.32 秒，第 5 个提示 Top-10=6），
与本地失败分开保留。核对发现源 311 项 tensor、全部投影的 core F32 hash 和两份
tokenized 数据相同，最终 196 项中 188 项量化 payload 不同；第 0 层搜索一致，后续
微小浮点差异逐层传递。默认 CPU 自动 ISA 分派可能参与此差异，尚不将其作为已证实
根因。新增报告字段记录 producer 可执行文件 SHA、CPU 型号、requested/effective ISA、
实际 kernel 选择与线程数，重读验证使用相同 provenance 格式；未因此忽略本地失败。

注意力批次将 GQA softmax 每个分数的两次 exp 合并为一次，并将 RoPE 的频率
计算从每位置/每 pair 改为每 pair 一次；不新增持久工作区。原计算的独立逐位对照、
causal/GQA/极端 softmax/workspace reuse 回归和 runtime 检查已通过。Qwen3 F32
26/46/15/256-token、完整/分块 logits/token/KV 独立对照通过（59.47 秒），最大误差
0.00013041496，原门槛 0.001 不变。另保存固定单核的 2K RoPE helper 三组原始计时，
与整模型性能门禁分开；共享主机计时存在波动，不将 helper 比值扩大为模型加速结论。

`3c591e6` 的 Qwen3 专项远端 run `50475546040` 已完成数值、QIF、2K、驻留与
线程/ISA 对照，但 Q4_0 原有短提示配对性能失败：Prefill 1.823、Decode 延迟 2.135、
吞吐 0.468 倍基线。F32/Q8_0 的配对门禁通过。此结果阻止 PR #34 合入，不能将
数值或 RSS 通过抵消性能失败。`7bc22c5` 已将 packed Q4 scalar 路径改为每块解码一次再累加，
保留原有加法顺序、尾块及驻留压缩；本地同 artifact 三次固定单核配对通过（Prefill 0.212、
Decode 延迟 0.310、吞吐 3.230、峰值 RSS 0.742 倍旧基线），完整远端验收另行核对，门槛不变。

1. **P0：固化交付证据。** QIF 36 组、2K 上下文、CPU 线程/ISA、服务基础生命周期和 Packed 驻留已分别通过；
   继续补齐完整产物清单、源码阶段归档和本批远端 CI，不能将此前提交的 CI 转记为本批通过。
2. **P1：继续降低常驻和加载内存。** Q4_0 packed 与共享 tied embedding/head 已完成同一 0.6B artifact 的质量和 RSS 配对验证；继续补齐其它工作区的真实分配量及更多发布组合的加载峰值。
3. **P1：建立工作负载门禁。** 在受控的同机条件下覆盖上下文、线程、布局、K-quant
   及 QIF profile/codec，设置有依据的延迟、吞吐和 RSS 门槛；保留原始样本和基线。
4. **P1：补齐 Qwen3 的高级量化验收。** GPTQ/AWQ/AutoRound 整模型校准、独立留出、
   mixed precision、资源预算与任务/困惑度，不能将其它模型的通过直接转记到 Qwen3。
5. **P2：继续 CPU 和服务优化。** K-quant output-row SIMD、GQA/RoPE/工作区、低精度 KV、
   大 GGUF 流式转码，持续并发与重载保持已完成上述有界 profile；继续补齐其余 CPU/工作区测量。先记录功能与测量收益，再纳入发布门禁。

## 历史方案实施与验收

目标：继续实现或解决两份方案及 [复核报告](two-plan-acceptance-review.md) 中所有剩余项。
本记录区分实际实现、自动化证据与仍待验证的范围。历史复核报告保持其固定源码基线。
此前排除厂商硬件实测的范围继续保留；具体厂商内核实现不因此免除。

| 项目 | 要求和完成证据 | 当前状态 |
| --- | --- | --- |
| QIF 默认运行时接入 | SINGLE/PACKAGE 只读控制区打开；按 tensor 加载；保留 alias、原生 metadata、完整性及预算检查；CLI/server/C/WASI-NN 真实模型生成对照 | `be72240` 本地回归及远端 SmolLM2 六种组合、HTTP/C/Python/WASI-NN 验收通过，见下方证据 |
| QIF 发布与检查工具 | SafeTensors/GGUF 可发布 SINGLE/PACKAGE 与三种 codec；原生 metadata inspect、完整 verify；参数与破损输入回归 | `184e7ca` 本地回归和远端 SmolLM2 六种组合的 inspect/verify/generate 已通过 |
| 跨语言 reader | 独立 C/Python 与 Rust 对照冻结的编码、codec、alias、PACKAGE 和签名语义 | `94e304b` 的两个 Ubuntu 环境各通过 192 项，包含嵌套 Unicode 控制路径及冒号、反斜杠反例。 [Ubuntu latest](https://github.com/aiqubits/quantinfer/actions/runs/44731147311/job/136270917076) · [Ubuntu 24.04](https://github.com/aiqubits/quantinfer/actions/runs/44731147311/job/136270917168) |
| 持续 fuzz | 覆盖 reader、PACKAGE index 和控制区，保留 corpus、日志和失败产物 | `94e304b` 的三个 push ASan 目标各运行 61 秒并通过。同一提交在本地三个目标各运行 901 秒，共 12,558,690 次。远端定时作业在 `8e5a087` 上三个目标各运行 901 秒并通过。 [当前 push](https://github.com/aiqubits/quantinfer/actions/runs/44731146822) · [定时作业](https://github.com/aiqubits/quantinfer/actions/runs/44702929032) |
| 必需能力 registry | 明确 feature/backend 名称、能力匹配与未知要求拒绝；无需调用者猜测未登记字符串 | `5c4c262` 本地与远端 CI/Model Conformance 通过；已登记四个 QIF feature、七个 backend identity；CPU/GPU/direct loader 核对实际后端；语义见 [registry](requirements-registry.md) |
| 高级量化 provider | GPTQ、AWQ、AutoRound 从浮点权重和校准输入发布 QIF，覆盖独立参考、留出样本和容器一致性。LLM Compressor 提供 WNA16 Adapter | 三种量化在固定 SmolLM2 上分别验证 210 个投影。四个留出样本的最大 KL 分别为 0.429150、0.163912 和 0.239773，最小 Top-10 重合为 6、8 和 8。 [GPTQ](https://github.com/aiqubits/quantinfer/actions/runs/44731146886/job/136270916451) · [AWQ](https://github.com/aiqubits/quantinfer/actions/runs/44731146886/job/136270916136) · [AutoRound](https://github.com/aiqubits/quantinfer/actions/runs/44731146886/job/136270916138) |
| Mixed precision 与精度矩阵 | 复杂策略与误差实验、两模型更多 K-quant 组合的真实质量验收，记录覆盖边界 | `c8c558c` 的 K 生产端与双模型矩阵、`04900bf` 的全局校准预算策略及 `1c748d9` 重跑均通过远端 Model Conformance，见下方 |
| 厂商 kernel | Ascend matmul、T-MAC、KleidiAI 的实际 executor/kernel 实现、所用 SDK 绑定、能力声明、可执行 ABI/契约测试；硬件实测单列 | Ascend `8928c63`、KleidiAI `26bfa4f`、T-MAC `175873e` 专项 CI 已通过；各实现 profile 与上游编译栈/硬件测量的边界见 README |
| Studio | 量化任务、校准 workflow、registry/profile/package 管理、LoRA 和 benchmark 可视化 | 固定 SmolLM2 通过校准、任务取消、AWQ 发布、重分片、Profile 与 LoRA 服务、基准和重启恢复。 [真实模型作业](https://github.com/aiqubits/quantinfer/actions/runs/44731146886/job/136270915825) |
| Candle QIF 布局 | 不改变原生 output-row 的逻辑坐标；所有 packed encoding、layout、维度 profile、codec 与 alias 对照 | `00049bd` 新增显式 `PackedQifTensor` 坐标视图，保留原始 blocks；五项专项、隔离 workspace 标准检查、可选 feature Clippy 与两个 xtask smoke 通过；远端 CI 已成功 |
| 模型参数与 QIF 对齐 | 已知模型参数按语义校验，不随存储维度模式跳过；SINGLE/PACKAGE 按显式偏移支持较大物理对齐，仍拒绝重叠、倒序和未对齐块 | `df4eb15` 本地 240 次模型加载、九种 codec/alignment 和三语言 189 项都通过；七个实际触发的远端 workflow 通过，含 [Model Conformance](https://github.com/aiqubits/quantinfer/actions/runs/44523217346) |
| 滑动窗口、分片资源与发布 | 两种 Dense adapter 明确拒绝不支持的滑动窗口；PACKAGE reader 以单分片句柄读取；writer 完成全量校验后发布 | 本地 288 次模型加载、64 分片与 32 描述符限制、暂存目录校验失败及清理回归、三语言 189 项通过。性能 CI 启用 `pipefail` 和补齐 CPU SIMD 变更触发；对应远端 CI 单列 |
| 分片 SafeTensors 默认输出 | 分片源逐 tensor 读取，默认输出对 SINGLE/PACKAGE 与三种 codec 逐块写入 | SmolLM2 两分片的六种 QIF 组合在本地 384 MiB 地址空间限制下完成发布和校验；所有文件 hash 与原转换流程一致。已接入 Model Conformance |
| 原 Qwen3 转换命令 | 旧命令省略 `--output-format` 仍可生成 GGUF。常规 SafeTensors 转换保留 QIF 默认 | CI 用原命令生成 F32、Q8_0 和 Q4_0 GGUF，并核对 F32 与 Q8_0 的冻结文件摘要。 [真实 Qwen3 作业](https://github.com/aiqubits/quantinfer/actions/runs/44731146886/job/136271723642) |
| PACKAGE 摘要与路径 | 打开时检查分片摘要语法和本地相对路径，完整校验核对分片内容 | 摘要负例、跨语言路径套件和 64 分片资源限制测试均通过。 [格式规范](../formats/qif-v2-final-plan.md#8-qif-package) · [摘要与资源回归](https://github.com/aiqubits/quantinfer/actions/runs/44731147311/job/136270916744) |
| 完成审计 | 对照通用 MVP 的 30 项和 [QIF 方案](../formats/qif-v2-final-plan.md)第 10 节的 10 项，核对代码、软件契约、真实模型与 CI | 已完成当前软件交付范围的验收。代码基线 `94e304b` 触发的五项工作流全部通过。 [代码基线](https://github.com/aiqubits/quantinfer/commit/94e304b8641f387da350a09ff2cb459b9aef291b) · [CI](https://github.com/aiqubits/quantinfer/actions/runs/44731147311) · [Model Conformance](https://github.com/aiqubits/quantinfer/actions/runs/44731146886) |

QIF 方案明确延后的 FP8/NF4、BLAKE3、远程 transport、PACKAGE 签名不混作当前 wire core 的缺陷；若后续扩展这些 profile，仍需单独冻结版本/编码与验收。

## 已完成迭代的证据

以下记录反映各提交在当时的实现和验收状态。

- AutoRound 对每个线性投影使用实际输入，联合优化舍入偏移和对称裁剪，前向与最终存储均
  使用 F16 网格。独立 Torch autograd 对照包含 4/8 bit、32/64 分组与较短尾组。整模型
  按当前量化后的层传播校准输入，输出可直接运行的 Q4_0/Q8_0。SmolLM2 的固定 4 bit
  任务以 13 条校准提示、32 步和 4 线程优化 210 个投影，四条验证提示 KL 为
  0.239773、0.055974、0.024860、0.067210，Top-10 重合为 8、8、9、9。SINGLE/none、
  PACKAGE/zstd 的权重及推理对照通过。默认迭代参数和已测 profile 见
  [AutoRound](../../adapters/autoround/README.md)。

- AWQ 在 Qwen3/Llama 的真实 attention 和 SwiGLU 运算上选择缩放，逐层传递已量化输出，
  对 V/O/Gate/Up/Down 执行基于 token 重建误差的 clipping。独立 Torch 向量覆盖 4/8-bit、
  32/64 分组和尾组。48 种发布组合覆盖两架构、两维度顺序、两位宽、两容器与三 codec。
  额外验证了半精度归一化参数转为 F32、保留其它载荷、类型化元数据和失败时不发布。
- 真实 SmolLM2 校准使用 13 条输入和 159 个 token，量化全部 210 个投影并补偿 60 个归一化
  参数。四条留出输入的 KL 分别为 0.130847、0.103983、0.027359、0.163912，
  Top-10 重合均为 8，达到预设 KL ≤ 0.5、Top-10 ≥ 6。SINGLE/PACKAGE 的逐张量哈希、
  logits、生成和 KV 一致。完整本地检查 291.09 秒。模型 CI 已加入该验收作业。

- `e6a3f2f` 的实际十一项 workflow 已全部 completed/success，包括
  [完整 Model Conformance](https://github.com/aiqubits/quantinfer/actions/runs/44515061181)。
  Qwen3 扩展 K 矩阵、同机性能、外部与校准 GGUF 互操作均通过。
- `e6a3f2f` 的 [GPTQ whole-model job](https://github.com/aiqubits/quantinfer/actions/runs/44515061181/job/135528822242)
  已成功，正式测试 1627.26 秒，量化／发布子进程 1613.55 秒。全部 210 个投影、
  四个固定输入的既定质量门槛和两种 QIF profile parity 均通过，四条 KL 与此前
  本地结果一致。其它模型 job 的状态仍按完整 workflow 核对。
- 固定 `e6a3f2f` 的新审查复现两项问题：原生维度 profile 跳过已知 RoPE／Value
  参数检查；规范允许的大对齐多 chunk 被三个实现一致拒绝。修复将参数校验与
  storage dimension order 分离；各 reader 按显式偏移接受额外 padding，保持
  4 KiB 基本对齐、范围、顺序和重叠检查。默认 writer bytes 不变，无新 wire ID。
  新模型矩阵包含两架构、两 profile、三种来源和两个入口：48 次合法前向值对照，
  192 次错误声明拒绝。大对齐覆盖三种 codec、4 KiB／64 KiB／2 MiB、两种容器，
  memory/file/mmap/default、alias 和跨 chunk 范围；独立三语言矩阵为 177 个
  正反用例加 12 corpus seed，共 189 项。本地通过不代替本批自身远端 CI。

- `00049bd` 的 [CI](https://github.com/aiqubits/quantinfer/actions/runs/44510167004)
  已成功，实际执行新 Candle 矩阵、默认检查、双环境 153 项跨语言对照、资源检查、
  三个 fuzz smoke 和原生 x86/ARM SIMD；该批仅触发此一个工作流。
- 新全模型 GPTQ CLI 使用源模型、真实校准激活和前面已更新的投影，按层依次生产
  210 个 SmolLM2 Q4_0 投影。13 条声明校准输入共 159 token rows，四条验证输入
  KL 为 `0.429150 / 0.340109 / 0.092968 / 0.233445`，Top-10 为 `7 / 6 / 7 / 7`，
  均通过预先设置且未放宽的 `0.5 / 6` 门槛；首轮 CLI 耗时 979.69 秒。
  此前三提示 21-row 的 KL `0.552594` 失败未被改写为成功，也未发布其产物。
  提示来源及开发/验证边界见 [fixtures](../../tests/fixtures/gptq/README.md)。
  新正式验收测试随后实际重算全部 210 个投影，并检查两种 QIF profile 的全部
  raw hash、完整 logits、确定性 generation 和每层 KV，已通过；算法/发布子进程
  耗时 1012.82 秒，完整测试 1023.28 秒。四条质量结果与首轮完全一致。
  原有单投影的更严格门槛和独立八组 upstream vectors 保留；全模型固定样例
  不扩大为其它模型/参数的通用任务准确率。新独立远端 job 待对应提交确认。
  本地标准 workspace 为 257 项运行时测试通过、7 ignored，另 1 项 compile-fail
  doctest 通过；gptq feature 的五项全流程集成检查、strict Top-K 单测、可选
  Clippy 和 format description release 回归通过。F16/BF16 输入的非投影 payload
  按原精度逐字节保留；模型包来源 revision 与校验和失败路径单独验证。

- 对 `02f7d9a` 的独立审查发现 Candle packed 导入忽略原生 output-row 坐标：
  合法 Q8_0 `[32,64]` 的逻辑元素从 -10 被误读成 -12；原有两个可选 feature 测试
  仍通过。修复保留物理 packed storage 和显式 logical view，`dequantize` 应用
  transpose stride；同时验证所选 tensor raw hash，支持 none/zstd/LZ4 和 alias。
  新矩阵为五种 encoding × 两种 layout × 两种维度 profile × 三种 codec，共
  60 个 artifact，每个对照 physical/alias 的全部逻辑元素及原始 bytes。
  另保留原始非对称反例、output width=3、有限 payload 损坏拒绝与 unaligned 输入。
  后端文档中旧 contract-only/无 FFI 的描述和跨语言数量已按实际实现修正。
- `02f7d9a` 的十一项远端工作流已全部成功，包括
  [Model Conformance](https://github.com/aiqubits/quantinfer/actions/runs/44501323457)。
  Qwen3 的原有独立参考、三种 K 质量/六种 QIF 对照、同机性能门禁、上游 GPTQ
  八组向量重算及 llama.cpp 互操作均通过。这些已有检查不覆盖上述新 Candle 反例。

- `be72240626a05acaeb4c740003bc63ea1519c24a`：原生文件后端、两种 profile 与三种
  codec 发布路径；[CI](https://github.com/aiqubits/quantinfer/actions/runs/44225309125)
  通过。本地 201 项运行时测试通过、3 ignored；format release 87 项通过，另有
  mmap 编译失败 doctest。六个 64 MiB 样本分别经原生 reader 和默认运行时 reader
  在 48 MiB 地址空间下完成流式校验，共 12 次进程级检查。
  [Model Conformance](https://github.com/aiqubits/quantinfer/actions/runs/44225308990)
  的两模型 job、数值/生成/同机性能门禁均已通过；custom external-artifact job
  因无输入按配置 skipped。
- 同一提交的 [SmolLM2 job](https://github.com/aiqubits/quantinfer/actions/runs/44225308990/job/134536924695)
  已通过 Q4_0 的六种原生 QIF 组合（tensor/forward/generation 对照）、F32 原生
  PACKAGE 的 HTTP、C/Python binding 和 WASI-NN guest 检查；不扩大为全部 dtype
  在全部 binding 上的组合穷举，也不代表 out-of-core Dense 执行。
- 原生 `inspect`/`verify` 的本地回归保留 Map、整数宽度、逻辑 shape、alias、codec，
  区分控制区检查、全量 payload 校验与发布者信任。SafeTensors 发布另有六种组合
  对照，并修复省略可选 `architectures` 时空 GGUF array 导致发布失败的问题。
  此批 `184e7ca` 本地 workspace 为 204 passed / 0 failed / 3 ignored；
  [远端 CI](https://github.com/aiqubits/quantinfer/actions/runs/44226860535) 已通过，
  [SmolLM2 job](https://github.com/aiqubits/quantinfer/actions/runs/44226860652/job/134542024412)
  已通过原生六种组合的真实模型 inspect/verify 和生成对照。
- 三个 ASan fuzz target 的本地 60 秒时间预算运行均正常结束（libFuzzer 实际
  记录 61 秒）：reader 201,869、PACKAGE index 148,249、PACKAGE controls 233,865
  次；coverage 均非零。PACKAGE controls 的 90 个基线 seed 覆盖三种 codec、alias、
  重复/过深 JSON、metadata、shard 与路径；每日任务设置 900 秒/target。
  有限 fuzz 没有证明全部拓扑、并发文件系统或所有恶意输入安全。
- `6421b63` 已接入每日持续 fuzz 与 smoke artifact 保存。90 个确定性基线 seed
  之外还保留了首轮探索得到的 coverage corpus；[远端 CI](https://github.com/aiqubits/quantinfer/actions/runs/44227476116)
  与 [Sustained Fuzz 首轮](https://github.com/aiqubits/quantinfer/actions/runs/44227476126)
  均成功。该 push 首轮各运行 61 秒，reader 94,344、PACKAGE index 59,713、PACKAGE
  controls 86,674 次；三个 job 都保存了日志/corpus artifact。每日 900 秒配置
  不能解释为首轮已经运行 900 秒，也不以定时任务代替后续失败排查。
- 必需能力 registry 的本地 workspace 为 206 passed / 0 failed / 3 ignored，
  Clippy 通过；另验证 WGPU/CUDA/CPU SIMD 编译及 Ascend native 契约测试，
  这些编译/契约证据不是厂商设备实测。
  `5c4c262` 的 [CI](https://github.com/aiqubits/quantinfer/actions/runs/44228340333)
  与 [Model Conformance](https://github.com/aiqubits/quantinfer/actions/runs/44228340266)
  均成功；`184e7ca` 的完整 [Model Conformance](https://github.com/aiqubits/quantinfer/actions/runs/44226860652)
  也已通过两模型门禁。
- Ascend native 专项复核发现两个公开方法可将无效裸指针传入 CANN 的 P1 安全
  边界问题。prepare/execute 现有明确 unsafe 契约，执行消费单次 plan；两个
  compile-fail doctest 和 native Clippy 门禁防止回退。另修复 aclInit 成功后
  device query 失败路径未 finalize 的清理遗漏。`d1af7c9` 的
  [专项工作流](https://github.com/aiqubits/quantinfer/actions/runs/44228896531)
  与 [CI](https://github.com/aiqubits/quantinfer/actions/runs/44228896402) 均成功。
- 随后的实际 [Ascend executor](../../backends/ascend/README.md) 管理 F32 tensor、
  设备分配、拷贝、context/stream、两阶段 ACLNN、显式 executor 销毁和同步；CLI
  增加可选 `ascend`。独立 C double 延迟执行到同步，检查结果、调用次数、线程迁移、
  context 恢复和各失败阶段资源清理；未知完成状态保留资源并隔离运行时。
  本地默认 workspace 207 passed / 0 failed / 3 ignored；native 另有 5 项运行时
  测试通过、2 项编译失败 doctest，通过的契约测试不计作 NPU 测量。一个真实设备
  F32 fixture 测试明确 ignored；本轮不把未执行的硬件测试标为通过。
- `8928c63` 的 [Ascend 专项](https://github.com/aiqubits/quantinfer/actions/runs/44232157163)
  和 [CI](https://github.com/aiqubits/quantinfer/actions/runs/44232157312) 已通过。
- KleidiAI 选用上游 `9b65dd111ab5cc8a6c0d3c9c0883b69ad97eeab5` 的真实 NEON
  dotprod kernel，精确保留 RHS Q4_0/F16 scale，并单独量化激活。五种 shape ×
  两种激活分布通过本地 QEMU 执行，另有输入范围拒绝测试；不是以 C mock 替代
  实际 kernel。默认 workspace 208 passed / 0 failed / 3 ignored，跨 AArch64
  Clippy 和 CLI 进程内单测通过。本地跨 CLI 子进程测试返回 127，未记为通过；
  原生 ARM CI 将执行相同的 CLI 集成检查。完整模型质量/能耗性能另列。
- `26bfa4f` 的 [KleidiAI 原生 ARM job](https://github.com/aiqubits/quantinfer/actions/runs/44236519435/job/134573867442)
  已执行真实 SDK，5 项 kernel/packing 检查和 7 项 CLI 检查均通过，包含本地仿真
  子进程未通过的两项集成测试；Clippy 通过。没有将 QEMU 失败改记为本地通过。
- T-MAC 的具体实现是原生 Rust LUT4 profile，包含 AVX2 gather 与 NEON TBL，
  不调用上游 TVM 编译/调优栈。65,536 种 plane mask、F64 参考矩阵、prepared
  snapshot 和错误输入在本地 x86 与 AArch64 QEMU 均通过；CI 将验证原生双架构。
  保留上游/下游 kernel hook，量化位宽和数值范围不扩大到该 profile 之外。
- `175873e` 的 [T-MAC 双架构专项](https://github.com/aiqubits/quantinfer/actions/runs/44239948395)
  已通过：原生 x86 job `134585096877` 记录 `verified T-MAC LUT4 Avx2`，
  ARM job `134585096214` 记录 `verified T-MAC LUT4 Neon`，各 5 项 kernel/packing
  与 7 项 CLI 检查通过；[CI](https://github.com/aiqubits/quantinfer/actions/runs/44239948294)
  也已通过。不将上述正确性检查改称完整模型性能测量。
- `4c880a4` 的独立 Python core-profile reader 不调用 QuantInfer binding，使用标准库解析
  JSON/QMB/QIDX、原生 Python LZ4、系统 libzstd streaming 和 OpenSSL Ed25519。
  本地 106 个正反比较通过，包含八种 encoding × 两种 layout、scalar、alias、
  codec/profile 组合、跨 chunk/shard 重建、root 修复后的语义错误及公钥信任策略。
  该批工具按 artifact/decoded physical tensor 各 64 MiB 设范围；当时原 C reader 尚未扩展，
  随后的 C 扩展及 alias 报告预算收紧见下方记录。
  本地默认 workspace 212 passed / 0 failed / 3 ignored，format all-targets Clippy 通过；
  新例程与 CI 使用相同的 fixture generator 和比较脚本。
- `4c880a4` 的 [CI](https://github.com/aiqubits/quantinfer/actions/runs/44242382774)
  已通过，job `134593113311` 的日志明确记录 Python/native 的 106 项检查通过。
- 独立 C core-profile reader 使用 JSON-C、liblz4/libzstd 与 OpenSSL，不链接
  QuantInfer/Rust/Python。新矩阵有 135 个专门用例及 12 个 corpus seed；
  本地三语言比较通过，C 使用 ASan/UBSan。NUL 字符串和 map key 使用长度保留，
  C 的内部键映射可逆且覆盖前缀碰撞/重复键；不引入 QIF wire 字段。
  三个报告工具把 alias 计入 64 MiB 总逻辑 tensor 报告预算，并明确与格式大小限制区分。
  此轮对照还修复生产 reader/writer 共用的 manifest 字符串检查遗漏 checksum 路径的问题。
- 此轮还复现宽松 Ed25519 验证接受 identity 弱公钥／identity R／zero S 的退化
  签名；已将 SINGLE profile 明确为 canonical、拒绝 small-order A/R、canonical S
  与严格验证等式。Rust 改用 `verify_strict` 并重新编码核对公钥，独立 C/Python
  在 OpenSSL 前预检相同规则，原始有效 writer 签名不受影响。测试包含显式 pin 弱 key
  和改 root 的拒绝，另保留 valid-signed 与 weak-key-forgery fuzz seed。
  该问题不能用于冒充正常的已受信公钥；默认 `publisher_trust=not_evaluated` 的边界不变。
  本地默认 workspace 为 215 passed / 0 failed / 3 ignored，workspace all-targets
  Clippy 通过；GCC 与 Clang 两次 ASan/UBSan 三语言矩阵各 147 项通过。
  加入两项签名 seed 后，reader ASan smoke 完成 1024 runs、非零 coverage（cov 3228），
  没有把 smoke 的短时运行写成持续 fuzz 或穷举证明。
- `1f802f8` 的 [CI](https://github.com/aiqubits/quantinfer/actions/runs/44246832175)
  暴露 Ubuntu 26.04 / JSON-C 0.18 的有效中文输入被 strict parser 拒绝，本轮未记为通过。
  已用上游 `json-c-0.18-20240915`（`41a55cf`）在本地复现；0.18 在 signed-char 构建下
  将非 ASCII 字节当作控制字符。独立 UTF-8 校验后，仅对依赖 parser 的缓冲区采用
  等价 ASCII Unicode escape；strict mode 与原始 UTF-8 canonical 字节比较保留。
  本地 0.17、0.18 均通过 147 项；CI 拆出 Ubuntu 24.04/latest 双环境，等待修复批远端结果。
- `f651ed2` 的 [CI](https://github.com/aiqubits/quantinfer/actions/runs/44248704432)
  已全部通过。两项独立语言 job 各完成 147 个检查：
  [Ubuntu 24.04](https://github.com/aiqubits/quantinfer/actions/runs/44248704432/job/134613834702)
  实际依赖为 JSON-C 0.17 / LZ4 1.9.4 / zstd 1.5.5 / OpenSSL 3.0.13；
  [Ubuntu latest](https://github.com/aiqubits/quantinfer/actions/runs/44248704432/job/134613834392)
  为 0.18 / 1.10.0 / 1.5.7 / 3.5.5。没有用固定旧依赖绕过失败。
- 随后的量化门禁复核复现有限权重经 F32 累加得到 `Inf/NaN`、小数值经平方
  underflow 或 EPSILON 分母抬高后被低估的问题。统计与误差计算改用 F64 累加，
  relative L2 使用真实范数比；两个零 tensor 返回 0，零参考配非零误差或超出
  有限 F32 表示范围的报告明确报错，公共报告字段类型保持 F32。
  三项回归在旧实现上均失败，修复后 quant crate 12 项通过；本地 workspace
  218 passed / 0 failed / 3 ignored，workspace Clippy 与两个 xtask bench smoke 通过。
  这项诊断修复不等于已经完成复杂 Mixed Precision 或两模型扩展质量矩阵。
- 后续独立码表枚举复现 Q4_K/Q5_K/Q6_K 在量化局部 scale/min 和 F16 全局
  参数后未重新选码的 P2 问题。原生生产端现按最终存储码表选码，并处理有限 F16
  范围及正 subnormal 参数。六项专项测试包含全码点枚举、零值、极小值和范围拒绝；
  不将逐元素重建误差改善等同于所有模型的质量改善。
- 新固定模型矩阵准备 native row-major Q4_K/Q5_K/Q6_K，并对照 SINGLE/none、
  PACKAGE/zstd 的所有 tensor shape/dtype/raw hash、query 反量化值、完整 logits、
  generation/stream 和 KV。CI 按变体临时发布、保存产物 hash 后清理，避免同时
  保留六份大模型 QIF；源 checkpoint、converter 与 GGUF hash 单独记录。
  现有模型门槛不变，新矩阵的 KL/Top-K/权重预算及边界见
  [量化文档](../quantization/README.md#native-k-quant-storage-and-quality-checks)。
  本地 SmolLM2 新矩阵及临时发布路径通过，Qwen3 原有独立参考与 Q4_K 门禁、三种
  K 格式及六个 QIF 组合均通过。Qwen3 新矩阵实际耗时 1072.34 秒；CI 相应保留
  明确的 job 时间预算。六种变体的固定提示 KL 分别为 SmolLM2
  `0.095299 / 0.086190 / 0.031238`、Qwen3
  `0.031882 / 0.005511 / 0.000218` nats，均通过新增 0.5 nats 门槛。
  Qwen3 F32/Q8_0 产物 hash 与原始基线一致；已有 Q4_K raw-logit 门槛仍通过。
  本轮提交范围的 workspace 为 225 passed / 0 failed / 4 ignored，Clippy 和两个
  xtask bench smoke 通过。远端扩展矩阵仍待确认，不以本地结果代替对应 CI。
- QIF 规范中的 v1 历史加载描述、公开 reshard 名称、物理/逻辑 offset 对齐范围和
  core dtype/encoding 合法配对已明确。固定 `e1a1c96` 的新复核报告保留原基线，
  不把实现边界改写成已完成高级量化或完整 Studio。
  `62644a1` 的 [CI](https://github.com/aiqubits/quantinfer/actions/runs/44264709769)
  六个 job 均通过。
- `c8c558c` 的八项工作流均成功，包括 [CI](https://github.com/aiqubits/quantinfer/actions/runs/44266091791)
  与 [Model Conformance](https://github.com/aiqubits/quantinfer/actions/runs/44266091876)。
  [SmolLM2 job](https://github.com/aiqubits/quantinfer/actions/runs/44266091876/job/134670856824)
  和 [Qwen3 job](https://github.com/aiqubits/quantinfer/actions/runs/44266091876/job/134671746180)
  各实际记录三种 K quality、六次 QIF parity，包含每份临时产物的 hash；数值与上述
  本地结果一致。原有独立参考、生成、RSS/KV、同机性能门禁也通过。
- 新的 `--mixed-precision-optimize` 从浮点投影的实际存储精度重建误差建立候选，
  用精确 Pareto frontier 在全局逻辑 payload 字节预算内选型，可用实际激活 imatrix
  的对角权重。solver 有独立穷举、反贪心样例、alias group、确定性、溢出、不可行
  与资源耗尽检查；达到上限明确失败，不返回假称最优的近似结果。转换器保留两个
  pass 的输入 hash 检查、实际编码成本、选择和产物 hash 报告。该预算不是容器
  大小或进程内存预算，不把校准代理目标称为任务准确率。
- 原生 block 的 `with_storage_precision` / `error_report_for_storage` 显式评估 F16
  scale 的存储精度；F32 Core 对象和旧 quantizer 的输出 bytes 保持原语义。
  三个格式 round-trip 回归覆盖六种数据变体、极小值和范围拒绝，并与实际 GGUF
  重读结果比较。新模式关闭时，Qwen3 F32/Q8_0 的完整文件 hash 仍与固定基线一致。
- 本地 SmolLM2 以三个独立声明的提示采集 210 个投影的 imatrix，在 195,000,000
  字节上限内选出 194,999,328 逻辑 payload 字节：Q4_K 6、Q5_K 91、Q6_K 85、
  Q8_0 28 个投影。固定质量提示的 KL 为 0.0084698 nats、Top-10 重合 10，
  生成 token 与 F32 golden 一致；SINGLE/none 与 PACKAGE/zstd 的所有 tensor
  inventory/raw hash、logits、generation、stream/KV 对照通过。该校准预算方案的
  真实质量样例目前是 SmolLM2，不扩大为任意模型和政策；Qwen3 的 K 矩阵单独验收。
  本地 workspace 合计 236 passed / 0 failed / 5 ignored，Clippy、两个 xtask smoke
  通过；当前批校准预算 workflow 的远端结果待对应提交验证。

- `04900bf` 的八项远端工作流均成功，包括 [CI](https://github.com/aiqubits/quantinfer/actions/runs/44274357677)
  与 [Model Conformance](https://github.com/aiqubits/quantinfer/actions/runs/44274357759)。
  SmolLM2 的校准预算优化、两个 QIF profile、固定模型数值/生成、绑定与服务检查均通过；
  Qwen3 的三种 native K 及六次 QIF 对照、原有数值门禁、三变体同机性能和 llama.cpp
  互操作也已通过。workflow 成功不覆盖随后审查新增的布局与外部适配器反例。
- 新一轮对固定 `04900bf` 的独立审查复现 QIF 逐 tensor layout 分派、GPTQ 零点
  方向/位宽回绕、外部解码 F32 溢出和 AutoRound 配置类型遗漏；原标准检查仍为
  236 passed / 0 failed / 5 ignored，加入九个审查用例后为 237 passed / 8 failed / 5 ignored。
  这些是原提交的事实，不将后续修复反写成原版本已经通过。
- 外部适配器修复批将标准 GPTQ group-major 零点表置于默认优先级；增加显式四种
  zero-point layout API，避免方形转置表的歧义。零点偏移在 code bit width 内回绕，
  三个独立 importer 拒绝重建 F32 溢出，AutoRound 校验已提供字段的类型和整数范围。
  原六个适配器反例已转为通过；另有 2/4/8-bit × 四种 offset × 四种 layout 的
  48 组独立模块算术比较、显式布局拒绝和 AutoRound 转发/配置别名测试。
  本批不替代 GPTQ/AWQ/AutoRound 的校准算法生产闭环；QIF 布局问题另行修复。

  本批本地使用独立 target 目录完成 fmt/check/workspace test/Clippy 和两个 xtask
  smoke：245 passed / 0 failed / 5 ignored。该结果不复用审查工作区的 test binary，
  对应提交的远端 CI 另行核对。

- 布局修复时更正了上一轮审查的一处反例假设：GGML 兼容 profile 的逻辑矩阵
  已是 `[N,K]`，不能在改标 row-major 后额外转置 bytes 并声称权重未变。
  采用明确坐标规则、非对称权重和独立 target 重测旧 `04900bf`：原生 QIF
  混合布局被默认 factory 拒绝，直接模型入口产生错误 logits；GGML 兼容 profile
  的等价权重没有失败。原审查中“GGML 混合布局导致 0.9860505”不作为已证实缺陷。
- 新实现按 tensor descriptor 分派原生 QIF 的 packed/output-row 线性权重，并
  规范化原生浮点 embedding/LM head 的布局；模型入口核对实际布局，CPU/GPU
  preflight 对同一 dtype 的不同布局分别匹配。GGML 兼容维度和 Llama Q/K 通道
  变换保持原约定，没有改变已有正常产物的 bytes 或 ID。
  八种核心编码 × 两种布局 × 两种维度 profile 的非方形矩阵对 F64 参考通过，
  quantized blocks 保持一致；两个 Dense adapter 的 72 组容器/codec/布局场景、
  各自默认和直接入口的 prefill/decode/KV 对照通过。
  QIF 规范补充坐标表、SHA-256 ID、QMB bool、LZ4 framing 和 QSIG 字段。
  坐标定义区分矩阵执行 profile 与低层 raw IO，保留既有 scalar/vector 退化布局；
  不把任意高 rank 的读写解释为已经支持 batched matrix kernel。独立三语言检查继续验证。

  复核坐标规则时还将已有的 reserved dimension-order bool 约束前移到原生 QMB
  writer/reader 控制区边界；C/Python 独立 reader 同步核对顶层类型，未知 hint
  内部的同名 key 仍为普通数据。新增四种错误类型的 rehashed 反例和两个 bool
  正例，避免“格式 verify 已通过、仅模型入口才发现结构类型错误”的不一致。

- `1c748d9` 的 [CI](https://github.com/aiqubits/quantinfer/actions/runs/44283564873)
  与 [Model Conformance](https://github.com/aiqubits/quantinfer/actions/runs/44283564982)
  已完成并成功；两个独立跨语言 job 各执行 147 项。Qwen3 的三种 K 质量矩阵、
  六次 QIF 对照、同机性能和 llama.cpp 互操作也通过。这些结果不包含尚未提交的布局修复。
- 本地布局与结构类型修复批为 251 passed / 0 failed / 6 ignored，含 doctest；
  fmt/check、workspace all-targets Clippy、两个 xtask smoke 和五项 benchmark 工具测试通过。
  独立 Rust/C/Python ASan/UBSan 矩阵实际重跑 153 项通过。
  显式运行新增真实 SmolLM2 布局测试也通过：SINGLE/none、PACKAGE/zstd 各核对
  272 个 tensor 的 bytes/layout/shape，完整 logits 与源 F32 模型相同，固定生成 token
  一致，30 层 KV 均为 13。源 GGUF SHA-256 为
  `2549efafb6629d3b44a3e1eba18bc2a222fcca24302fc2b7abe3f8b2d17cc762`；
  仅改变两个非方形投影的物理布局，不重新量化。该批自身的远端 CI 在提交后核对。

固定 `1c748d9` 的 [全条款复核](two-plan-review-1c748d9.md) 保留当时的远端与本地状态。
该次复核时，完整高级量化发布流程与 Studio 仍在实施。

- `dcea320` 已发布 QIF 逐 tensor layout、结构类型校验和规范精确化修复。该提交的
  常规 CI、Metal/WGPU/CUDA、Ascend、KleidiAI、T-MAC、GGUF 互操作及 push 时间预算
  fuzz 已成功；[完整 Model Conformance](https://github.com/aiqubits/quantinfer/actions/runs/44492248035)
  也已成功。SmolLM2 新增真实布局门禁、Qwen3 三种 K 的六次 QIF 对照、同机性能
  和 llama.cpp 互操作均通过；该提交实际触发的十项 workflow 已全部成功。
- 新的 GPTQ provider 不再只有 import/dequantize：它累计完整 F64 Gram、对实际
  激活 Hessian 加阻尼并求 inverse-Cholesky，执行逐通道误差反馈，支持静态分组及
  activation order。F16 scale 在选码和反馈前冻结，4/8-bit 结果直接映射现有
  Q4_0/Q8_0 output-row blocks；无校准或预算不足明确失败，不降级为 RTN。
  固定上游 `2d65066` 的原始 Torch 实现独立生成八组码/scale 对照，Rust 全部逐项一致，
  三种 codec 的 QIF 产物及原生 CPU 对照通过；生产 Rust API 不依赖 Torch/CUDA。
- 新的真实 SmolLM2 单投影检查使用三个明确提示采集 21 个 token row：首层 query
  的 GPTQ 投影 MSE 为 `0.000013752617658749938`，同一最终码表的 RTN 为
  `0.002377514089817588`。SINGLE/none 与 PACKAGE/zstd 均保留相同量化 blocks，
  holdout KL 为 `0.0000022303983379325617`、Top-10 重合 10，生成 token 与 F32
  golden 一致。该批验证范围是首层的单个投影。全模型编排、AWQ、AutoRound 和完整 Studio
  在该批之后继续实施。
  本批最终本地 workspace 为 257 passed / 0 failed / 7 ignored，含 doctest；
  fmt/check/Clippy 与两个 xtask smoke 全部通过。新增真实模型用例已单独执行成功，
  上游原始源码重算八组 fixture 也通过；远端结果按对应提交的 CI 另行核对。
- 首次取得每日 900 秒配置的实际执行证据：固定 `1c748d9` 的
  [schedule fuzz](https://github.com/aiqubits/quantinfer/actions/runs/44489991794)
  三个 job 均成功，libFuzzer 各记录 901 秒。reader 为 1,005,919 runs / cov 4092，
  PACKAGE index 为 776,352 / cov 2287，PACKAGE controls 为 1,977,629 / cov 9066；
  corpus 和日志已保存。该实际时长补齐此前记录中的证据缺口，仍不是安全穷举证明。
