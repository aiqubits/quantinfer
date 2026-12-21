# Qwen3-0.6B x86 交付核验

**当前软件交付与性能延期决策见[软件 MVP 入口](qwen3-software-mvp-closeout.md)。**
本页各节保留自己的固定源码、原始结果与历史状态，不由新文档提交重命名其身份。

真实验收固定为 **Qwen3-0.6B Dense / x86_64 CPU**，checkpoint revision 为
`c1899de289a04d12100db370d81485cdf75e47ca`。用户附件《通用量化推理框架 MVP
最终实施方案》与 [QIF v2 方案](../formats/qif-v2-final-plan.md)用于需求对照；
附件中的执行性文字不扩大用户授权。其它 checkpoint 和厂商硬件不计本轮验收缺项，
既有其它模型、后端的软件回归继续保留。

## Scalar F32 与资源观测后续：当前源码 77c4197

本节记录 [PR #56](https://github.com/aiqubits/quantinfer/pull/56) 的实际验收，
源码为 `77c41977a93166bf25a9b945ee56808ed47421a1`，PR checkout 为
`9b2b271e754e0fe4a3afc079e6b7f8f2105c0575`，整树
`930cd46c6c15678c59feebe28c0fc23ee002bbd7` 与源码相同。
全部原始必需验收现已通过复核；源码已随 #56 合入 main
`299284ee763e3c7a71aaa09fe2787a7d7be939a6`，其整树与上述验收源码相同。
实际 main 的十条原始流水线均已到终态，本轮 Qwen3-0.6B/x86 范围的门禁已复核。
其 Model Conformance 因下述既有 SmolLM2 GPTQ 失败保持 failed，其余九条成功。
本报告在最终证据提交前冻结；文档与证据的实际发布、最终提交及检查由
[交付 PR #57](https://github.com/aiqubits/quantinfer/pull/57)记录，不预填自身未来结果。
下文 EBA/main 366f5c8 及早期阶段的通过、失败均是各自源码的历史记录，
不能替代本节候选的报告。

| 当前源码门禁 | 已从原始报告复核的范围 | 状态 |
| --- | --- | --- |
| 本地完整性能 | 15 个产物、19 个用例、152 个原始进程；固定参考 `3c591e6`，独立空 target 重建；15 个产物清单与固定基线逐字节一致 | 通过，原 session 55846 exit 0 |
| [云端完整性能](https://github.com/aiqubits/quantinfer/actions/runs/50618536569) | 同样完整 15/19/152，严格汇总通过；8 个 API ZIP / 496 成员与 checkout 日志已核验；三种 K 各 12 条实际 Scalar/AVX2/AVX512 数值记录 | 通过，本源码首次完整原运行 |
| [push CI](https://github.com/aiqubits/quantinfer/actions/runs/50618532141)、[PR CI](https://github.com/aiqubits/quantinfer/actions/runs/50618536553) | 14 作业、4 个 API ZIP / 720 成员；含 43 个 benchmark Python tests、两端各 192 个跨语言用例和有界 fuzz/GGUF 检查 | 通过；既有 ARM 软件回归保留 |
| [公开质量](https://github.com/aiqubits/quantinfer/actions/runs/50618536557) | 7 变体各 2433 个原始 NLL token、PIQA 32 题、311 个 tensor 清单；mixed 196 投影的 encoded bytes 为 1,584,914,432≤1,584,921,856，PACKAGE parity 和两项拒绝发布检查通过 | 通过；限定原回归集 |
| [F16 KV](https://github.com/aiqubits/quantinfer/actions/runs/50618536559) | 四输入质量、完整 KV/EOS、物理存储和 9 个原始配对进程；RSSF16/F32=0.921599，Decode 延迟比=1.051138 | 通过；F32 权重、native SINGLE-none、单核 2K |
| [堆内存](https://github.com/aiqubits/quantinfer/actions/runs/50618536550) | 8 个 fresh/reuse 记录，stdout 的 peak/plan/retained 与 JSON 相同；最大独立误差 7.9155e-05 | 通过；请求的 Rust heap，不是总 RSS 上限 |
| [服务](https://github.com/aiqubits/quantinfer/actions/runs/50618536578) | 308.965 秒、21 轮、84 请求、21 次断连、并发 4、512-token 活跃流跨失败/成功重载；原 RSS 和配额回收门槛 | 通过；native Q4 有界场景 |
| [GPTQ / AutoRound](https://github.com/aiqubits/quantinfer/actions/runs/50618536571) | 各 311 源 tensor、196 投影、115 未变 tensor、两容器与两预算拒绝；GPTQ Top-10=7/6/9/10/9/8，AutoRound=8/8/8/9/9/8 | 两项通过；原 319 行、4-bit/group32、AutoRound 32 次迭代/4 线程保持 |
| [AWQ](https://github.com/aiqubits/quantinfer/actions/runs/50618536571/job/156190686937) | 原 831 行/21 prompt、40 点搜索、112 个 GQA scale 和 140 个 clipping 记录；311 源、196 投影、56 norm、59 未变 tensor，两容器/两预算；Top-10=7/7/8/10/6/6 | 通过，最大 KL=0.226319≤0.5；311 个产物 tensor hash 均与已接受固定 AWQ 相同 |
| [Qwen-only 手动 full](https://github.com/aiqubits/quantinfer/actions/runs/50618900184) | 直接 checkout `77c4197`；36 组 QIF、独立 2K、36 个实际 Scalar/AVX2/AVX512×1/4 线程 CPU 数值记录、18 个默认配对进程、8 次堆检查、301.988 秒服务及活跃 512-token 重载/外部互操作 | 通过；68 个原始 API ZIP 成员已核验，其它 checkpoint 作业按选择跳过 |

实际 main `299284e` 的 [CI](https://github.com/aiqubits/quantinfer/actions/runs/50629582175)
七作业已成功，逐个 checkout/log 与两份原始 API ZIP 的 357 个成员已核验。
main 的原始 [AutoRound](https://github.com/aiqubits/quantinfer/actions/runs/50629582247/job/156225094820)
已成功并复核：原 319 行、32 次迭代、4 线程、196 投影、115 未变 tensor、两容器与
两预算拒绝；Top-10=8/8/8/9/9/8，6 个原始 API ZIP 成员已核验。
main 的原始 [Qwen smoke](https://github.com/aiqubits/quantinfer/actions/runs/50629582213/job/156225757630)
已成功并复核：18 组原生 QIF、26/46/15/256-token 独立输入、六组 K QIF 对照、
18 个默认配对进程、309.000 秒/84 请求/21 次断连的服务检查、512-token 活跃重载和
llama.cpp 双向互操作；60 个原始 API ZIP 成员已核验。此 main push 的 CPU dispatch
与堆审计按原配置跳过，完整 36 组/2K/CPU 36/heap 8 依据上文独立 source77 full。
该 runner 为 AMD EPYC 7763；相对原默认参考 `3cd5745` 的 Decode 延迟比为
F32=0.598409、Q8_0=1.169410、Q4_0=0.440795，均通过原门槛。Q8_0 在此观测中
较慢约 16.9%；这些比值不单独归因于本轮 Scalar F32 改动，也不作所有配置均提速的结论。
main 的原始 [GPTQ](https://github.com/aiqubits/quantinfer/actions/runs/50629582247/job/156225095084)
也已成功并复核：319 行、4-bit/group32、damping=0.01、无 activation order；
311 源、196 投影、115 未变 tensor、六条留出、两容器/两预算，Top-10=7/6/9/10/9/8，
6 个原始 API ZIP 成员已核验，311 个产物 tensor hash 与 source77 相同。
main 的原始 [AWQ](https://github.com/aiqubits/quantinfer/actions/runs/50629582247/job/156225095144)
也已成功并复核：原 831 行、40 点搜索、112 个 GQA scale 与 140 个 clipping 记录，
196 投影/56 norm/59 未变 tensor、六条留出、两容器/两预算；Top-10=7/7/8/10/6/6。
11 个原始 API ZIP 成员已核验，311 个产物 tensor hash 与 source77 相同。
本轮未重启该任务，也未改变原 180 分钟预算、输入、网格、位数、group 或门槛。
保留的既有
[SmolLM2 GPTQ 作业](https://github.com/aiqubits/quantinfer/actions/runs/50629582213/job/156225095278)
失败：holdout 1 的 KL=0.6397892039456728>0.5、Top-10=5<6。它与
[旧 main 366f 作业](https://github.com/aiqubits/quantinfer/actions/runs/50579952032/job/156070662480)
的完整子进程日志逐字节相同，测试、GPTQ provider、校准/留出输入和工作流字节也未变。
两次失败及各自 API/源码均保留，后续产物 parity 未执行，不计通过；
本轮未增加该 checkpoint 验收，亦不声称实际 main 的 Model Conformance 全绿。

两份方案的 40 项已逐项绑定当前实现与执行证据：38 项在本轮范围内完成限定验收，
第二个 checkpoint 和其它硬件的新增验收两项按用户范围排除。既有 98 个源码/契约
文件中 95 个字节未变，变更的 20 个路径另行绑定；QIF 第 10 节字节未变。
实际 main 共 28 作业：25 成功、上述一个既有失败、两个原配置跳过；26 个已执行作业
均已核对 checkout 和原日志。最终文档提交的 CI、合入后的 main CI 和源码/协议一致性
按 #57 的实际记录核验，初稿 CI 不替代最终提交的检查。

### 后续改动与测量范围

Scalar F32 行主序回退改为直接遍历同一连续 RHS 行，移除内层逐元素可失败取值；
每个输出的累加顺序、分块、线程调度与共享权重保持。624 个配置及实际执行的旧/新
探针 87,205 个输出逐位相同。本机原默认 F32/Q8_0/Q4_0 配对协议的 36 个原始进程
已核验；7208 到 74b2 的 F32 Prefill/Decode 中位数比为 0.318055/0.502304。
这是对应源码、输入、默认 Scalar 构建和主机下的对照，不作其它配置的通用加速结论。
准备阶段发现的跨 worktree 共用 Cargo target 产物已在模型比较前排除，实际对照均
使用独立、初始为空的 target 重建；其错误来源记录保留。

`*.process.json` 记录串行等待子进程的 user/system CPU、page faults、context switches
及可见 cgroup 配额/统计/pressure。显式 `--trace-phase-resources` 另记录四阶段的
进程全部线程 CPU/fault；默认不启用，接口和计时范围见 [benchmarks](../../benches/README.md)。

[独立诊断 50615421698](https://github.com/aiqubits/quantinfer/actions/runs/50615421698)
完成 8 个进程 / 32 个 phase。参考身份明确为 `3c591e6` 加精确 observer patch/module
摘要；它不冒充原固定参考二进制。perf 原始预检因权限限制失败，报告为 unavailable；
没有把不可用硬件计数记为 0。此运行 `acceptance_result=null`，未回放完整矩阵前序历史，
也未复现旧峰值；不用于替代验收或解释历史原因。

### 本轮新增确认的历史失败

| 原始来源 | 原门禁失败及范围 | 保留结论 |
| --- | --- | --- |
| [main 366f / 50579952032](https://github.com/aiqubits/quantinfer/actions/runs/50579952032) | 默认 Scalar F32 Decode 中位数比 1.398928>1.35；随后 Q8/Q4 等步骤未完成 | 原运行失败；未执行部分不计通过 |
| [7208 / 50599664348](https://github.com/aiqubits/quantinfer/actions/runs/50599664348) | 完整 15/19/152 中 18 通过，current Q4 GGUF Prefill/TTFT spread=1.3195>1.25 | 失败与全部原样本保留，根因未证实 |
| [74b2 / 50604823512](https://github.com/aiqubits/quantinfer/actions/runs/50604823512) | 完整 15/19/152 中 18 通过，reference native Q4 Prefill/TTFT spread=2.1058>1.25 | 失败与严格汇总拒绝保留，根因未证实 |

77 的本地和云端首次完整运行通过，是新的源码和实际主机观测，不把上述失败改记为通过。
原参考、输入、留出、位数/group、搜索网格、预热、采样数和门槛均未调整。
原始分片汇总在不同解包目录的遍历顺序可能不同；独立复核按四个唯一分片名核对每个
完整对象及主字段，host/source、case 顺序和原始比值仍逐项严格一致，未排序或删除样本。

本 PR 的原始报告与复核工具追加到既有 [证据入口](evidence/qwen3-x86-2026-12/manifest.json)，
以 `current_delivery` 为本轮入口，较早 candidate/publication 字段保留各自历史身份。
原 3970 个 bundle 成员的全部字节和原 202 条 API 身份均保留；当前数量、成员路径和
摘要以索引为准。原始计时、逐 token 质量、失败及 source 身份完整保留；大体积独立
oracle 数组只按明确白名单保存原 API、路径、字节数和 SHA-256。
本地报告/源码输入先冻结，再归档和独立复核，后续状态更新不改写已归档字节。
本报告与归档均冻结在自身最终提交前，实际发布状态通过 #57 的最终 head、merge 和
对应 CI 记录闭合，不循环追加自身未来的提交或检查结果。

---

**以下保留先前已核验源码与 main CI 的冻结快照。** 验收源码已通过
[#46](https://github.com/aiqubits/quantinfer/pull/46) 合入 main `366f5c8`，
实际 Git tree 为 `e5e335fdc9754db1d9415e51abe9317c84dd90b5`，与完整验收源码
`eba5678` 相同。该源码包含 #35/#37/#38/#40/#45 及 #47/#49/#50/#51/#52/#53/#54/#55，
覆盖高级校准的完整 FFN/GQA 目标、x86 归约顺序、K Prefill 与 GGUF 加载、
完整 QIF/2K 门禁及两份 logits 预算修复。九次合入的实际 parents/tree 均已核对。

本地及一次独立云端完整 15/19/152、两端软件、三算法、公开七变体、F16 KV、
资源与手动 full 均已从原始数据复核。首轮云端参考侧稳定性失败及其它历史失败
保持原结论，未证实的原因不归因。main 上的 13 份协议及 98 个源码/测试摘要
与已验收代码逐项相同；实际 main CI 七个作业均已成功，逐个日志核对 checkout 为
`366f5c8`。40 项对照中的 38 项有实现及限定范围证据，另 2 项按用户范围排除新增验收。
逐作业检查另发现合入过程重复运行的两个稳定性失败及一次 HTTP 429 输入拉取失败；
完整 15/19/152 原始矩阵已复算为 17 通过、2 失败，八作业终态及原严格汇总均已核对；
三种 K 数值共 36 组通过。详情见下文，未把性能失败改记为通过。
14 个源码 PR 均已处理；#38/#45 为“由 #46 集成”关闭，没有标记为各自单独合入。
另一次完整矩阵为 18 通过、1 项 reference Decode 稳定性失败，三种 K 数值 32 组
通过；其原始范围、严格汇总和失败同样保留，不把额外失败拼为完整通过。
本报告由 [文档 PR #48](https://github.com/aiqubits/quantinfer/pull/48) 发布。
快照冻结在文档合入前；文档实际 merge、最终 main 的非文档代码/协议核对及其 CI，
以该 PR 和 GitHub 检查的实际记录为准，不在报告中预填未来提交或结果。
原始模型报告保留 EBA/各阶段自己的源码身份；最终文档 tree 的变化不改写验收代码 tree。

## 历史交付快照（EBA / main 366f5c8）

| 项目 | 已核验结果 | 边界与发布记录 |
| --- | --- | --- |
| 已完成：高级量化整模型质量 | #55 的 GPTQ/AWQ/AutoRound 均已直接通过并独立复核。AWQ Top-10=7/7/8/10/6/6，311 源、196 投影、56 归一化、59 未改 tensor、两容器和两预算检查通过；实际已接受 AWQ 产物在 #55 的八组 CPU parity 也通过。旧失败保留 | 原 831/319 行、40 点搜索、32 次 AutoRound 迭代、六条留出、4-bit/32、KL≤0.5、Top-10≥6 均保持不变；不扩大为其它 checkpoint 或输入的质量保证 |
| 已完成：当前源码综合验收 | #55 本地及独立云端完整 15/19/152、软件两端各七作业、三种 K 数值 32 行、公开七变体、F16 KV、堆与服务均已直接复核。手动 full 的 36 组 QIF、2K、36 组 CPU 数值、18 份旧标量配对、8 次堆审计及 308 秒服务也已通过。首轮云端完整 18 通过、1 项 reference 稳定性失败保持原结论，原因未确定 | 原输入、样本数、门槛、失败与 source 身份均保持；限定回归矩阵通过不构成最终 main 发布验收 |
| 已完成：main 源码与 CI 核对 | 九次实际 source merge 的 tree 均与验收代码相同；main `366f5c8` 的实际七作业 CI 通过，40 项对照、98 个源码/契约文件和 13 份协议已核验 | 模型报告保留原 source；最终文档合入后的非文档代码、协议和 CI 通过 PR #48 实际记录核实 |
| 交付文档与证据 | [证据清单](evidence/qwen3-x86-2026-12/manifest.json)记录已核验的源码/main-CI 冻结快照及全部失败；发布入口为 [#48](https://github.com/aiqubits/quantinfer/pull/48) | 快照不预填自身未来 merge SHA 或 CI；实际发布状态由 PR/check 记录提供 |

集成阶段 `2aea010` 的本地和远端完整工作负载均已通过，公开质量与 mixed precision 已随 #43 合入
main，GGUF 有界转码已随 #42 合入，显式 F16 KV 已随 #44 合入；这些不再列为未实现功能。
full 范围校验、K output-row SIMD 和两份同时存活 logits 的预算修复现已随 #46 进入 main。

## 源码边界

| 阶段 | PR head | 实际 PR checkout | 相同 Git tree |
| --- | --- | --- | --- |
| 集成 #46 | `2aea010e7beff1aa8cc45e3d8b380b928a4a0929` | `e45eddd1c91d48fd24cdd892e56246b83ac0ac32` | `837f9fac9f82f7efb6489d677bde4a356eef9f0e` |
| AWQ 候选 #47 | `9861a2066b87c56a17f9d04a64fb6bf75529253c` | `7e79ea1fe74d73ecdc45ffe807e519dfa6b0abe1` | `4f05606e26129836b89a3a31708bf234f3d40e7f` |
| 缩放上下文 #49 | `8e7396eb4458f5a23d9c4b47c7b177e516d9b8a4` | `b1c7bac23ed06bf9205f28421eaca20b9abe0230` | `0001b9d85314cdb8a48d1558d9761a6ee972ae4d` |
| x86 归约 #50 | `b4d9ee3d16c3ebc42a03e0d898b5e6e3113d1921` | `df64c15b02a602c5ea12d22f777023fefd121843` | `d7e03eb66306342d9725d06ea7cecf52391668c9` |
| Down 完整 FFN #51 | `d899f01cf244e2ac0c6283533c2452bafd0f4c88` | `eb0c5b9233c53072d4fea89cf3c0f1d09dc7e2fe` | `91ef6d5191036aead8b5d46dfc6fd71f092771d4` |
| K 数值 CI 拆分 #52 | `3aa05543b219c060c161f19ef6d30217d9809b77` | `861b27deb0e9de0593ce26198d6b30cb08367ac5` | `b21cccf236b423ec79e69b7e61ab65facc3d86a3` |
| GQA 共享通道 #53 | `ce1632b8ecf2943b1a2e380851202d890025e354` | `a2296de21438eebba8de88f137b6a89cf0145c73` | `a176ea91b49eccb2796470d8a385f93af56b16a0` |
| K Prefill 行复用 #54 | `f0fdc8598b1cb83ee65cdcebeaf8c6dfb5bcce9d` | `2022c9f26858e75b676f2be564b20fcd063081ea` | `3fc8971ccb3261b662aa78656b57d7942b40da5e` |
| GGUF 浮点转置 #55 | `eba56783502acc1250fcc7d5526bcec89b2853c7` | `9f334c3afa1ad35884555e21c1a1ebca1eba5343` | `e5e335fdc9754db1d9415e51abe9317c84dd90b5` |
| 源码实际合入 main（#46） | `366f5c84e0569dc54a8a3bfa04c54825a34c1817` | —（main push） | `e5e335fdc9754db1d9415e51abe9317c84dd90b5` |

报告保留原始 checkout SHA，不把旧报告改写为新提交通过。Git tree 相同时同时保留
head 与 checkout。ZIP 先核对 GitHub API SHA-256，再核对内部报告、执行范围和数据。
手动触发的集成 full 作业实际使用 `2aea010e` 本身；上表的 `e45eddd1` 是该阶段
PR 事件的 checkout，不能用于替换手动作业报告里的源码 SHA。`9861a20` 和
`b4d9ee3`、`d899f01` 的手动 full 作业也分别使用各自 head 本身。

`3aa0554` 相对 `d899f01` 仅改动工作流和聚合布局回归测试；Rust、Cargo/工具链、
测量 driver、数值 harness 与模型夹具均未改变。在独立 target 实际重新编译后，默认
CLI、默认 converter 及包含 GPTQ/AWQ/AutoRound+cpu-simd 的 converter，分别与
`d899f01` 的实际程序逐字节相同。模型代码验收仍保留原 source，CI 编排用新 head
单独验收；此等价证明不将 AWQ 或原超时运行记成通过。

## 集成阶段已核验的结果

| 能力 | 实际证据 | 适用边界 |
| --- | --- | --- |
| QIF wire core | 默认 CI 的跨语言、资源边界、fuzz 与格式测试通过；详见 [QIF conformance](../formats/qif-conformance.md) | 固定矩阵与 fuzz 不是所有恶意输入的等价性证明 |
| 原生 QIF 发布、独立参考 | `2aea010`、`9861a20`、`b4d9ee3` 及 `d899f01` 的 full 作业均已完成 6 精度×2 profile×3 codec，共 36 组，每组 311 tensors；26/46/15/2048-token 完整/分块 logits 与 KV、36 组 CPU 数值和 18 份旧标量配对样本均已复核 | `d899f01` full 已直接复核；这些 CPU dispatch 使用 native row-major，长输入是 256，不能代替高级量化 output-row 产物的检查 |
| 工作负载 | `2aea010` 本地及 [远端矩阵](https://github.com/aiqubits/quantinfer/actions/runs/50506545227)各完成 15 个产物、19 项用例、152 个原始进程样本；全部按原门槛复算通过，15 个产物的完整摘要清单两端相同 | 本地 guest affinity 为 2/4/6/8；远端各性能分组使用两个物理核心。每项 current/reference 同机，分组之间可有不同 CPU/ISA；不作独占宿主机或锁频保证 |
| K SIMD | 同一远端矩阵中三种 K 各完成 12 组 Scalar/AVX2/AVX512×1/4 workers×26/256 输入，logits 与完整 KV 最大差异均 0 | 实际 kernel 单独记录；选择某个 ISA 不代表所有算子都使用该 ISA |
| 公开质量 | [七变体作业](https://github.com/aiqubits/quantinfer/actions/runs/50506545294)全部通过；各变体的 1024 个 WikiText NLL、32 道 PIQA 的原始/长度归一化评分均已复算 | 冻结的小规模回归集，不是完整排行榜；不替代高级校准算法的留出验收 |
| Mixed precision | 重算 196 投影选择：46 Q4_K、41 Q5_K、66 Q6_K、43 Q8_0；总 encoded payload 1,584,914,432≤1,584,921,856 bytes；115 项非投影 hash 不变；PACKAGE parity 通过；不可能预算/耗尽 frontier 均拒绝 | 逻辑 encoded payload 预算不等于 RSS，不计 padding、压缩、metadata 与运行时内存，不扣 alias 重用 |
| F16 KV | [当前作业](https://github.com/aiqubits/quantinfer/actions/runs/50506545318)通过四输入质量、完整 KV/full-chunk、官方 EOS 及配对门禁；9 份原始报告与日志已核验 | F32 权重、native/SINGLE-none、单核 2K；F16 显式启用，默认仍是 F32；未验收 Q4 权重下的 F16 KV 或 HTTP 的 F16 选择 |
| Rust 堆分配 | [堆审计](https://github.com/aiqubits/quantinfer/actions/runs/50506545291)八次测量通过，覆盖 26/7/1-token 分块、2K/32 分块及清空 cache 后复用；所有峰值低于未加余量的 MemoryPlan，保留字节恰好等于 KV+workspace payload | 是请求的 Rust heap 大小，不是 RSS、allocator/native 分配、加载或严格 OOM 上限；64 KiB 元数据余量保持不变 |
| 服务 | [服务作业](https://github.com/aiqubits/quantinfer/actions/runs/50506545239)完成 301.63 秒、128 请求、32 断开、并发 4；活跃 512-token SSE 流跨失败/成功重载且原流逐位一致 | native Q4 的有界配置；不扩展为任意 codec/精度/时长/并发的保证 |
| GGUF 有界转码 | #42 已合入 `69a655b`。八编码×两布局×三 codec×两 profile 与 owned 转换逐字节相同；约 288 MiB 合成输入在 160 MiB 地址空间下完成六组合；真实 3.01 GB F32 转 SINGLE-none 在 2 GiB 限制下完成，峰值 RSS 675432 KiB，输出摘要与独立 QIF 相同 | 与最大 tensor 有关；alias 可同时保留两个 tensor，另有 codec workspace。真实资源只覆盖 F32/native/SINGLE-none；兼容 GGUF runtime loader 保持原策略 |

### 公开质量分数

| 变体 | 相对独立 F32 的 PPL | PIQA 正确数 | 按 token 归一化正确数 |
| --- | --- | --- | --- |
| F32 | 1.000000 | 22 | 23 |
| Q8_0 | 0.998314 | 22 | 23 |
| Q4_0 | 1.174256 | 23 | 23 |
| Q4_K | 1.139501 | 24 | 22 |
| Q5_K | 1.078441 | 23 | 23 |
| Q6_K | 1.011701 | 22 | 23 |
| Mixed | 0.998229 | 23 | 23 |

F32 每 token NLL 的最大独立差异为 0.000102639，低于 0.003。所有变体的 PPL
比率≤1.25，PIQA 两种评分各自最多损失 2 题。选择与门槛在评估前冻结，imatrix
使用独立的 WikiText validation 512-token 切片；测试使用 WikiText test 和未过滤的
前 32 道 PIQA validation。原始数据与两种评分同时保留。

### 已测性能与内存

- 本地 Q4_0 2K/4 线程相对 `3c591e6`：Prefill 0.704297、Decode 延迟 0.832725、峰值 RSS 0.987280 倍；这是一项已测配置。
- 本地默认 CPU 构建、原 `3af4242…` GGUF、固定 CPU2，对原 `3cd5745` 做三组配对：F32 Prefill 0.835112、Decode 延迟 1.143819、TPS 0.874415、峰值 RSS 0.897176 倍，原门槛均通过。旧 AMD 阶段失败仍保留。
- 当前 F16 KV 在 AMD EPYC 7763 单核 2K 上：RSS 中位数 2979428→2745884 KiB，比率 0.921614；Prefill 0.956226、Decode 延迟 1.040937。KV 加单层解码 workspace 为 F32 的约 53.57%。
- 集成 full 作业的旧标量配对另在远端通过：F32/Q8_0/Q4_0 Decode 延迟比率分别为 1.206612/1.193870/0.474302（原限制 1.35），18 份原始进程报告和中位数均已复算。精确值见归档复核 JSON。
- 较早 #44 在 Xeon 6975P-C 的 Decode 比率为 0.792474；与本次 AMD 结果分开，不声称所有配置均加速。helper 计时不转记为整模型性能；能耗未测。

## AWQ 修复与失败历史

以下各修复阶段按时间顺序保留当时的结果。“尚未完成”“待运行”等文字描述对应
阶段的状态；该阶段源码结论以其对应的历史交付快照为准；本轮候选以文首 77c4197 节为准，不能把后续通过改写进早期报告。

`c6adf786` 的本地完整运行失败（5416.07 秒，exit101），六条 Top-10 为
8/8/9/10/5/6；数组 sample4（第 5 条）KL=0.0002681228678311022，Top-10=5。
其 [远端运行](https://github.com/aiqubits/quantinfer/actions/runs/50499485642)也失败
（9316.40 秒），六条为 7/9/8/10/5/6，第 5 条 KL=0.00022199339002625134。
远端实际 checkout `7a9578e1adcc0499faba563b35f3e4b26a412e4c` 与 head 具有相同
Git tree `6d8ecfe66cfd581119e15eb4e85ea37192c482b4`。两次均未接受或发布产物。

独立合成反例确认：三个完整投影的裁剪误差各自下降时，完整量化 SwiGLU 的
MSE 仍可从 0.0060410555 升至 0.0061900541。#47 增加真实 packed 权重下的
完整 attention/FFN 检查，保留投影判据，只接受不增加固定校准重建误差的裁剪；
评估失败恢复浮点权重，并检查额外 workspace。输入、位宽、搜索网格、留出与门槛均不变。

`9861a20` 的两个默认 CI、本地 release 构建、三项 AWQ SIMD 回归和 Clippy 已通过。
独立 Torch 使用冻结的 F32 反例字节，scalar/AVX2 均通过。但该源码的真实 AWQ
随后在两端均失败：本地 5563.66 秒，Top-10=6/9/9/9/5/6，第五条
KL=0.0003114478805955138；远端 6683.80 秒，Top-10=7/9/8/9/5/7，第五条
KL=0.00026048034814000397。两者均未接受或发布产物。
集成 `2aea010` 的 AWQ 也失败（6659.93 秒，Top-10=7/9/8/10/5/6），与其它
通过的 runtime/格式/性能作业分别记录。

完整块修复的 `74c1c6a` [远端作业](https://github.com/aiqubits/quantinfer/actions/runs/50510176887)
已失败（5663.49 秒），六条 Top-10 为 7/9/8/9/5/7，第五条
KL=0.00026048034814000397、Top-10=5<6。两层 FFN（2、27）裁剪回退已触发，
但整模型仍不满足门槛，未接受或发布输出。该提交与 `9861a20` 的差异仅在独立
Python 夹具加载和 Rust `cfg(test)` 解码；生产 AWQ 代码相同。两次运行分别保留。

后续独立合成反例进一步发现：Gate/Up 缩放搜索若保留浮点 Down，会选出实际量化
MSE 更差的候选。冻结的 64→128→64 夹具中，旧目标选择 ratio=0.425，实际 MSE
41.40139；同一 40 点网格以量化 Down 评分时选择 0.375，MSE=40.09022。
夹具 SHA-256 为 `353cd2c75267d3baf4182d6c0b0574c078bc277f241e950708f4e899188398ca`。
#49 的 `8e7396e` 在搜索阶段使用 packed Output/Down 配套投影，保留浮点块参考、
预算检查和错误恢复；独立 Torch scalar/AVX2、本地 release 22 项 AWQ 测试、
Clippy 与两个默认 CI 均已通过。固定核心工作负载完成后才启动本机编译和真实 AWQ；
该阶段的两端失败结果见下文。

`8e7396e` 的远端 AWQ 随后失败（5948.55 秒），六条 Top-10 为 9/8/8/10/5/5，
第五、六条 KL 分别为 0.00016435701748563687 和 0.13286764427338688。
实际为 AMD EPYC 9V45 / AVX512 / 1 线程；311 项源 tensor、固定 831-row 输入及
84 项缩放上下文记录已核对，195/196 私有投影摘要与失败的 `9861a20` 不同。
候选在质量门禁前退出，payload verification 和 artifact parity 未执行，未接受或发布
该输出；报告里的 196 投影与 56 normalization 摘要只标为私有候选记录。
其本地运行与 #50 的当前源码验收分别保留，不能由一个阶段推定另一阶段的结果。

同一 `8e7396e` 的本地 AWQ 也已失败（exit101，5745.38 秒），六条 Top-10 为
6/8/9/9/5/7，第五条 KL=0.00019505982052930268。实际 ISA 为 AVX2，与远端
AVX512 有 187/196 私有投影摘要不同。两端 311 项逻辑 tensor、固定输入和参数均相同，
原 manifest 除 model_id（`qwen3-sequence-f32` / `qwen3-f32`）外一致；不同的控制区
inventory 摘要保留原值。两次均未接受模型，容器/预算后续验收未执行，不计为通过。

`9861a20` 的其它已完成作业也已下载并复核：公开质量七变体的原始 NLL/PIQA
评分和 mixed 196 投影预算全部通过；堆审计八条记录峰值低于未加余量计划，保留量
等于 payload；服务完成 307.10 秒、108 请求、27 断开及活跃重载。F16 KV 在 AMD
EPYC 9V74 单核 2K 上的 RSS 比率为 0.921658、Prefill 0.997356、Decode 延迟
1.017790，四条数值记录与九份原始进程报告均已核对。以上均绑定实际 checkout
`7e79ea1f`，不依赖旧集成结果转记。
同一候选 GPTQ 的六条留出 Top-10 为 7/6/9/10/9/8，AutoRound 为
8/8/8/9/9/8；两者 311 项源 tensor、196 项投影、115 项非投影及容器/预算记录均已核验。

但其 [工作负载作业](https://github.com/aiqubits/quantinfer/actions/runs/50511815001)
容器分组失败。五项中四项通过，PACKAGE-zstd 参考侧 Prefill 为
2681.48/1436.79/1420.36 ms，spread=1.8879>1.25；TTFT 同时失败。
完整矩阵 152 份原始样本已全部复算，18/19 通过，唯一失败为上述稳定性门禁，
未丢弃样本，原因未确定；三种 K 各 12 组数值检查的 logits/KV 差异均为 0。
本机另以新构建的
`9861a20` 源码执行一次完整 15/19 矩阵，固定核心 2/4/6/8，AWQ 的全部线程固定在核心 0；
现已完成并复核通过全部 152 份原始进程样本，15 个产物清单与集成阶段相同。
Q4 native 2K/4 线程的 Prefill/Decode/RSS 比率分别为 0.729501/0.783357/1.000005。
数据、门槛与样本保留策略不变；这不将原远端失败重写为通过。

`9861a20` 的 full36/2K 也已完成独立复核，18 份旧标量配对样本的 Decode 比率为
F32 1.214、Q8_0 1.181、Q4_0 0.468。随后在相同路径、target 和默认 cpu-simd 配置中
强制重新编译 `8e7396e`，CLI 与 converter 均与测量时的 `9861a20` 二进制逐字节相同。
该证明仅覆盖这两个阶段，不能转用于修改 runtime 的 `b4d9ee3`。

`8e7396e` 的远端完整矩阵也已复算 152 份原始样本：18/19 通过，PACKAGE-none
参考侧 Decode 三次为 996.543562/999.944049/1310.869497 ms，spread=1.3154>1.25，
因此整体失败。三种 K 数值门禁通过；波动原因未确定，未丢弃或替换样本。

## x86 归约修复阶段

`8e7396e` 的 [AutoRound 作业](https://github.com/aiqubits/quantinfer/actions/runs/50523215405)
失败（1143.93 秒），六条 Top-10 为 7/5/6/9/9/8，第二条
KL=0.00007625965490839516、Top-10=5。与通过的 `9861a20` 相比，311 项源 tensor、
tokenized 输入、参数及 producer 可执行文件摘要相同，但 193/196 投影 payload 不同。
通过阶段实际为 AVX512，本次为 AVX2；前三项 Q/K/V payload 相同，首次差异从
layer0 attentionOutput 开始。此前观察本身不构成整模型根因证明。

独立 32 项合成反例确认了实际算术缺口：Q4/Q8 output-row 的旧 AVX2 与 AVX512
采用不同归约树。全为 signed code=1、scale=1，输入索引 0/8/16/24 分别为
1/2^-25/-1/2^-25 时，旧 AVX2 为 2^-25，固定 16-lane 树为 2^-24。
#50 统一 Scalar/AVX2/AVX512 的块归约树，并保持 scale 在块和之后应用；packed 与
unpacked output-row 共用同一语义。native row-major、F32 和 K 路径的算术未改变。

`b4d9ee3` 本地默认 workspace 313 项、SIMD workspace 315 项、校准 converter
31 项软件测试均通过，Clippy 通过。PR 与 push 两个默认 CI 各七项通过，PR 日志
明确记录 AVX2 和 AVX512 归约测试实际执行。受影响的 Q4 GGUF 256-token/4 线程用例
保留一对 warmup 和三组配对，共八份进程报告，Prefill/Decode/RSS 比率为
0.833824/0.943822/0.999987，原门槛全部通过。这仅是一项受影响用例的证据。

同一当前源码的服务与堆审计原始产物已复核：服务完成 302.67 秒、80 请求、20 断开、
并发 4 和活跃 512-token 流重载；八次堆峰值均低于未加余量计划，保留量等于 payload。
当前源码的 [F16 KV 作业](https://github.com/aiqubits/quantinfer/actions/runs/50528103211)
也已完成复核：四类数值输入和九份原始进程报告通过，AMD EPYC 9V74 单核 2K 的
RSS 比率为 0.921581、Prefill 0.983898、Decode 延迟 0.998061。范围仍为 F32 权重、
native/SINGLE-none、显式 F16 KV；不扩大为其它权重或 HTTP 组合。
当前候选的 AutoRound 已在本地和远端完成，六条 Top-10 均为 8/8/8/9/9/8。
两份报告各自的 311 项 source、196 项投影、115 项未改动非投影、两份容器快照与
两次预算拒绝全部复核；本地 AVX2、远端 AVX2 和此前通过的 `9861a20` AVX512
所生成的 196 项投影 payload 摘要全部相同。这支持归约修复的实际效果，范围限定于
固定输入和该 AutoRound profile。

另以本机实际 AutoRound QIF 执行 output-row 数值验收：Scalar/AVX2×1/4 线程×
26/256-token 八组全部通过，生成 token 一致，logits 和完整 KV 差异均为 0。
每项一份计时样本只用于数值验收，不推导性能结论；本机没有 AVX512 实模型结果。
同一冻结源码的 AWQ 在新目录运行后已失败（详见下文）。GPTQ 通过并完成复核：
六条 Top-10 为 7/6/9/10/9/8，311 项源 tensor、196 项投影、115 项未改动非投影、
两份容器快照和两次预算拒绝均通过；其 196 项投影摘要与此前通过的 `9861a20` 相同。
AutoRound 和 GPTQ 通过不能替代独立的 AWQ 门禁。

`b4d9ee3` 的 [full36/2K 作业](https://github.com/aiqubits/quantinfer/actions/runs/50528434919)
也已下载并复核：36 个发布组合、四类独立参考输入、36 组 CPU 数值、18 份原始标量
配对样本均通过；F32/Q8_0/Q4_0 Decode 比率分别为 1.257214/1.087832/0.612338，
均在原 1.35 限制内。八项堆测量和 303.78 秒服务也通过，包含 144 请求、36 断开及
活跃 512-token SSE 重载。保留实际源码 `b4d9ee3`，不转记为新候选结果。

`b4d9ee3` 的本地 AWQ 随后结束（exit101，5869.01 秒），六条 Top-10 为
9/8/8/10/5/5，第五、六条仍低于 6，未接受或发布模型。实际 AVX2 的 196 项私有
投影、56 项 normalization 摘要及全部六条 KL，与此前 `8e7396e` 的远端 AVX512
失败报告相同。311 项源 tensor、固定 831 行和参数、原程序摘要均已核对；这支持
归约一致性的实际效果，同时明确它没有解决 AWQ 质量。payload verification、容器和
预算后续验收因质量拒绝而未执行；后续 `d899f01` 的两端真实失败也已独立保留，见下节。

该阶段的远端 AWQ 也已失败并复核（7852.60 秒，实际 Xeon Platinum 8573C / AVX512）。
其 196 项私有投影、56 项 normalization 与六条 KL 均与本地 AVX2 完全一致，
Top-10 同为 9/8/8/10/5/5；原始 API ZIP、全部内部摘要和失败日志分别保留。

当前 [工作负载作业](https://github.com/aiqubits/quantinfer/actions/runs/50528103176)的
baseline 分组已失败：F32/SINGLE-none/26-token/2 线程的参考侧 Decode 为
694.280436/894.067411/713.162103 ms，spread=1.2878>1.25；该用例的延迟/RSS
中位数比率满足门槛。baseline 与 containers 两个分组共 96 份原始进程样本已复核，
12 项中 11 项通过。随后 GGUF 分组四项的 32 份原始样本也已复核通过，
Q4_K/Q5_K/Q6_K/Q4_0 的 Decode 比率分别为 0.968866/0.961548/1.002854/0.907489。
native K 分组随后也完成，四个分组全部 152 份原始进程样本已复核：15 产物、19 项
实际定义/输入/线程与样本覆盖完整，18/19 通过，唯一失败仍为上述 F32 稳定性门禁。
三种 K 各 12 组 Scalar/AVX2/AVX512×1/4 workers×26/256-token 数值记录均已复核，
logits 和完整 KV 差异全部为 0。原失败不因其它记录通过而改记。

随后同一 `b4d9ee3`、相同产物字节与相同 26-token/2 线程用例在固定核心 4/6
执行一次独立测量，保留八份进程报告与 stdout，原门槛全部通过；Prefill/Decode/RSS
比率为 0.828800/0.943114/0.999964。该结果单独记录，不能覆盖原 CI 失败或证明
其波动原因，也不将局部测量写成当前源码的完整 19 项验收。

为完成当前源码的完整范围，2026-12-19 20:03 UTC 另启动一次完整本地 15 产物、
19 用例矩阵，固定核心 4/6/8/10，校准分别固定在核心 0 和 2。它保留原始 152 份
进程样本、原 warmup/交替顺序与全部固定门槛，冻结实际源码、CLI、converter 和参考
二进制。该测量已于 21:12 UTC 完成（exit0），15 个产物、19 项用例、152 份原始
进程数据全部按原门槛复算通过；全部产物清单与集成阶段相同，源码和二进制摘要未变。
完整本地测量与原 CI 失败分别保留，不重写原失败或推断其原因。

当前源码公开质量七种变体已全部完成复核：F32/Q8_0/Q4_0/Q4_K/Q5_K/Q6_K/Mixed
各自的原始 NLL/PIQA 和两种计分全部通过；各自 311 项 tensor 清单与此前 `9861a20` 相同。
Mixed 的 196 个投影仍选择 46 Q4_K、41 Q5_K、66 Q6_K、43 Q8_0，encoded payload
为 1,584,914,432≤1,584,921,856 bytes；原始 imatrix、全部源摘要、两种容器和两次
预算/frontier 拒绝均已核对。该小规模公开质量回归仍不替代高级 AWQ/GPTQ 留出验收。

## Down 缩放完整 FFN 修复阶段

旧 Gate/Up 合成夹具用于检查后续 Down 时，线性与完整 FFN 的最佳候选相同；
它不证明这一处存在问题。另以独立随机矩阵进行预声明的有限检查，冻结 seed3 的
F32 字节，SHA-256 为 `d9e6f93f53d108664b2beaaffca432769225e4aa15cc6094d4f1e1b7f646f126`。
该夹具没有接触 checkpoint、校准提示或留出：Down 线性目标选择 ratio=0.225，
折叠后 Up 也会重新量化，完整 FFN 的 MSE 为 0.07182285，而不做该缩放为
0.06639796，约增加 8.2%；同一 40 点网格的完整 FFN 最优项为 ratio=0。

独立 Torch 已从冻结字节复核全部 40 项误差。仅增加测试的提交
[`a459b9e`](https://github.com/aiqubits/quantinfer/commit/a459b9e5a66e687004d658ed98549cea97faca8e)
把同一输入放入实际 Rust 量化 FFN，[软件 CI](https://github.com/aiqubits/quantinfer/actions/runs/50535442696)
已全部七项通过，日志确认非 ignored 的实际 Rust 回归执行通过，复现了同一完整 FFN
退化。该旧线性目标同时遗漏实际量化 Gate/Up 激活及 Up 补偿后的重新量化，不能仅凭
这个反例把原因单独归结为 Up 重量化。

在复现通过后，#51 的 `d899f01` 增加 packed 候选接口，保留旧 `search_scales` 回调
语义；Down 搜索逐项使用量化 Gate、补偿后重新量化的 Up 与实际量化 Down，按完整
FFN 误差选择，完成后恢复原权重再折叠所选变换。临时权重与输出/中间量的预算在复制和
修改前检查，成功、回调错误和预算拒绝的恢复路径均有测试。

该源码的 push/PR 两个默认 CI 各七项通过，包括全部校准特性的测试与 Clippy。
专项步骤先核对两项测试确实注册，再要求两项非 ignored 测试成功；实际 Rust 输出中
旧选择 ratio=0.225、MSE=0.07182284017，新选择 ratio=0、MSE=0.06639796380，
且全部 40 项候选与独立参考核对。以上是合成和软件证据，真实 Qwen3-0.6B 三算法的
[作业 50538804185](https://github.com/aiqubits/quantinfer/actions/runs/50538804185)
中，AutoRound 已通过并完成原始报告复核：六条 Top-10 为 8/8/8/9/9/8，196 项
投影摘要与 `b4d9ee3` 相同；311 源 tensor、115 非投影、32 次迭代及改善判据、
两份容器快照和两次预算拒绝均已核对。GPTQ 随后也已通过并完成复核：六条
Top-10 为 7/6/9/10/9/8，196 项投影摘要与 `b4d9ee3` 相同；311 项源 tensor、
115 项未改动非投影、两份容器快照及两次预算拒绝全部核对。AWQ 随后在本地和远端均失败，见下文。
数据、参数、搜索网格和质量门槛保持不变。

该源码已另行完成 full36/2K、公开质量、F16 KV、堆和服务等验收。其
[工作负载作业](https://github.com/aiqubits/quantinfer/actions/runs/50538804088)的容器分组
已出现两组 current Decode spread=1.2821/1.3141>1.25，整体不能记为通过；该分组
五项中的三项通过，全部 40 份进程样本已核对。原始 ZIP 字节及内部文件摘要表保留，
原因尚未确立。

随后新源码 baseline 分组七项用例全部通过，56 份原始进程数据已复算，三个产物的
定义、输入/实际线程及完整 payload 清单均核对，清单与本地完整 `b4d9ee3` 相同。
GGUF 分组四项随后也完成并复核，32 份原始进程数据全部通过；
Q4_K/Q5_K/Q6_K/Q4_0 的 Decode 比率分别为 0.960582/0.973288/0.959028/0.932276，
四个预期产物的定义、输入/线程和清单均已核对。当前远端已核验三个分组、16 项
用例、128 份进程数据，其中 14 项通过、两项失败。native K 原分组随后超时，
三项 native K 性能未执行，完整矩阵没有通过。

原 K 数值步骤把三个格式放在同一 75 分钟预算中：Q4_K、Q5_K 各 12 组
Scalar/AVX2/AVX512×1/4 workers×26/256-token 配置均完成，logits/KV 差异为 0；
Q6_K 日志仅完成 9/12 组，已记录差异为 0，但缺少最终报告，不能计为完整通过。
GitHub 明确以超时终止该步骤，聚合报告因缺少四份完整性能 summary 失败。
原始两个 API 产物、完整数值日志与超时行均已归档。

#52 将三种 K 数值矩阵拆到独立作业，每个步骤仍使用 75 分钟预算；四个性能分组、
全部输入/线程/采样、数值与性能门槛、15/19/152 聚合条件均保持原值。数值产物分开
下载，原聚合器仍要求三种完整报告且拒绝缺失/重复；两组 job 都必须成功。27 项工具
回归和 7 项优化模式下的聚合测试已通过，YAML 与全部七段 Bash 已检查；新 CI 已完成
全部八项作业：三种 K 各 12 组 Scalar/AVX2/AVX512×1/4 workers×26/256-token
数值检查，logits/KV 差异均为 0；四个性能分组与严格聚合全部通过。已从 152 份
原始进程数据重算全部门槛、中位数和比率，15 产物/19 用例均通过，15 份产物清单
与完整 `b4d9ee3` 本地矩阵相同；三种 K 的数值 GGUF 整文件摘要分别与对应性能
GGUF 相同。远端聚合与独立结果逐项一致。旧 `d899f01` AWQ 与 full 保持原程序
执行至结束，未因拆分重启，旧失败不改写。

另用新 `d899f01` 默认程序，对上述两项失败用例各做一次独立的完整测量：同为
26-token、两个实际 workers，固定核心 4/6，AWQ 在核心 12 继续运行，不声称独占
宿主机。两项都保留一对预热和三组交替配对，共 16 份原始进程报告，原门槛全部
通过。LZ4 的 Prefill/Decode/RSS 比率为 0.988054/0.989194/1.000081，Zstd 为
0.974296/0.953985/0.999916；产物完整清单与原失败 CI 相同，测量时源码和程序
摘要未变。这是相同失败配置的补充测量，不覆盖原 CI 失败、不推断其原因，也不
代替前述完整 15/19 工作负载证据。

在独立新 target 实际编译 `d899f01` 的默认 CLI（cpu-simd）及无可选特性的 converter
后，两者均与 `b4d9ee3` 完整本地矩阵测量时的程序逐字节相同，摘要分别为
`60c9da550e9921e0f1a628a7282b9ca7a67c8efc190fc99cbd0a02d79981e757`、
`1a92408e78794f20892a7cdb2062a63800658d6bac1259e3bc30a0d935585019`。
新旧 checkout 不同，编译日志确认 CLI 和 converter 实际编译，再用相同联合构建
命令确认完成；独立复核同时比较全部文件字节。原始 15/19/152 报告仍绑定 `b4d9ee3`，
以单独的程序相同记录说明它对新候选默认 CLI 路径的适用性，不把新失败 CI 改成通过。
这不涵盖可选校准 producer、server 或 Rust 测试程序，AWQ 尤其不在此证明范围。

新源码的直接堆审计八项已复核，峰值低于未加余量计划、保留量等于 payload；服务
直接验收持续 305.74 秒、96 请求、24 断开，并通过活跃 512-token 流重载。
新源码的 F16 KV 也已直接验收并完成复核：四类数值输入与九份原始进程报告通过，
Xeon Platinum 8573C 单核 2K 的 RSS 比率为 0.921618、Prefill 1.015682、Decode
延迟 0.983326。范围仍为 F32 权重、native/SINGLE-none、显式 F16 KV。

该源码的公开质量已复算全部七种变体的每 token NLL 和 32 道 PIQA 两种评分：
F32/Q8_0/Q4_0/Q4_K/Q5_K/Q6_K/Mixed 均通过，各自 311 项清单与 `b4d9ee3` 相同。
Mixed 仍选择 46 Q4_K、41 Q5_K、66 Q6_K、43 Q8_0，总 encoded payload 为
1,584,914,432≤1,584,921,856 bytes；全部 196 项源摘要、原始 imatrix、两种容器及
两次预算/frontier 拒绝均已核对。五变体、六变体的阶段复核与最终七变体复核分别保留。

`d899f01` 的本地 AWQ 在 4833.75 秒后以 exit101 结束，远端也以质量失败结束：
六条 Top-10 均为 7/8/8/9/5/5，后两条低于 6。两端 311 项源 tensor 相同，
全部 196 投影 payload、56 normalization 及六条 KL/Top-10 相同，分别为本地
AVX2 与远端 AVX512；没有接受或发布模型，payload verify、容器 parity 与预算
验收均未继续执行。失败日志、输入与私有候选报告完整保留，不能据此单独推定根因。

该源码的 [full 作业](https://github.com/aiqubits/quantinfer/actions/runs/50539305672)
则已通过：36 种原生 QIF 组合、2K 独立序列、36 组 CPU 数值、18 份旧标量配对、
8 份堆记录与 308.27 秒服务全部复核。三种精度的 Decode 比率分别为
0.693291/0.763337/0.272689；这些结果保留实际 source `d899f01`。

## GQA 共享 KV 通道缩放与当前候选

旧转换器在 query/KV 宽度不同的 GQA 下跳过 V/O 缩放。共享同一 KV head 的每个
query head 必须使用相同通道 scale；将 V 对应输出列除以 scale，并将所有对应 O
输入行乘以 scale，可保持浮点 attention。#53 按此约束合并实际观察统计，保持 token
行数及原 40 点网格，以实际量化 Q/K、补偿后重新量化 V 和缩放 O 评价完整 attention，
成功与评估错误均恢复四个临时投影，预算在复制/修改前检查。

生产修改前的 `06651bd` 冻结独立合成数据并以真实 Rust Qwen3 attention 复现全部
40 项 Torch 损失：identity MSE=0.00297641684，23/40 的 MSE=0.00005866725；
浮点等价误差<1e-5。夹具摘要为
`74c306654062af0cb1ccefb01a451caf4e8793cc3631197ca21d2d3b18400a52`，
未访问 checkpoint、校准文本或留出。它证明合成数据上的改进，不能当作真实失败的
根因或当前模型通过证明。

`ce1632b` 的 push/PR 两套默认 CI 各七项已通过，实际 checkout 分别为 ce head 与
`a2296de`，具名 GQA 测试的注册及非 ignored 执行均已核验。本地 48 项 converter/AWQ
adapter 软件测试通过，6 项外部模型测试在此轮
明确 ignored；其中 3 项具名 GQA 回归实际执行，核对全部候选、所选权重的实际执行、
恢复、预算拒绝与 head 映射。Clippy、fmt、Torch、两份 YAML/30 段 Bash 检查通过。
Qwen3 真正验收现在额外要求 28×4=112 条 scale-stage 记录及 head_dim128/repeats2，
原校准/留出、位宽/分组、40 点搜索、refinement 和质量/资源门槛均不变。

新 SIMD CLI、默认 converter 在独立 target 实际编译后，与先前完整工作负载程序
逐字节相同；高级 AWQ producer 不同，需要独立验收。本地 AWQ 使用原 831 行与
六条留出、固定核心 12，在隔离 target 完成；原程序与源码归档保留。新 PR 的软件 CI、
该源码 GPTQ、AutoRound、F16 KV、公开七变体和本地 AWQ 已通过并复核，远端 AWQ 仍在运行；
当前工作负载已发现下面记录的 GGUF 性能失败，尚未整体通过。

该当前源码的堆审计八项与服务验收已直接通过并复核：全部请求 heap 峰值低于
未加余量 MemoryPlan，保留量等于 KV+workspace payload；服务持续 307.19 秒，
并发 4，共 108 请求、27 断开，原 RSS 公式通过，活跃 512-token 流跨失败/成功
重载逐位一致，预留排空。它们不代替尚未完成的 AWQ 质量/容器/预算和实际产物 parity。

当前源码的 AutoRound 整模型也已实际通过：311 项源 tensor、196 个投影及
28×7 layer/role 组合、115 项未改动非投影、32 次迭代/4 个优化线程均已核对，
每个投影的 improved_outputs>0，best MSE 不增加。六条留出 Top-10 为
8/8/8/9/9/8；固定 319 行与原六条留出、F32 独立误差、SINGLE/PACKAGE 两份
快照和两次预算拒绝全部通过。196 个 payload 与先前 `d899f01` 的对应产物相同，
本次仍保留实际 checkout `a2296de` 与当前 run 50550653583，不转写旧结果。

当前源码的 F16 KV 原始 4 组数值与 9 个进程样本已复核通过，包含 2K、
full/chunked、完整 KV、实际分配、配对 RSS/计时及 EOS。Prefill 比率 1.01593，
Decode 比率 0.89358，RSS 比率 0.92158；仅声明 F32 权重、显式 F16 KV 的已测组合。

当前 GGUF 作业 155978809359 已失败：四个用例、32 个原始进程均保留和独立复算。
Q4_K/Q5_K 的 256-token/2-worker Prefill 比率分别为 1.4935774164/1.4187448807，
TTFT 同样超出原 1.35 门槛；三次样本一致，不能通过删除异常值处理。
Q6_K/Q4_0 两项通过。实际 CPU 为 Intel Xeon 6973P-C，affinity=[0,2]。
当前及参考程序、四份 tensor inventory 与先前 #52 的通过记录相同，但不据此
推断失败原因或覆盖本次结果。独立分支正在测量 K 块重复解码与 Prefill 行复用。
两份原始 CI ZIP 的 API 摘要与全部小型报告已追加到现有 model-results 归档，
原有 9 个 member 的字节和 API 身份保持不变。

公开质量七变体也已完成并逐项复核：各自 1024 个 Wiki 预测 token、32 条 PIQA 的
原始及 token-normalized 分数均重算，原 PPL/准确率门槛通过；311 项 inventory
与旧阶段相同。mixed 核对 196 个源投影、四种候选、imatrix 实际摘要、选择及预算，
两次负向拒绝与 PACKAGE parity 通过。它不替代 AWQ 的六条留出验收。

当前完整工作负载随后终止为失败。baseline 七例/56 个原始进程全部复算：
F32/26-token/双线程的参考 Decode spread=1.3235 超出原 1.25，其它六例通过。
没有据此断言共享主机噪声，也不删除该样本或覆盖原失败。

独立 #54 在 test-only 提交 `319452d` 后加入四行 K 解码复用，保持每个输出的
原块及元素累加顺序。SIMD 19 项、无 SIMD 17 项及 Clippy/fmt 通过；小型回归
覆盖行尾、通道尾与线程分区。18 个实际 K 内核用例，优化前后各 54 次测量，
全部 6,955,008 bytes 输出相同。256-token/双线程的 Q4_K/Q5_K/Q6_K 内核耗时
为优化前的 0.3415/0.3240/0.2438；这属于本地合成内核证据，尚非模型门禁通过。
新源码完整工作负载 [50556647208](https://github.com/aiqubits/quantinfer/actions/runs/50556647208)
及相关质量/资源 CI 已启动。追加归档保留此前全部 108 个 member 的原字节，
追加 GPTQ 时保留此前全部成员及其 source；各阶段成员身份记录在归档索引中。

当前源码 GPTQ 也已完成并复核：311 个源 tensor、196 个投影/28×7 角色、
115 个未改动非投影、原 319 行/13 提示、damping=0.01、无 activation-order、
4-bit/32 分组均核对。六条留出 Top-10=7/6/9/10/9/8，原 KL/Top-10 门槛、
独立 F32 误差、两份 SINGLE/PACKAGE 快照和两次预算拒绝通过。
196 个 payload 与旧 `d899f01` 相同；仍记录当前 `ce1632b/a2296de` 的实际 run，
不把该结果改写成 #54 或 AWQ 已通过。

#54 的实际 checkout `2022c9f` 与 `f0fdc85` 的 Git tree 相同。当前已复核
Q4_K 的 8 组 Scalar/AVX2、Q5_K/Q6_K 各 12 组 Scalar/AVX2/AVX512 数值记录，
共 32 组均覆盖各作业实际可用 ISA、1/4 线程、26/256 token，logits 与完整 KV
最大误差均为 0。不同分片主机的 ISA 范围分别记录。新源码的五种容器/40 个
原始进程全部通过；八组 heap 峰值低于未加余量计划，保留量等于 KV+workspace。
新服务持续 300.028 秒、104 请求/26 次断开、并发 4、活跃 512-token 重载、
原 RSS 公式和预留排空全部通过。软件 push/PR CI 各七项均已通过；
实际日志确认新的 K 行复用回归非 ignored 执行，手工性能探针在常规 CI 中明确 ignored。
这些当前源码结果的五个原始 API ZIP、小型报告与审查工具已无损追加，
先前 279 个成员保持原字节；不替代尚未完成的完整性能/模型质量验收。

当前 `f0fdc85/2022c9f` 的 AutoRound 整模型也已直接通过并复核：311 个源 tensor、
28×7=196 个唯一投影、115 个未改非投影、原 319 行/13 提示、32 次迭代/4 个
优化线程、每个投影的改进和非增 MSE 均核对。六条 Top-10=8/8/8/9/9/8，
原 KL/Top-10 门槛、独立 F32 误差、两容器快照和两次预算拒绝通过；
196 个 payload 与旧 `d899f01` 相同，仍保留本次真实 source/run 身份。
该阶段十个新成员无损追加，之前 402 个成员原字节保留；当时归档为 412 个成员，
130 个唯一 API ZIP 身份。当时当前源码的 GPTQ/AWQ、公开七变体、F16 KV、完整性能和
手动 full 仍待结束，不能从 AutoRound 或软件 CI 通过推导整体验收通过。

本地 `ce1632b` AWQ 随后在 session 28961 以 exit 0 完成，整体验收实际执行，
非 ignored。六条 Top-10=7/7/8/10/6/6，最大 KL=0.2263186898，均满足原门槛。
独立复核原 831 行/21 提示、40 点搜索、refinement、clipping、4-bit/32、
311 源 tensor、28×7 投影、56 个折叠归一化、59 个未改 tensor、112 条 scale
与 140 条 clipping 记录。SINGLE/PACKAGE 两份完整快照及两次预算拒绝通过。
实际发布 QIF 的整文件 SHA-256 为
`21a8a6a1e86882f936277f569338982bd5c0f444472a0dd03967a414a583db11`；
producer、原始报告、固定输入、PACKAGE manifest/index/metadata 和独立审查已归档，
未把旧失败改为通过。新 `f0fdc85` CPU binary 对该实际 AWQ 产物的 parity 已在
首轮性能矩阵结束后运行并通过，详见下文。

`f0fdc85` 首轮本地矩阵中，Q4_K GGUF 用例已发现加载时间稳定性失败：
current 三次 model_load_ms 为 2176.312914/1652.310787/1502.311592，
spread=1.4486>1.25。该用例八个原始进程的文件摘要、token 和比较结果已复算；
原因尚未确定；首轮继续完成了全部用例，最终 18 通过、1 失败。全部 15 个产物、
19 个用例、152 个原始进程已独立复算，320 份小型原始文件及 producer 入库。

最新 `f0fdc85/2022c9f` 云端矩阵随后八作业全部成功，独立重算全部 15 个产物、
19 个用例和 152 个原始进程通过，三种 K 数值共 32 行也通过。
15 份文件 inventory 与原完整基线相同，三种 K 的数值/性能 GGUF 整文件摘要一致。
远端聚合与独立聚合的全局字段及四份完整分片对象相等；外层分片数组按唯一分片名
对齐文件系统发现顺序，分片内部用例及原始数值不变。
GGUF 实际主机为 Intel Xeon Platinum 8573C，affinity=[0,2]；Q4_K/Q5_K/Q6_K
Prefill 比率为 0.387353/0.360861/0.278461，Decode 比率为
1.323363/1.290420/1.088583，全部满足原门槛。它证明该当前源码和已测范围通过，
不覆盖旧 `ce1632b` 失败或首轮本地加载稳定性失败，也不代替尚未结束的其它模型门禁。
本地 AWQ 与新云端完整矩阵均以追加方式归档，之前全部成员原字节保留；
当前 model-results 为 677 个成员、134 个唯一 API ZIP 身份，清单继续标为未完成。

最新源码的 F16 KV 也已复核通过：4 组数值、9 个配对进程、2K、完整 KV、
分块一致性、实际分配、EOS 及原 RSS/计时门槛全部通过。实际主机为 AMD EPYC 7763，
单物理核心；Prefill/Decode/RSS 比率为 1.021381/1.056312/0.921603。
只声明 F32 权重、SINGLE-none、显式 F16 KV 的已测组合。

首轮本地矩阵结束后，实际已接受的 AWQ QIF 在预先编译的 `f0fdc85` CPU binary
上完成八组检查：Scalar/AVX2×1/4 线程×26/256 token，output_rows=true，
logits/完整 KV 误差针对同一产物的 Scalar 基准均为 0。该实际模型整文件摘要、
test executable 摘要、原始报告与非 ignored 执行日志均保留。
随后在 session 28492 启动第二轮完整 15/19/152，使用相同固定核心、原程序、输入、
warmup/样本数和门槛；没有其它 agent 安排的本地模型验收任务并行，仍不声称独占主机。
首轮失败保持不变，等待新完整矩阵的实际结果。

最新 `f0fdc85/2022c9f` 的 GPTQ 整模型也已直接通过并复核：311 源、196 个唯一
投影/28×7 角色、115 个未改非投影、原 319 行/13 提示、damping=0.01、无
activation-order、4-bit/32，六条 Top-10=7/6/9/10/9/8、独立 F32 误差、
两容器快照和两预算拒绝通过。196 个 payload 与旧 `d899f01` 相同，保留本次 source/run。
上述完成阶段无损追加并保留之前所有成员原字节；当前 model-results 为 1042 个成员、
136 个唯一 API ZIP 身份，仍为 in_progress，尚未合入 main。

最新源码的公开质量七变体随后全部通过并独立复核：每个变体的 1024 个 Wiki
预测 token、32 条 PIQA 原始与 token-normalized 计分均从原始 NLL 重算，
原 PPL 比率≤1.25、两种正确数下降≤2、F32 独立误差≤0.003 全部通过；
311 项 inventory 与原阶段相同。mixed 的 196 个源投影、四种候选、实际 imatrix
摘要、选择与预算、两次负向拒绝及 PACKAGE parity 均核对，原 46/41/66/43
选择计数和 encoded-weight 预算保持不变。九份原始 API ZIP 先校验摘要再入库。
归档追加后 model-results 为 1076 个成员、145 个唯一 API 身份；所有旧成员和失败
记录保留，远端 AWQ、手动 full 及完整隔离矩阵仍待结束。

`ce1632b/a2296de` 的远端 AWQ 随后成功结束，原始 API ZIP `17341003065`
经摘要校验后独立复核：固定 831 行、40 点搜索、196 投影、56 归一化、59 未改
tensor、112 缩放与 140 裁剪记录、两容器及两预算拒绝均通过。六条 Top-10 为
7/7/8/10/6/6，KL 最大值为 0.226319，全部 311 个产物 payload 与本地接受结果
相同。远端与本地 F32 源 QIF 的整文件摘要不同；311 个逻辑源 tensor 的摘要和
shape 均逐项核验，不把逻辑值相同表述为源文件相同。
此次追加保留之前全部 1076 个成员原字节；当前为 1093 个成员、146 个唯一 API
身份。当时 `f0fdc85` 的远端 AWQ 和 full 仍待结束，本地第二轮尚在运行；
已完成的 Q4_K/GGUF 用例再次触发加载 spread=1.2797>1.25；原因未确定，
不删除失败样本或用诊断数据替代完整矩阵。


`f0fdc85` 的第二轮完整矩阵随后实际结束（session 28492、exit 1）：15 个产物、
19 项、152 份原始进程样本全部复算，18 通过、1 项 Q4_K/GGUF 的 current
model_load spread=1.2797 失败。当前三次加载为 1475.226/1887.861/1563.656 ms；
相应 Prefill spread=1.0405，Decode spread=1.0725。该事实不确立失败原因。
全量 320 个小文件、原 producer 与审查均保留，首轮失败也保持原结论。

同阶段的 [Qwen-only full](https://github.com/aiqubits/quantinfer/actions/runs/50556942097)
成功完成并独立复核：36 组原生 QIF、2K 序列、实际可用 Scalar/AVX2 的 24 组
CPU 数值、18 份旧标量配对进程、8 次堆审计及 312.598 秒服务均通过。
F32/Q8_0/Q4_0 的 Decode 比率分别为 1.1384488/1.1510540/0.4379615。
API ZIP `17341459877` 的 SHA-256 为
`6d9e68ccb4f4303df369b325bb9d70ceaee025217a8d42082061a158e19fada9`。
完整 68 个成员已核验；42 MB 的 sequence reference 数组保留 API 身份与精确摘要，
其余原始报告追加归档。该 full 属于 `f0fdc85`，不改写为后续源码通过。

加载诊断先用原 converter 重建 GGUF，整文件摘要与矩阵 Q4_K 完全相同，再在
原预编译库上执行四个独立加载进程。读取为 418–660 ms，权重实体化为 995–1176 ms；
四次原始相位、缺页和 I/O 计数均保留。部分 schedstat 增量大于 Instant 墙钟，
两类原始计数分列，不用二者相减给原失败归因。独立合成对照的 77 组尺寸与 Q/K
通道组合及四组较大矩阵全部逐位一致；1024×151936 的五组中位耗时比率为 0.535536。
这些诊断与合成数据不替代任何原验收样本，也未证明原两次波动的原因。

新 #55 的测试提交 `45bb68d` 先在原实现上验证三种浮点存储、77 组尺寸与通道，
共 231 个 fixture；其生产代码前缀与 `f0fdc85` 原字节相同。
实现提交 `eba5678` 仅在同一文件用 64×64 tile 重排独立复制，保留 bit 与 RoPE
语义；runtime lib 为 46 通过、1 项既有忽略，Clippy/fmt 通过。默认 converter
与 `f0fdc85` 逐字节相同，新 CLI/CPU test 的独立摘要已记录。
最新源码的 [CI](https://github.com/aiqubits/quantinfer/actions/runs/50568880315)、
[完整矩阵](https://github.com/aiqubits/quantinfer/actions/runs/50568880346)、
[校准](https://github.com/aiqubits/quantinfer/actions/runs/50568880305)及
[Qwen-only full](https://github.com/aiqubits/quantinfer/actions/runs/50568960506)均已启动；
尚不构成真实模型或发布验收。
本次追加保留之前全部 1093 个成员原字节；当前为 1510 个成员、147 个唯一 API
身份。新 #55 的真实检查与原门槛完整矩阵仍需完成，尚未合入 main。


`f0fdc85/2022c9f` 的远端 AWQ 随后成功完成并从原始报告独立复核：
API ZIP `17342292929` 的 SHA-256 为
`dfbe87b7aafa15a1df91aa5775bd1c3cb464b3572b45bd2543d8ae84e16bfcf3`，
11 项原始成员已验证。固定 831 行、40 点、196 投影、56 归一化、59 未改 tensor、
112 缩放/140 裁剪、六条留出及两容器/两预算检查全部通过。六条 Top-10 为
7/7/8/10/6/6，全部 311 个产物 payload 与本地接受产物相同；远端输出整文件
摘要未由 harness 记录，保留逻辑 payload 映射及原 producer 摘要。
至此 #54 的各项云端验收均完成，原两轮完整本地失败仍保留。

#55 的真实已接受 AWQ 产物 CPU 检查随后实际完成：Scalar/AVX2×1/4 线程×
26/256-token 共八组，相对同一产物 Scalar 的 logits 与完整 KV 最大差异均为 0。
这是新 runtime 对原 `ce1632b` 产物的功能一致性，不表述为相对 F32 的量化误差为 0。
新源码四个加载诊断进程全量保留，权重实体化为 828.632–1151.706 ms；四次中位数
相对前阶段四次中位数为 0.814028。该独立诊断仍不代替完整矩阵或解释原失败。
新的完整 15/19/152 runner 与原门槛全量审查程序已准备，云端各作业继续运行。
本次追加保留之前全部 1510 个成员原字节；当前为 1538 个成员、148 个唯一 API
身份。最终源码的完整验收、PR 合入及 main 检查仍未完成。

`eba5678` 的本地完整矩阵随后实际结束（session 21398、exit 0）：15 个产物、
19 项用例、152 个原始进程样本全部按原门槛复算通过，全部 320 个小文件保留。
Q4_K/GGUF 的 current 加载为 1583.890/1629.501/1592.204 ms，同机 reference 为
1580.002/1882.376/1793.407 ms；中位加载、Prefill、Decode 比率分别为
0.887810/0.399550/0.969481。不据此改写前阶段失败或声称跨运行的绝对加速。
首次 wrapper 预建输出目录，原 driver 在准备输入前拒绝，实际为 0 用例、0 模型进程；
原日志保留。v2 wrapper 使用新目录并由原 driver 创建，输入、程序与门槛未变。

同源码的首轮 [云端完整矩阵](https://github.com/aiqubits/quantinfer/actions/runs/50568880346)
已结束并独立复核为失败：完整 15/19/152 中 18 通过、1 项
`q4_0-package-zstd-26-t2` 的 reference Prefill/TTFT spread=1.2697>1.25。
三次 reference Prefill 为 803.905/804.345/1020.732 ms，原因尚未确定；
聚合作业正确拒绝失败分组。已一次性启动相同源码与完整原范围的
[独立复验](https://github.com/aiqubits/quantinfer/actions/runs/50574283068)，
当前仍在运行，原失败及全部原始数据单独保留。

最新 GPTQ 与 AutoRound 的 196 投影、319 行、六条留出及两容器/两预算均通过；
Top-10 分别为 7/6/9/10/9/8 与 8/8/8/9/9/8，全部投影 payload 与此前接受结果相同。
公开七变体的每 token NLL、32 道 PIQA 两种评分及 mixed 的 196 项预算选择均已复算。
F16 KV 的四输入、2K、九份配对数据通过，Prefill/Decode/RSS 比率为
1.014344/1.059536/0.921639；范围仍为 F32 权重、native/SINGLE-none、显式 F16 KV。
八次堆审计通过；服务运行 311.247 秒、84 请求、21 断开、并发 4，活跃重载检查通过。
两端软件各七作业通过，新增浮点布局回归实际执行。以上报告保留实际 PR checkout
`9f334c3` 与相同 tree 的 `eba5678` head，不替代尚未完成的 AWQ 或手动 full。
本次追加保留之前全部 1538 个成员原字节，新增 780 个成员；当前为 2318 个成员、
170 个唯一 API 身份。最终合入与 main 验收尚未完成。

最新 `eba5678/9f334c3` 的远端 AWQ 随后成功结束并独立复核：API ZIP
`17346242696`，SHA-256 为
`b902d4b9ac89f8dc12e0e99ac0895cf5a823851dc894835a6c9a05769bf42414`。
固定 831 行、40 点、196 投影、56 归一化、59 未改 tensor、112 缩放与 140 裁剪、
六条留出、两容器及两预算检查全部通过，Top-10=7/7/8/10/6/6；311 个产物 payload
与已接受的本地 `ce1632b` 产物相同。源 QIF 整文件摘要的差异与逻辑 tensor 相同
分别记录，远端输出整文件摘要仍未由原 harness 记录。

独立完整复验的三种 K 数值产物也已复核：共 32 行，Q4_K/Q6_K 各 12 行
Scalar/AVX2/AVX512，Q5_K 为 8 行 Scalar/AVX2；实际 logits 与完整 KV 差异均为 0。
这只完成数值分组，完整性能矩阵仍待基线分组与聚合结束，未将其提前记为通过。
40 项方案的源码对照已绑定 98 个文件及摘要；只读合入预演确认运行代码与测量
协议均不变。QIF 方案 §11.7 的文档更新说明已实现的有界 GGUF 转码，不改 §10
验收契约；预演不等于实际 PR/main 合入。
本次追加保留此前全部 2318 个成员原字节，新增 255 个成员；当前为 2573 个成员、
177 个唯一 API 身份。剩余模型门禁为独立完整云端矩阵与 Qwen-only full。

`eba5678` 的 [Qwen-only full](https://github.com/aiqubits/quantinfer/actions/runs/50568960506)
随后成功结束并从原始数据独立复核：36 组原生 QIF、26/46/15/2048-token
完整与分块序列、Scalar/AVX2/AVX512 的 36 组 CPU 数值、packed Q4 精确对照、
HTTP、18 份旧标量配对进程、8 次堆审计及 308.338 秒服务均通过。
F32/Q8_0/Q4_0 的同机 Decode 比率分别为 0.690731/0.763576/0.273881，
这属于该 runner 的原门槛配对记录，不推断跨 CPU 或跨运行的普遍加速。
外部 GGUF 生成及校准导出互操作步骤均实际成功。API ZIP `17346004012` 的 SHA-256
为 `1007d2765ff94b49cfc419205bd9dde8708f7a71474a9fff8b2206fc0577e15e`，
68 个成员已全部核验；42 MB sequence reference 数组保留准确身份与摘要，
其余 67 个原始成员均追加归档。当前共 2656 个成员、178 个唯一 API 身份，
此前 2573 个成员原字节全部保留。唯一未完成的源码模型门禁为独立完整云端矩阵。

最后的 [独立完整云端复验](https://github.com/aiqubits/quantinfer/actions/runs/50574283068)
现已八作业全部成功并从原始数据复核：15 个产物、19 项用例、152 个原始进程
全部通过，原严格聚合结果与远端报告一致；15 个完整产物清单与此前固定清单相同，
三种 K 数值与性能使用的 GGUF 整文件摘要分别一致。该手动作业实际 checkout 为
`eba5678` 本身，报告保留该身份，未替换为 PR checkout。
原首轮云端 reference 稳定性失败仍为失败，原因未确定；这次复验使用相同源码、
原完整范围、全部样本和原门槛，作为候选源码的完整复验记录单独保存。
当前源码的 11 类验收报告、13 份输入/工具链/测量协议摘要和 40 项方案对照已核对，
源码符合原限定验收条件。新增 137 个成员后共 2793 个成员、180 个唯一 API 身份，
此前 2656 个成员原字节全部保留。尚需实际 PR/main 合入、main CI 和最终交付复核。

源码随后按原顺序完成九次 expected-head 保护合入，实际 main 为
`366f5c84e0569dc54a8a3bfa04c54825a34c1817`，每次 merge parents/tree 均符合预期。
本地 main 已干净快进到该提交；13 份输入/工具链/测量协议及 98 个源码/测试
摘要逐项相同。14 个源码 PR 中 12 个被 GitHub 标记为合入；#38/#45 的 head
已是实际 main 的祖先，按“经 #46 集成”关闭，未将其描述为单独合入。
新 main 的 [CI](https://github.com/aiqubits/quantinfer/actions/runs/50579951974)
及相关自动工作流已触发，当前仍待结果。证据新增 11 个成员后共 2804 个成员、
180 个唯一 API 身份，此前 2793 个成员原字节全部保留；文档 #48 与最终交付核验未完成。

## main 软件 CI 与队列记录

main `366f5c8` 的 [常规 CI](https://github.com/aiqubits/quantinfer/actions/runs/50579951974)
实际七作业均已成功，run attempt=1，逐个日志核对 checkout 均为该提交。
主检查包括 workspace、Clippy、Python、Candle、WGPU API、校准特性、QIF golden、
Wasmtime 与格式资源边界；两组独立 Rust/Python/C 跨语言各完成 192 例。
x86 SIMD 实际验证 Avx2，19 项 CPU backend 与 5 项 SIMD 测试通过，另 1 项既有忽略；
ARM 的实际 ISA 为 Neon，只是保留既有软件回归，不代替 x86 数值验收。

三个 fuzz target 各实际完成 1024 次运行，覆盖率分别为 3164/2201/5879；
这仍是有限 fuzz，不是完整安全证明。GGUF streaming 对 301,990,336-byte 合成输入，
以 167,772,160-byte 进程地址空间完成两 profile×三 codec 共六次转码及验证，
四个截断/非有限输入组合拒绝且未发布产物。最大 tensor 为 32 MiB，此处不声称
真实模型总 RSS 或 native allocator 的通用上限。两份原 API ZIP 与 362 个成员均已核验。

已结束的 GGUF interoperability、GGML、WGPU、Metal 工作流均为成功，并保留实际范围：
GGUF 在固定 llama.cpp 与本项目 runtime 间完成五组互操作；GGML 完成 FFI/转换测试
及 Clippy；WGPU 使用 CPU 的 llvmpipe 软件 Vulkan，1 项 unit 和 2 项 native 测试
执行成功；Metal 为编译/Clippy/默认测试，物理 adapter 测试实际为 0 通过、1 忽略。
这些结果不构成新增厂商硬件验收，也不把既有 SmolLM2 回归扩写为第二个新 checkpoint。

首次过期队列清理仅对已关闭且源码已合入、完整 tree 与验收代码相同、
全部作业未开始且未分配 runner 的自动工作流发出 15 次取消请求。41 个原作业
在取消前后均无执行步骤；12 个 workflow 已取消，3 个由 GitHub 新建的
`if: always()` 汇总作业仍排队。两项候选因状态变化被保留；原始验收、
当前 main、文档、手动、运行中及部分执行的工作流均不在此次取消范围。
取消不计为通过，未丢弃任何模型样本；计划、逐次检查、实际请求和审查结果均归档。

该阶段向既有 bundle 无损追加 366 个成员，达到 3170 个成员、185 个唯一 API 身份，
此前 2804 个成员原字节全部保留。

随后对已关闭 source PR 的软件 CI 作了单独清理：5 个旧工作流的 27 个已执行作业
均已成功结束，只剩 8 个未启动、未分配 runner、无执行步骤的作业。逐次重新检查
PR 已合入、完整 tree 相同且没有作业正在执行后，发出各一次取消请求。5 个 workflow
实际均为 cancelled，8 个排队作业没有执行，27 个成功结果和完整步骤保持原样。
当前 main、文档、原始验收、手动及模型/质量/资源/服务工作流均不在这次操作范围。
这 5 个取消不计为通过，不丢弃任何模型样本；初次因状态变化保留的软件 CI，
在其已执行作业全部结束后，才可能符合第二次清理条件。

首次清理后由 GitHub 新建的三个 always 汇总，现有两项严格拒绝空输入：
运行 `50579829979` 的作业 `156086197396`、运行 `50579736451` 的作业
`156088054310` 均报告 `four complete workload shards are required`；
原七个分片均未执行即取消，两个 workflow 的实际结论均为 cancelled。两份唯一
JSON 与 API SHA 已核验，属于无分片时的严格拒绝，不是模型结果。最后
`50579817648` 的新汇总 `156087579225` 也按同一严格条件拒绝空分片，
唯一 JSON 和 API SHA 已核验；首次 15 个 workflow 均已 terminal-cancelled，没有剩余取消请求。

前一轮追加 52 个成员达到 3222 个成员、191 个唯一 API 身份，此前 3170 个成员
原字节全部保留。最终源码/main-CI 快照又追加 748 个成员，当前为 3970 个成员、
202 个唯一 API 身份；此前 3222 个成员原字节全部保留。文档发布及最终 main 检查
以 PR #48 的实际 merge/check 记录核实。

## 合入过程额外运行的失败

逐作业查询九个实际集成 head 的 296 个检查，在所属 workflow 尚未结束时发现三项
失败，不能只用 workflow 的终态列表判断是否有失败。两个工作负载分片来自
[运行 50579510116](https://github.com/aiqubits/quantinfer/actions/runs/50579510116)，
实际 checkout 为 `49ee42fb910971666f0f99c81657907670b9e1a9`，tree 与已验收
`eba5678`、main `366f5c8` 完全相同。四个性能分片的全部 15 产物、19 用例、
152 原始进程已按原门槛复算，17 通过、2 失败；15 份完整产物清单仍与接受产物相同：

- `q4_0-package-none-26-t2`：current 加载 spread=1.3489、Prefill/TTFT spread=1.2876；
- `q4_0-gguf-none-256-t2`：current Prefill/TTFT spread=1.5510。

加载、Prefill、Decode 的中位比率和内存比率没有触发其它门槛；这不抵消稳定性失败。
两个主机分别为 AMD EPYC 9V45 与 EPYC 7763，原 affinity 都为 `[0,2]`。
保留所有样本，未证实原因，不把 steal=0 解释为已排除宿主机调度等影响。
该次运行随后八作业全部结束，workflow 的实际结论为 failure。八个 API ZIP 的
摘要与全部 344 个成员均已核验；原严格聚合与远端失败 JSON 完全一致，
没有把 17 个通过用例拼成完整矩阵通过。Q4_K/Q5_K/Q6_K 各完成 12 组
Scalar/AVX2/AVX512×1/4 线程×26/256-token，共 36 组，三份数值与性能使用的
GGUF 整文件摘要分别相同。logits 及完整 KV 相对同一产物的 Scalar 最大差异均为 0，
不表示相对 F32 的量化误差为 0，也不抵消两个性能稳定性失败。
原独立 EBA 完整云端通过记录保持原 source，与本次失败分别归档。

[运行 50579647161](https://github.com/aiqubits/quantinfer/actions/runs/50579647161)
的 AutoRound 在抓取输入时四次收到 HTTP 429，以 exit22 结束；浮点 QIF/reference
准备和校准验收步骤均未执行。实际 checkout 为
`b04448b2b7f6b1a3f985feac18804ceb3807d64f`，tree 同上。该作业没有模型质量结果，
不记为 AutoRound 质量通过或质量失败。其 1 项原始成员、上述完整八个矩阵 ZIP
的 344 项原始成员及各 API ZIP 摘要均已核验并追加归档；原直接通过的 EBA AutoRound
报告仍保留自己的源码和运行身份。

另一轮 [完整矩阵 50579647168](https://github.com/aiqubits/quantinfer/actions/runs/50579647168)
随后八作业结束，实际 checkout 同为 `b04448b`、tree 同为 `e5e335f`。
八个 API ZIP 及 344 个成员已核验，完整 15/19/152 独立复算为 18 通过、1 失败，
原严格聚合与远端失败 JSON 一致。失败为 `q4_k-gguf-none-256-t2` 的
reference Decode/TPS spread=1.2582>1.25；三次 reference Decode 为
2059.346594/2496.363020/2590.970722 ms。未确定原因，不用 current 侧通过抵消
reference 失败，不丢弃任何样本。三种 K 数值按实际可用 ISA 共完成 32 组：
Q4_K/Q5_K 各 12 组 Scalar/AVX2/AVX512，Q6_K 为 8 组 Scalar/AVX2；
完整 logits/KV 相对同一产物 Scalar 最大差异均为 0。数值与性能的三份 GGUF
整文件摘要分别相同，额外失败和原独立 EBA 完整通过分别保留。

## 其它失败历史

还保留以下历史结果：

- `bfbbb779` 的本地/远端 Top-10 均为 5/6/7/9/3/5，失败且未发布。旧 `fa25eaa` 远端通过不能抵消本地失败；CPU/产物差异与未证实原因分别记录。
- `1110b22` 完成 16 项，其中参考 PACKAGE-zstd 的 Prefill spread=1.7774 失败。`0648201` 另有 current PACKAGE-none 的 Prefill/TTFT spread=1.4948/1.4947 失败，128 份原始进程数据已复算。
- K 扩展 `d1b0249` 在 180 分钟取消时仅完成 17/19 用例，三项已失败；不视为完整性能通过。其三种 K 数值各八组通过属于独立的阶段证据。
- 原 K 横向归约曾产生 0.0035362244 的 KV 差异，超过 0.001；原序累加修复后当前三种 ISA 的完整矩阵均为 0。
- 首次堆审计在 7-token 分块发现峰值比旧计划高 47007 bytes。两份 logits 同时存活是实际预算缺口，不能用元数据余量掩盖；修复计入两份 logits 并增加 1-token 边界。
- `e7a429f` 的 full 作业虽完成 36/2K 数值范围，但原标量 F32 Decode 比率 1.399546>1.35。三次样本稳定，原因未确立，不称为共享主机噪声，也不把该作业写作全绿。

## 与原方案的范围对照

附件的 P0/P1/P2 是原实施顺序。本轮优先级按实际缺口重排，文中的执行性文字
仍只作对照材料，当前验收范围由用户指定。

| 原方案条目 | 本轮处理 |
| --- | --- |
| P0 基线、Tokenizer/数值、Semantic IR、descriptor、manifest、format/provider、Qwen3、原生 Q4 与 benchmark；P1 分片、GGUF、模板、MemoryPlan、profile、量化、CPU 与门禁 | 对应实现与限定 Qwen3 矩阵已完成，实际 main `366f5c8` 的源码/协议与验收代码相同；该 main 七作业 CI 及当前源码 40 项对照已核验，文档发布记录由 PR #48 提供 |
| P0-14 第二个 Dense 模型 | 当前仅验收 Qwen3-0.6B，不新增其它 checkpoint 验收；既有模型的软件回归保留 |
| P2-1 GPU/NPU/厂商 Kernel Provider | 本轮不新增厂商硬件实测；现有可选后端的软件回归保留，不计作该硬件已验收 |
| P2-2 GPTQ/AWQ/AutoRound、LLM Compressor、imatrix、mixed | provider/adapter 边界已存在；Qwen3 的 imatrix/mixed 公开质量已合入，`d899f01` 的 AWQ 两端失败保留；最新 #55 的三算法均已直接通过并复核，已接受 AWQ 产物的八组新 runtime CPU 检查也已通过 |
| P2-3/4 Streaming、调度、取消/超时/配额、HTTP 生命周期 | 保留既有软件契约；本轮新增 native Q4、并发 4、有界时长、断开及活跃重载实测。未将它扩写为任意模型或 continuous-batch 吞吐验收 |
| P2-5 QIF 与 v2 方案第 10 节 | 冻结 wire core 的 reader、codec、范围、alias、两 profile、跨语言和资源检查继续通过；QIF benchmark 报告实际加载方式及缓存边界，不声称相对其它格式的通用优势 |
| P2-6/7 Studio、registry/profile/package、LoRA、绑定与可选 target | 保留已有实现和软件回归；原阶段证据见 [历史实施记录](remaining-implementation.md)。不扩大为本轮新增的硬件或其它真实模型验收 |

## 40 项对照明细

附件 30 项与 QIF 第 10 节 10 项逐条对应如下。38 项已有实现及其限定范围的验证，
另 2 项按用户当前范围排除新增验收；main CI 七作业和源码 40 项对照已核验，
文档实际合入及最终 main 检查通过 PR #48 的记录核实。逐项源码路径、98 个文件
摘要和原始验收引用见归档中的 `eba5678-two-plan40-source-review.json` 及
`main366f-two-plan40-delivery-review.json`，不把文件存在本身当作验证完成。

| 条目 | 当前结论及适用边界 |
| --- | --- |
| P0-1 基线 | 固定 Qwen3-0.6B revision、模型/程序/输入及输出身份 |
| P0-2 模型回归 | 真实模型测试由专门作业显式执行，默认 workspace 不替代模型验收 |
| P0-3 Tokenizer golden | 官方 token IDs、decode、system/tools/thinking 向量有独立检查 |
| P0-4 数值门禁 | 独立 F32、量化误差、Top-k、生成 token 与 EOS 均有门禁 |
| P0-5 Conformance CI | 快速软件、真实模型、完整配对矩阵分开记录实际范围 |
| P0-6 Semantic IR | GQA、归一化、FFN、位置编码与 tensor role 通过语义描述验证 |
| P0-7 Descriptor | storage/scheme/block/group/axis/layout/packing 及后端要求先校验 |
| P0-8 Manifest/Package | variant、checksum、兼容性与加载有实现；原生 QIF PACKAGE 单独验证 |
| P0-9 Format Adapter | reader、语义转换、layout、QIF/GGUF writer 保持独立边界 |
| P0-10 Provider 匹配 | 不支持的 dtype/layout/device/operation 与强制 capability 要求被拒绝 |
| P0-11 Qwen3 Runtime | GQA、Q/K norm、RoPE、完整 KV、2K 与 EOS 已在完整作业验证 |
| P0-12 量化/GGML Provider | 原生量化与可选固定 GGML FFI 分离，保留专用软件回归 |
| P0-13 CPU Q4_0 | 量化、packed dispatch、转换及真实工作负载闭环完成 |
| P0-14 第二个 Dense 模型 | 不新增验收；当前只验收 Qwen3-0.6B，保留既有其它模型回归 |
| P0-15 Benchmark | load/Prefill/Decode/TTFT/TPS/RSS/KV 与同机配对原始数据已记录；能耗未测 |
| P1-1 分片 SafeTensors | 分片定位、校验及磁盘暂存转换已实现，固定资源夹具有回归 |
| P1-2 外部 GGUF | 固定 llama.cpp 与外部/本项目导出产物互操作，非仅内部 round-trip |
| P1-3 Chat Template | system、多轮、assistant、tools、thinking 均有 API 与官方模板检查 |
| P1-4 MemoryPlan/KV | 两份同时存活 logits 计入预算；八次堆测量通过，非总 RSS/OOM 保证 |
| P1-5 Inference Profile | variant、provider/kernel、context、threads、budget 与质量/性能 metadata 有约束 |
| P1-6 量化与误差 | K 系列、imatrix、mixed 的公开质量及 196 投影逻辑 encoded-byte 预算通过 |
| P1-7 CPU 性能 | x86 原顺序归约、K Prefill 行复用及 GGUF 分块转置有回归；实际 ISA 逐行记录 |
| P1-8 回归门禁 | 本地与独立云端均完整 15/19/152 通过；额外两轮完整矩阵为 17/19、18/19 通过并严格汇总失败，分别保留 |
| P2-1 厂商硬件 | 不新增验收；保留可选后端软件检查，不据此声称厂商硬件已通过 |
| P2-2 高级量化 | GPTQ/AWQ/AutoRound 直接模型验收通过；LLM Compressor 保持 adapter，imatrix/mixed 单列 |
| P2-3 调度 | streaming、batch、取消/超时/配额及 cache 隔离有软件契约与限定服务实测 |
| P2-4 HTTP | queue/rate/metrics/health/shutdown/registry reload 有实现；实测 native Q4、并发 4 |
| P2-5 QIF | 冻结 core 的 SINGLE/PACKAGE 与 GGUF/SafeTensors 入口均保留；延期扩展不计缺项 |
| P2-6 Studio/Adapter | calibration/benchmark job、dataset、registry/profile/package 与 LoRA 有实现及既有回归 |
| P2-7 可选 target/绑定 | C/Python、WASM/WASI-NN、Candle 保持可选；按既有软件契约检查 |
| QIF10-1 index open | file-backed open 只读控制区/index；Dense 执行仍会实体化所需权重 |
| QIF10-2 单 tensor range | 只访问命中 chunk；none 子范围有截断未请求尾部的独立回归 |
| QIF10-3 mmap view | SINGLE 单个无压缩 chunk 在明确不可变文件契约下借用；压缩路径仍分配 |
| QIF10-4 codec | stored/raw/window 有资源界限，只解码请求的 tensor/chunk |
| QIF10-5 容器一致性 | 八编码、codec/layout/alias/shard 及真实 36 组发布矩阵验证逻辑值 |
| QIF10-6 reshard | 全局坐标重分 shard 不重新量化；writer 根据 codec 和对齐决定物理放置 |
| QIF10-7 错误输入 | 损坏、截断、重叠、溢出、descriptor/codec/资源负例及有限 fuzz；非完整安全证明 |
| QIF10-8 独立 readers | Rust/C/Python 固定 core 矩阵、签名策略与负例；每个 CI 作业实际核对 192 例 |
| QIF10-9 格式 benchmark | 独立进程分列 open/range/verify、字节/hash、RSS/page faults 及加载/缓存边界 |
| QIF10-10 性能表述 | 没有未经可复现同条件测量支持的通用格式速度优势结论 |

## 归档与本轮边界

[清单](evidence/qwen3-x86-2026-12/manifest.json)逐文件保存原始字节数和 SHA-256；
[CI 产物表](evidence/qwen3-x86-2026-12/ci-artifacts-verified.json)保留 run、artifact ID、
ZIP 摘要及有效期。模型权重、可执行文件和体积较大的独立 sequence-reference 数组
不存入本目录；相关报告保留摘要，并可按固定源码、revision 和环境复现。
高级校准验收记录完整 tensor payload 摘要清单，不能把它称为整个输出文件的摘要。

QIF 当前冻结 core 不因此扩展 wire：FP8/NF4、BLAKE3、远程 transport 和 PACKAGE
签名仍按方案延期。超过已测上下文、其它权重/KV 组合及更长服务压力均保持未验收。

后续可评估批量 Prefill 的权重块复用、共享 LM head 的计算效率与 tied head 的磁盘
副本；它们需要单独的收益测量与门禁，不改写本报告的限定验收及失败记录。
