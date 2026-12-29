# x86 CPU 算子优化与验收记录

主场景为 Qwen3-0.6B、Q4_0、1～2 个物理核心、单请求。所有数字都绑定测量时的提交和输入。GGML 输出行与原生 QIF 使用不同量化轴，结果分开记录。严格路径默认启用原有算术顺序，动态 Q8 需显式选择。d51821a 的校准 Q4_0、VNNI 和在线注意力组合通过同机八组对标，严格路径和其他格式分别验收。

## 验收状态索引

当前仍未完成全量验收。最近的同文件整机回放中，[显式 F16 FMA](https://github.com/aiqubits/quantinfer/actions/runs/52401756695) 在 Xeon 6975P-C 上六组完整请求通过。[严格 Q4_0 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52443345530) 在 Xeon 6975P-C 六组全请求通过。[8a50b70 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52456320215) 和 [23496b2 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52457740055) 在两种 EPYC 上六组解码均通过，首字均超限。[校准 Q4_0、VNNI 与在线注意力](https://github.com/aiqubits/quantinfer/actions/runs/52422083479) 在 Xeon 6973P-C 八组通过，最长 8192 输入。[严格 Q4_0 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52426899253) 六组解码速度通过，六组首字超限，2048 输入短解码波动超限，[7fe83f6 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52490282509) 在 EPYC 9V45 上六组稳定、解码通过，首字仍超限。[严格 Q4_K AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52401751277) 还存在短输入解码差距。[BF16 FMA](https://github.com/aiqubits/quantinfer/actions/runs/52414112571) 在 EPYC 9V45 上质量和六组解码通过，首字未达标。[新分块](https://github.com/aiqubits/quantinfer/actions/runs/52420766163) 在 Xeon 8573C 上六组完整请求通过。[5fa8a21 严格增量](https://github.com/aiqubits/quantinfer/actions/runs/52445497014) 相对 2e2af4f，2048 双线程首字降低 11.23%。[797e5e0 的 EPYC 7763 复测](https://github.com/aiqubits/quantinfer/actions/runs/52450503229) 降低 5.44%，解码波动超限。[8a50b70 的 EPYC 9V74 复测](https://github.com/aiqubits/quantinfer/actions/runs/52456316058) 降低 8.80%，其余门槛通过。三次均未达到 15%。[7fe83f6 两端 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52490272772) 在 EPYC 9V74 降低 10.08%，其余门槛通过。[严格 HTTP](https://github.com/aiqubits/quantinfer/actions/runs/52447199694) 在 Xeon 8370C 上 26 输入单路和四路通过，256 输入吞吐和 P95 首字仍超限，多 NUMA 实机和同版最终回归仍需验收。

下表列出决定整体结论的项目。[分阶段进度](#分阶段进度)按轮次记录实现和复验。不同提交、主机和组合的通过项不能拼成一次全量验收。

| 范围 | 已核实 | 仍需解决 |
| --- | --- | --- |
| P0 严格 Q4_0 增量 | 相对 2e2af4f，26、256、2048 的状态、解码及内存对照均有通过记录 | 双线程 2048 首字需降低至少 15%。[46a73e3 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52462342972) 降低 9.20%，[62ab0a6 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52467530662) 降低 4.07%，[7fe83f6 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52490272772) 降低 10.08%，[353a902 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52500238970) 降低 5.30%，[4920a77 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52503634994) 降低 6.79%，[418f5d0 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52508487107) 降低 11.40%，[418f5d0 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52508497997) 降低 6.52%，[e4cd93a AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52516903456) 降低 13.56%，[e4cd93a AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52516911175) 降低 4.59%，均未通过 |
| P0 默认严格 Q4_0 | [4dfe91f 同机 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52299675289) 相对 9d102ac 双线程 2048 首字降低 15.17%，增量通过。[97f0fbd 限定 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52380994915) 七组及 [13bf08b 同型主机](https://github.com/aiqubits/quantinfer/actions/runs/52384216338) 六组全请求通过，均为 Xeon 6975P-C | [6884ff0 限定 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52303871617) 首字耗时比 1.269～1.572，仍超过 1.10，六组解码达标。[b298007 严格 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52305129937) 首字比 1.259～1.558。[cc19610](https://github.com/aiqubits/quantinfer/actions/runs/52310205092) 首字比 1.393～2.477。两次六组解码均达标。[5d9d136 两端限定 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52333204885) 的 26 两组全请求通过，256 和 2048 首字仍超限。[b9b23d1](https://github.com/aiqubits/quantinfer/actions/runs/52345006585) 在 EPYC 9V74 上六组首字和 26 单线程解码超限。[9978f75 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52357963939) 逐次复核解码通过，首字比 1.386～2.482。[同版 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52357957302) 首字比 1.373～1.581，短输入解码和稳定性仍有不足。[7279519 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52361778245) 六组解码和稳定性通过，首字比 1.444～1.703。[c1b52c8 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52365944132) 解码达标，首字比 1.265～1.541。[7641f80 末层取行](https://github.com/aiqubits/quantinfer/actions/runs/52370374364) AVX‑512 首字比 1.241～1.504，六组解码通过。[同版 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52370368348) 首字比 1.323～1.541，26 单线程解码仅 0.941。[23a2b39 Xeon 6975P-C](https://github.com/aiqubits/quantinfer/actions/runs/52373818451) 七组解码通过，首字比 1.356～2.432。[97f0fbd Xeon 8573C](https://github.com/aiqubits/quantinfer/actions/runs/52381001340) 七组解码速度达标，首字比 1.290～2.328，256 双线程不稳定 |
| P0 显式量化和在线注意力 | 校准 Q4_0 的 VNNI 和 [限定 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52264917964) 各有八组整机通过记录。[3bf3a53 的 Q4_K](https://github.com/aiqubits/quantinfer/actions/runs/52266263478) 在线组合通过扩展质量和整机六组 | 32 档 Q4_K 两组扩展质量失败，恢复 16 档后在线组合扩展质量和两端 AVX2 六组对标通过。[双网格有序组合](https://github.com/aiqubits/quantinfer/actions/runs/52331230322) 归一化 PIQA 达到 182/256，复核通过。严格 K 系列及部分 VNNI 预填充仍落后 |
| P1 浮点与 KV | [2a7d7ee F32 FMA](https://github.com/aiqubits/quantinfer/actions/runs/52274723753) 解码通过。F16 和 Q8_0 KV 有独立数值、任务和内存记录。[c398c3d 限定 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52385690885) 的严格 F32 在 EPYC 9V45 六组全请求通过 | [同版 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52385697133) 26 单线程计时不稳。[5d9d136 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52336804154) 和 [caf32fd AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52337641466) 的 F32 FMA 与在线注意力均通过六组全请求，当时严格 AVX‑512 的六组首字仍超限。[7d80b03 严格 F32](https://github.com/aiqubits/quantinfer/actions/runs/52483689260) 仅 256 单双线程首字超限，[同版显式 FMA 加在线注意力](https://github.com/aiqubits/quantinfer/actions/runs/52483694645) 在另一台主机上六组通过。紧凑浮点在不同主机上结果不一致。短输入分块的内存、F16 与 Q8_0 KV 专项已通过。长输入两种指令集的 32、64、128 行均通过 F32 内存与数值专项，首字性能仍待改进 |
| P2 服务和硬件 | [353a902 严格 AVX2 单核短输入](https://github.com/aiqubits/quantinfer/actions/runs/52500258738)、[单核 VNNI 短输入](https://github.com/aiqubits/quantinfer/actions/runs/52418403889/job/162151866954)、[单核 AVX2 校准在线组合](https://github.com/aiqubits/quantinfer/actions/runs/52350646844)、[2048 输入在线服务](https://github.com/aiqubits/quantinfer/actions/runs/52365957442)、单节点分页服务及 [96bf3ef 原生 AMX](https://github.com/aiqubits/quantinfer/actions/runs/52447195885/job/162249427261) 有通过记录 | [96bf3ef 严格单核服务](https://github.com/aiqubits/quantinfer/actions/runs/52447199694) 的 256 token 一、四路吞吐和首字未达标。[4ce492b 回放](https://github.com/aiqubits/quantinfer/actions/runs/52469231244) 三组通过，256 单路首字 P95 仍为参考的 1.281 倍。[f73fb26 双方限定 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52482878873) 在 Xeon 8573C 的四组通过，[限定 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52482886229) 在 EPYC 9V74 仅 26 单路通过。[7fe83f6 限定 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52490304478) 在 Xeon 8573C 的 26 两组通过，256 两组仍超限。双服务核需要独立压测核和稳定的 CPU 时间。多 NUMA 已增加物理核与插槽核对，仍缺真实跨节点吞吐、带宽和尾延迟 |
| 全量回归 | 各小节保留当时的原始数据与限定条件 | 待关键失败项关闭后，在同一版源码核对质量、内存、单请求与服务回归 |

## 发布构建的本地验证

Intel Xeon Platinum 8370C，2 核配额，8 GiB 内存。支持 AVX2、AVX‑512、AVX‑512 VNNI。未验证 AVX‑VNNI 256 位内核、AMX 和跨 NUMA。以下为合成输入的中位数，单位为毫秒。共享环境会影响数据，禁止据此推算整模型首字延迟。

| 提交 | 试验 | 对照 | 候选 |
| --- | --- | ---: | ---: |
| 4efe892 | 严格 Q4，双线程 AVX‑512，128×1024×1024，旧输出行与 16 通道分组，5 对 | 30.734 | 4.905 |
| 4efe892 | 相同形状和线程，动态 Q8，5 对 | 12.008 | 3.244 |
| 2e4ce2c | 151936 项，完整排序与前 40 项排序，9 对 | 8.3724 | 0.4253 |
| 7ceceae | 严格 QKV，双线程，单行独立投影与分组投影，7 对 | 0.7687 | 0.5313 |
| 7ceceae | 同上，128 行 | 64.6105 | 40.5305 |
| 7ceceae | 动态 Q8 分组，128 行 | 16.4833 | 15.7238 |
| 7570f76 | GQA 128 行，起点 0，同一版单线程与双线程，5 对 | 11.0124 | 6.3355 |
| 7570f76 | GQA 128 行，起点 1920，同一版单线程与双线程，5 对 | 570.5044 | 270.1483 |

Q4 仅重排完整 16 输出通道，每组 32 个输入。带符号的缩放、半字节及总权重字节数均保留。Q/K 置换先于重排。尾部尺寸、标量、非 x86 和已有 AMX 专用路径保留原实现。逐位比较分别对照原严格路径和原动态 Q8 路径。分组 QKV 和 Gate/Up 共享输入及线程池，LoRA 和混合精度保留独立投影。RoPE 表按本次请求各自的绝对位置生成，跨层复用。F16、F32 注意力均限制在两个独立查询范围，7570f76 每个范围最多保留 8 行分数。后续 AVX‑512 内核将正好 128 行的 F32 查询块扩展至每个范围 16 行分数，32K 双线程分数缓冲上界随之从 2 MiB 变为 4 MiB，另计解码及其他工作区。F16 仍使用 8 行分数。

```sh
cargo test --release --locked -p quantinfer-backend-cpu -p quantinfer-backend-cpu-simd -p quantinfer-runtime --features quantinfer-backend-cpu/simd --lib
for probe in ggml_panel_probe ggml_group_probe top_k_probe integer_product_probe float_tile_probe tied_head_probe tied_batch_probe gqa_thread_probe paged_gqa_probe long_context_dispatch_4k_to_32k
do
  cargo test --release --locked -p quantinfer-backend-cpu -p quantinfer-runtime --features quantinfer-backend-cpu/simd --lib "$probe" -- --ignored --nocapture --test-threads=1
done
```

AVX‑512 版按每个 KV 头对应的 8 个位置和 2 个查询头划分向量，沿连续的 16 个通道处理 softmax，按原顺序归约。因果边界逐行剔除不可见值，专测未来位置含 NaN 的情况。

`cargo test --release --locked -p quantinfer-backend-cpu-simd --lib gqa_width_probe -- --ignored --nocapture` 使用同一进程、单线程和 128 行 F32 查询，分别测量 5 对。下表只比较内核，跨运行绝对耗时会随共享主机负载波动。

| 可见上下文末端 | AVX2 4×2 ms | AVX‑512 8×2 ms |
| ---: | ---: | ---: |
| 128 | 4.790 | 3.243 |
| 256 | 11.372 | 9.202 |
| 512 | 28.480 | 22.040 |
| 1024 | 86.741 | 68.498 |
| 2048 | 140.598 | 109.800 |

## 质量与性能门槛

- [6e29a9a 校准质量](https://github.com/aiqubits/quantinfer/actions/runs/52108025659) 同一份 GGUF 的 F32 激活和 VNNI 均为 PIQA 23/32，按 token 归一化 22/32。1024 个 WikiText 预测位置的困惑度比值分别为 1.13925 与 1.14911。固定参考为 22/32 和 23/32，每项最多损失 2 题，困惑度比值上限 1.25。
- [该版未校准对照](https://github.com/aiqubits/quantinfer/actions/runs/52108029428) 只有 19/32 和 19/32。该次机器缺少 VNNI，整数侧没有有效报告。[4efe892 校准复测](https://github.com/aiqubits/quantinfer/actions/runs/52109339899) 的 F32 对照为 23/32 和 22/32，整数侧同样缺少指令集。早期校准通过不能替代当前版本复验。
- [f54e96f 内存检查](https://github.com/aiqubits/quantinfer/actions/runs/52108280503) 已通过。后续版本分别跟踪 [QIF 工作负载](https://github.com/aiqubits/quantinfer/actions/runs/52109450899)、[F16 KV](https://github.com/aiqubits/quantinfer/actions/runs/52110551487)、[内存](https://github.com/aiqubits/quantinfer/actions/runs/52110555553) 和 [GGUF 对照](https://github.com/aiqubits/quantinfer/actions/runs/52109334856)。
- llama.cpp 固定在 `0ec4027a2a0183de87c007069adddc06e665f7de`。同一 GGUF、相同 token ID、绑核、贪心、F32 KV。预热后诊断测 3 对，正式测 5 对。要求输出一致、每项最大与最小耗时或速率之比不超过 1.25、steal 不超过 1%。Q4_0 预填充、首字和请求总时长均不超过对照的 110%，短上下文解码吞吐至少持平，2048 上下文至少达到 110%。现有其余格式的解码门槛为 95%。正式报告的 `accepted=true` 仅覆盖该格式原有门槛。另用 `full_request_accepted` 记录所有格式的完整请求结果。内部回归另按固定基线验收。
- 手动对比默认使用严格路径。可选输入 `vnni_quality_run` 只接受相同 main 提交、校准质量已通过的执行号。复用验证集 token，重建并校验重要性矩阵与模型摘要，检查预填充和解码均有 VNNI 调用。缺少硬件或证据时终止。保持现有触发方式。

## 整模型差距与直接整数点积

[4efe892 诊断](https://github.com/aiqubits/quantinfer/actions/runs/52109334856) 的六组输出均与 llama.cpp 逐 token 一致，重复测量稳定。以下为 QuantInfer 除以 llama.cpp 的比值。时间越低越好，吞吐越高越好。该版尚未包含分组投影和并行 GQA。

| 输入 / 线程 / 输出 | 首字时间 | 解码吞吐 | 整请求时间 |
| --- | ---: | ---: | ---: |
| 26 / 1 / 8 | 1.978 | 0.883 | 1.380 |
| 26 / 2 / 8 | 2.219 | 0.700 | 1.686 |
| 256 / 1 / 8 | 4.087 | 0.940 | 3.002 |
| 256 / 2 / 8 | 5.165 | 0.833 | 3.673 |
| 2048 / 2 / 8 | 4.645 | 1.368 | 4.247 |
| 2048 / 2 / 128 | 4.617 | 1.422 | 1.987 |

最后一组中 GQA 占追踪到的预填充算子时间 62.2%。双线程 26 token 的 LM head 占解码算子时间 41.0%。[f185ee3 五对验收](https://github.com/aiqubits/quantinfer/actions/runs/52110755674) 单独记录。[同版校准质量](https://github.com/aiqubits/quantinfer/actions/runs/52110759867) 因主机缺少 VNNI 在构建前停止。

要求 AVX2 的实验选项 `--integer-activations` 仅处理 GGML 输出行中的 Q4_K、Q5_K、Q6_K 和 Q8_0。K 系列每 256 项使用一个动态激活尺度和 16 个局部和，Q8_0 每 32 项一个尺度。每次投影只量化一次输入。原生 QIF、Q4_0 和严格默认模式保持原有路径。此选项与 `--q4-activation-q8`、内存预算和推理配置文件互斥。精度变化需通过配对质量评估。

以下是 `integer_product_probe` 的双线程、128×1024×1024、5 对中位耗时，包含输入量化。只与本机严格浮点激活实现比较。

| 权重 | 严格激活 ms | 动态激活 ms |
| --- | ---: | ---: |
| Q4_K | 57.4563 | 13.7895 |
| Q5_K | 71.6404 | 15.0208 |
| Q6_K | 73.0249 | 13.3325 |
| Q8_0 | 26.6684 | 12.0068 |

四种格式可共享一次独立参考计算，手动执行 `gh workflow run qwen3-task-quality.yml --ref main -f integer_only=all`。每种格式均需在同一权重上比较严格激活和动态激活，两份报告缺一不可。

[3574fa2 的整数激活质量配对](https://github.com/aiqubits/quantinfer/actions/runs/52111545878) 四种格式全部通过。PIQA 共 32 题，困惑度评估 1024 个预测位置。下表的困惑度均除以同一独立 F32 参考值。

| 权重 | 严格正确 / 归一化 | 动态正确 / 归一化 | 严格困惑度比 | 动态困惑度比 |
| --- | ---: | ---: | ---: | ---: |
| Q4_K | 24 / 23 | 23 / 21 | 1.19637 | 1.20946 |
| Q5_K | 23 / 22 | 23 / 23 | 1.11838 | 1.11689 |
| Q6_K | 22 / 22 | 22 / 22 | 1.00420 | 1.01765 |
| Q8_0 | 22 / 22 | 22 / 22 | 0.99695 | 0.99323 |

[7570f76 的 F16 KV 运行](https://github.com/aiqubits/quantinfer/actions/runs/52110551487) 数值测试通过，验收脚本仍扣除了原本用作分数缓冲的输出行，导致执行计数不符。使用独立分数缓冲后，32 行查询块的两种存储都覆盖 57344 行。按修正的检查重放全部三对原始样本通过，F16 除以 F32 的常驻 RSS、首字耗时和吞吐分别为 0.9190、1.0654、0.9878。历史工作流仍标为失败。[dada628 的新一轮 F16 KV 专项](https://github.com/aiqubits/quantinfer/actions/runs/52114664649) 已通过，常驻 RSS、首字耗时、吞吐的比值为 0.9088、1.0385、1.0533。实测共享输出头驻留 311164928 字节，预填充调用一次，解码调用四次。

## 正式对照与浮点投影

[f185ee3 严格 Q4 五对正式对照](https://github.com/aiqubits/quantinfer/actions/runs/52110755674) 未通过性能验收。六组输出均逐 token 一致，稳定性检查通过。26 token 双线程首字时间为 llama.cpp 的 1.825 倍，解码吞吐为 0.772 倍。2048 输入、128 输出、双线程的首字时间为 2.695 倍，解码吞吐为 1.159 倍，整请求时间为 1.810 倍。该组预填充 GQA 占算子时间 52%，解码 GQA 与输出头分别占 44% 和 27%。后续 8×2 GQA 需另行验收。

浮点投影按 4 个输入行和 16 或 32 个输出列分块，沿 K 轴每 64 个元素回写一次，保持逐元素乘加顺序。F16、BF16 权重通过原始位重排后以每元素 2 字节驻留，运算时扩展至 F32。仅将实际加载的紧凑投影计入内存节省，预算预检保留 F32 回退空间。以下是单进程双线程绑核、输入和输出均为 1024 列、六轮轮换执行的中位数。对照和候选使用相同的 F16 可表示权重。共享机器上的内核数据不作为正式验收证据。

| ISA / 输入行 | 旧 F32 ms | 分块 F32 ms | 分块 F16 ms |
| --- | ---: | ---: | ---: |
| AVX2 / 26 | 10.4545 | 6.2705 | 6.2066 |
| AVX2 / 128 | 65.5317 | 24.8893 | 22.7116 |
| AVX‑512 / 26 | 12.8123 | 6.1750 | 5.0638 |
| AVX‑512 / 128 | 67.0945 | 24.0243 | 18.0146 |

## 无损共享输出头

仅在所有 F32 权重都可以用 BF16 逐位还原，且嵌入和输出头已确认共享时启用。151936×1024 的合成词表由 593.5 MiB 缩至 296.75 MiB，减少 296.75 MiB。AVX‑512 双线程、每轮各五对，原共享 F32 与新布局的单次投影中位耗时第一轮为 133.500 和 94.086 ms，第二轮为 166.809 和 102.353 ms。两轮都逐位相同。重排分别耗时 3.570 和 4.168 秒，需单独考虑冷启动。以上是共享云主机数据。

手动 `q4-prefill.yml` 的 `head` 模式固定对照为 `c72526ac0942e4b6d9f1ab4872830ed4ad485c67`。预填充只应执行一次输出头，每次解码也只执行一次。必须保留 26、256、2048 token 配对和 128 token 长解码，以及 logits、KV、峰值内存与实际算子计数检查。

后续改为一次从八个词表行读取并连续写入。单独的五轮交替重排试验中，20480×1024 的中位数从 184.0 降至 81.8 ms，逐元素相同。完整词表的单次重排测得 2.025 秒，尚需整机复验。批量打分共享四个输入行的权重读取，16×1024×16384 合成投影双线程 AVX2 由 202.098 降至 84.855 ms，AVX‑512 由 172.024 降至 72.565 ms，各五对。同期完整词表单行解码复测中，双线程 AVX2 从 110.899 增至 134.450 ms，方向与之前两轮相反。双线程 AVX‑512 从 118.095 降到 87.316 ms。共享主机的数据未能证明 AVX2 单行收益稳定。

针对 AVX2 单行波动，将两个 64 列半组的读取间距从整张 128 列权重块缩短至 32 个输入通道，便于复用同一批缓存行。151936×1024 全词表的独立内核试验使用相同的 BF16 数据，两次各七轮，比较原布局直接读取与按 16、32、64 个通道分段。耗时单位为毫秒。该试验只比较 BF16 读取顺序，不能证明相对原 F32 输出头的整模型收益。

| 轮次 / 线程 | 整块 | 分段 16 | 分段 32 | 分段 64 |
| --- | ---: | ---: | ---: | ---: |
| 1 / 1 | 86.913 | 84.524 | 83.424 | 77.838 |
| 1 / 2 | 87.951 | 78.189 | 71.473 | 83.280 |
| 2 / 1 | 169.915 | 103.020 | 129.975 | 190.909 |
| 2 / 2 | 184.548 | 139.931 | 154.686 | 148.180 |

两轮主机负载相差较大。32 通道在两轮双线程中均减少超过 15% 的内核时间，单线程下也均有改善。各次测量使用相同输入并验证输出。

## 扩展质量协议

手动执行 `gh workflow run qwen3-task-quality.yml --ref main -f cohort=extended`，默认验证校准 GGML Q4_0 严格路径。附加 `-f vnni_imatrix=true` 可在支持的 CPU 上验证校准 VNNI 与严格路径，或使用 `-f integer_only=q4_k` 指定一组整数激活配对。扩展协议固定 PIQA 验证集前 256 题和 WikiText 测试集前 8193 个 token，按 64 个相邻重叠窗口预测 8192 个位置。保留原校准集、F32 独立参考、最多损失两题及困惑度比不超过 1.25 的限制。定时与默认检查仍使用 32 题和 1024 个预测位置。

## 整模型复核与分页 KV

- [9e7340b 的 QIF GQA 对照](https://github.com/aiqubits/quantinfer/actions/runs/52112435196) 在 AVX2 双线程上，2048 输入的首字中位耗时从 170.869 秒降至 43.592 秒，解码从 3.253 升到 9.120 token/s。参考提交为 e7ca0a2。运行未通过，五组都在请求结束后保留过多工作区，长输入分别为 8256 和 129024 字节。后续的 logits 与 KV 重放未执行。这些数据不能代替外部对标或完整验收。
- 原生单行解码改为释放预填充分数缓冲，保留跨层和多块预填充复用。CLI 增加 `prefill_workspace_allocated_bytes`，与请求结束时的 `workspace_allocated_bytes` 分开记录。保持原内存门槛和预检上界。
- [c72526a F32 三对诊断](https://github.com/aiqubits/quantinfer/actions/runs/52113675228) 六组贪心结果与 llama.cpp 相同，2048 输入、双线程、128 输出首字时间为对照的 1.907 倍，吞吐为 0.821 倍。该次尚未使用无损共享 BF16 词表。后续 [dada628 内存审核](https://github.com/aiqubits/quantinfer/actions/runs/52114669464) 已通过。
- 对于 16 个查询头、8 个 KV 头、每头 128 维的 F32 分页缓存，AVX2 和 AVX‑512 直接遍历共享页面，按可见前缀计算两个查询头的全局 softmax，页间按原顺序累计输出。工作区上限为每个可见 token 四个 F32。按 16 token 分页的三组本地合成测试均逐位通过。测试时有并行编译，耗时不计入正式结论。
- 用 `gh workflow run qwen3-service.yml --ref main -f kv_page_tokens=16` 依次测试同一服务二进制的连续缓存和分页缓存。四路并发，每轮三条完整输出和一次首 token 后断连。两次运行均保留全部健康检查，性能比较截取相同输入顺序的共同轮次，核对实际分页行数。吞吐以客户端收到的 token 计，TPOT 为每条完整流首尾 token 时间差除以后续 token 数。此项仅衡量内部差距。

## 公开任务与服务复测

- [c04eed8 校准 Q4_0 扩展组](https://github.com/aiqubits/quantinfer/actions/runs/52114983405) 通过。PIQA 原始及按长度归一后分别为 174/256、183/256。WikiText 8192 个预测位置困惑度为 61.864，相对 F32 为 1.1271。
- [386ede6 校准 VNNI 小样本](https://github.com/aiqubits/quantinfer/actions/runs/52117107576) 首次运行器缺少 VNNI，重跑后通过。两条路径 PIQA 均为 23/32 和 22/32，1024 个预测位置相对 F32 的困惑度比为 1.1392（严格）和 1.1491（动态激活）。[扩展配对](https://github.com/aiqubits/quantinfer/actions/runs/52118110693) 单独验收。
- [dada628 共享词表头](https://github.com/aiqubits/quantinfer/actions/runs/52114659477) 四组短输入的解码有三组未过 1.15 倍门槛。26、256 输入各按单、双线程排列，最后为 2048 双线程，吞吐比依次为 1.164、1.118、1.132、1.113、1.098。2048 的峰值 RSS 比为 0.902。[改进后复测](https://github.com/aiqubits/quantinfer/actions/runs/52118106825) 沿用 c72526a 基准。
- [505f0d8 服务配对](https://github.com/aiqubits/quantinfer/actions/runs/52116776544) 通过。连续与分页分别完成 130 和 133 轮，含同等次数的主动断连。前 130 轮吞吐从 10.791 升至 11.021 token/s，首字 p95 从 1289.61 降至 1250.80 ms，TPOT p95 从 281.87 降至 273.88 ms。各自结束的 RSS 为 677196 和 715096 KiB。两次 soak 顺序执行，未与外部服务对比。

## Q8_0 KV 试验

显式选择 `--kv-cache-dtype q8_0`。F32 和 F16 仍使用原有布局。Q8_0 对每个头的连续 32 个值保存一个 F32 缩放系数和 32 个有符号字节。对 16/8/128 的 AVX2 和 AVX‑512 解码及 AVX2 分块预填充，逐块展开到栈上。直接计算必须与解码后 F32 参考逐位相同。缓存与预检均包含缩放系数，预检另外保留一层回退工作区。

执行 `gh workflow run qwen3-kv.yml --ref main -f storage=q8_0`，对固定 F32 权重、独立参考及四种输入检查量化误差。独立试验协议预设最大 logits 差 1.0、KL 上限 0.005、Top‑10 最少重合 8 项、英文贪心与 EOS 相同、整段与分块的 logits 和全层 KV 相同。KV 占 F32 的 9/32，KV 连同工作区至多 35%。三对进程的延迟、吞吐、稳定性和 RSS 沿用原 F16 上限。默认专项继续读取原 F16 协议。试验门槛只用于筛查，Q4 权重下的公开任务质量和端到端性能还需单独验收。

本地 `q8_direct_gqa_probe` 以已解码的同一份 KV 为对照。每组预热一次后交替测量五对，全部逐位相同，原生路径未分配整层解码缓冲。以下为单层耗时中位数（毫秒），不含追加。共享 CPU 波动明显，不能用作整模型结论。8192 双线程解码两轮观察到变慢，需要继续定位。

| 线程 | 可见长度 | 查询行 | 已解码 F32 | Q8_0 |
| --- | --- | --- | --- | --- |
| 1 | 2048 | 32 | 232.981 | 185.720 |
| 1 | 2048 | 1 | 10.130 | 12.047 |
| 1 | 8192 | 1 | 42.230 | 35.970 |
| 2 | 2048 | 32 | 205.296 | 152.299 |
| 2 | 2048 | 1 | 14.701 | 13.986 |
| 2 | 8192 | 1 | 55.166 | 66.040 |

### 紧凑键的字节转置

在 AVX2 下转置八行有符号编码后再逐列乘各行缩放系数，避免先构造 4 KiB 的 F32 键缓冲。保留不足八行的原有标量求和顺序，所有测试与显式解码参考逐位一致。在核心 0 和 1 上按 AB、BA、AB 顺序执行三对 `q8_direct_gqa_probe`。每个进程预热后测五次，下表为三轮进程中位数的中位数，单位 ms。主机波动明显，2048 双线程第二轮慢约 8%。两边均为 Q8_0，原版为 680effe。

| 线程 | 解码长度 | 原版 | 字节转置 |
| --- | --- | --- | --- |
| 1 | 2048 | 7.966 | 3.970 |
| 1 | 8192 | 36.331 | 30.509 |
| 2 | 2048 | 6.564 | 5.321 |
| 2 | 8192 | 32.169 | 20.265 |

使用 `gh workflow run qwen3-task-quality.yml --ref main -f kv_q8=true -f cohort=extended` 在同一份校准 GGML Q4_0 上配对，激活保持严格模式。两侧先分别通过独立 F32 质量协议，再要求缓存压缩对同权重 F32 KV 的额外困惑度增幅不超过 2%，PIQA 两种计分各至多少答对两题。缓存字节核对覆盖每个窗口和每个选择分支。此处的 2% 是新增的试验门槛。

## 严格 Q4_0 与 llama.cpp 的正式对标

[386ede6 在 Xeon 8573C 的五对验收](https://github.com/aiqubits/quantinfer/actions/runs/52117103401) 未通过。六组测量稳定且贪心 token 全部相同。2048 输入、双线程、128 输出首字、吞吐和总耗时分别为 llama.cpp 的 2.669、1.460 和 1.410 倍。26 双线程吞吐只有对照的 0.881 倍。长输入独立追踪中，预填充 GQA 占 35.3%，Gate/Up、QKV、Down、O 投影合计 60.3%。解码 GQA 占 46.4%，词表头占 19.3%。后续重测应保留六组，不以局部加速抵销短输入回归。

## 严格 Q4_0 投影与 GQA 复核

[505f0d8 的 QIF 配对](https://github.com/aiqubits/quantinfer/actions/runs/52116780572) 已通过。参考为 e7ca0a2，AVX2 双线程 2048 输入首字中位耗时从 166.967 秒降到 43.057 秒，解码从 3.313 升到 9.895 token/s，峰值 RSS 从 1420480 降到 1279456 KiB，请求结束的工作区从 8256 字节降到零。26 和 256 的单、双线程回归检查通过。双线程三种长度全部生成 token、logits 摘要和各层 KV 摘要重放相同。原生 QIF 上这轮包含共享词表头等多项改动。

严格 GGML Q4_0 现在分别编译 1、2、3、4 行内核，先合并 0 和 2，再合并 1 和 3，保持原有浮点树。把 4 位无符号数放到 2²³ 的低尾数位，减去 2²³ + 8 可精确得到 −8 到 7 的整数。通过全编码、全位置和不同块高的独立检查。VNNI 调度不变。

对照 4d451e9 的 `PanelKernel::apply`，同一 release 优化级别二进制内交替调用两个版本，输入和输出宽度均为 1024。固定核心 2，每组预热一对、测 41 对，单次报告为线程 CPU 时间中位数，单位 μs。全部输出逐位相同。主机受调度波动影响，早期短样本中同一代码的两次计时也有显著差异。本表仅作为算子级诊断。

| 指令集 | 行数 | 原版 | 当前 | 当前更快的配对数 |
| --- | --- | --- | --- | --- |
| AVX2 | 1 | 151.88 | 130.65 | 32 |
| AVX2 | 2 | 179.32 | 161.75 | 29 |
| AVX2 | 3 | 248.83 | 197.50 | 34 |
| AVX2 | 4 | 319.58 | 243.01 | 34 |
| AVX‑512 | 1 | 86.48 | 76.26 | 26 |
| AVX‑512 | 2 | 126.71 | 105.84 | 29 |
| AVX‑512 | 3 | 129.43 | 108.90 | 33 |
| AVX‑512 | 4 | 175.63 | 149.34 | 33 |

## 共享词表头复测与长上下文访问顺序

[386ede6 共享词表头复测](https://github.com/aiqubits/quantinfer/actions/runs/52118106825) 已通过。相对 c72526a，26 和 256 输入的单、双线程吞吐比分别为 1.446、1.164、1.399、1.167，四组均超过 1.15。2048 双线程生成 8 和 128 个 token 的吞吐比分别为 1.088 和 1.072，均超过长输入下限 0.95。三种长度的 token、logits 和 KV 重放记录相同。此项目检查原生 QIF，GGML 同文件对照仍单列。

长上下文 GQA 在可见 K 与 V 总大小超过 7 MiB 时，在每个工作线程内依次处理同一 KV 头的所有查询块，减少重复读取。该经验切换点按物理布局计算，F32、F16、Q8_0 分别从 897、1793、3186 个可见 token 开始。短输入继续先处理同一查询块的八个头。没有改变每一行的因果边界、求和顺序或工作区上限。

本地以 63d74b4 为对照，固定核心 2，每次处理最后 128 行，按线程 CPU 时间报告中位数。2048 长度的 F32 每轮七对，两轮 AVX2 耗时比分别为 0.674、0.581，AVX‑512 为 0.733、0.690。F16 在 2048 长度七对的比值为 0.877，Q8_0 在 4096 长度五对为 0.718。所有输出逐位相同。128 和 512 长度的 F32 比值介于 0.858 至 1.093，1024 长度的 F16 比值为 1.081。短输入有波动，保留整模型回归检查。

## Q8_0 数值回归与 AMX 回退

[680effe 的 Q8_0 KV 验收](https://github.com/aiqubits/quantinfer/actions/runs/52118733049) **未通过**。四种输入分块一致，逐步最优 token 与 F32 相同，Top‑10 最少重合 9 项。英文、中文历史、思考、长输入的最大 logits 差分别为 2.810、1.985、3.068、0.767。前三组均超过上限 1.0，英文 KL 为 0.00716，超过 0.005。独立配对的驻留 RSS 比 0.832、峰值 RSS 比 0.839、首字比 0.939、解码吞吐比 1.187。尚不能推荐启用有损缓存。保留原有数值限值，[Q4_0 权重下的公开任务](https://github.com/aiqubits/quantinfer/actions/runs/52119508877) 另行判定。

Linux x86‑64 启用 AMX 构建时，只有指令和本线程扩展状态权限均可用才保留 AMX 需要的原始输出行布局。否则使用 VNNI 分组投影，并避免预先分配注定无法执行的 AMX 输出缓冲。线程池工作线程仍在调用前单独检查。无 AMX 的 8370C 上启用 AMX 构建测试通过，覆盖 VNNI 分派计数、逐位对照和安全拒绝。原生 AMX 仍待实机验证。

## 扩展 VNNI 与紧凑缓存质量

- [386ede6 扩展 VNNI](https://github.com/aiqubits/quantinfer/actions/runs/52118110693) 两侧通过。同一校准 GGML Q4_0 在严格与动态激活下 PIQA 均为 174/256，按长度归一后分别为 183 和 185。8192 个预测位置的困惑度分别为 61.864 和 62.155，相对独立 F32 的比为 1.1271 和 1.1324。[63d74b4 标准配对](https://github.com/aiqubits/quantinfer/actions/runs/52120306897) 也通过，已用该提交[单独对标 VNNI](https://github.com/aiqubits/quantinfer/actions/runs/52121234156)。
- [680effe F16 KV](https://github.com/aiqubits/quantinfer/actions/runs/52118736502) 四组均通过。最大 logits 偏差 0.02164，所有位置 Top‑10 均相同。相对 F32 的驻留 RSS 比为 0.909，首字比为 1.011，解码吞吐比为 0.928。
- 针对 680effe 的 Q8_0 短输入失真，在缓存写入时以峰值映射到 127 的原始块为对照，试算映射到 126、125、124 的候选。按注意力实际使用的 F32 重建值检查误差，只接受最大绝对误差和平方误差都更低的候选。完全相同的块和零块直接返回，保持块布局、权重量化流程和原整模型门槛。报告额外记录逐步 logits 差、KL 和 Top‑10 重合数。逐块误差下降不能保证最终 logits 改善。
- 固定核心 2，65,536 个均匀合成块（每块 32 个值，范围 ±2）。27,458 个块改善，均方误差比为 0.9101，块内最大误差均值比为 0.9836。两轮各九对测量，逐块提前退出后，写入量化中位时间分别由 17.48、17.82 ms 升至 60.98、54.78 ms。这里仅计编码。新增开销和整模型误差均待复核，若没有整模型质量收益，应撤销额外拟合。

## 63d74b4 严格路径复核

[五对 GGML Q4_0](https://github.com/aiqubits/quantinfer/actions/runs/52120302330) 六组计时稳定、输出一致，整体仍未通过。26 token 单、双线程解码吞吐比分别为 0.943、0.949，256 token 为 1.082、1.005，2048 双线程生成 8、128 个 token 为 1.227、1.221。对应首字比为 2.481、2.500、3.034、3.057、2.605、2.605。2048 输入、128 输出样本中，预填充的四类投影合计占 72.7%，GQA 占 23.9%。解码的 GQA 占 51.6%。此版本尚未包括按 KV 头遍历长上下文的改动。

## AVX‑512 因果注意力的连续通道归约

以 f58b19c 为对照。把 16 路 softmax 分成全可见前缀和最后 7 个逐步可见的键。每组 8 个全可见的值按查询头处理，将同一个权重复用到 128 个连续通道，沿原键序累加。未改变分数缓冲、分派阈值或 AVX2 实现。额外用 F16 缓存测试所有 7 个未来位置边界，未来键为 NaN、值为正无穷，检查可见区逐位相同。

8370C 固定核心 2，F32 最后 128 行，预热后交错测量线程 CPU 时间，两个独立轮次均逐位相同。表中为各轮候选与对照的中位耗时之比。短输入差异接近噪声水平，2048 的内核改进仍需整模型复核。

| 可见 token | 每轮配对数 | 第一轮 | 第二轮 |
| ---: | ---: | ---: | ---: |
| 128 | 21 | 1.034 | 0.965 |
| 512 | 13 | 0.923 | 0.895 |
| 2048 | 11 | 0.784 | 0.780 |

## 校准 VNNI 与整数激活的独立对标

[63d74b4 校准 Q4_0 VNNI 五对](https://github.com/aiqubits/quantinfer/actions/runs/52121234156) 首次分配的机器缺少指令支持。重试在 AMD EPYC 9V45 上完成，六组输出与 llama.cpp 一致、计时稳定。26 token 单、双线程的首字比分别为 0.687、1.073，256 token 为 0.962、1.322，2048 双线程生成 8、128 个 token 为 1.515、1.480。解码吞吐比依次为 1.918、1.373、2.037、1.418、1.758、1.756。前三组全项通过，后三组首字和预填充超过 1.10，整体未通过。最后一组整请求比为 0.899，预填充 GQA 占 52.6%，解码 GQA 占 54.8%。该对照早于按头遍历与连续通道优化。

[4d451e9 扩展 Q8_0 KV 配对](https://github.com/aiqubits/quantinfer/actions/runs/52119508877) 未通过。相同校准 Q4_0 权重下，从 F32 切换到 Q8_0 缓存，PIQA 从 174/256 降至 169/256，损失超过两题。归一化得分为 183 与 182，困惑度从 61.864 升至 62.994，比值 1.0183。此结果使用原始峰值量化。

对标支持手动选择 `gh workflow run qwen3-task-quality.yml --ref main -f integer_only=all -f cohort=extended -f compare_cpu=true`。也可将 `integer_only=all` 替换为单一格式或 `vnni_imatrix=true`。只有在选定的所有质量配对通过后，才以同一提交在独立机器上重建相同 GGUF，检查参考数据、配对报告和 GGUF 摘要，再执行五对正式验收。通过 CLI 报告的 `integer_prefill` 与 `integer_decode` 核对实际完成的目标格式调用，缺任一阶段即报错。原有手动入口和定时、推送、PR 行为保持不变。

## 动态激活编码与 VNNI 投影

[2fea3f1 的整数扩展配对](https://github.com/aiqubits/quantinfer/actions/runs/52123376652) 已启动。[同版 VNNI](https://github.com/aiqubits/quantinfer/actions/runs/52123382352) 分配到的 CPU 缺少指令，未获得有效样本。

相对 2fea3f1，将 32 个值的 Q8_0 和 256 个值的 Q8_K 激活编码共用 AVX2 路径。最大绝对值和缩放覆盖整块，向零取整后按小数部分补偿，精确保留半整数远离零的规则。按原顺序写回有符号字节并计算校正项。零块、次正规数、缩放下溢、非有限数与峰值极限均与标量实现对照。与 KV 缓存的编码规则分开。

8370C 核心 2 单线程，交错采样线程 CPU 时间，同一批 2,097,152 个输入，21 对两轮。含输出分配的 Q8_0 激活编码中位耗时比 0.283、0.240，Q8_K 为 0.152、0.182。比较所有块的字节、缩放与校正项。

VNNI 为 1～4 行分别生成固定大小的累加器。单行将高低半字节独立累加，在转换成 F32 前合并，保留原有块间顺序。AVX‑512 VNNI 的 1024×1024 合成投影不计编码，三轮各 41 对，所有输出逐位相同。1、2、3、4 行各轮的中位耗时比分别为 0.853～1.012、0.654～0.765、0.744～0.851、0.595～0.798。单行提升不稳定。AVX‑VNNI 256 位和 AMX 原生执行仍需实机验证。

## 紧凑缓存复测与 Q8 拟合撤回

[57a65a6 F16](https://github.com/aiqubits/quantinfer/actions/runs/52121276242) 通过所有门槛。最大 logits 差 0.02164，四组所有位置的 Top‑10 均相同。驻留 RSS 比 0.909，首字比 1.054，解码吞吐比 0.920。

[f58b19c 的 Q8_0 缩放试算](https://github.com/aiqubits/quantinfer/actions/runs/52121980791) 仍有三组短输入失败。英文最大 logits 差降至 2.332，KL 为 0.00553，中文历史最大差降至 1.901。思考和长输入上升至 3.087 和 0.929。进程配对通过，驻留 RSS 比 0.832，首字比 1.002，解码吞吐比 1.239。额外编码成本没有换来更多通过的用例，已恢复原始峰值编码，保留逐步诊断和原门槛。缓存写入测试对照原生块，包括零值、次正规数和 F32 极值。显式选择 Q8_0 KV 时 CLI 和服务端向标准错误输出质量风险提示，默认仍为 F32。

## 按头并行的 RMSNorm 与 RoPE

对每个 token 的八个查询头或键头分配八条 AVX2 通道，按原维序计算平方和。随后原地处理前后半段旋转，保持原有乘加分离、表索引和张量分配。支持头宽 64、128、256 及八的倍数个头，其他形状和不支持 AVX2 的配置保留原实现。测试覆盖逐 token 和广播旋转表、负零、多个头组、非法步长、溢出及回退。

相对 9db6dab 的融合循环，8370C 核心 2，独立输入预热后 31 对线程 CPU 时间，两轮全部逐位相同。头宽 128 下处理 1、26、128 个 token，8 个头各轮中位耗时比分别为 0.207/0.207、0.175/0.192、0.212/0.191，16 个头为 0.303/0.209、0.301/0.296、0.196/0.203。此处只计归一化和旋转，不含构造输入和查表数据。该算子在 63d74b4 的 VNNI 长输入追踪中仅占预填充时间的 1.3%。

## 57a65a6 严格路径与分页前缀隔离

[57a65a6 严格路径五对](https://github.com/aiqubits/quantinfer/actions/runs/52121271893) 在 AMD EPYC 7763 上六组输出一致、计时稳定，仍未通过。26、256 输入各单、双线程和 2048 输入双线程生成 8、128 个 token，首字比依次为 2.475、2.634、2.934、2.970、3.168、3.178，解码吞吐比为 0.718、0.652、0.836、0.765、1.122、1.140。长输入最后一组 GQA 分别占预填充与解码的 35.8% 和 42.0%。不同托管主机的相对值不能直接用于计算提交间提升。

克隆 KV 时只保留逻辑历史和配置，工作区按请求重新按需分配。F16、Q8_0 的标量回退测试在 33 个 token、8 个 KV 头和 128 维时，源缓存保留至少 270,336 字节的解码工作区，克隆初始工作区为零。清空源缓存后重算输出逐位相同。分页追加在预留阶段分离需要改写的共享页，只复制可见前缀。批处理异常回滚清零尾页中已失效的部分，释放后续页。

12 轮本地隔离压力测试均通过。每轮使用 1、16、32、64 个 token 的页长，每种长度取两个前缀样本，每个前缀创建 8 个并发分支，共 768 个分支。检查完整页共享、不同后缀独立写入、直接分页解码与独立连续标量输出逐位一致、清空分支时释放页和引用归还。另测两层间批处理失败后的尾页清理与重试。服务端仍按请求持有缓存，未引入跨用户共享。

## 校准 VNNI 复核与多 NUMA 服务测量入口

[b8850bc 标准质量配对](https://github.com/aiqubits/quantinfer/actions/runs/52124415513) 在 AVX‑512 上两侧均通过，PIQA 均为 23/32，按长度归一均为 22/32。严格与 VNNI 的困惑度比为 1.13925 与 1.14911。已进入同提交性能对照，性能需另行判定。

在专用 Linux 多节点服务器上，可给原服务测试 `tests/conformance/qwen3_service_soak.py` 追加 `--numa-nodes 0 1`。节点必须互异，各有当前进程可用且互不重叠的 CPU。常规检查通过后每节点启动一个独立的服务进程，沿用 `--kv-page-tokens` 选择。各进程同步开始四路并发测试，记录首字、逐 token 和整请求 p50/p95/p99、断连及 RSS。总体吞吐使用所有进程交付的 token 数除以首个进程开始至末个进程结束的总时长。启动和压测后均核查服务线程亲和性与 `/proc/PID/numa_maps` 映射页分布。各进程的映射页可能包含同一文件的共享页，不能累加估算物理占用或带宽。

本地发布版在单节点上限制至 CPU 1 和 2。无模型启动，健康接口正常，全部四个线程均保持在允许集合，映射页在节点 0。请求同时使用节点 1 时预检查拒绝执行。此处只验证绑核和诊断入口。多 NUMA 吞吐、时延和真实内存带宽仍待实测。

## 单核 HTTP 跨框架配对

手动运行 `gh workflow run llama-cpu.yml --ref main -f service_only=true -f dtype=q4_0`。使用固定版本 llama-server 与 QuantInfer 的同一份 GGML Q4_0、F32 KV，两个服务轮流使用同一物理核，客户端独占另一核的亲和性。26、256 个原始输入 token 各测 1、4 并发，禁用提示缓存。每组双方先预热一批，再交错测 5 对，每批 4 个请求，各输出 8 个贪心 token。客户端从发出请求计时，逐流记录到达时刻和生成 ID，并核实实际合批、完成数与参考端提示处理量。

每组生成吞吐须达到参考的 90%，20 个请求中首字和输出 token 间隔均值的 p95 各不超过参考的 115%。输出不一致、批次耗时极差比超过 1.25、CPU 被虚拟机管理程序占用超过 1% 均不通过。原始结果保存在 `qwen3-llama-service` 的 `results/service.json`。[a769dc2 的内存预算审计](https://github.com/aiqubits/quantinfer/actions/runs/52125217576) 通过。

## 跨头型的有序注意力

对专用 16/8/128 以外的连续 F32 缓存，AVX2 按八个键并行点积，最多四个查询共享转置。覆盖 MHA、MQA、整数分组 GQA，头宽 64、128、256。每个查询独立截断未来键值，分数缓冲最多为可见长度的四倍。F16 与 Q8_0 在这些头型上复用原有解压回退，再走连续 F32 内核。有效长度不足 8、其他宽度、分页及不支持 AVX2 时保留原路径。CLI 在 `cpu_execution.gqa_dense` 分列预填充和解码命中行数。

8370C 固定核心 2，发布构建运行 `dense_attention_probe`，每组九对，单层端到端耗时中位数相对同版标量的比值如下。两轮全部逐位相同，主机有明显抖动。这些数字只反映合成头型，不代表 0.6B 的专用内核或实际模型速度。

| 查询头/KV 头/宽度 | 1024 最后 1 行 | 26 行短输入 | 256 最后 128 行 |
| --- | --- | --- | --- |
| 8/8/64 | 0.660、0.237 | 0.216、0.540 | 0.212、0.213 |
| 9/3/64 | 0.177、0.354 | 0.515、0.681 | 0.252、0.254 |
| 32/8/128 | 0.257、0.297 | 0.441、0.574 | 0.155、0.159 |
| 8/1/256 | 0.171、0.121 | 0.290、0.284 | 0.157、0.129 |

## b8850bc 校准 VNNI 整模型复测

[EPYC 9V45 五对](https://github.com/aiqubits/quantinfer/actions/runs/52124415513) 的六组输出与 llama.cpp 一致。26 输入单、双线程、256 输入单、双线程、2048 输入双线程生成 8、128 个 token 的首字比分别为 0.620、0.890、0.881、1.058、1.938、1.927。解码吞吐比分别为 2.062、1.436、2.087、1.434、1.762、1.749。第 1 组计时不稳定，第 2 至 4 组通过，最后两组预填充及首字超标，第 5 组总耗时也超标。末组 GQA 占预填充的 72.7%、解码的 56.6%。长输入仍需优先优化。[a769dc2 的连续与分页服务压力测试](https://github.com/aiqubits/quantinfer/actions/runs/52125213290) 通过。跨框架 HTTP 首次构建下载到不匹配的网页资源，965e3d5 关闭预构建 UI 下载后[重新运行](https://github.com/aiqubits/quantinfer/actions/runs/52126785148)。

## AVX‑512 有序 softmax

对 16/8/128 头型中所有查询可见的前缀，使用向量最大值、减法及按键顺序的加法。把标量 `exp` 独立成连续循环，避免每次调用数学库时保存仍在使用的向量。末尾七个键继续按各行可见范围运算。没有使用近似指数、改变分数缓冲上限或改变分派条件。

8370C 核心 2，与 7c99c19 同进程对照，F32 最后 64 行，计线程 CPU 时间。128、512、1024、2048 个可见 token 分别交错 31、15、13、11 对，两轮中位耗时比分别为 0.877/0.898、0.976/0.901、0.943/0.981、0.943/0.818。全部输出逐位一致。AVX2 的 512 与 2048 个 token 各有一轮中位耗时上升，保留原内核。增大键分块和复制整头 KV 的试验未合入。当前本地数据不能用于推断 AMD 整模型收益。

[bd6d527 工作负载矩阵](https://github.com/aiqubits/quantinfer/actions/runs/52122895280) 的基础格式、容器、原生 K、GGUF 和三项 K 数值核对通过，可选资源诊断跳过。[c65555d F16 KV 验收](https://github.com/aiqubits/quantinfer/actions/runs/52124863107) 四组 Top‑10 均完全重合，最大 logits 差 0.02164，KL 至多 2.25×10⁻⁷。相对 F32 KV 的峰值 RSS、首字耗时、解码吞吐比分别为 0.909、1.048、0.977，均通过。两项结果均早于本次 softmax 改动。

## 独立词表输出头与加载成本

Qwen3 和 Llama 先检查嵌入与输出权重是否可共享。对于独立头，从两种物理布局直接构造每组 128 个输出的 BF16 面板。仅当后端可用、词表宽度满足分组要求且所有浮点值均有限并逐位无损时才接入。其余情况沿用原加载与计算。CLI 对独立面板记录 `independent_bf16_bytes`、`independent_bf16_prefill` 和 `independent_bf16_decode`，不会扣除共享嵌入的内存。模型准入预算仍采用较保守的 F32 估算。

8370C 核心 2，`independent_head_probe`，合成 BF16 输出行，隐藏宽度 1024、词表 16384，每轮预热后九对，三轮 logits 逐位一致。下表为每轮中位数，单位毫秒，包含从内存中的 GGUF 解码及打包，不含磁盘、分词和其余层。独立头的权重从 64 MiB 减至 32 MiB。仍需独立输出头的真实模型和冷进程复核。

| 轮次 | 展开并转置 | 直接打包 | 原单行投影 | 面板单行投影 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 323.02 | 167.67 | 19.75 | 8.66 |
| 2 | 245.85 | 99.00 | 12.21 | 7.63 |
| 3 | 307.19 | 125.41 | 15.98 | 5.74 |

[2fea3f1 扩展整数激活质量检查](https://github.com/aiqubits/quantinfer/actions/runs/52123376652) 中 Q8_0 通过。256 题 PIQA 原始正确数从 176 到 175，按 token 归一化从 183 到 181。8192 个预测位置的困惑度从 54.749 到 54.611。这些数据对应投影权重和激活，与 Q8_0 KV 的独立验收分开。

## 单核服务首次实测与可选 VNNI 路径

[965e3d5 严格 Q4_0 的五对 HTTP 测量](https://github.com/aiqubits/quantinfer/actions/runs/52126785148) 在 AMD EPYC 9V74 上完成。每个请求的八个输出 ID 均一致，四路并发确认发生合批。下表为 QuantInfer 与 llama-server 之比。四组吞吐及 p95 首字耗时均未达标，四路并发的逐 token 延迟也超标。26 个输入、四路并发时，首字 p95 分别为 2339 和 966 毫秒。256 个输入、四路并发时分别为 23899 和 8595 毫秒。这组结果还未包括 a0ee4fb 的有序 softmax。

| 输入 | 并发 | 生成吞吐 | p95 首字耗时 | p95 逐 token 耗时 |
| ---: | ---: | ---: | ---: | ---: |
| 26 | 1 | 0.615 | 2.401 | 1.002 |
| 26 | 4 | 0.554 | 2.420 | 1.724 |
| 256 | 1 | 0.352 | 3.219 | 0.963 |
| 256 | 4 | 0.374 | 2.781 | 2.799 |

`quantinfer-server --model qwen3=model.gguf --q4-activation-q8 qwen3` 仅对指定的固定模型显式开启有损激活，要求 CPU 支持 VNNI 且全部解码层投影都已装载为 GGML Q4_0 面板。其他模型保留默认行为。服务启动不验证模型质量。校准对标使用 `gh workflow run qwen3-task-quality.yml --ref main -f vnni_imatrix=true -f compare_service=true`，以同一次工作流中的质量通过结果、提交及 GGUF 哈希为准，并逐批核对实际投影计数。校准结果见下文，严格模式保留首轮结果。

本地发布版 HTTP 服务用单层合成 GGUF 检查分派，两个模型名引用同一文件，按严格、VNNI、严格顺序各请求八个 token。目标路径每次 56 次投影，另一条为零。将其中一层的 FFN Up 换为 F32，显式 VNNI 模型被拒绝。256 输入的单路和四路流式测试分别完成四个请求、32 个输出 token，两种模式的实际合批步数均分别为 0 和 7。此项只验证路由和计数器。

## 可选的分块在线注意力与长上下文对标

[471911e 内存审计](https://github.com/aiqubits/quantinfer/actions/runs/52129526428) 通过。[a0ee4fb 单请求](https://github.com/aiqubits/quantinfer/actions/runs/52128419128) 与 [84b2f3d 服务](https://github.com/aiqubits/quantinfer/actions/runs/52129651848) 的校准质量步骤均通过，两次对照与候选的 PIQA 分别为 23/32、归一化 22/32。严格模式和 VNNI 的困惑度分别为 59.642、60.158。这两版还未包含在线注意力。

在 AVX‑512F 上用 `generate --online-attention` 或 `CpuScalar::with_online_attention()` 显式启用。完整的 8 行查询按 64 个键迭代，跨块归并最大值、分母和未归一化的加权值。每个工作线程的查询、加权值及分数三个主要栈数组共 20 KiB。使用 FMA 和范围缩减后的七次多项式近似指数，浮点舍入可能影响输出。仅覆盖连续 F32 KV、16 个查询头、8 个 KV 头、头宽 128 的预填充，保留尾行和单行解码原路径。CLI 拒绝无法分派的配置，并按实际分块和层数校验完成行数。服务和默认路径均保持原有语义。

在 Xeon Platinum 8370C 单核使用 `cargo test --release --locked -p quantinfer-backend-cpu-simd --lib online_gqa_probe -- --ignored --nocapture`，每轮预热后交替测五对。表内为 128 行合成查询的两轮耗时中位数，单位毫秒。两轮所有长度最大绝对误差为 1.67×10⁻⁶。数据只覆盖内核。

| 可见上下文末端 | 有序第一轮 | 在线第一轮 | 有序第二轮 | 在线第二轮 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 3.110 | 2.168 | 3.062 | 2.729 |
| 256 | 7.734 | 6.370 | 7.774 | 6.147 |
| 512 | 22.026 | 12.501 | 15.865 | 12.552 |
| 1024 | 43.042 | 34.501 | 37.779 | 25.983 |
| 2048 | 97.083 | 62.007 | 77.620 | 57.844 |

双线程 `long_online_prefill_4k_to_32k` 使用独立随机 K、V 和末尾 16 行查询。4K、8K、16K、32K 相对有序输出最大绝对误差均低于 10⁻⁶。32K 的有序分数缓冲为 2,096,896 字节，在线路径没有申请堆上分数缓冲。此项不含 KV 本身、线程栈和未对齐尾行。单层 GGUF 的九组 CLI 检查覆盖独立启用、与 VNNI 组合、分块尾行和不支持的配置。

`gh workflow run qwen3-task-quality.yml --ref main -f vnni_imatrix=true -f online_attention=true -f compare_cpu=true -f max_prompt=8192` 先校验校准 Q4_0 的 VNNI 与在线注意力组合，再复用同一模型做五对 llama.cpp 对标。原六组保持不变，`max_prompt` 可选 4096 或 8192，按上限追加双线程、8 个输出的长输入，沿用 2048 的全部门槛。单独的 VNNI 质量记录不能证明新组合达标。缺少 ISA、分派证据、测量结果均保留待验收。

## LoRA 分组与临时内存

同为 Q4_0 输出面板的 QKV 或 Gate/Up 先合并计算底座，对有适配器的矩阵单独计时 `lora_delta`。混合底座和嵌套适配器仍独立投影。`KernelBackend::try_add_lora` 默认返回 false 且不修改输出。可用 AVX2 时，秩为 1、4、8、16、32、64 且输出为 32 列的整数倍时逐行计算，保留原有浮点累加和缩放次序。每行主要临时数组为秩向量和 32 个增量值，最多 384 字节。Qwen3 128 行、秩 8 的 Q 投影省去 1 MiB 的完整增量张量及 4 KiB 的低秩张量。其他形状保留两次矩阵乘法。

`cargo test --release --locked -p quantinfer-runtime -p quantinfer-backend-cpu --features quantinfer-backend-cpu/simd --lib lora_group_probe -- --ignored --nocapture --test-threads=1`。Qwen3 尺寸的合成 QKV 在 Q、V 上使用秩 8 的适配器。Xeon 8370C 双线程，5 轮各 7 对。下表为五个轮内中位数的中位数。共享机器噪声明显，第一轮严格单行从 3.67 增至 5.30 毫秒，其他四轮下降。所有被测输出均与原独立投影和完整增量逐位相同。需在真实适配器上复测。

| 模式 | 行数 | 独立投影 ms | 分组与直接累加 ms |
| --- | ---: | ---: | ---: |
| 严格 | 1 | 3.6166 | 2.1950 |
| 严格 | 128 | 154.8478 | 134.1345 |
| VNNI | 1 | 1.3571 | 0.5013 |
| VNNI | 128 | 40.3271 | 22.7082 |

## 校准 VNNI 服务首次对标

[84b2f3d 的服务对照](https://github.com/aiqubits/quantinfer/actions/runs/52129651848) 在 EPYC 9V74 上完成五对。256 token 单路和四路吞吐分别为对照的 1.550、1.671 倍，首字 p95 为 0.677、0.585 倍，逐 token p95 为 0.494、0.633 倍，均通过。26 token 两组从第二个输出起分歧，整体未通过。同一 GGUF 的 [b8850bc CLI 对照](https://github.com/aiqubits/quantinfer/actions/runs/52124415513) 两端第二个 token 都是 151645。HTTP 的 llama-server 开启 `ignore_eos` 时会给结束标记添加负无穷偏置，QuantInfer 只取消提前停止。需要按相同的候选集合复验。

## 有序 softmax 后的校准 VNNI 对照

[a0ee4fb 五对实测](https://github.com/aiqubits/quantinfer/actions/runs/52128419128) 在 Xeon Platinum 8573C 上六组均稳定且逐 token 一致。相对固定 llama.cpp，26 输入单线程、双线程首字比值为 0.560、0.727，256 输入为 0.629、0.748，四组全部通过。2048 输入、双线程、输出 8 或 128 的首字分别为 1.233、1.230，解码吞吐为 1.820、1.926，整请求时间为 1.189、0.833。长输入的首字及预填充仍超出 1.10 上限。最后一组 GQA 占预填充算子时间 65.6%。[a368fac 在线组合](https://github.com/aiqubits/quantinfer/actions/runs/52131625024) 另行跟踪。

## 结束标记对齐与质量复验

服务对标读取固定版本 llama-server 预热响应中实际的结束标记偏置列表，逐条检查是否持续生效。对 QuantInfer 各请求传入相同的 `suppress_token_ids`，贪心与采样均先排除这些 ID。拒绝缺失列表、两端列表变化、实际生成被排除 token 的样本。两端仍需逐 ID 相同并满足原吞吐、延迟和稳定性门槛。普通请求省略列表时沿用原行为。单层合成 GGUF 在严格和 VNNI 两种模式下，原首个 token 均为 23，排除后为 80，下一次未排除时恢复原序列。流式、非流式、贪心及 top-k=1 均通过。越界和全词表排除均返回 HTTP 400。真实模型服务对标待复验。

[a368fac 的校准 VNNI 与在线注意力](https://github.com/aiqubits/quantinfer/actions/runs/52131625024) 已通过标准公开质量步骤。对照与候选 PIQA 分别均为 23/32 和归一化 22/32，困惑度 59.642 和 60.210，在线完成行数 0 和 68,320。独立性能作业首台主机缺少所需 ISA，无计时样本，另行重试。

[2fea3f1 扩展 Q4_K](https://github.com/aiqubits/quantinfer/actions/runs/52123376652) 未通过。参考为 176/256、归一化 183/256。严格权重对照 174、180，困惑度 62.366，归一化超出最多损失两题的门槛。整数激活 170、174，困惑度 62.875，两项准确率均未通过。相同权重下整数路径额外损失 4 和 6 题。保留原阈值和显式开关，不以小样本通过代替扩展验收。

## T‑MAC LUT4 的八列查表

AVX2 每次为八个输出通道查同一张 16 项表，在上下两个半表中各自置换并按索引最高位选择。保留原 AVX2 的浮点求和顺序和单列尾部。预打包权重及尺度仍为每 32 项 20 字节。全部 65,536 种编码与位平面字均已核对。多组非方阵另与独立 F64 计算对照，覆盖非整组输出、负尺度和溢出。

`cargo test --release --locked -p quantinfer-backend-tmac --lib lut_eight_probe -- --ignored --nocapture` 在 Xeon 8370C 单核、K=1024、N=2048 上预热后交替五对。下表为同一份交错快照逐列与八列的耗时中位数。另用修改前的连续列快照与旧内核进行独立复测，三组结果逐位相同。跨轮耗时波动，不能外推整模型比例。

| 输入行 | 交错快照逐列 ms | 八列 ms | 旧版连续列复测 ms | 八列复测 ms |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 19.0052 | 0.4246 | 8.0454 | 0.4544 |
| 26 | 287.5649 | 9.1172 | 267.6113 | 9.7039 |
| 128 | 1259.5607 | 43.0488 | 1195.9811 | 46.6243 |

## T‑MAC 权重复用和扩展质量跟进

原生 T‑MAC 加载 GGML Q4_0 输出行时，在旋转位置编码所需的权重行置换之后准备一次位平面和尺度。运行时新增 `LinearWeight::Lut4OutputRows`，原 `quantinfer_backend_tmac::Lut4Weights` 路径继续可用。外部内核默认保持原接口。切换到普通 CPU 时恢复原量化编码和 F32 尺度。单层合成 GGUF 七个投影的驻留负载共 23,040 字节，释放 reader 后重复预填充、解码以及恢复逐次打包的输出均一致。

`cargo test --release --locked -p quantinfer-backend-tmac --lib lut_resident_probe -- --ignored --nocapture` 固定单核，五对中位耗时，K=1024、N=2048。每份驻留快照有效负载 1,310,720 字节。加载期间仍需要单个投影的临时解包空间。

| 行数 | 每次打包 ms 第一轮 / 第二轮 | 驻留 ms 第一轮 / 第二轮 |
| ---: | ---: | ---: |
| 1 | 2.5176 / 2.5522 | 0.3543 / 0.4600 |
| 26 | 11.2769 / 11.3199 | 8.1278 / 8.7876 |
| 128 | 57.3941 / 45.4870 | 41.0797 / 40.2680 |

[2fea3f1 扩展 Q5_K](https://github.com/aiqubits/quantinfer/actions/runs/52123376652) 的严格投影为 169/256、归一化 179/256，整数激活为 171、181，困惑度分别为 59.710 和 59.651。原始正确题数两侧都未达到 174，严格路径归一化未达到 181。该组整数激活没有额外损失，仍须先解决权重对照未达标的问题。

## GGML Q4_K 与 Q5_K 通道校准

`quantinfer-convert --gguf-layout ggml --quantize q4_k --imatrix imatrix.json` 和对应的 `q5_k` 使用每个输入通道的激活均方值拟合 32 项局部参数。检查相邻的 6 位尺度和偏移，根据实际 F16 存储、F32 重建值对完整 256 项比较加权平方误差，只有改善才采用。未校准编码对照变更前的实现，两种格式各 2000 个确定性合成块的编码字段摘要一致。

`affine_k_calibration_preserves_or_improves_every_serialized_block` 覆盖每种格式 96 个块，含静默通道、零权重离群点、整块静默和重复输入通道。每种格式的 32 个稠密随机块上，Q4_K 加权平方误差总和从 0.00069509 降至 0.00051933，Q5_K 从 0.00020128 降至 0.00013268。非方阵 GGUF 回读测试对照逐块量化字段。合成误差无法证明模型准确率提升。

`gh workflow run qwen3-task-quality.yml --ref main -f cohort=extended -f integer_only=q4_k -f k_imatrix=true -f compare_cpu=true` 单独运行每种格式，Q5_K 使用 `integer_only=q5_k`。校准使用 WikiText 验证集。保留独立参考、严格投影、动态激活三方质量检查，通过后对照同一提交的校准文件摘要和 GGUF 摘要，再做五对性能验收。

[c29b655 T‑MAC 双平台](https://github.com/aiqubits/quantinfer/actions/runs/52134062019) 与 [eb8951e 服务回归](https://github.com/aiqubits/quantinfer/actions/runs/52133177928) 通过。[c29b655 Q8_0 整数激活的独立扩展配对和性能对照](https://github.com/aiqubits/quantinfer/actions/runs/52134380257) 已启动。

## 跨查询块复用在线注意力的 KV

对 `--online-attention`，每个线程有至少 32 行完整查询且其可见前缀末端至少为 512 时，每个 KV 头按连续 64 个位置暂存键和值。最多 8 组查询各自维持原有 8×2 因果边界和累加顺序。每线程的主要栈数组由约 20 KiB 增至 197 KiB，包括查询状态 129 KiB、键值 64 KiB 和分数 4 KiB，与上下文长度无关。短输入仍逐组处理，默认的有序路径不变。

Xeon Platinum 8370C，绑单核，64 行查询，比较 9285e23 与分组后的在线内核。按线程 CPU 时间测量，预热后交替运行，两轮中位数以毫秒计。两版每组输出相同。主机负载有波动，数据只覆盖内核。

| 上下文末端 | 对数 / 轮 | 旧版第一轮 | 分组第一轮 | 旧版第二轮 | 分组第二轮 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 9 | 6.114 | 4.655 | 9.595 | 8.175 |
| 1024 | 7 | 14.700 | 11.775 | 18.793 | 15.977 |
| 2048 | 7 | 29.463 | 26.660 | 38.124 | 23.984 |
| 4096 | 5 | 114.105 | 54.872 | 73.426 | 41.429 |
| 8192 | 5 | 180.819 | 95.286 | 228.157 | 113.491 |

[2fea3f1 的 Q6_K 扩展配对](https://github.com/aiqubits/quantinfer/actions/runs/52123376652) 通过。严格路径原始及归一化正确题数为 178/256、181/256，整数激活为 176/256、181/256。8192 个预测位置的困惑度分别为 55.068 和 55.517。原矩阵另外两种格式未通过，性能对照跳过。9285e23 的校准复测分别见 [Q4_K](https://github.com/aiqubits/quantinfer/actions/runs/52135332244) 和 [Q5_K](https://github.com/aiqubits/quantinfer/actions/runs/52135337625)。

双线程 `long_online_prefill_4k_to_32k` 扩至 128 行查询。4K、8K、16K 和 32K 相对有序路径的最大绝对误差均不超过 1.12×10⁻⁶。32K 有序路径的分数缓冲为 4,190,208 字节，在线路径没有堆分数缓冲。逐组和分组在线结果直接比较浮点位，覆盖不足一组、查询尾部、跨块非对齐起点、未来键值为 NaN 的情况。

## 单核 HTTP 校准对照通过

[eb8951e 的五对服务复测](https://github.com/aiqubits/quantinfer/actions/runs/52133172897) 在 AMD EPYC 9V74 上通过。服务固定在核心 0，客户端在核心 2。对照为固定版本的 llama-server，双方使用相同的校准 Q4_0 GGUF（SHA‑256 前缀 `5ab343f758ea`）、F32 KV、8 个输出和同样的 6 个结束标记排除项。严格投影与 VNNI 均通过 32 题质量配对。以下为 VNNI 服务除以 llama-server 的比值。

| 输入 | 并发 | 吞吐 | 首字 p95 | TPOT p95 |
| ---: | ---: | ---: | ---: | ---: |
| 26 | 1 | 2.181 | 0.472 | 0.450 |
| 26 | 4 | 2.172 | 0.464 | 0.449 |
| 256 | 1 | 1.564 | 0.672 | 0.480 |
| 256 | 4 | 1.677 | 0.580 | 0.625 |

四组逐 token 一致，全部满足稳定性、吞吐和延迟门槛。四路并发的每轮合批步数在 26 和 256 输入时分别为 8 和 7。范围限于这台机器的单核短请求。长请求、跨 NUMA 扩展、其他服务框架和严格路径仍需分别验收。

1ab8a05 已启动 [Q6_K 扩展质量与独立对标](https://github.com/aiqubits/quantinfer/actions/runs/52136147749) 及 [分组在线注意力与校准 VNNI 的长上下文对照](https://github.com/aiqubits/quantinfer/actions/runs/52136153711)。

1ab8a05 的标准质量配对通过。PIQA 两侧均为 23/32、归一化 22/32，严格与在线 VNNI 困惑度分别为 59.642 和 60.210。候选统计到 68,320 行在线计算。此计数覆盖所有在线查询，不能单独证明大块复用路径已在长输入上验收。

## 质量门槛按格式隔离

手动选择 `integer_only=all` 和 `compare_cpu=true` 时，保留各格式独立状态和整个工作流的失败状态。只对本次运行相同提交中通过的格式启动五对 CPU 验收。使用 [2fea3f1 的作业清单](https://github.com/aiqubits/quantinfer/actions/runs/52123376652) 回放，结果仅包含 Q6_K 与 Q8_0。缺少参考、重复或不完整的格式清单、跨提交结果一律拒绝。性能作业仍须重验成对报告与重建的 GGUF 摘要。校准 K 的配对还检查验证集 token 摘要。回放和单元测试已通过，线上混合成败分支待复验。

## SwiGLU 小块并行实验撤回

保留逐元素有序实现。`swiglu_matches_elementwise_reference_across_threads_and_tails` 核对借用与原地接口、线程配置、非对齐长度、符号零、次正规数、无穷与 NaN。可用 `cargo test --release --locked -p quantinfer-backend-cpu --features simd --lib swiglu_probe -- --ignored --nocapture --test-threads=1` 记录当前实现相对于标量算式的耗时。

试验曾将每 64 元素的指数和除法拆开，在大输入上使用线程池。26 行波动较大，将并行门槛提高至 262144 元素后，128×3072 双线程的三种双核绑定各测三轮，每轮预热后交替测 51 对。9 轮中 7 轮的中位数变慢。共享主机调度波动大，未实证稳定收益，未将候选加入运行时。

## 在线注意力首轮整模型对照

[a368fac 的八组五对测量](https://github.com/aiqubits/quantinfer/actions/runs/52131625024) 使用 Xeon 6975P-C、同一校准 Q4_0 GGUF（SHA‑256 前缀 `5ab343f758ea`）、VNNI 和在线注意力。八组均稳定且贪心序列一致，七组通过。以下各列均为 QuantInfer 除以同机 llama.cpp。

| 输入 / 线程 / 输出 | 预填充时间 | 首字时间 | 解码吞吐 | 请求时间 |
| --- | ---: | ---: | ---: | ---: |
| 26 / 1 / 8 | 0.747 | 0.747 | 1.601 | 0.660 |
| 26 / 2 / 8 | 0.927 | 0.928 | 1.307 | 0.815 |
| 256 / 1 / 8 | 1.048 | 1.048 | 1.700 | 0.881 |
| 256 / 2 / 8 | 1.252 | 1.252 | 1.357 | 1.056 |
| 2048 / 2 / 8 | 1.058 | 1.058 | 1.790 | 1.008 |
| 2048 / 2 / 128 | 1.068 | 1.068 | 1.868 | 0.710 |
| 4096 / 2 / 8 | 1.004 | 1.004 | 1.988 | 0.973 |
| 8192 / 2 / 8 | 0.858 | 0.858 | 2.203 | 0.844 |

256 双线程的预填充与首字超过 1.10 上限。独立追踪中 Gate/Up、Down、QKV 与输出投影分别为 189.68、120.41、124.08 和 83.00 ms，合计约占预填充的 77%。8192 的主要耗时转为 GQA。[后续跨查询块复测](https://github.com/aiqubits/quantinfer/actions/runs/52136153711) 只在可见长度至少为 512 时启用新内核，未覆盖上述短板。

## Q8_0 KV 的旋转通道平衡

使用固定版本 Qwen3-0.6B 的 BF16 源权重展开至 F32，与 [Transformers 独立参考](https://github.com/aiqubits/quantinfer/actions/runs/52121980791) 做本地双线程诊断。英文输入只量化 K 或 V 时，最大 logits 差分别为 2.739 和 0.144。对 128 维带归一化的 Qwen3 头，按每层 Q、K 归一化权重计算旋转对 RMS，取二者比值的平方根并用中位数归一化，限制到 [1/8, 8]。RoPE 后 K 乘以该系数，Q 除以相同系数，保持未量化点积。仅显式 Q8_0 请求使用。取出的缓存键位于平衡后的坐标系，V 及块格式不变，不新增每个 token 的存储。

| 输入 | 原 Q8_0 最大 logits 差 | 平衡后最大差 | 平衡后最大 KL |
| --- | ---: | ---: | ---: |
| 英文 | 2.810 | 0.831 | 0.002179 |
| 中文历史 | 1.985 | 0.398 | 0.000011 |
| 思考 | 3.068 | 0.841 | 0.001686 |

短输入 9 个位置的 F32 对独立参考最大差 0.00015。新 Q8_0 对 F32 的 Top‑10 均重合 10 项，最优 token 全部相同。按 32 个 token 分块与整段计算的各步 logits 和最终 28 层解压 K/V 逐位一致。固定协议的 2048 输入、进程资源配对和校准 Q4_0 扩展 PIQA 仍需复测，保持实验选项和原阈值。

## 校准 Q4_0 投影的八行 VNNI

针对 256 双线程预填充的投影占比，把八行输入各自的整数累加穿插执行，每次解包的半字节向量由八行共同使用。保留零点修正、每块的浮点乘法与累加顺序。仅在显式 Q8 激活、AVX‑512 VNNI、总行数为 8 的倍数且至少每线程一块时使用。单行、26 行、严格路径、较窄指令集及 AMX 保留原分派。

在本地 Xeon Platinum 8370C 上将 da94826 的两次四行调用和新八行调用固定在同一核，逐位对照随机面板与激活。每轮预热后交替测量 23 对，每个样本 16 次调用，记录线程 CPU 耗时比的中位数，下表为三次独立重复。同样的四种形状可用 `cargo test --release --locked -p quantinfer-backend-cpu --features simd --lib vnni_tile_probe -- --ignored --nocapture --test-threads=1` 在当前版本中复测。仓库探针使用墙钟和同一二进制，预热后取 15 对，每个样本 8 次。共享主机墙钟波动较大，整模型收益以独立五对为准。

| 输入维度 × 输出维度 | 第一轮 | 第二轮 | 第三轮 |
| --- | ---: | ---: | ---: |
| 1024 × 1024 | 0.789 | 0.830 | 0.884 |
| 1024 × 3072 | 0.855 | 0.865 | 0.816 |
| 2048 × 1024 | 0.901 | 0.863 | 0.786 |
| 3072 × 1024 | 0.858 | 0.836 | 0.911 |

新增 8、16、24 行逐位对照，覆盖不同线程数、单块和多块、单面板和多面板。CPU、SIMD 和运行时共 138 个常规单元测试通过。[da94826 的 Q8_0 缓存专项](https://github.com/aiqubits/quantinfer/actions/runs/52139440718) 与 [扩展公开任务](https://github.com/aiqubits/quantinfer/actions/runs/52139445123) 独立运行。[c29b655 的 W8A8 独立扩展质量复测](https://github.com/aiqubits/quantinfer/actions/runs/52134380257) 通过，正确题数、归一化题数与困惑度复现 2fea3f1 结果，性能待验收。

## 双核与 2048 token 的跨框架服务对标

`quantinfer-server --threads N` 为没有应用推理配置文件的模型设置 CPU 算子线程上限。默认 1，要求正整数。严格路径和指定的 Q8 激活模型都受此设置约束。绑定推理配置文件的模型仍使用其已验证的线程数。线程池受实际 CPU 可用量限制，服务请求并发上限与算子线程数分别配置。

手动运行 `gh workflow run qwen3-task-quality.yml --ref main -f vnni_imatrix=true -f compare_service=true -f service_profile=long`。默认 `short` 使用单核 26 和 256 token，`long` 使用单核 2048 token。`dual` 和 `dual-long` 分别对应双核短输入和双核长输入。四种协议均保留单路、四路并发，8 个输出，一轮预热和五对交替测量。两边均为 F32 KV，每批至多 128 个 token。长输入每个槽位容量 2304，llama-server 总上下文为 9216，QuantInfer KV 上限为 3 GiB。仍要求完整预填充、禁用提示复用、相同结束标记排除项、逐 token 一致和实际的投影及合批计数。

服务端与负载生成器占用同一节点上不同的物理核。双核服务至少需要三个可用物理核，逐批检查 CPU 掩码和 QuantInfer 线程池规模。缺少独立客户端核心、亲和性漂移或双核退回单线程均不能通过。短输入与长输入分别判定，维持原吞吐、首字和逐 token 延迟门槛。

本地 Linux 双核配额，使用固定源权重生成未校准的 GGML Q4_0（SHA‑256 前缀 `0d9f499a861a`）。对 26 token、8 个输出的真实 HTTP 请求，严格与 VNNI 的单核及双核共四组返回同一序列。每组均恰好调用所选投影 1568 次，另一条路径计数为零。双核 VNNI 四路并发返回相同序列，共 8 次合批。服务测试 6 项，基准工具测试 84 项通过。另测双核 2048 token，16 个预填充块和 7 步解码合计 4508 次 VNNI 投影、零次严格投影，流式返回 8 个输出。此时共享主机同时编译代码，首字 282.06 秒，只验证可用性与分派。[校准后的单核长请求对标](https://github.com/aiqubits/quantinfer/actions/runs/52141247653) 与 [连续和分页服务回归](https://github.com/aiqubits/quantinfer/actions/runs/52141243184) 已启动。

[d51821a 的八行投影对照](https://github.com/aiqubits/quantinfer/actions/runs/52140225210) 已启动。[da94826 缓存专项](https://github.com/aiqubits/quantinfer/actions/runs/52139440718) 的全序列、分块、完整 KV 与分配检查通过，独立进程资源检查及扩展 PIQA 待验收。

## 在线注意力分组复测

[1ab8a05 的五对整模型复测](https://github.com/aiqubits/quantinfer/actions/runs/52136153711) 在 Xeon 6975P-C 上完成。标准配对的严格与 VNNI 路径均为 23/32，按 token 归一化均为 22/32。八组均稳定且所有输出 token 与同机 llama.cpp 一致，七组通过。各项比值仍为 QuantInfer 除以 llama.cpp。

| 输入 / 线程 / 输出 | 预填充时间 | 首字时间 | 解码吞吐 | 请求时间 |
| --- | ---: | ---: | ---: | ---: |
| 26 / 1 / 8 | 0.752 | 0.753 | 1.612 | 0.659 |
| 26 / 2 / 8 | 0.937 | 0.937 | 1.285 | 0.823 |
| 256 / 1 / 8 | 1.054 | 1.054 | 1.649 | 0.892 |
| 256 / 2 / 8 | 1.252 | 1.252 | 1.308 | 1.065 |
| 2048 / 2 / 8 | 0.889 | 0.889 | 1.818 | 0.852 |
| 2048 / 2 / 128 | 0.892 | 0.892 | 1.914 | 0.640 |
| 4096 / 2 / 8 | 0.732 | 0.732 | 1.995 | 0.718 |
| 8192 / 2 / 8 | 0.577 | 0.577 | 2.296 | 0.572 |

8192 输入的 GQA 占预填充 58.8%，占解码 82.9%。256 双线程预填充与首字仍超过 1.10 上限。此版本尚未使用八行交错 VNNI。[d51821a 的标准质量检查](https://github.com/aiqubits/quantinfer/actions/runs/52140225210) 已通过，性能独立判定。上述各版本的比值来自不同运行，不能当成跨版本同机配对。

## T‑MAC 原生后端的注意力与输出头

原生 LUT4 保留原有低位投影。其余算子使用检测到的单线程 CPU 配置，复用连续、分页和紧凑 KV 的注意力、融合归一化与旋转、原地 SwiGLU 及共享词表输出头。启用 CPU SIMD 且权重逐位满足条件时使用 BF16 面板。自定义内核的构造器仍使用原标量配置。默认构建与启用 CPU SIMD 各通过 8 项测试，包括输出头与注意力对照。双平台工作流增加 SIMD 组合检查。

本地 Xeon 8370C，固定核心 2，`cargo build --release --locked -p quantinfer-cli --features cpu-simd,tmac`。对比 abfc2bc 与本轮，分别运行 `generate --backend t-mac --temperature 0 --ignore-eos --max-new-tokens 8 --max-sequence-length 64 --profile`。输入为上述未校准 GGUF 和固定的 26 token 短输入。各预热一次，再以旧新、新旧、旧新的顺序启动独立进程，文件位于内存文件系统。记录三对中位数。所有运行的输出 token 与 KV 有效字节数一致。该诊断未覆盖长上下文、磁盘冷读和公开任务准确率。

| 指标 | 旧版 | 本轮 |
| --- | ---: | ---: |
| 加载 ms | 8577.908 | 6238.365 |
| 首字 ms | 2656.184 | 2181.704 |
| 解码 token/s（profile） | 3.392 | 6.710 |
| 加载后 RSS KiB | 1511400 | 600152 |
| 峰值 RSS KiB | 3314872 | 2403776 |
| 预填充工作区字节 | 104 | 832 |

共享输出头避免了 622329856 字节的独立 F32 权重，注意力预填充工作区增加 728 字节。本轮解码吞吐在 4.069～7.857 token/s 之间，时间波动超过稳定性要求，不能据此承诺固定加速比。

## 动态 Q8 与 K 系列的批量激活量化

整数投影在每次调用时按已选择的 ISA 分派，并按块数一次分配结果。AVX‑512F 对 32、256 元素块用清除符号位的整数最大值同时检测非有限数。除法后加同符号的 0.5，使用向零舍入再截断，保留恰好半整数向外舍入以及邻近浮点数的结果。缩放小于最小正规数时走原有标量钳位和下溢检查。保留 AVX2、严格浮点和原生 QIF 路径。

[da94826 的 Q8_0 KV 专项](https://github.com/aiqubits/quantinfer/actions/runs/52139440718) 的两项检查均通过。四组最大 logits 差为 0.8314、0.3982、0.8410、0.2403，Top‑10 最少重合 9 项，所有位置最优 token 一致。Q8_0 对 F32 的独立进程配对比值为首字 0.9884、解码吞吐 1.1553、峰值 RSS 0.8388、驻留 RSS 0.8322。校准 Q4_0 下的扩展任务另行验收。此前 [T‑MAC 双平台检查](https://github.com/aiqubits/quantinfer/actions/runs/52141691301) 也通过。


本机 Xeon 8370C 固定核心 2，各轮预热后交替 15 对，记录批量对逐块量化的墙钟比值中位数。可运行 `cargo test --release --locked -p quantinfer-backend-cpu-simd --lib activation_quantize_probe -- --ignored --nocapture --test-threads=1`。量化字节、缩放位、分组和与零点修正对照通过。CPU、SIMD 与运行时共 139 项通过。共享主机波动明显，以下数据只反映输入量化开销。

| 块大小 | 元素数 | 第一轮 | 第二轮 | 第三轮 |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 1024 | 0.200 | 0.318 | 0.388 |
| 32 | 26624 | 0.511 | 0.260 | 0.375 |
| 32 | 131072 | 0.647 | 0.363 | 0.170 |
| 32 | 393216 | 0.418 | 0.384 | 0.422 |
| 256 | 1024 | 0.458 | 0.506 | 0.522 |
| 256 | 26624 | 0.444 | 0.445 | 0.457 |
| 256 | 131072 | 0.389 | 0.533 | 0.457 |
| 256 | 393216 | 0.637 | 0.545 | 0.652 |

## 校准 Q4_0 的八组正式对照通过

[d51821a 五对测试](https://github.com/aiqubits/quantinfer/actions/runs/52140225210) 的同提交校准质量及整模型性能均通过。Xeon 6975P‑C，采用 8 行交错 VNNI 与在线注意力，F32 KV。每组均稳定，输出逐 token 相同，报告 `accepted=true`。以下为 QuantInfer 除以同机同 GGUF 的 llama.cpp。

| 输入 / 线程 / 输出 | 预填充时间 | 首字时间 | 解码吞吐 | 请求时间 |
| --- | ---: | ---: | ---: | ---: |
| 26 / 1 / 8 | 0.750 | 0.751 | 1.610 | 0.659 |
| 26 / 2 / 8 | 0.922 | 0.923 | 1.269 | 0.829 |
| 256 / 1 / 8 | 0.790 | 0.790 | 1.746 | 0.713 |
| 256 / 2 / 8 | 0.982 | 0.982 | 1.362 | 0.890 |
| 2048 / 2 / 8 | 0.743 | 0.743 | 1.771 | 0.725 |
| 2048 / 2 / 128 | 0.742 | 0.742 | 1.872 | 0.604 |
| 4096 / 2 / 8 | 0.631 | 0.631 | 2.029 | 0.623 |
| 8192 / 2 / 8 | 0.523 | 0.523 | 2.173 | 0.521 |

8192 输入时 GQA 分别占预填充、解码算子耗时的 65.1% 和 83.5%。此结果限于该可选组合、机器和版本。严格浮点激活、其他格式以及后续修改需单独验收。同机相对 llama.cpp 的时间比不能用于计算跨版本改善百分比。

## GGML Q8_0 的 W8A8 分组投影与验收跟进

仅对显式整数激活、支持 AVX‑512 VNNI、整 16 列的 GGML Q8_0 启用。先还原 Q/K 置换，再按 16 列交错缓存，同一输入块的 32 个有符号字节平移 128。点积扣除 128 倍激活和，保留每块尺度相乘及块间累加顺序。支持解码按列并行、预填充按行并行、同格式 QKV 或 Gate/Up 共享输入量化。驻留权重与原输出行字节数一致。原生 QIF、严格路径和 AVX2 保留原布局。阶段实测由 `ggml_q8_prefill` 与 `ggml_q8_decode` 给出。

- [c29b655 旧 W8A8 整模型](https://github.com/aiqubits/quantinfer/actions/runs/52134380257) 在 EPYC 7763 上经扩展质量检查后与 llama.cpp 五对比较。六组输出逐 token 一致。双线程 26 输入波动超限，解码吞吐比 0.905，未达 0.95。256 输入双线程首字比 2.444。2048 输入、8 和 128 输出的首字比分别为 2.727 和 2.673。该 CPU 缺少 AVX‑512 VNNI。
- [da94826 Q8_0 KV 扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52139445123) 未通过。独立 F32 参考 PIQA 为 176/256，校准 Q4_0 配 F32 KV、Q8_0 KV 分别为 174、173，后者低于 174 下限。按长度归一分别为 183、184。8192 个位置的困惑度为 61.8636、61.8854。保留实验警告、F32 默认值和原门槛。
- [abfc2bc 持续服务](https://github.com/aiqubits/quantinfer/actions/runs/52141243184) 通过。连续与分页各完成 164、166 个流。同一服务的 82 轮配对中，分页对连续的吞吐比为 1.0072，首字 p95 比 0.9859，逐 token 延迟 p95 比 0.9690。512 token 的旧流跨失败和成功重载逐位一致。
- [1024aa7 校准 Q4_0](https://github.com/aiqubits/quantinfer/actions/runs/52142949922) 通过标准质量，VNNI 与在线注意力的 PIQA 为 23/32，按长度归一为 22/32，困惑度比 1.1501。性能作业前两次因机器缺少指令集未能采样。
- [9285e23 校准 Q4_K 扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52135332244) 未通过。严格激活与动态激活 PIQA 分别为 173、170，均低于 174/256 下限，按长度归一为 183、181。困惑度为 58.0874、58.1741，对独立参考比值为 1.0583、1.0599。

## 四行整数投影和直接读取 W8A8

AVX2 逐个输出列复用同一权重块，Q4_K、Q5_K 共享 6 位局部尺度、偏移与位平面解包，Q6_K 复用有符号编码，Q8_0 并行归约四行的整数和。四行块不足以覆盖工作线程时使用原来的列并行，剩余的一到三行单独计算。每个输出保持原先的块间浮点累加顺序。W8A8 在 VNNI 机器优先使用 16 列分块。两类优化都只用于显式动态激活。

通过 171 项发布构建单元测试、85 项基准脚本测试和 Clippy。四种格式覆盖单行至 27 行、37 输出列、1～3 请求线程、全零与正负极值输入，逐位对照单行解码。VNNI 分组投影另覆盖负缩放、−128 字节、Q/K 置换、非有限激活、混合输出宽度及回退。

本机 Xeon 8370C，发布构建，在核心 2 上运行 `integer_tile_probe`。每轮测 31 对，四行、1024 输出，表中为四行共用权重解包与四次单行点积的中位耗时比，不计输入量化。

| 格式 | 输入宽度 | 第一轮 | 第二轮 | 第三轮 |
| --- | ---: | ---: | ---: | ---: |
| Q4_K | 1024 | 0.6921 | 0.7856 | 0.5547 |
| Q5_K | 1024 | 0.5097 | 0.5412 | 0.5969 |
| Q6_K | 1024 | 0.3704 | 0.4717 | 0.4503 |
| Q8_0 | 1024 | 0.3281 | 0.5094 | 0.6801 |
| Q4_K | 3072 | 0.6670 | 0.6733 | 0.6035 |
| Q5_K | 3072 | 0.6279 | 0.6312 | 0.5938 |
| Q6_K | 3072 | 0.4538 | 0.4517 | 0.3879 |
| Q8_0 | 3072 | 0.5592 | 0.4859 | 0.4701 |

同机 CPU 1、2 上运行 `w8_panel_probe`。每轮测七对，输入与输出宽度均为 1024，包含相同的输入量化。表中为 VNNI 分块与更新后 AVX2 输出行投影的中位耗时比。共享主机的双线程调度波动较大。

| 线程 | 输入行数 | 第一轮 | 第二轮 | 第三轮 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1 | 0.4286 | 0.5216 | 0.4269 |
| 1 | 26 | 0.2275 | 0.1242 | 0.8479 |
| 1 | 128 | 0.3174 | 0.3079 | 0.3252 |
| 2 | 1 | 0.6735 | 0.2585 | 0.4215 |
| 2 | 26 | 0.1796 | 0.3480 | 0.5120 |
| 2 | 128 | 0.4753 | 0.3107 | 0.7795 |

整模型诊断使用同一 Qwen3‑0.6B GGML Q8_0（SHA‑256 前缀 `efef1e1ba1a6`，196 个量化投影）、固定 CPU 2、单线程、F32 KV、26 输入与 8 个贪心输出。启用 `--integer-activations`，预热后交替三对独立进程。本轮相对 4fe6792 包含激活批量量化与投影分块。八个输出 token 各次相同，KV 有效字节均为 7798784，分块预填充 196 次、解码 1568 次。初版解码成完整矩阵再转存，加载后 RSS 中位数从 803372 升至 871496 KiB，已改为直接读取 34 字节 GGML 块并在读取时处理旋转行映射。下表使用直接读取版本，受共享 CPU 争用影响，仅用于诊断。

| 中位数 | 4fe6792 | 直接读取 | 比值 |
| --- | ---: | ---: | ---: |
| 加载 ms | 5219.501 | 5498.731 | 1.0535 |
| 首字 ms | 1468.452 | 377.453 | 0.2570 |
| 解码 token/s | 7.025 | 9.71 | 1.3822 |
| 加载后 RSS KiB | 803456 | 803360 | 0.9999 |
| 峰值 RSS KiB | 2618752 | 2618492 | 0.9999 |

## 校准 Q4_K、Q5_K 的局部搜索和全块尺度修正

[9285e23 的校准 Q5_K 扩展检查](https://github.com/aiqubits/quantinfer/actions/runs/52135337625) 未通过。严格激活与动态激活的 PIQA 分别为 173、171，按长度归一为 180、179，低于 174 和 181 两项下限。困惑度为 55.5094、55.7987，对独立参考比为 1.0113、1.0166。前述校准 Q4_K 也未通过。

仅调整带重要性矩阵的离线编码。原来各组局部尺度与偏移只搜索相邻 1 个整数，本轮从中心向两侧搜索 4 个，累积非负误差超过当前最优值时提前结束。保留较优的既有编码，固定整数码和 6 位局部参数后，对全块尺度、偏移尺度解加权最小二乘。最多更新三次，每次先舍入至实际 F16 存储精度，再重选编码，只有实际 F32 重建误差下降才接受。静默通道、奇异解、全正值和不可表示的候选均有回退。未指定重要性矩阵时保留原有编码和 GGUF 布局。

运行 `cargo test --release --locked -p quantinfer-quant --lib -- --nocapture`。32 个确定性稠密块的加权平方误差总和如下。单测还逐块检查 64 个含静默通道、异常值或全静默的块。两种格式各增加 128 个随机块检验全块拟合，覆盖正、负、混合符号和单通道极值权重。

| 格式 | 原生 | 旧校准 | 本轮校准 |
| --- | ---: | ---: | ---: |
| Q4_K | 0.00069509 | 0.00051933 | 0.00048204 |
| Q5_K | 0.00020128 | 0.00013268 | 0.00011693 |

另外按 Qwen3‑0.6B 的 196 个 BF16 投影矩阵各自的物理输出行展开，均匀抽取 12 个 256 项块，使用单位通道权重比较 512c966 与本轮。下表为 2352 个块的重建平方误差总和。单核离线编码计时含误差回读，单轮共享主机计时仅作量级参考。此试验不包含激活数据或模型推理，公开任务需再次验收。

| 格式 | 旧误差 | 新误差 | 改善块数 | 变差块数 | 旧耗时 ms | 新耗时 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K | 2.460148 | 2.391016 | 2342 | 0 | 698 | 1093 |
| Q5_K | 0.603211 | 0.574824 | 2349 | 0 | 302 | 871 |

[1ab8a05 Q6_K 扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52136147749) 通过。严格与动态激活的 PIQA 为 178、176，按长度归一均为 181。困惑度分别为 55.0685、55.5166，相对独立参考为 1.0033、1.0114。该提交的整模型性能另行判定。

[512c966 的 W8A8 扩展配对](https://github.com/aiqubits/quantinfer/actions/runs/52145988754) 和[四种整数激活的标准检查](https://github.com/aiqubits/quantinfer/actions/runs/52145995692) 已启动，按对应提交判定。

## 批量激活量化后的正式 Q4_0 对标

[1024aa7 在第三次分配的机器上测完](https://github.com/aiqubits/quantinfer/actions/runs/52142949922)。Xeon 6975P‑C，校准 Q4_0、VNNI 与在线注意力，六组各五对，全部稳定、输出逐 token 一致，`accepted=true`。2048 输入、8 输出首字中位数为 5528.84 ms。下表为 QuantInfer 除以同机同 GGUF 的 llama.cpp。该次范围截止 2048，不含 4096 和 8192。

| 输入 / 线程 / 输出 | 预填充时间 | 首字时间 | 解码吞吐 | 请求时间 |
| --- | ---: | ---: | ---: | ---: |
| 26 / 1 / 8 | 0.729 | 0.730 | 1.576 | 0.661 |
| 26 / 2 / 8 | 0.885 | 0.886 | 1.307 | 0.803 |
| 256 / 1 / 8 | 0.752 | 0.752 | 1.615 | 0.703 |
| 256 / 2 / 8 | 0.920 | 0.920 | 1.308 | 0.859 |
| 2048 / 2 / 8 | 0.705 | 0.705 | 1.772 | 0.690 |
| 2048 / 2 / 128 | 0.709 | 0.709 | 1.905 | 0.586 |

## Q8_0 KV 块间正交变换与服务进度

[da94826 的独立进程和数值对照](https://github.com/aiqubits/quantinfer/actions/runs/52139440718) 通过。[同版本扩展任务](https://github.com/aiqubits/quantinfer/actions/runs/52139445123) 中，PIQA 正确 173/256，低于参考 176 减两题的下限。按长度归一化正确 184 题，F32 KV 配对为 183 题。困惑度为 61.8854 和 61.8636。

本轮仅对已经应用旋转通道平衡的显式 Q8_0 缓存，将每个头的四个 32 元素块按对应通道做归一化四阶 Hadamard 变换。查询和键使用同一正交变换，将峰值分摊至四个块的量化尺度。值、存储格式、F16 和默认 F32 路径保持原样。单测覆盖 128 个基向量的往返、所有查询头与键头组合的点积、残缺输入拒绝和混合缓存隔离。

本地读取 Qwen3‑0.6B 原始 BF16 权重展开到 F32，与独立参考的 9 个强制解码位置对照。英文、中文历史和思考模式最大 logits 绝对误差从 0.83137、0.39822、0.84100 降至 0.40682、0.39606、0.50792。最大 KL 从 0.002179 降至 0.000385，所有位置贪心和前十集合均一致。32 token 分块与整段运行的 logits 和 28 层完整 KV 逐位相同。长上下文、内存配对与完整公开任务须重新验收，保留实验警告。

[abfc2bc 的 2048 token 单核 HTTP 对照](https://github.com/aiqubits/quantinfer/actions/runs/52141247653) 在 EPYC 9V45 上完成。校准 Q4_0、VNNI、顺序注意力，输出完全一致。单路、四路的吞吐比为 0.606、0.663，首字 p95 比为 1.750、1.501，逐 token p95 比为 0.528、2.341。四路各轮有七步合批，两组均未通过。同期[连续与分页的内部检查](https://github.com/aiqubits/quantinfer/actions/runs/52141243184) 通过。

[6f526a9 的 Q4_K](https://github.com/aiqubits/quantinfer/actions/runs/52146811616) 和 [Q5_K](https://github.com/aiqubits/quantinfer/actions/runs/52146821333) 各自使用校准和扩展质量配对，性能对照依赖对应质量检查。

## AMX 原生执行证据

既有 Linux x86‑64 CI 现在显示原生 tile 逐位对照或安全回退，并报告单线程与线程池各自实际完成的投影面板数。17 行必须回退，32 行的两块投影必须全做或全部回退，未提供 VNNI 时明确标记跳过。缺少测试输出时 CI 步骤失败。Xeon 8370C 本地执行该步骤得到 tile 安全回退，双线程池生效，单线程、线程池各 0 个 AMX 面板。原生执行、线程权限及多节点性能仍待实机验收。

## 四种整数激活的标准任务复测

[512c966 的四组标准质量配对](https://github.com/aiqubits/quantinfer/actions/runs/52145995692) 均通过。每格分别为同一权重的严格激活与整数激活。32 题 PIQA、1024 个预测位置，指令集取自运行报告。该次 Q8_0 仅覆盖 AVX2，不能据此验收新加的 VNNI 面板。

| 格式 | ISA | PIQA | 长度归一化 | 相对参考的困惑度 |
| --- | --- | ---: | ---: | ---: |
| Q4_K | AVX2 | 24 / 23 | 23 / 21 | 1.1964 / 1.2095 |
| Q5_K | AVX‑512 | 23 / 23 | 22 / 23 | 1.1184 / 1.1169 |
| Q6_K | AVX‑512 | 22 / 22 | 22 / 22 | 1.0042 / 1.0176 |
| Q8_0 | AVX2 | 22 / 22 | 22 / 22 | 0.9969 / 0.9932 |

[75a10c6 的 Q8_0 KV 数值和资源](https://github.com/aiqubits/quantinfer/actions/runs/52147745182) 与[扩展公开任务](https://github.com/aiqubits/quantinfer/actions/runs/52147750667) 分开验收。

## 服务端在线注意力

为 2048 token 的单核 HTTP 差距引入显式 `--online-attention NAME`，绑定同名的固定 Q4_0 × Q8 模型。要求 AVX‑512F、16/8/128 头型和连续 F32 KV。每个请求的完整八行块使用在线 softmax，尾行和解码保持顺序注意力。默认不启用。对标驱动使用已通过配对验收的同一源码和 GGUF 对应的注意力模式。每次预热和实测均核对 `quantinfer_online_gqa_rows_total` 增量，四个 2048 输入应完成 229376 行，顺序模式必须为零。分页和连续缓存内部对照也要求该计数为零。

本地使用固定源权重转换的未校准 GGML Q4_0（SHA‑256 前缀 `0d9f499a861a`）进行 HTTP 功能核查，8 个输出。双线程下 26 和 256 输入的两种注意力分别返回相同的完整 token 序列，VNNI 投影分别为 1568 和 1764 次，严格投影均为零。在线行数从零变为 672 和 7168。单线程 26 token 也完成 672 行，输出与双线程一致。四个 26 token 并发请求完成 8 次合批、2688 行在线注意力，32 个输出均与单路一致。本地未做五对稳定性验收，跨框架性能仍待校准模型复测。服务端 7 项测试、基准工具 86 项测试、Qwen3 一致性工具 18 项测试通过，另验证无 SIMD 构建和 SIMD Clippy。

## 严格 Q4_0 的寄存器归约和跨框架计数

检查 968f70f 的发布构建发现，严格面板在每个块的四个部分分别调用数组映射闭包，传递八个已解包的权重向量。改用显式行循环，保留 16、8、4、2、1 的归约树和逐块缩放累加。AVX2 仍按原有尾数偏移法解包，AVX‑512F 用 VPERMPS 从 −8 到 7 的常量表中按每个索引的低四位取数。单独替换解包在部分尺寸反而变慢。消除闭包调用后再比较 AVX‑512F 解包，两种方法各做 25 对，查表在 16 组的配对中位耗时比为 0.724～0.969。原生 QIF、VNNI 和紧凑 KV 不变。

Xeon 8370C 核心 2，Rust 1.99.1 优化构建，`PanelKernel::apply` 与 968f70f 同进程交替调用。每次输入、权重相同，逐元素核对结果位模式，每轮预热一对后做 23 对，每对以线程 CPU 时间计算新旧之比。表中为三轮配对中位数再取中位数。各行四个数字分别对应 1、2、3、4 行激活。合成试验含不同符号的缩放，未计入模型加载和调度。共享 CPU 上该结果仅用于筛选内核。

| 输入宽度 × 输出列 | AVX2 | AVX‑512F |
| --- | --- | --- |
| 1024 × 1024 | 0.809 / 0.773 / 0.600 / 0.651 | 0.293 / 0.267 / 0.261 / 0.311 |
| 1024 × 3072 | 0.802 / 0.795 / 0.692 / 0.736 | 0.333 / 0.301 / 0.388 / 0.323 |
| 2048 × 1024 | 0.772 / 0.723 / 0.683 / 0.620 | 0.325 / 0.311 / 0.303 / 0.352 |
| 3072 × 1024 | 0.801 / 0.723 / 0.737 / 0.658 | 0.364 / 0.328 / 0.355 / 0.299 |

对标工具按每个预填充块和每个带分析的解码步分别核实 28 层的全部 196 次投影，拒绝部分回退、错误 ISA、面板宽度或混合格式。预填充按 128 token 向上取整，CLI 分析模式还处理最后一个输出。对 [严格 Q4_0](https://github.com/aiqubits/quantinfer/actions/runs/52121271893)、[VNNI 加在线注意力](https://github.com/aiqubits/quantinfer/actions/runs/52142949922) 和 [Q8_0 整数投影](https://github.com/aiqubits/quantinfer/actions/runs/52134380257) 各回放 36 个独立进程的计数，均符合。历史速度结论不变。本轮同文件严格路径的复测结果见下文。

## 浮点投影的多行权重复用

在 f323129 基础上，F32、F16、BF16 的连续权重按 64 个输入通道分块。每线程至少有 16 行时，同一段权重可在 16 或 32 行之间复用，AVX‑512F 每次累加 8 行 × 32 列，AVX2 每次累加 4 行 × 16 列。各输出保持原 F32 乘加顺序。短任务仍以 4 行分配，尾部按实际行数处理。

在上述 Xeon 上绑单核，16 和 32 行各测 1024×1024、1024×3072、2048×1024、3072×1024 四种输入宽度和输出列组合。每组预热后交替 15 对，重复七轮，表中为每轮线程 CPU 时间比中位数再取中位数，列出八种形状的最小和最大值。48 组输出逐位相同，个别轮次有反向波动。发布构建的独立测试程序中，六个 1～4 行入口去除地址后指令序列均与原版一致。

| ISA | F32 | F16 | BF16 |
| --- | --- | --- | --- |
| AVX2 | 0.532～0.772 | 0.727～0.922 | 0.702～0.948 |
| AVX‑512F | 0.479～0.649 | 0.478～0.783 | 0.537～0.859 |

F32 同文件对标检查每个预填充块的 196 次浮点投影和单行解码的零分块计数。历史 24 份独立进程报告和 6 份追踪均符合。F32 整模型待复测。

## Q8_0 缓存与分页服务复测

- 75a10c6 [块间正交变换验收](https://github.com/aiqubits/quantinfer/actions/runs/52147745182)通过。英文、中文历史、思考和 2048 token 长输入的逐步首选均与 F32 相同，最低 Top‑10 交集依次为 10、10、10、9，最大 KL 为 0.000386 以内。独立进程的首字、解码吞吐、峰值和常驻 RSS 比分别为 0.942、1.197、0.839、0.832。[扩展质量配对](https://github.com/aiqubits/quantinfer/actions/runs/52147750667)通过。F32 KV 与 Q8_0 KV 两侧 PIQA 均为 174/256，按 token 归一化后均为 183/256。困惑度为 61.864 和 61.917，比值 1.00086。
- 968f70f [服务压测](https://github.com/aiqubits/quantinfer/actions/runs/52148490695)连续与 32 token 分页各压测 300 秒，共完成 536 和 532 个请求。133 组配对的分页吞吐比为 0.9895，首字和逐 token 延迟 p95 比为 1.0089、0.9809。内存预算和 RSS 均通过，分页路径覆盖 513828 个查询行。两侧均未使用在线注意力，跨框架长输入另测。

## 严格 Q4_0 对标复测

[f323129 与同文件 llama.cpp](https://github.com/aiqubits/quantinfer/actions/runs/52149879287) 在 Xeon 6975P-C 上完成六组五对，均满足稳定性要求，所有输出 token 一致，严格投影计数完整。预填充和首字均未达标。26 token 单核、双核首字耗时比分别为 1.485、1.624，256 token 为 2.657、2.736，2048 token 双核生成 8 和 128 项为 2.585、2.583。六组解码吞吐比为 1.101～1.743，首组以外的请求总耗时也未达标。长输入生成 128 项的预填充追踪中，GQA 占 47.5%，七项投影合计 48.3%。严格路径继续保留原运算顺序，动态 Q8 的结果单独记录。

## 严格 GGML 同机增量验收

原生 QIF 的专项保留原规则。新增的手动 `ggml` 选项固定对照 968f70f，同一转换器、同一 GGUF、相同绑核与线程。26 和 256 token 各测单、双线程，2048 token 测双线程。每侧先预热一次，再交替测三对，保留全部耗时、内存、波动、steal 与生成 token 门槛。另要求 2048 token 首字中位数不超过基线的 85%。在双线程三个长度上单独回放，比较全部返回 logits 与每层完整 K/V 的摘要。

每个进程须在全部 28 层运行严格 16 列投影，拒绝动态 Q8 或原生 QIF 路径混入。本机以固定 Qwen3‑0.6B 转出的 GGUF（SHA‑256 为 `0d9f499a861ae18c04306cf71e504b17444120a6718673f32b19510c3d8dc551`）检查既有 CLI 报告，26 token 单、双线程均为预填充 196 次、解码 1568 次，两侧生成相同八个 token。这仅验证测量协议。对照和候选完整五组数据待回传。[5cf6feb 的 F32 五对对标](https://github.com/aiqubits/quantinfer/actions/runs/52152163452)另行验收。

## 输入与残差的有序 RMSNorm

对宽度至少为 128 且为 8 的倍数的输入，AVX2 一次按八行转置求平方和。每行的通道顺序、除法、开方、求倒数与乘法顺序不变。残差复用原投影的存储，未成组的行与单行解码保留标量归约。与归一化 RoPE 共用相同的有序求逆逻辑。

本机 Xeon 8370C 上固定单核，使用独立发布构建测试 8、26、128 行与 128、512、1024、2048、3072、4096 列的 18 种组合。每种输入与融合残差分别预热再交替测 25 对，取五轮配对线程 CPU 时间比的中位数。普通 RMSNorm 为 0.192～0.361，带残差为 0.302～0.576。1024 列对应的三组比值分别为 0.219、0.276、0.232 和 0.348、0.425、0.469。36 组输出与残差逐位一致。仅为内核数据，完整模型仍需验证。

- [严格 GGML 同机配对](https://github.com/aiqubits/quantinfer/actions/runs/52152281373)绑定 97414ba，不包括本轮 RMSNorm。
- 512c966 的 [W8A8 扩展配对](https://github.com/aiqubits/quantinfer/actions/runs/52145988754)在 AVX2 上通过质量阶段。严格与整数 PIQA 为 176、175，按长度归一为 183、181，8192 个预测的困惑度分别为 54.749、54.611。性能对照单列。
- [f323129 的 x86 SIMD 作业](https://github.com/aiqubits/quantinfer/actions/runs/52149876295/job/161258170543)确认双线程池实际启动，AMX 不可用，单线程及线程池均为 0 个原生面板。

## 多 NUMA 内存带宽采集与长输入实验

服务压测的 `--numa-nodes` 可搭配显式 `--numa-imc-bandwidth`。在独立的 Intel Linux x86‑64 插槽上，通过 sysfs 对应实际 PMU、CPU 和插槽，检查事件编码与 64 字节 CAS 单位。每个副本只在同步后的负载区间采样，记录各控制器读写次数、运行时间和插槽级 GB/s。流量包含同一插槽上的其他进程以及远程访问。跨插槽重复归属、缺少权限、计数器复用、采样时间偏差超过 1% 均拒绝出具带宽结果。

本机 21 个 Python 一致性测试通过，含多控制器的合成计数、错误和回收路径。当前仅有节点 0，无 IMC 设备，预检按预期拒绝双节点与带宽测量。实机数据仍待采集。

严格 GQA 曾试验提前 16 个位置读取 K 和 V。绑单核、64 行查询、每轮 11 对、三轮的 2048 位置耗时比分别为 1.101、0.800、0.952，输出逐位一致。16 行查询测至 32K 也出现回退，4K 三轮均慢于原路径。此实验未启用。

[11f0ba9 的工作负载矩阵](https://github.com/aiqubits/quantinfer/actions/runs/52153005067)的各分组独立判定。[内存审计](https://github.com/aiqubits/quantinfer/actions/runs/52153011621)验证了有序八行 RMSNorm。原生 F32 QIF、F32 KV、AVX‑512 单线程的八个新建及复用记录均通过。2048 token 按 32 分块，两次非权重堆分配峰值为 471907488 和 472203488 字节，计划上限 474981632 字节。最高使用率 99.42%，后续扩大暂存区须重新核算。

## 严格 GGML 首字增量和在线 HTTP 长输入验收通过

[97414ba 与 968f70f 的同机配对](https://github.com/aiqubits/quantinfer/actions/runs/52152281373)使用 AMD EPYC 9V45 的 CPU 0 和 2、AVX‑512、相同 GGUF。已从全部 40 个预热或计时进程的原始文件重新运行验收器，结果与云端摘要完全一致，三组双线程回放的 logits 和 28 层 K/V 摘要逐位相同。下表首字为三次计时的中位数，解码吞吐和峰值 RSS 为候选除以对照。

| 输入 / 线程 | 对照首字 ms | 候选首字 ms | 首字比 | 解码吞吐比 | 峰值 RSS 比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 26 / 1 | 361.640 | 180.427 | 0.499 | 1.423 | 0.9999 |
| 26 / 2 | 208.691 | 110.372 | 0.529 | 1.171 | 1.0001 |
| 256 / 1 | 3556.920 | 1693.894 | 0.476 | 1.279 | 1.0000 |
| 256 / 2 | 1852.651 | 944.237 | 0.510 | 1.112 | 1.0000 |
| 2048 / 2 | 22271.668 | 14562.616 | 0.654 | 1.032 | 1.0000 |

2048 双线程首字下降 34.61%，通过 15% 增量门槛。五组 KV 与工作区分配不变。严格路径跨框架仍有差距，不能根据本次内部提升推算另一台机器的对标成绩。

[968f70f 的校准 VNNI 与在线注意力服务](https://github.com/aiqubits/quantinfer/actions/runs/52148485863)在 Xeon 6975P‑C 上绑定单个服务核心，另一个核心发起请求。两组各五对，2048 token 输入、8 个输出，每批四个请求。用当时的验收器从原始批次复算一致，所有 token 匹配，每批均记录 229376 个在线 GQA 查询行。对同文件 llama.cpp 的吞吐、首字 p95、逐 token p95 比值，单路为 1.932、0.523、0.469，四路并发为 2.099、0.457、0.739。两组均通过。此前记录的顺序注意力失败保持原结论。

[1ada339 的双核长输入 HTTP 与 8K CLI 对标](https://github.com/aiqubits/quantinfer/actions/runs/52153462793)和[32 token 分页服务回归](https://github.com/aiqubits/quantinfer/actions/runs/52153380798)已启动。

## HTTP 合批与投影覆盖

`/metrics` 增加 `quantinfer_batched_sequences_total`，每次合并多个请求时按实际序列数累加。对于 Qwen3-0.6B 对标，单独执行每条请求需按 128 token 向上取整的预填充次数及七个解码步。每批 N 条序列共用一次计算，独立扣除 N−1 次前向，再按每次 28 层、每层 7 次投影核对严格或 VNNI 路径。缺一个投影、少一个完整前向、路径混用、漏报参与序列或将整块预填充误报成合批均不能通过。

[11f0ba9 的三个 K 数值专项](https://github.com/aiqubits/quantinfer/actions/runs/52153005067)已取回并复算。Q4_K 为 12 组标量、AVX2 与 AVX‑512，Q5_K 和 Q6_K 各 8 组标量与 AVX2。均包含 1 和 4 线程、26 和 256 token。各报告的最大 logits 和 K/V 误差均为零。整数激活与公开任务质量分别验证。

## 服务逐次投影核对与跨格式门槛

本地使用同一未校准的 GGML Q4_0 实测 26 token，固定双线程和独立客户端核。严格及显式 VNNI 加在线注意力各测顺序、四路两种负载，每组四个请求。16 条响应均返回相同的八个 token。顺序均为 32 次前向、6272 次投影。四路实测 8 次合批共 31 个参与序列，另一次观察到 9 次合批共 32 个参与序列，两者均为 9 次前向、1764 次投影。每批 VNNI 记录 2688 个在线注意力查询行，严格路径为零。此测试仅验证服务行为和计数。

同文件 CLI 报告分别标明原验收范围 `acceptance_scope` 和全流程 `full_request_accepted`。原先的 `accepted`、退出码和解码吞吐门槛保持不变。全流程另要求每组的首字、预填充和请求总时长均不超过参照的 110%。从三个历史产物的原始样本复算，原验收结果全部一致。1024aa7 的校准 VNNI 和在线注意力六组全流程通过，f323129 严格 Q4_0 六组延迟均未达到目标。

[1ab8a05 Q6_K 的六组五对](https://github.com/aiqubits/quantinfer/actions/runs/52136147749)输出一致，解码吞吐比 1.274～1.710，通过原解码门槛。首字比 2.766～5.993，2048 token 双线程生成 8 和 128 项分别为 4.867、4.919。六组完整请求均有差距。此提交早于四行整数内核，后者需要再测。

## K 整数投影的尺度解包和 VNNI 分派

Q4_K、Q5_K 共享八组尺度与最小值解包，AVX2 一次计算 16 个激活组和的校正量。Q6_K 先计算无符号点积，再在 i32 域扣除 32 倍带尺度的组和。最大相邻积和为 2 × 63 × 127，未触发 i16 饱和。支持 AVX2、AVX‑512F、BW 和 VNNI 且允许 AVX‑512 时，一次处理 64 项并用 VPDPWSSD 累加。严格路径、文件布局和激活量化规则不变。对标时同时检查两阶段的调用计数和实际选定的 K 内核，允许 AVX‑512 主机回退到 AVX2。

以 f169845 的四行及单行内核为对照，8370C 固定一个核心，1024 输出列、1024/2048/3072 输入，预先量化激活。每轮预热后交错测 19 对，每对每侧调用两次，以五轮配对耗时比的中位数汇总。下表列出每个格式六组形状的范围，36 组输出逐位相同。共享主机有离群值，单轮最慢的 VNNI Q6_K 四行配对比为 1.576，五轮中位数为 0.722。整模型仍需单独验收。

| 格式 | AVX2 / 原版 | AVX‑512 VNNI / 原版 |
| --- | ---: | ---: |
| Q4_K | 0.514～0.661 | 0.550～0.706 |
| Q5_K | 0.537～0.697 | 0.514～0.659 |
| Q6_K | 0.777～0.904 | 0.521～0.722 |

## 短输入解码差距和分页服务复测

- [512c966 的 Q8_0](https://github.com/aiqubits/quantinfer/actions/runs/52145988754) 在 EPYC 7763 上通过扩展质量。五对同 GGUF 六组均稳定、输出一致，双线程 26 和 256 token 的解码吞吐比分别为 0.786、0.883，低于 0.95。六组首字比 1.265～2.030。2048 输入、128 输出时 GQA 占预填充算子时间 51.2%。
- [5cf6feb 的 F32](https://github.com/aiqubits/quantinfer/actions/runs/52152163452) 在 Xeon 6975P-C 上六组输出一致且稳定。四组短输入解码吞吐比 0.741～0.932，长输入为 1.070 和 1.124。首字比 2.297～3.548。均未达到全请求要求。
- [1ada339 的连续与 32 token 分页服务](https://github.com/aiqubits/quantinfer/actions/runs/52153380798) 各运行 127 轮、508 个请求，吞吐比 0.9960，首字和逐 token p95 比为 1.0016、1.0028。两侧请求预算均释放完毕，内存检查通过。

## W8A8 的 AVX2 分组和整数质量回传

在显式整数激活模式下，GGML Q8_0 的完整 16 输出通道在 AVX2 上也直接读入分组布局。每 8 列恢复符号，对权重取无符号绝对值，符号转移到不含 −128 的激活，极端相邻积和 2 × 128 × 127 仍在 i16 范围内。每块只读一次两半的权重，QKV 和 Gate/Up 共用激活量化和线程池。尾部不齐、原生 QIF、默认严格路径维持原有行为。预填充、解码分别报告 `avx2_calls` 和 `vnni_calls`。Qwen3-0.6B 全部投影对齐，基准强制检查两个阶段是否都命中相同的分组内核。

8370C 强制 AVX2，比较同版直接输出行与分组。单核内核试验覆盖 1024×1024、1024×3072、2048×1024 和 3072×1024，每种测 1、4 行。输入预量化，每轮预热后交替测 21 对，每侧重复两次。五轮中位耗时比为 0.410～0.690，全部输出逐位相同。`w8_panel_probe` 另覆盖 1、2 线程的 1、26、128 行，包含量化、分配和调度。共享云端计时存在波动，最终按同一 GGUF 整模型对标判断。

[6f526a9 校准 Q4_K](https://github.com/aiqubits/quantinfer/actions/runs/52146811616) 和[同版 Q5_K](https://github.com/aiqubits/quantinfer/actions/runs/52146821333)的扩展测试均未通过。下表每项 PIQA 共 256 题，下限为原始 174、长度归一化 181。Q5_K 两侧分别有一项差一道题。保留原门槛，未将标准小样本视为扩展验收。

| 格式 | 激活 | PIQA | 长度归一化 | 困惑度比 |
| --- | --- | ---: | ---: | ---: |
| Q4_K | F32 | 169 | 178 | 1.0663 |
| Q4_K | 动态 Q8 | 167 | 175 | 1.0682 |
| Q5_K | F32 | 175 | 180 | 1.0117 |
| Q5_K | 动态 Q8 | 173 | 183 | 1.0159 |

[1ada339 的双核长输入服务对标](https://github.com/aiqubits/quantinfer/actions/runs/52153462793)曾在构建后、采样前因没有独立压测核而中止。现在手动工作流在下载和编译对照程序前复用相同的物理核选择函数做检查。双核服务仍要求同一 NUMA 节点上至少三个物理核心。已用两核、三核亲和性分别验证拒绝和通过，触发规则未变。

## F32 单行解码按四行权重连续读取

F32 行主序矩阵在单行、输入维度至少 64 且按 4 对齐、输出至少 512 且按 32 对齐时，每个工作线程连续处理最多 4096 列。每次读四行权重，按 K 顺序分开乘、加，减少中间结果的写回。原有共享输出头、非整形状和多行分派保持不变。CLI 的 `decode_row_gemv_calls` 记录实际完成次数。固定 F32 对照要求每个解码步骤命中 28 × 7 次，预填充仍检查多行内核。

以 2021ffa 的 256 列分段循环为基线，在 8370C 上固定单核运行 AVX2、AVX‑512。输入×输出为 1024×1024、1024×2048、1024×3072、2048×1024、3072×1024。各测完整输出及后半输出，后者模拟每个线程的分区，不计并行开销。每种指令集各十组，五轮轮换顺序，每轮预热后重复读单矩阵 15 次或顺序遍历 96 MiB 权重 9 次。下表为五轮中位耗时比范围。40 组逐位一致，另通过运行时 1、2、3 线程对照和边界回退检查。

| 指令集 | 重复读单矩阵 | 顺序遍历 |
| --- | ---: | ---: |
| AVX2 | 0.477～0.674 | 0.457～0.658 |
| AVX‑512 | 0.489～0.676 | 0.584～0.722 |

[双核长输入服务](https://github.com/aiqubits/quantinfer/actions/runs/52153462793)重试及[双核短输入服务](https://github.com/aiqubits/quantinfer/actions/runs/52154670858)均未获得独立压测核，未形成有效样本。两次对应的标准质量均通过，性能状态仍待验收。

## 贪心选择与有界 Top‑K

将词表按连续的未禁用区间扫描。贪心选择使用 16 个独立最大值，按最小 token ID 打破并列，包括正负零。非有限值检查仍覆盖被禁用项。K 不超过 512 且可用词表至少为 K 的八倍时，保留最多 2K 个候选，满后按分值和 ID 分区，后续只接受严格优于边界的分值。对有限 F32 输入，除以正 F32 温度时采用 F64，分值次序保持不变。保留项逐个按原温度缩放，再按原顺序计算概率、Top‑P 和随机采样。大 K 和无截断保留原有全量候选逻辑。

在 x86_64 上，151936 词、Top‑40 的候选数组容量由 2430976 字节降至 1280 字节。这里仅计算候选数组。对照 742a103 的选择函数，17 种长度、极端温度、重复值、正负零、不同 Top‑K、Top‑P、随机种子与禁用列表共 24480 次，所选 ID 全部相同。单测另对照完整排序，逐位比较每个候选的 F64 值。

8370C 固定单核，151936 个合成分值。各轮预热后交替 15 对，取五轮中位耗时比，含词表检查与候选分配。贪心无禁用为 0.515，禁用 4 项为 0.281，Top‑40 分别为 0.254、0.218。大 K 对照在 0.940～1.072 之间波动，不认定提速。

## 同 GGUF 的跨框架五对复核

按各提交的驱动重新计算每个样本组的中位数、时长波动、token 差异和门槛，结果与归档一致。下表给出全部输入的比值范围及通过的组数。耗时越小越好，解码速率越大越好。Q4_0 验收首字、预填充、解码和请求总耗时，另外四种格式按既有解码门槛计数。32 组贪心输出均与同机 llama.cpp 相同。

| 提交及专项 | 实际指令集 | 首字耗时比 | 解码速率比 | 通过 |
| --- | --- | ---: | ---: | ---: |
| [1ada339 校准 Q4_0 与在线注意力](https://github.com/aiqubits/quantinfer/actions/runs/52153462793/job/161278900913) | AVX‑512 VNNI | 0.419～0.584 | 1.296～2.210 | 8/8 |
| [701b114 校准 Q5_K](https://github.com/aiqubits/quantinfer/actions/runs/52156087207) | AVX‑512 VNNI | 1.702～2.695 | 1.299～2.018 | 6/6 |
| [701b114 Q6_K](https://github.com/aiqubits/quantinfer/actions/runs/52156077797) | AVX2 | 0.843～2.135 | 0.823～1.439 | 3/6 |
| [2021ffa Q8_0](https://github.com/aiqubits/quantinfer/actions/runs/52157065199) | AVX2 | 0.676～1.614 | 1.115～1.529 | 6/6 |
| [742a103 F32](https://github.com/aiqubits/quantinfer/actions/runs/52157585047) | AVX‑512 | 1.657～1.914 | 0.968～1.442 | 6/6 |

1ada339 的双线程 8192 token 首字耗时比为 0.581，解码速率比为 1.625。该运行的双线程 HTTP 子任务缺少独立压测核，未产生样本。其余四种格式均未通过完整请求对标。Q6_K 双线程 26、256 token 解码速率比为 0.823、0.915，2048 输入 8 输出组计时不稳定。2048 输入 128 输出时，GQA 占 Q6_K 和 Q8_0 预填充耗时的 58.9% 和 64.6%。

[校准 Q4_K](https://github.com/aiqubits/quantinfer/actions/runs/52156082637) 标准任务在 AVX2 上严格路径的原始、长度归一化 PIQA 均为 21/32，困惑度比 1.05905，通过。整数路径 21/32 和 20/32，困惑度比 1.06948，长度归一化低于下限 21，未进入性能对标。701b114 的 Q6_K、校准 Q5_K 和 2021ffa 的 Q8_0 两侧标准检查均通过。扩展任务保持独立判定。

a17d677 的[完整工作负载矩阵](https://github.com/aiqubits/quantinfer/actions/runs/52158527047)、模型一致性和校准量化均通过。严格 K 数值检查共 28 组，logits 和 KV 最大误差均为零，生成 token 一致。Q4_K、Q6_K 各有标量与 AVX2 共 8 组，Q5_K 另有 AVX‑512 共 12 组，均含 1、4 线程和两种输入。[服务稳定性](https://github.com/aiqubits/quantinfer/actions/runs/52158009539)通过，连续 KV 共 81 轮、324 次请求，逐轮 RSS 为 676956～709588 KiB，末轮 694776 KiB。[在线注意力](https://github.com/aiqubits/quantinfer/actions/runs/52158003358)标准质量通过，双线程 HTTP 预检只识别出两个物理核。

## GGML K 系列共享输入量化

显式整数激活下，同一格式的 QKV 和 Gate/Up 各量化输入一次，共用一个有界线程池。不同输出宽度共享同一份输入，投影结果按原顺序交给各自的 LoRA。混合格式和不支持分组的后端保持独立投影。每个预填充块或解码步仍有 28 × 7 次 K 投影，输入量化由 196 次降至 112 次。配对驱动分别检查两阶段的投影次数、输入批次数与实际内核。

AVX2 与 AVX‑512 合成输入逐位比较独立投影，覆盖 1～3 线程、1～26 行、不同输出宽度、错误维度、空组和混合类型。另比较部分和全部附带 LoRA 的组，分别使用不同秩和系数矩阵。空组和失败组不记成功次数。

8370C 固定核，AVX‑512 VNNI，输入宽度 1024，Q/K/V 输出宽度 2048/1024/1024。运行 `grouped_k_probe` 五轮，每轮预热后交替九对，取各轮中位耗时比的中位数。双线程 1 行 Q4_K、Q5_K、Q6_K 分别为 0.674、0.679、0.672，26 行为 0.872、0.841、0.846，128 行为 0.922、0.924、0.914。单线程各组为 0.913～1.048，波动较大，不认定提速。以上仅覆盖合成 QKV，不替代整模型对标。

## 校准 K 格式的第二组全块尺度

原有仿射编码中，最大局部尺度通常占满 6 位，附近搜索只能向下移动。Q4_K 和 Q5_K 在指定重要性矩阵时，额外尝试将第一轮拟合后的两个全块尺度乘以 63/59，给局部码预留 4 个位置。按 F16 存储值反推每组新的搜索中心，再搜索尺度 ±2、偏移 ±3，重新拟合全块参数。比较实际 F32 解码的加权平方误差，只有严格下降才替换。全零权重块或新尺度溢出保留原编码。无符号码的舍入保留 0.5 边界以下的特判，并逐个测试每个半整数及其相邻浮点数。

使用固定 Qwen3‑0.6B 的 196 个 BF16 投影矩阵，各取均匀分布的 12 个物理块，按输入通道匹配同版标准任务的 512 token 校准矩阵。矩阵 SHA‑256 为 `26a3c1c8bc2c0670e442b0a6f51ed9fa739dfa3debea41fac894f114e1722d3c`。逐块解包局部尺度后，按原重要性加权计算误差之和。未校准的 2352 个块在两种格式下均与 c4678af 的尺度、偏移和码值逐位一致。

| 格式 | 原误差 | 新误差 | 改善块数 | 变差块数 | 离线编码耗时比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K | 27.428275 | 27.171181 | 1229 | 0 | 1.092 |
| Q5_K | 6.749771 | 6.582740 | 1136 | 0 | 1.168 |

计时为固定单核预热后交替五对的线程 CPU 时间中位比，含误差回读。代价发生于离线校准，推理格式和内核不变。块误差不能代替公开任务，标准和扩展得分需按实际输出的 GGUF 分别核验。

## 本地双线程 HTTP 对照

a17d677 在 8370C 上复用[同一提交的标准质量配对](https://github.com/aiqubits/quantinfer/actions/runs/52158003358)。重建的校准 GGUF SHA‑256 为 `5ab343f758ea9acabb347699b62e489f42d1fa5cdd7537a448a2a6d8eee4a631`，与报告一致。使用同版驱动和服务器、固定的 llama.cpp 版本、F32 KV、VNNI 及在线注意力。服务核 0、1，客户端核 2，整机共享两核配额。每组预热后交替五对，每批四次请求，每次输出八个 token。所有 token 和投影、注意力计数符合预期。下表列出 QuantInfer 相对 llama.cpp 的比值。

| 输入 | 并发 | 吞吐 | 首字 p95 | 逐 token p95 | 两侧 CPU steal 范围 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 26 | 1 | 1.723 | 0.644 | 0.489 | 12.35%～28.95% |
| 26 | 4 | 1.048 | 0.943 | 0.992 | 12.23%～18.36% |
| 256 | 1 | 1.486 | 0.746 | 0.711 | 13.21%～22.69% |
| 256 | 4 | 1.543 | 0.559 | 0.653 | 11.09%～22.64% |

四组均超过 1% 的抢占上限，26 token 串行参考组的批时长也不稳定。保留四组失败，仍需低抢占环境重测。

## AVX2 与 FMA 的分块在线注意力

显式在线预填充扩展至 AVX2 与 FMA。每个向量处理四个查询位置的两个头，每两个完整块处理八行，和 AVX‑512 保持相同尾部。按 64 个键处理一个连续 F32 缓存块，最多八个四行块共享已打包的 KV。每个工作线程的主要栈数组约 130 KiB，大小不随上下文扩展。查询和结果各用 8×8 寄存器转置。将指数的二次幂分解成两个正常浮点因子，最后一步才可能下溢。三角尾部的分数和加权值分别遮罩。其余行和解码保留原有序算法，默认关闭在线模式。

单测覆盖下溢、不可见的非有限 KV、跨 64 键边界、非完整块、两种线程数和零分数工作区。抽样 F32 输入与 AVX‑512 在线内核逐位相同，与有序实现的逐项绝对误差低于 2e-5。8370C 固定单核，强制 AVX2，`avx2_online_probe` 预热后每轮交替五对，取三轮中位耗时比的中位数。

| 起点 | 查询行 | 在线 / 有序 |
| ---: | ---: | ---: |
| 0 | 24 | 0.894 |
| 0 | 128 | 0.707 |
| 384 | 128 | 0.532 |
| 1920 | 128 | 0.520 |
| 8064 | 128 | 0.250 |

这是单层合成对照。标准和扩展质量任务可选将整数 K 或 Q8_0 与在线注意力配对。对照一侧仍用严格浮点激活及有序注意力，候选一侧核对在线实际覆盖行数，性能驱动按质量报告启用同一模式，并检查当前 ISA 的内核名。HTTP 仍要求校准 Q4_0 和 VNNI。

## 多节点测量的物理核隔离

在 Linux 的 `tests/conformance/qwen3_service_soak.py` 上同时提供 `--numa-nodes 0 1 --numa-threads 2`，会在每个节点内按 `thread_siblings_list` 选择两个不同物理核给服务，另留一个物理核给该节点的压测客户端。传给服务的 `--threads` 等于所选服务核数。节点内核数不足、跨节点共享物理核、亲和性越界或加载后的计算线程池大小不符均会失败。客户端和子服务在启动时继承各自的 CPU 集合，退出及异常时恢复调用线程的亲和性。未指定新选项时沿用原有节点绑定。

23 项离线一致性检查通过。8370C 单节点无模型启动实测，服务的四个线程均限制在 CPU 0、1，客户端限于 CPU 2，退出时恢复原集合 0～2。只检查了启动期的绑定。仍需多节点机器加载模型，核验线程池、页面位置、IMC 带宽和延迟。

## 共享输入与在线注意力的标准质量复核

重新下载同提交的两份评分报告，核对版本、权重、清单、执行程序、参考和质量门槛。以下是单线程、AVX‑512、32 题标准集。在线候选分别覆盖 68320 行查询。在线注意力的 AVX2 整模型覆盖需要另验。

| 运行 | 控制组 PIQA 原始 / 归一化 | 候选 PIQA 原始 / 归一化 | 候选困惑度 / 参考 |
| --- | --- | --- | ---: |
| [c4678af Q6_K 分组](https://github.com/aiqubits/quantinfer/actions/runs/52193025570) | 22 / 22 | 22 / 22 | 1.01765 |
| [92dff82 校准 Q4_K](https://github.com/aiqubits/quantinfer/actions/runs/52193530765) | 22 / 22 | 21 / 21 | 1.06566 |
| [ce4d93b 在线 Q8_0](https://github.com/aiqubits/quantinfer/actions/runs/52194504995) | 22 / 22 | 22 / 22 | 0.98975 |
| [ce4d93b 在线 Q6_K](https://github.com/aiqubits/quantinfer/actions/runs/52194509035) | 22 / 22 | 22 / 22 | 1.01811 |

## 最新五对解码与预填充复算

按各组预热后五对原始记录重算首字时间、解码吞吐、整请求时间、输出一致性和稳定性，结果与归档一致。对照为固定的同 GGUF llama.cpp。四次运行的全部 24 组贪心输出都与本机参考一致。不同运行的主机不同，表中比值只在各自运行内部计算。解码门槛与整请求门槛分别判定。

| 提交与任务 | 处理器 | 首字耗时比 | 解码速率比 | 解码通过 |
| --- | --- | --- | --- | ---: |
| [c4678af Q6_K](https://github.com/aiqubits/quantinfer/actions/runs/52193025570) | Xeon 8573C | 1.142～2.132 | 1.210～1.699 | 6/6 |
| [92dff82 校准 Q4_K](https://github.com/aiqubits/quantinfer/actions/runs/52193530765) | EPYC 9V45 | 1.316～2.443 | 1.452～1.965 | 6/6 |
| [ce4d93b 在线 Q6_K](https://github.com/aiqubits/quantinfer/actions/runs/52194509035) | EPYC 9V74 | 0.915～1.781 | 1.380～1.750 | 6/6 |
| [ce4d93b 在线 Q8_0](https://github.com/aiqubits/quantinfer/actions/runs/52194504995) | EPYC 9V45 | 0.242～0.432 | 1.425～2.034 | 4/6 |

Q8_0 的 26 token 单线程参考侧解码快慢比为 1.385，256 token 单线程候选侧为 1.299，超过 1.25，两个样本均保留失败。双线程四组稳定。其余三次运行仍有预填充耗时超过 1.10。在线 Q6_K 的 2048 输入、128 输出样本中，Gate/Up、GQA、QKV、Down 分别占预填充的 28.7%、21.4%、19.2%、14.5%。

[ce4d93b 校准 Q4_0 在线注意力扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52194512923)在 AVX‑512 单线程通过。严格和 VNNI 路径的 PIQA 原始、归一化分数分别为 174/256、183/256 和 176/256、186/256，困惑度比分别为 1.12708 和 1.13175，候选在线注意力覆盖 560896 行。

## 双线程长输入 HTTP 对照

沿用 a17d677 的服务与客户端、同一份校准 GGUF、同一独立质量报告和固定版本 llama.cpp。8370C 上两个服务核和一个单独客户端核，预热后交错五对，每批四次 2048 token 输入、每次输出八个 token。两侧 token 一致，在线查询行数、投影计数和线程亲和性通过校验。重放原始样本的判定结果相同。

| 并发 | 吞吐比 | 首字 p95 比 | 逐 token p95 比 | 抢占率范围 | 未通过原因 |
| --- | ---: | ---: | ---: | ---: | --- |
| 1 | 1.329 | 0.791 | 0.624 | 17.11%～33.14% | 两侧抢占，批耗时波动 |
| 4 | 1.465 | 0.657 | 0.759 | 12.94%～19.27% | 两侧抢占 |

吞吐与延迟的方向有利，两个样本组都超过 1% 抢占上限。双线程 HTTP 对标需在低干扰物理核重新执行。

## 共享 Q4_0 布局的可选 AMX 预填充

启用 `cpu-amx` 后，QKV 和 Gate/Up 仍以 16 输出通道的 VNNI 布局驻留，整组只量化一次激活。整块为 16 行的倍数时直接拆分面板的高低半字节，最多四个 32 输入块共用一次 tile 配置。每块保留独立的 I32 结果、零点校正、缩放和输入顺序。单行解码、行数不对齐或缺少权限时沿用 VNNI。任意线程拒绝执行时，丢弃整组结果，保留同一份激活重算。调用线程分别记录成功的 AMX 条带和 VNNI 投影。

`benches/llama_compare.py --require-amx` 配合同提交校准 Q4_0 的 `--vnni-quality`，按实际分块核验 AMX 条带、VNNI 尾部、解码次数。无此选项时拒绝意外 AMX 样本。8370C 的 AMX 构建通过 90 项测试，四块批量的模拟整数乘积与原始权重逐位一致。实际处理三路投影时单、双线程均为 0 个 AMX 条带、3 次 VNNI 调用。原生 AMX 的数值和速度仍待实机验证。

## K 系列四行整数归约

对同一权重的四行点积先在行内做成对水平加法，再合并两个 128 位半区。仅重排有界的整数和。Q6_K 的 AVX2 路径从已符号扩展的 16 位尺度中重排每组系数，校正、浮点缩放及跨块顺序保持不变。加入五块交错输入及正负缩放逐位检查。

与 3f8d7f2 在同一进程、固定 8370C 核心 2、1024 输出列比较。输入宽度为 1024、2048 和 3072，预先量化激活，验证每个输出位。按线程 CPU 时间交替测量，预热后每轮 19 对，五轮取各轮配对比中位数的中位数。下表为三种宽度的耗时比范围。

| ISA | 格式 | 单行 | 四行 |
| --- | --- | --- | --- |
| AVX2 | Q4_K | 0.996～1.001 | 0.821～0.847 |
| AVX2 | Q5_K | 0.979～1.071 | 0.881～0.894 |
| AVX2 | Q6_K | 0.903～0.918 | 0.834～0.853 |
| AVX‑512 VNNI | Q4_K | 0.998～1.001 | 0.698～0.711 |
| AVX‑512 VNNI | Q5_K | 0.970～0.999 | 0.587～0.633 |
| AVX‑512 VNNI | Q6_K | 0.998～1.001 | 0.830～0.835 |

AVX2 Q5_K 单行 3072 输入五轮为 0.968、1.083、1.071、1.078、0.946。将单行 Q5_K 单独扩至每轮 101 对，3072 输入五轮中位耗时比分别为 0.991、0.980、0.982、0.987、1.001，未重复出现原幅度的回退。仍需复核整模型解码。单层试验不用于判断完整请求达标。

## 公开 PEFT 适配器的整模型逐位复核

固定 [phh/Qwen3-0.6B-TLDR-Lora](https://huggingface.co/phh/Qwen3-0.6B-TLDR-Lora/tree/0f39534202828516c2645f1aeb8c5e9e9a0f6801) 的配置和 SafeTensors 哈希，覆盖全部 28 层的 Q 和 V。原适配器为秩 8、alpha 32。对照副本给 A 追加一行零、B 追加一列零，秩 9、alpha 36，保持缩放为 4，触发通用路径。两侧使用同一份以 `5ab343f7` 开头的校准 Q4_0 GGUF、严格激活和双线程。另测无适配器时的 logits 确认适配器确实生效。

26 和 256 token 预填充后各执行三次固定输入解码，检查全部 1215488 个有限 logits，逐位相同。两组分别调用 784 和 980 次严格面板投影，原适配器直接累加 1624 和 14504 行，对照为零。该结果验证计算一致性，不评估下游摘要任务质量。设置 `QUANTINFER_QWEN3_LORA_MODEL` 为 GGUF 路径、`QUANTINFER_QWEN3_LORA` 为适配器目录后运行 `cargo test --release --locked -p quantinfer-cli --features cpu-simd --test qwen3_lora -- --ignored --nocapture`。

[ead2874 的分页服务复测](https://github.com/aiqubits/quantinfer/actions/runs/52197068909)通过。按原始样本重算 129 轮，32 token 分页相对连续 KV 的交付吞吐、首字 p95、逐 token p95 比值分别为 0.999、0.958、0.978。

## 浮点预填充的显式融合乘加与 AVX2 复核入口

`generate --fused-prefill` 只接受 CPU 浮点投影。F32、紧凑 BF16 和 FP16 均按原 K 顺序用 F32 累加，每步融合乘加只舍入一次。保留默认严格路径和单行解码。分别计数预填充和解码，逐位对照 `f32::mul_add`，并检查短尾块与解码保持原有结果。F16 在 AVX2 上需要 F16C 才能使用紧凑存储。尚未使用原生 BF16 点积或 FP16 累加。

在 Xeon 8370C 单核上用 `fused_prefill_probe` 测 1024 × 1024 的 F32 矩阵，三轮各 11 对，交替执行顺序。各轮中位耗时比的范围如下，分母为同一 ISA 的严格路径。样本相对严格计算的最大绝对差为 8.59 × 10⁻⁶ 以内。

| ISA | 8 行 | 26 行 | 128 行 |
| --- | --- | --- | --- |
| AVX2 + FMA | 0.843～0.965 | 0.745～0.812 | 0.769～0.793 |
| AVX‑512F | 0.956～0.981 | 0.885～1.036 | 0.876～1.012 |

AVX‑512 的 26 和 128 行各一次变慢。完整模型需要在同一 F32 GGUF 上以独立逐 token 负对数似然误差上限 0.003 和原有公共任务门槛复核两侧，再与 llama.cpp 做性能配对。新增的手动 `avx2_only` 可限制整数或 FMA 质量配对两侧的 ISA，并要求实际分派吻合。该模式只做质量复核，避免仅限制一侧 ISA 就开始跨框架计时。

## TinyLlama 真实独立输出头的冷读复核

使用 [TinyLlama‑1.1B‑Chat‑v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/tree/fe8a4ea1ffedaf415f4da2f062534de366a451e6) 的两个独立 32000 × 2048 BF16 矩阵。固定同一份 Q4_0 原生 QIF，SHA‑256 为 `016d8ec91f8006204a0b5241eff96c594a0f43eee9cc23f1bd2836f25aee4a4f`。按 [冷读步骤](../../benches/README.md#independent-bf16-vocabulary-head-on-cold-file-pages) 对比 a0ee4fb 和 2b3621b 的 release CPU SIMD 程序。两者之间还包含其他优化，时间差无法单独归因给输出头。

Xeon 8370C 双核，每侧一次预热和五次正式测量，交替顺序，每次都是独立进程。12 次启动前 `mincore` 均报告模型文件驻留 0 页。26 个输入 token 后的 8 个贪心输出和 KV 字节数完全一致。每次候选程序预填充命中独立面板一次，解码命中八次，无权重共享。权重驻留估计从 1130209280 降至 999137280 字节，精确节省 125 MiB，符合输出头元素数乘以两字节。

| 五次中位数 | a0ee4fb | 2b3621b |
| --- | ---: | ---: |
| 加载后 RSS KiB | 1119228 | 991364 |
| 峰值 RSS KiB | 1120068 | 992276 |
| 加载 ms | 3875.996 | 3643.279 |
| 首字 ms | 1618.808 | 1642.951 |
| 解码 token/s | 5.571 | 5.279 |

加载后 RSS 降低 11.42%。正式样本的抢占率为 7.57%～13.75%，超过 1% 限制，候选解码吞吐的最大最小比也超过 1.25。首字慢 1.49%、解码吞吐低 5.24% 均保留为诊断，冷读速度验收未通过。

## T‑MAC AVX‑512F 十六列查表

保持原八列位平面及尺度布局。支持 AVX2 和 AVX‑512F 时，将相邻两组的列合在一个向量中，一次读取完整的 16 项表。按 AVX2 原有顺序计算四个位平面贡献。余下的八列和单列分别使用原有内核。新增 `prepared_width()` 表示最大列数，`isa()` 仍表示单列查表指令集。全部 65536 个位平面编码、跨分组尾列和多块输入均与原实现逐位相同。

Xeon 8370C，固定单核，1024 × 2048 权重，三轮各 11 对。运行 `cargo test --release --locked -p quantinfer-backend-tmac --lib lut_sixteen_probe -- --ignored --nocapture`。相对八列 AVX2，1、26、128 行各轮耗时中位比范围依次为 0.369～0.379、0.356～0.398、0.378～0.385。

整机诊断使用 2b3621b 和本轮的 `cpu-simd,tmac` CLI，固定 CPU 2，校准 GGUF SHA‑256 为 `5ab343f758ea9acabb347699b62e489f42d1fa5cdd7537a448a2a6d8eee4a631`。以 128 行分块和 F32 KV 生成 8 个贪心 token。26 和 256 token 各一对，输出、KV 有效字节和分配、预填充和解码工作区均相同。首字时间分别从 1802 降至 891 ms 和从 16975 降至 7067 ms，抢占率 9.02%～11.23%。样本量和抢占率均不符合稳定性门槛。

补充 540a902 与 2b3621b 的 2048 token 单核对照。使用相同的校准模型和程序，生成的 8 个 token 完全相同。两侧 KV 有效字节 471597056、分配字节 473432064、预填充工作区 131072 字节、解码工作区 0 字节。首字从 178.553 秒降到 93.566 秒，解码从 3.771 到 4.717 token/s，加载耗时从 5.567 秒增至 6.971 秒。抢占率分别为 12.87% 和 11.47%，各一次测量，仅供诊断。

## 32 行交错的 K 系列预填充

共享输入继续先量化为 Q8_K。在 AVX‑512 VNNI 上，将 32 行分为两组，每组每个向量通道保存一行的四个连续字节。每个权重字广播一次，供两次 VNNI 点积使用。Q4_K 和 Q5_K 按每 32 个输入扣除最小值校正，Q6_K 按每 16 个输入扣除偏置。最终的 F32 乘法和跨块加法保留原顺序。QKV 与 Gate/Up 组各共用一份交错输入，无需增加模型权重驻留。

仅对 1024、2048、3072 输入宽度启用。行数限制在 32～128，须为 32 的倍数并且每个有效工作线程至少有一整组。128 × 3072 的额外数据为 497664 字节。短输入、尾块、AVX2、未选择整数激活的模型及解码沿用原有路径。按各投影实际完成行数统计 `k_panel_rows_prefill`。同 GGUF 配对按实际 K 内核核对覆盖，解码必须为零。

**方案筛选**　直接将四行扩大为八行时，AVX2 全部变慢，AVX‑512 的 Q4_K 和 Q5_K 也变慢。交错 16 行后，Q4_K 耗时比为 0.769～0.819，Q5_K 和 Q6_K 仍变慢。交错 32 行才在三种格式均有收益。筛选用单核线程 CPU 时间，包含打包。

**集成计时**　Xeon 8370C，`k_panel_probe`，固定核心 0、1，128 行、1024 个输出、三种输入宽度，每种宽度三轮各 11 对。两侧均包括输入量化、结果分配及线程调度，按相同输入逐位核对。表内为相对于四行路径的各轮中位耗时比范围。

| 格式 | 单线程 | 双线程 |
| --- | --- | --- |
| Q4_K | 0.665～0.733 | 0.648～0.845 |
| Q5_K | 0.802～0.955 | 0.899～1.007 |
| Q6_K | 0.799～0.952 | 0.853～0.992 |

双线程 Q5_K 的 2048 输入三轮分别为 0.908、0.930、1.007，最后一轮变慢。单层计时不替代整模型验收。

## 标准任务与 T‑MAC 双平台复核

按原始质量归档重新核对模型、协议、源码、ISA 和两侧门槛。下列记录均是 32 行交错变更之前的标准任务。每个候选在线注意力均处理了 68320 行。PIQA 分别为原始与长度归一化答对数。

| 提交与任务 | ISA | 严格 PIQA | 候选 PIQA | 候选困惑度比 |
| --- | --- | --- | --- | ---: |
| [5687b0f 校准 Q4_K](https://github.com/aiqubits/quantinfer/actions/runs/52199068645) | AVX‑512 | 22 / 22 | 22 / 21 | 1.06743 |
| [5687b0f 校准 Q5_K](https://github.com/aiqubits/quantinfer/actions/runs/52199073111) | AVX‑512 | 22 / 22 | 22 / 23 | 1.02884 |
| [5687b0f Q6_K](https://github.com/aiqubits/quantinfer/actions/runs/52199077784) | AVX2 | 22 / 22 | 22 / 22 | 1.01811 |
| [2b3621b F32 FMA](https://github.com/aiqubits/quantinfer/actions/runs/52199946624) | AVX2 | 22 / 23 | 22 / 23 | 1.00000 |
| [2b3621b 限定 AVX2 Q6_K](https://github.com/aiqubits/quantinfer/actions/runs/52199951077) | AVX2 | 22 / 22 | 22 / 22 | 1.01811 |
| [2b3621b 限定 AVX2 Q8_0](https://github.com/aiqubits/quantinfer/actions/runs/52199955849) | AVX2 | 22 / 22 | 22 / 22 | 0.98975 |

F32 对照和候选相对独立实现的逐 token 负对数似然最大绝对误差分别为 0.000103 和 0.000088，均低于门槛 0.003。候选命中 18228 次 FMA 投影。另已核对 [540a902 T‑MAC 的 x86 和 ARM 两个作业](https://github.com/aiqubits/quantinfer/actions/runs/52200950820)均通过。

### 严格 Q4_0 的 AVX2 预填充和云端复核

在 7455d18 的严格 GGML 权重路径上，AVX2 按行数和工作线程选择 8～16 行的主块，余行独立处理。按原先 16、8、4、2、1 归约顺序重排激活，八列的解包结果可跨行使用。每个活跃线程最多申请 192 KiB，内维超过 3072 或分配失败时用原四行内核。解码、VNNI 和 AVX‑512 保持原路径。最初的双行拆分耗时为原实现的 1.217～1.355 倍，已舍弃。

- 单核固定亲和性，1024×1024、1024×3072、2048×1024、3072×1024，各三轮，每轮 19 对，计入重排。新旧中位时间比在 8 行为 0.8624～0.9484，13 行为 0.7841～0.8635，16 行为 0.8347～0.9043。36 组输出逐位相同。覆盖 1～256 行与 1～16 线程的分块测试还发现并修正了 81 行 10 线程时有工作线程空闲的问题。
- 本地 Qwen3‑0.6B 校准 Q4_0（SHA‑256 前缀 `5ab343f758ea9aca`），双线程、分块 128、F32 KV。26、256、2048 输入分别命中 980、1176、3920 次严格投影，各自五次完整 logits、28 层 K/V 的摘要及四个贪心 token 与 7455d18 相同。预填充分别从 529.62、4256.15、57083.77 ms 变为 422.58、4056.05、52068.79 ms。每版各跑一次，仅作诊断。新增 AVX2 限定的公开质量专项。
- [3f8d7f2 在线 Q8_0 复测](https://github.com/aiqubits/quantinfer/actions/runs/52198870985) 在 EPYC 7763 上六组五对均通过，TTFT 相对 llama.cpp 为 0.666～0.840，解码速率为 0.981～1.504 倍。2048+128 为 0.840、1.491，整请求用时比 0.771。保留早先两组波动记录。
- 32 行改动前，[5687b0f 校准 Q4_K](https://github.com/aiqubits/quantinfer/actions/runs/52199068645) 和 [Q6_K](https://github.com/aiqubits/quantinfer/actions/runs/52199077784) 六组解码均通过。前者在 Xeon 8573C 上 TTFT 比为 1.029～1.358，后者在 EPYC 9V74 上为 0.853～1.640，均未通过全项。
- [7455d18 x86 日志](https://github.com/aiqubits/quantinfer/actions/runs/52202284030/job/161426719575) 已验证 AVX‑VNNI 256 位与 AVX‑512 VNNI 点积，AMX 走安全回退。[a17d677](https://github.com/aiqubits/quantinfer/actions/runs/52157991827/job/161284118788) 有原生 AMX‑INT8 和线程池命中记录，早于分组改动，不能用于新版验收。

### 分组 AMX 的实机判定与 Q4_K 扩展任务

Linux x86-64 的常规检查保留安全回退。手动 `require_amx` 仅允许 main 上校准 Q4_0 的五对 CLI 验收。先校验同一提交的公开质量，随后在实际计时主机检查 AMX‑TILE、INT8、线程池权限、原生单矩阵和分组命中。完整 128 行 QKV 将 524288 个结果与 VNNI 逐位比较，单、双线程预热后各记录九对耗时，每次要求 24 个原生条带。整机另查逐阶段计数，26 token 和解码仍应命中 VNNI。

8370C 本地 79 项 AMX 构建后端测试通过，单、双线程分组均记录 0 条带、3 次 VNNI。`require-native` 在此主机如期拒绝，未采集 AMX 时间。基准与一致性脚本 98+23 项通过。原生分组和整机性能仍需实机记录。

[92dff82 校准 Q4_K 扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52193535637)在 AVX2 单线程上，严格路径 PIQA 为 175/181（原始/长度归一化），困惑度比 1.06075，通过。整数路径为 173/179，困惑度比 1.06170。两个准确率分别少于下限 174/181 一题和两题，未通过。

### Q4_K、Q5_K 分组激活与短输入 VNNI

[92dff82 校准 Q5_K 扩展](https://github.com/aiqubits/quantinfer/actions/runs/52193540285) 在 AVX2 单线程上的严格路径为 174/182，困惑度比 1.00804，通过。整数路径为 173/182，困惑度比 1.01457，原始分数低一题。与 Q4_K 一样，严格权重已达到本轮公开任务门槛，整数激活仍有损失。

- 取校准 Q4_0 Qwen3‑0.6B 严格路径的 26 和 128 token 预填充及各四步解码，采集 127008 个 256 元素的真实投影输入块。对既有整数编码重新拟合单一尺度，模拟平方误差仅降 0.32%。改为每 32 个输入选择整块步长的 1、1/2、1/4 或 1/8，实际编码的平方误差由 61642.35 降到 16489.15。该测量反映输入重建误差，不能代替公开质量。
- 仅显式整数 Q4_K、Q5_K 使用局部倍率。点积和最小值修正同时应用整数倍率，16 项带权和至多 16256。两种激活由不同的 Rust 类型区分。Q6_K 保留原始整块量化和点积。32 行内核每半块仍占 5184 字节。24～32 行的 AVX‑512 VNNI 预填充可补零到整块，双线程各写一半输出列，计数仅包含有效行。
- 固定单核、1024×1024 合成权重和上述真实激活，按线程 CPU 时间各 21 次、三轮中位数，与 f2ea39a 的旧内核比较。Q4_K、Q5_K 在 1、26、128 行的输出平方误差相对各自严格路径降至原来的 0.2205～0.5893。Q6_K 误差不变。26 行 AVX‑512 新旧耗时比分别为 0.736 和 0.936。128 行 AVX2 分别为 1.256 和 1.178，AVX‑512 为 1.064 和 1.061，仍需优化。单行两种 ISA 的 Q4_K、Q5_K 耗时比为 0.958～1.019。未判定整机提速。
- 新质量报告逐批检查四种整数投影以及共享 K 输入次数。原始门槛不变。新版校准扩展任务和同机对标待验收。

### 近期主分支验收复查

- [705e8b7 强制 AVX2 严格 GGML Q4_0](https://github.com/aiqubits/quantinfer/actions/runs/52203916369) 扩展质量通过，163072 次严格投影，PIQA 174/183，困惑度比 1.12708。
- [5687b0f 校准 Q5_K](https://github.com/aiqubits/quantinfer/actions/runs/52199073111)、[2b3621b F32 FMA](https://github.com/aiqubits/quantinfer/actions/runs/52199946624)与 [7455d18 Q6_K](https://github.com/aiqubits/quantinfer/actions/runs/52202293638) 的六组五对解码均通过，TTFT 相对 llama.cpp 分别为 1.040～1.438、0.945～1.642 和 0.881～1.661，均未通过全部首字门槛。F32 的 2048+128 首字、解码速率和整请求比为 0.958、1.342、0.831。
- [f2ea39a AMX 专项](https://github.com/aiqubits/quantinfer/actions/runs/52204300724) 已通过校准激活配对。对标主机缺少 `amx_tile`，原生测量未执行。[模型一致性检查](https://github.com/aiqubits/quantinfer/actions/runs/52204298087/job/161435068524) 下载 GPTQ 上游代码连续遭遇 HTTP 503。215b438 为同一固定版本增加 GitHub Contents API 回退。本地模拟主来源失败，两份回退源码均匹配原 SHA‑256。

### AVX2 的 Q4_K、Q5_K 交错预填充

针对 cbd4a2b 的 AVX2 多行开销，沿用 32 行输入布局，每个权重字在四个 AVX2 向量上复用。Q4_K 累加八组有符号字对，幅值上界 30480。Q5_K 每四组先扩展到 i32，避免 16 位溢出。局部倍率以可变移位作用于整数点积，最小值项使用已带倍率的有符号和。保留原来的浮点累加顺序和单行解码。

- 8370C，单、双线程，1024、2048、3072 输入通道，1024 输出通道，每种形状三轮各 11 对，计入激活编码与打包，逐位检查每个结果。AVX2 与同尺度四行内核的 24 种组合均改善。26 行 Q4_K、Q5_K 的三轮中位时间比分别为 0.690～0.883、0.730～0.870，128 行分别为 0.645～0.757、0.715～0.759。AVX‑512 VNNI 的 24 组为 0.497～0.744。
- 固定单核、真实激活和 1024×1024 合成权重，沿用上轮 f2ea39a 对照，AVX2 的 Q4_K、Q5_K 在 128 行的新旧耗时比为 0.661、0.761，26 行为 0.715、0.817，单行为 0.970、0.964。保留了局部倍率的误差收益。整机验收单独判定。
- Q6_K 两种 AVX2 试验的全部 12 组均慢于四行实现，已舍弃。AVX‑512 Q6_K 补齐 26 行时六种形状中四种较慢，恢复至每个线程至少一个完整 32 行块才使用面板。CPU 对标按实际 ISA、格式和有效行数检查计数。
- [705e8b7 严格 Q4_0 对标](https://github.com/aiqubits/quantinfer/actions/runs/52203920642) 在 EPYC 7763 上六组五对输出一致，首字耗时为 llama.cpp 的 1.420～2.300 倍，解码速率 0.783～1.197 倍，未通过。2048+128 的算子追踪中预填充 GQA 占 49.7%，解码 GQA 占 43.6%。

## 有序 AVX2 预填充复用键值块

对 16/8/128 连续 F32 缓存，至少 64 行查询且末端在 512～32768 之间时，每次让最多八组四行查询复用八个键值。保留原先的乘加顺序和逐项 exp，末端只累加可见值。AVX‑512 的 128 行专用实现、短输入、紧凑缓存与显式在线模式均保持原分派。每线程最多为这种分块分配 2 MiB 分数，两线程的上界为 4 MiB。保留的分数缓冲和解码临时内存分别计入计划。

本机单核 release，`gqa_avx2_batch_probe` 使用 64 行查询，每个长度预热后交替测量七对，逐项核对输出位模式。对照限制在单个四行分数区，候选使用八个分数区。

| 可见末端 | 原耗时 ms | 分块耗时 ms | 比值 |
| ---: | ---: | ---: | ---: |
| 512 | 9.035 | 7.693 | 0.852 |
| 1024 | 19.998 | 17.047 | 0.853 |
| 2048 | 44.697 | 35.572 | 0.796 |
| 4096 | 123.211 | 80.374 | 0.652 |
| 8192 | 366.493 | 158.212 | 0.432 |

与 32aa9f5 使用同一校准 GGML Q4_0、AVX2 双线程、128 行预填充、F32 KV 的对照中，26、256、2048 token 各自五步完整 logits 和 28 层缓存摘要逐位相同，四个贪心输出及严格投影计数一致。进程峰值为 2598348 和 2598004 KiB。单次 2048 预填充从 59.438 秒变为 55.326 秒。两个短输入没有触发新内核，单次耗时仍分别增加 50% 和 24%，本次只作为数值复核，不据此判断整机速度是否通过。

[7455d18 校准 Q4_K](https://github.com/aiqubits/quantinfer/actions/runs/52202285952) 和 [校准 Q5_K](https://github.com/aiqubits/quantinfer/actions/runs/52202289938) 的 EPYC 7763 在线注意力对标均为六组五对。输出一致，六组解码均通过，整体验收未通过。相对 llama.cpp，Q4_K 首字比为 1.019～1.163，2048+128 的首字、解码吞吐和请求时间比分别为 1.091、1.534、0.899。Q5_K 首字比为 1.065～1.465，长输入末组为 1.277、1.490、0.997。该版本尚未引入局部倍率和对应 AVX2 行交错。

## F32 解码的值累加和长距离读取

单 token、16/8/128 解码时，AVX2 用八个寄存器分别保留两个查询头各 32 项的有序和值，跨八行及页边界继续累加。连续段达到 4096 行时，AVX2、AVX‑512 提前读取后续八行的可见头。预取只覆盖已检查的页内范围。F16、Q8_0 继续使用直接解码，保持原有工作区大小。单独尝试的 16×16 键转置在 26～16384 行均慢于旧路径，未采用。

本机 release 的 `decode_stream_probe` 绑单核，两轮各九对，表内为相对同一进程全宽累加且无预取的耗时中位数比，输出逐位相同。2048 及以下的 AVX‑512 保持原计算，作为噪声对照。

| 可见长度 | AVX2 第一轮 / 第二轮 | AVX‑512 第一轮 / 第二轮 |
| ---: | ---: | ---: |
| 26 | 0.829 / 0.786 | 1.009 / 0.974 |
| 256 | 0.911 / 0.872 | 0.996 / 0.964 |
| 2048 | 0.843 / 0.832 | 1.046 / 0.963 |
| 4096 | 0.733 / 0.711 | 0.858 / 0.920 |
| 8193 | 0.555 / 0.595 | 0.707 / 0.743 |
| 16384 | 0.550 / 0.625 | 0.685 / 0.682 |

与 6e38dd4 的双线程 AVX2 校准 Q4_0 比较，26、256、2048 的完整五步 logits、各层缓存摘要、贪心输出和投影计数均一致。该整模型检查未触达 4096 的预取起点。4095～4097 在连续 F32、F16、Q8_0 单层上与标量逐位比较通过，另覆盖 1～9 行的任意分页及含非有限值的隐藏尾部。

32aa9f5 在 AVX2 单线程上通过 [Q4_K](https://github.com/aiqubits/quantinfer/actions/runs/52207605118) 和 [Q5_K](https://github.com/aiqubits/quantinfer/actions/runs/52207609067) 的校准标准质量配对。原始报告复算后，Q4_K 的严格和整数 PIQA 分别为 22/22 和 22/21，困惑度比 1.06984、1.07474。Q5_K 为 22/22 和 22/23，困惑度比 1.02459、1.02790。每个整数候选命中 68320 个在线查询行，扩展任务单独判定。

## 紧凑 BF16 的原生点积与 Q6_K 复核

新增显式 `--bf16-prefill`，仅在 AVX‑512F、BW 和 BF16 均可用时启用。按 64 个输入一块把激活舍入至 BF16，原位读取两行权重，配对点积以 F32 累加。奇数 K 仅在最后一对补零。每次最多八行使用 1024 字节的激活打包区，无整矩阵重排。小于八行的请求块、解码和默认执行保持原有精度。CLI 要求完整命中，实际投影次数写入 `prefill_bf16_dot_calls`。

Xeon 8370C 上已检查生成的 VCVTNE2PS2BF16 和 VDPBF16PS 指令。用 AVX‑512 F32 乘加替代原生点积的离线索引复核覆盖 315 种形状，通过逐位对照。本地单测和小型 GGUF 集成测试确认硬件不支持时明确拒绝，原生数值、速度和公开任务保持待验收。x86 CI 在支持时用独立 FP64 参考、两次完整预填充及短尾块检查，再进行七对单层测量。

[cbd4a2b 的 Q6_K 配对](https://github.com/aiqubits/quantinfer/actions/runs/52206620708) 在 Xeon Platinum 8573C、AVX‑512 VNNI、整数投影与在线注意力下，标准 PIQA 两侧均为 22/22，困惑度比分别为 1.00420 和 1.01811。对固定 llama.cpp 六组各五对全部通过，从原始记录重新运行门槛判定一致。26 单、双核，256 单、双核，2048 双核生成 8 和 128 项的首字比分别为 0.842、0.995、1.007、1.070、0.869、0.877。解码吞吐比分别为 1.523、1.204、1.470、1.268、1.493、1.557。末组请求时间比 0.741。不能将这组结果外推到 AVX2。

[6e38dd4 的内存审计](https://github.com/aiqubits/quantinfer/actions/runs/52209080312)已完成，固定配置通过。f29e376 的首个 VNNI 验收运行在 ISA 预检阶段退出，没有产生质量样本或对标数据。

## 有序 AVX‑512 预填充复用多个查询块

[6e38dd4 的严格 Q4_0 对标](https://github.com/aiqubits/quantinfer/actions/runs/52209088402)使用 EPYC 9V45 的 AVX‑512 路径，128 行分块没有触发当时仅限 AVX2 的复用。六组五对输出相同，首字耗时相对 llama.cpp 为 1.290、1.501、1.828、1.908、2.463、2.461 倍，未达标。末组注意力占预填充 56.1%。[限定 AVX2 扩展任务](https://github.com/aiqubits/quantinfer/actions/runs/52209084439)通过，PIQA 原始和长度归一为 174/256、183/256，8192 项困惑度 61.864，参考比 1.1271。内存审计的八组记录全部通过，使用 AVX2 单线程 F32，2048 的分块为 32，第二次运行非权重峰值 472203488 字节，预算 474981632 字节。此项未覆盖 128 行分块。

AVX‑512 新增有序 128 行分派，末端至少 1024 时允许同一头最多四组查询复用键值。每个键标量同时供两组查询使用。32 行值复制到 16 KiB 的连续区，按原顺序累加，三角区只读取可见值。分数缓冲与 AVX2 使用同一预算。8192 以后逐步缩减，16384 以后回到单组。早期试验将字节上限换算成了过少的元素，已在提交前修正，并增加常规测试检查两种宽度的分块数。

本机绑单核 release，`gqa_avx512_batch_probe` 每轮交替七对，64 行查询。三轮 1024、2048、4096、8192 末端的候选与单组耗时比分别为 0.820～0.913、0.814～0.918、0.707～0.774、0.644～0.670。每项与单组输出位模式相同。对照 87b11aa，同一校准 Q4_0 双线程 AVX‑512、F32 KV，26、256、2048 的完整五步 logits、28 层缓存摘要、生成 token 和投影次数均相同。单次 2048 预填充为 42.499 和 42.331 秒，整组峰值 2597948 和 2598240 KiB，尚未证明整机提速。

修正预算后，AVX2 和 AVX‑512 的 4K、8K、16K、32K 各 32 行与 128 行测试全部通过。128 行的单线程分数区依次为 1、2、2、2 MiB。AVX‑512 另一次七对复测在 1024～8192 上的耗时比分别为 0.853、0.853、0.721、0.629。

## 紧凑投影导出、配对覆盖与分页服务

转换器 `--projection-dtype f16|bf16` 分别验证了原生 GGUF、GGML 输出行 GGUF 和 QIF。合成 Qwen3 的七个投影使用指定精度，归一化与词表保留 F32。非方阵 Gate 投影恢复相同顺序后，三种容器各自读回的值逐位一致，单独验证 GGUF 清单、QIF 校验和以及不兼容参数的拒绝行为。GGML 文件类型取自固定 llama.cpp 的 `include/llama.h`，F16 为 1，BF16 为 32。

公开任务新增 `compact_prefill` 选项，在相同模型与输入上分别核对 F16 FMA、BF16 FMA 和原生 BF16 点积。两侧均要求 196 个紧凑投影的实际调用与每次打分批次匹配，尾部不足八行时不计入融合或原生点积命中。候选与严格路径均需通过原有质量门槛。三种模式的实测结论单列。

[f29e376 的连续与 16 token 分页服务](https://github.com/aiqubits/quantinfer/actions/runs/52209899390)四路并发各持续 300 秒以上，分别完成 70 和 71 轮，共 280 和 284 个请求，包含 70 和 71 次断连。所有预留均释放，最终 RSS 分别为 718100、709612 KiB，低于各自上限。分页相对连续的交付吞吐为 1.015 倍，首字和逐 token 耗时 p95 分别为 0.987、0.960 倍。热加载前已开始的流逐位不变，失败保留原注册表，新旧别名检查通过。这是内部服务对照，未代替双核 llama.cpp HTTP 验收。f29e376 的 [VNNI 服务与 8K 配对](https://github.com/aiqubits/quantinfer/actions/runs/52209903464)原始作业和失败重试均未通过 ISA 预检。

## T‑MAC 直接生成驻留位平面

从标准 GGML Q4_0 的 18 字节块直接读取 F16 尺度和打包编码，按输出通道的物理索引完成 Q/K 重排与 4×4 位转置，省去整矩阵解包和重排副本。旧式相邻半字节编码继续经格式层处理。非整组尾列保持逐列布局。校验覆盖 65536 种四码组合、1～31 列的跨组读回、三种旋转布局、非有限尺度和形状溢出。含 CLI 合成模型与独立 FP64 参考的 195 项测试通过。

对照 3896189，使用同一 5ab343f7… 校准 Q4_0 GGUF、CPU 2 单线程和 8 个贪心输出。26 token 五对交替顺序的加载中位数从 3844.545 降至 2975.055 ms，加载后 RSS 从 600396 降至 589332 KiB，峰值近似不变。首字从 676.293 到 615.686 ms，解码从 14.196 到 11.134 token/s。256 token 一对加载从 4808.544 到 3287.017 ms，首字从 6638.872 到 6868.356 ms，解码从 11.724 到 8.947 token/s。输出和 KV、工作区字节完全一致。抢占率 5.48%～11.42%，解码中位数有回退信号，需在低抢占主机复核，不能据此判定性能通过。

## 原生 AMX 与紧凑浮点的实测

[3896189 原生 CI](https://github.com/aiqubits/quantinfer/actions/runs/52212471076/job/161459435883) 的 AMX‑INT8 tile、单矩阵与双线程池检查通过。分组单、双线程各 6 个条带，无 VNNI 重试。128 行 QKV 的 9 对输出逐位一致，每次命中 24 个条带，单线程 AMX/VNNI 耗时中位数 6.349/2.980 ms，双线程 3.032/1.536 ms。旧实现即使使用原生 tile 仍慢约一倍。

本轮把每 4 个 K 块和每 16 列重复设置的 tile 配置合并到整条带。每 32 块暂存一次激活、尺度与校正，复用在所有输出通道，AVX‑512F 解包两组半字节，向量累加在 K 块之间保留顺序。禁用浮点收缩。激活、校正、尺度和两块 tile 缓冲共 21.5 KiB，不增加驻留权重。Rust 和 C 均检查结构布局，AMX 和操作系统权限按工作线程确认。缺 AVX‑512F 时保留已有分批路径。局部测试新增 31、33、64、97 块边界。GCC 14 产物单次配置与释放，独立替换 tile 运算的 198 组形状通过 ASan、UBSan 和逐位对照。新内核原生速度和整机对标仍待验收。

同一任务的 BF16 原生点积 128 行单、双线程分别为 FMA 的 1.60、1.45 倍耗时。[另一台实机](https://github.com/aiqubits/quantinfer/actions/runs/52211892163/job/161457588670) 对应比值为 0.78、0.74。两机 8、26、128 行相对 L2 在 0.001464～0.001508 之间。保留显式开关。

3896189 的 [F16 FMA](https://github.com/aiqubits/quantinfer/actions/runs/52212473821)、[BF16 FMA](https://github.com/aiqubits/quantinfer/actions/runs/52212477868)、[BF16 原生](https://github.com/aiqubits/quantinfer/actions/runs/52212481762) 标准任务在下载后独立复算通过。每组两侧 PIQA 均为 22/32 和 23/32，候选困惑度比分别为 1.000000、1.000000、0.999615。每组调用 20384 次紧凑投影，18228 次符合条件的预填充全部采用目标内核。覆盖的 ISA 依次为 AVX‑512、AVX2、AVX‑512 BF16。

另复核 [87b11aa 的 F32 FMA 与在线注意力扩展任务](https://github.com/aiqubits/quantinfer/actions/runs/52210726101)。AVX‑512 单线程，两侧 PIQA 均为 176/256 和 183/256。严格和候选困惑度比分别为 1.00000057 和 1.00000041，候选实际执行 560896 个在线查询行。

## LUT4 预填充与解码的实际执行

[c9a4187 的 T‑MAC 测试](https://github.com/aiqubits/quantinfer/actions/runs/52213664046) 在 x86‑64 和 Arm64 均通过。补充与 3896189 的 2048 token 单核单对，生成 8 个 token、KV 及工作区字节相同，加载从 4.736 到 4.942 秒，首字从 81.064 到 91.479 秒，解码从 5.829 到 6.091 token/s。抢占率 6.12% 和 7.97%，同机另一核还有编译任务。计时不满足稳定性条件。

新增按线程记录的成功投影数、行数和各内核输出元素数，区分 AVX‑512F 十六列、AVX2 八列、AVX2 单列、NEON 和标量。计数依据实际执行的分组与尾列。校准 5ab343f7… 的 26、256、2048 token 三组生成 32 个 token，前 8 个均与基线相同。预填充投影分别为 196、392、3136 次，每组解码 6272 次。全部命中 AVX‑512F，2048 token 预填充有 704643072 个输出元素。另在合成测试中核对不满块和单列尾部，带与不带 CPU SIMD 的 CLI 各自通过。手动专项固定单核、相同未校准 GGUF、相同构建特性，预热后一共五对，逐阶段检查指令、生成、内存与耗时。

### 有序 Q4_0 和 K 系列

[7d23476 扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52211900426) 在单线程 AVX‑512 上使用 163072 次严格面板投影，校准 Q4_0 的 PIQA 为 174/256 和 183/256，8192 个预测位置困惑度比 1.127081，达标。[同版工作负载矩阵](https://github.com/aiqubits/quantinfer/actions/runs/52211895799) 的 Q4_K、Q5_K、Q6_K 每种 12 行，覆盖 Scalar、AVX2、AVX‑512，报告的 logits 和 KV 最大差异均为零。五种压缩和打包配置通过，其余分片待复核。

## 短输入浮点投影的八行复用

对照 293f07d，从 16 行起共用权重的规则细分到算子。AVX‑512 的 F32、F16、BF16 和 AVX2 的 F32、显式 FMA 满八行即可按深度块复用。AVX2 严格 F16、BF16 首轮测试存在慢于基线的尺寸，保留 16 行。双线程每核 8～15 行时按行数均分，26 行输入分成两个 13 行任务，各自处理八行主块和 4+1 尾部。解码和较大的 16、32 行调度保留。

Xeon 8370C 的四种 K×N 为 1024×1024、1024×3072、2048×1024、3072×1024。固定 CPU 1、2，三轮各 11 对交替执行，逐位对照同精度和算术模式。下表为各形状配对耗时比中位数再取中位数。最后一轮的部分 AVX2 测量与本地编译重叠。原生 BF16 点积未在这台机器上运行。

| 路径 | 单线程 8 行 | 单线程 26 行 | 双线程 16 行 | 双线程 26 行 |
| --- | ---: | ---: | ---: | ---: |
| AVX‑512 严格 F32 | 0.685 | 0.881 | 0.700 | 0.911 |
| AVX‑512 严格 F16 | 0.819 | 0.941 | 0.871 | 0.897 |
| AVX‑512 严格 BF16 | 0.829 | 0.954 | 0.861 | 0.946 |
| AVX‑512 FMA F32 | 0.613 | 0.852 | 0.661 | 0.867 |
| AVX‑512 FMA F16 | 0.808 | 0.932 | 0.848 | 0.911 |
| AVX‑512 FMA BF16 | 0.752 | 0.919 | 0.787 | 0.904 |
| AVX2 严格 F32 | 0.908 | 0.968 | 0.934 | 0.983 |
| AVX2 FMA F32 | 0.823 | 0.937 | 0.885 | 0.956 |
| AVX2 FMA F16 | 0.912 | 0.982 | 0.948 | 1.002 |
| AVX2 FMA BF16 | 0.964 | 1.002 | 0.954 | 1.008 |

扩展了同一 GGUF 的 llama.cpp 配对入口。紧凑 F16 FMA、BF16 FMA 与 BF16 点积分别绑定通过质量配对的提交、权重摘要和模式。要求 880803840 字节的 196 个紧凑投影，合格预填充和解码逐阶段核验，拒绝隐式展开、模式错配和局部回退。已回放三份真实标准任务报告。实际对标仍待验收。

[d0aefc6 原生对标](https://github.com/aiqubits/quantinfer/actions/runs/52214197757) 的校准质量通过，计时主机缺少 `amx_tile`，未产生有效 AMX 性能数据。前述 7d23476 工作矩阵已核对三个原生 K 格式的常规负载报告，均通过。

## 严格 K 系列的有序预填充和解码

以 `3f9da5b` 为对照。Q4_K、Q5_K、Q6_K 的 GGML 输出行在每个工作线程至少有 8 个输入且输出可被 8 整除时，按 16 个 token 和 8 个输出一起计算。每个 256 元素块只解码一次，内部按原 K 顺序逐项乘加，尾行独立。每个线程复用约 24.5 KiB 的局部数组，不驻留展开权重。单 token 交错八个输出，其他布局和标量保留原实现。

- Xeon 8370C，AVX2，绑核 0、2，1024×1024 投影。新旧进程交替 5 对，每进程 3 次取中位数，再取配对时间比中位数。单、双线程及三种格式共 18 组，1 行为 0.349～0.513，26 行为 0.163～0.279，256 行为 0.148～0.182。共享机仅作内核诊断。
- 每次探针的 1,738,752 个浮点输出与旧版逐位相同。另测 AVX‑512，归档也相同。单测以标量为对照，覆盖 1～128 行的 18 种长度、三种线程数和多块累加。用 `QUANTINFER_K_PROBE_ISA=avx512 QUANTINFER_K_PROBE_OUTPUT=/tmp/k.bits cargo test --release --locked -p quantinfer-backend-cpu --features simd --lib k_output_rows_kernel_probe -- --ignored --nocapture --test-threads=1` 复测。此项不修改整数激活路径。
- 独立复算 [d0aefc6 原生 BF16 扩展任务](https://github.com/aiqubits/quantinfer/actions/runs/52214202121)。严格与原生点积的 PIQA 原始分均为 176/256，归一化为 183 和 184，困惑度比分别为 1.000001、0.999976。速度另行验收。

## 有序 GQA 的成对查询头和近期质量核验

- AVX‑512 分组预填充每个 32 行值块只读取一次，每个 token 的两个查询头共用值向量，各自按原顺序累加。最后一个不完整值块逐行截断到可见位置，不用零乘掩蔽未来非有限值。曾尝试把分组阈值降至 256，两项短输入内存测试未通过，已撤回。单组复用在短输入收益不稳定，保留原 1024 阈值、工作区上限和解码行为。
- 对照 `c83852f`，本地绑单核，64 行查询，三轮各九对。1024、2048、4096、8192 末端的配对耗时比取各轮中位数再取中位数为 0.976、0.957、0.941、0.991。输出逐位相同，后两种长度各有一轮分别为 1.026 和 1.018，不能据此宣称稳定的整机提速。
- `c83852f` 对照 `3f9da5b`，Qwen3‑0.6B 未校准 Q4_K GGUF `8ab97d4d6cabdaf8…`，F32 KV、双线程、分块 128。26 和 256 token 各自生成 8 项，输出、KV 用量与容量、工作区相同。旧新峰值 RSS 分别为 2404052/2403660、2403932/2403848 KiB。单次首字 8256/566、41231/7615 ms，存在并行负载且 steal 为 4.76%～11.82%，仅作诊断。
- 复算 cbd4a2b 的校准扩展任务。严格与整数路径的原始、归一化 PIQA 及困惑度比分别为 [Q5_K](https://github.com/aiqubits/quantinfer/actions/runs/52206616792) 174/182、1.00804 和 175/184、1.01099，均通过。[Q4_K](https://github.com/aiqubits/quantinfer/actions/runs/52206612750) 为 175/181、1.06075 和 172/177、1.06284。整数路径未达到 174/181，不进入计时。两组使用 AVX‑512，候选开启在线注意力，不能把变化仅归因于激活量化。
- [7d23476 工作负载矩阵](https://github.com/aiqubits/quantinfer/actions/runs/52211895799) 全部八项通过。[3f9da5b BF16 点积](https://github.com/aiqubits/quantinfer/actions/runs/52215786385) 标准任务两侧均为 22/23，对标主机未通过 ISA 预检，没有计时。

本机校准 Q4_0 `5ab343f7…`、双线程 AVX‑512，128 分块。对照 `c83852f`，26、256、2048 三个输入各五次完整 logits、28 层 KV 摘要与四个贪心 token 相同，严格面板调用次数分别为 980、1176、3920。整组峰值 RSS 为 2598016 和 2597976 KiB。单次 2048 预填充由 38.927 秒降至 35.862 秒。未触发新内核的 26 和 256 分别由 276 到 297、2545 到 2637 毫秒。只作为同机诊断。

## Q4_K 动态激活的十六档分组尺度

- 针对上一轮激活误差和质量缺口，只在显式整数 Q4_K 上把每 32 个输入的倍率从四个二次幂扩展到 1～16。共用每 256 项的基准步长，取能覆盖本组峰值的最小整数倍率。16 项带权和的绝对值最多为 32512。32 行内核用整数乘法代替变量移位，AVX2 分派移到每批入口。保留 Q5_K 的原四档和 Q6_K 的原尺度。单行、四行和打包路径在两种指令集上对照独立整数参考，另测非整数倍峰值、极值、非有限数、零和下溢。
- 重放此前 127008 个真实激活块，AVX2 和 AVX‑512 重建平方误差均从 16489.15 降至 13110.68，下降 20.49%。在相同的 1024×1024 合成投影上，1、26、128 行相对各自严格路径的输出平方误差为旧版的 0.249、0.608、0.717。Q5_K 和 Q6_K 的误差不变。
- 单核计入编码和打包，每轮 21 次、三轮中位数，相对 `3ad9641`，上述三种长度 Q4_K 的 AVX2 耗时比分别为 1.034、1.040、1.052，AVX‑512 为 0.944、1.067、1.026。Q5_K 的 128 行 AVX‑512 时间比为 1.076。预填充仍有开销，不能用重建误差替代扩展质量和速度门槛。
- [F16 FMA](https://github.com/aiqubits/quantinfer/actions/runs/52214206726) 和 [BF16 FMA](https://github.com/aiqubits/quantinfer/actions/runs/52214211067) 的 d0aefc6 扩展任务通过，分别使用 AVX‑512 和 AVX2，严格和候选的原始及归一化 PIQA 均为 176 和 183，困惑度比均在 1.000001 以内。
- [293f07d 的 T‑MAC 配对](https://github.com/aiqubits/quantinfer/actions/runs/52214825996) 在 EPYC 9V74 上全程命中 AVX‑512F，独立复算确认 26 和 256 通过，加载耗时比分别为 0.826、0.821。2048 生成结果及 KV、工作区相同，但五对解码吞吐在参照侧为 6.97～10.85，候选侧 7.34～11.94 token/s，两侧均超出稳定性上限。[3ad9641 复测](https://github.com/aiqubits/quantinfer/actions/runs/52218389284) 保持门槛。

## 先合并 K 系列的局部倍率与权重尺度

- 对照 `991faf8`。32 行的 AVX2 打包让一对有符号半和共用一个 16 位乘数。VNNI 分成两条独立整数点积链，先合并六位权重尺度与输入倍率，再乘整数和。中间乘数最大 1008，最终仍按原块序缩放，打包尺寸未增加。
- 32 行、1024 输出、1024/2048/3072 输入，单核三轮各 31 对，输出全部逐位一致。只计打包后的计算，三轮配对时间比取中位数，AVX2 为 0.913～1.009，AVX‑512 为 0.822～0.921。计入激活编码与打包的 1024×1024 上，26/128 行 AVX‑512 的 Q5_K 比为 0.877/0.875，Q4_K 为 1.020/1.018。没有证明 Q4_K 总用时下降。
- 复算 [c83852f 严格 Q4_K](https://github.com/aiqubits/quantinfer/actions/runs/52216836231) 和 [3f9da5b BF16 融合](https://github.com/aiqubits/quantinfer/actions/runs/52215782244) 的五对同文件对标。两组都在 EPYC 9V45 上，六个形状均通过输出比对，解码均未达到 95%。严格 Q4_K 首字比为 2.636～3.090，解码比为 0.229～0.653。BF16 首字比为 1.887～3.069，解码比为 0.491～0.878。

## 单行紧凑浮点、原生 AMX 和独立复核

- F16 和 BF16 单行投影在 K 至少 64 且为 4 的倍数、输出列至少 512 且按 32 对齐时使用有序四行流式读取。AVX2 的 F16 另需 F16C。多线程按列分工，每个工作线程至多 16 KiB 对齐暂存，避免重复更新共享缓存行。两至七行仍走有序小块，融合与原生 BF16 的八行门槛不变。对标分别核验单行、尾块与多行计数。
- 本地 8370C，Qwen3‑0.6B BF16 GGUF `dda16017…fd0b1dc6`，FMA 预填充，26 输入、32 贪心输出，交替三对。旧版与候选输出、KV 和工作区相同，解码的 6272 次投影全部切换。每秒解码中位数单线程 8.622 → 8.853，双线程 8.949 → 10.389。峰值均不超过 3275844 KiB。抢占率 5.2%～18.2%，单层不同矩阵有涨有跌，仅供诊断。可用 `compact_row_stream_probe` 重测 AVX2 和 AVX‑512 两种类型及五种形状。
- [991faf8 原生 AMX](https://github.com/aiqubits/quantinfer/actions/runs/52218577394/job/161478987201) 的 128 行 QKV 逐位相等，24 个条带均命中。九对中位数，单线程 VNNI 2.954 ms、AMX 3.441 ms，双线程 1.396 与 1.644 ms，未达标。新版用 AVX‑512BW 将权重还原为 −8～7，使用有符号 tile 点积，取消每行校正和 2 KiB 暂存。绝对值上界 32 × 8 × 127 = 32512。无 BW 保留原回退。临时 ASan/UBSan 模拟 tile 与参考逐位相同，覆盖 198 个形状。仍需原生复测和整机对标。
- [3ad9641 T‑MAC 复验](https://github.com/aiqubits/quantinfer/actions/runs/52218389284) 复算三组五对均通过，26、256、2048 输入的加载耗时比分别为 0.860、0.861、0.860，首字为 1.002、1.005、0.918，解码吞吐为 1.006、1.020、0.957。2048 的解码小幅下降，仍在原门槛内。[内存专项](https://github.com/aiqubits/quantinfer/actions/runs/52218030722) 通过。
- 与 llama.cpp 的同文件五对复算中，[3ad9641 严格 Q4_0](https://github.com/aiqubits/quantinfer/actions/runs/52218034941) 在 Xeon 6973P‑C 六组解码比 1.036～1.657，首字比 1.478～2.696，未通过。[c83852f 严格 Q5_K](https://github.com/aiqubits/quantinfer/actions/runs/52216840161) 在 Xeon 8573C 六组解码比 0.240～0.554，首字比 3.352～4.854，26 双线程波动。[cbd4a2b 校准 Q5_K 整数与在线注意力](https://github.com/aiqubits/quantinfer/actions/runs/52206616792) 在 8573C 六组解码比 1.114～1.632，通过解码门槛，256 单双线程首字比 1.321 和 1.435，仍未全过。[3f9da5b F16 FMA](https://github.com/aiqubits/quantinfer/actions/runs/52215778199) 在 8573C 的 26 和 256 单线程解码比 1.162 和 1.180，双线程仅 0.633 和 0.694。2048+128 解码比 1.009，首字比 1.274。

## 有序 K 系列的 SIMD 解包与单行归约

- AVX2 与 AVX‑512F 共用整数路径的字节解包，Q4_K 和 Q5_K 每 32 个值保留各自的尺度和最小值，Q6_K 每 16 个值独立使用有符号尺度。每次投影只选择一次解码器。原生矩阵和 GGML 输出行都保留块级上界，激活仍为 F32，缩放和减法独立执行。单行 GGML 把八个输出通道的解包结果按 8×8 转置，沿 K 顺序更新 AVX2 的八个独立累加器。
- 本地 8370C，`k_output_rows_kernel_probe`，1024×1024，1、26、256 行，单、双线程。分别设置 `QUANTINFER_K_PROBE_ISA=avx2` 和 `avx512`，由 `QUANTINFER_K_PROBE_OUTPUT` 写入每个结果的原始位。两套最终输出各 1738752 个 F32 与 c83852f 一致。使用 AVX2 和 AVX‑512 直接对照每个块的标量输出，覆盖负尺度和带符号零值。
- 单独切换解包的五对中位耗时比，AVX‑512 的 18 组为 0.355～0.844。AVX2 有 17 组为 0.456～0.898，Q4_K 的 256 行双线程为 1.005。再以 SIMD 解包为基线设置 `QUANTINFER_K_PROBE_DECODE=1`，单行每组 31 次、交替九对，转置后的 AVX2 耗时比为 0.736～0.870，AVX‑512 的解包配合八列转置为 0.674～0.721。
- 同一严格 GGML Q4_K 文件 `8ab97d4d…8ed40`，双线程，贪心八个输出。与上一版单次交错诊断相比，26、256 首字分别从 917.30、6001.50 ms 降至 637.26、4121.68 ms。解码吞吐从 5.004、3.229 到 6.945、5.556 token/s。生成、工作区与 KV 一致，峰值差异不超过 420 KiB。抢占率 10.2%～14.1%，不计正式验收。
- [c83852f 工作负载矩阵](https://github.com/aiqubits/quantinfer/actions/runs/52216832048) 三种 K 数值、原生 K、GGUF、容器均通过。QIF Q4_0 26 双线程对照 3c591e6 的预填充与首字最大最小比为 1.2744，超过 1.25，矩阵未通过。该组首字比 0.443、解码吞吐比 1.348，仍须复验。
- 复算 [c83852f 严格 Q6_K](https://github.com/aiqubits/quantinfer/actions/runs/52216844375) 的 EPYC 7763 同机五对，六组解码比 0.156～0.405、首字比 2.403～3.304，未通过。[3f9da5b F32 FMA 与在线注意力](https://github.com/aiqubits/quantinfer/actions/runs/52215773916) 在 Xeon 6975P‑C 上六组解码比 1.016～1.457，首字比 1.264～2.988，仅解码门槛通过。[340cd1f Q5_K 标准质量](https://github.com/aiqubits/quantinfer/actions/runs/52219143458) 两侧均通过，严格与整数 PIQA 为 22/22 和 22/23，困惑度比 1.02459 和 1.02790。

## 原生 QIF 的 K 系列分块预填充

- 原生 Q4_K、Q5_K、Q6_K 的每块覆盖 256 个输出通道。仅在完整通道块、K 至少 64、每个工作线程平均向上取整至少八行且支持相应 SIMD 时，使用至多 16 行的查询块。每次解包 16 个相邻 K 位置，以上一窗口的 F32 部分和为起点。权重、输入和累加暂存合计每个工作线程至多 33 KiB，无全矩阵解量化。单行和非对齐通道保持原路径。
- 8370C，1024×1024，三种格式，单线程和双线程，26、256 行。独立驱动使用与 `k_output_rows_kernel_probe` 相同的输入，调用原生矩阵接口，与 GGML 输出行分开测量。相对 2a0eae5 交替五对，每对每侧三次取中位，再取五个比值的中位数。AVX2 十二组耗时比 0.328～0.801，AVX‑512 十二组 0.214～0.406。本地编译依赖的特性组合不同，数据用于诊断。正式测试驱动可设置 `QUANTINFER_K_PROBE_LAYOUT=native`，两种 ISA 各 1738752 个输出位模式与改动前一致。另测 37、64、79 个 K 位置和 2～33 行首尾块，检查解码次数与逐位输出。标量配置 27 项测试通过。
- 复算 dacb18e 标准任务。[F16 FMA](https://github.com/aiqubits/quantinfer/actions/runs/52220683841)、[BF16 FMA](https://github.com/aiqubits/quantinfer/actions/runs/52220687180)、[BF16 原生点积](https://github.com/aiqubits/quantinfer/actions/runs/52220691246) 三组严格和候选 PIQA 均为 22/23，困惑度比在 0.99961～1.00001。[校准 Q4_0](https://github.com/aiqubits/quantinfer/actions/runs/52220694915) 的严格和 VNNI 两侧均为 23/22，困惑度比为 1.13925、1.15010。[内存专项](https://github.com/aiqubits/quantinfer/actions/runs/52220698479) 通过。CI 的 dacb18e 与 2a0eae5 两台主机均未提供原生 AMX。

## T‑MAC 的原生量化轴回退与近期验收

- T‑MAC 后端优先按单个矩阵的量化轴选择存储。输入轴分块继续生成 LUT4 位平面，原生输出通道分块直接交给打包 CPU 内核。后者单列 `native_q4_cpu_calls`，不并入查表计数。外部自定义内核保留原接口。小模型的预填充、解码和显式 CPU 结果相同，开启和关闭 CPU SIMD 的 CLI 集成测试都通过。
- 本地单核，前述 TinyLlama‑1.1B 的原生 QIF `016d8ec9…ee4a4f`，26 输入和 32 输出。新旧贪心 token、KV 和工作区一致。22 层、每层七次投影，154 次预填充与 4928 次解码均命中 CPU 回退，LUT4 均为零。峰值 RSS 从 1478152 降至 991972 KiB。此轮诊断与编译等作业重叠，不用来验收计时。
- e16ba29 和 2a0eae5 原生 Q4_K 的双线程核验使用同一分片 QIF，清单 `a825a184…87cdb2b8`，逐片核对 SHA‑256。26 和 256 输入的八个贪心输出、KV 和工作区相同。26 输入单独交替五对的首字中位数 1459.83 → 464.44 ms，解码 5.490 → 5.573 token/s，峰值中位数 1278376 → 1278444 KiB。抢占与波动超限，正式矩阵待复验。
- [991faf8 扩展任务](https://github.com/aiqubits/quantinfer/actions/runs/52218579783) 校准 Q4_K 的严格与十六档整数路径均通过。PIQA 原始与归一化分别为 175/256、181/256 和 176/256、181/256，困惑度比 1.06075、1.05941。整数侧在线注意力覆盖 560896 行。[2a0eae5 Q6_K 标准任务](https://github.com/aiqubits/quantinfer/actions/runs/52221598344) 两侧 22/22，困惑度比 1.00420、1.01811。
- [dacb18e 原生 AMX 整机配对](https://github.com/aiqubits/quantinfer/actions/runs/52220694915) 在 Xeon 6975P‑C 上，校准 Q4_0 文件 `5ab343f7…eee4a631`、在线注意力与 llama.cpp `0ec4027a`，六组五对的吞吐、首字、预填充和请求均通过。复核 36 份含预热的原始记录，256 和 2048 分别命中 3136 和 25088 个 AMX 条带，26 输入及解码均保留 VNNI。六组首字比 0.720～0.948，解码比 1.231～1.869，2048+128 请求比 0.595。同机 128 行 QKV 九对中位数，单线程 VNNI 2.908 ms、AMX 3.391 ms，双线程 1.379 和 1.594 ms。独立内核仍慢约 16%，保留可选模式。
- [340cd1f Q5_K 整数在线](https://github.com/aiqubits/quantinfer/actions/runs/52219143458) 六组解码比 1.126～1.678，256 单双线程首字比 1.321、1.419，整体验收未通过。[dacb18e BF16 原生](https://github.com/aiqubits/quantinfer/actions/runs/52220691246) 的六组首字比 1.527～2.116，26 双线程解码比 0.916，其余五组解码达标。[e16ba29 双线程服务](https://github.com/aiqubits/quantinfer/actions/runs/52222563639) 主机缺所需指令集，未产生有效对照。

- 跨模型 LUT4 核验使用 [TinyLlama‑1.1B‑Chat‑v1.0 GGML Q4_0](https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/tree/52e7645ba7c309695bec7ac98f4f005b139cf465)，SHA‑256 `da3087fb14aede55fde6eb81a0e55e886810e43509ec82ecdc7aa5d62a03b556`。26、256 输入，128 分块的预填充分别命中 154、308 次，32 输出的解码各命中 4928 次。输出元素全部由 AVX‑512F 十六列查表完成，无 CPU 回退。与旧程序同一份 GGUF 比对生成序列、KV 和工作区均相等。两种 TinyLlama 文件的量化轴和数值不同，结果只在各自文件内部核对。

### AVX2 Q4_0 整数路径与跨格式复核

- 新增显式 `--q4-activation-q8-avx2`，保留原来的严格默认与 VNNI 专用选项。每个 32 元素块的 Q8 舍入与 VNNI 一致。AVX2 对 16 个输出分两组，八次相邻乘积对的累积绝对值至多 30480，扩至 32 位后扣除零点。极值、奇数行尾、不同输出宽度、输入维度错误、单线程和双线程分组均已检查。每阶段分别核对 AVX2、VNNI 与严格计数，禁止以回退代替候选。
- Xeon 8370C，双线程，校准 Qwen3 GGML Q4_0 `5ab343f7…eee4a631`。26 和 256 输入分别验证 980、1176 次投影，预填充和随后四步的各 759680 个 logits 与 28 层 K/V 相对 VNNI 逐位一致。另启用在线注意力，每组八个贪心 token、KV 和工作区相同。共享机存在抢占，仅核验结果。校准公开任务与外部对标独立验收。
- 951e27e 的 TinyLlama GGML 延伸至 1920 输入、32 输出。与之前程序的贪心输出、KV、工作区一致。2310 次预填充投影和 4928 次解码投影全部为 AVX‑512F 查表。原生 QIF 的 CPU 回退仍单列。
- dacb18e 的 [F16 FMA](https://github.com/aiqubits/quantinfer/actions/runs/52220683841) 和 [BF16 FMA](https://github.com/aiqubits/quantinfer/actions/runs/52220687180) 分别在 Xeon 6975P‑C 和 8573C 完成六组五对并复核各 36 份原始报告。相对 llama.cpp 的解码吞吐为 0.997～1.498、1.066～1.534 倍，26 输入双线程首字比为 1.431 和 1.320。解码均达标，整请求仍有差距。
- 2a0eae5 的 [Q6_K VNNI 在线组合](https://github.com/aiqubits/quantinfer/actions/runs/52221598344) 在 Xeon 6975P‑C 六组五对均通过，首字比 0.784～0.989，解码比 1.482～1.886。严格 [Q4_K](https://github.com/aiqubits/quantinfer/actions/runs/52221584699)、[Q5_K](https://github.com/aiqubits/quantinfer/actions/runs/52221588724) 在 8573C 仅有一组和两组解码达标，严格 [Q6_K](https://github.com/aiqubits/quantinfer/actions/runs/52221592980) 在 EPYC 7763 六组解码比仅 0.316～0.649，双线程两组短输入另有波动。严格输出行仍须降低反量化与归约成本。

### 显式 AVX2 Q4_0 服务路径

- 服务端的 `--q4-activation-q8-avx2 NAME` 绑定单个固定模型，要求每层七个 GGML Q4_0 投影。禁止两个整数选项并用。HTTP 驱动核验同一提交与模型的校准质量配对，只有对应的 AVX2 或 VNNI 证据可用于该模式。预热和计时均按批次实际合并序列数计算应有的投影数，缺计数或混入其他路径即失败。
- Xeon 8370C，两个推理核与一个独立客户端核。用同一校准 GGUF `5ab343f7…eee4a631` 逐个启动 llama.cpp `0ec4027a`、AVX2 和 VNNI 服务。26、256 输入各测单路串行和四路并发，每组四请求、每请求八个输出，48 个请求的 token 在各自输入内相同。两种整数模式都开启在线注意力。AVX2 在两种长度的串行请求分别命中 6272 和 7056 次，四路合批后为 1764 和 3136 次，严格与 VNNI 均为零。此轮验证真实请求和调度，未做五对计时。
- 001cc41 的单请求补测至 2048 输入。有序注意力下 AVX2 和 VNNI 各覆盖 3920 次投影，预填充及四步解码的 759680 个 logits 和 28 层 K/V 逐位相同。在线注意力下各自的 3136 次预填充和 1568 次解码投影通过阶段检查，八个生成 token、KV 和工作区一致，KV 分配为 473432064 字节。抢占率超过 10%，不作为耗时证据。

## 原生 QIF 单行 K 投影

- Q4_K、Q5_K、Q6_K 的单行投影在原生量化轴上每 256 个输出为一块。AVX2 和 AVX‑512F 把还原的浮点权重直接乘以当前输入，再累加到输出，省去每块 1024 字节的中间写回和重读。乘法、加法分别舍入。非完整输出块、无指令集支持或多行保留原路径。
- Xeon 8370C，1024×1024，每进程 31 次，七对交替测量的中位数时间比分别为 AVX‑512 单线程 0.475、0.507、0.415，双线程 0.687、0.638、0.730。AVX2 单线程 0.699、0.679、0.692，双线程 0.975、0.829、0.853。各轮六组的 6144 个浮点输出逐位相等。另用 257 项输入、1/3/9 个输出块和 1/2/4 个请求线程对照标量。双线程 AVX2 抖动较大，仍需整机计时。
- 26 和 256 输入的原生 Q4_K 包清单 `a825a184…87cdb2b8` 和 24 个数据分片均通过 SHA‑256 核对。每次八个贪心输出、KV 与工作区相同。原生默认未改动 GGML 输出行的量化轴。
- [e16ba29 工作负载](https://github.com/aiqubits/quantinfer/actions/runs/52222558838) 的基线、容器、GGUF、原生 K 和三种 K 数值检查全部通过。[991faf8 校准 Q4_K 在线](https://github.com/aiqubits/quantinfer/actions/runs/52218579783) 使用 AVX‑512 VNNI，六组五对均通过，首字比 0.702～0.975，解码比 1.265～1.628。复核 36 份原始报告。
- [001cc41 的 AVX2 Q4_0 标准质量](https://github.com/aiqubits/quantinfer/actions/runs/52225075521) 通过。严格与 AVX2 整数路径 PIQA 均为 23/22，困惑度比分别 1.13925、1.15010。其余算子使用主机 AVX‑512，在线注意力覆盖 68320 行。[9780a5e 双核长输入 VNNI 服务](https://github.com/aiqubits/quantinfer/actions/runs/52225741016) 缺所需指令，未产生验收结果。
- [951e27e 的 T‑MAC](https://github.com/aiqubits/quantinfer/actions/runs/52223880404) 相对固定 3896189，26 和 256 通过，2048 输入的首字比 0.917、加载比 0.823，解码耗时比 1.114、吞吐比 0.898，未通过。Xeon 6973P‑C 上五次测量方向一致，抢占为零。解码 6272 次投影均为 AVX‑512 十六列查表。长输入解码需要优先复验。

## 连续 F32 KV 的分组解码

- 针对 16/8/128、1～2 个工作线程、可见长度 1024～4096 的单 token 解码，每个任务按 32 个位置访问相邻四个 KV 头，减少跨 4 KiB 行反复读取的开销。每个查询头独立对全部可见历史归一化。值累加从上一块最后一项继续，保持有序算术。分数栈缓冲上限由每个工作线程 32 KiB 增至 128 KiB，不增加堆分配或持久 KV。长度越界、更多线程、紧凑和分页 KV 沿用原路径。
- 本机 Xeon 8370C 单核，交替九对、运行五轮，每轮比较完整一层并检查逐位一致。1024、1025、1536、2048、2049、2080、3072、4096 个可见位置的线程 CPU 耗时比中位数，AVX‑512 为 0.844、0.860、0.778、0.743、0.720、0.725、0.641、0.775，AVX2 为 0.774、0.793、0.727、0.641、0.696、0.727、0.547、0.754。仅降低预取起点未稳定获益，未采用。
- CLI 将实际分组解码层数单列为 `grouped_gqa_rows`。T‑MAC 的 2048 输入和 32 输出必须覆盖 896 次分组解码，26 和 256 输入不得命中。保留原有查表、逐 token、内存、计时稳定性和吞吐门槛。[9780a5e 双核 AVX2 HTTP](https://github.com/aiqubits/quantinfer/actions/runs/52225737073) 通过标准质量，运行器只提供两个物理核，缺独立驱动核，未产生性能结论。
- f9962cf 原生 QIF Q4_K 双线程，26 输入和 32 输出交替五对，相同文件和输出。解码中位数 5.867 → 8.118 token/s，首字中位数 463.54 → 447.10 ms，峰值 RSS 中位数 1278396 → 1278428 KiB。最大抢占率 10.66%，首字波动超限，作为诊断。

- Qwen3‑0.6B、校准 Q4_0、双线程、在线注意力，分别启用显式 AVX2 与 VNNI 投影。26、256、2048 输入各生成八个 token，和 001cc41 对照，生成、KV、工作区与共享输出头字节数一致。两种投影在 2048 输入均记录 224 次分组解码，在较短输入记录零次。2048 输入的峰值 RSS 分别为 2404052 与 2404004 KiB。编译与部分样本重叠，不采信本轮测速。

## AVX2 整机对标、分页稳定性与长输入复核

- 001cc41 的[强制 AVX2 扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52225080057)通过。两侧各有 560896 个在线查询行。严格与整数的 PIQA 两种计分分别为 174/183 与 176/186，困惑度比为 1.12708 和 1.13175。
- [同模型 CPU 配对](https://github.com/aiqubits/quantinfer/actions/runs/52225075521)使用 Xeon 6975P‑C，QuantInfer 的 Q4_0 投影显式指定 AVX2，其他算子与 llama.cpp 使用宿主机能力。复核了 36 份原始记录。六组五对所有生成相同，解码比 1.176～1.880。26 和 2048 输入均通过。256 输入单/双线程首字比 1.322/1.445，双线程整请求比 1.207，未通过。双线程预填充中四类投影合计占 80.8%。
- 9780a5e 的[分页服务](https://github.com/aiqubits/quantinfer/actions/runs/52225733124)通过。每页 32 token，四并发 332 个请求含 83 次断连，资源全部回收。连续和分页对照 82 轮，512 token 在途流经加载失败和成功两次切换后逐位一致。
- 本地 9780a5e，Xeon 8370C，双线程 HTTP 与独立客户端核，校准 Q4_0、AVX2 整数投影与 llama.cpp 0ec4027a。26 单路、26 四并发、256 单路、256 四并发各五对，生成一致。吞吐比分别为 1.233、0.986、1.135、1.113，P95 首字比分别为 0.850、0.846、0.790、0.692，P95 后续每 token 时间比分别为 0.752、0.897、0.812、1.009。四组均有 CPU 抢占超限，后三组另有批耗时波动，保留为诊断。
- c539337 的[堆内存审计](https://github.com/aiqubits/quantinfer/actions/runs/52227528217)通过。32 行长预填充两次峰值 471907488 和 472203488 字节，计划上限 474981632 字节。

## 严格 GGML 单行 K 投影的字节转置

- Q4_K、Q5_K 和 Q6_K 在单行、完整 16 列组上直接转置解包后的字节，在点积前才展开成 FP32。AVX2 分两次处理各八列，AVX‑512F 一次处理十六列。每列按输入顺序独立累加，保留原来的乘、减和加舍入，消除八行共 8192 字节的浮点临时数组。保留不完整组、其他 ISA 和多行的原路径，不改变驻留格式与显式整数算法。
- 相对 c539337，Xeon 8370C，1024 × 1024 输出行，七对交替、每侧 31 次。每次执行均核对 6144 个结果位模式。顺序为 Q4_K、Q5_K、Q6_K，AVX2 单线程耗时比 0.787、0.754、0.551，双线程 0.792、0.768、0.552。AVX‑512F 单线程 0.642、0.724、0.697，双线程 0.684、0.750、0.765。对 256～1024 内维、16～64 列、1/2/4 线程另做标量逐位对照，包含 40 列回退。整机门槛单列。

## 分组解码的 T‑MAC 复验

- c539337 的[常规 CI](https://github.com/aiqubits/quantinfer/actions/runs/52227521377)和 [T‑MAC 五对复测](https://github.com/aiqubits/quantinfer/actions/runs/52227524220)通过。在 Xeon 6975P‑C 单核上对照固定 3896189，复算 26、256、2048 输入各 32 输出的原始数据，首字比分别 0.994、0.996、0.917，解码吞吐比分别 1.053、1.060、1.295。三组峰值 RSS 比均小于 1.001。
- 2048 的预热与五次实测都记录了 896 次分组解码，较短输入都没有命中。这次复测关闭 951e27e 在该规格下的解码回归。跨模型 TinyLlama 计时仍单列。

## AVX2 整数投影复用两半输出的激活广播

- 每 32 个输入只遍历一次 16 列 Q4_0 面板。左右各八个独立输出共用四字节广播，按块保留各自的整数和、零点修正与浮点尺度。新增两半采用相反极值、不同尺度、跨块交换的逐位测试。微基准 `ggml_panel_probe` 覆盖显式 AVX2 并输出内核名。
- Xeon 8370C 对照 f2cfca8，在同一核上交替 11 对，每次 15 个线程 CPU 时间样本。1024 × 256、1024 × 1024、1024 × 3072、3072 × 1024 各覆盖 1～4 行，52480 个输出逐位相同。一至四行各自耗时比范围为 0.721～0.861、0.704～0.919、0.874～0.962、0.928～0.953。256 输入整机首字差距是否缩小由独立配对判定。
- f2cfca8 与 c539337 的严格 Q4_K 复核使用相同 GGUF `8ab97d4d…10f8ed40`、双线程、26 和 256 输入各生成八个 token。输出、KV、工作区与共享输出头字节数一致，峰值 RSS 差分别为 −132 和 −500 KiB。抢占超限，只作正确性复核。

- f2cfca8 与本轮校准 GGUF `5ab343f7…eee4a631`、在线注意力、显式 AVX2、双线程，26、256、2048 输入各生成八个 token。预填充分别命中 196、392、3136 次 AVX2 投影，解码均为 1568 次。生成、KV、工作区相同。实测有抢占和后台编译，耗时不作判定。

## 区分紧凑 KV 与 F32 的解码执行记录

- [c539337 的 F16 KV 专项](https://github.com/aiqubits/quantinfer/actions/runs/52227532579)数值测试通过，原脚本误将 F32 的 `grouped_gqa_rows` 作为两侧公共字段。现按线程数、存储类型和每个解码步的可见前缀独立推导。F32 在 1024～4096 行且不超过两线程时应记录每步 28 层。F16 和 Q8_0 不应出现该字段。其他算子记录仍逐项比较。
- 复核固定协议哈希及三对原始报告的 CLI、模型哈希和指标。F32 每组均为 112 行，F16 均不分组。按原门槛重算通过，F16 相对 F32 首字 1.045、解码耗时 1.089、解码吞吐 0.919、峰值与驻留 RSS 0.909。保留原失败记录，新运行单列。
- 同 GGUF 比较和 T‑MAC 复用计数逻辑，覆盖进入与离开分组区间、线程上限、计数缺失或错报。严格 GGML 历史对照 968f70f 在该功能引入前，仍要求其分组计数为零。

## 多 NUMA 的独跑与并跑对照

- 服务压测新增显式 `--numa-scaling-pairs`，沿用 `--numa-nodes` 和 `--numa-threads` 固定每个节点的服务核与独立客户端。逐节点独跑与全节点并跑交替，每一对保留原始记录、全体实际重叠时间、各节点吞吐与 TTFT、TPOT、整请求 P95/P99 比值。并跑总吞吐除以各节点独跑吞吐之和得到效率。可选 IMC 计数覆盖两个阶段。
- 两节点模拟验证交替顺序、时间重叠、聚合分母及各节点尾延迟。绑核、服务线程数、页大小或并发度不一致，以及无效计时均被拒绝。当前主机仅有节点 0，双节点命令在预检阶段明确拒绝，没有生成性能报告。实机调度、内存带宽和扩展效率仍待验收。

## AMX 的整数点积与浮点累加交错执行

- 在现有 32 块窗口中，先发出当前块的 `TDPBSSD`，用 AVX‑512 处理上一块的缩放与累加，再将当前块写入同一个 16 × 16 临时区。每个窗口单独处理末块，保持输入次序和两乘一加的独立舍入。没有额外权重副本，仍需显式启用 AMX 构建。
- Xeon 8370C 不提供 AMX。GCC 优化构建的循环体中确认点积与写回之间存在向量计算，没有融合乘加。用整数参考模拟 tile 指令，覆盖 1～129 个块和 16～144 列共 198 种形状，浮点结果逐位相同。AMX 构建 108 个非忽略测试通过，单、双线程分组都回退到 3 次 VNNI，未报告原生样本。新增 2、63、65、96 块的边界对照，原生吞吐仍需实机数据。

## 浮点投影尾部的权重复用与严格 K 整机复核

- 浮点投影的最后五到七行过去按四行加剩余行再读取两次权重。达到原有分组行数时，每 64 个输入复用刚访问的权重。保留原累加顺序与完整组、短尾调度。AVX‑512 支持独立五、六、七行寄存器块，AVX2 分四行和尾部执行。累加到非零输出、非 64 倍数内维、严格与 FMA 路径均有逐位测试。原生 BF16 指令仍需相应硬件。
- 873cf04 对照，Xeon 8370C，26 输入，四种 K × N 为 1024 × 1024、1024 × 3072、2048 × 1024、3072 × 1024。按后端切行，交替 15 对重复两轮，各形状比值取中位数。双线程每个任务 13 行，AVX‑512 的严格 F32/F16/BF16 耗时比为 0.639/0.788/0.884，FMA 为 0.641/0.751/0.752。AVX2 的 F32 为 0.885，FMA 三种为 0.861/0.947/0.911。AVX2 严格紧凑格式沿用四行调度。单线程分 16 与 10 行，未启用新尾部路径，实测比值 0.913～1.053。均与各自原算子逐位相同。
- f9962cf 的[工作负载矩阵](https://github.com/aiqubits/quantinfer/actions/runs/52226676792)七项通过。f2cfca8 的严格 [Q4_K](https://github.com/aiqubits/quantinfer/actions/runs/52229551735) 与 [Q5_K](https://github.com/aiqubits/quantinfer/actions/runs/52229556761)各复核 36 份记录，均稳定且输出与 llama.cpp 一致。Xeon 6975P‑C 的 Q4_K 六组中三组解码达标，2048 的两组吞吐为 1.596、1.670 倍。EPYC 9V45 的 Q5_K 仅 2048 两组通过，短输入解码比 0.469～0.618。所有规格的预填充仍慢于对照。
- [c539337 的长输入复测](https://github.com/aiqubits/quantinfer/actions/runs/52227537282)在完成 26、256 各单/双线程与 2048 双线程八输出后取消。这五组通过，2048 长输出和 4K、8K 未完成。

## AVX‑512 严格 K 投影的 32 行复用

- GGML 的 Q4_K、Q5_K、Q6_K 预填充每个 K 块向两组十六个 token 广播同一权重，每列分别累加。工作线程的尾部不超过 16 行时仍使用原有内核。完整组每 32 行只需解包一次，保留 AVX2、标量和单行路径。每个大块临时输入、权重、累加数组合计 41 KiB，原小块为 24.5 KiB，无新增常驻副本。
- Xeon 8370C，1024 × 1024 输出行投影，七对交替、每侧三次，逐位一致。相对于 16 行内核，256 输入单线程耗时比依次 0.729、0.817、0.878，双线程 0.874、0.779、0.889。26 输入单线程为 0.890、0.953、0.701，双线程切为 16 和 10 行，未启用新内核。不同 K 长度另以 1024 和 3072 逐位核对。
- 单行对照每侧 31 次，双线程首轮七对耗时比 1.064～1.134，改用 CPU 1、2 独立复测 21 对为 0.881～0.986。该路径不调用 32 行内核，计时波动大，不计解码收益。

## 4K 以上连续 F32 KV 的分组解码

- 16/8/128、至多两个工作线程的分组区间扩至 1024～32768 个可见位置。超过 4096 时将八个独立头的分数堆分配合为两个任务，每层累计分配的浮点数不变。32K 时每个活动线程的分数堆峰值由 256 KiB 增至 1 MiB，两线程已在原有 16 行预算内。补测 4096、4097、32768、32769 单行预算和两种边界的执行记录，更多线程、分页和紧凑 KV 仍走原路径。
- Xeon 8370C，4097、4224、8193、8320、16385、32768，AVX‑512 和 AVX2，各十一对交替，逐位一致。单线程 CPU 耗时比分别 0.592～0.768、0.534～0.719，双线程墙钟耗时比 0.627～0.861、0.508～0.798。只计解码内核。
- 47741f7 对照，双线程、校准 Q4_0、VNNI、在线注意力，4096 和 8192 输入各生成八个相同的 token。工作区、KV 容量与分配一致，分组计数均由 0 变为 224。峰值 RSS 分别为 2404476 → 2403788、2540984 → 2540444 KiB。单对诊断中 8K 首字从 123.32 秒增至 140.22 秒，受编译重叠及 9.45%～11.68% 抢占干扰，不能推断整机收益，需独立配对。

## 独立复核的性能与内存结果

- [1c8a336 服务专项](https://github.com/aiqubits/quantinfer/actions/runs/52230970899)通过。页长 32，57 轮共 228 个请求和 57 次断连，资源全部归还，分页与连续对照及热重载通过。未覆盖多 NUMA 实机。
- [80244fc 的 F16 KV](https://github.com/aiqubits/quantinfer/actions/runs/52230725992)三对通过。核验原始记录，首字、解码吞吐和峰值 RSS 比值为 1.040、0.867、0.909。
- [80244fc 的 Q8_0 KV](https://github.com/aiqubits/quantinfer/actions/runs/52230730810)通过。核对冻结协议、模型、CLI 和六份原始数据，F32 的分组计数为 112，Q8_0 为 0。相对 F32 的首字、解码吞吐、峰值和驻留 RSS 比值为 0.978、1.199、0.839、0.832。
- [f2cfca8 的严格 Q6_K](https://github.com/aiqubits/quantinfer/actions/runs/52229561355)在 EPYC 7763 上六组均稳定，解码吞吐为 llama.cpp 的 0.411～0.902，预填充耗时比 1.611～2.629，未通过。
- [47741f7 的 AVX2 校准 Q4_0 在线注意力](https://github.com/aiqubits/quantinfer/actions/runs/52230388694)在 EPYC 9V45 上通过标准质量。核验两组实验各 36 份原始报告的模型哈希和算子命中。AVX2 在 26 输入单、双线程和 2048 输入长输出达标，256 输入单、双线程首字比分别 1.103、1.328，2048 短输出稳定性不足，整体验收未过。
- 873cf04 的原生 AMX 对照与 7bb4e6e 的原生 BF16 点积第二次调度仍缺指令集。保留待验收，不使用回退计时。

## 连续 F16 KV 的寄存器转换与预填充

- 单 token 解码把八个半精度键直接转换、转置后供两个查询头点积，值向量在累加时转换。键和 AVX2 值要求 F16C，AVX‑512F 值使用原生转换。保留不足八行的短输入、分块续算和缺少指令时的原转换。八个头、正负次正规数、负零、尾行和跨块累加同显式展开逐位一致。模拟关闭 F16C 分派的 28 组核对通过，未以此替代无 F16C 硬件验证。
- Xeon 8370C，256～16385 位置单层逐位对照，各十一对交替。单线程 CPU 耗时比 AVX‑512 为 0.327～0.536，AVX2 为 0.433～0.570。双线程墙钟比为 0.356～0.482、0.445～0.580。8～255 位置的短输入复核比值为 0.301～0.924。
- AVX‑512 预填充对至少 32 行且按 8 对齐的块使用八行内核。其余块保留四行及单行尾部。每个工作线程最多保留 16 行分数，内存计划和专项分别核对预算、实际分派和分配量。单核、七组轮换中，32 行输入在 512、1024、2048 个可见位置的中位耗时比分别为 0.627、0.615、0.599。未采用短输入出现退化的 AVX2 扩大分组方案。
- 对照 751a9e5 的同机双线程 Qwen3‑0.6B 校准 Q4_0、VNNI、F16 KV，26、256、2048 输入分别检查八个生成 token、KV 容量、实际分配与解码工作区，均一致。后两组各 7168、57344 行预填充命中宽内核，预填充工作区由 14720、129024 变为 29184、258048 字节。三组峰值 RSS 差不超过 396 KiB。编译重叠、抢占率高，不计整机速度。
- [f2cfca8 的七项工作负载](https://github.com/aiqubits/quantinfer/actions/runs/52229547164)通过。7bb4e6e 的 [F32 FMA 在线](https://github.com/aiqubits/quantinfer/actions/runs/52232217403)、[F16 FMA](https://github.com/aiqubits/quantinfer/actions/runs/52232203241)、[BF16 FMA](https://github.com/aiqubits/quantinfer/actions/runs/52232208014)标准质量复核通过。三种候选的困惑度比分别为 0.99999980、0.99999955、1.00000056。

## Q8_0 KV 的八行预填充

- 以每位置 32 个物理块寻址，和 F16 一样在 AVX‑512 上为至少 32 行且能按 8 整分的块分配 16 行分数，最多两个工作线程。继续按头展开，保留 Q8_0 的原始存储布局和解码路径。对截断行拒绝分派，用未来位置的 NaN 尺度检查八种可见边界及有序累加。CLI 和服务端的警告改为说明精度风险，移除旧版的失败结论。当前版本的公开质量仍需独立复测。
- Xeon 8370C，单核七对交替，32～128 行预填充对照 AVX2，逐位一致。32 行、512/1024/2048 个位置的内核 CPU 耗时比分别为 0.332/0.354/0.283。4096 个位置及 64 行的比值为 0.386。
- 9b17543 同机对照，校准 Q4_0、VNNI、Q8_0 KV、双线程，26、256、2048 输入各生成八个相同的贪心 token，KV 和解码工作区保持一致，峰值 RSS 差不超过 204 KiB。后两组实际命中 7168、57344 行，预填充工作区分别为 29184、258048 字节。编译重叠及 11% 以上抢占，整机速度不作验收。
- [751a9e5 内存审计](https://github.com/aiqubits/quantinfer/actions/runs/52234048248)通过。复核 [eb6a2c6 严格 Q5_K](https://github.com/aiqubits/quantinfer/actions/runs/52232863719)共 36 份原始报告，EPYC 9V74 上六组均稳定，预填充耗时比 3.142～3.987，解码吞吐比 0.459～0.897，均未过线。[7bb4e6e 原生 BF16](https://github.com/aiqubits/quantinfer/actions/runs/52232212618)第三次调度通过标准质量，原生点积困惑度比 0.999615，性能单列。873cf04 的第三次 AMX 整机对照仍缺少 amx_tile。

## TinyLlama 两项独立的同机复测

- 增加只在 main 手动触发的 [TinyLlama CPU 专项](../../.github/workflows/tinyllama-cpu.yml)。独立输出头固定 a0ee4fb 为对照，核验原始配置和权重、转换后的 QIF 哈希、相同输出、KV 及 125 MiB 权重节省。要求加载后 RSS 降低，保留每个新进程的文件页计数、抢占率与五对原始指标。对历史冷读重放正确识别了两侧抢占和候选解码波动，未改判。
- 本地用 617093f 的 CLI 核对同一 QIF。八个输出与原对照相同，独立面板预填充一次、解码八次，权重估计为 999137280 字节。T‑MAC 同机配对沿用 3896189，以固定哈希的独立 GGUF、22 层、32/4/64 头型、26/256/1920 输入核验。重放既有六份报告，查表、输出、KV 与工作区一致，仍需独立进程五对计时。

## 紧凑浮点投影与在线注意力的组合门槛

- [F16 FMA](https://github.com/aiqubits/quantinfer/actions/runs/52232203241)、[BF16 FMA](https://github.com/aiqubits/quantinfer/actions/runs/52232208014) 和 [F32 FMA 在线](https://github.com/aiqubits/quantinfer/actions/runs/52232217403)各核验 36 份 7bb4e6e 的 CLI 报告，均为 EPYC 9V74，六组稳定。解码各有三组过线，26 输入均未过线。首字耗时比分别为 1.188～1.597、1.963～2.190、1.189～2.417。前两种使用有序注意力，2048 输入的预填充中 GQA 占 43.6% 和 43.4%。F32 的在线组合为 15.1%，跨精度不能直接归因。
- F16 FMA、BF16 FMA、原生 BF16 点积均可在 main 上显式选用在线注意力进行质量配对。控制侧始终有序，候选侧须同时命中所选算术和在线注意力，继续核对同提交、同 GGUF 的预填充、解码和常驻量。默认行为不变。合成 26 个输入、每块 12 个 token，AVX‑512 FMA 的 14 次投影、16 个在线查询和一次解码检查通过，缺少原生 BF16 时显式拒绝。尚未通过整机门槛。
- 严格 Q4_K、Q5_K 的两组相邻子块共享字节转置原型在单核 21 对交替中逐位一致，但 AVX‑512 的 Q5_K 在 1024、3072 两种输入宽度的耗时比为 1.093、1.112，未采用。

### TinyLlama 独立输出头冷读与校准 Q4_0 复核

- [bbc9b2c 独立输出头配对](https://github.com/aiqubits/quantinfer/actions/runs/52236410856) 在 Xeon 6975P-C 上相对 `a0ee4fb` 复算通过。12 次新进程的原始报告和散列均已核对，模型初始缓存页与 steal 均为零。载入中位数 2375.184 → 2422.519 ms，常驻 RSS 1120492 → 992416 KiB（−11.43%），峰值 RSS 1121588 → 993784 KiB，TTFT 960.184 → 963.941 ms，解码 7.1975 → 7.5927 token/s。独立权重减少 125 MiB，输出检查通过。
- [873cf04 在线注意力与校准 VNNI](https://github.com/aiqubits/quantinfer/actions/runs/52231395458) 在 Xeon 6975P-C 上对比同 GGUF 的 llama.cpp `0ec4027a`，复核 48 份原始报告，8 组各 5 对全部通过。按 26 单/双线程、256 单/双线程、双线程 2048 输出 8/128、4096 和 8192 输出 8 的顺序，TTFT 比为 0.736/0.909、0.756/0.914、0.709/0.708、0.611、0.513，解码吞吐比为 1.576/1.200、1.616/1.258、2.252/2.432、2.239、2.519。这一版本还没有将四头分组扩展到超过 4096 的上下文。
- [617093f 内存审计](https://github.com/aiqubits/quantinfer/actions/runs/52236182377) 通过。

### 压缩 KV、单核 HTTP 与原生 BF16 的独立复算

- [9b17543 F16 KV](https://github.com/aiqubits/quantinfer/actions/runs/52235382445) 在 Xeon 6973P-C 单核复核三对原始记录。相同 F32 权重下，KV 由 470679552 减至 235339776 字节，TTFT 比 0.802、解码吞吐比 1.044、峰值 RSS 比 0.909。
- [617093f Q8_0 KV](https://github.com/aiqubits/quantinfer/actions/runs/52236173225) 在 EPYC 9V45 单核复核三对，KV 由 470679552 减至 132378624 字节，TTFT 比 0.723、解码吞吐比 1.298、峰值 RSS 比 0.839。两组均通过各自的协议散列、输出、英语 EOS 和性能门槛，跨机器数字不用于比较两种压缩格式的优劣。
- [47741f7 显式 AVX2 激活与在线注意力](https://github.com/aiqubits/quantinfer/actions/runs/52230392783) 在 2048 token 单服务核与独立客户端下，相对同 GGUF 的 llama.cpp `0ec4027a`，五对单路和四路吞吐比分别为 1.353 和 1.432，首字 p95 比 0.756 和 0.689，逐 token p95 比 0.446 和 0.966。原始 HTTP 样本重算均通过。
- [7bb4e6e 原生 BF16](https://github.com/aiqubits/quantinfer/actions/runs/52232212618) 的 EPYC 9V45 复核中，36 份执行报告和 GGUF 散列一致，26 token 双线程解码比 0.926，未达到 0.95。其余五组解码通过，六组首字比 1.540～1.784。保留未通过结论，另行检验与在线注意力的组合。

### AVX‑512F 严格 Q5_K 的 16 输出面板

- 直接从 GGML 的 176 字节块读入原始半精度尺度，先应用 RoPE 通道置换，再将 16 个输出的同一组字节交错存放。每组的 2880 字节与 16 个普通内存块相等。解码每个向量并行计算 16 个输出，预填充按 16、32 或 64 行转置输入，每次只展开一个 256×16 块。按 K 顺序单独乘、减、加。整数激活、原生权重、非完整输出组和 AVX2 维持原路径。切换后端可以逐字节还原普通块。
- Xeon 8370C 单线程原型对比旧严格内核。K=1024 和 3072 的单行耗时比分别为 0.601 和 0.658，各 9 对全部更快。64 与 128 行预填充各 15 对，耗时比 0.973～1.004。运行时覆盖 1～129 行共 15 个边界、单/双线程、非整组回退和 RoPE，还原的块与常规加载相同，输出与标量逐位相同。拒绝非有限尺度。
- Qwen3-0.6B 双线程 GGUF SHA-256 `bad6ff7bc23fcffbb2408d845b2fc2705147d6993da1872b4ebb6d98396e1130`，相对 617093f 的 26、256 输入各一对，8 个生成 token、KV 和工作区逐项一致。实测预填充 5096 和 50176 投影行、解码各 1568 行，峰值 RSS 比接近 1。TTFT 比 0.815 和 0.866，解码吞吐比 1.578 和 1.393，载入比 0.747 和 1.147。steal 10.97%～23.10%，仅作功能复核，未认定整机提速。
- 发布构建 213 项 Rust 测试、114 项基准脚本测试和 25 项一致性脚本测试通过。专项另行验证校准成对质量、未校准严格 Q5_K 的同 GGUF 五对对标以及工作负载矩阵。

### 低精度 KV 扩展质量及在线组合复核

- [617093f 的扩展 KV 配对](https://github.com/aiqubits/quantinfer/actions/runs/52236177581) 在 AVX2、单线程、同校准 Q4_0 文件上复核通过。F32 和 Q8_0 KV 的 PIQA 都是 174/256，独立参考为 183/256。两种 KV 相对参考的困惑度比为 1.12708 和 1.12805，Q8_0 相对 F32 为 1.000857。该扩展结果覆盖 AVX2，AVX‑512 的逐位核对和独立进程性能另有记录。
- [751a9e5 的校准 Q4_0 与在线注意力](https://github.com/aiqubits/quantinfer/actions/runs/52234043452) 在 EPYC 9V74 上复核首轮 48 份报告。7 组通过，8192 输入首字比 0.568、解码吞吐比 2.678，但 llama.cpp 的五次解码最大最小比 1.2847 超过 1.25。QuantInfer 为 1.0674。保留该轮失败并仅重跑对标作业。
- 1112a43 的三组紧凑浮点与在线注意力标准质量均通过，候选各覆盖 68320 行。[BF16 FMA](https://github.com/aiqubits/quantinfer/actions/runs/52237053269) 在 Xeon 6973P-C 上通过六组解码，26 输入单线程和双线程首字比 1.169 和 1.116，仍超出 1.10。另四组首字比 0.735～0.900。[BF16 原生点积](https://github.com/aiqubits/quantinfer/actions/runs/52237059523) 在 EPYC 9V45 上双线程 26 输入解码比 0.943，未达 0.95，六组首字比 1.131～1.645。以上均复核了五对和预热阶段的模型及物理路径。
- [b19f941 x86 CI](https://github.com/aiqubits/quantinfer/actions/runs/52239399709) 工作流最终取消。已完成的 AVX2、AVX‑512 和两种 VNNI 通过，AMX 面板计数为零，仅验证了回退。

### 共享严格 Q4_K 和 Q5_K 面板并减少预填充转置

- GGML 的 Q4_K 不存储第五位，按 144 字节输入块读取，16 输出常驻 2368 字节。Q5_K 仍按 176 字节输入，常驻 2880 字节。两者共用 16 通道面板、后端切换还原、逐阶段投影行检查和公开任务计数。预填充同时展开两个半字节，完整分块的中间和保留在原输出缓冲区，最后才转置。未增加堆缓冲区。
- 二进制半精度尺度、六位倍率与五位编码相乘，最多 22 位有效数字，在 F32 可精确表示。用融合乘减只对减法舍入，激活乘法和 K 方向累加保持分离。极值、次正规数、正负零、通道置换、切换后端及 15 个行边界逐位通过。发布构建 214 项 Rust 测试、114 项基准及 25 项一致性脚本测试通过。
- Xeon 8370C 单核，K 为 1024、3072，N 为 1024，每个形状 31 对交替，按线程 CPU 时间对比 b19f941 的内核。Q4_K 单行耗时比为 0.526、0.516，均 31/31 更快，13、26、32、64、128 行预填充比 0.906～1.024。Q5_K 单行比为 0.797、0.830，预填充比 0.897～1.002。
- Qwen3-0.6B 严格 Q4_K 和 Q5_K 双线程整模型 26、256 输入各 8 个生成 token、KV 和工作区与改动前一致。Q4_K 的 26 输入共五对，TTFT 中位数 581.14 → 606.94 ms，解码 7.92 → 10.61 token/s，常驻 RSS 568640 → 568216 KiB。两侧解码最大最小比 1.58 和 2.28，steal 均超限。保留短输入延迟风险，等待稳定整机对标。

### 在一次前向计算中复用可用线程数

- 本地发布构建 215 项 Rust 单元测试和 7 项服务测试通过，114 项基准脚本、25 项一致性脚本及 Clippy 通过。线程上限测试还分别绑定一个和两个 CPU 运行通过。

- Qwen3 和 Llama 每次执行解码层或预填充分块时，CPU 后端按调用线程当前的亲和性、配额和配置确定并行度。局部句柄只交给这一轮解码层，下一批次、新分块、嵌套调用和显式调整线程数都会重新确定上限。单线程不查询系统，独立调用算子仍读取实时上限，其他后端默认沿用原逻辑。
- Xeon 8370C，双线程，Qwen3-0.6B，校准 GGML Q4_0，VNNI、在线注意力与 F32 KV。以 `1508577` 为对照，单独记录 26 输入和 8 输出的系统调用。两次进程的 `sched_getaffinity` 总数分别为 2057 和 22。此项仅核验系统调用次数。
- 无系统调用跟踪的 26+32、256+8 和 2048+8 三组，生成 token、投影和注意力计数、KV 和工作区字节分别一致。共六次的 steal 为 10.48%～25.02%，每组仅一对，峰值 RSS 比 1.0001～1.0002。TTFT 比 1.078、0.490 和 0.706，解码比 1.003、1.494 和 1.289。高抢占下的耗时保留为诊断。
- [1112a43 F16 FMA 与在线注意力](https://github.com/aiqubits/quantinfer/actions/runs/52237048111) 在 EPYC 7763 上复核 36 份 AVX2 原始报告。26 与 256 输入双线程解码比分别为 0.839、0.880，其余四组解码通过。首字比 1.400～1.668，仍需改进。

### 双线程按完整矩阵分配紧凑浮点解码

- F16 和 BF16 的单行 QKV、gate/up 投影在两个可用线程上分别计算 Q 与 K+V、gate 与 up。只接受同类型、工作量对半、宽度 512～4096 且对齐的连续矩阵。单线程、其他形状和异构组回到原投影，LoRA 增量仍在各自的基座投影之后应用。分阶段记录分组和单行内核次数，整模型脚本验证每个解码 token 有 56 组，并单独校验预填充尾行。
- Xeon 8370C 上比较按列切分与整矩阵分配。输入宽度 1024，QKV 宽度 2048+1024+1024，gate/up 宽度 3072+3072。AVX2、AVX-512 分别测试两种类型，每个形状 3 轮，每轮预热后 31 对交替测量。热数据耗时中位比 0.619～0.778，轮换 12 组权重（96 或 144 MiB）为 0.752～0.848。单独采集的进程 CPU 时间比分别为 0.642～0.777、0.733～0.841。
- 对照 `71ab5b7`，同一 Qwen3-0.6B BF16 GGUF（SHA-256 `dda16017263d9ad0d359d4d3a61a56755529aceae3c7aa60f13443cefd0b1dc6`），26 输入、32 输出。两线程三对、单线程一对，输出 token、KV 和工作区字节相同。双线程每次 1792 组、6272 次单行投影，解码中位数 7.629 → 8.677 token/s，首字 547.123 → 508.403 ms。双线程 steal 10.75%～18.14%，候选有一轮仅 5.348 token/s，整模型数据只作诊断。发布构建 216 项 Rust 单元测试、7 项服务测试、114 项基准脚本、25 项一致性脚本、Clippy 和无 SIMD 编译通过。
- [eb6a2c6 矩阵复跑](https://github.com/aiqubits/quantinfer/actions/runs/52232859262) 连同汇总检查通过，首次执行参考端离散比 1.3194。[b19f941 Q5_K](https://github.com/aiqubits/quantinfer/actions/runs/52239402417) 的 36 份原始报告来自 EPYC 7763 AVX2，未使用 AVX-512 面板。首字比 2.200～2.911，26/256/2048 输入各一、二线程解码比分别为 0.406/0.379、0.463/0.449、0.766/0.785。六组均未过解码门槛，26 双线程另有波动。

### AVX2 严格 Q4_K、Q5_K 与分模式复核

- AVX2、FMA、F16C 同时可用时，每个 16 输出面板用两个 8 路向量读取，预填充用 16 或 32 行。和 AVX‑512F 共享字节解包、反量化顺序、分块与写回规则。只有反量化的精确乘积与减法融合，激活乘积和累加仍分开。缺指令、整数激活、非整面板或原生布局保持原路径。两套 ISA 均对照标量检查旋转行、极端尺度、1～129 行残块和双线程，并验证每个阶段的面板计数。
- Xeon 8370C，单核，N=1024，K=1024/3072，1/13/26/32/64/128 行，每个形状 3 轮，每轮预热后 31 对交替，线程 CPU 时间。相对原有按输出行计算的 AVX2，Q4_K 单行中位比 0.502/0.501、预填充 0.767～0.998，Q5_K 单行 0.649/0.613、预填充 0.675～0.880。逐项逐位一致。AVX‑512F 在共享代码调整后单行的指令序列与原版一致，Q4_K 与 Q5_K 所有形状的中位比分别为 0.918～1.063 和 0.957～1.038。部分预填充形状有小幅负向波动，未判定提速。
- 用测试程序限制后端至 AVX2，对照同一 Q5_K GGUF（SHA-256 `bad6ff7bc23fcffbb2408d845b2fc2705147d6993da1872b4ebb6d98396e1130`）的 AVX‑512 报告。26/256 输入，两线程，8 个生成 token、KV 使用量、容量、分配和解码工作区均一致。严格面板分别处理 5096/50176 行，解码均为 1568 行。26 输入预填充工作区均为 832 字节。256 输入时按因果分割点核对，AVX2 为 (256+204)×8×4=14720 字节，AVX‑512 为 (256+200)×16×4=29184 字节。运行期间 steal 为 30.07%～39.39%，仅作正确性和内存检查。
- [1508577 Q4_K](https://github.com/aiqubits/quantinfer/actions/runs/52241686891) 在 Xeon 6973P‑C 上 36 份原始记录均命中 AVX‑512 严格面板。解码比 0.951～2.064，六组均通过解码门槛。首字比 2.182～2.738，仍未通过整体门槛。此前的 [Q4_K 扩展](https://github.com/aiqubits/quantinfer/actions/runs/52241691822) 和 [Q5_K 扩展](https://github.com/aiqubits/quantinfer/actions/runs/52239406826) 关闭在线注意力，严格与整数的原始/归一化 PIQA 分别为 175/181、173/180（AVX‑512）和 174/182、172/182（AVX2）。两种严格路径通过，两种整数路径未通过，不能沿用在线注意力组合的通过结论。
- [751a9e5 校准 Q4_0 复测](https://github.com/aiqubits/quantinfer/actions/runs/52234043452) 在 EPYC 9V74 上通过八组五对，8192 双线程首字比 0.587、解码比 2.356。[71ab5b7 同模式](https://github.com/aiqubits/quantinfer/actions/runs/52242778760) 的六组五对均通过，2048 双线程生成 8/128 个 token 的首字比 0.573/0.571，解码比 1.878/1.963。分别核对 48/36 份原始报告的 GGUF、VNNI、在线注意力计数与验收结果。后者的双线程 HTTP 作业两次仅分配两颗物理核，未测量。[独立分页服务验收](https://github.com/aiqubits/quantinfer/actions/runs/52242783678) 通过。

### 仿射 K 整数激活的组偏差及复核

- [b19f941 矩阵复测](https://github.com/aiqubits/quantinfer/actions/runs/52239411175) 通过。首次失败为参考端预填充、首字离散比 1.3171。[bbc9b2c 与 3896189 的 TinyLlama T‑MAC 配对](https://github.com/aiqubits/quantinfer/actions/runs/52236414840) 复算通过。实际为 AVX2 八列内核，26/256/1920 输入加载耗时比分别为 0.692、0.687、0.680，峰值 RSS 比均约 0.988，首字比 1.002～1.004，解码吞吐比 0.998～1.000。
- a506e85 的紧凑浮点配对分别核对 36 份原始报告、GGUF 和分组计数。[F16 FMA 与在线注意力](https://github.com/aiqubits/quantinfer/actions/runs/52244137634) 在 Xeon 8573C 上标准质量和六组五对均通过。相对同一 GGUF 的 llama.cpp，首字比 0.763～1.011，解码吞吐比 1.161～1.869。2048 双线程首字比 0.763，生成 128 token 的请求时间比 0.638。[BF16 点积与在线注意力](https://github.com/aiqubits/quantinfer/actions/runs/52244149076) 在 EPYC 9V45 上标准质量和六组解码均通过，吞吐比 1.076～1.760。首字比 1.116～1.553，整体未达标。这些结果按处理器和算术模式独立记录。
- 对显式 Q4_K、Q5_K 整数激活，用同一组 16 档整数倍率，比较峰值映射到 127 或 125 的两个步长。每 256 值只保留一个步长。替换要同时降低逐元素平方误差和 8 个组内求和误差的平方和。后者直接影响仿射权重最小值的校正。整数点积位宽、半组求和上限和常驻格式均未改变。Q6_K、W8A8、Q4_0 及严格模式不使用这个搜索。
- 对照 `990290c`，K=N=1024，使用真实输入、合成权重和 1/26/128 行。只约束逐元素误差时 Q4_K 投影平方误差比分别为 1.801、1.086、1.032，因此放弃该版本。加入组约束后，AVX2 和 AVX‑512 均为 0.917、0.874、0.851，Q5_K 分别为 0.187、0.463、0.590。另对同一 Qwen3‑0.6B 的第 0、13、27 层各取 Q、K 和 gate 的前 64 输出，与抽取的 1025 行实测激活交叉组合。每种格式 590400 个输出，对比 F64 累加。Q4_K、Q5_K 总平方误差比分别为 0.9941、0.8173。最大绝对误差 Q4_K 仍为 0.893，Q5_K 由 0.884 增至 0.900。上述抽查不能替代公开任务。

- [a506e85 BF16 FMA](https://github.com/aiqubits/quantinfer/actions/runs/52244143443) 在 EPYC 7763 的 AVX2 上复核 36 份配对报告，标准质量和六组解码通过。首字比 1.064～1.188，吞吐比 1.054～1.657，整体未达标。
- 本地双线程、同一未校准 Q4_K GGUF，26/256 输入的 AVX2 和 AVX‑512 整数投影分别命中 196/392 次预填充及 1568 次解码，8 个生成 token、KV 字节、容量、分配和解码工作区一致。steal 27.70%～37.37%，不使用同机整模型计时作验收。独立 F64 权重对照已覆盖两种步长和组偏差选择，误差容限保持不变。发布构建 217 项单元测试、7 项服务测试、114 项基准脚本、25 项一致性脚本以及 Clippy 和无 SIMD 编译均通过。

- 两个步长会增加激活打包成本。同一二进制、单核、K=N=1024、交替 51 对，包含打包与 32 行面板点积，26/128 行对原量化的耗时中位比分别为 AVX2 Q4_K 1.097/1.081、Q5_K 1.145/1.126，AVX‑512 Q4_K 1.069/1.056、Q5_K 1.107/1.080。八组四分位区间均跨过 1，另测独立进程的七轮单层计时也有明显波动。仍需降低开销并独立验收整机性能。

### 仿射 K 的向量化步长选择与独立复核

- 对 Q4_K、Q5_K 可选整数路径，AVX2 和 AVX‑512 共用 AVX2 打包。在每个 32 元素组内生成两组候选字节并累积误差，只计算选中方案的整数校正和。逐一测试正负半整数及两侧相邻浮点数。与 `c573c99` 比对 127008 个真实 256 元素块，字节、步长位模式、组系数、校正和全部相同。
- Xeon 8370C 单核，K=1024，三轮各 63 对交替，1/26/128 行打包耗时比中位数 0.674/0.664/0.656。计入 N=1024 投影后，另与单步长 `990290c` 比，三轮各 51 对，26/128 行的 AVX2 Q4_K 为 1.031/1.043、Q5_K 为 0.987/1.011，AVX‑512 Q4_K 为 0.936/1.024、Q5_K 为 1.047/1.021。端到端收益待验收。发布构建 218 项、服务 7 项、脚本 114+25 项、Clippy 和无 SIMD 编译通过。
- `990290c` 的严格 [Q4_K](https://github.com/aiqubits/quantinfer/actions/runs/52246926660) 和 [Q5_K](https://github.com/aiqubits/quantinfer/actions/runs/52246921605) 均分配到 EPYC 9V74，实际命中 AVX‑512。各复核 36 份原始报告。六组五对的解码吞吐比 1.076～1.613 和 1.024～1.553，首字比 1.825～2.095 和 2.526～3.235，整体未达标。AVX2 另验。
- [c573c99 原生 AMX](https://github.com/aiqubits/quantinfer/actions/runs/52249342584/job/161576832251) 128 行 QKV 逐位通过，每例 24 个面板，分组投影 6 个面板、0 次 VNNI 回退。九对交替中位数，单线程 VNNI 2952677 ns、AMX 2821336 ns，双线程 1390240 ns、1323996 ns，分别降低 4.45% 和 4.76%。[同版原生整机复验](https://github.com/aiqubits/quantinfer/actions/runs/52250045525) 单独判定，不能据此推断跨 NUMA 性能。

### AVX2 批量激活打包与饱和边界

- Q4_0、Q8_0 和 Q6_K 的 AVX2 打包在一次投影内只选择一次内核。去掉符号位后用整数最大值同时检查峰值和非有限数。与仿射 K 共用有符号码取整、饱和与字节重排。补测最小正数的 1、63、64、127、190、191 倍，覆盖尺度下溢和商大于 127 的情形。未更改默认精度与量化开关。
- 与 `325c6cc` 同进程交替，单核 Xeon 8370C，真实输入中 1016064 个 32 元素块和 127008 个 256 元素块的字节、尺度位模式和校正值逐位相同。K=1024，1/26/128 行，三轮各 63 对，线程 CPU 耗时中位比分别为 0.768/0.757/0.765 和 0.651/0.612/0.633。仿射 K 的 127008 块另与可移植计算顺序复核。发布构建 218 项、服务 7 项、脚本 114+25 项、Clippy 和无 SIMD 编译通过。
- 同一校准 Qwen3-0.6B Q4_0 GGUF（SHA-256 `5ab343f758ea9acabb347699b62e489f42d1fa5cdd7537a448a2a6d8eee4a631`），AVX2 Q4 点积、AVX‑512 激活打包与在线注意力、两线程、128 行预填充。26/256/2048 输入分别命中 196/392/3136 次 AVX2 预填充，8 个生成 token 均命中 1568 次解码，无 VNNI 或有序回退。两侧 token、KV 字节与分配、工作区相同，峰值 RSS 相差最多 320 KiB。该轮并行运行其他内核实验，steal 20.53%～43.88%，首字时间单对分别为 261→296、4430→5983、51480→76619 ms。不能据此验收性能，另做独立配对。
- [c573c99 的 AMX 对标前置质量](https://github.com/aiqubits/quantinfer/actions/runs/52250045525) 已复算。控制侧与 VNNI 均为 23 题，困惑度比分别为 1.13925、1.15010，通过标准档。这一阶段不证明使用了 AMX。

### 浮点行读取与 BF16 寄存器重排

- AVX2 和 AVX‑512 预填充在矩阵入口校验行宽与长度。内层只访问已验证的整行，去掉重复下标检查。另测试安全行切片方案。三轮各 11 对、13 和 32 行，后者对直接读取的 AVX2 FMA 耗时中位比为 F32 1.086、F16 1.183、BF16 1.034，最终选用直接读取。继续累加测试覆盖 1～32 行。
- Xeon 8370C、单核固定亲和、每次只运行一项。对照 `9ad50a4`，K×N 为 1024×1024、1024×3072、3072×1024，1/4/8/13/16/32 行，两种 ISA、两种累加方式和三种格式共 216 项逐位一致。三轮各 15 对，8～32 行 12 个形状的线程 CPU 耗时比中位数如下。形状间有波动，AVX‑512 有序 BF16 仅 6/12 更快，未视为整体通过。

| 内核 | F32 | F16 | BF16 |
| --- | ---: | ---: | ---: |
| AVX2 有序 | 0.931 | 0.932 | 0.974 |
| AVX2 FMA | 0.846 | 0.845 | 0.788 |
| AVX‑512 有序 | 0.906 | 0.917 | 0.992 |
| AVX‑512 FMA | 0.974 | 0.882 | 0.953 |

- 可选原生 BF16 在同一 64 行权重切片内完成多组输入，再前进到下一段 K。每两个相邻 K 行只在 128 位通道内交错，最后一次写回恢复输出列顺序。保持奇数 K 补零和每组 1024 字节打包区。AVX‑512 F32 模拟配对顺序、索引与写回共 1728 种形状逐位通过，无原生速度结论。新增硬件列顺序测试并在原生探针中加入两种前馈矩阵。

### 配对原始记录复核

- [c573c99 原生 AMX 复验](https://github.com/aiqubits/quantinfer/actions/runs/52250045525) 通过。Xeon 6975P-C、相同校准 Q4_0 与在线注意力，核验含预热的 36 份原始报告，26/256/2048 输入的 AMX 面板计数分别为 0/3136/25088。26 行走 VNNI，解码均走 VNNI。重算对固定 llama.cpp 的六组五对，首字比 0.654～0.862，解码吞吐比 1.394～2.822。2048 输入生成 128 时整请求比 0.451。本次不涉及多 NUMA。
- [990290c 工作负载矩阵](https://github.com/aiqubits/quantinfer/actions/runs/52246931790) 对 3c591e6 的 15 份模型、19 项工作负载及三项 K 数值检查通过。[c573c99 校准 Q5_K 在线整数](https://github.com/aiqubits/quantinfer/actions/runs/52249364235) 的扩展 PIQA 严格和整数分别 182/256、183/256，困惑度比 1.00804、1.01126，均通过。
- `325c6cc` 强制 AVX2 的标准 [Q4_K](https://github.com/aiqubits/quantinfer/actions/runs/52250567075)、[Q5_K](https://github.com/aiqubits/quantinfer/actions/runs/52250572104) 校准质量均通过。严格和整数的 PIQA 分别 22/21、22/23。无在线注意力。`9ad50a4` 的 [Q6_K](https://github.com/aiqubits/quantinfer/actions/runs/52251999552)、[Q8_0](https://github.com/aiqubits/quantinfer/actions/runs/52252005022) 强制 AVX2 标准档两侧均为 22 题，整数困惑度比 1.01765、0.99323。[校准 Q4_0 的在线组合](https://github.com/aiqubits/quantinfer/actions/runs/52251994183) 质量阶段也核验到 Avx2，严格和整数分别为 23 和 22 题。质量阶段和另行调度的整机对标分别核验 ISA。
- `9ad50a4` 在本机停掉其他内核实验、反序重跑混合路径，计时仍受 19.69%～40.88% 抢占影响。26/256/2048 首字时间分别为 381→320、2632→2372、41435→52862 ms。两侧 8 个 token、KV 和工作区保持相同。执行记录的 Q4 点积是 AVX2，后端实际为 Avx512，故两轮本地模型数据均不用于判断新 AVX2 激活打包的端到端收益。

- 本地发布构建 219 项、服务 7 项、基准脚本 114 项、一致性脚本 25 项、Clippy、格式检查、工作流语法和无 SIMD 编译通过。原生 BF16 专项需另验。
- `9ad50a4` 的[双核短输入](https://github.com/aiqubits/quantinfer/actions/runs/52252494560)和[双核长输入](https://github.com/aiqubits/quantinfer/actions/runs/52252500570) HTTP 验收，质量通过后均因独立物理核不足在预检退出。可用核分别为 `[0, 2]` 和 `[0, 1]`，没有产生服务计时。

### 将 Q4 点积选择与整机 AVX2 对照分开

- 新增 `generate --backend cpu --cpu-isa avx2`。在选择整数、浮点和注意力内核前配置 CPU 后端。默认继续自动检测。不可用的 ISA 或与推理配置文件混用会报错。CLI 单元测试 14 项、集成测试 9 项、无默认特性编译和 Clippy 通过，含 AVX2 在线注意力 4×2 与解码分派。
- 手动质量配对的 `avx2_only=true` 可以和 `compare_cpu=true` 合用。质量两侧、每个计时及跟踪进程均要求 requested 和 effective 为 Avx2。参考端单独编译 AVX2、FMA、F16C、BMI2，通过固定 llama.cpp 的 `llama_print_system_info` 检查实际 CPU 库。只指定 Q4 字节点积的原协议仍保留。未改变自动触发条件、质量线和速度线。
- 本地用工作流参数构建 GGML CPU 库，探针确认四项特性命中，旧的 AVX‑512/VNNI 库和六份混合后端原始记录均被拒绝。Q4_0、Q6_K、Q8_0、Q5_K 的四组真实 AVX2 质量报告通过 ISA 复查。115 项基准脚本及工作流语法检查通过。
- [9ad50a4 的 Q4 点积限定对标](https://github.com/aiqubits/quantinfer/actions/runs/52251994183) 在 EPYC 9V45 上，质量阶段 Avx2，性能阶段 Avx512 后端及 AVX2 Q4 点积。核对含预热的 42 份报告，七组五对的解码吞吐比为 1.728～2.403。双线程 256 输入首字比 1.120，计时离散超限，该组失败。其余六组通过，2048 两组和 4096 的首字比分别为 0.959、0.979、0.848。该结果不计入全后端 AVX2 验收。

### 按格式隔离 Q4_K 的质量回归

- `c573c99` [校准 Q5_K 关闭在线注意力](https://github.com/aiqubits/quantinfer/actions/runs/52249359142) 在 AVX2 扩展配对通过。严格与整数的原始/归一化 PIQA 分别为 174/182 和 177/185，困惑度比 1.00804、1.01048。保留其双步长拟合。
- 双步长的 Q4_K 在[在线 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52249353487) 为 171/179、[有序 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52249347733) 为 174/180，低于原有 174/181 门槛。两组严格控制均为 175/181。原始 16 档方案曾在在线组合通过，有序组合仍有缺口。本轮 Q4_K 的单矩阵和分组投影都恢复原有 16 档、峰值映射到 127 的步长，Q5_K 仍按两类误差共同降低来选步长。同步调整独立 F64 对照和单层计时的输入。CPU 发布构建 51 项、Clippy、格式和无 SIMD 编译通过。未将恢复行为当作质量验收。
- [cf9a200 原生 BF16](https://github.com/aiqubits/quantinfer/actions/runs/52253989026) 标准质量两侧 PIQA 均为 22/23，困惑度比 1.00000 和 1.00020。另行调度的性能作业在硬件预检退出，未生成五对计时。

### 限定 AVX2 的整模型复核与校准 K 的对标

- 在隔离的源码副本上为 `325c6cc` 和 `9ad50a4` 同时补入 `2440f38` 的 CLI 指令集开关。Xeon 8370C，物理核 0、2，双线程，使用上述 `5ab343f7…` 校准 Q4_0，启用在线注意力和 AVX2 整数投影，F32 KV。逐份核对可执行文件与模型哈希，后端、两个注意力阶段、共享 BF16 头和 Q4 两阶段均命中 Avx2。26/256/2048 各生成 8 个 token，序列、KV 已用及分配字节、两类工作区全部相同。峰值 RSS 的差值分别为 +468、+368、+240 KiB。六次抢占率 20.18%～28.17%，首字分别为 384→265、3616→1943、31133→32000 ms。每个长度只测一对，不计为性能通过。
- [c573c99 校准 Q5_K 在线](https://github.com/aiqubits/quantinfer/actions/runs/52249364235) 在 EPYC 7763 上复核 36 份报告。五组通过，26 输入单线程仅耗时离散度未过。六组首字耗时比 0.941～1.162，解码吞吐比 1.350～2.041，2048 输入生成 128 token 的请求耗时比 0.797。另启用较快的 AVX2 打包复验。`cf9a200` 的原生 BF16 性能重跑仍缺所需指令集，保留待测。

### Q4_K 整数路径的 16 输入独立倍率

- 同一 256 输入块仍用 16 档步长。Q4_K 的每组 32 输入在前后两半分别选档，保留原 16 项有符号校正和与每面板 5184 字节的布局。AVX2 将每半的两个字节交错，VNNI 分别计算两半的乘积。Q5_K 继续用原来的双步长拟合，两半倍率相等时 VNNI 先加后乘。无更改默认严格路径、模型文件或验收线。
- 将捕获的真实输入每 31 行抽一行，按 K=1024 得 1025 行。取 Qwen3 第 0、13、27 层的 Q、K 和 Gate 各 64 个 Q4_K 输出行，对 590400 个输出使用 F64 累加激活误差与解量化权重的乘积。相对 32 输入共用倍率，激活平方误差比为 0.70180，投影平方误差比 0.70695，最大绝对误差 0.89256→0.94395。合成权重的投影平方误差比为 0.70987，最大误差 0.37481→0.34717。尝试相邻倍率虽进一步降低真实样本均方误差，合成权重误差却更高，未采用。
- Xeon 8370C，固定单核，对照 `b63b5de`，K=N=1024，包括激活量化、打包与面板乘积。三轮各 51 对，以线程 CPU 时间的候选/基线配对比取中位。26/128 行的三轮中位值为 AVX2 Q4_K 0.982/0.961、Q5_K 0.879/0.833，VNNI Q4_K 0.949/0.898、Q5_K 1.000/0.982。共享主机有波动，单轮 VNNI 26 行 Q4_K 达到 1.145，不据此认定整机提速。新增半组独立倍率、正负半整数、非有限数、校正和极限及混合倍率随机逐位对照。扩展公开质量及整机对标待复核。

- 发布构建运行 CPU、SIMD、核心、Kernel、CLI、Runtime 共 220 项常规测试，另有 115 项基准工具和 25 项一致性测试通过。Clippy、格式、无默认特性的 CPU 编译和专项工作流语法检查通过。

### 按处理器复核浮点整机表现

- [cf9a200 F16 FMA](https://github.com/aiqubits/quantinfer/actions/runs/52254002965) 在 EPYC 9V74 上标准质量通过，两侧 PIQA 均为 22/23，困惑度比都在 1.00001 以内。核对 36 份生成报告，六组五对均稳定、无贪心分歧。26 和 256 输入单线程解码吞吐比分别为 0.843、0.938，低于 0.95。26 输入单、双线程首字耗时比 1.305、1.495，256 双线程为 1.134。2048 双线程两组首字均为 1.003，解码为 1.268 和 1.304。长输入达标，短输入与此前 Xeon 8573C 上的结论不同，缺少同机改动前后计时，不能直接归因于版本。

### Q6_K 的 AVX2 面板和 VNNI 权重解包

- 仅对显式整数激活启用。AVX2 预先将每个 16 输入组的两路字节对分别求和并乘 32，仍使用原面板空间。每次两项点积的最大幅值为 16002，四次相加及扣除偏移按 16 位回绕。校正后每路最多为 8 × 32 × 127 = 32512，再乘有符号尺度并扩为 32 位。VNNI 与 AVX2 共用 32 项权重解包，给两组 16 项尺度分别广播。AVX2 的均匀面板限于 Q6_K，拒绝误入 VNNI 专属的均匀 Q4_K、Q5_K 路径。
- Xeon 8370C 固定单核、K=N=1024，含量化、打包和投影。三轮各 51 对，以线程 CPU 时间取配对比中位数。24/26/32/128 行相对四行投影，AVX2 为 0.903/0.748/0.622/0.650，VNNI 为 0.904/0.820/0.662/0.653。相对 `75793a6` 的 VNNI 面板为 0.769/0.724/0.770/0.790。
- 发布构建 `k_panel_probe`，单、双线程，K=1024/2048/3072，N=1024，每项 11 对。三个格式共 72 项，全部逐位相同。Q6_K 的 24 项耗时比均小于 1，26/128 行在六种形状与线程组合的中位比为 AVX2 0.819/0.726，VNNI 0.876/0.748。全表仅一个 AVX2 Q5_K 128 行计时比超过 1（1.028）。单层参照为四行内核，未比较上一版 Q5_K。
- 1～2 核、24～32 行复用同一面板，长输入按完整面板划分。质量评分器按各前向批次独立核对真实行数，整机检查同时验证 K 指令集、输入批次和两阶段命中数。CPU 等六个发布目标 222 项、服务器 7 项、评分器 5 项、基准工具 115 项及一致性 25 项通过，Clippy、工作流语法、无 SIMD 编译和格式检查通过。整机对标待复验。

### 复算其他浮点路径的六组五对结果

- [cf9a200 BF16 FMA](https://github.com/aiqubits/quantinfer/actions/runs/52253995939) 在 EPYC 7763 命中 AVX2。六组无分歧，解码吞吐比 1.065～1.670，全部达到解码门槛。五组达到整请求门槛，26 输入双线程的首字耗时比 1.173，仍有差距。
- [cf9a200 F32 FMA](https://github.com/aiqubits/quantinfer/actions/runs/52254011056) 在 EPYC 9V74 命中 AVX‑512。26、256 单线程解码比 0.929 和 0.948，六组首字耗时比 1.185～2.362，未通过。两个浮点专项分别核对 36 份预热和实测报告，质量作业均在 AVX‑512 上通过，原始及归一化 PIQA 为 22/23。

### 限定双方 AVX2 的 Q4_0 和 BF16 整机验收

- [2440f38 校准 Q4_0](https://github.com/aiqubits/quantinfer/actions/runs/52255585765) 在 EPYC 9V74 上用 AVX2 整数激活和在线注意力。标准质量两侧原始/归一化 PIQA 均为 23/22，困惑度比分别为 1.13925、1.15010。检查 llama.cpp 的实际 CPU 功能列表、两份质量报告、42 份预热和实测报告，均满足 AVX2 限制。26/256 单、双线程及 2048/4096 双线程共七组五对，全部稳定、无贪心分歧，整请求通过。首字比 0.435～0.692，解码吞吐比 1.672～2.215，2048 输入生成 128 token 的请求耗时比 0.562。4096 输入最后一组 GQA 占预填充 61%、解码 70%。仅针对该显式组合，默认严格路径另计。
- [2440f38 BF16 FMA](https://github.com/aiqubits/quantinfer/actions/runs/52255594419) 在 Xeon 8573C 上限定双方 AVX2，标准质量通过，实际 CPU 功能与 36 份预热和实测报告均复核。六组五对整请求通过，首字比 0.784～0.924，解码吞吐比 1.293～1.893，2048 输入生成 128 token 的请求耗时比 0.668。上述两组重新计算了各个配对摘要和验收结果。

### 浮点权重的短输入复用与单行预取

- 达到分块行数后，将最后 1～4 行与前面的行放在同一轮 64 深度块内处理。单线程 17～31 行也可一次处理整段，不再单独扫描第 16 行之后的权重。保留双线程 26 输入的两个 13 行任务，单个 13 行寄存器块在部分模式反而变慢。没有改变加法顺序、FMA 选择或常驻模型大小。
- 对照 `20d9312` 的浮点内核，Xeon 8370C 单核，K×N 为 1024×1024、1024×3072、3072×1024，9/10/12/17/19/24/26/28/31 行，AVX2 和 AVX‑512，F32/F16/BF16 的有序及 FMA 路径。三轮均对每个形状交替测 11 对，逐位核对 324 项输出。26 行按指令集、累加方式和格式统计的 12 组线程 CPU 时间配对中位比为 0.849～0.967。其他行数有波动，部分组合的中位比最高为 1.040。
- F16 和 BF16 单行矩阵向量乘提前读取下一组四行中的同一列，只在后续四行均存在时发出预取。与读八行、加宽输出循环及更远距离预取做过对照。轮换 128 MiB 权重或重复读单矩阵，K×N 增加 2048×1024，比较整行和半行，三轮各 32 对。与原版逐位一致，按格式、ISA 和处理宽度分组，轮换权重的线程 CPU 时间中位比为 0.691～0.825，重复读为 0.758～0.897。F32 的收益不稳定，保留原解码路径。整模型待验收。

### 有序 Q4_0 的 AVX‑512F 行数与并行调度

- 仅对严格 AVX‑512F 增加 5～8 行共用同一组解包权重的实现。每一行保留原有 16、8、4、2、1 归约树和量化块顺序。单线程从五行启用。多线程要求平均每个工作线程至少 32 行，给调度保留至少四个八行块的工作量。解码、AVX2 和整数路径保持原选择。
- Xeon 8370C，发布构建，K×N 为 1024×1024、1024×3072、2048×1024、3072×1024。每种形状用同一输入和面板交替测 4～8 行，输出逐位一致。取三轮配对比中位数的中位数。单核线程 CPU 时间每轮 31 对，26 输入相对四行的耗时比为 0.813、0.986、0.912、0.929，128 输入为 0.883、0.974、0.921、0.905。双线程进程 CPU 时间每轮 25 对，128 输入为 0.922、0.955、0.958、0.919。
- 初版双线程短输入也启用大块。26 行的 2048×1024 七行块耗时比为 1.130。同机按顺序交替跑五对独立进程，26 和 256 输入的预填充耗时比分别为 1.500 和 0.886。因此最终双线程 26 输入仍取四行。256 输入的两个 128 行块继续取八行。主机计时有波动，内核和独立进程结果均不足以判定对标通过。
- 对照 `df1e55b`，同一校准 Qwen3‑0.6B Q4_0 GGUF（`5ab343f758ea9aca…`），双线程、F32 KV、128 分块、26/256/2048 输入，检查初版候选每次前向实际命中严格面板。五组完整 logits、四个生成 token 与全部 28 层 K/V 摘要均一致，峰值 RSS 从 2598272 到 2598480 KiB。最终调度边界另有 1～256 行、1～16 工作线程覆盖。

### K 系列配对复算

- `b63b5de` 校准 Q4_K 每 32 个激活共用倍率。[有序 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52255962680) 扩展 PIQA 严格侧 175/181，整数侧 173/180，整数侧未达到 174/181。[在线](https://github.com/aiqubits/quantinfer/actions/runs/52255956392) 严格侧 175/181，整数侧 176/181，困惑度比分别为 1.06075 和 1.05941。EPYC 9V74 上 AVX‑512 VNNI 六组五对通过，首字比 0.993～1.133，解码比 1.426～1.898。以上均为改用 16 输入独立倍率之前的结果。
- [75793a6 在线 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52258344925) 同一校准 Q4_K，严格侧 175/181，整数侧 176/179，困惑度比 1.06261。归一化 PIQA 差两题，未运行其整机对标。[有序 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52258351349) 为 175/180，困惑度比 1.06137，归一化差一题。抽样激活误差下降不能替代公开任务验收。
- [b63b5de 校准 Q5_K](https://github.com/aiqubits/quantinfer/actions/runs/52256382068) 限定双方 AVX2，EPYC 7763，在线组合六组通过，首字比 0.837～1.100，解码比 1.328～2.127。[75793a6](https://github.com/aiqubits/quantinfer/actions/runs/52258356870) 标准质量两侧均为 22/22，质量节点命中 AVX‑512，整机节点为 EPYC 7763 AVX2，六组通过，首字比 0.895～1.137，解码比 1.254～1.856。
- `20d9312` 的 Q6_K 在线标准质量两侧均为 22/22，困惑度比分别为 1.00420 和 1.01811，整数侧面板共 266364 行。整机均为 EPYC 9V74。[限定双方 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52259695935) 六组通过，首字比 0.651～0.963，解码比 1.574～2.028，2048 输入与 128 输出的总耗时比为 0.727。[AVX‑512 VNNI](https://github.com/aiqubits/quantinfer/actions/runs/52259701369) 双线程 26 输入计时不稳定，256 输入单、双线程首字比分别为 1.425 和 1.448，整体未通过。

### AVX2 在线注意力的键点积

- 显式在线预填充使用 AVX2 和 FMA 时，四个查询位置共用的每个查询列同时推进八个独立键点积。剩余键按四个和单个处理，仍逐维累加，沿用 64 键分块、遮罩和在线归一化顺序。测试逐位核对三种长度与按维度顺序的标量 `mul_add`，保留未来 K/V 填入非有限值的因果测试。
- Xeon 8370C 单核，将改动前后两个完整内核编入同一程序，在相同输入上交替计线程 CPU 时间，所有输出逐位相同。三轮配对比中位数再取中位数。结束位置 23/24/128/256/2048/4096/8192，查询行 8/24/64/64/32/64/64，每轮 31/51/39/31/21/15/9 对，耗时比分别为 0.920、0.913、0.880、0.880、0.877、0.940、0.837。4096 的一轮为 1.135，尚需整模型配对。
- 单 token 连续 F32 解码另测提前读取后续头、在 32 行内部预取及 AVX‑512F 十六行转置。双线程 1024 和 2063 行上十六行转置的三轮中位耗时比分别为 1.283 和 1.233，提前读取的结果也未呈现稳定收益。保留原解码路径。

### 浮点短输入调整后的整机复验

`df1e55b` 的三个显式 FMA 与在线注意力组合，标准质量两侧原始和归一化 PIQA 均为 22/23，困惑度比均在 1 的百万分之一以内。重新检查每组预热和五对正式报告的实际指令集、权重格式和加速路径，再按相同门槛复算。

- [F16](https://github.com/aiqubits/quantinfer/actions/runs/52260957495) 在 Xeon 8573C 上的六组均通过，首字耗时比 0.704～0.878，解码比 1.319～1.963。2048 输入、128 输出总耗时比为 0.620。
- [BF16](https://github.com/aiqubits/quantinfer/actions/runs/52260965933) 在 Xeon 8370C 上的六组均通过，首字耗时比 0.800～0.994，解码比 1.459～1.974。2048 输入、128 输出总耗时比为 0.686。
- [F32](https://github.com/aiqubits/quantinfer/actions/runs/52260971828) 的质量节点为 AVX2，整机对标在 EPYC 9V45 上使用 AVX‑512。256 和 2048 输入的四组通过，解码比 1.213～1.648。26 输入单、双线程首字耗时比分别为 1.262 和 1.518，双线程另有计时离散度超限。整机未通过。

### Q4_K 整数激活的公共尺度拟合

- 每 16 项选定的整数倍率保持不变。对 256 个值共同求残差在整数编码上的最小二乘修正，重新量化一次后求最终尺度。AVX2 与 VNNI 的编码阶段共用 AVX2 循环，直接复用寄存器中的量化值，只有末轮打包字节。八条独立累加链按固定顺序合并。分母上界为 `256 × (16 × 127)²`，可由有符号 32 位整数表示。严格路径、存储格式、Q5_K 和 Q6_K 不改算法。
- 用相同的 1025 行抽样输入和 Qwen3 第 0、13、27 层的 576 行实际权重进行独立模拟。对照 `75793a6` 的 16 项方案，激活和 590400 个投影输出的平方误差比分别为 0.97518 和 0.95106，最大绝对投影误差从 0.94395 降至 0.74933。合成权重的平方误差比为 0.98377，最大绝对误差由 0.34717 增至 0.37557。公开质量与整机性能需独立验收。
- CPU 与 SIMD 发布测试共 103 项通过。独立双精度参考直接计算内积与平方和，检查拟合尺度与整矩阵输出。合成 1024×1024、26/128 行单核投影包含编码与打包。三轮各 51 对，配对比的中位数再取中位，AVX2 为 1.020/0.953，VNNI 为 1.011/1.103。共享主机上同时有其他编译任务，单轮比值为 0.925～1.507。拟合有额外算术开销，性能保留待验收。

### AVX‑512F 的 F32 FMA 权重预取与双线程短输入

- 仅显式 F32 FMA 提前读取当前深度块内后续第五行的两段权重。双线程 24～31 输入、K 至少 512、N 为 512～4096 且可被 64 整除时，按输出列等分。各线程读每行的一半，仍按原顺序遍历 K。左半直接写入结果，右半最多使用 248 KiB，申请失败回到原分行实现。单 token、严格算术、紧凑权重与 AVX2 保持原方案。
- Xeon 8370C，参考为 `3bf3a53`。同一程序按相同调度与最终内核对照，交替 25 对重复三轮，计进程 CPU 时间，包含结果分配、临时空间和合并。单、双线程，24/26/28/31/32 行，K×N 为 1024×1024、1024×3072、2048×1024、3072×1024。全部逐位相同，40 组的三轮中位耗时比在 0.672～0.935。26 输入按上述投影顺序单线程为 0.806、0.731、0.806、0.892，双线程为 0.909、0.796、0.888、0.810。发布构建 CPU 和 SIMD 测试 105 项通过，整机仍需对照 llama.cpp。
- [d01f1b3 校准 Q4_0](https://github.com/aiqubits/quantinfer/actions/runs/52264917964) 限定 AVX2、启用在线注意力后的标准 PIQA 严格和整数路径均为 23/22，困惑度比分别为 1.13925 和 1.15010，在线路径计 68320 行。

### 多 NUMA 的计数器与尾延迟对照

- 先从每个节点原始可用的 CPU 集合选择内存控制器计数代表，再分配服务核和客户端。此前先收窄到工作线程，可能误拒绝同一插槽上本来可用的代表 CPU。计数仍覆盖整个插槽，服务亲和性与计数权限要求不变。
- 独跑和并跑可能在相同时长里完成不同轮数。每个节点现在按共同轮次的两路完整流逐项核对用例，重算相同请求的首字、逐 token 和总延迟 P95/P99，每对保存实际流数。仍用完整区间计算吞吐和重叠率。启用 IMC 时逐项核对插槽、代表 CPU、PMU、配置和方向，新增并跑相对独跑的读写 GB/s 比值。
- 离线 28 项通过，覆盖计数器代表位于服务核之外、不同轮数、错位或缺失的流和事件配置变化。当前 Linux 主机仅有节点 0，原生双节点预检在分配节点 1 时明确拒绝。实机带宽与尾延迟仍待验收。

### 严格 Q4_0 整机复验与指令集检查

- [cb5a7fa 对标](https://github.com/aiqubits/quantinfer/actions/runs/52264131605) 的 36 份报告在 EPYC 7763 上命中 AVX2。六组首字耗时比 1.449～2.320，解码吞吐比 0.857～1.575，双线程 26 输入还存在计时离散超限。六组整机均未通过。2048 输入跟踪中 GQA 占预填充 49.4%。该主机没有运行新增的 AVX‑512F 五至八行内核。
- 手动严格 Q4_0 对标增加 `require_avx512`，只影响显式选择的 CLI 作业。构建前检查硬件，运行时保存 llama.cpp 实际编译特性，逐次核对 QuantInfer 的有效 ISA、投影内核及预填充和解码面板计数。116 项基准工具测试与两份本地 AVX‑512 严格报告复核通过。原触发规则和性能门槛不变。

### Q6_K 的 VNNI 点积修正

- 在打包统一倍率激活时把每 16 个有符号字节的和乘以 −32，作为无符号 Q6_K 点积的初值。相邻两个 16 元素组和两个 16 行向量同时推进，保留浮点块累加顺序和每面板 5184 字节。统一倍率 Q4_K 和 Q5_K 接口在整数域恢复最小值项，最大绝对值 256 × 127 × 63 × 32，远低于 i32 上界。新增两种符号及最大最小值系数测试。实际 Q4_K 和 Q5_K 分组使用独立的局部倍率路径。AVX2 不变。
- Xeon 8370C 单核，Qwen3 激活、合成权重，输入宽 1024/2048/3072，输出宽 1024，24/26/32/128 行。计入量化、打包和写回，每轮交错测量 31 次，取每轮线程 CPU 耗时比中位数的中位数。Q6_K 九轮，逐位通过，单改初值的 12 组有 11 组改善，加上交错后 12 组耗时比 0.836～0.974，中位数 0.924。128 行按输入宽分别为 0.898、0.944、0.916。共享主机有单轮比值超过 1.2。
- 统一倍率 Q4_K、Q5_K 各五轮逐位通过，12 组比值中位数为 1.009 和 1.009，最大值分别为 1.034 和 1.209，未确认这两条备用接口提速。CPU 与 SIMD 发布测试 106 项通过。Q6_K 公开质量和整机性能待复验。
- [严格 Q4_0 定向运行](https://github.com/aiqubits/quantinfer/actions/runs/52268952942) 在构建前因缺少 AVX‑512F 中止。该次无可用性能数据。

### 有序 AVX2 单块注意力与整模型分派核验

- 单个四查询块与多块预填充共用八路 softmax。每个通道按原顺序取最大值、逐个计算指数并累加分母，尾部三个位置只更新可见的查询。值累加不再重做除法，沿用因果遮罩。未改内存预算、点积、解码、在线注意力或 AVX‑512 生产代码。AVX2 和 AVX‑512 共用标量对照，检查正负零、极小指数、负无穷以及未来位置的 NaN。
- Xeon 8370C 单核，对同一分数缓冲交替计时，含输入复制、归一化和除法。长度 4～32768 各三轮，每轮 61 对，结果逐位相同，15 个长度的线程 CPU 耗时比中位数为 0.638～0.890。完整单块路径另测 F32、F16、Q8_0 KV，末端位置 12/26/32/64/128/256/511/1024/2048，查询数 12/24/32/64/64/64/24/16/16。七轮，每轮各 81/61/41/31/19/15/15/11/9 对，27 组逐位一致，19 组改善，总体比值中位数 0.957。26 位置三组为 0.932/0.936/0.944。最大比值为 Q8_0 KV 的 64 位置 1.091。同期有编译和整模型诊断，不能据此宣称所有形状提速。另测推迟除法，2048 位置 F32 比值为 1.167，未采用。
- CLI 与紧凑 KV 对标从输入长度、分块、实际 ISA、线程数与 KV 类型独立计算注意力覆盖。26 输入即使在 AVX‑512 主机上也要完成 672 个 AVX2 查询行。逐份核对解码、分组、在线及有序分派。CPU 与 SIMD 发布测试 107 项、基准脚本测试 118 项通过。按 751a9e5 引入的 32K 解码规则复算其后本地存档的 1164 份原始报告，其中 AVX‑512 为 714 份，AVX2 为 450 份，全部符合。旧版 4K 解码上界不追溯改判。

单块 AVX2 有序注意力按末端可见位置分列，数值为新旧版本线程 CPU 耗时比。每个单元取七轮配对比中位数的中位数。

| KV | 12 | 26 | 32 | 64 | 128 | 256 | 511 | 1024 | 2048 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F32 | 0.9442 | 0.9318 | 0.9567 | 0.9874 | 0.9953 | 0.8815 | 0.9569 | 1.0097 | 1.0740 |
| F16 | 0.9528 | 0.9364 | 0.9647 | 0.9868 | 0.9507 | 0.9256 | 1.0466 | 1.0421 | 0.9576 |
| Q8_0 | 0.9485 | 0.9441 | 0.9286 | 1.0905 | 1.0770 | 0.8743 | 1.0833 | 0.9363 | 1.0121 |

### 校准、服务与长输入配对复核

- [d01f1b3 的 AVX2 在线对标](https://github.com/aiqubits/quantinfer/actions/runs/52264917964) 在 EPYC 9V45 上限定双方 AVX2。逐份核验 48 份原始报告及 llama.cpp 特性，八组五对均通过。26、256 各单/双线程，2048 双线程输出 8/128，4096、8192 双线程输出 8，首字耗时比分别为 0.454/0.526、0.493/0.583、0.640/0.644、0.675、0.702。2048 输入、128 输出的解码吞吐比为 2.171，整请求耗时比为 0.557。该证据限于显式整数激活及在线组合。
- 3bf3a53 的校准 Q4_K 扩展质量，双方限定 AVX2，严格侧 PIQA 为 175/181，困惑度比为 1.06075。[有序整数侧](https://github.com/aiqubits/quantinfer/actions/runs/52266269786) 175/180、1.06314，归一化低于下限一题。[在线整数侧](https://github.com/aiqubits/quantinfer/actions/runs/52266263478) 177/182、1.06227，在线查询行数 560896，扩展质量通过。
- [cef3c87 的 Q6_K](https://github.com/aiqubits/quantinfer/actions/runs/52269858803) 质量节点为 AVX‑512，标准 PIQA 两侧均为 22/22，困惑度比分别为 1.00420、1.01811。整数侧交错面板 266364 行，在线注意力 68320 行。整机性能另验。
- [7cf708c 的 32 token 分页服务](https://github.com/aiqubits/quantinfer/actions/runs/52267714349) 通过，压力测试完成 131 轮、524 个请求。未覆盖多 NUMA。

### AVX2 F32 FMA 的六行预填充

- [4d55527 的整机对照](https://github.com/aiqubits/quantinfer/actions/runs/52267301779) 标准 PIQA 两侧均为 22/23，困惑度比均在 1 的百万分之一内。质量主机为 AVX‑512，整机主机为 EPYC 7763 AVX2，因此没有测到 4d55527 的 AVX‑512 列分割。36 份原始报告核对通过。26 单线程计时不稳定，六组首字耗时比为 1.751～2.877，解码吞吐比为 0.996～1.557，整机未通过。
- AVX2 和 FMA 同时可用且显式选择融合预填充时，每个寄存器块保留 6 行和 16 列，按 32 个输入维度分段。逐个维度做单次舍入，沿用原累加顺序。完整矩阵路径在每任务至少 12 行、输入宽至少 512、输出宽至少 1024 时启用，其他形状保留四行。双线程在 24～31 行且输出宽为 1024～4096 的 64 倍数时共用既有的列分割和临时空间。没有提高既有双线程列分割的峰值上界。AVX2 新走此路径时最多多用 248 KiB 临时缓冲。小矩阵、紧凑权重、AVX‑512、非融合和单行解码沿用原算法。CPU 与 SIMD 发布测试 108 项通过。
- Xeon 8370C，初筛为 13/16/24/26/32 行与四种输入输出宽的 20 组组合，单核交错计线程 CPU 时间。五轮各 17 对，单加预取仅两组提速，六行与 32 深度组合的比值中位数 0.791，最大 0.901。
- 再用改动前后两套 F32 FMA 实现，单、双线程各三轮每轮 17 对，计入结果分配、分列和合并。相同随机数据的所有输出逐位一致。每轮配对进程 CPU 耗时比中位数再取中位数。24/26/28/31/32 行和 1024×1024、1024×3072、2048×1024、3072×1024 组合，单线程 20 组为 0.750～0.996，中位数 0.892。双线程 20 组为 0.702～0.949，中位数 0.816。双线程 26 行按上述次序为 0.702、0.729、0.743、0.760。试验另测 1024×512，单、双线程最差为 1.107 和 1.070，保留原调度。共享主机存在同步运行的整模型诊断，内核对照不能代替整机验收。

### VNNI Q6_K 复核

- [cef3c87 在线整机配对](https://github.com/aiqubits/quantinfer/actions/runs/52269858803) 在 EPYC 9V74 上确认 36 份报告均为 VNNI K 点积，六组解码吞吐比 1.584～1.965，全部通过解码门槛。26 输入单、双线程首字耗时比为 0.887、0.904。256 输入为 1.430、1.452。2048 输入、8/128 输出分别为 1.116、1.115。后四组超过 1.10，完整请求未通过。

### 多 NUMA 内存权限与匿名页核查

- 服务副本启动前核对节点的 `has_memory` 与调用线程的 `Mems_allowed_list`，沿用原有 CPU 和物理核检查。启动及压测后逐线程核对并记录 `thread_mems_allowed`，任一存活线程不能在目标节点分配内存即失败。
- 继续保留含文件页的映射统计。另从 `numa_maps` 取无文件且匿名页数等于各节点页数之和的映射，分别报告 `anonymous_kib_by_node` 和 `local_anonymous_fraction`。若本地仅有共享文件、写时复制的文件或混合映射，不再通过。匿名页包括堆栈，不能据此断言所有 KV 或权重都驻留在本地。
- 一致性脚本 28 项通过，覆盖无内存节点、仅有远端分配权限、无效范围、工作线程权限变化、混合页大小与文件页假阳性。本地仅有节点 0，空载发布版服务健康检查成功，四个线程均在 CPU 1、2，允许内存节点均为 0。映射 4036 KiB，其中纯匿名映射 240 KiB。请求节点 0 和 1 时预检拒绝。多节点实机并发、尾延迟与带宽仍待验收。

### 有序 Q4_0、KV 与 Q4_K 在线整机复核

- [2164e3d 严格 Q4_0](https://github.com/aiqubits/quantinfer/actions/runs/52273025843) 在 EPYC 9V45 上复核含预热的 36 份报告，QuantInfer 实际命中 AVX‑512 严格投影，未要求参考端提供 AVX‑512 编译证明。六组贪心输出一致，解码吞吐是固定 llama.cpp 的 1.687～2.397 倍。首字耗时比按 26、256 各单、双线程和 2048 双线程生成 8、128 排列为 1.352、1.372、1.836、1.933、1.951、1.913，全部未通过，首组计时也不稳定。2048 跟踪中 GQA 占预填充 44.0%、解码 56.1%。本次的 AVX2 注意力优化只覆盖短输入，不能代替全 AVX2 复测。
- 同版 [F16](https://github.com/aiqubits/quantinfer/actions/runs/52273007955) 和 [Q8_0](https://github.com/aiqubits/quantinfer/actions/runs/52273016345) KV 的英文、中文历史、思考及长输入四例均通过，KV 内存占 F32 的 50% 和 28.125%。各自最大绝对 logits 误差为 0.02164、0.50792，最大 KL 约为 2.245e−7、3.854e−4。
- [3bf3a53 校准 Q4_K 在线注意力](https://github.com/aiqubits/quantinfer/actions/runs/52266263478) 的扩展质量和六组五对全部通过。在 EPYC 7763 上确认双方 AVX2，核对 36 份原始报告的模型摘要、整数投影及 GQA。首字耗时比 0.814～0.896，解码吞吐比 1.126～1.947，总耗时比 0.710～0.887。该结论仅对应公共尺度拟合版。
- [2a7d7ee F32 FMA](https://github.com/aiqubits/quantinfer/actions/runs/52274723753) 双方 AVX2、在线注意力，标准质量通过。单线程 PIQA 两侧均为 22/23，困惑度比均在 1 的百万分之一以内。整机性能另行判定。

### 校准 Q4_K 整数激活的步长选择

- 在 16 个激活共用倍率的 Q4_K 路径，原始倍率加 3 若仍在 16 以内且不是原倍率的整数倍，才可能采用。以初始公共步长为单位，要求峰值绝对误差和 16 个值的平方误差之和同时严格降低，然后沿用原先两次公共尺度拟合。该约束只适用于初筛。AVX2 按八组峰值并行筛选，仅复核可能改善的组。最终编码的正负半步舍入、整数修正范围、Q5_K 和 Q6_K 均保留。
- 用激活及权重投影误差筛选 1～5 的偏移量。Qwen3 激活抽取 1025 行，K=1024，对第 0、13、27 层的 576 行 Q4_K 权重做 590400 次投影。AVX2 与 VNNI 输出逐位一致。以解量化权重与原激活的双精度和为参考，相对旧版平方误差总和比为 0.98054，最大绝对误差均为 0.74933。另 131072 次合成投影为 0.98142，峰值从 0.37557 降到 0.36795。
- Xeon 8370C 单核，真实激活、合成 1024×1024 权重，计入激活编码、打包和点积。五轮各 51 个交错配对，取各轮线程 CPU 时间比中位数的中位数。26、128 行的 AVX2 为 1.002、1.000，VNNI 为 1.008、1.040，单轮最高 1.208。未采用三种候选同时尝试的版本，其 128 行比值为 1.119、1.198。新增测试覆盖只改善一项时拒绝替换、跨八组边界、极端缩放和半步舍入。新版本的两种注意力组合均需重验，VNNI 的额外耗时需跟踪。

### 有序 AVX2 短输入分块与整模型核验

- [887c06a 的分页服务回归](https://github.com/aiqubits/quantinfer/actions/runs/52276115887) 通过。32 token 页完成 122 轮、488 个请求，最后一轮 RSS 为 725536 KiB。该作业没有第二个 NUMA 节点。
- 以 `51a6e69` 为基线。原先有序 AVX2 在短输入仅给一组四个查询分配分数。现在 16～32 个查询且可见末端不超过 32 时，按完整四行块提供分数。每个块的八路分数随位置顺序累加。末尾四个键并行点积，每次解出 16 个值头，寄存器从零开始累加可见前缀。未满四行的输出留给调用者。长输入流式实现独立编译，宽向量和在线路径沿用原分派。
- 初版把分组分数保存在 KV 工作区，26 输入的分数分配从 26×8 增至 26×48 个浮点数，未通过已有并行预填充存储上限检查。改为仅在可见长度不超过 32 的串行调用中使用 8192 字节栈缓冲，返回时释放。临时值面板另用 8192 字节栈空间。保留原有内存预算、堆工作区上限和回归断言。测试覆盖 32 和 33 的前缀边界、跨批次因果屏蔽、非有限的未来值、旧输出与尾行保护。
- Xeon 8370C 单核，直接对比改前的单组实现与按完整块分组的短路径，使用相同合成数据并逐位比较。交替次序，取三轮各组线程 CPU 时间比中位数的中位数。受共享环境干扰，结果仅作内核判断。表中 24 行从位置 0 开始，对应 26 输入的完整 SIMD 前缀，偏移 2 另测。

| 有效行数 | 起始位置 | 每轮对数 | F32 | F16 | Q8_0 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0 | 63 | 0.8692 | 0.8625 | 0.8543 |
| 24 | 0 | 53 | 0.8222 | 0.8043 | 0.8527 |
| 24 | 2 | 55 | 0.8267 | 0.8847 | 0.8724 |
| 32 | 0 | 35 | 0.8739 | 0.8799 | 0.8237 |

- 运行 `cargo test --release --locked -p quantinfer-backend-cpu-simd --lib gqa_avx2_batch_probe -- --ignored --nocapture --test-threads=1` 可复测 F32 的单组与分组墙钟时间，包括保留两行尾部的 26 输入。发布版七对单次复测 16、24、26、32 行的中位耗时比分别为 0.976、1.068、0.928、0.909，24 行这一轮有回退。另在 AVX2 和 AVX‑512 上执行 4096～32768 位置的长输入专项，32 和 128 行的 16 个组合均按预期完成，单工作线程的分数存储均不超过 2 MiB。
- 手动整机对标增加严格 Q4_0 的 `avx2_only`，固定两侧 AVX2。要求参考输出编译特性，逐次检查请求与实际 ISA、投影、两个阶段的面板及注意力。动态整数、FMA 和紧凑浮点仍需各自质量证据。历史 234 份已限定 AVX2 的原始报告通过新检查，含 Q4_0 90 份，Q4_K、Q5_K、Q6_K 和 BF16 各 36 份。严格整机、KV 数值和内存回归另行验收。
- 在 `e6692b0` 上复验短输入修改，CPU、SIMD、核心、内核、运行时、CLI、服务发布测试共 238 项通过，另单独运行上述长输入专项。基准及一致性脚本 120 和 28 项通过，格式、Clippy、CPU 不带默认特性构建与两个对标工作流的 actionlint 通过。

### F32 FMA 六行整机复核

- [2a7d7ee 双端 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52274723753) 使用 EPYC 9V45、同一 F32 GGUF 与在线注意力。复核含预热的 36 份报告，六组五对通过输出、稳定性与解码门槛，解码吞吐为参考的 0.967～1.496 倍。按 26、256 各单、双线程和 2048 双线程生成 8、128 的顺序，首字耗时比分别为 1.489、1.426、1.448、1.466、1.285、1.295。总耗时仅最后一组低于 1.10，完整请求不达标。
- 2048 输入的预填充中，GQA 占 17.0%，Down、Up 和 Gate 分别占 16.2%、15.8% 和 15.6%。本地 Xeon 8370C 的后续试验保留原有 FMA 累加顺序，比较 26、64、128 行和四种投影形状。把每 32 行的上限扩至 128 行，12 个时间比的中位数为 1.050。改为打包深度为 32、64、128 的连续权重，计入打包成本后分别为 1.159、1.201、1.112。单轮九个交错配对的环境波动较大，未采用这些方案。

### F32 FMA 的列遍历与激活重排试验

- 在原六行 AVX2 内核上，保持 32 行调度上限，分别按 128、256、512 列分段遍历权重，或把六行的 32 个激活转成按深度排列。26、32 行和四种投影，单核三轮各 15 对，取每组线程 CPU 时间比中位数的中位数。八组的中位值分别为 1.002、1.035、1.065、0.889。只有重排激活的版本在七组中改善。
- 激活重排在 24、26、28、31、32 行及四种投影，单、双线程各 20 组，三轮各 17 对，计入分配、分列和合并。各有 15 组改善，进程 CPU 耗时比中位数为 0.892 和 0.940，但最慢的组为 1.117 和 1.200。
- 进一步只在 16、32 行的完整任务块启用，按生产调度将 128 行拆成四份。五轮各 11 对，128 行单线程四种投影的时间比分别为 1.085、0.958、0.934、0.952，双线程为 1.079、0.946、1.050、0.965。各次逐位一致。共享主机计时离散较大，双线程未稳定改善，以上修改均不启用。

### 撤回 Q4_K 候选步长的筛选

- [51a6e69 校准 Q4_K、AVX2、在线注意力扩展任务](https://github.com/aiqubits/quantinfer/actions/runs/52276967547) 未通过。核验在线注意力覆盖 560896 行，严格侧 PIQA 为 175/181，整数侧为 174/180，困惑度比分别为 1.06075 和 1.06356。归一化正确数低于 181 的下限。旧版在线组合为 177/182。质量失败后没有启动依赖它的整机对标。
- [同版有序注意力](https://github.com/aiqubits/quantinfer/actions/runs/52276976260) 的对照仍为 175/181，整数侧为 174/178，困惑度比为 1.06262。归一化得分比公共尺度拟合版低两题，距门槛差三题。
- 恢复 `887c06a` 的两个整数编码源文件，保留公共尺度拟合，未改变公开任务或门槛。与通过在线组合验收的 `3bf3a53` 相比，这两个文件仅多一项 VNNI 校正测试。初筛的误差改善没有转化为公开任务质量改善，原有序组合的质量缺口仍在。

### 显式 Q4_K 整数激活的 32 档倍率与有界修正

- 以 `f21ec3a` 为对照。每 256 个激活仍有 16 个局部倍率，每个倍率对应 16 个值。将最小步长减半，保留两次公共尺度拟合。只有基础步长仍为正规数、16 个有符号修正和乘以对应倍率后均能精确存入 i16 时，才使用细网格。否则整块按原规则重新编码。严格浮点、Q5_K 选档、Q6_K、面板尺寸和校准数据均不变。
- 每个拟合通道至多累加 32 个平方，完整范数上界为 4,228,120,576，合并通道前转 i64。即使将 32 倍激活传入 Q5_K 点积，整数部分绝对值也不超过 2,031,869,952。开启溢出检查的独立测试覆盖了平方和越过 i32、末组恰好为 −32768、正负越界整块回退和最大倍率的单行、四行与面板点积。
- Xeon 8370C 上按每 31 行抽取真实激活，K=1024。第 0、13、27 层的 Q、K 和 Gate 权重各取 64 行。AVX2 与 VNNI 逐位一致。对照解量化权重与原输入的双精度投影，首批 590400 个输出的平方误差总和为旧版的 0.91849，最大绝对误差从 0.74933 降至 0.68630。偏移 15 行后另取 589824 个输出，九组平方误差比为 0.85836～0.98667，合计 0.92930，最大绝对误差从 0.91715 升至 0.91779。另 131072 个合成投影的平方误差比为 0.90520。
- 真实激活和合成 1024×1024 权重，单线程五轮各 51 个交错配对。每轮先取线程 CPU 时间比中位数，再取五轮中位数。仅编码 26、128 和 2048 行分别为 1.028、1.031 和 0.989。计入打包和点积，26 和 128 行的 AVX2 分别为 0.907 和 0.972，VNNI 为 1.065 和 1.072。VNNI 五轮 128 行都偏慢，需跟踪整机差距。共享环境中独立检查的三段五秒 CPU 抢占率为 47%～53%，这些内核数据只能用作诊断。
- 首次 CPU 回归发现独立解码对照仅枚举 16 档。对照现用双精度正规方程分别求解，直接累加每组 16 个有效整数码并检查有符号范围，保留原误差上限 `1e-6 * magnitude + 1e-6`。按原容限复验通过，CPU 和 SIMD 发布测试共 111 项通过，格式、Clippy 通过。在线与有序注意力均需重新通过扩展公开质量与同机整机门槛。
- [f21ec3a 内存审计](https://github.com/aiqubits/quantinfer/actions/runs/52285094738) 通过，覆盖短输入分块后的主干，未包含本节的激活改动。

### f21ec3a 的严格 Q4_0 对标和紧凑 KV 复验

- [两端限定 AVX2 的严格对标](https://github.com/aiqubits/quantinfer/actions/runs/52285089074) 使用 EPYC 9V74 和同一 Q4_0 GGUF。核对含预热的 36 份原始报告、参考二进制指令集、实际投影及注意力分派，重算六组五对门槛。生成相同、计时稳定。六组首字和完整请求全部未通过，26 输入的两个解码比也低于门槛。此次包含短序列分块，未包含后续长输入成对累加。

| 输入 | 线程 | 生成 | 首字耗时比 | 解码吞吐比 | 整体耗时比 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 26 | 1 | 8 | 1.373 | 0.897 | 1.250 |
| 26 | 2 | 8 | 1.395 | 0.976 | 1.196 |
| 256 | 1 | 8 | 1.699 | 1.008 | 1.614 |
| 256 | 2 | 8 | 1.713 | 1.093 | 1.587 |
| 2048 | 2 | 8 | 1.546 | 1.629 | 1.511 |
| 2048 | 2 | 128 | 1.516 | 1.719 | 1.109 |

- 双线程 26 输入的解码跟踪中，输出词表投影占 26.6%，Gate/Up 占 26.0%，QKV 占 17.7%。2048 输入、128 输出下，预填充的 Gate/Up 和 GQA 分别占 27.6% 和 27.4%，解码的 GQA 占 45.6%。不能用别的 CPU 或指令集的通过结果替代。
- 同一提交的 [F16 KV](https://github.com/aiqubits/quantinfer/actions/runs/52285100812) 和 [Q8_0 KV](https://github.com/aiqubits/quantinfer/actions/runs/52285106407) 均通过。分别核对四组质量记录、分块一致性、参考摘要和九份进程样本，独立重算三对的时间与内存门槛。EPYC 9V74 的 F16 和 EPYC 9V45 的 Q8_0 分别与各自同机 F32 比较，均请求 AVX‑512。2048 输入的 F32 KV 为 470908928 字节，F16 和 Q8_0 分别为 235454464 和 132443136 字节，额外 KV 工作区均为 0。峰值 RSS 比为 0.90872 和 0.83869，首字耗时比为 0.93974 和 0.74011，解码吞吐比为 1.15578 和 1.35856。

### 投影候选的逐位筛选

- 严格 AVX‑512 Q4_0 在四种输入/输出宽度 1024/1024、1024/3072、2048/1024、3072/1024 上试验。13、16 行单块对照现有最多八行分块，三轮各 31 对。对每种形状取配对线程 CPU 时间比中位数，再对四种宽度取中位数。重排激活后解包复用为 1.148、1.091，直接遍历原激活为 1.177、1.125。保留原块高再按输入块重排，三轮各 51 对，七行与八行分别为 1.307、1.157，加入树形归约次序重排后为 1.273、1.085。逐位通过，计入打包后均未采用。
- VNNI Q6_K 同时计算相邻两列，共享激活载入。26、32、128 行及三种内维，三轮各 15 对，比较先交错两个半组或按半组逐个计算。两种版本均逐位通过，九种形状的中位耗时比分别为 1.17～1.76 和 1.20～1.56，未采用。

### AVX2 有序长输入的成对值累加

- 在 `4dc7db8` 上调整多查询块的有序 AVX2 预填充。原先每八个值花一次循环读写输出，再逐行处理末尾三角区。现在一次解出最多十六个值头，按每个 token 的可见位置截断，长序列每次同时累加两个查询头各 32 列，第一块从零开始。每个查询头继续使用原来的乘法、加法及键顺序，掩码后的非有限值不参与运算。复用短输入的 8 KiB 局部值缓冲，不增加持久工作区。原有单组、在线注意力与 AVX‑512 分派不变。
- 先排除了同时广播两组或四组查询的键点积方案，其 32 行、2048 位置三轮中位耗时比分别为 1.128 和 0.840，四组方案在 512 位置为 1.035。又测试了让长短输入共用同一套寄存器循环的版本，短输入 24、26、32 位置分别为 1.015、1.032、1.047，因此保留短输入的单头 64 列循环。
- 单核固定亲和性，对照旧多组内核，F32 合成输入。以每个交错配对的线程 CPU 时间比为样本，先取每轮中位数，再取各轮中位数。逐位核对完整输出。首轮筛选和换核增加配对数后的复验分别列出，不从中选取单轮最好值。

| 可见位置 | 查询行数 | 五轮每轮对数 | 五轮耗时比 | 三轮每轮对数 | 三轮耗时比 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 16 | 59 | 1.0000 | 177 | 1.0000 |
| 24 | 24 | 49 | 1.0002 | 147 | 0.9994 |
| 26 | 24 | 49 | 1.0043 | 147 | 1.0047 |
| 32 | 32 | 35 | 1.0000 | 105 | 1.0050 |
| 512 | 64 | 21 | 0.9338 | 63 | 0.9314 |
| 1024 | 64 | 17 | 0.9860 | 51 | 0.9755 |
| 2048 | 64 | 13 | 0.9748 | 39 | 0.9659 |
| 2048 | 128 | 9 | 0.9993 | 27 | 0.9032 |
| 4096 | 32 | 7 | 0.9881 | 21 | 0.9753 |

- 26 位置这一行以偏移 2 和 24 个完整查询模拟非零起点，不计两行标量尾部。首轮 2048 位置 128 行的五个比值在 0.809～1.107，单轮存在回退。扩充了跨 16 位置边界的 F32、F16、Q8_0 因果及旧输出覆盖测试。仓库中的 `gqa_avx2_batch_probe` 另比较单组和多组的墙钟时间，加入了 2048 位置的 128 行及 4096 位置的 32 行。整模型仍需独立配对。
- [e6692b0 恢复后的扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52282957190) 已核对原始报告，AVX2 校准 Q4_K 在线组合对照和候选分别为 175/181、177/182，困惑度比分别为 1.06075 和 1.06227。此结果只覆盖 16 档实现。

- 发布测试通过 239 项，另单独执行 4K～32K 的 16 组调度与分数存储检查，最大 2097152 字节。120 项基准脚本测试、28 项一致性测试、格式、Clippy、CPU 无默认特性和工作流静态检查均通过。

### VNNI Q6_K 在 1024 输入通道的四码广播

- 以 `c92065b` 为对照。仅在显式整数激活、VNNI、32 行面板的内维为 1024 时预先展开一个 Q6_K 块。每 128 个编码读取 64 个低位字节和 32 个高位字节，在高位部分复制并右移两位后，分别取出两组低四位和对应的高两位。临时 256 字节按四码读取并广播，仍使用原先的四条 VNNI 累加链、有符号修正、16 项局部尺度和浮点求和次序。其余内维保留按 32 码解包的内核，单行、四行点积、AVX2 和严格浮点不变。
- 试验中把新解包用于所有宽度，在第二颗核上，128 行、内维 2048 和 3072 的耗时比分别为 1.221 和 1.191，因此未推广到这些宽度。针对内维 1024，三种行数、每颗核五轮各 51 对验证了独立内核。合并共用的点积代码后重新测量所有宽度。
- Xeon 8370C，使用真实激活和合成的 1024 输出权重，计入编码、打包及点积，对比同一版旧内核，逐位检查输出。交替固定单核 0 和 1，每核三轮、每轮 31 对。每轮先取各线程 CPU 时间比的中位数。下表分别为两颗核各三轮的中位数，以及所有六轮的中位数。

| 输入通道 | 行数 | 核 0 | 核 1 | 六轮 |
| ---: | ---: | ---: | ---: | ---: |
| 1024 | 26 | 0.7811 | 0.9020 | 0.8298 |
| 1024 | 32 | 0.8626 | 0.8908 | 0.8740 |
| 1024 | 128 | 0.9870 | 0.8347 | 0.9744 |
| 2048 | 26 | 1.0398 | 1.0898 | 1.0573 |
| 2048 | 32 | 0.9889 | 0.9182 | 0.9806 |
| 2048 | 128 | 0.9845 | 0.9942 | 0.9893 |
| 3072 | 26 | 1.0000 | 0.9565 | 0.9783 |
| 3072 | 32 | 0.9929 | 0.9562 | 0.9878 |
| 3072 | 128 | 0.9340 | 0.9978 | 0.9547 |

- 1024 通道、128 行的单轮比值在 0.817～1.093，另一个未切换内核的 2048 通道、26 行控制组偏慢。结果只能说明本机分组测量的表现。新增测试让 256 个位置各自遍历全部 64 种编码，对三个、四个、五个权重块及 17、26、32 行检查每一个结果与单行独立点积逐位一致，并验证填充行。已通过带整数溢出检查的独立测试、CPU 与 SIMD 的 113 项发布测试、格式和 Clippy 检查。整机需要分别检查质量和实际指令集命中。

### 撤回 32 档 Q4_K，复核在线与有序扩展任务

- [4dc7db8 在线](https://github.com/aiqubits/quantinfer/actions/runs/52286280357)与[有序](https://github.com/aiqubits/quantinfer/actions/runs/52286287088)均为校准 Q4_K、限定 AVX2、扩展任务，分别覆盖 560896 和 0 行在线注意力。用两套原始报告重算，严格侧 PIQA 原始/归一化均为 175/181，困惑度比 1.06075。32 档在线侧 172/177、困惑度比 1.06050，有序侧 175/179、困惑度比 1.06108。门槛为 174/181，均未通过，依赖质量通过的整机配对均未启动。投影重建误差的下降未能预测任务质量。
- 恢复 16 档、保留独立的 Q6_K VNNI 广播。此前[恢复版 e6692b0](https://github.com/aiqubits/quantinfer/actions/runs/52282957190)在线侧为 177/182。EPYC 9V74 上复核同一 GGUF、双端 AVX2 和包含预热的 36 份报告。依次为 26、256 输入各单、双线程和 2048 输入双线程生成 8、128，首字耗时比为 0.793、0.847、0.813、0.868、0.825、0.826，解码吞吐比为 1.381、1.476、1.553、1.556、1.882、1.907，总耗时比为 0.759、0.747、0.789、0.825、0.814、0.693。六组均通过。保留原有序组合低于归一化下限一题的记录。
- [dc9ccf6 的 Q6_K 在线组合](https://github.com/aiqubits/quantinfer/actions/runs/52289683357)在 AVX‑512 上已通过标准质量。两侧 PIQA 均为 22/22，困惑度比分别为 1.00420 和 1.01811。在线侧实际命中 68320 行。整机配对单独验收。

### 真实分块、共享输出头与整机复验

- [c92065b 的内存报告](https://github.com/aiqubits/quantinfer/actions/runs/52288848197)为单线程 AVX2。复核模型、协议、测试、分配器和独立序列摘要。八次测量的保留量均与 KV 和工作区字节相符，峰值至少低于计划 2435020 字节，最大独立 logits 误差小于 0.000093。原协议只覆盖 32 行长输入，未测试 64 行以上的共享路径。新增同一 2048 输入的 64、128 行分块，两次测量都检查实际有序和宽内核行数及独立数值。逐层键值摘要须与 32 行完全相同。手动专项可限定 AVX2，保留调度和原门槛。
- 整机 CLI 对标新增 Qwen3 共享词表检查，覆盖预热、实测和额外算子追踪。要求共享 F32 逻辑字节数、驻留 BF16 字节数、实际内核、指令集和预填充一次、解码每步一次的调用数。既有八种格式的 3275 份本地归档预热与实测报告通过该项复核。
- [c92065b 严格 Q4_0](https://github.com/aiqubits/quantinfer/actions/runs/52288842626) 双方 AVX2，EPYC 9V45，六组均稳定、输出相同。按 26、256 各单、双线程和 2048 双线程生成 8、128 的顺序，首字耗时比 1.514、1.493、1.824、1.855、1.536、1.555，解码吞吐比 0.967、1.163、1.099、1.231、1.862、1.927。首字均超限，短输入单线程解码也未通过。2048 输入中 Gate/Up 占预填充的 30.1%，GQA 为 20.9%，QKV 为 20.4%。与前次不同主机，无法据此计算版本间加速。
- [dc9ccf6 的 Q6_K 在线配对](https://github.com/aiqubits/quantinfer/actions/runs/52289683357)为 EPYC 9V45、AVX‑512 VNNI。首字耗时比 0.936、0.975、1.507、1.541、1.172、1.173，解码吞吐比 1.786、1.895、1.963、1.766、2.180、2.212。六组生成一致。26 双线程参考端首字最大/最小为 1.3255，未过稳定性门槛。256 和 2048 输入首字超过上限。
- [f21ec3a 工作负载矩阵](https://github.com/aiqubits/quantinfer/actions/runs/52285111447)中，原生 Q4_0 SINGLE-none、256 输入、双线程的参考端预填充和首字最大/最小均为 1.4733，超过 1.25。该分组与汇总失败，另六个执行任务通过。保留全部样本，按原门槛复验。

### 严格 AVX2 预填充与解码的候选筛选

- 在四种输入/输出宽度 1024/1024、1024/3072、2048/1024、3072/1024 上，单行 Q4_0 解包先翻转符号位再移位扩展，两个核上各独立五轮，每轮 51 对。固定权重的线程 CPU 耗时比中位数为 0.945、0.980、0.975、0.992。轮换读取 80 MiB 权重时为 1.042、0.969、0.939、0.970。另试验两组八列共用激活广播，5、8、13、16 行各六轮、每轮 21 对，16 个形状中 13 个中位耗时增加。保留原内核。
- F32 FMA 预填充保持原浮点顺序，26、32 行及上述四种形状，三轮各 15 对。先按每 16 列遍历，深度 32、16、8 的八组中位耗时比分别为 1.195、1.357、1.837，64 列、深度 16 为 1.124。提前读取后续 1、3、6、9 个 16 列块为 1.075、1.075、1.095、1.083。共享主机上均无稳定收益，未采用。

### AVX‑512F 大词表的共享 BF16 输出头

- 相对 `52bc2f3`，单行核按工作线程实际分到的面板大小选择路径。每片至少 64 MiB 时，一次读取 32 个 BF16，左移或掩码分别取得相邻的偶数列和奇数列。保持逐通道 FP32 乘法、加法顺序，仅在输出时交错两组列。不需要 BF16 指令、额外权重副本或额外堆内存。保留 AVX2 与较小分片原有内核。测试在非对齐起点、三个面板和七种隐藏维度上对照顺序标量结果。
- Xeon 8370C 合成面板，151936 × 1024，逐位核对每对结果，按轮取配对中位数，再取五轮中位数。第一轮筛选每轮 17 对，单、双线程进程 CPU 耗时比分别为 0.932、0.933，但 16384 × 1024 的单线程为 1.045。加入分片门槛后每轮 25 对，完整词表单、双线程进程 CPU 耗时比为 0.969、0.967，实际耗时比为 0.967、0.956。2048 × 32000 双线程每片 64000 KiB，执行原实现，实测耗时比 1.048，反映同机计时波动。只作为内核证据。AVX2 同类改法在完整词表双线程三轮中位耗时比为 1.007，未采用。
- 跨框架对标同时拒绝共享 F32 解码回退记录，复核 3311 份预热与实测报告、551 份独立追踪。此前 [c92065b 的 AVX2 校准 Q4_0 与有序注意力](https://github.com/aiqubits/quantinfer/actions/runs/52288854118)通过扩展质量。对照和整数侧的 PIQA 分别为 174/183、174/185，困惑度比为 1.12708、1.13239。
- 另试验让两个 32 行 Q6_K 面板共用一次 VNNI 权重解包。64、128 行和三种输入宽度，两核分别独立运行三轮，每轮 15 对。展开四码字后的六组线程 CPU 耗时比为 0.964～1.211，五组变慢，直接寄存器置换为 1.133～1.372。逐位一致，均未采用。

### 真实长分块的内存计划复核

- [52bc2f3 限定 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52292959851)与 [45bf344 自动选择 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52294005566)均为单线程 F32 QIF 和 F32 KV。按各自提交重新核对协议、模型、参考文件、测试及分配器摘要，复算每份报告六种分块各两次测量。两次独立参考的摘要不同。最大独立 logits 误差分别为 0.00009251 和 0.00008488，均在 0.001 内。两份报告中对应分块的 28 层键、值摘要逐层一致。
- 26 输入的完整分块累计 672 行有序 GQA，7、1 分块无整块命中。2048 输入的 32、64、128 分块各命中 57344 行，只有 AVX‑512 的 128 分块使用宽内核且覆盖全部 57344 行。三种长分块的首次堆请求峰值依次为 471907488、473202912、476119264 字节。所有 24 次测量的保留量都与缓存和工作区合计相符，峰值都至少比计划低 2435020 字节。

### 严格 AVX2 的宽下投影

- 对比 `45bf344`。K 超过 3072 且有 8～16 行时，旧实现因 192 KiB 的重排上限拆成多个四行调用，重复解包。现在按 4 个完整量化块切分深度，使用 8 KiB 栈空间。各片依次读回上一片的完整浮点和，块内归约树和块间累加顺序保持不变。逐位测试覆盖 96～100、128、344 个块、三个输出面板、所有支持的行数与抵消输入。
- Xeon 8370C，TinyLlama‑1.1B Chat v1.0 Q4_0 的第 0、11、21 层下投影真权重（5632×2048），合成激活，预打包后配对，每对检查全部输出位。三轮各 11 对，取三层各轮中位数的中位数。按单线程 26、128 行和双线程 26、128 行排列，进程 CPU 耗时比 0.732/0.805/0.796/0.850，墙钟比 0.732/0.805/0.935/0.961。第 11 层上投影与注意力输出维持旧路径，CPU 比 0.934～1.068，双线程 26 行注意力墙钟比 1.093。云端调度有波动，这不是整模型加速结论。
- Qwen3‑0.6B 的常用 K 不超过 3072。双线程 26 行合成控制，六轮各 51 对，1024×3072、1024×1024、2048×1024、3072×1024 的 CPU 比 1.020/0.990/0.959/0.990，墙钟比 1.002/0.968/0.932/0.989。4096×1024 分片的 CPU 比 0.830，墙钟比 0.844。另测共用两行权重、调整重排顺序、分四阶段归约，分别有 7/8、8/12、11/12 组变慢，均未采用。

### 相同 GGUF 的首字与解码复核

- [45bf344 严格 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52293992825) 首台机器缺少目标 ISA，重跑在 EPYC 9V45 完成。复核 36 份报告的模型、共享输出头、注意力和投影分派。依次为 26、256 输入各单/双线程，以及 2048 双线程生成 8、128。相对 llama.cpp 的首字耗时比 1.314/1.265/1.860/1.919/1.944/1.905，解码吞吐比 1.892/1.643/1.892/1.671/2.181/2.068。26 双线程不稳定，六组均未通过首字门槛。最后一组预填充 GQA 占 44.0%。[VNNI 在线质量](https://github.com/aiqubits/quantinfer/actions/runs/52293999299) 两次均未通过硬件预检，没有任务分数。
- [c92065b 校准 Q4_0 有序注意力](https://github.com/aiqubits/quantinfer/actions/runs/52288854118)，Xeon 6975P‑C 双方限定 AVX2，36 份报告通过分派核对。相同六组的首字耗时比 0.449/0.570/0.541/0.656/0.683/0.682，解码吞吐比 1.844/1.625/1.833/1.589/2.631/2.815，请求耗时比 0.507/0.600/0.542/0.651/0.666/0.513，全部通过。此项使用显式量化激活，单独验收。

### 修复跨 crate 的有序注意力向量读写

- 检查发布版 CLI，发现外部 crate 实例化的通用预填充内核会为单个向量的读写调用独立函数。SIMD crate 内的微基准无法完全复现。为 AVX2、AVX‑512F 的 load/store 添加内联提示，函数保留原先的指令集限制。新旧模型探针都按 release 独立链接，在新二进制中四个独立符号均已消失。没有改变指令集选择、算术、分块和工作区。
- Xeon 8370C，合成 F32 KV，独立链接两个 SIMD 库版本，三轮交替，每轮每项 5～15 对，逐位核对每次输出。128 行查询在 128、256、512、1024、2048 位置结束，进程 CPU 时间配对比取各轮中位数的中位数。AVX‑512 单线程 0.343/0.351/0.382/0.444/0.516，双线程 0.396/0.378/0.374/0.458/0.461。AVX2 单线程 0.369/0.412/1.109/1.067/0.940，双线程 0.438/0.382/0.961/0.895/0.968。AVX2 从 512 起另走此前已在库内优化的分组实现，未证明该区间有稳定收益。运行时 `gqa_dual_width_probe` 和 `gqa_thread_probe` 扩展到上述五个位置，逐次检查行数、实际宽度、结果位模式，并报告墙钟配对中位数。
- 本机严格 Q4_0，校准 GGUF SHA‑256 为 `5ab343f758ea9acabb347699b62e489f42d1fa5cdd7537a448a2a6d8eee4a631`，固定 CPU 0、1，双线程 AVX‑512。对照 `9d102ac`，26、256、2048 输入的五组全词表 logits、四个输出 token、28 层 KV 摘要和严格投影调用次数分别一致。单次预填充 474/4889/60986 ms 变为 365/3388/36054 ms，整组峰值 2598492→2598384 KiB。2048 后四次解码从 1046 增至 1128 ms，需要配对复测。
- 新增手动 `q4-prefill.yml` 的 `ordered` 模式，基线锁定 `9d102ac3647559efe64046bd2f42ccf98dd28b65`。只接受两侧严格 AVX‑512 Q4_0 的同一 GGUF，逐次核对投影、分组与单行解码、注意力和共享输出头。保留原来的三对中位数、首字比 ≤0.85、26/256 控制、解码、内存、稳定性、双线程九份 logits 与 KV 回放门槛。与 llama.cpp 的外部对照分开验收。

### 恢复 16 档后的扩展质量

- [52bc2f3 Q4_K 整数与在线注意力](https://github.com/aiqubits/quantinfer/actions/runs/52292953773)已取得 AVX2 扩展质量报告。固定同一校准模型，严格侧 PIQA 175/181、困惑度比 1.060746，整数侧 177/182、困惑度比 1.062267，复算通过。该次运行的整机对照单独验收。

### 9d102ac 的严格 Q4_0 基线

- [限定 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52297375971)，EPYC 9V45，复核 36 份记录和 llama.cpp 的实际编译特性。按 26、256 各单/双线程和 2048 双线程生成 8、128，六组稳定。首字比 1.507/1.486/1.833/1.843/1.554/1.551，解码吞吐比 0.932/1.148/1.081/1.182/1.682/1.747。六组首字、请求耗时与单线程 26 输入解码未通过。最后一组预填充中 gate/up、QKV、down 投影分别占 30.4%、20.4%、15.3%，GQA 占 20.7%。该提交尚未内联跨 crate 的向量读写。

### 内部工作负载矩阵再验

- [52bc2f3 全矩阵](https://github.com/aiqubits/quantinfer/actions/runs/52292966313)八项作业均通过。从四份分片和三种 K 格式数值报告独立重算，结果与汇总 JSON 一致。15 份制品、19 种工作负载，对照旧版 `3c591e6`，最慢一组首字比 0.767，最低解码吞吐比 1.329，最高峰值 RSS 比 1.00064。各分片可使用不同机器，每对使用同机。这项结果只用于对照内部基线，尚未覆盖 `4dfe91f`。
- [9d102ac CI](https://github.com/aiqubits/quantinfer/actions/runs/52297370666)、[模型一致性](https://github.com/aiqubits/quantinfer/actions/runs/52297370723)和[校准量化](https://github.com/aiqubits/quantinfer/actions/runs/52297370866)均被取消，不计入整轮通过。

### 4dfe91f 的长输入整模型复测

- 在上面的同一模型、双线程与绑定核上补齐三对，顺序依次为旧/新、新/旧、旧/新。每次比较完整五组 logits 的字节摘要、28 层 KV 摘要、生成 token 和投影次数，无差异。2048 输入预填充旧版为 60.986/78.042/97.204 秒，新版 36.054/53.524/76.560 秒，中位数比 0.686。四步解码耗时中位数比 1.078，逐对耗时比再取中位数为 1.003。两侧的预填充和解码极差均超出 1.25 倍上限。这里测的是预填充，只作为诊断，不能视为 15% 首字目标通过。
- 同一版本运行 `gqa_dual_width_probe` 与 `gqa_thread_probe`，两套探针的五个位置均通过逐位和分派核验。另用 `45bf344` 产出的 30 份实际 AVX‑512 预热和测量报告检查新模式的投影、注意力与输出头验证器。

### 4dfe91f 严格 AVX‑512 的 15% 增量验收

- [同机三对](https://github.com/aiqubits/quantinfer/actions/runs/52299675289)已通过。独立验证 40 份预热与实测、两份回放和构建清单，重算与汇总完全一致。Xeon 6975P‑C，Q4_0 GGUF SHA‑256 为 `0d9f499a861ae18c04306cf71e504b17444120a6718673f32b19510c3d8dc551`，对照 `9d102ac`。2048 双线程首字毫秒数为 16936.58/16985.21/16946.80 和 14353.47/14375.39/14387.48，中位数比 0.848266，降低 15.17%。该门槛只针对增量，仍需和 llama.cpp 单独对照。
- 按 26、256 各单/双线程和 2048 双线程排列，首字比 1.0067/0.9947/0.9620/0.9487/0.8483，解码吞吐比 0.9950/1.0024/1.0026/1.0024/0.9981。五组峰值 RSS 比四舍五入均为 1.0001，记录的 steal 均为零。三个长度双线程的九份 logits、八个输出 ID 和 28 层 K/V 摘要分别相同。
- [Q8_0 KV 专项](https://github.com/aiqubits/quantinfer/actions/runs/52299690968) 在 EPYC 9V45 上通过。重核四组质量记录与九份原始性能记录，2048 KV 从 470908928 字节降到 132443136，比例 0.28125，未保留 F32 副本。对照同版本 F32 KV，首字耗时比 0.90716，解码吞吐比 1.32550，峰值 RSS 比 0.83861。

### 4dfe91f 半精度 KV 复验

- [F16 KV 专项](https://github.com/aiqubits/quantinfer/actions/runs/52299685940) 在 Xeon 8573C 上通过。核验参考摘要、四组质量与分块一致性、九份进程记录，再由实测重算通过。2048 KV 从 470908928 字节降到 235454464，无 F32 副本。对照同版本同机 F32，首字耗时比 0.87334，解码吞吐比 1.09058，峰值 RSS 比 0.90873。两种紧凑格式运行在不同主机，未直接比较两种格式的速度。

### AVX2 共享 BF16 词表头预取

- `9d102ac` 的 AVX2 单线程 26 输入追踪中，输出头占解码 30.5%。相对 `4dfe91f`，每个工作线程分到至少 64 MiB 权重、隐藏宽度至少 128 时，处理当前 64 列半组时预取下一 32 行块中同位置的两段权重。通过切片检查下一行，末块不会预取到下一个面板。布局、常驻字节、计算顺序与原来相同。
- Xeon 8370C，使用上述 `5ab343f7…` GGUF 的真实 151936×1024 输出权重，检查每个值均为有限、可精确表示的 BF16，用合成激活。每项五轮各 21 对，逐位检查每次输出，取各轮配对比中位数的中位数。预取 16/32/48/64/96/128 行对应单线程进程 CPU 比 0.917/0.881/0.859/0.849/0.888/0.868，双线程 0.865/0.851/0.949/0.887/0.855/0.848。选 32 行，预取距离为一块 8 KiB。
- 最终代码另做五轮各 21 对。完整词表在单/双线程 CPU 比 0.816/0.876，墙钟比 0.816/0.885，十组 CPU 比均小于 1。取词表前 16384、32768、65536 项的 CPU 比，单线程 0.988/0.928/0.912，双线程 0.956/0.999/0.865。单线程 32768 项及双线程 65536 项恰好触发预取。包含不满块和非对齐的逐位单测。基线绝对耗时波动明显，结果只用于筛选，整机收益待实测。

### 严格 AVX‑512 与显式 Q4_K 的跨框架结果

- [4dfe91f 严格 Q4_0](https://github.com/aiqubits/quantinfer/actions/runs/52299680735)，Xeon 8573C，复算同 GGUF 的五对统计，核验 36 份预热与正式报告的投影、输出头和注意力。按 26、256 各单/双线程和 2048 双线程生成 8、128，六组均稳定。相对 llama.cpp 首字耗时比 1.141/1.342/1.403/1.451/1.311/1.312，解码吞吐比 1.466/1.296/1.469/1.422/2.042/2.215，请求耗时比 0.834/0.964/1.237/1.258/1.260/0.845。六组首字都超过 1.10。末组预填充 GQA 占 27.9%，gate/up、QKV、down 分别占 26.8%、17.7%、13.5%。[CI](https://github.com/aiqubits/quantinfer/actions/runs/52299671133) 通过。[模型一致性](https://github.com/aiqubits/quantinfer/actions/runs/52299671235)、[校准量化](https://github.com/aiqubits/quantinfer/actions/runs/52299671238)均被取消。[Metal](https://github.com/aiqubits/quantinfer/actions/runs/52299671316) 未获 macOS 执行器，未进入编译。
- [52bc2f3 恢复 16 档后 Q4_K 整数与在线注意力](https://github.com/aiqubits/quantinfer/actions/runs/52292953773)，Xeon 8573C，双方限定 AVX2。核验编译特性、36 份原始分派记录、关联的严格与候选扩展质量报告摘要，复算六组均通过。按相同顺序，首字比 0.798/0.883/0.810/0.890/0.832/0.838，解码吞吐比 1.329/1.212/1.322/1.272/2.048/2.178，请求耗时比 0.769/0.844/0.798/0.864/0.812/0.638。

### 单行严格 Q4_0 AVX2 的下一个面板预取

- 相对 `fe26bc9`，输出面板有 16 列。第二次遍历解包高八列时，预取同一工作线程下一个面板的对应量化块。每块为四组 64 字节码字与一组 64 字节比例，限单行、至多 96 块，距离不超过 30 KiB。最后一个面板没有后继。增加两个工作线程按 32/16 列分片的逐位测试，覆盖单面板切片、输入宽度 1024/2048/3072 和超过门槛的情形。
- Xeon 8370C，`5ab343f7…` 模型对应 28 层全部 196 个真实投影矩阵，使用合成激活，按 QKV、输出、gate/up、down 分组，计入分配和并行调度，不计模型读取与打包。初筛五轮各 15 对，向前一块、四块、下一面板、混合预取的单线程进程 CPU 比 0.936/0.905/0.872/0.904，双线程 0.872/0.831/0.759/0.819。最终有界版本另测五轮各 21 对，逐次核验位模式。单/双线程 CPU 比 0.786/0.812，墙钟比 0.786/0.831，所有轮次均快于原实现。属于投影测试，尚不能推断整机速度。
- 另以 80 MiB 轮换合成面板检查，五轮各 21 对，四行 1024×1024 和 1024×3072 的 CPU 比 1.068 和 1.051。多行没有执行新预取。用上述 196 个真实矩阵补做三轮各 11 对单线程控制，二/三/四行 CPU 比 0.948/0.939/0.983，四行单轮范围 0.948～1.021，未复现持续回退。

### 严格 AVX‑512 单行 Q4_0 连续预取及 AVX2 复验

- 相对 `6884ff0`，AVX‑512 一次处理 16 列，单行时在当前线程的切片内向前预取 8 个 320 字节块，保留边界检查。补测 1/7/8/9 块与两个工作线程分片边界。多行版本试过消除逐行索引检查和改写切片寻址，四种形状的 5～8 行耗时没有稳定收益，均未采用。
- Xeon 8370C，沿用上述 196 矩阵的真实权重、合成激活投影试验。五轮各 15 对，向前 1/4/8/16/32 块的单线程 CPU 比 0.954/0.826/0.809/0.826/0.797，双线程 0.956/0.920/0.855/0.800/0.864。采用两种线程数都有收益的较短距离 8 块。最终代码五轮各 21 对，逐对核验全部输出位模式，单/双线程 CPU 比 0.840/0.844，墙钟比 0.839/0.846。没有改变多行预取策略，另测单线程二/三/四行三轮各九对，CPU 比 1.031/0.987/0.939，二行单轮范围 0.814～1.076。80 MiB 轮换合成面板的七种形状，单行 CPU 比 0.646～0.805，四行 0.822～1.075。以上不含装载、打包与注意力，整机须单独验收。
- [fe26bc9 限定 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52302467597)，EPYC 9V45，复核双方编译与运行路径、36 份原始记录和六组统计。按 26、256 各单/双线程和 2048 双线程生成 8、128，六组稳定，首字耗时比 1.526/1.503/1.676/1.725/1.526/1.531，解码吞吐比 1.036/1.153/1.161/1.284/1.751/1.896，整请求耗时比 1.226/1.125/1.555/1.538/1.484/1.056。解码均过线，预填充和首字均失败。末组预填充 gate/up、QKV、GQA、down 占 30.8%、20.7%、19.5%、15.6%。
- [fe26bc9 AVX2 内存](https://github.com/aiqubits/quantinfer/actions/runs/52302474442)，复核六种输入与分块的成对记录，28 层缓存状态均一致，峰值预算至少余 2,435,020 字节，保留内存误差为零，独立 logits 最大误差 0.000079155。[CI 原生探针](https://github.com/aiqubits/quantinfer/actions/runs/52302462395/job/161752468007) 的 QKV 24 面板九对，AMX 相对 VNNI 单/双线程 0.995/1.010，未获得稳定加速。BF16 配对点积 18 项均慢于 FMA，暂保留显式开关。`6884ff0` 的 [CI](https://github.com/aiqubits/quantinfer/actions/runs/52303864987/job/161757351008) 仅验证了 AMX 安全回退。

### 原生 BF16 预填充的共享权重对

- 相对 `b298007`，同一投影任务先转换至多 32 行、64 深度的激活。对每个 32 列面板，首八行计算时保留交错后的 BF16 权重对，其余行重复使用，只有一组时跳过写入。交错次数由每个面板最多四次降到一次。栈上激活和权重各 4 KiB，无模型副本，奇数 K 继续补零，维持原有点积顺序与最终列序。仅用于显式 BF16 点积，不改变解码或默认投影。
- 本地 8370C 缺少原生 BF16。用舍入到最近偶数、每对先高后低的 F32 融合乘加替代两条 BF16 指令，对照标量算法逐位核验 1～32 行、15 个 K、32/96/128 列，共 1,440 种形状。另在原生测试中加入 139 深度、96 列、9～32 行非整数输入，与每八行重新交错比较每个输出位模式。发布版 CPU 53 项与 SIMD 61 项、格式和 Clippy 通过，硬件专属测试在本机走回退或跳过。
- 仅筛选访存方式时，用 AVX‑512 VNNI 的 16 位整数点积代替 BF16 指令，两端用同一替代且核验输出。七轮各 21 对，1024×1024、1024×3072、3072×1024 的线程 CPU 计时，13/26/32 行耗时比范围 0.772～0.975，4/8 行 0.877～1.072。淘汰了 13 行寄存器分组及全行数预先交错。这个替代试验不能判断 BF16 实机性能。须另核原生点积相对 FMA、配对质量和同 GGUF 的整机对标。

### 云端分项复核与工作流状态

- [73d827e CPU SIMD 原生探针](https://github.com/aiqubits/quantinfer/actions/runs/52306320634/job/161765606839) 执行了原生 BF16 的跨组逐位测试。三种形状、两种线程数、8/26/128 行各七对，BF16 相对同机 FMA 的 18 个中位数比为 0.602～0.959，中位数 0.641，128 行六项为 0.624～0.643。最大相对 L2 为 0.001508。该机 AMX 走回退，与 `fe26bc9` 的 AMX 实机不同，不能将两机比值的变化归因于新代码。
- [73d827e 原生 BF16 与在线注意力](https://github.com/aiqubits/quantinfer/actions/runs/52306323854)，重算标准质量配对，双方 PIQA 原始和归一化正确数均为 22/23，困惑度比分别为 1.0000003、1.0002009。候选命中全部 18,228 次合格投影和 68,320 行在线注意力。这只是该工作流的质量阶段。
- [6884ff0 限定 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52303871617)，Xeon 8370C。核验双方执行指令集、同一模型和 36 份原始记录，复算六组五对均稳定。26、256 各单/双线程和 2048 双线程生成 8、128 的首字耗时比为 1.269/1.302/1.540/1.572/1.492/1.486，解码吞吐比 1.454/1.439/1.645/1.455/1.908/2.073，请求耗时比 0.906/0.915/1.344/1.380/1.445/0.999。预填充与首字均未通过，解码均通过。末组预填充 gate/up、GQA、QKV、down 占 27.8%、25.6%、18.6%、14.5%。
- 核对本节写入前记录中的 289 个不同工作流编号，14 个工作流终态为取消。取消的工作流中只引用已完成的作业或样本。更正 `9d102ac` 与 `4dfe91f` 先前误记的整轮结论。`fe26bc9`、`6884ff0`、`b298007` 的性能回归工作流成功，常规 CI、模型一致性与校准量化均随新推送取消，不能计为通过。

### 严格 AVX‑512 预取后的整机复核

- [b298007 同 GGUF](https://github.com/aiqubits/quantinfer/actions/runs/52305129937)，EPYC 9V74。核验 AVX‑512 严格投影、共享输出头、注意力及 36 份预热与正式报告，重新计算五对统计。按 26、256 各单/双线程和 2048 双线程生成 8、128，六组均稳定。相对 llama.cpp 的首字耗时比为 1.259/1.402/1.447/1.558/1.427/1.424，解码吞吐比为 1.490/1.536/1.806/1.534/1.808/1.976，请求耗时比为 0.930/0.939/1.294/1.362/1.385/0.974。六组解码均通过，预填充和首字均未达标。末组预填充 GQA、gate/up、QKV 和 down 分别占 29.3%、26.3%、17.6% 和 13.1%。

### 双线程短输入的严格 Q4_0 AVX‑512 行分组

- 相对 `73d827e`，只有严格 AVX‑512 的 16～48 行、双线程采用每线程一到三个分组、每组最多八行。26 行由 4/4/4/4/4/4/2 改为 7/7/7/5。单行解码、单线程、更大的线程池、显式整数激活、AVX2、49 行以上均不变。新增 15/16/17、24/26/32/34、48/49 和 63 行边界测试。
- 本地 8370C，以 `5ab343f7…` 的 Qwen3 权重和合成激活按实际投影分组交替计时，每次轮换真实层，计入 Rayon 调度和输出分配，核对逐位相同。26 行每次四层、五轮各 11 对，5/6/7/8 行相对 4 行 CPU 比为 0.933/0.881/0.924/0.950。用统一分组公式、每次三层、五轮各 13 对，16/24/26/32/48 行 CPU 比 0.928/0.965/0.905/1.003/0.903，墙钟比 0.860/0.966/0.897/1.030/0.829。另以每次两层、五轮各 11 对，32 行 CPU 与墙钟比 0.904/0.930，63 行 0.966/1.070。
- 先对 16～63 行候选做双线程整模型独立进程对照，含 128 和 256 对照输入，共 36 对。每次五份完整 logits、四个贪心 token 和 28 层缓存摘要一致。26 输入 18 次预填充中位数 520→549 ms，未改动的解码也从 364 变成 415 ms。未改调度的 128 和 256 输入预填充比为 1.231 和 0.722，进程间波动大。
- 随后在同一进程复用已加载权重，临时测试程序每次前向交替调度，独立建立缓存，核对每个 logit 位模式和 28 层缓存，排除首次预热。26 输入两批 15 和 30 对，预填充墙钟中位数分别为 352.04→323.76、625.73→581.62 ms，进程 CPU 中位数分别为 591.91→550.16、936.91→890.15 ms。逐对墙钟比的中位数分别为 1.040 和 0.990，不能认定整机稳定提速。16/32/48 输入分别测 5/9/5 对，墙钟中位数比 0.945/1.001/0.974。63 输入两批 9 和 18 对，墙钟中位数均升高，1034.54→1080.27、1053.20→1068.89 ms，故保留每线程四组附近的原调度。临时开关未进入仓库。
- [73d827e 原生 BF16 配对](https://github.com/aiqubits/quantinfer/actions/runs/52306323854) 完成。EPYC 9V45，核对两份质量文件、参考、同一 GGUF 的摘要和 36 份原始运行报告。复算六组均稳定且无贪心分歧，解码吞吐比 1.396/1.240/1.492/1.336/1.801/1.923，请求耗时比 0.840/0.940/0.935/1.028/0.970/0.681。首字比 1.175/1.402/1.057/1.221/1.018/1.007，26 单双线程和 256 双线程仍超限。原工作流只据解码判定通过，完整验收字段为假。[Metal 复测](https://github.com/aiqubits/quantinfer/actions/runs/52306618048/job/161766497567) 再次未获得 macOS 执行器，未运行任何编译步骤。

### AVX2 单行 W8A8 权重预取

- 仅在显式整数激活的 AVX2 Q8_0 单行路径，在本线程的输出切片内向前预取八个 576 字节块。每块含八组码字和十六个比例。增加 1/2/3/4/5/7/8/9/32/96 块、两段 32/16 列工作切片的逐位标量对照，覆盖 −128、127、交错符号、正负极值激活与全零激活。
- 本地 8370C，以 Qwen3 的 196 个投影形状构造合成 W8 权重及已量化激活，按层和实际分组遍历，计入分配与调度，逐次核对所有结果的位模式。初筛五轮各 13 对，提前 2/4/8 块的 AVX2 单线程 CPU 比 0.899/0.872/0.841，双线程 0.940/0.898/0.859。再测五轮各 21 对，八块 AVX2 单/双线程 CPU 比 0.820/0.849，墙钟比 0.807/0.862。二/三/四行未启用预取，另测三轮各九对 CPU 比 1.043/1.021/0.978。VNNI 两块预取的双线程墙钟比 1.022，未采纳。这里仅为合成投影测量，真实 GGUF 的质量与整机性能分开验证。
- 合并两项面板改动后，本地发布版 CPU 53 项、SIMD 62 项、`ggml_panel_probe` 和 `w8_panel_probe` 各一项，格式检查和 Clippy 均通过。

### 双线程 BF16 原生点积的分列投影

- `cc19610` 中 26 行在两个线程上分别处理 13 行，每个线程要访问全部权重。显式原生 BF16 现在对 16～32 行、K 至少 1024、N 为 64 的倍数且在 1024～4096 内的投影按列对半分，沿用权重行跨度，同一线程的首八行交错后可直接复用。与 F32 共享拆分前的边界检查和结果拼接，右半临时区最多 256 KiB，分配失败回退按行。保留 F32 原有分派条件，严格 BF16、F16、单行和单线程未启用新的列拆分。
- 本地主机仅有 AVX‑512 VNNI。用两次 FMA 模拟 BF16 点积，按 1～32 行、15 种 K、64/192/256 列，核验左右半幅与整行、标量参考的 1,440 种逐位结果。另用前述 VNNI 替代试验比较按行和按列调度，计入两线程分配和拼接，五轮各 31 对，四种形状与六种行数的 24 组 CPU 比 0.741～0.925，墙钟比 0.695～0.967。26 行 1024×1024、1024×3072、2048×1024、3072×1024 的墙钟比分别为 0.846/0.967/0.932/0.772。替代指令的结果只用于选择候选。原生探针另以相同 BF16 输入对比两种调度，核验每个结果位模式并打印九对中位耗时。
- 本地发布版 CPU 54 项、SIMD 63 项、无 SIMD 28 项、基准脚本 122 项、一致性脚本 28 项，格式、Clippy 和三个相关工作流的语法检查通过。新增原生路径、调度计数和整机对照仍需有 BF16 的执行器验证。[cc19610 的 CPU SIMD 作业](https://github.com/aiqubits/quantinfer/actions/runs/52310202771/job/161778640516) 已运行 W8 极值和 Q4 分组测试，BF16 18 组相对 FMA 耗时比为 0.665～1.162，中位数 0.812，该作业未命中 AMX。[73d827e CI](https://github.com/aiqubits/quantinfer/actions/runs/52306320634) 已通过，模型一致性和校准量化因新提交取消。

### 严格 Q4_0、在线 W8A8 和 BF16 分列复核

- [cc19610 两端 AVX‑512 严格 Q4_0](https://github.com/aiqubits/quantinfer/actions/runs/52310205092)，Xeon 6975P‑C，重新核对含预热的 36 份运行记录、同一 GGUF 摘要、双方 ISA、投影、注意力和五对中位数。26 单/双线程、256 单/双线程、2048 双线程输出 8/128 的首字耗时比分别为 1.393、1.472、2.398、2.477、1.799、1.793，均超过 1.10。六组贪心序列相同，解码吞吐比 1.155～2.438，三组请求耗时超限。不同主机的绝对值与比值都不能用来隔离本次调度的增量。另测 16/32/64 行、四种投影，按 16/64/128/256/512 列重复使用同一组权重，三轮各 11 对，12 种形状的线程 CPU 耗时比中位数分别为 1.068/1.042/1.022/1.010/1.056，逐位相同，均未采用。
- [cc19610 两端 AVX2 W8A8 与在线注意力](https://github.com/aiqubits/quantinfer/actions/runs/52310210932)，Xeon 6975P‑C。复核双方标准任务报告、参考与模型摘要。PIQA 原始和长度归一正确数两侧均为 22/22，困惑度参考比分别为 0.996948 和 0.989746。复核 36 份原始运行的 ISA、内核及模型摘要，重算六组各五对，贪心输出一致，首字比 0.620～0.699、解码吞吐比 1.340～2.718、请求比 0.523～0.730，全部达标。此项只覆盖显式整数激活和在线注意力。该提交的常规 CI、模型一致性和校准量化被取消。
- [ca0a024 原生 BF16 与 AMX 探针](https://github.com/aiqubits/quantinfer/actions/runs/52311431132/job/161782894064)，双线程 26 行各九对，分列和按行输出逐位相同。1024×1024 为 564822 → 579193 ns，慢 2.54%。1024×3072、3072×1024 分别为 1895746 → 1844078、1036008 → 942280 ns，快 2.72% 和 9.05%。保留方阵回退，跨机器复验后再决定范围。18 组原生 BF16 相对 FMA 耗时比为 0.968～1.449，中位数 1.263，最大相对 L2 为 0.001508。AMX 的 24 个 QKV 面板全部命中，单、双线程相对 VNNI 中位耗时比为 0.952、0.942。[BF16 与在线注意力](https://github.com/aiqubits/quantinfer/actions/runs/52311436266) 标准质量两侧均为 22/23，困惑度比为 1.0000003 和 1.0002009。首轮性能执行器不支持所需指令集，单独重试了该作业。

### AVX2 严格 K 投影复用解包结果

- 对照 `ca0a024`，通用 GGUF 输出行的 Q4_K、Q5_K、Q6_K 将每次解包后复用的令牌由最多 16 个增加到 32 个，按工作线程剩余行选择 8/16/24/32 行，少于八行的独立任务仍走原路径。严格保留逐项乘加顺序。常驻仿射面板已覆盖 Qwen3 的 Q4_K、Q5_K，Q6_K 直接使用本次改动。单令牌解码和显式整数激活保持原分派。
- 单核合成 K 为 1024 和 3072，输出 512 列，三种格式。逐位对照，三轮每轮 13 对，先取各形状的配对线程 CPU 时间比中位数，再对六种组合取中位数。8/17/24/26/32/64 行分别为 0.577/0.699/0.762/0.915/0.856/0.902。64 行中有一组为 1.113。AVX‑512 的 64 行候选比原 32 行慢 20.3%，未采用。
- 发布版 1024×1024 探针，三种格式、1/26/256 行、单/双线程，AVX2 七轮、AVX‑512 三轮，输出位模式全部一致。共享主机墙钟离散，连未改的单行 AVX2 也有 0.538～1.571 的配对中位耗时比，不据此判断性能。补测 AVX2 九轮进程 CPU 时间，Q6_K 256 行单、双线程配对比为 0.721 和 0.847，26 行为 0.655 和 0.979。
- 将手动同 GGUF 的 AVX2 严格检查扩展至三种 K 格式。逐次核对双方指令集、投影类型、内核、注意力和分阶段覆盖。Q6_K 按实际 128 行分块和工作线程分片计算应命中的 SIMD 行数，排除填充、短标量分片和解码。Q4_K 和 Q5_K 核验各自的仿射面板。整数、融合和紧凑路径继续要求独立质量证据。发布版 Rust 六个包共 240 项、服务端 7 项、基准脚本 123 项、一致性脚本 28 项通过，格式、Clippy、无 SIMD 编译及工作流语法检查通过。Q6_K 的整机速度待验收。

### BF16 分列与有序注意力的后续筛选

- [ca0a024 BF16 与在线注意力重跑](https://github.com/aiqubits/quantinfer/actions/runs/52311436266) 在 Xeon 6973P‑C 完成。重算质量文件、同一 GGUF 和参考摘要，核对 36 份原始记录、BF16 调用、在线注意力及解码分组。按 26、256 各单/双线程及 2048 双线程输出 8/128，五对首字耗时比为 1.165、1.457、1.200、1.224、1.017、1.052。六组输出一致，解码吞吐比 1.228～2.123，均通过。256 双线程的请求比 1.111，四组短输入首字超限，整体验收未通过。该提交的常规 CI、模型一致性和校准量化被取消。
- [4077b4d 原生 BF16 作业](https://github.com/aiqubits/quantinfer/actions/runs/52314782781/job/161794284992) 对相同的三种形状重新测量，26 行双线程分列与按行逐位一致，耗时比分别为 0.983、1.004 和 0.921。前两种的变化方向与上台机器不同，仅下投影两次均改善。18 组原生 BF16 相对 FMA 比为 0.395～0.908，中位数 0.623，最大相对 L2 为 0.001508。此机不具备 AMX。
- 单核 Xeon 8370C、有序 AVX‑512 F32 KV，尝试在可见长度 128～896 时给 64/128 查询行分配四组分数，三轮每轮九对。128 查询行在 128 和 256 位置的线程 CPU 比为 0.912 和 0.975，在 896 位置为 1.240。另把长输入双组八键改为四组四键，32 行各 13 对，三轮中位比在 1024、2048、4096 位置为 0.991、0.980、1.095。输出逐位相同，均未采用。

### 双线程 AVX2 F32 常驻权重与逐位复核

- 对照 `4077b4d`，显式 FMA 及 AVX2 双线程加载 GGML F32 投影时，按 16 列连续存放所有输入深度。复用原有权重检查和 Q/K 通道重排，常驻字节数不变。只选 K 和 N 在 1024～4096、K 为 512 的倍数、N 为 128 的倍数 的投影。8～32 行分两半输出列，临时区最多 256 KiB。超过 32 行按行分工。深度每 512 个元素一组，最多六个令牌复用同一段权重。解码与短于八行的尾块保持独立乘、加。换用未选择该布局的后端时按原始逻辑顺序恢复权重。未改变单线程、AVX‑512、默认有序算术和原生行主序加载。
- 合成矩阵按 1024×1024、1024×3072、2048×1024、3072×1024 依次比较。单线程 26 行的直接遍历耗时比分别为 1.196、1.013、1.192、1.220，因此未对单线程启用。双线程新内核三轮各 17 对，计入输出分配、分列拼接和线程调度，逐位一致。26 行的配对进程 CPU 时间比中位数为 0.898、0.804、0.984、0.845，128 行为 0.893、0.810、0.774、0.849。运行时再打包激活的方案没有稳定优势。
- 从 Qwen3‑0.6B 的 28 层读出 196 个真实 BF16 投影并提升到 F32，激活为固定种子的合成数据。每个投影预热一对、交替实测三对，先对每个投影取中位数，再对同一形状取中位数。双线程，未计加载和准备权重。单行首轮两侧各自按半行并行，复测在另一组亲和核上按新程序的两任务调度，每个投影九对。全部输出逐位一致。云端同时有编译工作，保留每组回退。数据仅代表投影内核。

| 输入 × 输出 | 矩阵数 | 单行 | 单行复测 | 26 行 | 128 行 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1024 × 1024 | 56 | 0.940 | 0.871 | 0.805 | 0.742 |
| 1024 × 2048 | 28 | 1.085 | 0.957 | 0.837 | 0.743 |
| 1024 × 3072 | 56 | 1.0002 | 0.975 | 1.010 | 0.775 |
| 2048 × 1024 | 28 | 0.803 | 0.947 | 0.884 | 0.719 |
| 3072 × 1024 | 28 | 0.741 | 0.857 | 0.981 | 0.769 |
| 全部 | 196 | 0.925 | 0.896 | 0.913 | 0.755 |

- 发布版六个 Rust 包 243 项、CLI 生成 10 项、服务端 7 项、基准脚本 124 项、一致性脚本 28 项通过。覆盖 1～17 行、正负值相消、跨深度分块、旋转通道、后端切换、无效尺寸、截断输入和真实命令行报告。单层 1024 隐藏维的 GGUF 运行中，单、双线程生成序列相同。双线程预填充 7 次和解码 14 次命中新布局，单线程零次。强制双端 AVX2 的 F32 FMA 对标要求每个分块和解码步骤分别核验全部 196 个矩阵。标准质量和整机速度待验收。

### 双线程严格 F32 与 AVX2 对标复查

- [4077b4d 的 Q6_K 对标](https://github.com/aiqubits/quantinfer/actions/runs/52314788821) 未通过。在 Xeon 6975P-C 上复核归档 18059231897，36 个含预热的样本均命中指定路径，六组贪心序列相同。依次为 26、256 输入各一、双线程，以及 2048 输入双线程生成 8、128 个 token。相对同 GGUF 的 llama.cpp，首字耗时比为 1.501、1.694、1.915、1.932、1.618、1.621，解码吞吐比为 0.697、0.777、0.763、0.852、1.661、1.719，整请求耗时比为 1.460、1.427、1.773、1.705、1.541、1.001。短输入解码的 FFN 占约 46%，输出头占 19%～20%。仅扩大分块无法解决短输入的解包成本。
- [8871965 的 F32 FMA 公开质量](https://github.com/aiqubits/quantinfer/actions/runs/52317738593) 标准集通过。归档 18059069702 的两项困惑度比约为 1.0000002 和 1.00000002，PIQA 两种计分两侧均为 22/23。单线程质量检查未覆盖双线程专用布局，整机对标另计。
- 双线程 AVX2 + FMA 机器在严格模式也使用 F32 常驻布局。六行内核按输入顺序单独乘加，解码与小尾块保留原有的独立累加。修正命令行静态分派记录与实际命中不一致的问题。强制 AVX2 严格对标对每个样本检查投影布局、预填充与解码的调用数。
- 本地用 Qwen3-0.6B 的 196 个真实 BF16 投影转 F32，固定生成激活，预热一次后交替计时三对，逐矩阵取比值中位数再汇总。初测单线程的单行 CPU 耗时比 1.033，故保持单线程原路径。双线程最终实现相对旧有序内核，1、26、128 行的进程 CPU 耗时比中位数为 0.893、0.518、0.686，墙钟比为 0.894、0.505、0.678，分别有 124、180、180 个投影的 CPU 用时下降。所有输出逐位一致。这是内核对照，严格模式整机性能仍待验收。
- 发布版六包 243 项、CLI 生成 10 项、服务端 7 项、基准脚本 125 项、一致性脚本 28 项通过，格式、Clippy、无 SIMD 编译与工作流检查通过。

### 严格 Q6_K 的 AVX2 常驻权重

- 针对 [4077b4d](https://github.com/aiqubits/quantinfer/actions/runs/52314788821) 的短输入缺口，加载 GGML 权重时，直接按旋转通道重排为 16 路。每四个六位码值仍占三字节，第四个码分散到前三个字节的高两位。块和子块尺度原样保留，16 路共 3392 字节，与内存中 16 个原始块相同。文件格式、默认计算顺序、整数激活和原生 QIF 均保持不变。载入检查非有限尺度及维数，旧布局、非整齐输出宽度或不支持的后端沿用原路径。切换后端可无损还原输出行。
- AVX2 解码按输入顺序累加 16 个独立输出。预填充只展开当前 256×16 权重，每工作线程 16 KiB，多个输入行复用，沿用有序 F32 六行乘加内核。命令行和公开质量检查均统计实际命中行数。限定 AVX2 的整机比较要求每个样本的预填充、解码都覆盖全部 196 个投影，末尾单行也计入。
- Xeon 8370C 单核，固定合成权重与激活。对比原直接解码和 8/16/32 行有序预填充，先逐位核对，预热后交替测三轮，每轮解码 31 对、预填充 7 对。取各轮线程 CPU 耗时比中位数再对三轮取中位数。1024×1024、1024×2048、1024×3072、2048×1024、3072×1024 的单行耗时比为 0.519、0.521、0.524、0.477、0.521。8/16/26/32/64/128 行按五种形状汇总为 0.698、0.744、0.677、0.748、0.713、0.680。30 组中 29 组加快，32 行方阵慢 1.4%。整机和公开质量待验收。
- 发布版六包 245 项、命令行生成 11 项、服务端 7 项、基准脚本 125 项、一致性脚本 28 项通过。无 SIMD 编译和 Clippy 通过。单层 Qwen3 的 129 输入、2 输出触发 903 和 14 个 Q6_K 投影行，单、双线程均与标量生成一致。

### F32 FMA 双线程外部验收和严格 Q4_0 试验

- [8871965 的两端 AVX2 实测](https://github.com/aiqubits/quantinfer/actions/runs/52317738593)，EPYC 7763。复核 18059903971 与 18059069702 的源提交、任务报告、参考和同一 GGUF 摘要，逐条检查 36 份含预热的 CPU 分派、FMA 和在线注意力计数。按 26、256 各单/双线程和 2048 双线程生成 8、128 排列，首字比 1.555、0.912、1.572、0.881、0.868、0.862，解码吞吐比 1.282、1.204、1.374、1.256、1.580、1.688，请求耗时比 1.034、0.852、1.393、0.861、0.859、0.726。五对实测的六组贪心输出均一致，六组解码通过，四组双线程均通过全请求门槛。单线程两组首字和 256 输入的请求耗时未通过。
- 严格 Q4_0 AVX‑512F 保持二叉归约树，以每个激活对应 16 项乘积表查找代替逐项乘法，四种合成形状、三轮各 13 对。单行、4 行、8 行的线程 CPU 耗时比中位数为 0.974、0.990、1.538。改为两行宽度逐次消费，三轮各 23 对，1/2/4/6/8 行为 0.963、0.967、1.046、1.070、1.150。另沿令牌向量化 16 行，四种形状均变慢。三种试验输出逐位一致，保留原实现。

### 严格 Q6_K 的 AVX‑512 和严格 F32 的双线程复核

- 沿用 3444104 的常驻 Q6_K 字节与尺度布局，AVX‑512F 单行直接累加 16 个输出，多行将激活按令牌转置，复用 Q4_K、Q5_K 的有序 16、32、64 行循环。三个格式在编译期分别展开。另试过在循环中调用统一的解包函数，AVX2 下 Q4_K、Q5_K 的 128 行六组耗时比几何均值达 1.097，未采用。严格外部对标支持限定两端为 AVX‑512，要求 K 格式的 196 个投影在预填充和解码逐行命中。
- Xeon 8370C 固定一个核，沿用上节五种形状，对比 3444104 的 AVX‑512 路径。每轮单行 21 对、多行 7 对，交替计时三轮并逐位对照。按各形状线程 CPU 中位数比汇总，1/8/13/16/26/32/64/128 行为 0.443、0.774、0.819、0.849、0.861、0.789、0.849、0.970。128 行 1024×1024、1024×2048 首轮汇总为 1.153、1.129，分别以五轮各 19 对复测为 0.984、0.853。同次复测 13 行为 0.934、0.947，16 行为 1.027、0.904，26 行为 0.975、1.058，短输入个别形状仍有波动。发布版六包 245 项、命令行生成 11 项、服务端 7 项、基准脚本 126 项、一致性脚本 28 项、无 SIMD 编译和 Clippy 均通过。整机待验收。
- [2eea67a 严格 AVX2 F32](https://github.com/aiqubits/quantinfer/actions/runs/52320112042) 的 Xeon 6973P-C 产物 18063055155，经复核 36 份原始样本的 GGUF、ISA、投影及注意力计数，六组贪心输出均一致。按上节顺序，首字耗时比 1.842、1.224、1.803、1.262、1.227、1.197，解码吞吐比 1.217、1.303、1.273、1.329、1.868、2.052，请求耗时比 1.074、0.878、1.487、1.090、1.172、0.761。六组解码通过，六组首字仍未通过。常规 CI 通过，模型一致性和校准任务取消，[Metal](https://github.com/aiqubits/quantinfer/actions/runs/52320106902) 因无可用 macOS arm64 运行器未完成。

### AVX2 单线程 F32 常驻布局和 Q6_K 的整机复核

- AVX2 且支持 FMA 的主机上，单线程也按输入深度连续存储 16 个投影输出，直接在调用线程执行。短尾和解码沿四个权重流提前读取 24 个深度位置，末尾限制在同一面板内。双线程分列、分行及共享输出头保持原路径。仅显式启用融合时才对足够长的输入使用 FMA。命令行与同 GGUF 比较均核对单、双线程预填充和解码的实际投影调用次数，公开任务也按每批 196 次校验。发布版六包 245 项、生成集成 11 项、基准脚本 126 项、一致性脚本 28 项、无 SIMD 编译和 Clippy 均通过。
- Xeon 8370C 上读取 Qwen3‑0.6B 的全部 196 个投影，将 BF16 权重精确扩为 F32，配固定合成激活，逐次核对输出位。单线程解码对比原行主序，每矩阵预热后交替 11 对，先取配对进程 CPU 耗时比中位数，再对 196 个矩阵取中位。仅重排、提前 24 行、提前 8 行分别为 0.924、0.838、0.858。提前 24 行在 157 个矩阵上加快。双线程按九对复测，预取对比原面板中位比 0.988，但总 CPU 时间比 1.051，保留原策略。
- 单线程对照原解码和每次最多 32 行的 FMA 预填充，每矩阵预热后交替三对，1、26、128 行的进程 CPU 中位比为 0.855、0.892、0.744，墙钟为 0.850、0.922、0.747。分别有 128、125、173 个矩阵的 CPU 时间降低，26 行方阵墙钟中位比 1.012。另一候选将 1024/2048/3072 深度编译为常量，严格双线程 128 行在 196 个矩阵上仅 93 个加快，CPU 中位比 1.010，未采用。
- [3444104 严格 Q6_K](https://github.com/aiqubits/quantinfer/actions/runs/52324021030) 的 EPYC 9V74 产物 18063516290，含预热 36 份均核对 GGUF、双方 AVX2、严格面板与注意力。按 26、256 各单/双线程及 2048 双线程输出 8/128 排列，五对贪心输出一致，首字耗时比为 0.931、1.165、1.399、1.496、1.350、1.352，解码吞吐比为 0.904、1.119、1.040、1.217、1.585、1.638，请求耗时比 1.016、1.011、1.329、1.344、1.317、1.000。26 单线程解码和其余五组首字未通过。单核合成复测将六位码改为构造浮点尾数、展开四组或预取后续字节，每轮 41 对、三轮五种形状，均未稳定改善，保留现有解码。

### 严格 Q6_K 双端 AVX‑512 首次整机实测

- [e7ae83e](https://github.com/aiqubits/quantinfer/actions/runs/52327027904) 的 EPYC 9V45 产物 18063164310，复核参考指令集、36 份原始报告的 GGUF、共享输出头、Q6_K 内核及注意力计数。六组贪心输出均一致，按上节顺序，首字耗时比为 1.285、1.460、2.097、2.129、1.637、1.654，解码吞吐比为 1.165、1.564、1.345、1.577、2.028、2.078，请求耗时比为 1.015、0.860、1.631、1.484、1.513、0.858。
- 六组解码中位数达到速度要求，但 256 输入单线程参考、双线程 QuantInfer 的五对解码最大最小比分别为 1.342、1.280，超过 1.25。计时稳定性和六组首字均未通过。[同提交复测](https://github.com/aiqubits/quantinfer/actions/runs/52329167591) 单列，不覆盖首轮。

### Q4_K 可选整数激活的两组候选尺度

- 默认严格路径、GGUF 布局、Q5_K 和 Q6_K 均不变。保留每 16 输入的整数倍率。在 256 项内分别将峰值映射至 127、126，比较两套舍入码值。以逐元素平方误差之和为第一项，以每 32 项误差总和的平方除以 32 再求和为第二项。仅在第一项和两项总和都严格下降时选 126，同分保留 127。该裁决在拟合前完成，选用相应码值的最小二乘公共尺度。仍只量化两次。标量、AVX2 与 VNNI 使用相同求和顺序，校验两组码值、正负半整数、极限、平局和非有限输入。
- 先筛选激活误差与投影误差。仅把取整边界由 127 改到 127.5 的三批投影总平方误差比为 0.99246。用两组候选先选步长再重量化，三次编码的单核耗时中位比在 26/128/2048 输入下为 1.539、1.548、1.474，未采用。
- 从 31,755 行 1024 维真实激活以间隔 31、偏移 0 和 15 取两批互斥样本，配合 Qwen3 第 0、13、27 层 Q/K/Gate 各 64 个真实权重行。对照 f3b31c9 和双精度投影参考，采用两次编码后的 590,400 和 589,824 个输出平方误差比分别为 0.95380、0.96476，最大绝对误差由 0.74933、0.91715 降至 0.68758、0.66868。独立模拟的九组误差首批均改善，第二批六组改善，最大单组比 1.032。另 131,072 个合成权重输出的误差比 0.92452。三批均逐位核对 AVX2 与 VNNI 点积，仍需独立检验两种注意力模式的扩展公开质量。
- 首次回归中独立解码仍按旧规则二次舍入，现独立枚举两组候选并用双精度直接解正规方程。保留原误差界，发布版 CPU 54 项、SIMD 67 项和 Clippy 通过。
- Xeon 8370C 固定一核，三轮每轮 51 对，交替计时，取线程 CPU 比的中位数再取三轮中位数。26/128/2048 输入的独立编码比为 1.226、1.120、1.141。含编码、打包和合成 1024×1024 投影的 26/128 输入，AVX2 为 1.000、1.034，VNNI 为 1.032、0.989。并发编译期间单轮波动较大，整机对标单列。
- [3444104 限定 AVX2 的 Q6_K 扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52324028042) 产物 18063252813，重算两份报告并核对模型、参考、协议和可执行文件摘要。严格与整数的 PIQA 原始/归一化正确数为 178/181、176/181，困惑度比为 1.00328、1.01145，均通过。严格侧命中 4,464,880 个常驻投影行，整数侧命中 163,072 次 Q6_K 整数投影，未出现混用。f3b31c9 的本地服务端 7 项通过。

### 单线程 F32 公开质量复核

- [f3b31c9 双端 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52329354696) 的标准公开任务产物 18065410848。两份报告的源码提交、模型及独立参考一致，PIQA 均为 22/23。严格与 FMA 的困惑度比分别为 1.00000020、1.00000002，独立逐 token 负对数似然最大绝对误差分别为 0.000103、0.000088，质量均通过。两侧各有 20,384 次 F32 常驻投影。严格侧融合与在线注意力均为零，实验侧融合 18,228 次、在线查询 68,320 行。速度按另外的五对计时验收。

### 有序预填充的键复用和 64 行激活分块

- AVX2 多组 F32 注意力对每个工作线程的可见长度 512～2048、至少两个四查询块启用六键循环。每次载入一个键坐标，在两组查询上按相同深度顺序分别乘加。因果三角区和落单的查询块单独处理。短输入、其余长度和非分组路径保留原分派。覆盖六键边界、奇数组、遮罩内非有限值、输出尾部，以及 511/512/2048/2049 切换点。
- Xeon 8370C 固定单核，F32 16/8/128 因果 GQA 合成输入，逐次按位比较所有输出。64 行原型，五轮各 15 对，按每轮配对线程 CPU 时间比中位数再取中位数，512/1024/2048/4096 个可见位置为 0.840/0.943/0.921/1.030。包含实际分派条件的版本，五轮各 11 对，511/512/1024/1536/2048/2049 位置为 1.070/0.999/0.978/0.930/0.966/1.049。边界外的旧循环也有波动，暂不推断整机增益。
- AVX‑512 严格 Q4_K、Q5_K 与 Q6_K 在 64 行循环内按 64 个输入深度复用激活。每次在输出组之间反复访问的激活从 64 KiB 变为 16 KiB，中间和写回原工作区，逐位保留 K 顺序。16/32 行仍取完整 256 项。单核合成 1024×1024、1024×3072 和 3072×1024，五轮各 19 对。Q6_K 的 64/128 行在线程 CPU 上的三形状中位比为 0.919/0.973，Q4_K 和 Q5_K 的六组中位比为 0.963/0.955，最慢的一组为 1.038。另对 32、33、63、64 和 65 行核对边界。
- [e7ae83e 同提交复测](https://github.com/aiqubits/quantinfer/actions/runs/52329167591) 分配到 EPYC 9V74。对产物 18065547230 重算五对验收并逐条核对含预热的 36 份报告。按 26、256 各单/双线程及 2048 双线程输出 8/128 排列，贪心输出一致，计时稳定。首字耗时比为 1.805、1.569、2.419、2.423、1.902、1.899，解码吞吐比为 1.050、1.262、1.202、1.316、1.526、1.593，请求耗时比 1.348、1.075、2.064、1.918、1.821、1.214。六组解码通过，六组首字均未达标。
- [e7ae83e 扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52327034963) 产物 18063109775 的实际 ISA 为 AVX‑512，严格/整数的命中计数和 PIQA 与 3444104 AVX2 一致，困惑度比分别为 1.00328、1.01145。两个任务的 GGUF 相同，独立参考摘要不同，分别复核后两侧实际损失和正确数均一致。

- 发布版六包 246 项、命令行生成 11 项、服务端 7 项、基准脚本 126 项、一致性脚本 28 项、工作流语法检查、无 SIMD 编译和 Clippy 通过。对比 f3b31c9，校准 GGML Q4_0 的 5ab343f7… GGUF 双线程限定 AVX2，128 行分块，26/256/2048 输入各生成四步。严格投影 980/1176/3920 次，各组生成、759,680 个 logits 和 28 层所有 K/V 的摘要逐位相同。两个独立进程峰值 RSS 为 2,599,148 和 2,598,784 KiB。2048 输入的预填充单次墙钟为 93.48 和 64.78 秒，26 输入为 0.50 和 0.92 秒，短输入不经过新循环。受主机波动影响，此处只验收输出与内存，性能另行配对。

### 词表头筛选与服务测量条件

- 用 5ab343f7… GGUF 的真实 151936×1024 共享词表检查 AVX2 BF16 解码。固定合成输入，每次逐位核对，三轮各 17 组，轮换原版和五个候选。按偶奇列展开后配合提前 32 行预取，单、双线程进程 CPU 中位比为 0.931/1.011，墙钟为 0.967/1.050。改为 16 位交织展开、只预取一条缓存行、整行预取和跨面板预取，均未在两个线程数稳定改善。保留原路径。
- 复查共享云主机，允许的处理器 0、1、2 均属于节点 0，容器 CPU 配额相当于两核。用服务验收同一计数器测量连续四个 15 秒窗口，各核抢占率 22.41%～45.86%。这些窗口有编译负载，只用来判断当前环境是否适合测量。双核 HTTP 仍需独立驱动核及不超过 1% 的抢占率，多节点亲和性、内存归属、带宽及尾延迟仍待实机验收。

### f3b31c9 两端 AVX2 的常驻 F32 配对与 5d9d136 堆审计

- [严格 F32](https://github.com/aiqubits/quantinfer/actions/runs/52329365110) 产物 18066840673，在 EPYC 7763 上对照同一 GGUF。重算五对数据并逐条核对含预热的 36 份原始报告。按 26 单/双、256 单/双、2048 双线程生成 8/128 token 排列，首字比 1.027、1.058、1.091、1.133、1.136、1.133，解码吞吐比 1.273、1.203、1.346、1.285、1.545、1.670。六组输出一致，解码通过。后三组首字超过 1.10，2048 生成 8 个 token 的整请求比 1.111。
- [FMA 与在线注意力](https://github.com/aiqubits/quantinfer/actions/runs/52329354696) 产物 18064898881，与质量产物 18065410848 的同源模型和参考摘要一致。核对 36 份原始报告，EPYC 9V45 上同顺序首字比 0.952、0.962、0.911、0.980、0.930、0.928，解码吞吐比 1.327、1.267、1.399、1.300、1.653、1.706。26 单线程参考端的预填充、首字和解码最大最小比分别为 1.257、1.257 和 1.392，超过 1.25。保留失败，另外五组通过。
- [5d9d136 AVX2 原生 F32 审计](https://github.com/aiqubits/quantinfer/actions/runs/52333222247) 产物 18066043761。核对协议、测试代码、分配器、模型和独立参考摘要。单线程 12 份初次与复用记录均符合预算。2048 输入、32/64/128 行每块，峰值申请量分别至多 472203488、474120416、477036768 字节，非权重预算分别为 474981632、478221312、483496960 字节。三组均保留 470679552 字节，28 层 KV 逐层摘要一致，各命中 57344 行有序注意力。所有记录的最大独立 logits 误差为 0.00007916。此项只覆盖原生 F32 堆申请。

### 严格 Q4_0、Q6_K 与有序 Q4_K 扩展质量复核

- [5d9d136 两端 AVX2 严格 Q4_0](https://github.com/aiqubits/quantinfer/actions/runs/52333204885)，产物 18067047868，Xeon 6975P‑C。重算五对结果并核对含预热的 36 份报告。按 26 单/双、256 单/双、2048 双线程生成 8/128 token 排列，首字比 0.990、1.060、1.187、1.198、1.141、1.144，解码吞吐比 1.343、1.293、1.361、1.322、2.370、2.494。输出一致，稳定性通过，26 两组全请求通过，256 和 2048 的首字仍未达标。2048 长生成预填充的 Gate/Up、GQA、QKV、Down 各占 28.1%、25.2%、18.8%、14.1%。
- [5d9d136 两端 AVX‑512 严格 Q6_K](https://github.com/aiqubits/quantinfer/actions/runs/52333213964)，产物 18065968503，EPYC 9V74。同样核对 36 份报告，顺序同上。首字比 1.801、1.588、2.470、2.434、1.919、1.914，解码吞吐比 1.070、1.232、1.183、1.324、1.528、1.598。输出一致，解码通过，首字均超过 1.10。
- [d7dd06c 限定 AVX2 校准 Q4_K](https://github.com/aiqubits/quantinfer/actions/runs/52331230322)，产物 18067077970。重算有序注意力单线程扩展质量，严格和双网格整数路径的 PIQA 原始/归一化答对数为 175/181 和 175/182，困惑度比分别为 1.060746 与 1.063023。整数路径原先归一化答对 180 题，本次达到 181 题的下限。在线注意力另验。
- AVX‑512 严格 Q4_0 试验，按 16 个 token 转置激活，在各输出列按原来的 16、8、4、2、1 树进行乘加。Xeon 8370C 单核四种合成矩阵，三轮各 11 对，按位一致。各形状配对 CPU 时间比取中位，再跨轮和形状取中位。16、32、64、128 行分别为 1.495、1.317、1.268、1.232，未采用。

### AVX‑512 常驻 GGML F32 的成对输出面板

- 1～2 线程沿用 AVX2 的加载条件和 16 列物理布局。两个相邻面板共用一次输入广播，13 行 × 32 列展开，256 深度一片，权重工作集为 32 KiB。尾部依次取 8、4、2、1 行。单行和小于 8 行的短尾按原顺序乘加，按列宽使用八或四个独立流，预取不越过各自的深度末尾。融合只在显式开启且投影至少 8 行时使用。保留原始行布局作为不支持的尺寸和线程配置的回退。
- Xeon 8370C，Qwen3‑0.6B 的 196 组真实 BF16 权重逐项展开为 F32，合成激活，按旧行布局核与新布局核交替，预热一对后各三对。每组先取进程 CPU 耗时比中位数，再跨 196 组取中位数。最初 13×16 融合原型的 26/128 行比为 1.059/1.069，弃用。下表为最终内核源码独立编译的 13×32 版本，每次均按位对照，含双线程列拆分和结果合并。共享主机有并发编译，此处只筛选算子，不作端到端结论。

| 投影 | 工作线程 | 单行 | 26 行 | 128 行 |
| --- | ---: | ---: | ---: | ---: |
| 严格 | 1 | 0.889 | 0.422 | 0.453 |
| 严格 | 2 | 0.804 | 0.322 | 0.452 |
| 显式融合 | 1 | 0.866 | 0.485 | 0.483 |
| 显式融合 | 2 | 0.809 | 0.521 | 0.527 |

- 发布版六包 246 项、CLI 生成 11 项、基准脚本 127 项和一致性脚本 28 项通过。已检查无 SIMD 后端构建、Clippy、格式及工作流。常驻面板对照遍历 1～26 行和各半宽，运行时对照覆盖 129 行。CLI 对两种 ISA、两种运算和两种线程数核对预填充及解码命中。严格对标支持同时限定两端 AVX‑512，检查 13×32 派发、无融合和全量调用。自动检测线程和指令集时也拒绝缺少常驻投影计数。整机速度、任务质量和服务回归另验。

### 双网格 Q4_K 在线质量与双端 F32 常驻投影核验

- [d7dd06c 双网格与在线注意力](https://github.com/aiqubits/quantinfer/actions/runs/52331236378) 的扩展质量产物 18068042068。单线程 AVX2 复核 560896 行在线注意力，严格与整数路径分别答对 175/181、174/181 题（原始/归一化，共 256 题），困惑度比分别为 1.060746 和 1.063578。两侧达标。相对旧拟合的在线整数结果 177/182 有小幅下降，新版有序和在线均通过既有门槛。
- [5d9d136 限定 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52336804154) 的 18068396158 和 [caf32fd 实际 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52337641466) 的 18067777432。分别重算标准 F32 质量对比。每份对照和候选均完成 20384 次面板投影。对照的融合和在线行数为零，候选有 18228 次融合投影和 68320 行在线注意力。两次严格和融合结果均答对 22/23 题，困惑度比分别为 1.00000020 与 1.00000002。caf32fd 服务端发布测试 7 项通过。
- 5d9d136 的常规 CI 已通过，模型一致性和校准量化任务已取消，后续提交单独追踪。

### AVX‑512 严格 K 权重的双面板预填充

- Q4_K、Q5_K 与 Q6_K 的每个工作线程处理 8～128 行、输出列数为 32 的倍数时，将相邻的两组 16 列权重各解包 256 个深度，交给有序 13×32 乘加。解包的权重共用 32 KiB 栈空间，保持原有常驻布局、输入顺序和独立乘加。其余形状回到原有令牌分块。单行解码和整数激活路径不变。
- CLI 的 `paired_k_rows_prefill` 汇总各工作线程实际完成的行数，和常驻投影覆盖率分开核对。双线程最后 15 行的任务分为 8 行和 7 行，前者命中双面板。针对每个工作线程及各自回退的逐位测试覆盖三种格式、AVX2 与 AVX‑512、16/32/48/64 输出列、跨两个输入块和 129 行边界。命令行检查完整块命中和最后一行回退。
- Xeon 8370C，单核交替五轮，每轮预热一对后测 13 对。对照 caf32fd 的原始令牌分块，合成投影 1024×1024、1024×3072、3072×1024，逐次按位核对输出。下表依次取每对线程 CPU 耗时比、各轮和各形状中位数。共享主机有并发编译，只用于筛选。另试过将尾部按四行或八行分组写回原工作区，部分形状回退，未采用。

| 格式 | 8 行 | 13 行 | 16 行 | 26 行 | 32 行 | 64 行 | 128 行 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K | 0.480 | 0.753 | 0.983 | 0.660 | 0.888 | 0.781 | 0.835 |
| Q5_K | 0.561 | 0.745 | 0.900 | 0.698 | 0.925 | 0.793 | 0.861 |
| Q6_K | 0.486 | 0.661 | 0.971 | 0.740 | 0.880 | 0.779 | 0.806 |

- 检查中发现原 CLI 测试未指定分块，129 行会一次送入投影。明确测试 128 和 129 两种分块。前者仅最后一行走单行路径，后者单线程超出上限，双线程分别完成 65 和 64 行。修正后的 CLI 生成 11 项、发布版六包 246 项、基准脚本 128 项和一致性脚本 28 项通过，格式、Clippy 与无 SIMD 编译通过。整机验收另记。

### AVX2 有序 Q4_K 与 Q5_K 的输出列分块

- 对具备 AVX2、FMA 与 F16C 的处理器，每个工作线程处理 8～128 个输入时，按 16 输出列解包 256 深度的权重。使用 16 KiB 栈暂存和既有 6×16 有序内核。每个输入维度仍先乘后加。Q5_K 恰好 16 行时保留原令牌内核。Q6_K、单行解码、整数激活及 AVX‑512 不变。
- Xeon 8370C，固定一核合成 1024×1024、1024×3072、3072×1024，原 AVX2 令牌内核作对照。七轮各预热一对后交替 13 对，核对每个输出位，取线程 CPU 时间比中位数，再取轮次和形状中位数。共享主机有并发编译。16 行的 Q5_K 原型在 1024×1024、3072×1024 为 1.046、1.071，故在该行数不启用。另测 9/12/15/17/24/30/31/33/63/127 行，三轮各 9 对，Q4_K 和 Q5_K 的逐行中位比分别为 0.531～0.892、0.565～0.887。

| 格式 | 8 行 | 13 行 | 16 行 | 26 行 | 32 行 | 64 行 | 128 行 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K | 0.551 | 0.825 | 0.951 | 0.755 | 0.926 | 0.846 | 0.853 |
| Q5_K | 0.550 | 0.832 | 1.046（未启用） | 0.743 | 0.943 | 0.885 | 0.852 |

- `avx2_affine_rows_prefill` 从实际完成的工作线程分片汇总。双线程 Q5_K 在 31、32、33 行时每个投影分别命中 15、0、17 行。检查两个阶段的实际计数和常驻面板总行数，拒绝混入双面板命中或解码误报。13c5288 的服务端回归 7 项通过。

- 发布版六包 246 项、CLI 生成 12 项、基准脚本 129 项和一致性脚本 28 项通过，Clippy、格式、工作流和无 SIMD 编译通过。实际 CLI 另用两种 GGUF 格式检查 15/26/32/33 行的双线程分配。整机验收另记。

### d7dd06c 在线 Q4_K 首次整机对照

- [限定 AVX2 同机配对](https://github.com/aiqubits/quantinfer/actions/runs/52331236378/attempts/1) 产物 18068997995，EPYC 9V45。核对 36 份含预热的原始报告，并与质量产物 18068042068 的源码、模型、参考和控制组及候选报告摘要交叉验证。按 26、256 单/双，2048 双线程生成 8/128 token 排列，首字比 0.741、0.829、0.708、0.764、0.777、0.774，解码吞吐比 1.564、1.608、1.668、1.672、2.030、2.129。输出一致，五组全项通过。256 双线程的 QuantInfer 解码最大最小比 1.437，超过 1.25。保留本轮失败，已对同一提交单独发起性能复验。

### 常驻 F32 与严格 K 双面板的整机对照

每行按 26 单线程、26 双线程、256 单线程、256 双线程、2048 双线程生成 8 和 128 token 排列。各组预热一对并交替计时五对。用同 GGUF 的 llama.cpp 作分母，首字越低越好，解码越高越好。已重算比较结果并核对每个产物的 36 份 QuantInfer 原始报告，含投影、注意力及模型摘要。

| 版本与产物 | 主机 | 首字耗时比 | 解码吞吐比 | 结论 |
| --- | --- | --- | --- | --- |
| [5d9d136 F32 FMA 在线，双端 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52336804154) 18067849774 | EPYC 7763 | 0.879 / 0.905 / 0.835 / 0.887 / 0.866 / 0.846 | 1.267 / 1.179 / 1.332 / 1.261 / 1.539 / 1.671 | 六组全项通过 |
| [caf32fd F32 FMA 在线，实际 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52337641466) 18068862662 | Xeon 6975P‑C | 0.759 / 0.828 / 0.873 / 0.954 / 0.794 / 0.802 | 1.179 / 1.098 / 1.241 / 1.176 / 1.655 / 1.794 | 六组全项通过 |
| [caf32fd 严格 F32](https://github.com/aiqubits/quantinfer/actions/runs/52337631674) 18068304503 | EPYC 9V74 | 1.177 / 1.180 / 1.387 / 1.376 / 1.322 / 1.319 | 0.985 / 1.117 / 0.979 / 1.143 / 1.291 / 1.369 | 六组解码通过，首字均超限 |
| [13c5288 严格 Q4_K](https://github.com/aiqubits/quantinfer/actions/runs/52339781921) 18068943086 | EPYC 9V45 | 1.105 / 1.307 / 1.332 / 1.375 / 1.256 / 1.251 | 1.309 / 1.356 / 1.463 / 1.443 / 1.932 / 2.038 | 26 双线程参考解码波动 1.294，首字均超限 |
| [13c5288 严格 Q5_K](https://github.com/aiqubits/quantinfer/actions/runs/52339788404) 18070127305 | Xeon 8370C | 1.255 / 1.510 / 1.837 / 1.984 / 1.609 / 1.606 | 1.047 / 0.985 / 1.141 / 1.101 / 1.596 / 1.674 | 26 双线程参考首字波动 1.319，首字均超限 |
| [13c5288 严格 Q6_K](https://github.com/aiqubits/quantinfer/actions/runs/52339774856) 18070286245 | Xeon 6975P‑C | 0.971 / 1.155 / 1.368 / 1.403 / 1.261 / 1.262 | 1.353 / 1.224 / 1.502 / 1.222 / 2.103 / 2.216 | 六组解码通过，仅 26 单线程全项通过 |

- 前两项分别与公开质量产物 18068396158、18067777432 双向核对控制和候选的源码、模型、参考与报告摘要。第二项核对 QuantInfer 实际 13×32 投影，不推定参考端构建特性。后四项要求双方 AVX‑512。严格与融合路径的验收分开。
- 另测有序 AVX‑512 GQA，32 个查询复用六个键。固定单核，32 和 64 行，1024～8192 上七种长度，三轮各 11 对。两种行数在 2048 的线程 CPU 耗时比分别为 1.111 和 1.017，在 8192 为 1.020 和 1.087，未启用。
- 严格 Q4_0 的 AVX‑512 循环，分别预分行切片和消除逐行索引检查，四种形状各三轮，每轮 41 对。八行的线程 CPU 时间比为 1.101 和 1.144，两种方案均未采用。

### 严格 AVX2 Q4_0 的 1024 维行分块和对标复算

- 对照 fa9d024，1024 维的单、双线程投影在每个线程平均至少 24 行时，共用一次解包的输入上限从 16 增至 32 行。每线程最多 128 KiB，原有 3072 维的 192 KiB 上限不变。调用入口拒绝 17～32 行搭配其他深度。解码、深层切片、整数激活以及 AVX‑512 的行数不变。
- Xeon 8370C，校准 GGUF `5ab343f7…eee4a631` 的 28 层共 140 组 1024 维权重，合成激活。每组预热一对，交替五对，逐位复核输出。按投影取配对比中位数，再跨投影取中位数。26 行单线程、128 行单线程和 128 行双线程的 CPU 时间比为 0.958、0.953、0.972，墙钟比为 0.953、0.950、0.999。另两轮相同权重的双线程 CPU 时间比为 0.963、0.970。独立的合成形状探针 128×1024×3072 单线程墙钟比曾达 1.254，当时同时编译。真实权重中同形状 56 个投影的墙钟中位比为 0.945，仍需整机测量。
- 整模型限定 AVX2，两线程、128 行分块。26、256、2048 输入各用五次完整词表共 759680 个 logits，四个贪心 token 及 28 层逐层 KV 摘要与旧严格参考全部一致。面板调用为 980、1176、3920，未走整数激活。整组峰值 RSS 2598884 KiB，上轮参考为 2598784 KiB。单次内存观测不替代专门审计。
- 现在对标脚本按协议核对 6～8 个工况和输入序列、逐样本生成长度、计时与门槛复算。工作流摘要单列历史解码门槛和全请求结论。在已有 118 份完整产物上重放，两项结论均与原记录一致。保留原始门槛、计时顺序和工作流触发条件。
- 发布版六包 247 项、CLI 生成 12 项、服务 7 项、基准工具 130 项、一致性 28 项、格式、Clippy、无 SIMD 编译及工作流静态检查通过。另执行了 `strict_avx2_panel_probe`，扩展逐位对照至 32 行和不同深度下的非法分块。

### fa9d024 严格 AVX2 Q5_K 与 d7dd06c 的在线复验

- [fa9d024 限定双端 AVX2 的 Q5_K](https://github.com/aiqubits/quantinfer/actions/runs/52341659758)，产物 18070193282，EPYC 9V45。逐次确认常驻面板命中、线程分片和注意力。按 26、256 单/双、2048 双线程生成 8/128 排列，六组均稳定，首字比 1.313、1.638、1.656、1.730、1.467、1.459，解码比 0.550、0.737、0.647、0.813、1.269、1.290。短输入解码与所有首字仍需优化，单线程 26 输入的门控、上投影和下投影占解码约 52%。fa9d024 常规 CI 通过，Metal 工作流失败，其运行器作业显示已取消。
- [d7dd06c 的第二次限定 AVX2 对照](https://github.com/aiqubits/quantinfer/actions/runs/52331236378/attempts/2)，EPYC 9V45，产物 18071155794，再次对齐质量证据 18068042068 并核查 36 份报告。六组首字比 0.750、0.852、0.729、0.778、0.786、0.773，解码比 1.602、1.627、1.805、1.650、2.117、2.231。26 单线程 QuantInfer 解码最大最小比 1.2503，超出 1.25。两轮各有五组通过，未合并样本或放宽门槛。

### b9b23d1 严格 Q4_0 的标准质量与 fa9d024 严格 Q4_K 复算

- [b9b23d1 标准质量](https://github.com/aiqubits/quantinfer/actions/runs/52345019283)，产物 18072155400，校准 GGML Q4_0，单线程 AVX2。按每题两项损失重新选答案，32 题的原始与归一化答对数为 23、22。重算 1024 个预测 token，困惑度 59.64171，参考比 1.13925。命中 20384 次严格投影，无整数激活或在线注意力。
- [fa9d024 限定 AVX2 的严格 Q4_K](https://github.com/aiqubits/quantinfer/actions/runs/52341652944)，Xeon 6973P‑C，产物 18072150116。核验双方指令集、36 份预热和正式报告，六组输出一致，均稳定。按 26、256 单/双及 2048 双线程生成 8/128 排列。首字比 1.178、1.347、1.307、1.345、1.268、1.257，解码比 1.012、0.907、1.087、0.939、1.850、1.964。双线程短输入解码与全部首字超限。

### AVX2 严格 Q5_K 单行按相邻输入解包

- 单个输出面板的一次加载覆盖相邻两行的十六个输出通道。按组用固定移位将高位放到每字节的第 4 位，再合并低四位，分开解量化。仍按 0～255 输入顺序逐项乘、加，未扩大常驻权重。预填充解包、Q4_K、整数激活及 AVX‑512 保留原路径。
- Xeon 8370C，四种输入输出形状 1024×1024、1024×3072、2048×1024 和 3072×1024，随机合成面板，逐位核对。对照 b9b23d1 单行实现，固定一核，五轮各 131 对，逐形状与轮次取线程 CPU 时间比中位数，再跨 20 组取中位数，为 0.955，18 组小于 1。
- 按 Qwen3 的 28 层和 196 个投影连续读取 107520 个合成面板，单、双线程预热一对后各 29 对，所有输出按位一致。进程 CPU 时间比分别为 0.916、0.959，墙钟比分别为 0.940、0.913。Q4_K 另试两面板共享输入，单、双线程 CPU 比为 1.120、1.069，均未采用。
- 新增 256 个逐位置脉冲输入，逐个输出通道解算第五位和每个半字节，覆盖同一字节的不同组及相邻字节。六包发布测试 248 项、CLI 生成 12 项、基准工具 130 项、一致性 28 项通过。Clippy、无 SIMD 编译、工作流及格式检查通过。整机结果另记。

### b9b23d1 的 AVX2 内存复核与服务线程放置

- [原生 F32 内存审计](https://github.com/aiqubits/quantinfer/actions/runs/52345012839)，产物 18070499635。重新校验模型、协议、测试与分配器源码、独立参考摘要。12 条单线程记录全部通过，逐个长度的 28 层 KV 摘要一致，最大独立 logit 误差 0.00008488。2048 输入的 32、64、128 行分块，峰值申请分别不超过 472203488、474120416、477036768 字节。此审计验证原生 F32 的预算和输出。GGML Q4_0 的分块工作区另用整模型测量。该版 CI 中的 Linux CPU SIMD 通过，整组 CI、校准量化及模型一致性随后取消。
- 此前多 NUMA 复本加载后只核对线程数和每个线程允许的 CPU 范围。同一节点内两个推理线程都受限于同一核心时仍可能通过。现按各线程可用集合查找互不冲突的物理核分配，报告 `loaded.possible_cpu_by_worker`。这个映射说明可以同时分核，不代表观察到了实际运行在哪一核。
- 对一至四个线程的 50978 种非空亲和性组合逐项与全排列验证器比较，结论全部一致。Linux 节点 0 的两个测试线程分配到 CPU 0 和 1 时通过，同限于 CPU 0 时被拒绝。当前授权可见的 CPU 0～2 都属于节点 0，容器配额为两核。编译时连续四个 15 秒窗口的两核组合抢占率为 20.39%～32.79%，只作环境诊断。双核服务性能、跨节点内存、IMC 带宽、吞吐和尾延迟仍待实机验收。

### 严格 AVX‑512F Q4_K 单行按相邻输入解包

- 相对 fd4d4b1，Q4_K 单行从两个相邻位置收集 32 字节，取出当前组低四位或高四位，再按输入原顺序解量化和累加。原先的半精度尺度、最小值和常驻权重不变。逐位置测试覆盖 AVX2 和 AVX‑512 的 Q4_K、Q5_K。
- Xeon 8370C，按 28 层 196 个投影连续读取合成权重，与原单行实现交替，核对全部输出位。无并发编译时，Q4_K 与 Q5_K 的共用原型在两组核心上各测 29 对。Q4_K 单/双线程的进程 CPU 时间比分别为 0.812/0.844、0.902/0.775。Q5_K 对应 1.070/1.024、1.032/1.021，保留原实现。简化为 Q4_K 专用后再测 41 对，单/双线程进程 CPU 时间比 0.920/0.866，墙钟比 0.923/0.907。

- AVX‑512 Q5_K 另试每次加载四个相邻位置，35 对的单、双线程 CPU 时间比为 1.089、1.109，未采用。fd4d4b1 的发布版服务端测试 7 项通过。本轮六包发布测试 248 项、CLI 生成 12 项、基准工具 130 项及一致性检查 30 项通过，Clippy、无 SIMD 编译、格式及工作流静态检查通过。

### 严格 Q4_0 与 Q5_K 的 AVX2 五对整机复核

按 26、256 单/双线程各生成 8，再到 2048 双线程生成 8/128 排列。核对 GGUF、双方指令集、注意力和投影计数，含预热每种格式各 36 份报告。两次均无缺组，逐 token 一致。跨主机结果不能用来计算代码改动的增益。

- [b9b23d1 严格 Q4_0](https://github.com/aiqubits/quantinfer/actions/runs/52345006585)，EPYC 9V74，产物 18072367873。首字比 1.380、1.426、1.563、1.589、1.431、1.437，解码比 0.920、1.049、1.048、1.136、1.541、1.637。六组首字及 26 单线程解码未达标。2048 长生成的预填充中，门控和上投影共占 29.5%，注意力占 21.8%。
- [fd4d4b1 严格 Q5_K](https://github.com/aiqubits/quantinfer/actions/runs/52346735704)，Xeon 6975P‑C，产物 18071298823。首字比 1.071、1.285、1.468、1.524、1.354、1.364，解码比 1.151、0.940、1.212、0.985、1.857、1.868。仅 26 单线程整请求达标，双线程 26 解码比低于 0.95。
- [fd4d4b1 校准 Q5_K 标准质量](https://github.com/aiqubits/quantinfer/actions/runs/52346742978)，产物 18072965826。复算 1024 个预测位置的负对数似然以及 32 题 PIQA。严格和整数激活的困惑度比分别为 1.02459、1.02321，原始/归一化答对数 22/22、22/23，两侧通过。单线程 AVX2 严格面板 544488 行，整数调用 20384 次。该版 Linux CPU SIMD 和性能回归通过，CI 整组、模型一致性及校准量化后续取消。

### f9ba015 的 Q4_K、分页与双线程服务证据

- [AVX‑512 严格 Q4_K](https://github.com/aiqubits/quantinfer/actions/runs/52348141066)，EPYC 9V45，产物 18073596043。36 份报告的双端指令集、投影、注意力和输出核对通过。沿用上节顺序，首字比 1.110、1.338、1.355、1.421、1.262、1.268，解码比 0.970、1.109、1.113、1.209、1.718、1.765。前两组的参考首字及第三组的两端解码最大/最小比超过 1.25，均不能验收。后三组稳定，解码通过，首字未通过。
- 本地发布版加载校准 Q4_0（5ab343f758ea），限制为节点 0，服务 CPU 0/1，客户端 CPU 2。连续和 16 token 分页各执行一次单路和一次四路并发 SSE，共 10 条流。26 输入生成 4 个 token，均与严格参考一致。每种布局合批 4 步、15 次序列参与、严格 Q4 投影 1764 次。分页 GQA 行数分别为 0 和 4060，VmHWM 分别为 2428132 和 2428136 KiB。两个推理线程存在不同核心的可行分配，匿名及映射页只在本节点。空闲时四个连续 15 秒窗口中，仅一轮两核组合抢占率不超过 1%。这里只验证单节点功能与放置。
- 严格预填充另试将每头 32 行的中间和保存在连续缓冲区，逐行间隔 0 或 16 个附加元素。AVX2 和 AVX‑512，32/64 行，序列末端 256、512、1024、1536、2048、4096，各三轮 11 对逐位一致。2048 处跨轮线程 CPU 时间比中位数为 0.928～1.173，收益不稳定，保留原路径。

### HTTP 对标的复算

- 完成计时后按所选单核或双核协议复核全部输入、并发度、逐 token 到达时间、禁用 ID、合批及各投影计数，从原始请求重新计算 p95、吞吐、抢占和稳定性。预热只检查证据，计时继续使用五对。工作流摘要显示各组比值和未通过原因。
- 以相同协议复算 47741f7 单核长输入 96 条流（产物 18025708634）和 9780a5e 双核短输入 192 条流，前者通过，后者仍有抢占与波动超限。a17d677 的两份旧版报告缺少 AVX2 投影计数，无法按当前协议确认完整性。未补造计数。
- 六包发布测试 248 项、CLI 生成 12 项、服务 7 项、基准工具 132 项及一致性检查 30 项通过，Clippy、格式、无 SIMD 编译和工作流静态检查通过。另行执行内存、采样及质量测试共 7 项通过，两个需要外部资产的用例默认忽略，T‑MAC 在该功能配置下没有运行。

- 随后启用 T‑MAC 和 CPU SIMD，后端、LUT 集成和 CLI 的 6、3、3 项测试通过，命中 AVX2。另有三个手动测试未运行。
- [f9ba015 校准 Q4_K 标准质量](https://github.com/aiqubits/quantinfer/actions/runs/52348156682)，产物 18072478471，核对 1024 个位置与 32 题。严格及整数激活困惑度比分别为 1.06984、1.07083，两侧 PIQA 原始及归一化均答对 22 题。严格面板 544488 行，整数调用 20384 次。该作业为单线程 AVX2，不能代替本次 AVX‑512 内核的质量验证。
- AVX‑512 严格 Q4_0 预填充尝试在最后一步直接合并部分和与输出，限定 6/7 行或覆盖 5～8 行。四种投影尺寸，五轮每轮 71 对的逐形状线程 CPU 时间比中位数跨轮次和形状汇总后为 0.982～1.005，各形状未一致改善，未采用。

### f9ba015 的云端分页复验和 6aaede5 质量配对

- [连续与 16 token 分页服务](https://github.com/aiqubits/quantinfer/actions/runs/52348148686)，产物 18070984662。核验脚本、HTTP 助手和序列参考摘要，逐轮复核请求、拒绝、GQA 计数及两端延迟分位数。原生 QIF，两端均 71 轮、284 请求、71 次断开。连续端 302.04 秒，RSS 首尾五轮中位数 680832→681668 KiB。分页端 302.57 秒，690048→690432 KiB，分页 GQA 274736 行。重算公共轮次的分页/连续比，吞吐 0.9983、首字 p95 1.0042、逐 token p95 0.9956，均达标。512 token SSE 重载期间旧流逐位一致，失败重载保留注册表，切换成功后新别名可用，旧别名被拒。未与 llama.cpp 或跨节点服务合并计分。
- f9ba015 的 Linux CPU SIMD 通过。该作业无 AMX 和 VNNI，只验证安全回退。整组 CI 和模型一致性在下一次推送后取消。
- [6aaede5 的校准 Q4_0 标准质量与服务](https://github.com/aiqubits/quantinfer/actions/runs/52350646844)，质量产物 18072598673。严格和显式 AVX2 量化配合在线注意力的困惑度比分别为 1.13925 和 1.15010，PIQA 原始及归一化分别均为 23/32 和 22/32。两侧各 20384 次对应投影，候选 68320 行在线注意力。核对 1024 个预测位置和 32 题的原始得分，标准质量通过。服务结果单列。
- 严格 AVX‑512 K 类单行另试用向量置换查表替换整数向浮点转换，合成 196 个投影，交替 29 对。Q4_K 单、双线程进程 CPU 时间比 1.033、1.029，Q5_K 为 0.966、1.057。双线程均未改善，未采用。

### 双线程严格 K 面板的单行分组

- 对 Q4_K、Q5_K 和 Q6_K，同格式常驻面板的 QKV 和 gate/up 各提交一次。按矩阵分配任务，保留同一矩阵内 16 列一组的并行工作，允许另一线程接手。每个输出继续调用原有的有序内核。LoRA 逐项作用于各自的结果。线程数不等于二、输入有多行、混合格式、矩阵低于并行门槛或后端不支持时，继续逐项投影。
- 每层的两次分组单独计数，七个投影各自的行数仍须齐全。两线程 Qwen3‑0.6B 的每个解码步要求 56 组，128 行分块后只剩 1 行的预填充也须有 56 组。对未实际执行的调度尝试，算子追踪不再多算一次分组，紧凑浮点同样适用。
- 调度原型按 28 层、两种分组形状、三种 K 格式和两种 ISA 分开测量。先以 23 组交替样本比较整矩阵固定分工和细分列，再用另一组核心测 31 组。在后一次，细分列的墙钟比中位数范围为 0.714～0.923，固定分工有两组超过 1.06。正式实现另测。
- 六包发布测试 249 项、CLI 生成 12 项、服务 7 项、基准工具 133 项及一致性检查 30 项通过。Clippy、无 SIMD 编译、格式及工作流静态检查通过。Q6_K 的 CLI 用例核对 129 行输入在 128 和 129 分块下不同的分组计数。AVX2 的 Q4_K、Q5_K 测试同时核对多行预填充和两步解码。

正式发布后端对照本版本的逐矩阵入口。Xeon 8370C，CPU 0/1，同一进程，合成常驻权重，按 Qwen3 的 28 层连续执行 140 个 QKV、gate 和 up 投影。含输出分配和线程池调度，热身一对后交替 27 对，核对每个输出的全部位及每次分组从 0 到 56 的计数差。下表为分组/逐矩阵的配对中位数。共享主机的墙钟包含调度噪声，不能外推到完整解码。

| ISA | 权重 | 进程 CPU 时间比 | 墙钟比 |
| --- | --- | ---: | ---: |
| AVX2 | Q4_K | 0.908 | 0.789 |
| AVX2 | Q5_K | 0.996 | 0.911 |
| AVX2 | Q6_K | 0.967 | 0.813 |
| AVX‑512 | Q4_K | 0.939 | 0.852 |
| AVX‑512 | Q5_K | 0.957 | 0.869 |
| AVX‑512 | Q6_K | 0.927 | 0.803 |

### 严格 Q4_0 解码的双线程列分工与普通 RMSNorm

- 双线程、单行、严格 Q4_0、输入输出各 1024～3072 时将输出分成四段，每段起点对齐 16 列。保留原解码内核、单线程、整数激活和预填充路径。独立核对 1008、1024、1040、1056、1072、3072 和 3088 列，包含各类不等长的末段。
- Xeon 8370C，读取校准 GGUF 5ab343f758ea 的全部 196 个 Q4_0 投影，使用合成的输入向量，按每层 QKV、输出、gate/up、down 的顺序分组。核对所有浮点结果位。首轮 31 对，四、八、十六段相对原两段的墙钟比中位数，AVX2 为 0.963、0.998、1.043，AVX‑512 为 0.909、0.913、1.051。选择四段后，在 CPU 0/1、1/2 各交替 51 对。AVX2 进程 CPU 时间比分别为 0.984、0.977，墙钟比为 0.944、0.984。AVX‑512 进程 CPU 时间比为 0.979、0.981，墙钟比为 0.943、0.978。共享机器上的小幅收益须用整机对标复核。
- 普通 RMSNorm 的两组八行交替计算平方和，独立累加原通道序列。只用于 AVX2 已支持的 128～1024 宽度且至少 16 行，余下完整八行单独计算，尾部仍交给原调用方。宽矩阵、残差和融合 RoPE 保留单组。尝试按两行复用归一化权重、在八行转置中直接累加残差，均有多组退化，未采用。
- 在六组宽度、五组行数、普通和残差两种模式下逐位核对。第一版按切片引用写回，128 行残差的线程 CPU 时间比在七轮每轮 25 对时为 1.040，另九轮每轮 101 对时 64 行残差为 1.073。改为按值遍历缩放因子。最终版本轮换绑核，1024 宽的 16、26、64、128 行各九轮每轮 101 对，普通输入相对原八行的比值中位数为 0.862、0.957、0.908、0.979，残差为 1.018、0.999、0.970、0.984。六种宽度复测五轮每轮 25 对，1024 宽四组普通输入为 0.896、0.950、0.901、0.983，残差为 0.989、0.992、0.987、0.994。残差未见一致收益。

- Xeon 8370C 上的短输入预填充另试按投影并行。读取相同 GGUF 的 28 层 140 组 1024 维权重，26 行双线程，11 对。QKV 和 gate/up 分别改为按整矩阵分工，墙钟比中位数为 1.052 和 1.184。另 13 对改按两或四段输出列切分再合并，QKV 为 1.193、1.241，gate/up 为 0.904、0.863，单对波动过大，均未采用。

### 6aaede5 单核服务与 aa6af44 严格 K 复验

- [6aaede5 的 AVX2 整数激活加在线注意力](https://github.com/aiqubits/quantinfer/actions/runs/52350646844)，产物 18076395103。EPYC 7763，服务 CPU 0、客户端 CPU 2。对照产物 18072598673 的两份质量报告、参考、同一 GGUF 和驱动摘要，复算含预热的 192 条流。在 26 单路、26 四路、256 单路、256 四路下，各端每组计时 20 条。相对固定 llama.cpp 的吞吐为 1.680、1.481、1.620、1.778，p95 首字延迟比 0.553、0.622、0.605、0.523，p95 逐 token 延迟比 0.647、0.677、0.686、0.601。四组通过。双核服务和跨 NUMA 仍需独立结果。
- [aa6af44 常规 CI](https://github.com/aiqubits/quantinfer/actions/runs/52353516222) 七项通过。Linux SIMD 未命中 AMX，分组投影均走 VNNI。性能回归、T‑MAC、CUDA、WGPU、KleidiAI 和 GGUF 工作流通过。[强制 AVX‑512 的 Q4_K](https://github.com/aiqubits/quantinfer/actions/runs/52353531667) 缺少 AVX‑512F，未测得性能。
- 三份严格 K 报告按 26 单线程、26 双线程、256 单线程、256 双线程、2048 双线程生成 8 和 128 个 token 的顺序列出。核对每份报告的 36 次计时及预热和 6 次额外追踪，包括模型、输入、输出、KV、词表头、注意力以及两线程每个解码 token 的 56 个分组。六组均稳定且输出一致。解码要求至少 0.95，首字、预填充和请求耗时比均不高于 1.10 才计全请求通过。

| 指令集和模型 | 产物 | 首字耗时比 | 解码吞吐比 | 解码通过 | 全请求通过 |
| --- | --- | --- | --- | --- | --- |
| [AVX2 Q4_K，Xeon 6975P‑C](https://github.com/aiqubits/quantinfer/actions/runs/52353814214) | 18076705482 | 1.212、1.469、1.361、1.405、1.279、1.277 | 0.986、0.911、1.080、0.972、1.942、2.023 | 5/6 | 0/6 |
| [AVX2 Q5_K，Xeon 8573C](https://github.com/aiqubits/quantinfer/actions/runs/52353523076) | 18075911889 | 1.189、1.472、1.573、1.632、1.443、1.433 | 0.891、0.831、0.923、0.896、1.478、1.556 | 2/6 | 0/6 |
| [原生 AVX‑512 Q6_K，Xeon 8573C](https://github.com/aiqubits/quantinfer/actions/runs/52353539058) | 18075971552 | 1.068、1.279、1.455、1.521、1.342、1.348 | 1.288、1.185、1.294、1.235、1.788、1.886 | 6/6 | 1/6 |

### 单请求逐次原始记录验收

- 保存 llama.cpp 每个进程的输入、输出、线程、请求的上下文长度和计时 JSON。完成计时后从两端文件复算每个样本，重查 CLI 和 GGUF 摘要、两端 token、线程、上下文、解码时间及速率、KV 已用字节与预留 8 个位置的容量。检查独立算子追踪与正式测量输出一致。缺失或混用记录均不能通过完整复验。
- 上表三份及 5d9d136、b298007、cc19610、b9b23d1 四份 Q4_0 旧产物均通过新检查中的 QuantInfer 部分，共 294 组 JSON 与日志。旧版没有单独保存的 llama.cpp JSON，只能核对当时的汇总样本。

- 最终代码发布版六包 250 项、CLI 生成 12 项、服务 7 项、基准脚本 134 项及一致性脚本 30 项通过。通过 Clippy、无 SIMD 后端编译、格式及工作流静态检查。单独编译参考探针并加载校准 GGUF，26 输入的一、双线程 AVX‑512 各生成 8 个 token，两端输出及独立追踪一致，原始记录复核通过。每端每组仅一次，不能据此验收速度。
- 同一校准 GGUF，双线程限定 AVX2 严格路径，128 行分块。与 b9b23d1 及更早的严格参考相比，26、256、2048 输入各四步生成、759680 个 logits 的位及 28 层键值缓存摘要一致，严格投影分别为 980、1176、3920 次。当前进程的峰值 RSS 2599064 KiB，b9b23d1 为 2598884 KiB。正式内存、标准任务和两端整机性能待云端复核。

### 9978f75 的质量、内存与硬件覆盖

- [限定 AVX2 的严格标准任务](https://github.com/aiqubits/quantinfer/actions/runs/52357971113)，产物 18075259217 和参考 18077081072。核对参考摘要及同一校准 GGUF 5ab343f758ea，逐位置复算 1024 个负对数似然及 32 题 PIQA，困惑度 59.64171，与基线比 1.13925，原始及归一化答对 23、22 题。单线程，严格 Q4_0 投影 20384 次，标准门槛通过。
- [原生 F32 内存审计](https://github.com/aiqubits/quantinfer/actions/runs/52357979986)，产物 18077221077。核对协议、模型、独立序列参考、堆计数器和测试源码摘要。单线程 AVX2，26 输入分块 26、7、1，2048 输入分块 32、64、128，各两次。12 组均在计划内，同长度 28 层 KV 摘要一致，独立 logit 最大误差 0.00007916。三组长输入的实测最大申请分别为 472203488、474120416、477036768 字节，对应计划 474981632、478221312、483496960 字节。本项验收限于原生 F32 的增量 Rust 堆。
- [Linux SIMD](https://github.com/aiqubits/quantinfer/actions/runs/52357950635/job/161942199049) 验证 AMX 不可用时的安全退出，缺少 VNNI，跳过 AMX 投影。不能据此判定原生 AMX 通过。

### AVX2 深层 Q4_0 预填充和 Q5_K 单行预取

- 在 9978f75 基础上，严格 Q4_0 预填充的 2048 与 3072 输入通道复用 1024 维的行分工。只对单、双线程平均至少 24 行的投影放宽到 32 行。每次只重排 1024 个输入，最多 128 KiB。第二及第三段从上一段写回的 FP32 部分和继续，保留原块顺序和归约树。申请失败退回无需分配的四行路径。其他深度、AVX‑512 和动态量化的分块不变。
- Xeon 8370C，校准 GGUF 的 28 层各取注意力输出与 FFN down 两个投影，合成输入激活。两版 SIMD 源码在同一探针交替执行，每个投影预热一对再计时五对，按输出位逐一核对，先按层取中位数，再在 0/1、0/2、1/2 三组绑核的 84 个层测量中取中位数。探针的宽行路径与正式内核使用相同的切片，正式版另将深于 3072 的栈缓冲单独放在函数内，申请失败时直接走四行。共享机器上的小幅提升仍需整机对照。

| 输入通道 | 行数 | 线程 | 进程 CPU 时间比 | 墙钟比 | CPU 时间降低的组数 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 26 | 1 | 0.9924 | 0.9941 | 45/84 |
| 2048 | 128 | 1 | 0.9770 | 0.9771 | 47/84 |
| 2048 | 128 | 2 | 0.9892 | 0.9926 | 46/84 |
| 3072 | 26 | 1 | 0.9597 | 0.9627 | 51/84 |
| 3072 | 128 | 1 | 0.9858 | 0.9828 | 44/84 |
| 3072 | 128 | 2 | 0.9657 | 0.9856 | 51/84 |

- 严格 Q5_K 单行在 16 列范围内预取下一块的尺度、参数和高位平面。合成数据按 Qwen3 的 28 层、196 个投影连续访问 107520 个面板。首轮 25 对，单、双线程 CPU 时间比为 0.8885、0.9592。对 Q4_K 反而为 1.1175、1.0817，故只启用 Q5_K。单独对照选定方案，每组绑核 39 对，合并 117 对的单、双线程 CPU 时间比中位数为 0.9510、0.9460，墙钟比 0.9479、0.9657。单独看 CPU 1/2，双线程墙钟比为 1.0459。所有输出逐位相同。新用例验证 1、2、3、4、8、12 块的最后一个面板以及各通道的高位。
- 发布版六包 251 项、CLI 生成 12 项、服务端 7 项、基准工具 134 项及一致性脚本 32 项通过，另核对 Clippy、格式、无 SIMD 后端编译和工作流语法。校准 GGUF 5ab343f758ea，双线程严格 AVX2，128 行分块，对比 9978f75 和更早的参考。26、256、2048 输入各四步生成、759680 个 logits 及 28 层全部 KV 摘要逐位相同，严格投影分别为 980、1176、3920 次。峰值 RSS 从 2599064 变为 2598796 KiB。2048 输入两次单独观测的预填充耗时分别为 66.68、83.25 秒，缺少交替配对，不能据此判定回归或加速。

### 多节点服务的工作线程 CPU 时间

- 仅在显式分配至少两个服务线程时采集。第一轮允许创建线程池，第一轮和末轮完成后分别读取 Linux 线程 ID、启动时刻和用户态与内核态的累计 CPU 时钟计数。核对每个线程与末轮的绑核检查一致，替换、缺失或时钟未增长均拒绝。单独运行及并发运行的每 token CPU 秒数以第一轮之后的实际交付量计算，每轮三个完整 8 token 响应加一个断开前的首 token。两阶段从原始计数复算，并保留并发与独立两者的比值。
- 这项测量确认每个线程实际消耗了 CPU 时间，不能定位线程具体运行在哪个核心或证明并行执行时长。原有吞吐、延迟及内存控制器计数仍按各自窗口统计。
- 单节点本地复核使用同一校准 GGUF，服务绑定 CPU 0、1，客户端绑定 CPU 2。连续和每页 16 个 token 两种布局各 10 轮、40 请求，含 10 次主动断流，均无拒绝、预留已清空且 RSS 检查通过。均实际执行 80 个批量步骤，分页注意力分别处理 0、35280 行。末九轮各交付 225 个 token，双线程分别消耗 32.46 和 30.64 秒、28.73 和 26.51 秒，合计每 token 0.28044、0.24551 CPU 秒。共享主机的 CPU 0、1 在服务负载下六次 10 秒采样的 steal 占比 16.6%～46.8%，超过 1% 上限。这里只核对采集与复算，多 NUMA 性能仍待实测。

### 9978f75 的严格 Q4_0 对标

- [要求两端支持 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52357963939)，Xeon 6975P‑C，产物 18076313421。按新协议复算 36 份 llama.cpp 探针输出、36 份 QuantInfer 计时与预热、6 份独立追踪及其日志。六组均稳定且输出一致，参考构建还报告支持 AMX_INT8 和 VNNI，具体参考算子使用何种指令未测量。
- 按 26 单线程、26 双线程、256 单线程、256 双线程、2048 双线程生成 8 和 128 个 token 的顺序，首字比 1.386、1.488、2.421、2.482、1.788、1.815，解码比 1.320、1.167、1.429、1.211、2.263、2.452。六组解码通过，首字和预填充全部超过 1.10。2048 输入生成 8 个 token 时两端首字中位数为 14077.6、7871.2 毫秒。256 双线程预填充追踪的四组投影合计占 86.2%，2048 生成 8 个时占 66.0%，注意力占 28.2%。

- [两端限定 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52357957302)，EPYC 9V74，产物 18077267207。78 份 JSON 及 CLI 日志复核完成，生成一致。按相同顺序，首字比 1.373、1.406、1.563、1.581、1.434、1.437，解码比 0.921、1.096、1.045、1.149、1.586、1.634。26 单线程解码低于 1.00，26 双线程首字及预填充最大/最小比分别为 1.3713 和 1.3715，超过 1.25。其余四组稳定且解码达标。所有首字耗时均超限。短输入解码的共享词表头占独立追踪的 29.2% 和 32.1%。

### 7279519 的 AVX2 质量、整机和服务复验

- [9978f75 常规 CI](https://github.com/aiqubits/quantinfer/actions/runs/52357950635) 七项通过，模型一致性与校准量化分别有一项、两项取消。[7279519 常规 CI](https://github.com/aiqubits/quantinfer/actions/runs/52361775813) 七项通过。Linux SIMD 日志显示 AMX 不可用，VNNI 不可用时未执行 AMX 投影。
- [严格 Q4_0 对标](https://github.com/aiqubits/quantinfer/actions/runs/52361778245)，EPYC 9V45，产物 18078737826。用 7279519 的脚本从 78 份 JSON 及 CLI 日志复核。六组均稳定且所有 token 一致。按 26 单线程、26 双线程、256 单线程、256 双线程、2048 双线程生成 8 和 128 个 token 排列，首字耗时比 1.444、1.471、1.677、1.703、1.491、1.488，均超过 1.10。解码吞吐比 1.129、1.282、1.284、1.321、1.812、1.873，均达标。2048 生成 8 个 token 的首字中位耗时为 15152.0 和 10163.3 毫秒。与上一轮处理器型号不同，不做跨机加速推断。
- [严格 Q4_0 扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52361790058)，产物 18078398100。校准 GGUF 5ab343f758ea，单线程 AVX2，163072 次严格投影，无整数投影。逐题、逐位置复算 PIQA 为 174/256、归一化 183/256，8192 个预测位置的困惑度为 61.86361，相对独立参考为 1.127081，通过。
- [严格 Q5_K 对标](https://github.com/aiqubits/quantinfer/actions/runs/52361783994)，EPYC 9V74，产物 18078937422。同一协议复算 78 份 JSON 与日志，输出一致且计时稳定。按上列顺序，首字比 1.232、1.443、1.498、1.554、1.381、1.376，解码比 0.840、0.967、0.962、1.065、1.484、1.534。解码 5/6 通过，26 单线程未达到 0.95，首字全部超过 1.10。短输入解码追踪中词表投影占单线程 21.51%、双线程 23.27%。
- [校准 Q5_K 质量](https://github.com/aiqubits/quantinfer/actions/runs/52361795824)，产物 18077908146。两份报告源码、模型 dc4ae11506、参考和单线程 AVX2 设置相同。复算标准 PIQA 和 1024 个位置的困惑度。严格路径 544488 行，答对数 22/22，困惑度比 1.024593。整数路径 20384 次，答对数 22/23，困惑度比 1.023209。均通过。
- [连续与分页服务](https://github.com/aiqubits/quantinfer/actions/runs/52361801523)，产物 18077968494。连续 63 轮共 252 个请求，16 token 页 66 轮共 264 个请求，预留全部释放，RSS 均通过，分别命中 0、255024 行分页注意力。复算前 63 轮，吞吐比 1.04085，首字与后续单 token 延迟 p95 比 0.96561 和 0.91796，均通过。

### 共享词表的单行预取与小批量复用

- Xeon 8370C 使用校准 Q4_0 GGUF 5ab343f758ea 的 151936 × 1024 共享 BF16 词表和合成激活。AVX‑512F 对每工作线程至少 64 MiB 的单行投影，在同一面板内提前 32 个通道读取四条缓存线。先以 21 对筛选 6 种预取方式，再在 CPU 0/1、1/2、2/0 上各用 33 对比较 16 和 32 行距离。32 行对原实现的单线程 CPU 比为 0.9210、0.8822、0.8857，墙钟比 0.9004、0.8820、0.8752，双线程 CPU 比 0.9330、0.9128、0.8238，墙钟比 0.9478、0.9157、0.8160。所有输出逐位相同。
- 对 2～4 行一次复用同一 128 列面板，双线程按完整面板拆分词表并将结果写入各行互不重叠的范围。无需复制词表或额外申请堆空间。原本单线程 4 行就会复用。以 9 对筛选，双线程 2、3、4 行对逐行计算的墙钟中位比分别为 AVX2 的 0.7603、0.4640、0.5249 和 AVX‑512 的 0.6651、0.3699、0.3355。单线程 2、3 行分别为 0.7154、0.5110 和 0.5517、0.4608。
- 以 7279519 对照，双线程 AVX‑512 严格 Q4_0，128 行分块。26、256、2048 输入各采样四步，每组五次共享词表投影，759680 个 logits、生成 token 及 28 层 KV 摘要均逐位相同。峰值 RSS 为 2598596、2598588 KiB。2048 输入预填充单次为 85.15 和 82.44 秒，解码四步 1.04 和 1.58 秒。共享主机仅用于校验，耗时不是配对验收。

### 长请求的非末尾块与服务计数

- 服务调度器过去在非末尾提示块计算了随后被丢弃的 logits。Qwen3 和 Llama 的这部分调用只更新 KV，跳过最终归一化及词表投影，其他解码器默认仍调用原有接口。保留调度轮转、超时、取消和异常释放路径。新增末位置测试按不同边界核对缓存和后续输出，覆盖整除分块与不足一块的尾部。
- 同 GGUF 的 HTTP 对标分别复算 196 次层内投影对应的前向次数，以及共享词表实际执行次数。四个请求每个生成八个 token 时，预期 32 减去合批序列数再加合批步数。CLI 每个对标案例和 HTTP 每个预热或计时批次保存所用 CPU 的起止计数，重放时从八项 Linux 时钟计数复算抢占。缺失、倒退或不增长均拒绝，不改变 1% 门槛。旧产物用原提交脚本复算。
- 发布版六包 251 项、末位置 8 项（含 Llama 的缓存与词表调用检查）、CLI 生成 12 项、服务器 7 项、基准工具 135 项、一致性脚本 32 项均通过。另核对 Clippy、格式、无 SIMD 编译及工作流语法。

### 服务端的实际输出层调用

- 发布构建运行 `tied_service_probe`，合成 151936 × 1024 词表，在单、双线程分别做五对逐行与合批复核，12 组均逐位相同。四行双线程逐行与合批中位耗时，AVX2 为 165.26、93.00 毫秒，AVX‑512 为 214.32、125.80 毫秒。
- 服务端以同一校准 GGUF 5ab343f758ea 在 CPU 0、1 工作，CPU 2 驱动客户端。严格 26、256 输入，分别串行和四路并发，每种排列四个请求，每请求生成八个 token。两组并发生成与 7279519 同文件旧二进制结果一致。26 输入串行与合批分别执行 32 和 9 次前向，词表投影分别为 32 和 9 次。256 输入前向 36 和 16 次，词表投影分别为 32 和 12 次。四路 AVX2 整数投影及在线注意力另核对 26 和 256 输入，前向 9 和 16 次，词表投影 9 和 12 次，在线注意力 2688 和 28672 行。六组均未拒绝请求且调度计数与实际命中一致。测得 steal 占比 32.76%～40.34%，保留为功能复核。
- 同机双线程 VNNI 与在线注意力，按顺序发出四次 2048 输入、各生成八个 token 的请求。计数为 92 次模型前向、18032 次 Q4_0 整数投影、229376 行在线注意力及 32 次词表投影，省去 60 次中间块的词表投影。按原先同模型本地服务记录的终止符屏蔽列表生成，四次 token 序列均与之前记录相同。steal 占比 38.52%，不能替代正式延迟验收。

### c1b52c8 的小批量分工与计时复核

- [校准 VNNI 与 AMX 组合](https://github.com/aiqubits/quantinfer/actions/runs/52365964330) 的质量作业 161970667229 在 VNNI 或注意力指令集预检时报错。未运行质量配对及 AMX 对标，保留待验收。前一提交 7279519 的模型一致性有一项取消，校准量化有两项取消。
- 检查四种模式下的两到四行 Q4_0 输出投影与下投影。使用校准 GGUF 28 层的实际权重与合成激活，分别为 2048×1024、3072×1024。每种形状 11 对，比较顺序处理、双线程按行拆分、双线程按 128 或 512 列分块。按行方案在 AVX‑512 严格、AVX2 严格、VNNI、AVX2 整数上的六种形状墙钟比中位数分别为 1.3135、1.0042、1.3868、1.5295。
- AVX2 严格按列初筛看似较快。三组绑核各 25 对复测，128 列方案对三行 2048 深度的墙钟比为 1.0507，CPU 比为 1.5658。四行 3072 深度墙钟比为 0.8756，CPU 比为 1.1750。512 列方案也存在退化。另在五种宽度与深度上，将 AVX2 的输入重排扩展到两行至四行，三个核各 35 对，按各核中位数再取中位数，15 组中 14 组 CPU 比超过 1。上述候选都通过逐位对照，未采用。

### 多 NUMA 服务配对的离线复核

- 增加 `numa_service.verify_scaling`，可重放序列化后的完整报告。按请求数、断流数和轮数复核交付量，按各副本的单调时钟重新计算有效时长、公共重叠窗口和整段总吞吐。重算每对的匹配流数量、工作线程 CPU 秒数、延迟分位数、效率和各项比值中位数。检查轮换顺序和跨轮配置，服务与客户端不能复用同一逻辑 CPU。
- 按通道的 CAS 计数和实际启用时间重算读写 GB/s。检查同一通道的读写方向、代表 CPU、运行时间和事件身份。不同副本必须独占各自的计数插槽。指定带宽复核时拒绝整组缺失的 IMC 数据。重放示例见 `benches/README.md`。
- 本地 35 项一致性脚本、135 项基准脚本与服务工作流语法通过。对 7279519 的两份单节点实测记录复算，连续与分页布局分别为 4.093、4.475 token/s，含全部服务间隙，工作线程 CPU 秒数仍为每 token 0.28044 和 0.24551。多节点与 IMC 数据仅做合成正反例测试，仍需真实双插槽机器。

### c1b52c8 的严格 Q4_0 与单核服务

- [AVX‑512 单请求](https://github.com/aiqubits/quantinfer/actions/runs/52365944132) 产物 18081660156，在 EPYC 9V74 上运行。复算 78 份记录，含每组预热、五对轮换和单独追踪。两端用 GGUF 0d9f499a861a，与 llama.cpp 0ec4027a2a01 对标。生成一致，六组解码吞吐为参考的 1.447～1.880 倍。按 26 单线程、26 双线程、256 单线程、256 双线程、2048 双线程输出 8 和 128 个 token 的顺序，首字耗时比分别为 1.265、1.299、1.513、1.541、1.400、1.396，均超过 1.10。
- 双线程 2048 输入、8 输出的首字中位数为 15815.1 ms，参考为 11294.5 ms。单独追踪中预填充各算子共 15785.3 ms，QKV、O 和前馈投影合计 66.02%，其中 O 和前馈合计 48.34%，GQA 占 28.92%。不能用单次算子计时替代配对结果。
- [同 GGUF 的严格 HTTP 服务](https://github.com/aiqubits/quantinfer/actions/runs/52365951234) 产物 18079299289，EPYC 9V45，一个服务核与一个独立客户端核。四组各五对，生成一致，抢占率为零。按 26 单路、26 四路、256 单路、256 四路排列，吞吐比分别为 1.274、1.004、0.722、0.774，首字 p95 比为 1.301、1.234、1.719、1.351，逐 token p95 比为 0.522、0.918、0.528、1.401。每组每轮分别实测 32、9、32、12 次共享词表投影。四组首字均未通过。
- [连续与 16 token 分页](https://github.com/aiqubits/quantinfer/actions/runs/52365971312) 产物 18078749988，重算 71 轮配对，分页相对连续的吞吐、首字 p95 和逐 token p95 比为 0.99786、0.97758、0.94233，内部验收通过。
- [校准 Q4_0 标准质量](https://github.com/aiqubits/quantinfer/actions/runs/52365957442) 产物 18080860602，模型 5ab343f758ea，严格与 AVX2 整数在线组合分别命中 20384 次投影。两组的原始和归一化 PIQA 分别为 23/32 与 22/32，困惑度比分别为 1.139246 和 1.150104，均通过。主机为 AVX‑512，候选使用 AVX2 整数投影。同期 CI 和模型一致性有取消项，Metal 作业取消，不能计为通过。

### Qwen3 末层的按请求取行

- Qwen3 的严格 Q4_0 只在最后一层的 O、gate、up、down 均为原始面板，且后端明确支持逐行等价时启用。整块先完成 QKV、位置编码、KV 写入与因果注意力，然后取每个请求末行的注意力与残差。单请求的每个 128 行块省去 4 × 127 行投影，2048 输入合计减少 8128 行。每次前向仍运行 196 次投影。非末块保留一行计算，不调用词表。
- 全量 logits、校准观测、独立校准块、混合末层、带适配器的末层投影和动态 Q8 均保留原有行数。实测两层模型、7 token 分 4+3、已有前缀的单步续写与新请求 3 行合批，逐层检查投影行数、输出和 KV。CPU 后端分别检查严格、标量、VNNI 和 AVX2 整数调度。
- 共享 Xeon 8370C 双线程，模型 SHA‑256 5ab343f758ea，128 行分块，26、256、2048 输入各续写四步。AVX‑512 与 c1b52c8、AVX2 与 7279519 的同路径记录比较，每组 759680 个 logits、生成 token、28 层 K/V 的摘要均一致，投影次数分别为 980、1176、3920。峰值 RSS 分别由 2598588 降至 2597596 KiB、由 2598796 降至 2598648 KiB。仅作功能与内存观察，未据此判定时延改善。
- 发布版六包单元测试 252 项、CLI 生成 12 项、末位置与缓存 10 项、服务 7 项、基准脚本 135 项、一致性脚本 35 项通过。八包 Clippy、无 SIMD 后端构建、格式和工作流语法检查通过。双服务线程与单独客户端对照 c1b52c8，同一校准模型的严格 HTTP 请求 26、256 token 各单路和四路，16 个请求逐流 token 相同。四组实测投影调用分别为 6272、1764、7056、3136，词表调用为 32、9、32、12。最高抢占比例 0.3398，不能用于性能验收。
- [b4d39c6 服务配对](https://github.com/aiqubits/quantinfer/actions/runs/52367272370) 产物 18081076803，复算 135 轮，16 token 分页相对连续的吞吐比为 0.99348，首字 p95 比为 0.99882，逐 token p95 比为 1.00381，内部验收通过。

### 7641f80 内存复核

- [原生 F32 权重和 F32 KV](https://github.com/aiqubits/quantinfer/actions/runs/52370393144) 产物 18082061737，单线程 AVX‑512。复核参考文件摘要、12 份记录、各方案的计划与实测堆申请。26 输入分块 26/7/1 行，峰值分别为 7484744、7416960、7416960 字节。2048 输入分块 32/64/128 行，峰值分别为 472334560、474382560、477561056 字节，均低于不含权重的预算。长输入保留的 KV 为 470679552 字节，额外驻留工作区为零。两种长度的最大独立 logits 误差分别为 0.000079155 和 0.000062943，每种长度在三种分块和两次重复中的 28 层 K/V 摘要相同。仅 128 行长输入实际命中宽注意力，共 57344 行。
- [b4d39c6 常规 CI](https://github.com/aiqubits/quantinfer/actions/runs/52367267746) 通过，模型一致性一项取消。c1b52c8 的校准量化三项取消。

### 有序 AVX‑512 注意力的指数计算

- Linux x86‑64，限定 glibc 2.31～2.42 且 MXCSR 为默认舍入、屏蔽异常、不清零次正规数。16 通道的共同可见前缀有至少 128 个键时，对其中落在 [−80, 0] 的值分八路计算。用 binary64 按 ln(2) 缩减范围，再用十阶 Taylor 多项式求值。缩减后绝对值小于 0.347，余项上界小于 3.2 × 10⁻¹³，连同缩减和求值误差小于 10⁻⁵ 个 F32 ULP。只在结果远离 F32 舍入中点时做向量转换。
- 已分别核对 2.31～2.42 各版本 [glibc 的 expf 误差说明](https://github.com/bminor/glibc/blob/glibc-2.41/sysdeps/ieee754/flt-32/e_expf.c)。舍入前相对误差 1.69 × 2⁻³⁴，小于 0.0017 个 F32 ULP。以 binary64 低 29 位测距，在中点附近 1/256 个 F32 ULP 的范围内使用原标量指数函数。非有限值和区间外的值走标量路径，因果尾部和分母、加权值的归约顺序不变。其他平台或未经核对的库版本保留原路径。
- glibc 2.41 发布版显式运行 `scan_ordered_exp_inputs`，对 −2⁻²⁷ 至 −80 的全部 F32 输入及越过下界的一块数据与本机标量逐位核对，共 278929408 项，通过。更接近零的非正输入舍入为 1。单测另覆盖舍入中点附近、范围缩减边界、NaN、无穷、下溢、不同控制位、阈值与尾部。现有 Linux x86 CI 增加相同的指定测试和实际执行核验，不改变工作流触发条件。
- Xeon 8370C，取 7641f80 的宽注意力原实现，与当前实现使用同一组 F32 查询、键和值，CPU 0、1、2 各自绑核运行。每种形状每核预热后交替 19 对，完整输出逐位一致。表中为线程 CPU 时间比，每核先取配对中位数再跨核取中位数。128 的共同可见前缀仍小于阈值，未启用向量指数，短输入波动不计作收益。

| 查询行数 | 128 | 256 | 512 | 1024 | 2048 | 4096 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 1.0550 | 0.8014 | 0.8103 | 0.8572 | 0.8226 | 0.8336 |
| 64 | 0.9489 | 0.7339 | 0.8114 | 0.8202 | 0.8555 | 0.8478 |

- AVX2 加 FMA 的四路候选另测每核 11 对。64 行在 1024、2048 上的线程 CPU 时间比为 1.0041、0.9847，收益不稳，未启用。
- 与 7641f80 在同一共享 Xeon 8370C 上双线程复核模型 5ab343f758ea，分块 128，26、256、2048 每组 759680 个 logits、四步贪心 token 和全部 28 层 K/V 摘要逐位一致，峰值 RSS 2597596 与 2597592 KiB。两次分别运行的 2048 单次预填充墙钟为 53.89 与 61.03 秒，后者更慢。共享主机有显著抢占，未做轮换配对，不能推断端到端收益或排除回退，仍以正式专项为准。
- 发布版六包 254 项、CLI 生成 12 项、末位置 10 项、服务 7 项、基准与一致性脚本 135 和 35 项通过。通过无 SIMD 后端构建、八包与质量用例 Clippy、格式和工作流检查，另以 CI 相同命令实际运行并核验了完整扫描测试。

### 7641f80 的严格单请求和单核 HTTP

- [EPYC 9V74 上的正式对标](https://github.com/aiqubits/quantinfer/actions/runs/52370374364)，产物 18082352904。重放 78 份记录，确认两端 AVX‑512、严格 Q4_0、GGUF 0d9f499a861a 和参考版本 0ec4027a2a01。首字耗时比按 26 单线程、26 双线程、256 单线程、256 双线程、2048 双线程输出 8 和 128 个 token 排列，分别为 1.241、1.265、1.471、1.504、1.377、1.369，仍全部超出 1.10。解码吞吐比分别为 1.455、1.562、1.568、1.518、1.686、1.836，均通过。输出和稳定性通过。
- 2048 输入、8 输出时，首字中位数 15584.6 ms，参考 11320.2 ms。独立算子追踪中 O 与前馈合计 7402.3 ms，QKV 为 2799.9 ms，GQA 为 4589.5 ms。与 c1b52c8 同型号的两次工作流没有按提交交替测量，不据此断言改动的配对增益。此版不含上节的向量指数。
- [CPU SIMD 任务](https://github.com/aiqubits/quantinfer/actions/runs/52370363340/job/161984673793) 通过，日志明确 AMX 不可用，单矩阵与线程池的原生面板数均为零。只计入回退覆盖。
- [严格单核 HTTP 对标](https://github.com/aiqubits/quantinfer/actions/runs/52370380418) 产物 18082278119，EPYC 7763，服务核和客户端分离，使用同一 GGUF。复算全部请求和每组五对原始计时，生成一致，抢占率为零。26 单路、26 四路、256 单路、256 四路的吞吐比分别为 0.869、0.786、0.671、0.705，首字 p95 比为 1.347、1.389、1.582、1.423，逐 token p95 比为 0.951、1.233、0.902、1.477。四组吞吐和首字均未达标，四路的逐 token p95 也超限。实测投影与词表次数与本地对应的四组相同。单请求和 HTTP 的性能数据各自按所在主机对标。
- [限定两端 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52370368348) 产物 18081508655，EPYC 9V74。重放 78 份原始记录。按上述顺序，首字比分别为 1.323、1.367、1.514、1.541、1.392、1.394，六组均未通过。解码吞吐比分别为 0.941、1.100、1.057、1.135、1.650、1.683。26 单线程为 21.36 token/s，参考 22.71，未达标。该组独立追踪中词表和前馈投影每步约 13.58 和 18.91 ms。2048 输入、8 输出时，首字为 20914.2 ms，参考为 15024.8 ms。六组生成一致，稳定性通过。

### 7641f80 的扩展质量和 23a2b39 的指令集覆盖

- [AVX2 校准 Q4_0](https://github.com/aiqubits/quantinfer/actions/runs/52370386789) 质量产物 18083022419，复核参考产物 18082291735 的摘要、模型 5ab343f758ea 与实际分派。PIQA 原始 174/256，归一化 183/256，8192 个预测位置的困惑度 61.86361，参考比 1.127081，实际严格投影 163072 次，扩展质量通过。7641f80 的常规 CI 通过，模型一致性有一项取消，校准量化三项取消。
- [23a2b39 的 x86 SIMD 日志](https://github.com/aiqubits/quantinfer/actions/runs/52373812479/job/161996582789) 中，环境检查跳过了 AVX‑512 指数扫描，AMX 单矩阵和线程池的面板数均为零。该作业成功只证明回退检查通过。指数扫描目前有上述本机通过记录。

### 严格 K 面板按请求选择末层输出

- Qwen3 末层 O、gate、up、down 为同一类型的 Q4_K、Q5_K 或 Q6_K 严格面板且后端声明逐行等价时，复用末层的按请求取行。保持完整因果注意力和 KV 写入。单请求 128 行分块时，预填充实际投影行数为 192 × 输入长度 + 4 × 块数，解码仍为每步 196 行。两线程每个多行块多一组末层 gate/up 单行调用，单行尾块仍有 56 组。分块面板统计只计入符合行数条件的完整投影。更新实际执行门槛，超计和漏计均拒绝。
- 公开任务仅在 PIQA 上下文的分块预填充扣除末层未用行，困惑度窗口和选项续写仍计全部行。保持原质量和时延门槛。混合末层、LoRA 包裹的末层投影和整数激活保留原路径。
- 在 Xeon 8370C 上用非零 GGUF 单层夹具对照 23a2b39，隐藏宽度 256，查询宽度 512。Q4_K、Q5_K、Q6_K 分别检查 AVX2 和 AVX‑512，各一、二线程，输入为 1、15、16、17、26、31、32、33、128、129，续写四步。120 组投影行数均符合各自版本公式，logits 和 K/V 摘要逐一相同。两版结果表摘要均为 `8ae64fdba77a79f9c1d2c265fef6d71fcc310052a4f80229000d4b76a53c0738`。
- 发布版质量计数测试 5 项、CLI 生成 13 项、末位置 10 项、基准脚本 135 项与一致性脚本 35 项通过。单独检查 16+3 行分块末行 logits 与完整前向逐位相同，续写和 KV 一致。Clippy、无 SIMD 后端构建和格式检查通过。整机对标和公开任务仍需独立复验。

### 长输入服务、内存和严格 K 末层的云端复核

- [c1b52c8 单核长输入 HTTP](https://github.com/aiqubits/quantinfer/actions/runs/52365957442)，产物 18083911882，Xeon 8573C，校准 Q4_0 模型 5ab343f758ea，显式 AVX2 整数激活和在线注意力。重放原始请求后，2048 输入单路、四路相对 llama.cpp 的吞吐比分别为 1.590、1.698，首字 p95 比 0.646、0.579，逐 token p95 比 0.424、0.709，抢占率为零，均通过。服务端与客户端独立绑核。此结果仅覆盖该显式单核组合。
- [23a2b39 内存](https://github.com/aiqubits/quantinfer/actions/runs/52373825178)，产物 18082877375。AVX‑512 单线程，六形状各两次，已核对参考摘要、同长度 28 层 KV、峰值和驻留分配，独立 logits 最大误差 0.00007916。2048 输入分块 128 触发宽注意力 57344 行，峰值 477561056 字节，计划 483496960 字节。
- [23a2b39 F16 KV](https://github.com/aiqubits/quantinfer/actions/runs/52373831528) 产物 18083087295，EPYC 9V45。四组质量通过，最小 top‑10 重叠 10，最大 KL 2.25×10⁻⁷ 以内，英文 EOS 通过。复算三对原始记录，KV 从 470679552 减至 235339776 字节，峰值 RSS 比 0.9102，解码吞吐比 1.1177。F16 预填充依次为 31730.8、25790.5、25263.9 ms，首字中位数比 0.9851，预填充与首字离散度均超限，保留全部样本，验收未通过。
- [2e2af4f AVX2 标准任务](https://github.com/aiqubits/quantinfer/actions/runs/52374762637) 产物 18082329606、18084201165、18084036609、18082788522。核对每对参考和模型摘要，重算 32 题 PIQA 与 1024 位置困惑度，四对通过。Q4_K、Q5_K、Q6_K 严格面板均为 542980 行，四种整数激活各命中对应的 20384 次投影，在线注意力行数均为零。

| 格式 | 严格与整数 PIQA 原始 / 归一化 | 严格困惑度比 | 整数困惑度比 |
| --- | ---: | ---: | ---: |
| Q4_K | 24 / 23 | 1.196375 | 1.197357 |
| Q5_K | 23 / 22 | 1.118381 | 1.118328 |
| Q6_K | 22 / 22 | 1.004198 | 1.017649 |
| Q8_0 | 22 / 22 | 0.996948 | 0.993234 |

- [2e2af4f Linux SIMD](https://github.com/aiqubits/quantinfer/actions/runs/52374732674/job/161999832880) 日志明确命中原生 AMX‑INT8，双线程单矩阵与池内分组各命中两个面板。该机 Ubuntu 26.04 的 AVX‑512 验证通过，指数扫描跳过。此项未运行 AMX 整模型对标。

### 23a2b39 的扩展质量与 Q8_0 缓存

- [校准 Q4_0 严格 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52373843176)，产物 18084890813。核对独立参考 18082269571 的摘要与模型 5ab343f758ea，重算 256 题和 8192 个预测位置。原始 PIQA 174/256，归一化 183/256，困惑度 61.86361，参考比 1.127081，严格 Q4 面板 163072 次，通过。与 7641f80 的 AVX2 同组得分相同。
- [Q8_0 KV](https://github.com/aiqubits/quantinfer/actions/runs/52373837732)，产物 18084372242，EPYC 7763。AVX2 四组质量最小 top‑10 重叠 9，最大 KL 0.000386 以内，英文 EOS 通过。复算三对记录，KV 由 470679552 减至 132378624 字节，峰值 RSS 比 0.8387，首字耗时比 0.9666，解码吞吐比 1.1216，均通过。该机不具备 AVX‑512，不能用此结果判断宽注意力的收益。

### 23a2b39 的严格 AVX‑512 单请求

- [Xeon 6975P-C，严格 Q4_0](https://github.com/aiqubits/quantinfer/actions/runs/52373818451)，产物 18083922395。已重放七组 91 份记录，生成一致，抢占率不超过 0.003%。按 26 单线程、26 双线程、256 单线程、256 双线程、2048 双线程输出 8 和 128、4096 双线程输出 8 排列，首字比为 1.356、1.451、2.392、2.432、1.816、1.796、1.505，均未通过。解码吞吐比 1.348、1.177、1.423、1.259、2.219、2.440、2.835，均通过。
- 2048 输入、8 输出的首字为 14108.1 ms，参考 7770.4 ms。另一次追踪中 QKV 用时 2461.9 ms，O、gate/up 和 down 共 6564.5 ms，GQA 4284.6 ms。日志标明 Ubuntu 26.04，旧报告没有 glibc 版本，也缺少同机指数扫描，不能从宽 GQA 行数确定指数走了向量路径。新报告增加主机 glibc 版本，无法取得时保留空值。

### 2e2af4f 的严格 K 整机对标

三份产物各重放六组 78 份记录，所有生成一致。顺序为 26 单、双线程，256 单、双线程，2048 双线程输出 8 和 128。首字耗时比均超过 1.10，完整请求没有一组通过所有门槛。

- [Q4_K，限定 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52374740419)，产物 18083768099，Xeon 6975P-C。首字比 1.176～1.434，解码比 1.003、0.932、1.086、0.989、1.988、2.053。仅 26 双线程低于解码门槛 0.95。该组解码追踪中词表 95.1 ms，gate/up 89.3 ms，QKV 65.1 ms。2048 输出 8 的预填充追踪中 GQA 4841.9 ms。
- [Q5_K，限定 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52374747804)，产物 18084766249，Xeon 8573C。首字比 1.118～1.552，解码比 1.138、1.047、1.145、1.102、1.760、1.838。26 双线程预填充和首字时间最大与最小值之比为 1.3425、1.3422，触发稳定性失败。
- [Q6_K，要求 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52374755060)，产物 18083373497，EPYC 9V74。首字比 1.570～2.781，解码比 0.986、1.218、1.121、1.268、1.568、1.649。解码通过，最长 2048 输入的两组首字仍超过参考的两倍。

### 严格 AVX‑512 原地 SwiGLU 与新版 glibc

- 将宽注意力的逐位指数移到共享模块。仅在 Linux x86‑64、有效 AVX‑512、受支持的 glibc、默认 MXCSR 和至少 2048 个元素时处理原地 SwiGLU。以符号位取反，保持 `gate / (1 + exp(-gate)) * up` 的顺序，尾部标量处理，不另存激活张量。借用接口仍用标量。
- 两侧输入范围扩大到 [−80, 80]，仍满足 |n| ≤ 116、|r| < 0.347，结果在 F32 正常数范围。越界、非有限、中点附近继续走系统函数。核对 [glibc 2.43](https://sourceware.org/git/?p=glibc.git;a=blob;f=sysdeps/ieee754/flt-32/e_expf.c;hb=refs/tags/glibc-2.43) 和 [2.44](https://sourceware.org/git/?p=glibc.git;a=blob;f=sysdeps/ieee754/flt-32/e_expf.c;hb=refs/tags/glibc-2.44) 的版本、x86‑64 多版本入口、系数与误差界，两个版本的通用实现文件相同，舍入前相对误差界仍为 1.69 × 2⁻³⁴，版本范围更新为 2.31～2.44。通用 CI 与要求 AVX‑512 或 AMX 的对标在本机执行同一脚本，明确区分不支持与实际扫描通过。
- Xeon 8370C，glibc 2.41，按符号遍历绝对值 2⁻²⁷～80 的全部 F32 及越界首块，共 557858816 项逐位通过。另测特殊值、非对齐起点、全部尾长和拒绝分派时不改写。发布版六包 255 项、CLI 生成 13 项、服务 7 项、基准与一致性脚本 136 和 35 项通过。无 SIMD 构建、八包及质量用例 Clippy、格式与两个工作流语法检查通过。
- 停止编译后，CPU 0、1、2 分别绑核，输入宽 3072，均匀伪随机 gate，预热 5 对、交替 81 对，验证全部输出。先按核取每对线程 CPU 耗时比中位数，再取三核中位数，1、26、128 行分别为 0.3781、0.5146、0.4446。该数据只表示原地算子耗时。

- 同一校准 Q4_0 模型 5ab343f758ea、双线程、128 行分块，与 23a2b39 的记录对照。26、256、2048 每组 759680 个 logits、四步贪心输出、28 层 KV 摘要和投影计数一致。峰值 RSS 2597592 → 2597228 KiB。三组单次预填充分别从 593.6、5942.0、61033.0 ms 变为 411.3、4768.5、81189.7 ms。共享主机上分时测量，2048 有明显回退风险，需要同机交替配对复核，不计为整机通过。

### fa6d18f 的主机覆盖

- [Linux SIMD](https://github.com/aiqubits/quantinfer/actions/runs/52378965674/job/162014224141) 已在 glibc 2.43 上运行 AVX‑512 指数扫描，正负两侧逐位通过。AMX 不可用，单矩阵和线程池原生面板均为零。
- [严格 Q4_0 对标](https://github.com/aiqubits/quantinfer/actions/runs/52378975324) 主机缺 AVX‑512F，在构建前退出。[校准 Q4_0 与 AMX 验收](https://github.com/aiqubits/quantinfer/actions/runs/52378998476) 在任务质量步骤的指令集预检中退出。两项均无整模型计时。

### AVX2 加 FMA 的有序指数

- 避开四路十次多项式的开销。使用 1.5 × 2⁵² 偏置得到整数量级与精确二次幂缩放，余项在 [−0.347, 0.347] 用八个 Chebyshev 节点插值。绝对误差界为 exp(a) × a⁸ / (128 × 8!)，a = 0.347。计入范围缩减、系数舍入和多项式运算后小于 0.0014 个 F32 ULP。连同 glibc 的 0.0017 上界仍小于中点两侧 1/256 个 ULP 的保留区间。该区间和范围外输入沿用标量。
- AVX2 原地 SwiGLU 至少 2048 个元素，GQA 的公共前缀至少 512 个键，三角尾部和归约顺序保持不变。小阈值候选在 512 输入 32 行时的三核配对中位比为 1.0188，未启用。修正原先始终用标量后端的 SwiGLU 测试和测速入口，覆盖显式指令集并报告向量路径是否可用。
- Xeon 8370C，停止编译后 CPU 0、1、2 单独绑核测线程 CPU 时间。原地 SwiGLU 使用同前伪随机输入、宽 3072、预热 5 对、交替 81 对。相对标量 1、26、128 行的三核中位比分别为 0.5705、0.5388、0.6085。F32 GQA 的四行因果块和分组调度按仓库实现，每种形状每核预热后交替 21 对，输出逐位相同。下表为各核配对中位比的中位数，512 输入尚无足够长的公共前缀，可观察计时噪声。1024 输入 32 行慢 2.27%，需结合整机复核。

| 查询行数 | 512 | 1024 | 2048 | 4096 |
| --- | ---: | ---: | ---: | ---: |
| 32 | 0.9719 | 1.0227 | 0.9027 | 0.8914 |
| 64 | 0.9881 | 0.8216 | 0.7884 | 0.9222 |

- `ordered-exp` 专项固定基线为 2e2af4f，沿用原五组严格 GGUF 配对、同一转换器、模型状态、解码和内存验证，2048 双线程首字耗时比要求不超过 0.85。增加同机 glibc 和实际指数扫描核对，未执行扫描的产物不能通过。

- 本机 glibc 2.41 的 AVX2、AVX‑512 指数扫描均通过，各 557858816 项。另通过 CPU、SIMD、CLI 发布版 143 项，生成 13 项，基准与一致性脚本 138 和 35 项，Clippy、格式、无 SIMD 构建、三个工作流语法检查。用仓库的 `tests::swiglu_probe` 绑 CPU 0，51 对中的中位墙钟比在单线程配置下为 AVX2 0.4754 / 0.4706 / 0.4640，AVX‑512 0.3375 / 0.6161 / 0.3588，均明确命中向量路径。

- 在 Xeon 8370C 上固定 AVX2、双线程、128 行分块和 5ab343f758ea 模型，对照 2e2af4f。26、256、2048 每组 759680 个 logits、四步贪心生成、全部 28 层 KV 摘要、投影计数逐位一致。峰值 RSS 从 2598648 变为 2599044 KiB。三组单次预填充从 713.9、4823.2、66721.9 ms 变为 649.5、6454.2、60286.8 ms，2048 四步解码从 1029.0 变为 1389.1 ms。分时数据包含短输入和解码回退风险，保留正式配对待验收。

### 解码阶段的向量指数试验与 fa6d18f 内存复核

- Xeon 8370C 停止编译后，CPU 0、1、2 分别绑定单线程，模拟 F32 四对头分组，覆盖 1024、2048、4096、8192。每核每种形状 31 对，包含 QK、softmax 与 V，全部输出逐位相同。按各核线程 CPU 时间的配对中位比再取中位数。仅替换指数时，AVX‑512 分别为 1.0450、0.9613、1.0778、0.9872，AVX2 为 0.9598、1.0683、0.9561、0.9921。增加向量求最大值后，AVX‑512 为 1.0944、0.9292、0.9670、0.9891，AVX2 为 1.0760、0.9973、0.9739、1.0627。两种方案都有退化，保留原解码算法。
- [fa6d18f 内存](https://github.com/aiqubits/quantinfer/actions/runs/52379005852) 产物 18086375980。AVX2 单线程，六形状各两次，独立参考和同长度全部 28 层 KV 摘要核对通过，最大独立 logits 误差 0.00009251 以内。2048 输入分块 128 峰值 477561056 字节，低于 483496960 字节计划。该版尚未启用 AVX2 指数，不能替代 97f0fbd 的内存复核。

### 有序指数与紧凑 KV 的云端复核

- [97f0fbd 同机配对](https://github.com/aiqubits/quantinfer/actions/runs/52380988600)，产物 18087120639，使用该提交的脚本重放。Xeon 6973P-C，glibc 2.43，实际选用 AVX‑512，不能证明 AVX2 独立收益。对照 2e2af4f，严格 Q4_0 五组基础检查、全词表 logits、28 层 KV、指数扫描通过。按 26 单/双、256 单/双、2048 双线程顺序，首字耗时比为 0.9873、0.9783、0.9550、0.9522、0.9428，解码速度比为 0.9817、1.0345、1.0474、1.0378、1.0089，峰值 RSS 比为 0.9999～1.0000。2048 首字中位数从 15.616 秒降至 14.722 秒，降幅 5.72%，**未达到 15%**。
- [97f0fbd Linux SIMD](https://github.com/aiqubits/quantinfer/actions/runs/52380981586/job/162021303691) 在 glibc 2.43 完成两种宽度正负区间扫描与 AMX-INT8 实机双线程单投影及分组调用。仅本次算子覆盖。[内存专项](https://github.com/aiqubits/quantinfer/actions/runs/52381170177) 产物 18084769214，AVX‑512 单线程，六形状复核，最大独立 logits 误差小于 0.00008488，2048 分块 128 峰值 477561056 字节，计划 483496960 字节。
- [fa6d18f 扩展严格 Q4_0](https://github.com/aiqubits/quantinfer/actions/runs/52378983855)，产物 18085508159，独立复算 8192 个目标的困惑度 61.86361，参考比 1.12708，PIQA 174/256，长度归一化 183/256，通过。[同版 F16 KV](https://github.com/aiqubits/quantinfer/actions/runs/52378990859) 和 [97f0fbd Q8_0 KV](https://github.com/aiqubits/quantinfer/actions/runs/52381015800) 产物 18086810595、18086387326，各自独立复核通过。相对各自的 F32 对照，首字耗时比 0.8865、0.9567，解码速度比 1.0766、1.1490，峰值 RSS 比 0.9102、0.8386。两主机不同。

### 严格 Q4_0 和 K 系列的中间分块末层

- Qwen3 单请求的中间分块没有输出消费者。仅当本块有多行、F32 KV、末层七个投影均为同种常驻 Q4_0、Q4_K、Q5_K 或 Q6_K 面板，且后端允许时，末层执行输入 RMS、K/V 投影、K 归一化与 RoPE、追加缓存，跳过 Q、注意力、O 和前馈。最终分块、单行、批处理、校准、末层混合权重与 LoRA、紧凑 KV、整数激活和在线注意力均沿用原路径。
- Xeon 8370C 双线程，分块 128，校准 GGUF SHA‑256 为 `5ab343f758ea9acabb347699b62e489f42d1fa5cdd7537a448a2a6d8eee4a631`，有序浮点激活。AVX2、AVX‑512 各自对照改动前的逐位记录。26、256、2048 输入每组 759680 个 logits、四个生成 token、28 层 K/V 摘要完全相同。含四次解码的面板调用由 980/1176/3920 变为 980/1171/3845。共享主机用时不作正式配对。
- CLI 和 HTTP 按中间分块数扣除每块五个投影，K 面板再按形状检查有效行，GQA 仅扣除相应末层查询行。历史对照仍检查原计数。严格质量核验单独从任务上下文计算分块。首字目标未达时保存完整比值并以非零状态退出。本地发布构建通过 291 项 Rust 测试、139 项基准脚本测试、35 项一致性脚本测试、Clippy、格式和无 SIMD 编译检查。新版本整机提升、跨框架性能与公开任务待验收。

### 97f0fbd 的严格 Q4_0 与 13bf08b 的硬件覆盖

- [AVX2 扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52381008575)，产物 18087595843。由 8192 项逐词负对数似然复算困惑度 61.86361，参考比 1.12708，PIQA 174/256 和 183/256，严格面板 163072 次。该提交的 [CI](https://github.com/aiqubits/quantinfer/actions/runs/52380981586) 整体取消，单独通过的 SIMD 作业不能替代完整 CI。
- [AVX‑512 对标](https://github.com/aiqubits/quantinfer/actions/runs/52381001340)，Xeon 8573C，产物 18087327628。用原版脚本复核 91 份记录。按 26 单/双、256 单/双、2048 双线程生成 8/128 个 token 和 4096 双线程生成 8 个 token 排列。全部输出一致，解码速度比分别为 1.747、1.589、1.683、1.617、2.329、2.584、2.594，均超过速度线。首字耗时比 1.290、1.351、2.298、2.328、1.687、1.693、1.394，全部超过 1.10。256 双线程解码的最大与最小值之比 1.2793，稳定性也未通过。2048 生成 8 个 token 时首字中位数 13.296 秒，llama.cpp 为 7.883 秒。**全请求未通过**。
- [13bf08b 严格 Q6_K](https://github.com/aiqubits/quantinfer/actions/runs/52384241953) 所选主机缺少 AVX‑512F，构建前退出，未采集性能。

### 有序 F32 面板的末层行选择

- Qwen3 的常驻 F32 面板在一至两个工作线程上按输入顺序执行乘法和加法。仅在后端声明各批量逐位一致时，最终块将末层 O、Gate、Up、Down 的输入缩到所需行。中间多行分块在七个投影同为 F32 面板且缓存为 F32 时只计算末层 K/V。显式 FMA 在八行处切换舍入方式，保留全量路径。在线注意力同样不启用。
- 真实 GGUF 读写流程的合成单层模型，AVX2 和 AVX‑512 各测单、双线程，19 个 token 分块 9、11、16、19，覆盖连续中间块、单行尾、八行尾和无分块。与完整前向的末行 logits 逐位相同，续写输出和 K/V 相同。同一测试覆盖 Q4_K、Q5_K 和 Q6_K。CLI 26 输入按 16 和 10 两块核实 5 次多行、4 次单行、共 9 次 F32 面板调用。脚本对 2048 输入预期 3057 次多行加 4 次单行，原本为 3136 次多行。解码次数不变。发布构建本地通过 291 项 Rust 测试、140 项基准测试、35 项一致性测试，Clippy、格式和无 SIMD 编译通过。整机性能及公开质量待验收。

### 多 NUMA 服务的调度证据

- Linux 服务在首轮排空和末轮排空后读取推理线程的最后执行 CPU，以及由单调时钟包围的 `schedstat` 累计运行时间。用各线程运行时间增量之和除以覆盖所有读取的时间窗，报告平均同时运行的线程数和并发对单独运行的比值。两个采样点无法反映中间的所有迁移。内核未提供调度统计时保留时钟节拍成本，平均运行线程数为空。重放校验 CPU 范围、时间窗、原始计数及两侧采集方式，兼容只含时钟节拍的旧报告。
- 本机只有节点 0，两个 Linux 线程分别绑在 CPU 0、1，每个线程执行约 350 ms 的 CPU 计算。五轮交替串行与并行，原始读数经 JSON 往返复核。平均运行线程数中位数分别为 0.9763、1.9761。36 项一致性测试和服务工作流语法检查通过。这里仅验证采集与重放。跨 NUMA 内存放置、IMC 带宽、并发扩展及 P95/P99 仍缺实机结果。
- [13bf08b 的 CI](https://github.com/aiqubits/quantinfer/actions/runs/52384207130) 中 check 被取消，不计为整轮通过。c398c3d 已启动限定 AVX2、AVX‑512 的有序 F32 对标及扩展质量。

### 严格 Q4_0 的 AVX2 达标主机和跨主机差异

- [97f0fbd 限定 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52380994915)，产物 18086893413，Xeon 6975P-C。用原提交验证器重放 91 份记录，双方均限定 AVX2，GGUF 摘要 0d9f499a861a，全部输出一致。按 26 单/双、256 单/双、2048 双线程生成 8/128 个 token、4096 双线程生成 8 个 token 排列，首字耗时比 0.901、1.032、1.080、1.083、1.031、1.031、0.991，解码速度比 1.284、1.323、1.333、1.315、2.318、2.495、2.903，请求耗时比 0.828、0.859、1.017、1.017、0.997、0.705、0.968。**七组全请求通过**。这是该版在该机型上的结果。
- [13bf08b 限定 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52384216338)，产物 18087499231，Xeon 6975P-C。重放 78 份记录，六组输出一致。按上列前六种负载排列，首字耗时比 0.896、1.015、1.074、1.090、1.023、1.023，解码速度比 1.351、1.358、1.384、1.368、2.342、2.472，请求耗时比 0.803、0.839、1.008、1.015、0.990、0.708。**六组全请求通过**，该轮未测 4096。
- [13bf08b 对 2e2af4f](https://github.com/aiqubits/quantinfer/actions/runs/52384210925)，产物 18088261564，EPYC 7763、AVX2、glibc 2.43。按源提交重放，与新保留的失败报告完全一致。26 单/双、256 单/双、2048 双的首字耗时比 0.9951、0.9898、0.9877、0.9861、0.9545，解码速度比 1.0141、1.0138、1.0015、1.0103、0.9956，峰值 RSS 比均约 1.0000。全词表与 K/V 一致，2048 的预填充调用从 3136 到 3061，首字中位数从 24.646 到 23.526 秒，降低 4.55%，未达 15%。该对照同时覆盖有序指数和末层优化，不能分离单项收益。
- [13bf08b 严格 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52384221246)，产物 18087687869，EPYC 9V45。重放 78 份记录，六组输出一致，解码速度比 1.937、1.759、1.989、1.764、2.211、2.394，首字耗时比 1.290、1.332、1.566、1.631、1.322、1.339。首字均未达标，26 双线程的参考端也有计时波动。
- 本地 AVX‑512 严格 Q4_0 面板试验。每工作线程 64 行，跨八行组复用相邻 1/4/8/16/32/64 个面板。单核轮换绑定 0、1、2，各 61 轮，四种输入输出宽度的每个结果均逐位一致。每核按线程 CPU 时间取配对中位数，再取各核中位数。复用 16 个面板在 1024×1024、1024×3072、2048×1024、3072×1024 上的耗时比分别为 0.9806、1.0133、1.0117、0.9660。六种宽度均存在退化，保留原内核。

### 严格面板的跨块质量检查

- [13bf08b 标准任务](https://github.com/aiqubits/quantinfer/actions/runs/52384231609)，产物 18086259626、18088915005、18088207263、18089095136。按 Q4_K、Q5_K、Q6_K、Q8_0 排列，AVX2 单线程有序与整数路径困惑度分别为 62.63250/62.68393、58.54936/58.54662、52.57170/53.27587、52.19213/51.99772。逐项复算 1024 个目标及 32 个 PIQA 问题，四对均通过。所有上下文的中间块总数为零，该项不能证明跨块执行正确。
- 在公开质量评分前，单独取相邻两个公开窗口的 136 个连续 token 和一个续写 token。用同样的 128+8 分块对照完整前向和末位置推理。全量检查两次 151936 个 logits 与 28 层 K/V 的有限性及逐位一致性，记录各自摘要。除输出一致外，要求完整与优化路径的 Q4_0 或 F32 面板调用各为 392、387，K 面板处理行数各为 26656、25988。测试在评分计数前独立完成。
- Xeon 8370C，真实校准 Q4_0 权重 5ab343f758ea，引用 13bf08b 的公开参考产物 18086702786。双线程分别指定 AVX2、AVX‑512，两个独立进程的完整检查记录一致，含换行的序列化记录 SHA‑256 为 `abd7cfcb6e24bfa373aef6aa7902d804e16ed9636cc84b1383471a8607f3ef81`。
- 同权重、同一份标准参考在本机完整运行公开任务测试，AVX‑512 单线程，跨块摘要与双线程两个版本完全一致。复算 1024 项困惑度 59.64171，参考比 1.13925，PIQA 23/32，长度归一化 22/32，均通过。评分计数仍为 20384，额外探测未计入。此处使用已有的公开数据参考，当前提交的云端复验与其他格式的跨块核对待验收。

### 严格 F32、跨块质量和服务复核

- [c398c3d 严格 F32 限定 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52385690885)，产物 18087074824，EPYC 9V45。重放 78 份记录，双方输出一致，六组全请求通过。依次为 26 单/双、256 单/双、2048 双线程生成 8/128 个 token。首字耗时比 1.002、1.018、0.950、1.020、0.967、0.966，解码速度比 1.292、1.254、1.329、1.281、1.614、1.675。
- [同版严格 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52385697133)，产物 18088782893，同型号 CPU。重放 78 份记录，输出一致。首字比 0.936、0.930、0.839、0.958、0.885、0.914，解码比 1.233、1.129、1.337、1.203、1.594、1.633。26 单线程 QuantInfer 预填充及首字最大与最小时间比分别为 1.4261、1.4259，稳定性未通过。
- [13bf08b 校准 Q4_0 扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52384226630)，产物 18089482079，AVX2 单线程。重算 8192 个 token 的困惑度和 256 题的两种 PIQA 分数。严格与整数路径分别为 61.86361、62.15513，原始各 174 题，归一化分别为 183、185 题。配对通过。
- [042343c K 和 Q8_0](https://github.com/aiqubits/quantinfer/actions/runs/52387705732) 与 [F32](https://github.com/aiqubits/quantinfer/actions/runs/52387712251)，产物依次为 18088244872、18089476514、18088457563、18087933666、18088324122。重算每份 1024 个 token 和 32 题，五组配对通过。严格 Q4_K、Q5_K、Q6_K、F32 的 136+1 检查分别在 AVX‑512、AVX‑512、AVX2、AVX‑512 执行。每份含两次全词表和两次 28 层 K/V 的 114 个 SHA‑256 摘要。三个 K 格式的投影行数 26656→25988，F32 投影次数 392→387。Q8_0 和配对的其他计算模式未启用该优化。
- [8170cca 连续和分页服务](https://github.com/aiqubits/quantinfer/actions/runs/52385962163)，产物 18088772157。复算各 111 轮、444 请求、111 次断连，每轮核对调度计数。32 token 分页相对连续 KV 的吞吐、首字 p95、后续每 token p95 比为 1.0008、1.0054、0.9996。最终 RSS 689296 和 681288 KiB 均在预算内，512 token 流跨热加载逐位一致。该版常规 CI 被取消。
- [97f0fbd 长输入严格服务](https://github.com/aiqubits/quantinfer/actions/runs/52381022940)，产物 18088298059，EPYC 9V74。用对应版本重放，2048 输入一、四路相对 llama.cpp 的吞吐比 0.801、0.837，首字 p95 比 1.285、1.180，每 token p95 比 0.553、1.282。两组未通过。
- [042343c AVX2 扩展 Q4_0](https://github.com/aiqubits/quantinfer/actions/runs/52387718739)，产物 18089951523。重算困惑度 61.86361、PIQA 174/256 和 183/256。跨块投影 392→387，核对两阶段共 114 个摘要，严格路径通过。
- [c398c3d AVX2 扩展 F32](https://github.com/aiqubits/quantinfer/actions/runs/52385703518)，产物 18089107865。重算 8192 个 token、256 题。严格和 FMA 的困惑度分别为 54.88839、54.88838，两者 PIQA 原始和归一化各为 176、183，配对通过。

### AVX2 严格 Q4_K 解码复用输入广播

- [13bf08b 严格 Q4_K 限定 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52384236799)，产物 18087308453，EPYC 7763。用源版本重放 78 份记录，六组输出一致。依照前节六种负载，首字耗时比 1.114、1.349、1.246、1.282、1.154、1.147，解码速度比 0.783、0.818、0.883、0.925、1.409、1.516。四组短输入解码低于 0.95，26 双线程参考端波动比 1.268。首字均超过 1.10。
- 对 042343c 的 Q4_K 单行内核，在 AVX2、FMA、F16C 和一、二线程下，将相邻两组 16 个输出放在同一个输入循环中。每次广播供四个八列向量使用。沿用原 GGML 尺度、整数解包、低半字节再高半字节的输入顺序和分离乘法与加法。只选 1024×1024/2048/3072 及 2048/3072×1024，分组要求全组满足。其他形状、Q5_K、AVX‑512 以及多行内核不变。
- Xeon 8370C，按 Qwen3 的 196 个投影连续读 107520 个合成权重面板。先试半精度查表，单线程三种进程 CPU 时间比为 1.1414、1.1415、0.9922，双线程为 1.1396、1.0864、0.9778，第三种双线程墙钟比 1.0004，未采用。双面板版本从仓库内核重新提取，使用三组 CPU 亲和性，每组预热后交替 31 对，全部输出逐位一致。单、双线程分别汇总 93 对，进程 CPU 时间比中位数 0.8858、0.8943，墙钟比 0.8860、0.9290。未计实际模型的注意力、调度和词表投影。
- CLI 在提交线程统计成功完成的投影，独立和分组走同一口径。整机门槛逐阶段核对，单行尾块和解码每步均须完成 196 次，多行尾块当前为 4 次。公开质量检查同时核对完整与优化路径，完整多行投影不得命中。扩展质量及对 llama.cpp 的同机测量待验收。
- 本地发布构建通过六包 257 项、CLI 和末行集成 24 项、质量辅助 6 项、服务端 7 项，另有 45 项忽略。单层非零 Q4_K GGUF 覆盖两种指令集、单/双线程与四种分块。Clippy、格式、无 SIMD 构建、Python 140+36 项与三份工作流静态检查通过。

### 多 NUMA 的内存放置和时间窗复核

- 在启动和负载结束时记录服务 PID。逐个副本重放线程 CPU 亲和性、允许分配的内存节点、匿名与全部驻留页的各节点 KiB 和本地占比。检查每个池线程的 CPU 分配属于其记录的掩码，且不与其他池线程共用同一个逻辑 CPU。兼容两次快照都没有 PID 的早期记录。
- 所有副本使用同一主机单调时钟。根据实测时间窗确认各次单独运行互不重叠、并发组存在公共区间、组间和配对轮次顺序一致。单独运行按起始时刻排序，允许归档工具改变 JSON 键顺序。保留稳定时长与比值、仅平移部分记录制造重叠的反例均被拒绝。
- 本地服务一致性套件等 37 项与服务工作流语法通过。在节点 0 的独立进程中，两个工作线程绑在 CPU 0、1，申请 8 MiB 前后采集并往返 JSON，匿名驻留从 7628 到 15828 KiB，掩码与分配重放一致。该机没有第二个 NUMA 节点或 IMC 设备。两次快照不能说明整个期间的内存放置，尚缺跨节点实机配对结果。
- [042343c 的 CI](https://github.com/aiqubits/quantinfer/actions/runs/52387704034)、模型一致性和校准量化均被取消，三项公开质量及 CUDA、Metal、WGPU、GGUF 工作流成功。7395f15 已启动[严格 Q4_K 限定 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52391133491) 和[校准扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52391140112)。

### Qwen3 末层只计算最终查询

- 对 29e6d05，单请求、16/8/128、连续 F32 KV、最多两线程且后端明确保证逐位等价时，严格 Q4_0、Q4_K、Q5_K、Q6_K 和常驻 F32 面板保留全部 K/V，只在末层计算需要的最后一个 Q。使用当前分块最后一组 RoPE 系数和追加后的绝对末位置，复用单行有序注意力。完整前向、观测、混合末层、适配器、并发合批、在线注意力和紧凑或分页 KV 保留原路径。
- 多行最终块的 Q、O、门、上投影、下投影各取一行。Qwen3-0.6B 预填充的严格 K 投影行数为 191 × 输入长 + 5。AVX2 Q4_K 成对 GEMV 对多行尾块要求五次，对单行尾块和每次解码仍要求 196 次。两种有序分块注意力的完整行数按 27 层核对。固定基线仍按旧版行为核验。
- 五种权重格式均使用非零单层 GGUF、1024 隐藏宽度、16/8/128 头型，分别在 AVX2 和 AVX‑512 的单、双线程下验证 19 token 和四种分块。每个请求仅出现一次单行查询，末行 logits、下一步及 K/V 与全量前向相同。Q4_0 另测 F16、Q8_0 和 4 token 分页 KV 的回退。发布构建六包 257 项、集成 24 项、质量辅助 6 项和服务端 7 项通过，另有 45 项忽略。Clippy、格式、无 SIMD 构建、Python 140+37 项和工作流静态检查通过。
- AVX2 多行 Q4_K 和 Q5_K 另测 64 字节对齐、深度 128/64 和五行内核。五种矩阵、13/26/64/128 行，三核每个形状各 13 组，所有输出逐位一致。第三核末段与 Python 测试有重叠，取前两核按形状配对后汇总。五行版本在 Q4_K 的 13、128 行耗时比分别为 0.940、1.041，在 Q5_K 的 13、26 行分别为 0.899、1.050。五种方案均有退化，未更改多行内核。
- 本地 Xeon 8370C，双线程，校准 Q4_0 GGUF 摘要 5ab343f758ea，128 token 分块，输入 26/256/2048，解码四步。AVX2 与 AVX‑512 均只在末层执行一次单行查询，分块行数依次 648、6912、55296。核对两份改动前记录，全部五步共 759680 个 logits、四个生成 token 与 28 层完整 K/V 的摘要相同。两个进程峰值 RSS 为 2599076、2599004 KiB。共享主机的单次运行只核对正确性与调度，整机配对和公开任务待验收。
- [29e6d05 服务回归](https://github.com/aiqubits/quantinfer/actions/runs/52392816701) 已触发。7395f15 的常规 CI 已取消，性能回归、KleidiAI、T‑MAC、GGUF、CUDA、WGPU 和 Metal 作业均成功。

### 合批注意力按请求借用行切片

- 对 3706ea8，移除多请求合批时为每个请求临时创建的 Q、K、V 和注意力输出张量。分别借用连续行，每个请求仍按自己的起始位置写入 KV，结果写入已清零的批输出切片。Q8_0 的均衡只作用于当前请求的 Q 和 K。单个有效请求直接调整 logits 形状，仍校验元素类型和词表维度。错误回滚沿用批处理入口。
- 新增标量、AVX2、AVX‑512 对照。连续 F32、Q8_0、4 token 分页和 F16 各有不同长度的前缀，将 1、9、15、3 个 token 合批，之后各续写一个。注意力输出与每次写入后的 K/V 均和独立执行逐位一致。零行、错误头型、截断、长度不一致及溢出均在写入前拒绝。
- 单层合成 Qwen3，隐藏宽度 128，16/8/128 头型，词表 19。两种指令集、四类缓存、四种输入共 32 项。逐项核对 logits 和完整 K/V 摘要。用计数分配器统计单次批前向的申请，四路每层减少 48 次。总计 4、21、104 行分别少申请 99072、516864、2556672 字节。F32 四路各 26 行从 7236080 降到 4679408 字节。单请求在该合成词表上少一次分配。累计申请不代表进程峰值 RSS。
- [7395f15 严格 Q4_K 限定 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52391133491)，产物 18089744173，Xeon 6973P-C，GGUF 摘要 8ab97d4d6cab。用对应验证器重放 78 份记录，生成 token 一致。36 份 CLI 记录每次预填充均有 4 次成对 GEMV，解码 8 或 128 步分别有 1568 或 25088 次。按 26 单/双、256 单/双、2048 双线程生成 8/128 个 token 排列，解码速度比 1.065、1.123、1.150、1.197、2.191、2.350，均通过。首字耗时比 1.166、1.402、1.311、1.316、1.172、1.168，六组均超过 1.10，全请求未通过。此前 13bf08b 在 EPYC 7763 上的对标不能用来计算同机增益。
- [13bf08b 长输入严格服务](https://github.com/aiqubits/quantinfer/actions/runs/52384247295)，产物 18091331821，EPYC 9V74。复算 2048 输入一、四路的吞吐比 0.774、0.859，首字 p95 比 1.310、1.155，后续每 token p95 比 0.600、1.265。两组均未通过。
- Xeon 8370C 单线程提取生产 DenseAttention.apply，四路、单层 16/8/128，包含 Q/K 归一化、RoPE、追加连续 F32 KV 和注意力，排除投影、准备输入、建表和初始缓存。与 3706ea8 交错执行并逐位核对。分别绑核 0、1、2，每核预热后 41 对，取每组 123 对线程 CPU 时间比的中位数。按每路已有/新增 token 26/1、256/1、2048/1、16/26、512/26、128/64 排列，AVX2 为 0.8982、0.9410、0.9304、0.9142、0.9515、0.9925，AVX‑512 为 0.9038、0.9650、1.0015、0.8969、0.9546、0.9845。2048/1 反向遍历三个核心每核再跑 61 对，AVX2 为 0.9787，AVX‑512 为 0.9970。后者基本持平。整服务表现另行验收。
- 六包单测 259 通过、44 忽略，集成 24 通过，质量辅助 6 通过、1 忽略，服务 7 通过。Python 基准 140 和一致性 37 通过。格式、无 SIMD 编译、Clippy 和相关工作流静态检查通过。

### 末层只计算最后一个查询后的公开质量验收

- [3706ea8 的三种严格 K 对照](https://github.com/aiqubits/quantinfer/actions/runs/52393524061) 都在投影计数断言失败。产物 18091806235、18092111163、18091188233 分别对应 Q4_K、Q5_K、Q6_K。独立读取 18090763444 的 32 个任务，共 409 个上下文 token，最大长度 20。所有实际前向合计 2778 行。1～2 线程末层除了 O 和三个 MLP 投影，还省去非末位的 Q，故期望 2778 × 196 − (409 − 32) × 5 = 542603 行。三个控制组都恰为 542603，旧断言多计了 377 行。
- 修复逐行相等检查，并覆盖 1、2、3 个工作线程。超过两个线程时只在中间整块省去 Q，136 token 独立探针也按这个边界核对。保留全部数值、逐位状态和任务门槛。旧的三组失败仍记为未通过，在修复提交重新验收。质量辅助单测 6 通过、1 项需外部模型。
- 复算同轮 Q8_0 产物 18089579556 和 [F32 配对](https://github.com/aiqubits/quantinfer/actions/runs/52393530111) 产物 18092545389。各 1024 个逐 token 损失和 32 题 PIQA，Q8_0 限定 AVX2 严格/整数困惑度 52.19213/51.99772，原始及归一化都答对 22 题。F32 AVX‑512 严格/FMA 为 52.35191/52.35192，两者原始 22、归一化 23 题。配对均通过。F32 另核对 136+1 token 的 114 个 logits 和 K/V 摘要。
- [3706ea8 严格 Q4_0 增量](https://github.com/aiqubits/quantinfer/actions/runs/52393501457)，产物 18092800288。按该版脚本重放 EPYC 7763 上相对 2e2af4f 的全量状态和样本，按 26 单/双、256 单/双、2048 双线程，首字耗时比依次为 0.9929、0.9767、0.9835、0.9816、0.9501，解码速度比为 0.9984、0.9833、1.0136、1.0052、1.0127。2048 降低 4.99%，未达 15%。
- [同版 AVX‑512 与 llama.cpp](https://github.com/aiqubits/quantinfer/actions/runs/52393512312)，产物 18091577092。EPYC 9V74，重放 78 份原始结果，生成 token 一致。上列五种配置再加 2048 双线程生成 128 个 token，首字耗时比 1.217、1.256、1.438、1.452、1.276、1.269，均超限。解码速度比 1.413、1.508、1.521、1.493、1.793、1.882，均达标。
- [同版 F32 堆审计](https://github.com/aiqubits/quantinfer/actions/runs/52393536221)，产物 18090309364，单线程 AVX2。复核源文件、协议、模型及参考摘要，六种工作负载冷启动和复用共 12 份均通过，28 层 KV 在不同分块间一致，独立 logits 误差最大 9.251×10⁻⁵。请求堆峰值最大 477561056 字节，最小预算余量 2439148 字节。
- [29e6d05 分页服务](https://github.com/aiqubits/quantinfer/actions/runs/52392816701)，产物 18091877616。连续与 32 token 分页各 58 轮、232 请求、58 次断连，预留全部回收，RSS 均通过。分页相对连续吞吐比 1.007，首字和后续 token p95 比 0.976、0.932。

### 单行 SIMD 补齐预填充尾部和跨块状态验证

- 对 b28a8d3，连续 F32、16/8/128 头型的有序或在线预填充在可见长度 16～4096 时，复用解码的单行有序 SIMD 来完成余下查询。每行只读因果范围内的键值。少于 16 位置保留原路径，超过 4096 避免按头分配堆空间。F16 和 Q8_0 沿用已有的单行补尾逻辑。预填充的单行调用不会计入完整分块或解码计数。单行查询仍走独立解码入口。
- 修正基准对短 F32 块的预期。不足 16 行、可见范围不超过 2048 时，每 256 个键向上取整借一行输出，前 256 个位置不计算完整四行块。264 token 按 128 分块每层计 260 行，紧凑 KV 每层仍计 264 行。逐位覆盖未来 KV 不可见、借用输出、跨 1024 位置的分组和 4096 的栈边界。计数不包含单行补尾。
- Xeon 8370C 提取合入前的运行时注意力，比较原标量尾部与同一个单行 SIMD 内核补尾。仅测单层注意力，连续 F32 缓存含一行未来数据。核 0、1、2 各预热一对，再交错运行 31 对，每项 93 对线程 CPU 时间比取中位数，输出均逐位一致。按已有/新增 token 0/26、128/8、256/8、1024/2、2046/2、2048/26 排列，AVX2 为 0.6530、0.2462、0.3303、0.1842、0.1567、0.5707，AVX‑512 为 0.5651、0.2711、0.3666、0.2125、0.1743、0.5926。0/2 与 0/4 为 1.122～1.242，保留原实现。单层结果不代替整模型首字验收。
- 配对质量报告在复用前校验严格 Q4_0、F32 和 K 控制组的 136+1 token 探针。按线程数和指令集检查投影次数、查询选择、成对 GEMV、两次全词表及两次各 28 层的 114 份 SHA‑256。拒绝缺项、重复、错序、混用其他路径等情形。早期未包含探针或采用旧计数的产物继续以其对应版本验证。
- [7395f15 限定 AVX2 的 Q4_K 扩展配对](https://github.com/aiqubits/quantinfer/actions/runs/52391140112)，产物 18091328774。用相应版本复核严格和整数的 8192 个损失及 256 题，原始均 175，归一化 181/182，困惑度 58.22261/58.34757。旧的严格探针为 4/196 次成对 GEMV。两组均通过。[3706ea8 严格 Q4_0 扩展](https://github.com/aiqubits/quantinfer/actions/runs/52393517498)，产物 18092747156，复算同规模的 174/183 题，困惑度 61.86361，均通过，114 份摘要和 392/387 次投影通过新验证。
- [3706ea8 限定 AVX2 与 llama.cpp](https://github.com/aiqubits/quantinfer/actions/runs/52393507711)，产物 18091594648，EPYC 7763，重放 78 份记录，生成 token 一致。按 26 单/双、256 单/双、2048 双线程生成 8/128 个 token，首字耗时比 1.327、1.386、1.530、1.551、1.354、1.363，六组超限。解码速度比 1.039、1.022、1.178、1.162、1.662、1.772，均达标。
- [37d8ed3 短输入严格服务](https://github.com/aiqubits/quantinfer/actions/runs/52394855875)，产物 18093405021，EPYC 9V74，核对版本与脚本并从逐流记录重算。26 token 一、四路和 256 token 一、四路吞吐比 1.082、0.997、0.757、0.803，首字 p95 比 1.217、1.222、1.468、1.263，后续每 token p95 比 0.711、0.943、0.631、1.309。四组均未通过。
- [37d8ed3 分页服务](https://github.com/aiqubits/quantinfer/actions/runs/52394850729)，产物 18092363754。连续和 32 token 分页各 58 轮、232 请求、58 断连，预留全部回收，RSS 通过。分页相对连续的吞吐比 1.003，首字和后续 token p95 比为 0.977、0.914。[F16 KV](https://github.com/aiqubits/quantinfer/actions/runs/52394866308) 产物 18091992858，核对四项完整与分块状态和九组原始记录。相对 F32 首字耗时比 0.974、解码速度比 1.120、峰值 RSS 比 0.910，均通过。
- 六包 Rust 单测 260 通过、44 忽略，集成 24、服务 7 通过，质量辅助 6 通过、1 忽略。Python 基准 142、一致性 37 通过。Clippy、格式检查、无 SIMD 编译及工作流静态检查通过。

### 缩短双头解码在短上下文初始化的分数区

- 对 a84cffa，在一个 KV 头对应两个 128 维查询的路径中，1～256 个可见位置仅初始化 2 KiB 分数，原来每个 KV 头都初始化 32 KiB。257～4096 沿用原路径，超过 4096 仍按实际长度分配。四对头分组和分页解码未改动。这里统计初始化的字节数，未据此推算栈帧大小或 RSS。
- Xeon 8370C 单线程合成 16/8/128 完整层解码，逐位对照原路径、128 与 256 两个阈值。AVX2 和 AVX‑512，F32、F16、Q8_0 各 15 个长度，分别绑定核 0、1、2，每核轮换三种实现的顺序，预热后计 39 组。每个配置 117 组，以下为 256 阈值相对原路径的线程 CPU 时间比中位数。按 F32 AVX2/AVX‑512、F16 AVX2/AVX‑512、Q8_0 AVX2/AVX‑512 排列，26 位置为 0.9042、0.9097、0.9027、0.8981、0.8793、0.8734，256 位置为 0.9690、0.9749、0.9648、0.9672、0.9761、0.9716。较短的 128 阈值在 256 位置的比值范围为 0.9790～1.0050。长度 257、264、512、1023 的中位比再取中位数为 0.983～1.009，视为持平。排除首次与编译重叠的试跑。
- [b28a8d3 严格与整数配对复验](https://github.com/aiqubits/quantinfer/actions/runs/52396460419)，产物 18093390782、18090359977、18093062313、18091314436。单线程 AVX‑512，Q4_K、Q5_K、Q6_K 三个控制组各 542603 投影行，136+1 探针各有 26656/25981 行、一次选中查询和 114 份状态摘要。四对各复算 1024 个预测、32 道 PIQA。按上述顺序再加 Q8_0，严格/整数困惑度分别为 62.63250/62.68393、58.54936/58.54662、52.57170/53.27587、52.19213/51.99772。各对原始与归一化正确题数均一致，分别为 24/23、23/22、22/22、22/22。全部通过。
- [37d8ed3 Q8_0 KV](https://github.com/aiqubits/quantinfer/actions/runs/52394872107)，产物 18092751665，EPYC 7763。四组完整和分块状态、九份进程报告与 token 原始日志复验通过。相对 F32 的首字耗时比 0.958、解码速度比 1.213、峰值 RSS 比 0.839。
- 本次四包 Rust 单测 241 通过、44 忽略，集成 24 通过，格式及五包 Clippy 通过。增加 F32、F16 与 Q8_0 的 255、256、257 位置覆盖，并验证跨边界的 Q8_0 分块。

### Qwen3 严格合批在末层每个请求只计算一个查询

- 对 cbafe21，限连续 F32 KV、16/8/128、最多两线程、末层七个投影均使用相同类型的严格面板，且批中至少一个请求有多行。保留全部 K/V，在请求各自的最终绝对位置取 Q 及对应的 RoPE 行。每次注意力调用只借用对应请求的缓存和输出行。纯解码批次、校准观测、适配器、动态量化、分页或含紧凑 KV 的混合批次保留原路径。
- 单层非零 GGUF，严格 F32、Q4_0、Q4_K、Q5_K、Q6_K 分别在 AVX2、AVX‑512 一、二线程下对照全量前向。三个前缀长度为 2、5、0 的请求合批输入 1、9、19 行，末层执行三次单行查询。再续写一个 token。两次 logits 和缓存均逐位相同。Q4_0 另覆盖中间请求为 F16，保留所有预填充行。
- 本地真实校准 Q4_0，模型 5ab343f758ea，双线程，前缀 1、3、5、7 后分别输入 1、9、19、26 个 token，随后两步贪心解码。两种指令集各核对改动前后 12 份全词表、12 个贪心 token 和 336 对逐层 K/V，四份序列化记录 SHA‑256 均为 `ec6c623dbef0428eb66cc715c526446b73bcf898cfdab68c951d34ca7ada90ad`。首次前向单行查询从 28 变为 31，完整块行数从 1120 降至 1080，后续两步仍各 112 次单行查询。单次进程含载入，不用于性能判断。
- 单层合成 F32 和 Q4_0，隐藏宽度 128。两种指令集、四种缓存组合和六种请求形状共 96 项，所有 logits 和缓存摘要相同。AVX2 四路各 26 行，F32 累计申请从 7892976 降至 6219904 字节，Q4_0 从 4515472 降至 2789632 字节。Q4_0 两路共三行、四路共五行各多一次申请，但总申请字节减少。这里统计申请量，不等同于峰值。
- [a84cffa 堆审计](https://github.com/aiqubits/quantinfer/actions/runs/52397828427)，产物 18093171863，AVX‑512 单线程 F32，12 组通过。峰值请求堆上限实测 477561056 字节，最小预算余量 2439148，独立 logits 最大误差 8.488×10⁻⁵。[校准 Q4_0 严格和 AVX2 整数在线配对](https://github.com/aiqubits/quantinfer/actions/runs/52397841183) 产物 18092928498，各命中 20384 次相应投影，在线 68320 行。1024 个预测困惑度 59.64171/60.21015，两组 PIQA 原始与归一化都是 23/22，质量通过。
- [a84cffa 严格服务](https://github.com/aiqubits/quantinfer/actions/runs/52397847332)，产物 18092449981，Xeon 6975P-C。26 一、四路和 256 一、四路的吞吐比 1.109、0.969、0.728、0.763，首字 p95 比 1.352、1.312、1.653、1.352，后续 token p95 比 0.731、0.951、0.689、1.424。均未通过，与 EPYC 的记录不可直接计算相对改进。
- [a84cffa 的 x86 SIMD 检查](https://github.com/aiqubits/quantinfer/actions/runs/52397823316/job/162078532987) 通过，日志注明 AMX 不可用，仅验证了布局及安全回退。常规 CI 工作流整体因后续推送取消。
- Xeon 8370C 单线程，分别从 cbafe21 和本次源码以相同选项单独编译运行时，在同一进程内交错执行上述单层模型的完整批前向，不含建模和前缀。核 0、1、2 各预热后 19 对，核对逐位输出。下表按 57 对线程 CPU 时间比取中位数。四路五行的 F32 反向遍历核心，每核追加 101 对，303 对中位数 AVX2 为 0.9099，AVX‑512 为 0.8953，首次小幅变慢未复现。单层受益不能外推至 28 层服务。

| 请求各自输入的行数 | F32 AVX2 | F32 AVX‑512 | Q4_0 AVX2 | Q4_0 AVX‑512 |
| --- | ---: | ---: | ---: | ---: |
| 1、2 | 0.9123 | 0.8970 | 0.8635 | 0.8136 |
| 1、1、1、2 | 0.8974 | 1.0195 | 0.7849 | 0.7881 |
| 1、7、2、11 | 0.7203 | 0.7137 | 0.4923 | 0.4619 |
| 1、9、19、26 | 0.5618 | 0.5416 | 0.4369 | 0.3745 |
| 26、26、26、26 | 0.5994 | 0.5403 | 0.4297 | 0.3431 |

- 六包 Rust 单测 260 通过、44 忽略，集成 24、服务 7 通过，质量辅助 6 通过、1 忽略。Python 基准 142、一致性 37 通过，格式、Clippy、无 SIMD 编译和工作流静态检查通过。

### 短上下文小分数区覆盖 2～15 行预填充

- 复核 a84cffa 留出的短输入。cbafe21 改用小分数数组后，连续 F32 的 16/8/128 注意力可以在可见总长不足 16 时直接逐行调用有序 SIMD 内核。沿用既有因果上界、计数和超过 4096 的回退，单 token 解码不变。
- Xeon 8370C，提取同一版运行时注意力，在相同的 cbafe21 后端上对照原标量补尾和逐行 SIMD。单层缓存均多留一行未来数据。每种指令集测无前缀 2～15 行以及 8 组含前缀的形状，核 0、1、2 各预热后交错 101 对。44 组逐位相同，每组 303 对线程 CPU 耗时比的中位数均小于 1。按无前缀 2、4、8、9、13、15 行顺序，AVX2 为 0.8914、0.9088、0.7565、0.6255、0.5935、0.7048，AVX‑512 为 0.9466、0.9513、0.7803、0.7462、0.6836、0.6803。此前大数组下 2、4 行的回退未复现。仅限单层，不是整模型首字数据。
- 发布版 CPU SIMD、CPU 后端、运行时和 CLI 通过 242 项，另有 44 项忽略。聊天和末位置集成通过 24 项。检查有前缀、未来行、零工作区、分阶段计数及两种 ISA 逐位一致，五包 Clippy 和格式通过。
- [a84cffa 校准在线短服务](https://github.com/aiqubits/quantinfer/actions/runs/52397841183) 产物 18093247898 已回放，EPYC 9V45，Q4_0 动态 Q8 AVX2。26 一、四路及 256 一、四路吞吐比 1.748、1.512、1.075、1.174，首字 p95 比 0.761、0.763、1.104、0.859，后续 token p95 比 0.466、0.618、0.533、0.928，四组通过。严格模式另行验收。
- [cbafe21 原生 AMX 检查](https://github.com/aiqubits/quantinfer/actions/runs/52399080741/job/162082761006) 通过。日志确认 AMX‑INT8、双线程单调用及线程池各 2 个面板。整体 CI 因后续推送取消，未作为全量回归通过。

### 按 Qwen3 的实际前向次数复核算子计时

- llama.cpp 同文件对标现在检查独立追踪的两个阶段、正整数调用数和纳秒数、28 层覆盖、128 行分块、仅追加 KV、末层只算最后一个查询以及最后一次解码前向。将 QKV、KV 与 Gate/Up 的分组次数还原到逻辑投影后核对，容许同一阶段部分分组。原始追踪和汇总同时漏项、重复或填错类型也会拒绝。单独列出分阶段的算子耗时构成，配对计时和门槛不变。
- 重新回放 3706ea8 的 [AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52393507711) 和 [AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52393512312) 各 78 份原始文件，原验收结论不变。2048 输入、双线程、8 输出时，预填充注意力投影、前馈投影、GQA 分别占 AVX2 计时和的 30.7%、45.4%、20.9%，AVX‑512 为 28.4%、42.0%、25.9%。26 输入单线程的两类投影合计占 93.9% 和 93.7%。2048 输入、128 输出时，解码 GQA 分别占 43.6% 和 58.3%。单次追踪用于定位耗时，不计入五对样本。
- 另用 d01f1b3、c92065b 两版的 14 份 AVX2 动态 Q8 追踪单独核对计数。ca0a024、df1e55b 的旧紧凑浮点追踪能检出单线程解码时分组尝试与独立投影双计，运行时已由 aa6af44 修正。旧数据缺少新版逐核计数，不用于当前整机验收。基准测试 145 项、互操作测试 37 项和相关工作流 actionlint 均通过。

### 双头解码复用最后八个可见键

- 完成至少一个八行分数块且有 2～7 个尾行时，以最后一个可见键为界再计算一个完整块。重叠位置以完全相同的通道顺序重写，归一化只遍历一次可见行。保持单个尾行、不足八行的输入和跨页值累加顺序。F32、F16、Q8_0 共用原来的转置与点积内核，无额外 KV 副本或分数区。
- 单层 16/8/128 全部头，Xeon 8370C，比较改动前后的实际解码实现。核 0、1、2 各预热后交错 41 对，每核线程 CPU 耗时比取中位，再跨核取中位。26、31、130、135、258、262 行按顺序列出，所有输出逐位相同。24、25 行对照为 0.966～1.077，较长序列的小幅差异也受共享主机影响，不外推到整机。

| 存储 | 指令集 | 26 | 31 | 130 | 135 | 258 | 262 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F32 | AVX2 | 0.817 | 0.490 | 0.956 | 0.686 | 0.981 | 0.934 |
| F32 | AVX‑512 | 0.796 | 0.479 | 0.949 | 0.736 | 0.971 | 0.953 |
| F16 | AVX2 | 0.785 | 0.427 | 0.942 | 0.769 | 0.974 | 0.902 |
| F16 | AVX‑512 | 0.761 | 0.390 | 0.933 | 0.710 | 0.989 | 0.892 |
| Q8_0 | AVX2 | 0.816 | 0.493 | 0.973 | 0.838 | 0.989 | 0.927 |
| Q8_0 | AVX‑512 | 0.788 | 0.433 | 0.964 | 0.795 | 0.986 | 0.912 |

- 另测 AVX‑512F 的 16×16 转置替换现有分组解码的 8×8。1024～8192 行各核 31 对逐位相同，但 1041 行三核中位耗时比 1.0085、1.1901、1.1242，2048 行为 0.9803、1.1084、1.0025，未采用。
- 新增 1～24 行首尾 KV 头两路分数的独立标量逐位比较，覆盖三种存储和越界哨兵，分页拆分扩至 1～17。CPU SIMD、CPU 后端、运行时与 CLI 发布版通过 243 项，另有 44 项忽略，聊天与末位置集成通过 24 项。五包 Clippy 和格式通过。

### cbafe21 单请求及后续质量、内存和分页复核

- [cbafe21 严格 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52399095151)，产物 18092654642，Xeon 8573C。按 26 单/双、256 单/双、2048 双线程输出 8/128 排列。首字比 0.997、1.086、1.145、1.171、1.094、1.092，解码比 1.442、1.357、1.414、1.409、2.099、2.271。26 双线程参考端预填充与首字波动比 1.3015，256 两组延迟超限。26 单线程与 2048 两组通过。
- [cbafe21 严格 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52399120593)，产物 18092554121，EPYC 9V74。首字比 1.234、1.237、1.465、1.469、1.299、1.294，解码比 1.372、1.508、1.449、1.490、1.779、1.885。六组首字均超限。两次分别复算 78 份原始结果，未发现生成 token 差异。
- cbafe21 的 [F16](https://github.com/aiqubits/quantinfer/actions/runs/52399083872) 与 [Q8_0](https://github.com/aiqubits/quantinfer/actions/runs/52399089640) KV 分别复核 4 项质量、9 份运行记录、分块、EOS 和物理存储。产物 18094237015、18095071476，首字比分别为 1.0594、0.9388，解码比 1.0924、1.1527，峰值 RSS 比 0.9102、0.8385，两项均通过。
- [a84cffa 校准 Q4_K 扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52397834804) 产物 18093952584。复算 AVX2 单线程严格/整数的 8192 个预测与 256 道题。困惑度 58.22261/58.34757，正确 175/175，按 token 归一化后 181/182，配对通过。跨块检查 114 份摘要及 5/196 次成对 GEMV 均符合。
- [5d0315e 限定 AVX2 公开质量](https://github.com/aiqubits/quantinfer/actions/runs/52401446801) 单线程复算 Q4_K、Q5_K、Q6_K、Q8_0 严格/整数各 1024 个预测和 32 道题。困惑度比依次为 1.196375/1.197357、1.118381/1.118328、1.004198/1.017649、0.996948/0.993234，四组配对通过。
- [46e2206 服务检查](https://github.com/aiqubits/quantinfer/actions/runs/52400432969) 产物 18094237415，连续与 32 token 分页各 67 次完成、268 个 token。重算分页相对连续的吞吐比 0.9940、首字和后续 token p95 比 1.0010、0.9962，预留全部释放。跨框架 HTTP 单独验收。

### 长上下文有序预填充复用双头分数区

- 连续 F32、16/8/128、严格注意力超过 4096 个可见键时，不完整的四行块曾全部转到运行时逐头标量计算。现在复用当前块或前一块保留的分数容量，每个工作线程只用两行。双线程和分页共用分工，每个头对只接收可见前缀，所有线程使用不重叠的输出和分数区。若容量不够，仍返回已完成行数交给原有回退。完整块和解码计数不受补尾影响。
- 在 Xeon 8370C 提取运行时单层注意力，缓存多留一行未来数据，两侧预留相同容量。以 7640531 的标量补尾为基线，与使用调用方分数区的单线程双头 SIMD 原型交替比较，各核预热后 7 对，核 0、1、2 合计 21 对线程 CPU 耗时比取中位。4096 已有 token 追加 2、5、7 行，8192 已有 token 追加 3、10 行时，AVX2 为 0.1516、0.3684、0.2627、0.1524、0.3983，AVX‑512 为 0.1564、0.4216、0.2438、0.1391、0.3699，全部输出逐位相同。仅适用于含尾行的单层，不代表 128 行整块或整模型的首字提升。
- 发布版 CPU SIMD、CPU 后端、运行时和 CLI 通过 244 项，另有 44 项默认忽略。聊天和末位置集成通过 24 项。五包 Clippy、格式和无 SIMD 构建通过。另行运行默认忽略的 4K、8K、16K、32K 有序分派与在线注意力两项检查，在线相对有序的最大绝对误差为 1.1175871e-6。正式实现另用单、双线程逐位核对 4096 后的 2、5、7 行、冷缓存、恰好够用及少一个元素时的容量边界和计数。

### 严格 HTTP、分页与内存复核

- [37d8ed3 长请求](https://github.com/aiqubits/quantinfer/actions/runs/52394860697)，产物 18095995369，Xeon 8573C。2048 输入单路和四路的吞吐比 0.775、0.826，首字 p95 比 1.352、1.201，后续 token p95 比 0.460、1.280，均未通过。
- [46e2206 短请求](https://github.com/aiqubits/quantinfer/actions/runs/52400439020)，产物 18093628525，EPYC 9V74。按 26 一、四路及 256 一、四路排列，吞吐比 0.834、0.823、0.686、0.715，首字 p95 比 1.357、1.349、1.527、1.401，后续 token p95 比 1.066、1.188、0.961、1.456。四组均未通过。两次均核对提交、驱动摘要并复算原始记录。
- [5d0315e 分页服务](https://github.com/aiqubits/quantinfer/actions/runs/52401457193) 产物 18094277941，复核连续与 32 token 分页各 71 次完成、284 个 token，预留全部释放。分页相对连续的吞吐比 1.0024、首字和后续 token p95 比 1.0068、0.9950，均通过。
- [5d0315e AVX2 内存](https://github.com/aiqubits/quantinfer/actions/runs/52401441286) 产物 18094532142。核对 12 份记录的计划、计数、参考摘要及每层 KV，最大独立 logits 误差 0.000079155，峰值申请 477561056 字节，最小计划余量 2439148 字节，均通过。
- [514702c 的 F16 FMA 质量](https://github.com/aiqubits/quantinfer/actions/runs/52401756695) 产物 18096105400，AVX‑512 单线程，严格和 FMA 路径的 1024 次预测困惑度分别为 52.35192、52.35189，32 道题正确数均为 22，按 token 归一化均为 23。质量配对通过，CPU 对标单独验收。

### 用同一转置内核计算不足八个键的注意力

- 原双头内核在不足八行及仅多一行时，各查询头逐个键标量归约。改为按可见行借用 F32 头或在独立栈帧中展开对应的 F16、Q8_0 头，使用 AVX2 寄存器转置，按原顺序相乘与相加，只写回有效分数。已有完整块且多 2～7 行时仍然重用最后八个键。单独核对 1～33 行逐分数结果、带符号零和极小值。
- 46dfb36 与本次实际实现单层全部头对照。Xeon 8370C，29 种长度，核 0、1、2 各预热后交错 61 对，三个核心各自线程 CPU 时间比的中位数再取中位，174 组全部逐位相同。按 1、2、7、9、25 个键排列如下。8、16、24、32、64、128、256 个键的完整块对照范围为 0.9671～1.0291。核内差距不能代表整模型解码。

| KV | 指令集 | 1 | 2 | 7 | 9 | 25 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| F32 | AVX2 | 0.691 | 0.456 | 0.209 | 0.865 | 0.935 |
| F32 | AVX‑512 | 0.697 | 0.451 | 0.225 | 0.875 | 0.930 |
| F16 | AVX2 | 0.859 | 0.557 | 0.321 | 0.926 | 0.970 |
| F16 | AVX‑512 | 0.867 | 0.578 | 0.342 | 0.930 | 0.966 |
| Q8_0 | AVX2 | 0.848 | 0.572 | 0.276 | 0.946 | 0.973 |
| Q8_0 | AVX‑512 | 0.842 | 0.488 | 0.255 | 0.956 | 0.972 |

- 发布版四包通过 244 项，默认忽略 44 项，聊天和末位置集成通过 24 项。五包 Clippy、格式及 CPU SIMD 后端的 wasm32-unknown-unknown 构建检查通过。修正测试扩展至 33 行后哨兵容量未同步的问题，另消除非 x86 目标上未使用的参数和导入。

### 严格 Q4_0 的 64 行分块试验与 Q4_K 整机回放

- 在 46dfb36 上试用严格 AVX2 每 64 行共享一次权重解包。输入每 16 个块或 8 个块一段，最多 128 KiB 重排区。合成 1024×1024 的 16 块方案，三核共 39 对线程 CPU 耗时比中位数 0.9081，但 2048×1024 为 1.0342。改用校准 Q4_0 GGUF（摘要前缀 `5ab343f758ea`）每隔四层取一层的 35 个真实投影权重，输入为合成的 128 行，按原深度次序核对逐位输出。绑核 0/1、1/2、2/0，预热后每个矩阵每种线程数各 7 对，共 1470 对。按 1024、2048、3072 个输出通道，逐矩阵逐绑核的进程 CPU 耗时比中位数再取中位，单线程 0.9956、1.0260、1.0176，双线程 1.0261、1.0301、1.0106。保留 32 行上限。
- [514702c 严格 Q4_K 限定 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52401751277) 产物 18095272617，EPYC 7763。复核 78 份原始结果，生成 token 一致。按 26、256 输入单/双线程及 2048 双线程输出 8/128 排列，首字比 1.103、1.305、1.222、1.255、1.145、1.138，解码比 0.733、0.799、0.847、0.882、1.416、1.456。26 单线程参考端、256 双线程本端计时不稳。整机未通过。26 单线程解码独立追踪中，投影占 75.3%，输出头占 22.9%，GQA 占 1.0%。
- [5d0315e 校准 Q4_0 扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52401451963) 产物 18096051262，复算 8192 个预测困惑度 61.86361，256 题正确 174，按 token 归一化后 183，跨块摘要与调用数通过。
- [7640531 校准 VNNI 质量](https://github.com/aiqubits/quantinfer/actions/runs/52403466146) 产物 18096026340。控制组和动态组 1024 个预测困惑度分别为 59.64171、60.15798，32 题均正确 23，按 token 归一化后 22。质量通过。[整机 AMX 作业](https://github.com/aiqubits/quantinfer/actions/runs/52403466146/job/162101473547) 缺少 `amx_tile`，在预检退出，没有本版性能数据。

### 紧凑 KV、分页、内存和工作负载复核

- [7640531 F16 KV](https://github.com/aiqubits/quantinfer/actions/runs/52403449481) 与 [Q8_0 KV](https://github.com/aiqubits/quantinfer/actions/runs/52403454860) 产物 18096845432、18095393088，各复算 4 项质量和 9 份运行记录，均通过。相对 F32，首字比 0.8801、0.9439，解码吞吐比 1.0088、1.1654，峰值 RSS 比 0.9101、0.8386。
- [7640531 服务](https://github.com/aiqubits/quantinfer/actions/runs/52403460419) 产物 18096492013，连续和 16 token 分页各完成 78 和 79 个请求，预留全部释放，吞吐比 1.0105，首字和后续 token p95 比 0.9983、1.0687，分页对照通过。
- [46dfb36 AVX‑512 内存](https://github.com/aiqubits/quantinfer/actions/runs/52404329475) 产物 18095772243，复核 12 份记录、分块、预填充调用和每层 KV。最大独立 logits 误差 0.000079155，峰值申请 477561056 字节，最小计划余量 2439148 字节，均通过。
- [46dfb36 工作负载矩阵](https://github.com/aiqubits/quantinfer/actions/runs/52404316203) 的 Q4_K、Q5_K 和 Q6_K 数值产物 18096860304、18096282080、18095492591 已复核。8、12、8 组 logits 与 KV 最大误差均为零，Q5_K 包含 AVX‑512，另两种覆盖标量和 AVX2。[封装分组](https://github.com/aiqubits/quantinfer/actions/runs/52404316203/job/162100430615) 产物 18095378414。复算 40 份含预热的原始记录。单文件 LZ4 与三种包通过，单文件 Zstd 未通过。26 输入双线程参考版三次首字为 1868.34、1449.36、1447.67 毫秒，预填充与首字最大最小比为 1.2906，高于 1.25。候选版为 448.41、455.52、452.37 毫秒，比值 1.0159。保留失败结论和原门槛。
- [46dfb36 服务](https://github.com/aiqubits/quantinfer/actions/runs/52404322918) 产物 18095654711。连续与 64 token 分页完成 73、72 次请求，预留全部释放。重算吞吐比 0.9916、首字与后续 token p95 比 1.0073、0.9934，均通过。同版工作负载产物 18094409636 的 Q4_K、Q5_K、Q6_K 原生单文件 256 输入、双线程均通过。
- [514702c F16 FMA 与 llama.cpp](https://github.com/aiqubits/quantinfer/actions/runs/52401756695) 产物 18096343388，Xeon 6975P‑C。回放 78 份原始结果和独立追踪，六组 token 一致、计时稳定，完整请求全部通过。按 26、256 输入单/双线程及 2048 双线程输出 8/128 排列，首字比 0.802、0.785、0.868、0.944、0.920、0.917，解码比 1.516、1.279、1.545、1.270、2.063、2.173。仅适用于这台主机和显式启用的 F16 FMA 配置。

### AVX‑512 预填充的紧凑 KV 双头计算和 F32 续写

- F16 和 Q8_0 的单分数区宽内核在可见长度超过 32 时并行归约八个独立键，两个查询头共用一次值加载。紧凑键仅按需展开，完全可见的前缀按原次序乘加，三角区逐位置排除未来值。前 32 个位置的短调用保留原遍历。F32 的单分数区保留四键、单头顺序。新测试覆盖三种存储、全部八种键余数、每头全部输出位和分数区边界。
- Xeon 8370C，7cd8637 与改动后的实际单层内核。输入合成，所有头，逐位一致。分别绑定核 0、1、2，预热后按轮交换执行顺序，按每个形状在每个核上的线程 CPU 耗时比中位数再取中位。紧凑存储各测 13 组，起始行小于 448 时每核 31 对，其他 13 对。超过 32 个位置的 12 组各计 900 对，F16 的组间中位为 0.9432，10 组改善，最慢 1.0512。Q8_0 为 0.8985，12 组改善。额外的 0+32 对照各 93 对，分别为 1.0158 和 0.9729。F32 单分数区同宽对照 8 组共 690 对，中位 0.9984，范围 0.9430～1.0583。
- F32 在可见前缀至少 128、查询为 32～128 且按 8 对齐时使用宽内核。原 128 行不变。窄、宽分派分别按现有 512、1024 分组门槛准备分数区，按同一合成输入对照。26 组含短前缀和 16、24 行对照。新分派实际覆盖的 21 组、1413 对全部逐位相同，21 组中位耗时比都低于 1，范围 0.6195～0.9104，中位 0.7466。单层耗时不代表整机延迟。
- 对 2048 输入按 32 行分块，F32 前三块仍为 4×2，后续使用 8×2。64 行时第一块为 4×2。核验 CLI、工作区、完整 KV 和逐层计数。原来两项 Python 测试仍假定 32 行全部走窄内核，改为分开核对 96、1952 行，并拒绝总数相同但分派错误的记录。128 行分块与紧凑存储的预算不变。对 F32 32～127 行分块且上下文至少 128，未使用更大分组预算时的保守计划最多增加每位置 16 个 F32，即 32K 上下文增加 2 MiB。单独检查实际分配和保留容量。
- 本地 7cd8637 和候选发布版按同一个校准 Q4_0 GGUF（摘要前缀 `5ab343f758ea`），AVX‑512，256 输入、4 输出，各五个独立进程。双线程 F32 按 32、64 分块，单线程 F32 按 128 分块，单线程 F16、Q8_0 按 32 分块。逐项核对生成 token、KV 字节数、实际分配、容量和解码工作区，前后一致，峰值 RSS 最大绝对差 228 KiB。F32 严格路径在末层只选最终查询，前三组宽内核分别完成 4320、5184、6912 行，窄内核分别为 2592、1728、0。两种紧凑存储均为 7168 宽行，预填充保留 16384 字节。每组一次，未作为时延验收。
- 本地发布版四包 245 项通过、44 项默认忽略。另执行 4K～32K 分派边界和 Q8_0 直接计算，均通过。命令行与末位置集成通过 24 项，审计分配器自检通过，真实审计待云端运行。格式、Clippy、wasm32 SIMD 后端、无默认特性 CPU 后端和相关工作流语法检查通过。

### 未选方案和旧版原始结果复核

- Q4_K AVX2 解码测试采用 196 个投影形状的合成面板，先比较 45 对。高半字节保留原位再将比例缩小 16 倍的单、双线程进程 CPU 耗时比分别 1.0972、1.1056，AVX‑512 另测 93 对为 1.0828、1.0639。AVX2 拆成两个 8 字节加载再扩宽的单线程初测 0.9336，双线程 1.0485。三核单线程交错复测，两种写法各 183 对，线程 CPU 耗时比分别为 1.0088、1.0138。保留原实现。
- 尾部不足整组时重算最后几个可见键的预填充试验，三种存储合计 92 组全部逐位一致，部分短前缀变慢。AVX2 将单分数区改用多分数区的值归约和八键点积后，F16 多组仍然较慢。两项都不启用。
- [46dfb36 工作负载](https://github.com/aiqubits/quantinfer/actions/runs/52404316203) 产物 18097456411、18097343515、18098760601 复核完成。GGUF 四项与基线分组七项通过。连同原生 K 三项、封装四项共 18/19 通过，保留单文件 Zstd 超出计时稳定性门槛和汇总失败。该次常规 CI、校准量化和模型一致性被取消。
- [7cd8637 主线 CI](https://github.com/aiqubits/quantinfer/actions/runs/52407332314/job/162110618783) 七个作业通过，原生 AMX‑INT8 命中，单任务与双线程池面板分别为 2、2。未由此推断整机性能。
- [7cd8637 的 32 行分页服务](https://github.com/aiqubits/quantinfer/actions/runs/52407346014) 产物 18097702554，连续和分页分别完成 332、336 个请求，包含 83、84 个断连。预留全部释放，重算吞吐比 1.0075，首字、逐 token p95 比 0.9922、0.9268，均通过。
- [7cd8637 BF16 质量](https://github.com/aiqubits/quantinfer/actions/runs/52407351341) 产物 18097031738，AVX‑512 单线程，复算 1024 个预测位置困惑度，严格组和 FMA 分别 52.35191、52.35192。两组 32 题均答对 22，按 token 归一化后均为 23。
- [7cd8637 F16 KV](https://github.com/aiqubits/quantinfer/actions/runs/52407334492) 和 [Q8_0 KV](https://github.com/aiqubits/quantinfer/actions/runs/52407340198) 产物 18098396060、18097022881，EPYC 7763。按原提交复算各 4 组质量、英文 EOS 及 9 份运行记录。相对 F32，F16 首字比 1.0807，解码吞吐比 1.1029，峰值 RSS 比 0.9102。质量通过，三次首字 80413.83、102128.70、80901.94 毫秒，最大最小比 1.2700，连同预填充超出 1.25 的稳定性门槛，运行验收失败。Q8_0 的三项比为 0.9580、1.1605、0.8386，复核通过。
- [7cd8637 BF16 FMA 整机](https://github.com/aiqubits/quantinfer/actions/runs/52407351341/job/162113455687) 产物 18097284734，EPYC 9V74。复核 78 份报告，稳定且生成 token 一致。按 26、256 输入单/双线程和 2048 双线程 8、128 输出，首字比 1.728、2.009、1.829、1.804、1.531、1.506，解码比 0.865、1.113、0.904、1.129、1.393、1.434，六组首字和两组单线程解码未通过。独立追踪中 26、256 单线程的七项投影分别占预填充算子计时和的 95.65%、93.59%，2048 双线程 8 输出占 71.88%。

### 工作负载矩阵失败时逐项复核

- 在核对提交、固定门槛、主机、脚本摘要、文件和配置之后，完整但未通过的分组也逐项回放。失败项带名称和原始数据复算原因，其余保留实测比值。即使原始测量都通过，上游失败仍否决验收，汇总写出报告并返回非零。缺少分组、来源不符、数值不合格仍直接拒绝。
- 用 46dfb36 的采样代码和产物在新增时钟要求之前核对汇总诊断，四组共 19 项，精确定位 `q4_0-single-zstd-26-t2` 参考端预填充和首字比 1.2906，其余 18 项保留结果。新采样同时保存每个选定 CPU 的八项起止时钟，与同机对照和 HTTP 一样，在回放矩阵、Q4 增量与稳态解码时重算抢占率。拒绝缺失、回退、核心不符、布尔冒充比例和篡改值。原上限 1% 不变。历史产物没有这些时钟时仍需用对应版本回放。
- 基准脚本 150 项和一致性脚本 37 项通过。覆盖两个分组同时失败、原始样本正常但上游拒绝、计数与绑核不符及恰好 1% 的边界。

### beb25e6 严格整机和跨块证据

- [2K 严格 Q4_0 配对](https://github.com/aiqubits/quantinfer/actions/runs/52411202263)，产物 18099560897。用 `q4_prefill.verify` 从原始文件重放，失败报告一致。Xeon 6975P-C、glibc 2.43，对照 2e2af4f，五组基础门槛通过，状态探针中的全词表 logits 和 28 层 KV 一致。按 26 单/双、256 单/双、2048 双线程，首字耗时比为 0.9855、0.9801、0.9856、0.9667、0.9199，解码吞吐比为 1.0055、1.0113、1.0005、1.0029、0.9880，峰值 RSS 比为 1.0000～1.0001。2048 首字仅降低 8.01%，未达到 15% 增量目标。
- [内存](https://github.com/aiqubits/quantinfer/actions/runs/52411180310)，产物 18098423716。复核 AVX‑512 单线程 12 条记录，同一输入各块长的 28 层 KV 摘要一致，独立 logits 最大绝对误差不超过 0.000080。2048 输入，32、64、128 分块各层分别有 1952、1984、2048 行命中宽内核。两次分配峰值的较大值为 472400096、474382560、477561056 字节，均在计划内。26 输入，26、7、1 分块均无宽内核命中。
- [F16 KV](https://github.com/aiqubits/quantinfer/actions/runs/52411186577)，产物 18098942189。EPYC 9V45，复核源码、模型和参考摘要，四项质量、跨块、EOS 和九条进程记录通过。相对 F32 KV 的首字耗时比 1.0731、解码吞吐比 1.1492、峰值 RSS 比 0.9101。
- [矩阵的 K 系列数值检查](https://github.com/aiqubits/quantinfer/actions/runs/52411197063)，产物 18099850133、18098648745、18098872856。用该版 `check_k_quality` 核验 28 条记录，一和四线程，26、256 输入，32 分块和四步解码，logits、KV 的最大误差均为零。Q4_K、Q6_K 仅覆盖标量和 AVX2，Q5_K 还覆盖 AVX‑512。此处不判定矩阵性能。
- [Q8_0 KV](https://github.com/aiqubits/quantinfer/actions/runs/52411191510)，产物 18099651600。EPYC 9V74，同样核验四项质量、跨块、EOS 和九条进程记录。相对 F32 KV 的首字耗时比 1.0142、解码吞吐比 1.1748、峰值 RSS 比 0.8387。两种紧凑 KV 测试机型不同，不能由此推算二者的相对速度。
- [常规 CI](https://github.com/aiqubits/quantinfer/actions/runs/52411176264) 七项通过。[Linux x86‑64 日志](https://github.com/aiqubits/quantinfer/actions/runs/52411176264/job/162123304827) 记录了原生 AMX‑INT8，单矩阵和线程池各两块，一、双线程分组均六块且 VNNI 回退次数为零。24 块 QKV 九对，逐对 AMX / VNNI 耗时比中位数分别为 1.0060、1.0130。确认指令路径，未见加速，整模型与多 NUMA 仍独立验收。
- [容器工作负载](https://github.com/aiqubits/quantinfer/actions/runs/52411197063)，产物 18099681487。Xeon 8573C，对照 3c591e6 的 26 输入、双线程，独立重放单文件压缩及分包的五项均通过，首字耗时比 0.4380～0.4648、解码吞吐比 1.5473～1.6906。上轮基线波动超限的单文件 Zstd 此次通过，两个提交的结论分开保留。

### AVX‑512F 紧凑 BF16 FMA 短预填充

- 只改显式 `--fused-prefill` 的 BF16 投影。每个任务有 13 或 26 行且宽度至多 2048 时，复用两组各 16 列的权重，累计 13 行。激活保持 F32，内积仍按深度顺序每步一次 FMA。严格路径、原生 BF16 点积、F16、AVX2 和单行解码均沿用原算法。
- 26 行、双线程、输入宽度至少 1024、输出宽度 1024～4096 且为 64 的倍数时，每线程计算半幅。保留权重原始行距，只为右侧多申请至多 208 KiB，失败时仍按行计算。逆序合并以免覆盖左侧，投影计数只增加一次。
- Xeon 8370C，对照 beb25e6 的实际 SIMD 入口，26 行固定伪随机 F32 激活、Qwen3-0.6B 原始 BF16 权重（SHA‑256 前缀 `f47f71177f32`），28 层共 196 个投影。计时前转置，进程 CPU 时间包含输出分配、并行计算及拼接。每组先逐位核对，再轮换先后顺序测 11 对。分别限定 CPU 集合 0/1、1/2、2/0。先算每矩阵每组逐对耗时比中位数，再按下表汇总。共享主机上观察内核方向，不能外推整模型 TTFT。
- 初版未限制每个任务的宽度，1024×3072 单线程耗时比 1.0898，放弃该分派。最终该形状单线程走原 8 行内核，双线程每份 1536 列。全体 588 组单线程中 388 组变快，双线程 430 组变快，所有逐位检查通过。

| 输入×输出 | 每档线程数的样本组数 | 单线程候选 / 原版 | 双线程候选 / 原版 |
| --- | ---: | ---: | ---: |
| 3072×1024 | 84 | 0.9200 | 0.8371 |
| 1024×3072 | 168 | 1.0031 | 0.9723 |
| 1024×1024 | 168 | 0.8990 | 0.8726 |
| 2048×1024 | 84 | 0.8999 | 0.8453 |
| 1024×2048 | 84 | 0.9366 | 0.9005 |
| 汇总中位数 | 588 | 0.9272 | 0.8959 |

- 逐位对照测试覆盖 8～32 行中的八种形状、奇数深度、2048 与 2112 列、原始步幅、错误尺寸、FMA 和原生点积的分派及计数。硬件缺失时跳过对应 ISA。

- 本地发布构建 247 项通过、44 项忽略，聊天生成和末位置回归另通过 24 项。基准与一致性脚本分别通过 150、37 项。五个包 Clippy、格式、SIMD 的 wasm32 和 CPU 无默认特性检查通过。整模型 BF16 FMA 公开质量及同文件整机对标待验收。

### 前序主线的原始报告回放

- [46dfb36 严格 Q4_0 至 8K](https://github.com/aiqubits/quantinfer/actions/runs/52404335275)，产物 18100725042。用对应版本脚本重放 EPYC 7763 的 104 份报告，生成 token 均一致。按 26 和 256 的单/双线程、2048 双线程输出 8/128、4096 和 8192 双线程，首字比 1.320、1.401、1.540、1.561、1.372、1.370、1.287、1.187，解码吞吐比 1.036、1.048、1.151、1.140、1.617、1.743、2.023、2.728。解码速度均过线，八组首字仍超限。参考端 256 双线程首字和 8192 解码波动比分别为 1.2893、1.2707，超过 1.25。
- [beb25e6 矩阵](https://github.com/aiqubits/quantinfer/actions/runs/52411197063) 补入分组产物 18100715584、18098229518、18099628169，连同已复核的容器与 K 数值记录，重新执行 `aggregate`，与汇总 18098524473 一致。对照 3c591e6 的 15 份模型、19 项用例通过。该基准和同文件 llama.cpp 的性能要求独立。
- [7297ee2 BF16 FMA 质量](https://github.com/aiqubits/quantinfer/actions/runs/52414112571)，产物 18099667982，参考 18099033711。复核源码、协议、模型、独立参考摘要并重算每个选项及 1024 个预测位置。AVX‑512 单线程，严格与 FMA 困惑度为 52.35191、52.35192。PIQA 均答对 22/32，按 token 归一化均为 23/32。候选 20384 次紧凑投影中 18228 次符合条件且全部命中 FMA，严格组为零。

### 较短前缀的有序 AVX‑512 F32 查询分组

- 16/8/128 注意力，按 8 对齐的 32～128 行块从可见位置 128 起复用 KV。原来需要 64 行且可见位置至少 1024。每个任务最多四组，查询数不足时只给实际分到的完整八行块各一组。保持因果范围、点积、归一化和加权求和次序，未改变 AVX2、F16、Q8_0、分页及在线注意力。
- 最大四组时每线程 64 条分数通道。在 8192 个可见位置之后逐步缩减组数。两线程分组上限合计 4 MiB。超过 32K 的单组长序列仍按实际长度预留。预算考虑末块可能缩短并对齐，保留已分配的峰值与解码空间。短块会多占空间。例如从位置 96 起的 32 行双线程从 15360 增至 30720 字节，两侧分别覆盖 112、128 个键。单线程 32 行、8K 从 512 KiB 增至 2 MiB。默认 128 行、2K 的预算峰值不变。
- Xeon 8370C，与 7297ee2 的同一生产 SIMD 内核切换分组数对照。合成 Q/K/V，完整 8 个 KV 头，模拟后端按因果工作量划分两段，各用独立分数区，计时不含模型投影或工作区分配。第一轮 23 个形状，比较一、二、四组，所有逐位一致。第二轮更换输入和随机种子，按最终工作线程实际块数限制容量。25 个形状，32～128 行，可见位置 128～8192，轮换绑定 0/1、1/2、2/0。预热核对后，4K 和 8K 每组 7 对，其余每组 15 对，交替先后。先按形状和绑核取逐对耗时比中位数，再按绑核和形状各取中位数。单线程用线程 CPU 时间，双线程用进程 CPU 时间。全部 150 组逐位一致，144 组变快。

| 查询行 | 形状数 | 单线程耗时比 | 双线程耗时比 |
| --- | ---: | ---: | ---: |
| 32 | 6 | 0.7445 | 0.8172 |
| 64 | 4 | 0.7985 | 0.8113 |
| 128 | 8 | 0.7879 | 0.8050 |
| 全部，含其余行数 | 25 | 0.7953 | 0.8207 |

- 本次在 896 位置、128 行复测为 0.7780、0.7633。保留此前独立试验的单核退化记录。本轮结果只覆盖单层注意力，整机增量与外部对标仍待验收。
- 严格 AVX‑512 Q4_0 另试显式控制八项归约树的寄存器，合成四个投影尺寸，5～8 行，三核各 31 对。均逐位一致，但 16 个形状的跨核耗时比中位数均大于一，汇总 1.0675。未采用。
- 本地发布版 247 项、集成 24 项通过，44 项默认忽略。其中单独执行 AVX2 与 AVX‑512 的 4K、8K、16K、32K 检查，32、128 行共 16 例通过。核对预算、分区字节数、解码释放和跨分块逐位一致。五包 Clippy、格式、wasm32 SIMD、CPU 无默认特性、基准脚本 150 项和一致性脚本 37 项通过。
- 校准 Q4_0 GGUF（SHA‑256 前缀 `5ab343f758ea`）实测，AVX‑512 双线程。26、2048 输入按 128 分块，256 输入按 32、64、128 分块。与先前保存的同机同模型 128 分块严格结果比较，每组均为四步贪心 token、759680 个 logits 及全部 28 层 KV 摘要一致。256 输入分别有 4320、5184、6912 行命中宽内核。以上为数值验证。

### 7297ee2 BF16 整机和 c358717 K 类数值

- [7297ee2 同文件 BF16 对标](https://github.com/aiqubits/quantinfer/actions/runs/52414112571/job/162136259983)，产物 18101345998。EPYC 9V45，已核对公开质量的两份报告和独立参考摘要，重放 78 份整机文件。按 26、256 输入单/双线程和 2048 双线程输出 8/128 排列，首字耗时比 1.650、1.577、1.467、1.619、1.302、1.296，解码吞吐比 1.419、1.251、1.520、1.313、1.719、1.836。稳定性与生成 token 一致，工作流的六组解码门槛均通过，六组首字均超限。26 单/双线程的预填充投影占比分别为 94.2%、90.9%。2048 输入生成 8 个 token 时投影占 71.2%，注意力占 23.4%。与 7cd8637 机型不同，不能直接归因于 13 行分块。该提交常规 CI、模型一致性、校准量化已取消。
- [c358717 K 数值](https://github.com/aiqubits/quantinfer/actions/runs/52416197907)，产物 18100287351、18099789800、18099549054。重放 Q4_K 的 8 条以及 Q5_K、Q6_K 各 12 条，logits、KV 最大误差均为零。Q4_K 仅覆盖标量和 AVX2，另两种覆盖标量、AVX2 与 AVX‑512。
- [c358717 内存](https://github.com/aiqubits/quantinfer/actions/runs/52416171913)，产物 18100579648。AVX‑512 单线程 12 条记录均通过，原始独立参考摘要、三种分块下的 28 层 KV 均核对一致，最大 logits 绝对误差不超过 0.000085。2048 输入的 32、64、128 分块，分配峰值 472793312、474382560、477561056 字节，均低于各自预算 475375616、478221312、483496960 字节。相对 beb25e6，32 行复用峰值增加 393216 字节，另两种不变。
- [c358717 严格 Q4_0 增量](https://github.com/aiqubits/quantinfer/actions/runs/52416176950)，产物 18100329334，重放全部 logits 和 KV，重算结果与报告一致。相对 2e2af4f，按 26 单/双线程、256 单/双线程、2048 双线程排列，首字比 0.9837、0.9789、0.9799、0.9601、0.9227，解码吞吐比 1.0140、1.0286、0.9887、1.0049、1.0228，RSS 比不超过 1.0001。2048 首字仅降低 7.73%，仍未达到 15%。

### AVX‑512 查询转置与对照范围

- 有序单组、分组和在线注意力共用一个 16×16 查询转置。每次从八行、每行两个头加载连续的 16 个坐标，先在 128 位分组内转置，再合并相应分组。沿用原有查询缓冲和归约次序。单元测试逐位核对 8 个 KV 头各自对应的两个查询头及全部 128 个坐标，包括非有限值和负零。
- Xeon 8370C，以 c358717 为基线，两边提取生产代码，使用相同合成输入与完整八头单层调用。每个形状先核对所有输出位，再交换先后顺序。分别绑定 0、1、2 号逻辑核，以线程 CPU 时间计算逐对耗时比。可见位置少于 512 时有序路径 29 对、在线 43 对，更长时分别为 13 和 17 对。先按每核和形状取中位数，再按核取中位数，最后汇总形状。只比较相同存储和相同算法的前后版本。下表长度为可见位置总数。

| 路径 | 8～256 位置形状数 | 候选 / 基线 | 512～2048 位置形状数 | 候选 / 基线 |
| --- | ---: | ---: | ---: | ---: |
| 有序 F32 | 6 | 0.9005 | 6 | 1.0064 |
| 有序 F16 | 8 | 0.9272 | 6 | 0.9761 |
| 有序 Q8_0 | 8 | 0.8990 | 6 | 0.9906 |
| 在线 F32 | 12 | 0.7478 | 3 | 0.9826 |

- 短输入 34 个形状的跨核中位数均下降。有序 F32 的最短可见长度为 128，紧凑存储为 32，在线为 8。长输入单个形状最多慢约 2%，单层结果不能代替整机门槛。另试 AVX2 八行转置，F16 的 32 行短输入三核中位耗时比 1.146，未启用 AVX2 改动。
- 有序 F32 换种子复测，512～4096 位置七个形状的跨核耗时比中位数为 1.0054，最慢形状为 1152 位置的 128 行，耗时比 1.0493。再按顺序连续遍历至 2048 的全部宽核分块，每核 11 对，每次重用同一分数缓冲，逐位核对全部输出。64 行三核耗时比分别为 0.9882、0.9807、1.1979，128 行为 0.9545、0.9151、1.0236。长输入波动大，不据此认定提速。
- 本地同一校准 Q4_0 模型、同一 256 token 输入，五组对照生成的四个 token、KV 字节和容量、工作区分配都与 c358717 一致，每组的预填充和解码分派分别核对。F32 双线程 32 行、单线程 128 行、在线双线程 64 行预填充工作区均为零，F16 单线程 32 行和 Q8_0 双线程 32 行分别为 16384 和 31744 字节。
- Rust 发布模式 248 项及集成 24 项通过，默认忽略 44 项，另显式运行其中两项 4096～32768 长上下文测试通过。Python 150 和 37 项通过，五包 Clippy、格式、wasm32 SIMD 编译与不带默认特性的 CPU 编译通过。

### c358717 同文件严格路径、扩展质量与分页服务

- [严格 Q4_0 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52416182520)，产物 18102501086。Xeon 8573C，复核 78 份原始报告，所有生成 token 一致，六组均符合稳定性条件。下表均以 llama.cpp 为分母。投影占比只统计 QuantInfer 预填充中名称以 `_proj` 结尾的算子，占比的分母为预填充各算子计时之和。六组解码均达标，六组首字均未达标。长输入仍需优先改善线性投影与注意力。

| 输入 | 线程 | 输出 | 首字耗时比 | 解码吞吐比 | 整请求耗时比 | 投影占比 | GQA 占比 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 26 | 1 | 8 | 1.340 | 1.643 | 0.845 | 91.05% | 1.04% |
| 26 | 2 | 8 | 1.361 | 1.460 | 0.910 | 88.70% | 1.94% |
| 256 | 1 | 8 | 2.349 | 1.600 | 1.806 | 92.67% | 4.57% |
| 256 | 2 | 8 | 2.336 | 1.533 | 1.765 | 89.64% | 5.37% |
| 2048 | 2 | 8 | 1.682 | 2.124 | 1.578 | 71.16% | 24.58% |
| 2048 | 2 | 128 | 1.671 | 2.353 | 0.912 | 71.05% | 24.60% |

- [扩展任务](https://github.com/aiqubits/quantinfer/actions/runs/52416187686)，产物 18102456416、18100467884。单线程 AVX‑512 严格 Q4_0，校准 GGUF 5ab343f758ea，投影 163072 次。核对提交、参考与协议摘要，重算 8192 个预测位置及 256 题，困惑度 61.86361，比参考为 1.12708，PIQA 原始和归一化答对 174 和 183 题，通过。
- [服务](https://github.com/aiqubits/quantinfer/actions/runs/52416192562)，产物 18101296617。连续和每页 32 token 各跑四路并发 59 轮、236 个请求，分别持续 303.94 和 305.36 秒。逐轮核验完成数、路径和回收，512 token 旧流跨重载保持逐位一致。分页相对连续的吞吐、P95 首字、P95 逐 token 耗时比分别为 0.9954、1.0024、0.9924，分页 RSS 从 673632 增至 673976 KiB，均通过。此项不含跨框架比较。
- [工作矩阵](https://github.com/aiqubits/quantinfer/actions/runs/52416197907)已回放产物 18102281841 和 18101681893 中的三个原生 K 与五个容器用例，均通过。相对 3c591e6，K 类首字耗时比 0.0144～0.0881，容器为 0.3299～0.3361。产物 18100354376 的四个 GGUF 用例也通过，首字耗时比 0.0113～0.1179，RSS 比 0.7262～0.7351。另核对基线分片 18101183453 和聚合报告 18103315495，使用四个负载分片及三个 K 数值分片重算，19/19 通过。QIF Q4_0 的 2048 双线程首字、解码吞吐与 RSS 比为 0.0899、4.2914、0.8925。此处是相对旧内部实现的结果。
- c358717 的 CI、模型一致性和校准量化已取消。[Metal 编译](https://github.com/aiqubits/quantinfer/actions/runs/52416167621) 标记失败，GitHub 注释显示托管机容量不足，未取得执行器。

### 3f9cf1c 查询转置整机验收

- [严格增量](https://github.com/aiqubits/quantinfer/actions/runs/52418408740)，产物 18102112596。重放原始 logits、KV 及所有对照，重算与报告一致。相对 2e2af4f，26 单/双线程、256 单/双线程、2048 双线程首字耗时比分别为 0.9924、0.9555、0.9654、0.9670、0.9088，解码吞吐比分别为 1.0312、0.9986、1.0050、1.0132、1.0214，RSS 比不超过 1.0001。2048 首字只降低 9.12%，未通过 15% 门槛。这是相对固定历史提交的累计变化。
- [标准校准 VNNI 和在线注意力](https://github.com/aiqubits/quantinfer/actions/runs/52418403889/attempts/2)，首次主机指令集预检未通过，重试失败作业后已核验产物 18102201796、18101484613。单线程 AVX‑512，使用同一个 5ab343f758ea 模型。重放成对检查并逐项复算 1024 个预测位置和 32 题，严格和候选的困惑度分别为 59.64171、60.21015，两者原始和归一化 PIQA 均答对 23、22 题。严格投影和 VNNI 投影各 20384 次，候选在线注意力 68320 行，标准质量通过。
- [Linux SIMD](https://github.com/aiqubits/quantinfer/actions/runs/52418390737/job/162147873603) 未发现 AMX，tile 布局与退出检查通过。主机缺少 VNNI，跳过 AMX 投影，不能计作原生验收。
- [F16 KV](https://github.com/aiqubits/quantinfer/actions/runs/52418394657)，产物 18102981266。EPYC 9V74，AVX‑512 单线程。重算 9 份执行记录，4 条数值记录均分块一致，最低 top‑10 重合数为 10，英文 EOS 通过。2048 配对样本 KV 从 470679552 降到 235339776 字节，预填充分数缓冲从 524288 降到 131072 字节。相对 F32，首字比 1.0479、解码吞吐比 1.1280、峰值 RSS 比 0.9102，专项通过。

### AVX‑512 BF16 FMA 复用相邻权重

- 仅用于显式 FMA 模式下的 32 行完整任务，深度至少 64，输出列数为 64 的倍数。每个 32 位通道的两个 BF16 权重分别通过左移和掩码展开为 F32，激活保持 F32 精度。前 24 行分成四组 6×64，最后八行使用 8×32。跨深度分块保留奇偶列的部分和，最后一次写回恢复列序。不改变 K 轴 FMA 顺序、驻留权重或输出大小。独立的列切分、短行、解码、原生 BF16 点积和严格乘加沿用原路径。
- 基线 3f9cf1c，Xeon 8370C。直接调用两版 `FloatTile::compact_fma`。从源权重 f47f71177f32 提取全部 196 个 Qwen3 投影，合成相同 F32 激活，单线程 32 行，双线程 64 行，每个工作任务 32 行。每组先逐位核对所有结果，再按投影编号交错切换先后顺序，测 9 对进程 CPU 时间。进程分别限制在逻辑核 0/1、1/2、2/0。依次对配对、绑核组合和投影取耗时比中位数。下表为候选 / 基线，括号内为耗时降低的矩阵数。

| K × N | 矩阵数 | 单线程 | 双线程 |
| --- | ---: | ---: | ---: |
| 1024 × 1024 | 56 | 0.8054 (48) | 0.8525 (44) |
| 1024 × 2048 | 28 | 0.8084 (26) | 0.8711 (24) |
| 1024 × 3072 | 56 | 0.9520 (35) | 0.9159 (49) |
| 2048 × 1024 | 28 | 0.8596 (21) | 0.9327 (23) |
| 3072 × 1024 | 28 | 0.8607 (25) | 0.8218 (27) |
| 全部 | 196 | 0.8736 (155) | 0.8752 (167) |

- 先前还试过只把 32 行分成 10/10/12、11/11/10 和 12/12/8，三种分法的双线程耗时比分别为 1.0146、1.0442、1.0617，未采用。以上均为投影层对照，不代表全模型首字或相对 llama.cpp 的性能。
- 本地发布构建 249 项和集成 24 项通过，44 项默认忽略。新增跨 64 深度边界及偏移缓冲测试，涵盖 31/32 行和 96 列回退，63/64/65 行检查线程分块和独立尾行。Python 150 和 37 项、五包 Clippy、格式检查、wasm32 SIMD 编译和 CPU 无默认特性编译通过。

### 3f9cf1c 量化 KV、在线服务与单请求对标

- [Q8_0 KV](https://github.com/aiqubits/quantinfer/actions/runs/52418399281)，产物 18100954183。EPYC 9V74 实际分派 AVX2 单线程。四条数值记录均分块一致，最低 top‑10 重合数为 9，英文 EOS 通过。复核九个执行记录。2048 配对样本 KV 从 470679552 降到 132378624 字节，两侧预填充工作区都是 65536 字节。相对 F32，首字比 0.9840、解码吞吐比 1.1271、峰值 RSS 比 0.8387。该专项不能证明 AVX‑512 路径的性能。
- [短输入服务](https://github.com/aiqubits/quantinfer/actions/runs/52418403889/job/162151866954)，产物 18103450577。EPYC 9V45，校准 Q4_0、VNNI 和在线注意力。核对驱动、模型、严格与候选的质量报告摘要，在一个服务核上复算五对及预热共 192 条流。四组均通过。以下以同机 llama.cpp 为分母，不代表严格投影或双核结果。

| 输入 | 并发 | 吞吐比 | P95 首字比 | P95 逐 token 耗时比 |
| ---: | ---: | ---: | ---: | ---: |
| 26 | 1 | 2.214 | 0.455 | 0.453 |
| 26 | 4 | 2.132 | 0.449 | 0.446 |
| 256 | 1 | 1.944 | 0.538 | 0.502 |
| 256 | 4 | 2.223 | 0.410 | 0.489 |

- [单请求对标](https://github.com/aiqubits/quantinfer/actions/runs/52418403889/job/162151868191)，产物 18101829374。Xeon 8573C，核对同版 5ab343f758ea 模型、质量配对摘要及 78 份报告。校准 VNNI 与在线注意力的生成 token 一致，六组稳定性、首字、解码和完整请求门槛均通过。没有由此更改默认投影模式。

| 输入 | 线程 | 输出 | 首字耗时比 | 解码吞吐比 | 整请求耗时比 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 26 | 1 | 8 | 0.498 | 1.985 | 0.502 |
| 26 | 2 | 8 | 0.587 | 1.779 | 0.570 |
| 256 | 1 | 8 | 0.388 | 1.924 | 0.418 |
| 256 | 2 | 8 | 0.450 | 1.799 | 0.477 |
| 2048 | 2 | 8 | 0.446 | 2.456 | 0.444 |
| 2048 | 2 | 128 | 0.444 | 2.689 | 0.404 |

### 9ca309c BF16 质量与后续筛选

- [标准质量配对](https://github.com/aiqubits/quantinfer/actions/runs/52420766163)，产物 18103735191、18102941017。单线程 AVX‑512、同一 BF16 GGUF dda16017263d，预填充候选的 18228 次合格投影均执行了 FMA。逐项复算 1024 个预测位置和 32 道题，严格和 FMA 的困惑度为 52.351909 和 52.351924，PIQA 原始与归一化均答对 22、23 题，标准质量通过。
- [同文件对标](https://github.com/aiqubits/quantinfer/actions/runs/52420766163)，产物 18104108056。Xeon 8573C，核对两侧质量报告和模型摘要，复算 78 份原始记录。BF16 FMA 与 llama.cpp 的输出 token 一致，六组首字、解码、完整请求及稳定性均通过。以下为以 llama.cpp 为分母的结果。此前 EPYC 9V45 的首字差距仍待该机型复测。

| 输入 | 线程 | 输出 | 首字耗时比 | 解码吞吐比 | 整请求耗时比 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 26 | 1 | 8 | 0.736 | 1.597 | 0.659 |
| 26 | 2 | 8 | 0.820 | 1.485 | 0.719 |
| 256 | 1 | 8 | 0.659 | 1.594 | 0.653 |
| 256 | 2 | 8 | 0.692 | 1.487 | 0.686 |
| 2048 | 2 | 8 | 0.724 | 2.005 | 0.711 |
| 2048 | 2 | 128 | 0.720 | 2.147 | 0.581 |

- 本机另试将奇偶列分离扩展到 26 行任务，沿用三组绑核与全部 196 个真实投影，每组交替 9 对。相对 9ca309c，单线程和双线程进程 CPU 耗时比分别 1.1636、1.0636，未采用。严格 BF16 直接套用 32 行分块时，1024×3072 单、双线程比分别为 1.1361、1.0467，不扩大到该形状。
- [Linux SIMD](https://github.com/aiqubits/quantinfer/actions/runs/52420763042/job/162155959068) 在缺少原生 AMX 和 VNNI 的主机上验证退出路径。

### 严格 BF16 的 1024 列分块

- 在 9ca309c 基础上复用相邻 BF16 权重的读取方式。只在 AVX‑512F、32 行、1024 个输出列、输入深度为 1024、2048 或 3072 时进入严格分支。逐元素先乘再加，保留原始顺序及两次舍入。FMA 仍由显式配置启用。单元测试对比原 16 行任务的全部输出，在两种寄存器分块边界抽查标量结果，并要求样本确实能区分两次舍入和一次舍入。
- Xeon 8370C，按 9ca309c 的 196 个真实投影筛选，再只测满足条件的 112 个矩阵。相同合成激活、相同绑核组合及每组 9 对进程 CPU 时间，先对比全部输出位。按投影汇总，单线程 32 行有 80 个更快，双线程 64 行有 76 个更快。两侧中位耗时比分别为 0.9287、0.9221。按深度 1024、2048、3072 排列，单线程为 0.9080、0.9382、0.9506，双线程为 0.9426、0.9283、0.9081。

### AVX‑512 紧凑 KV 在输出区复用分数

- F16、Q8_0 预填充在一个工作分区内至少有 24 行时，尝试从尚未写入的输出尾部借用两组或更多分数。每个位置每组需 16 个 F32，保留足够放下两组的完整八行块。前部至少还有两块才执行共享，最后用调用方原有的单组缓冲计算保留行，覆盖所有借用位置。用物理跨度区分每行 1024 个半精度值和 32 个 Q8_0 块。沿用原来的栈上 KV 分块，未提高持久工作区或验收上限。
- Xeon 8370C，相对 9ca309c，固定到 0、1、2 号逻辑核逐个运行。8 个 KV 头、合成输入，交换前后次序，所有输出逐位核对。每个形状先对线程 CPU 时间比取中位数，再跨核取中位数。32～4096 个可见位置，24～128 行的 22 个形状中 21 个实际分组，另外一个为 2048 位置、32 行的回退。首次筛选 512 位置以下 29 对、其余 13 对，F16 和 Q8_0 分组形状中位比 0.8661、0.8660。正式版本更换种子、调换绑核顺序，分别 35 和 17 对，F16 为 0.8405，Q8_0 为 0.8651。两轮中每个分组形状的跨核中位数都下降。
- 32 行的回退形状不计入上述分组结果。首次筛选 F16、Q8_0 的耗时比 1.0422、1.0053，正式复测 0.9673、1.0622。另用第三个种子每核 53 对，第一轮三核的 F16 比值分别为 1.0418、1.8591、0.9866，Q8_0 为 1.0241、1.0077、0.9998。同一二进制和种子交换绑核顺序后，按 0、1、2 号核列出，F16 为 0.9824、0.9838、1.0068，Q8_0 为 1.0009、0.9921、1.0164。反汇编中两版入口的向量指令静态计数相同，分派及调用点有变化。1 号核的异常未复现，原因未定。
- 同一校准 Q4_0 GGUF 5ab343f758ea，真实 256 token 输入，按单线程 32 行、双线程 64 和 128 行分别对 F16 与 Q8_0 KV 做独立进程对照。六组均实际执行 AVX‑512 的 7168 行宽预填充，生成序列均为 785、14796、27455、3267，工作区分别保持在 16384、30720、29184 字节，KV 有效量、容量和分配均不变。各测一次用于正确性，双线程 128 行的 Q8_0 首字由 4.35 秒升至 5.19 秒，暂不据此判定性能通过。
- 再用同一探针分别链接前后两版，在双线程 64 和 128 行上核对每个位置全部 logits（预填充和后续四个位置）、28 层各 260 行的 K 和 V 还原为 F32 后的逐位摘要。同存储跨分块也一致，两份完整报告的 SHA‑256 均为 ba50ebcf642afb2f75045f5734cbfa615a00b8feb420542beff38e56f9cc662a。F16、Q8_0 缓存分配分别为 31195136、17547264 字节。
- 发布构建单元和集成测试共 275 项通过，另显式执行两项默认忽略的 4096～32768 上下文测试，187 项 Python 测试通过。五个包的 Clippy、格式、SIMD 的 wasm32 和 CPU 无默认特性检查均通过。同版整机质量、时间和峰值内存待复验。

### 9ca309c 在线扩展质量和 041b33d 紧凑 KV

- [扩展 VNNI 和在线注意力](https://github.com/aiqubits/quantinfer/actions/runs/52422083479)，产物 18104049106、18103911977。基于 9ca309c、校准 Q4_0 5ab343f758ea，在 AVX‑512 单线程上逐项复核 8192 个预测位置和 256 道 PIQA 两个选项的负对数似然。严格与候选的困惑度 61.863607、62.120046，原始答对 174、176 题，归一化答对 183、186 题，均通过。两侧各执行 163072 次对应的面板调用，候选有 560896 行在线注意力。
- [Q8_0 KV 标准公开质量](https://github.com/aiqubits/quantinfer/actions/runs/52424838329)，产物 18105455350、18103653038。041b33d、相同校准文件、单线程 AVX‑512，两侧均有 20384 次严格 Q4 面板。复核 1024 个预测位置，F32 与 Q8_0 KV 困惑度分别为 59.641710、59.703690，比值 1.00104。PIQA 两侧均答对 23/32，按选项长度归一化后 22/32。
- [Q8_0 KV 独立进程](https://github.com/aiqubits/quantinfer/actions/runs/52424828997)，产物 18103628483。041b33d 在 EPYC 9V45 上实走 AVX‑512 单线程。四组数值及分块一致，最低 top‑10 重合数为 9，九条运行记录与原始报告一致，英文 EOS 通过。2048 输入、32 行分块，KV 分配从 470679552 降至 132378624 字节，预填充工作区从 524288 降至 131072 字节。Q8_0 相对 F32 KV 首字比 1.0746、解码吞吐比 1.3028、峰值 RSS 比 0.8386，符合冻结协议。没有将跨存储差异记为相对上一版的增益。
- 对先前较慢的本机 Q8_0 样本另做六对同存储独立进程交替，9ca309c 与 041b33d，校准 GGUF、双线程、256 输入、128 行分块。首字中位数 4614.47、4272.66 毫秒，逐对比值中位数 0.9581，解码吞吐逐对比值中位数 1.0406，峰值 RSS 中位数 2403548、2403634 KiB。六对输出和分配一致。两侧首字最大与最小之比分别为 1.7942、1.2763，超过 1.25，不据此认定端到端性能改善。

### 041b33d 原生 AMX 分组投影

- [Linux CPU SIMD](https://github.com/aiqubits/quantinfer/actions/runs/52424820241/job/162169562223) 实际执行原生 AMX。双线程单次及线程池各命中两个面板。单、双线程分组各命中六个面板且 VNNI 回退次数为零。128 行、输入 1024、输出 2048/1024/1024 的 QKV 在每次调用中均命中 24 个 AMX 面板，三个输出逐位等于同机 VNNI，全部有限。
- 交替顺序预热一次再测九对，每种线程数九对均由 AMX 用时更短。单线程 VNNI 与 AMX 中位数为 2988734、2793309 纳秒，逐对耗时比中位数 0.9355。双线程为 1408794、1340195 纳秒，逐对比值中位数 0.9445。[同版整机配对](https://github.com/aiqubits/quantinfer/actions/runs/52426360422) 的首次执行及失败任务重试均在所需指令集预检退出，未执行质量配对或 AMX 整机计时。不同任务可能落在不同的主机上，原生内核命中不能替代本版整机验收。

### 共同可见的短前缀提前使用有序向量指数

- 对照 041b33d，只降低有序 GQA 预填充在 Linux x86‑64、已核验 glibc 和默认浮点控制字下的分派长度。AVX2 加 FMA 的 4 行双头共用一个键即有 8 个分数，AVX‑512 的 8 行双头有 16 个分数。各自达到两组向量即可执行原路径，原阈值为 4096 和 2048 个分数。保留临近舍入中点及范围外的系统函数回退。因果尾部、分母顺序、解码、在线注意力和工作区均不变。
- 先排除了把 AVX‑512 三角尾部也改为向量掩码的原型。原阈值下掩码填充会多算 56 个无效位置的指数，8、16、32、64 个键的 softmax 耗时比分别为 1.4455、1.1915、1.1023、1.0597。128 个键提前触发向量指数，耗时比 0.4316，因此下一轮只改启用长度。
- Xeon 8370C，合成输入，逐个绑定 0、1、2 号逻辑核。在独立函数对照、同一函数运行时切换阈值、同一函数再复用同一输出地址三轮中，均先在独立输出上逐位对照，再交替计时，取每核线程 CPU 时间配对中位比，再跨核取中位数。首次将两版输出分别放在 64 字节对齐和偏移 16 字节的地址上，长输入 AVX‑512 softmax 出现约 6% 差异，同一段代码也能复现。固定地址后，未改变执行分支的长输入 softmax 比值中位数为 AVX2 0.9999、AVX‑512 1.0000。
- 最后一轮 softmax 每形状每核 99 对，检查所有通道，混入未来位置的 NaN、正负无穷及极大值。会改变分派的 17 组 AVX2 和 12 组 AVX‑512 全部更快，形状间中位比为 0.5463、0.5113。完整 F32 GQA 含键点积、softmax 和加权值，AVX2 每核在 256 位置以下 45 对，其余 17 对，AVX‑512 在 512 位置以下 53 对，其余 17 对。下表只汇总至少有一个分块改变执行分支的形状。最后一轮 AVX2 从 64 开始的 64 行耗时比 1.0261，未把它剔除。其余长输入对照不计入收益，AVX‑512 的 1984 起始、64 行比值波动到 1.1102。

| 预填充 | 形状数 | 独立函数 | 同函数 | 同函数同地址 | 最后一轮变快 |
| --- | ---: | ---: | ---: | ---: | ---: |
| AVX2 | 22 | 0.9103 | 0.8940 | 0.9146 | 21 |
| AVX‑512 | 14 | 0.8431 | 0.8511 | 0.8791 | 14 |

- 以相同探针分别链接 041b33d 和本次发布库。真实 Qwen3‑0.6B 5ab343f758ea、严格 Q4_0、F32 KV、双线程、128 行分块，26 和 256 输入各生成 8 个 token。两版之间、AVX2 与 AVX‑512 之间的生成序列、9 个位置全部有限 logits 和 28 层完整 KV 的逐位摘要均一致。缓存分配分别保持 9633792 和 62390272 字节。两条路径各自的前后报告 SHA‑256 分别以 6412c69f11a1、902e846ae363 开头。
- 发布构建 276 项 Rust 测试通过，另执行两项 4096 至 32768 上下文测试以及两项指数扫描。在 glibc 2.41 上，每种指令集各核对 557858816 个正负 F32 输入。新增 0～33 元素长度、非对齐、旋转异常值和两端哨兵验证。187 项 Python 测试、五包 Clippy、格式、wasm32 SIMD 和 CPU 无默认特性检查通过。2048 整模型增量仍以原配对门槛验收。

### 9ca309c 校准 Q4_0 的长输入服务

- [单核长输入 HTTP](https://github.com/aiqubits/quantinfer/actions/runs/52422083479/job/162171004704)，产物 18105976712。复核服务驱动、5ab343f758ea 模型、严格与候选扩展质量报告的摘要。EPYC 9V45，服务 CPU 0，VNNI 与在线注意力，预热加五对共 96 条流。以同机 llama.cpp 为分母，2048 输入单路的吞吐、P95 首字、P95 逐 token 耗时比分别为 1.868、0.546、0.467，四路分别为 2.067、0.464、0.733。两组均达标，未覆盖严格或双核服务。

### 041b33d 半精度 KV 和 453e63f 的 AMX 复核

- [F16 KV](https://github.com/aiqubits/quantinfer/actions/runs/52424823493)，产物 18103344517。041b33d、EPYC 9V74、单线程 AVX‑512。四组数值与分块一致，最低 top‑10 重合 10，九份运行记录和 EOS 均通过。2048 输入、32 行分块相对 F32 KV 的首字耗时比 1.0375，解码吞吐比 1.1227，峰值 RSS 比 0.9102。KV 分配 470679552 降至 235339776 字节，预填充工作区 524288 降至 131072 字节。
- [453e63f Linux SIMD](https://github.com/aiqubits/quantinfer/actions/runs/52426890183/job/162176646466)。双线程单矩阵及线程池各两个 AMX 面板，单、双线程分组各六个面板，VNNI 回退均为零。128 行 QKV 实际执行 24 个面板，逐位核验通过。单线程九对中五对更快，VNNI 和 AMX 中位数为 3742540、3719284 纳秒，逐对比值中位数 0.9957。双线程仅三对更快，分别为 1738839、1752095 纳秒，逐对中位比 1.0108。两版之间没有修改 AMX 内核，不将 041b33d 的结果外推到所有 AMX 主机。
- [041b33d 扩展 BF16 质量](https://github.com/aiqubits/quantinfer/actions/runs/52424833966)，产物 18105279173、18103398219。模型 dda16017263d，单线程 AVX2，复核 8192 个预测位置与 256 道 PIQA，候选执行 138768 次合格 FMA 投影。严格和 FMA 的困惑度分别为 54.888388、54.888384，两侧原始和归一化答对数均为 176、183。该记录不能证明 AVX‑512 严格分块的扩展质量。

### 453e63f 严格 HTTP 仍有首字差距

- [同文件单核服务](https://github.com/aiqubits/quantinfer/actions/runs/52426909649)，产物 18104874961。严格 Q4_0、0d9f499a861a、Xeon 6975P‑C、服务 CPU 0。核对源提交及服务驱动摘要，复算预热加五对共 192 条流。两端生成序列相同，四组首字 P95 均超过 1.15。256 单路和四路吞吐低于 0.90，四路逐 token P95 也超过 1.15。保留失败结论，未用校准加速模式的通过记录替代。

| 输入 | 并发 | 吞吐比 | llama.cpp P95 首字毫秒 | QuantInfer P95 首字毫秒 | 首字比 | 逐 token 耗时比 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 26 | 1 | 1.099 | 199.808 | 268.185 | 1.342 | 0.730 |
| 26 | 4 | 1.009 | 814.162 | 1041.931 | 1.280 | 0.954 |
| 256 | 1 | 0.736 | 1475.779 | 2382.559 | 1.614 | 0.705 |
| 256 | 4 | 0.773 | 7236.938 | 9608.884 | 1.328 | 1.398 |

### AVX‑512 的有序指数与 SwiGLU 共用七次多项式

- 与 453e63f 对照。两个宽度的向量函数采用同一张八系数表，AVX2 的运算顺序不变。AVX‑512 用 1.5 × 2⁵² 的偏置在一次 FMA 后取得整数缩减量，再把整数低位左移 52 位调整结果指数。区间限定、系统函数回退、舍入模式检查以及 SwiGLU 的先除后乘均保留。
- 令 a = 0.347，取八个 Chebyshev 根。把插值绝对误差界 exp(a) × a⁸ / (128 × 8!) 除以 exp(−a)，再为双精度求值和缩减预留 10⁻¹³，乘以 2²⁴ 得到小于 0.0014 个 F32 ULP 的界。与已核验 glibc 的 0.0017 ULP 合计仍小于 1/256。近中点或输入超出 ±80 时仍由系统计算。
- Xeon 8370C、glibc 2.41，用独立发布探针对全部 2³² 种 F32 输入位型逐一检查。每 8192 项同时核对 AVX2、AVX‑512 与系统 expf 返回位，包括次正规数、有符号零、所有 NaN 编码、无穷和溢出域。两路均无差异。该检查只覆盖本机默认浮点环境。仓库保留常规 CI 的既定扫描区间，并增加手动全量复核入口。

```sh
cargo test --release --locked -p quantinfer-backend-cpu-simd --lib ordered_exp::tests::all_f32_exp_patterns -- --exact --ignored
```

- 在 0、1、2 号核分别绑核，先逐位核对再计时，交替顺序，测量时双方复用同一输出地址。取各核线程 CPU 时间配对比的中位数，再跨核取中位数。SwiGLU 每行 3072 个元素，第一轮各核 81 对，共享系数后换种子各核 101 对。仅替换多项式的原型在 1、26、128 行的中位比分别为 0.9172、0.9131、0.9210。加入偏置缩减后的数据如下。

| 行数 | 1 | 4 | 16 | 26 | 32 | 64 | 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 首轮 | 0.8820 | 0.8837 | 0.8759 | 0.8759 | 0.8747 | 0.8710 | 0.8801 |
| 复核 | 0.8846 | 0.8847 | 0.8854 | 0.8779 | 0.8736 | 0.8753 | 0.8614 |

- 复核时有序 softmax 单独交替 111 对，8～8192 个位置的 18 种形状都有收益，2048 位置中位比 0.8981。完整 F32 GQA 在 512 个位置以下 71 对、其余 31 对。21 个形状中 18 个更快，2048 位置最后 64 行中位比 0.9578。三组未改善的起始位置和行数分别是 (0, 32)、(0, 48)、(128, 64)，耗时比 1.0043、1.0551、1.0331。第一轮同样的三组为 0.9904、0.9744、0.9495。仍以模型对标确认实际收益。

- 双线程真实 Qwen3‑0.6B，严格校准 Q4_0 5ab343f758ea、F32 KV、128 行分块、26 和 256 输入。按 453e63f 相同探针核对两条路径。两版生成序列、每例 9 个位置的完整 logits、28 层全部 K 和 V 及分配均一致，跨指令集数值也一致。两份报告摘要仍分别以 6412c69f11a1 和 902e846ae363 开头。
- 发布构建 276 项 Rust 单元及集成测试通过。另运行两项长上下文测试、两项标准扫描和新增的全位型测试。仓库里的全位型测试独立执行用时 208 秒。另核验 153 项基准测试和 37 项一致性 Python 测试、五包 Clippy、格式、wasm32 SIMD 以及 CPU 无默认特性构建。

### 453e63f 的严格 Q4_0 单请求、增量和质量

- [扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52426914916)，产物 18104114507、18103689776。校准模型 5ab343f758ea，单线程 AVX‑512 实际执行 163072 次严格面板。复算 8192 个预测位置的困惑度 61.863607，PIQA 原始、按长度归一化分别答对 174、183 题，共 256 题，质量通过。
- [严格增量](https://github.com/aiqubits/quantinfer/actions/runs/52426894019)，产物 18104584366。Xeon 8573C、glibc 2.43、模型 0d9f499a861a。重放五组测试和两版完整状态，报告与原文件相同。26、256 和 2048 输入各九个位置 logits 以及 28 层 KV 全部一致。按 26 单/双、256 单/双、2048 双线程，首字相对 2e2af4f 分别为 0.97558、0.96796、0.97682、0.95031、0.90626。解码吞吐比 0.99974～1.01584，峰值 RSS 比 1.00010～1.00016。2048 首字降幅 9.37%，未达到 15%。
- [同文件 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52426899253)，产物 18106610025。EPYC 9V45，复算 78 份报告。生成 token 一致，六组解码速度通过，全部预填充和首字超限。2048 输入、8 输出的 QuantInfer 解码吞吐最大最小比 1.341，稳定性也未通过。下表使用 llama.cpp 为分母。

| 输入 | 线程 | 输出 | 首字耗时比 | 解码吞吐比 | 整请求耗时比 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 26 | 1 | 8 | 1.282 | 1.880 | 0.786 |
| 26 | 2 | 8 | 1.297 | 1.822 | 0.760 |
| 256 | 1 | 8 | 1.584 | 1.957 | 1.298 |
| 256 | 2 | 8 | 1.592 | 1.752 | 1.249 |
| 2048 | 2 | 8 | 1.295 | 2.174 | 1.220 |
| 2048 | 2 | 128 | 1.304 | 2.282 | 0.750 |

### AMX 原生测量报告

- `benches/check_amx.sh` 保留原始记录，在当前主机上列出 CPU 型号、允许的逻辑核、单/双线程两侧中位纳秒、逐对比值中位数和 AMX 胜出次数。不把允许的核心列表当作绑核证明。原生模式要求两个线程数都完整命中。每组校验 24 个面板、九对正整数纳秒，拒绝重复行与缺失样本。计时仍为单独的诊断数据。
- `python3 benches/amx_report.py LOG --require-native` 对 041b33d、453e63f 的两份原始 QKV 日志复算与手工核对一致。三个报告单测覆盖乱序、错误配对、单侧缺失、重复、回退和非法数值。本地无 AMX，允许回退模式通过且未生成原生耗时，要求原生的模式按预期退出。

### 453e63f 的严格 AVX2、9ca309c 的在线组合与 3c96d88 的内存

- [严格 Q4_0 限定 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52426904361)，产物 18105198363。Xeon 6975P-C，glibc 2.43，模型 0d9f499a861a，复核 78 份原始报告。六组全请求都通过。该结果与同一提交的 EPYC 9V45 AVX‑512 对标来自不同主机，不能据此决定同机指令集选择。该提交常规 CI、模型一致性、校准量化取消。
- [校准 Q4_0、VNNI 与在线注意力](https://github.com/aiqubits/quantinfer/actions/runs/52422083479)，产物 18105749638。Xeon 6973P-C，glibc 2.43，模型 5ab343f758ea。复核 104 份原始报告，验证产物 18104049106 两份质量报告的摘要、提交和模型。八组全请求通过。8192 输入双线程，首字中位数为 43990.6 ms，对照为 88879.1 ms。两次对标均按每形状五对测量，以下均以各自的同机 llama.cpp 为分母。两列组合的数值不可直接互比。

| 输入 | 线程 | 输出 | 严格首字 | 严格解码吞吐 | 严格整请求 | 在线首字 | 在线解码吞吐 | 在线整请求 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 26 | 1 | 8 | 0.894 | 1.346 | 0.807 | 0.723 | 1.293 | 0.759 |
| 26 | 2 | 8 | 1.015 | 1.370 | 0.840 | 0.848 | 1.210 | 0.834 |
| 256 | 1 | 8 | 1.075 | 1.387 | 1.009 | 0.737 | 1.390 | 0.729 |
| 256 | 2 | 8 | 1.077 | 1.365 | 1.005 | 0.856 | 1.315 | 0.819 |
| 2048 | 2 | 8 | 1.023 | 2.342 | 0.990 | 0.676 | 2.263 | 0.658 |
| 2048 | 2 | 128 | 1.024 | 2.546 | 0.697 | 0.695 | 2.487 | 0.498 |
| 4096 | 2 | 8 | — | — | — | 0.598 | 2.781 | 0.582 |
| 8192 | 2 | 8 | — | — | — | 0.495 | 3.830 | 0.487 |

- [3c96d88 单线程 F32 QIF 内存](https://github.com/aiqubits/quantinfer/actions/runs/52429201980)，产物 18107410210。逐项核对源码、协议、独立参考与模型摘要。六种输入和分块各两次，12 项申请峰值均小于非权重预算，保留量符合容差，独立 logits 最大绝对误差 0.00007916。2048 输入按 32、64、128 行分块实际执行宽注意力 54656、55552、57344 行，28 层 K 和 V 的摘要跨分块、跨复用一致。最高峰值 477561056 字节，对应规划 483496960 字节。这里测量 Rust 申请的堆内存，不含模型权重，不能据此推算 RSS。

### 3c96d88 的有序指数增量和校准质量

- [严格 Q4_0 配对](https://github.com/aiqubits/quantinfer/actions/runs/52429210978)，产物 18105019514。Xeon 8573C、glibc 2.43、模型 0d9f499a861a。用 `q4_prefill.verify` 重放五组计时和状态，所得报告与产物相同。26、256、2048 输入各九个位置的完整 logits 和 28 层 KV 与 2e2af4f 一致。2048 输入双线程首字中位数下降 9.81%，距 15% 目标尚差 5.19 个百分点。下表为相对于同机 2e2af4f 的比值，五组 KV 和工作区分配均为 1.0。

| 输入 | 线程 | 首字耗时 | 解码吞吐 | 峰值 RSS |
| ---: | ---: | ---: | ---: | ---: |
| 26 | 1 | 0.986551 | 0.998256 | 1.000129 |
| 26 | 2 | 0.975773 | 1.027489 | 1.000028 |
| 256 | 1 | 0.969207 | 1.012562 | 1.000030 |
| 256 | 2 | 0.951343 | 0.984729 | 1.000095 |
| 2048 | 2 | 0.901863 | 1.008263 | 1.000040 |

- [校准标准质量](https://github.com/aiqubits/quantinfer/actions/runs/52429220296/job/162184942852)，产物 18106332482、18105223364。AVX‑512 单线程，模型 5ab343f758ea。复核测试源码、协议、参考摘要以及逐题和逐位置负对数似然。严格 Q4_0 和 VNNI 各调用 20384 次对应投影，PIQA 两者均为 23/32、归一化 22/32。1024 个位置的困惑度分别为 59.64171、60.15798，参考比值分别为 1.13925、1.14911，两者通过。两份质量记录的 AMX 调用数均为零，AMX 另验。

- [3c96d88 四路分页服务](https://github.com/aiqubits/quantinfer/actions/runs/52429206625)，产物 18106567657。连续与每页 32 token 分别运行 303.6、300.2 秒，共 292、288 请求。复核驱动、HTTP 辅助程序和独立参考摘要。在共同的 72 轮上重算分页相对连续的吞吐比 0.99746、P95 首字比 1.00069、P95 逐 token 耗时比 1.00525。断开后资源释放、RSS 和流内重载检查通过。此项只比较本项目的两种存储。
- 回看 453e63f 的两组严格 Q4_0 追踪。双线程 2048 输入、8 输出时，AVX2 与 AVX‑512 两次运行中，所有 `_proj` 算子合计占预填充算子总时间的 71.36%、73.28%，GQA 占 24.71%、21.68%。双线程 256 输入投影占 89.94%、90.18%。预填充仍应优先优化投影。

### 把有序注意力的因果尾部打包进现有分数区

- 在 3c96d88 上将有序预填充最后三行的 6、4、2 个有效分数紧凑排列，AVX2 一次指数调用同时覆盖公共前缀和 12 个尾部分数。AVX‑512 按 14+2、12+4、10+6、8 打包七行的 56 个有效分数。求最大值和累加分母仍按键顺序，恢复每个头的位置后用 NaN 标记不可见槽。没有增加堆缓冲或改变点积、值累加、指数近似和分派条件。标量回退也只计算有效分数。
- 标量逐位对照将每个通道的最大值设在最后一个可见键，遍历一个到三个查询块之间的每个长度，未来槽轮流填入 NaN、正无穷与最大有限值。保留极小值、负无穷和长尾等用例。
- Xeon 8370C，glibc 2.41，三个逻辑核依次绑核。两个实现先比对可见结果的每一位，再在相同地址交替计时。下表是第二组输入，每个长度各 121 对，先取线程 CPU 时间比中位数，再跨核取中位数。分母为改动前的同一路径。

| 可见末端 | 8 | 16 | 26 | 32 | 64 | 128 | 256 | 2048 | 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AVX2 softmax | 0.7615 | 0.8890 | 0.9322 | 0.9361 | 0.9767 | 0.9832 | 0.9935 | 0.9995 | 0.9989 |
| AVX‑512 softmax | 0.3515 | 0.5388 | 0.6797 | 0.7368 | 0.8503 | 0.9274 | 0.9652 | 0.9885 | 1.0103 |

- AVX2 的 21 个长度全部更快，AVX‑512 的 18 个长度中 17 个更快。AVX‑512 在 8192 位置两次中位比分别是 1.0552、1.0103，长上下文尚需整机复验。
- 完整 F32 GQA，两个独立编译的实现按形状取中位数后，AVX2 的 24 种形状中 12 种更快，形状间中位比 0.9969。AVX‑512 是 15/21 和 0.9878。再换输入并共用同一份点积和值累加机器码，仅切换 softmax，AVX2 是 15/24 和 0.9936，AVX‑512 是 16/21 和 0.9699。后一次从 0 开始、至多 48 行的短输入分别为 0.9827、0.8811，全部形状最慢分别为 1.0715、1.0330。
- 对波动样本另做 ABBA 与 BAAB 交替对照。AVX2 开始于 256 的 64 行回到 1.0024，AVX‑512 开始于 960 的 64 行为 1.0138。相应旧版对旧版比值为 1.0275、1.0670，环境波动足以掩盖小变化。短输入 AVX2 24 行仍为 1.0351，但四分位范围达 0.4487～3.2748。保留为诊断结果，不能认定所有形状均提升。
- 本地编译结束后在 1 号核复测，AVX2、AVX‑512 两段 steal 分别为 36.2%、39.0%。AVX2 的 24 行耗时比变为 0.9817，AVX‑512 的 (112, 32) 由 0.9824 变为 1.1331，旧版自身之比 0.9221。本地计时不作正式验收。
- 使用严格 Q4_0 校准模型 5ab343f758ea，双线程、F32 KV、128 行分块、26 和 256 输入，各生成八个 token。分别和 3c96d88 比对并跨指令集复核，生成序列、九个位置的全部 logits、28 层 KV 和分配量一致。两份报告摘要仍以 6412c69f11a1、902e846ae363 开头。
- 发布构建 276 项 Rust 测试通过。另跑两项有序指数扫描、两项 4K～32K 长上下文测试、153 项基准和 37 项一致性 Python 测试。五包 Clippy、格式、wasm32 SIMD 和 CPU 无默认特性检查通过。

### 严格 Q4_K、Q5_K 的 AVX‑512 单行投影

- 对 2916969，单、双线程且矩阵尺寸为 1024×1024、1024×2048、1024×3072、2048×1024 或 3072×1024 时，连续四个 16 列面板共享输入广播。Q4_K 用 16 项置换表读取低四位，Q5_K 另取高位。每列仍按深度顺序分别乘、加。常驻权重大小不变，单独投影与 QKV、gate/up 分组均覆盖。其他尺寸、更大线程池和 AVX2 沿用原路径。
- Xeon 8370C 发布内核，合成 107520 个面板，按 28 层的 196 个投影顺序流读，每轮比较所有输出位。先筛选两面板与四面板等方案，再换种子从源码单独抽取原版和选中版本，按 0+1、1+2、0+2 绑核，每种线程数各 31 对交替计时。下表为 93 对逐对比值的中位数。只测投影，不涵盖整模调用开销、首字或吞吐。

| 格式 | 线程 | 进程 CPU 时间比 | 墙钟时间比 | 墙钟更快 |
| --- | ---: | ---: | ---: | ---: |
| Q4_K | 1 | 0.7794 | 0.7802 | 87/93 |
| Q4_K | 2 | 0.8557 | 0.8799 | 81/93 |
| Q5_K | 1 | 0.8651 | 0.8633 | 89/93 |
| Q5_K | 2 | 0.8868 | 0.8873 | 84/93 |

- 逐位对照覆盖 0、1、3、4、8、12 个输入块及错误长度。合成 GGUF 分块生成检查两种 ISA、两种线程数、四种分块、五种格式的 logits、缓存与续写。整机对标与 128+8 跨块质量检查新增实际完成计数，顺序路径末块多行应为 5，末块一行应为 196，每步续写为 196。发布构建 283 项 Rust、154 项基准与 37 项一致性脚本测试通过，Clippy、格式、wasm32 和 CPU 无默认特性通过。真实 K 模型质量、计数和性能待验收。
- 严格 Q4_0 另测固定深度展开及显式寄存器排布，五种形状的八行中位耗时比分别为 1.0183、0.9988 和 1.0672、1.0617。按 16 块分段以暂存累加值的方案合成中位比 0.9824，但用校准 GGUF 5ab343f758ea 隔四层取七层共 49 个真实权重、128 行合成输入、三种绑核和每种七对复测，2058 对结果逐位相同，单线程五种形状中位比为 1.015～1.025，双线程为 1.038～1.063。上述方案均未启用。

### 3c96d88 与 2916969 的实机复核

- [3c96d88 原生 AMX](https://github.com/aiqubits/quantinfer/actions/runs/52429220296/job/162188216589)，Xeon Platinum 8573C，匹配校准 GGUF 5ab343f758ea 及两侧质量报告哈希。128 行 QKV 计 24 个面板，原生相对同机 VNNI 单、双线程九对中位比 0.9100、0.9137，分别快 9、8 对。顺序注意力，六组同文件请求通过。按 26 单双线程、256 单双线程、2048 双线程生成 8 及 128 排列，首字比 0.632、0.737、0.667、0.768、0.791、0.787，解码吞吐比 1.684、1.562、1.680、1.612、2.248、2.470。逐项复算 78 份记录，42 次本端执行含诊断，三个长度各 14 次，预填充 AMX 面板分别为 0、3136、25088。26 输入和所有解码均走 VNNI。
- [2916969 内存](https://github.com/aiqubits/quantinfer/actions/runs/52431620022) 的 12 次记录均在预算内，两种长度的 28 层 KV 各自一致，最大独立 logit 误差 8.49×10⁻⁵。[F16 KV](https://github.com/aiqubits/quantinfer/actions/runs/52431625117) 四例质量与分块一致，复算九份运行记录，首字比 1.096，解码吞吐比 1.083，峰值 RSS 比 0.910。
- [2916969 同机增量首轮](https://github.com/aiqubits/quantinfer/actions/runs/52431615067/attempts/1) 的 26、256 单双线程通过，2048 双线程候选解码耗时及吞吐离散比均为 1.3334，超过 1.25，不能判定达到 15% 首字目标。3c96d88 的 [严格 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52429215602) 缺少 avx512f，在预检阶段退出。

### 有序 F32 KV 的短输入 AVX‑512 分派

- 在 34f26e6 上，16 行以上且可见位置总数不足 128 时，将完整八行组交给 AVX‑512，余下的完整四行组复用同一块栈空间执行 AVX2，最后 0～3 行仍逐行处理。仅用于 16/8/128 头型。通过第 32 个位置只用 8 KiB 分数，其后上限为 32 KiB，均不保留堆分数。更长前缀、紧凑 KV、在线注意力和 AVX2 分派不变。
- 在 8370C 上先对 27 种组合逐位核对，24 行起始于 0 时，四个分数区的 AVX‑512 相对 AVX2 耗时比为 0.611。再用 CPU 后端实际入口比较完整后缀，含单行尾，22 种形状均逐位相同，核实每种宽度的实际行数与分数容量。另加入可复现的 `gqa_short_width_probe`，相同 KV、单线程，绑定 0、1、2 各 31 对，12 种形状均更快。下表先取逐对墙钟耗时比的中位数，再取三个绑核结果的中位数。

| 起点 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 7 | 17 | 64 | 111 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 查询行数 | 16 | 24 | 26 | 28 | 31 | 32 | 64 | 127 | 25 | 23 | 63 | 16 |
| AVX‑512 / AVX2 | 0.6644 | 0.6000 | 0.6928 | 0.7376 | 0.8105 | 0.5950 | 0.7169 | 0.7470 | 0.6616 | 0.7264 | 0.7523 | 0.5938 |

- 校准 GGUF 5ab343f758ea、两线程、F32 KV、128 行分块，26 和 256 输入分别命中 648、6912 个宽查询行。对照 2916969 及限定 AVX2 的输出，生成序列、九个位置的全词表 logits、所有 28 层 KV、工作区和缓存分配量均相同。两种 ISA 的报告摘要分别为 902e846ae363 和 6412c69f11a1。历史固定基线仍须命中旧的窄分派，26 输入的当前严格 GGUF 则须命中 27 层各 24 个宽查询行。
- 发布构建 284 项 Rust 测试、154 项基准脚本测试、37 项一致性脚本测试通过。另跑短输入配对及 4K～32K 有序和在线 GQA，后者最大绝对误差为 1.12×10⁻⁶。五包 Clippy、质量与内存测试 Clippy、格式、wasm32 和 CPU 无默认特性通过。整模首字、内存和服务仍需按本版复验。
- 筛除的方案包括将 AVX2 严格 Q4_0 的 32 行输入转置（五种形状最少慢 20%）、减小深度分块、改变解码指令。AVX‑512 长上下文 GQA 将分数除法推迟到值计算或复用转置区暂存部分和，在单独重编对照中未见稳定提升。AVX2 Q5_K 使用成对面板和预取后单、双线程分别慢 3.6%、5.7%，AVX‑512 Q6_K 四面板各慢约 17%，均保留原路径。

### 2916969 的增量、分页与 34f26e6 的同文件对标

- [2916969 同机增量复测](https://github.com/aiqubits/quantinfer/actions/runs/52431615067/attempts/2)，产物 18107632528，EPYC 9V74，glibc 2.43。相对 2e2af4f，复算报告与原件一致，26 单双、256 单双、2048 双线程首字比分别为 0.9774、0.9623、0.9679、0.9533、0.9114。解码吞吐比为 1.007～1.020，峰值 RSS 比不超过 1.00013，缓存和工作区分配量相同。九个位置和 28 层状态通过，2048 首字只降低 8.86%，未通过 15% 目标。
- [Q8_0 KV](https://github.com/aiqubits/quantinfer/actions/runs/52431629661) 四例分块与质量、九份运行和 EOS 通过，首字、解码吞吐、峰值 RSS 比为 1.068、1.291、0.839。[内部四路服务](https://github.com/aiqubits/quantinfer/actions/runs/52431644279) 连续及每页 32 token 均完成 85 轮、340 请求，全部预留归还，分页相对连续的吞吐、p95 首字、p95 逐 token 延迟比为 0.997、0.998、1.008。
- [3c96d88 工作负载矩阵](https://github.com/aiqubits/quantinfer/actions/runs/52429197658) 七个分组产物重新执行 `aggregate` 与 18108633573 一致。15 份模型、19 项用例中 18 项通过，`q4_0-single-none-26-t2` 的参考端预填充及首字离散比为 1.6097、1.6096，整体验收失败。
- 下列同 GGUF 的 llama.cpp 配对均按当版脚本复算 78 份 JSON。每格依次为首字耗时比和解码吞吐比。Q5_K 六组解码通过，42 次本端运行含六次追踪均为五次 64 列末层投影，解码每步 196 次，六组首字仍超限。

| 提交、指令集与主机 | 26 单 | 26 双 | 256 单 | 256 双 | 2048 双 8 输出 | 2048 双 128 输出 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [2916969 Q4_0 AVX2 8573C](https://github.com/aiqubits/quantinfer/actions/runs/52431638862) | 0.997 / 1.455 | 1.081 / 1.365 | 1.138 / 1.432 | 1.160 / 1.451 | 1.084 / 2.075 | 1.082 / 2.292 |
| [34f26e6 Q4_0 AVX‑512 9V74](https://github.com/aiqubits/quantinfer/actions/runs/52434013155) | 1.187 / 1.542 | 1.217 / 1.648 | 1.441 / 1.582 | 1.428 / 1.588 | 1.244 / 1.781 | 1.240 / 1.964 |
| [34f26e6 Q5_K AVX‑512 6975P-C](https://github.com/aiqubits/quantinfer/actions/runs/52433994933) | 1.500 / 1.002 | 1.835 / 0.979 | 1.927 / 1.091 | 1.989 / 1.024 | 1.492 / 1.863 | 1.493 / 1.976 |

- 34f26e6 的严格 Q4_0 双线程 26、256、2048 输入追踪中，投影占预填充算子耗时的 89.19%、90.56%、70.40%，GQA 分别为 1.58%、4.77%、25.75%。短输入注意力收益不能外推到整机，更不能外推到 2048 首字。

### 严格 K 系列双线程短输入分列

- 在 d6b17fb 上改进常驻 Q4_K、Q5_K、Q6_K 投影。按行对半切分时，8～15 行输入至少有一个线程用不上八行内核。改成两个线程各算一半输出列，保留原有逐元素算术顺序。仅对 1024×1024、1024×2048、1024×3072 及其转置启用，限 8～15、17～23、25～32 行。16、24 行的 AVX‑512 重测仍有形状慢 1.6%、2.3%，保留按行切分。额外空间限于右半输出，最大 192 KiB，预留失败回退。
- Xeon 8370C 对两种指令集、三种格式、五种形状和 8～32 各行数测两线程合成投影，包含输出分配和拼接。每组用三个 CPU 亲和组合，各交替七对。AVX‑512 在 16、20、24、26、30 行，AVX2 在 16、19、24、26、29、31、32 行另加每组合 23 对。合计 28170 对逐位一致。启用的 345 种组合中，AVX‑512 全部墙钟中位数较低，AVX2 有 342 种较低，最慢比值 1.0174。两种指令集各 345 种的进程 CPU 时间中位数全部下降。
- 下表为分列与分行墙钟耗时之比，先按配对取中位数，再对五种矩阵形状取中位数。该结果限于投影，整机首字与解码单独验收。

| 指令集与行数 | Q4_K | Q5_K | Q6_K |
| --- | ---: | ---: | ---: |
| AVX‑512 8 | 0.3085 | 0.2927 | 0.2750 |
| AVX‑512 13 | 0.4233 | 0.4072 | 0.3900 |
| AVX‑512 26 | 0.9172 | 0.8862 | 0.9241 |
| AVX2 8 | 0.2820 | 0.2848 | 0.7989 |
| AVX2 13 | 0.4321 | 0.4400 | 0.8254 |
| AVX2 26 | 0.9038 | 0.8908 | 0.9040 |

- 调用线程记录成功分列的投影，左右两半的行覆盖必须一致且只计一次。用非零单层 GGUF 测两种指令集、单/双线程、跨块 logits、续写及 K/V。公开质量探针检查 128+8 输入的完整 196 次与裁剪后 191 次，解码零次。285 项发布版 Rust 测试、154 项基准和 37 项一致性脚本测试通过，Clippy、无 SIMD 及 wasm32 检查通过。

### 2916969、34f26e6 和 d6b17fb 的实机复核

- [2916969 工作负载矩阵](https://github.com/aiqubits/quantinfer/actions/runs/52431648910) 复算七个分片，与汇总产物 18110107300 一致，19/19 通过。[校准严格 Q4_0 扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52431634459) 产物 18109846388、18109166315，AVX‑512 单线程，5ab343f758ea。逐项重算 8192 token 的困惑度为 61.86361，参考比 1.12708，256 题命中 174，按长度归一后命中 183，163072 次严格面板。通过。
- [34f26e6 校准 Q5_K 扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52434004079) 产物 18108898872、18108107579，AVX‑512 单线程，dc4ae115067d。严格与整数路径分别复算 8192 token 困惑度 55.32953、55.46332，256 题原始命中 174、177，归一后 182、185。两者均通过。
- [d6b17fb 增量配对](https://github.com/aiqubits/quantinfer/actions/runs/52437022852) 产物 18109434563，EPYC 9V74，glibc 2.43。26、256、2048 输入各九份 logits 与 28 层 KV 一致。相对 2e2af4f，双线程 2048 首字比 0.91106，解码速率比 1.00983，峰值 RSS 比 1.00006。复算报告与原件一致，首字未达到 0.85。[严格 Q4_0 同文件 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52437018831) 两次均因主机缺少 AVX‑512F 停在预检，无计时结论。
- [d6b17fb 内存审计](https://github.com/aiqubits/quantinfer/actions/runs/52437027346) 产物 18110226067，12 份记录均在计划内，28 层 KV 跨分块一致，独立 logits 最大绝对误差 7.92×10⁻⁵。[F16 KV](https://github.com/aiqubits/quantinfer/actions/runs/52437031389) 产物 18109168507，EPYC 9V45，四项质量和九对性能通过，峰值 RSS 比 0.9102，首字比 1.2191，解码速率比 1.1139。[连续 KV 服务](https://github.com/aiqubits/quantinfer/actions/runs/52437040310) 产物 18109793061，四并发 301.77 秒，216 次请求、54 次断连，预留全部释放，RSS 和热重载通过。服务稳定性与同文件 HTTP 首字门槛分开验收。

### 严格 Q4_0 的短输入双线程分工

- 在 aeeec03 上，仅调整 Qwen3 五种矩阵的两个工作线程。Q/K/V 使用 Q 与 K+V 两组，Gate/Up、末层 K/V 使用两个等宽权重。在这些组内保留整块输入，不再按行二次分工。单矩阵 O 与 Down 平分 1024 个输出列，临时空间最多 64 KiB，预留失败仍可按行计算。AVX2 8～16、24～32 行及 AVX‑512 5～15 行启用。整数激活、单线程、其他形状和完整 128 行块保持原调度。
- 用校准 GGUF 5ab343f758ea 取第 0、12、24 层实际权重，输入为合成 F32。8370C 上三个双核亲和组合，各形状每层每组合交替九对。每次都比较所有输出位，包含分配、调度和拼接。AVX2 共 7290 对，90 组墙钟耗时比的中位数为 0.9416，最大 0.9937。AVX‑512 共 4455 对，55 组中位数为 0.9037，最大 0.9912。下表为每组 81 对的墙钟耗时比中位数。

| 指令集与行数 | Q/K/V | Gate/Up | 末层 K/V | O | Down |
| --- | ---: | ---: | ---: | ---: | ---: |
| AVX2 8 | 0.9245 | 0.9245 | 0.9452 | 0.8975 | 0.9115 |
| AVX2 13 | 0.8568 | 0.8369 | 0.8121 | 0.8038 | 0.7990 |
| AVX2 26 | 0.9499 | 0.9565 | 0.9541 | 0.9871 | 0.9543 |
| AVX‑512 5 | 0.8996 | 0.8681 | 0.9037 | 0.7473 | 0.7715 |
| AVX‑512 8 | 0.9476 | 0.9138 | 0.9239 | 0.9912 | 0.9239 |
| AVX‑512 13 | 0.9055 | 0.8925 | 0.8881 | 0.8701 | 0.8574 |

- 用同一真实模型、双线程和 128 行分块检查 5、8、12、15、16、26、32、141 token。与 aeeec03 逐位比对并跨指令集核对，生成八个 token、九个位置的全词表 logits、28 层 KV 及分配量相同。两种指令集各自前后报告摘要前缀为 7fa1ea24f32f41ea48、fe1dcc3b39eb2c6c6e。符合条件时 137 个投影按权重分工、54 个按列分工，单 token 解码均为零。公开质量探针还校验未裁剪时分别为 140 和 56。286 项 Rust 测试、155 项基准脚本和 37 项一致性脚本测试通过，Clippy、无 SIMD 和 wasm32 检查通过。
- 另一方案在 128 行 AVX‑512 投影内分 16～512 列复用权重。两个真实层、五种形状、单线程与双线程、三种亲和组合，4536 次比较未发现稳定收益，保留原长输入路径。本次短块收益不能代替 2048 首字验收。

### 34f26e6 与 d6b17fb 的新增云端结果

- [34f26e6 工作负载矩阵](https://github.com/aiqubits/quantinfer/actions/runs/52434008880) 复算七个分片与 18109043861 汇总一致，19/19 通过。[校准 Q4_K 扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52433999561) 产物 18108889207、18108476921，AVX2 单线程，a8faa882049d。严格与整数路径分别重算 8192 token 困惑度 58.22261、58.34757，原始命中均为 175/256，归一后 181、182。均通过。
- [d6b17fb 严格 Q4_0 扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52437044792) 产物 18110586561、18110077235，AVX‑512 单线程，严格面板 163072 次，复算困惑度 61.86361，256 题原始和归一后分别命中 174、183，跨块证据通过。[Q8_0 KV](https://github.com/aiqubits/quantinfer/actions/runs/52437035710) 产物 18110392030，EPYC 9V74，四项质量与九对性能通过，峰值 RSS、首字和解码速率比分别为 0.8386、1.0092、1.1562。

### 多 NUMA 内存带宽证据去重

- 在 6577ef2 的合成回放中，一个 Linux PMU 的读写事件各记 100 万次 CAS，区间 1 秒，正确读写带宽各为 0.064 GB/s。把同一个 PMU 类型换一个通道名称再列一次，原有回放会错误输出各 0.128 GB/s。把写事件改成读事件的配置也能通过。
- 采集前和回放时共同检查每个物理插槽的 PMU 类型、通道、代表 CPU 和读写事件编码。同类型的通道别名、相同的读写编码和错误的计数器元数据都会被拒绝。配对回放核对所有插槽的通道清单和整插槽计量范围，保留不同插槽的独立代表 CPU。
- 原始样本仍为 0.064 GB/s，两个错误样本均已拒绝。39 项一致性脚本测试通过。当前允许 CPU 0～2、内存节点 0，未提供 IMC 计数器。以上为合成数据验证，多 NUMA 实际吞吐、P95 延迟、亲和性、页分布和 DRAM 带宽仍待专机验收。

### AVX‑512 的有序指数输入检查

- 6577ef2 的宽指数先转成 F64 再做上下界比较。现在直接清除 F32 符号位，按无符号整数和 80 的位表示比较。分类和转成双精度不再互相依赖。±80 均包括在内，无穷和所有 NaN 都走原有标量回退，七次多项式、舍入中点保护及 MXCSR、glibc 限制不变。
- Xeon 8370C、glibc 2.41，逐通道轮换边界及特殊值。发布版 `all_f32_exp_patterns` 对 AVX2 与 AVX‑512 各自比较全部 2³² 种 F32 输入和本机 expf 的结果位，190.81 秒通过。真实校准 Q4_0、两线程、AVX‑512，5、8、12、15、16、26、32、141 token 的输出、九个位置全部 logits 和 28 层 KV 与 6577ef2 的完整报告逐字节相同，摘要前缀 fe1dcc3b39eb2c6c6e。
- 合成输入绑核 0、1、2，按配对 CPU 时间取中位数。完整有序 softmax 长度为 8～8192 的 18 组，每核每组 99 对，耗时比为 0.9067～0.9419。SwiGLU 的 1、26、128 行各核 81 对，耗时比 0.9091、0.8843、0.8714。完整 F32 GQA 在 13 种形状上交替执行，每核 13 或 33 组，先比对所有输出位。末位置 2048 的 64 行和 128 行耗时比分别为 0.9706 和 0.9785。上述结果不等于整模型首字降幅。
- 单独运行 4K、8K、16K、32K 的有序和在线注意力回归，均通过。在线结果最大绝对误差为 1.12×10⁻⁶。发布版测试 287 项、基准测试 155 项和一致性测试 39 项通过，Clippy、无 SIMD 和 wasm32 检查通过。

### 严格 K 面板的同文件复算

每组使用同一 GGUF 对照 llama.cpp，按 26 单/双线程、256 单/双线程、2048 双线程生成 8/128 的顺序列出首字耗时比和解码速率比。每次回放 78 份原始记录，生成 token 一致。三个任务的解码通过，只有 aeeec03 的 Q5_K 两组 26 输入通过完整请求。

| 版本与机器 | 26×1 | 26×2 | 256×1 | 256×2 | 2048×2 / 8 | 2048×2 / 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [34f26e6 Q4_K AVX‑512 6975P-C](https://github.com/aiqubits/quantinfer/actions/runs/52433990581) | 1.736 / 1.191 | 2.044 / 1.127 | 2.118 / 1.263 | 2.207 / 1.147 | 1.576 / 2.070 | 1.568 / 2.199 |
| [aeeec03 Q4_K AVX‑512 9V74](https://github.com/aiqubits/quantinfer/actions/runs/52438692816) | 1.721 / 0.955 | 1.663 / 1.142 | 2.057 / 1.070 | 2.051 / 1.177 | 1.648 / 1.618 | 1.653 / 1.630 |
| [aeeec03 Q5_K AVX‑512 9V45](https://github.com/aiqubits/quantinfer/actions/runs/52438701440) | 1.006 / 0.986 | 1.002 / 1.275 | 1.655 / 1.127 | 1.715 / 1.287 | 1.341 / 1.846 | 1.313 / 1.954 |

### 双线程分列投影在输出内交错

严格 Q4_0、严格 Q4_K/Q5_K/Q6_K、F32 面板及浮点分列投影把左右两半直接写进同一个结果。合并后按半行置换的逆序逐环移动，最多保存一条 2048 元素的半行和一个 64 位访问掩码。超出 1～32 行、偶数宽 2～4096 的输入退回原有分行路径。两端半行不动，两个工作线程结束后才重新排列。内核运算和分列条件保持原样。

* 224 种形状逐位核对，覆盖负零、NaN 载荷和无穷，另查非法尺寸和两侧计数冲突。相对 4f04114，32 行时不再额外申请 64 KiB（Q4_0，1024 列）、192 KiB（K，3072 列）或 256 KiB（浮点，4096 列）右半输出，改用至多 8 KiB 栈空间。
* 独立进程测试 `cargo test --release -p quantinfer --features cpu-simd --test cpu_projection_memory -- --nocapture` 在 Xeon 8370C 实测 AVX2 双线程 24 次。预热后统计调用者和两个工作线程申请的 Rust 堆字节。Q4_0 的 32×2048→1024 输出 131072，峰值上界 393216，包含两份各 128 KiB 的输入重排。Q4_K 的 32×1024→3072 输出 393216、峰值 393248，F32 的 32×1024→4096 输出 524288、峰值 524320。堆字节不能换算为 RSS 降幅。
* 仅计分配、复制两半和合并的线程 CPU 时间，5～32 行 × 512/1024/2048/3072/4096 列 × 3 核分别交替 41 对，共 17220 对逐位一致。140 组中 139 组中位数下降，各组比值中位数 0.768。8×512 为 1.039，当前没有该分列调用。32 行后四种宽度为 0.855、0.821、0.635、0.707。整机计时另验。
* 真实 5ab343f758ea 权重，AVX2 和 AVX‑512 双线程各 8 个长度，逐项核对 8 个生成 token、9 轮全词表 logits、28 层 KV 和分配记录，与原实现完全一致。289 项 Rust 测试、155 项基准脚本测试和 39 项一致性脚本测试通过，另查 Clippy、无 SIMD 和 wasm32 SIMD 包编译。

### aeeec03 严格 K 系列与 6577ef2 严格 Q4_0 的其余对照

按前表相同顺序复算每个任务 78 份原始记录，生成 token 均一致。aeeec03 的两种指令集、三种 K 格式共 36 组中，32 组解码通过，5 组完整请求通过。6577ef2 在 9V74 上六组首字仍超限，26 单线程解码也未达标。

| 版本与机器 | 26×1 | 26×2 | 256×1 | 256×2 | 2048×2 / 8 | 2048×2 / 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [aeeec03 Q4_K AVX2 7763](https://github.com/aiqubits/quantinfer/actions/runs/52438697235) | 1.093 / 0.719 | 1.125 / 0.774 | 1.207 / 0.826 | 1.249 / 0.866 | 1.132 / 1.472 | 1.169 / 1.508 |
| [aeeec03 Q5_K AVX2 8573C](https://github.com/aiqubits/quantinfer/actions/runs/52438705713) | 1.133 / 1.086 | 1.169 / 1.021 | 1.497 / 1.113 | 1.560 / 1.080 | 1.329 / 1.786 | 1.329 / 1.889 |
| [aeeec03 Q6_K AVX‑512 8573C](https://github.com/aiqubits/quantinfer/actions/runs/52438709900) | 1.095 / 1.292 | 1.149 / 1.190 | 1.795 / 1.312 | 1.822 / 1.261 | 1.425 / 1.963 | 1.432 / 2.066 |
| [aeeec03 Q6_K AVX2 6975P-C](https://github.com/aiqubits/quantinfer/actions/runs/52438713951) | 0.977 / 1.233 | 1.049 / 1.230 | 1.438 / 1.289 | 1.485 / 1.243 | 1.283 / 2.175 | 1.294 / 2.305 |
| [6577ef2 Q4_0 AVX2 9V74](https://github.com/aiqubits/quantinfer/actions/runs/52440143316) | 1.309 / 0.939 | 1.290 / 1.130 | 1.490 / 1.058 | 1.499 / 1.172 | 1.312 / 1.619 | 1.316 / 1.708 |

在本机 196 次投影的 AVX2 Q4_K 探针中，预取参数、首 32 字节或全部 128 字节，单线程 CPU 时间比分别为 1.162、1.192、1.173，双线程为 1.089、1.113、1.115。查表转半精度、字节扩展、构造浮点尾数三种解包的单线程时间比为 1.310、1.093、1.157，双线程为 1.270、1.089、1.139。128 行严格 K 分列只有 15 组中的 5 组变快，最慢比值 1.227。AVX2 指数范围改用整数检查的六种方案也多耗时 2.2%～12.6%。均未采用。

### 6577ef2 和 4f04114 的整机配对与质量复核

两次独立的 Xeon 8573C、glibc 2.43 作业各自对比 2e2af4f。重放原始记录，26、256、2048 输入各 9 轮全词表 logits 和 28 层 KV 一致。下表为 2048 双线程的候选与基准比值，工作区与 KV 分配比均为 1。26、256 单双线程四组首字比均低于 0.98。两次均未达到 0.85 的增量要求，不能跨作业相减推断内核收益。

| 实现 | 首字耗时 | 解码速率 | 峰值 RSS |
| --- | ---: | ---: | ---: |
| [6577ef2](https://github.com/aiqubits/quantinfer/actions/runs/52440151234) | 0.898302 | 1.013907 | 1.000123 |
| [4f04114](https://github.com/aiqubits/quantinfer/actions/runs/52441716819) | 0.890193 | 1.004253 | 1.000161 |

* [6577ef2 扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52440163279) 的严格 GGML Q4_0 路径逐 token 重算 8192 项困惑度及 256 道 PIQA。困惑度比 1.127081，原始和归一化各答对 174、183 道，单线程 AVX‑512 通过。[负载矩阵](https://github.com/aiqubits/quantinfer/actions/runs/52440167394) 未通过，无压缩包 26 双线程的基准预填充和首字波动比分别为 1.3051、1.3050。
* [6577ef2](https://github.com/aiqubits/quantinfer/actions/runs/52440155472) 和 [4f04114](https://github.com/aiqubits/quantinfer/actions/runs/52441721600) 的 F32 单线程 AVX‑512 内存专项各 12 条记录均在计划内，最大 logits 绝对误差分别为 8.49e-5、7.92e-5。
* [6577ef2](https://github.com/aiqubits/quantinfer/actions/runs/52440159313) 和 [4f04114](https://github.com/aiqubits/quantinfer/actions/runs/52441735143) 的四并发稠密服务分别运行 303.67、300.06 秒，处理 284、528 次请求，含 71、132 次断连，最终 RSS 699104、674076 KiB。预留全部释放，重载和 RSS 检查通过。HTTP 首字性能仍需单独验收。

### 前序工作负载、任务与 KV 的原始报告复算

* [d6b17fb 负载矩阵](https://github.com/aiqubits/quantinfer/actions/runs/52437049164) 的四个分片、三个 K 数值包和汇总文件重新聚合，与归档一致。相对 3c591e6，15 种产物、19 组负载全部通过。这里对比的是历史 QuantInfer，不代表达到了同文件 llama.cpp 的目标。
* [aeeec03 标准配对](https://github.com/aiqubits/quantinfer/actions/runs/52438718395) 逐项复核提交、参考、测试和协议哈希，同一权重的严格与整数路径各走单线程 AVX‑512。每份 1024 个预测位置和 32 道 PIQA 原始负对数似然重算通过。按 Q4_K、Q5_K、Q6_K、Q8_0 排列，困惑度比分别为 1.196375/1.197357、1.118381/1.118328、1.004198/1.017649、0.996948/0.993234。两侧原始和按 token 归一化答对数分别同为 24/23、23/22、22/22、22/22。此轮只覆盖标准集。
* [4f04114 扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52441740090) 的严格 Q4_0 单线程 AVX‑512 复算 8192 个预测位置、256 道 PIQA，困惑度 61.863607，比值 1.127081，原始和归一化答对 174、183 道。与 6577ef2 相同。
* 4f04114 两次 KV 验收均未通过稳定性要求。复核两个协议和三对原始样本，各四个质量案例和英文 EOS 均通过。[F16](https://github.com/aiqubits/quantinfer/actions/runs/52441726241) 在 EPYC 7763 上相对 F32 的首字、解码速率、峰值 RSS 比为 1.095399、1.075595、0.910237。F16 预填充为 78.51、101.92、80.32 秒，预填充和首字波动比均为 1.298。[Q8_0](https://github.com/aiqubits/quantinfer/actions/runs/52441730675) 在 Xeon 8370C 上对应三项比值为 1.067842、1.215742、0.838604，解码耗时和速率波动比均为 1.449。保留全部样本，波动上限仍为 1.25。
* [b2be0a0 内存专项](https://github.com/aiqubits/quantinfer/actions/runs/52443366271) 核对 AVX‑512 单线程 F32 的全部 12 条记录。峰值均在计划内，最大 477561056 字节，最大 logits 绝对误差 8.49e-5，重复运行和跨分块的 28 层 KV 一致。双线程分列堆分配另由独立测试覆盖。

### 有序 GQA 的分块 softmax

对照 b2be0a0，在 AVX2 和 AVX‑512 使用四组独立的最大值比较，各列继续忽略 NaN。相等的正负零对指数结果相同。每 16 个共同可见的键就地减去峰值、计算指数并累加分母，剩余部分和因果三角区合并计算。分母按原键顺序逐项累加，保留逐项除法，未增设分数缓冲。指数多项式和标量回退条件不变。

* 两个向量宽度分别对照标量，覆盖完整块后的每个尾长、跨块同值正负零、极端负数与非有限遮罩。真实 Q4_0（5ab343f758ea）双线程，AVX2 和 AVX‑512 各测 5、8、12、15、16、26、32、141 个输入，8 个生成 token、9 轮全词表 logits、28 层 KV 和分配记录均与 b2be0a0 逐位相同。
* Xeon 8370C 上从两版源码抽取归一化函数，复制同一输入并交替按 ABBA、BAAB 顺序计线程 CPU 时间。每个宽度测 18 种长度，每核 65 组、3 核各重复 3 次，共 21060 组。2048 个位置的中位耗时比为 AVX2 0.8921、AVX‑512 0.9138。26 个位置为 0.9935、0.9601。AVX2 的 8～23 个位置五组比值 1.0060～1.0286，AVX‑512 的 16384 个位置为 1.0096。保留短输入检查，不能据内核结果推算首字达标。
* 本轮通过 289 项 Rust 回归、2 项手动 4096～32768 注意力测试、155 项基准脚本测试和 39 项一致性脚本测试。Clippy、无 SIMD CPU 和 wasm32 编译检查通过。
* [b2be0a0 四并发服务](https://github.com/aiqubits/quantinfer/actions/runs/52443371750) 回放 71 轮 301.42 秒，284 次请求、71 次断连，最终 RSS 673484 KiB，预留清空，跨重载 512 token 输出一致。

### Q4_0 输入重排与注意力分组的未采用方案

AVX2 严格 Q4_0 用同一份输入重排区处理左右输出时，每段计算后必须等两个线程完成。读取校准权重第 0、12、24 层的 O 和 down，测 8、13、16、24、26、32 行，三组绑核分别做 11 轮。每种方案 1188 对逐位一致。每段 32、16、8 个量化块的共享方案，投影墙钟耗时比分别为 1.233、1.297、1.315。独立重排的 16、8 块版本墙钟中位比分别为 0.991 和 1.020，不同深度和行数的表现不一致。保留原有独立缓冲。

把 AVX‑512 的查询广播从两组八行改为四组六键，完整 F32 注意力的九种起点与行数组合各做 126 或 246 组，候选和原版输出逐位相同。仅分块 softmax 相对 b2be0a0 的线程 CPU 中位耗时比为 0.979～1.028，同时更换查询广播为 0.964～1.043。云主机波动明显，未确认整体收益，保留原有双组广播。

### 分页服务先检查完整记录，再比较共同轮次

* 使用 [3c96d88 服务报告](https://github.com/aiqubits/quantinfer/actions/runs/52429206625) 的副本复现。稠密 73 轮、分页 72 轮。原先先取前 72 轮，删除稠密最后一轮或其流记录、在最后一轮写入 NaN 时间或在线注意力计数、改错请求数、页长、轮号或预留状态都仍会通过。
* 现在对两侧完整运行分别核对轮数、每轮完成与拒绝计数、断连、请求顺序、服务计时窗口、首字和其后七个 token 的时间、分页与在线注意力计数。检查五轮预热和最后五轮 RSS 中位数及原有 10% 加 32 MiB 上限。全部通过后只用共同前缀比较吞吐和 P95，原有性能阈值不变。每次实时采集包括独立稠密和多节点副本都执行检查，记录共享驱动摘要。
* 原报告重新计算的分页/稠密吞吐、首字 P95、后续 token P95 比值分别为 0.997462、1.000688、1.005246，与存档一致。上述八份异常副本均被拒绝。b2be0a0 的 71 轮稠密报告也通过新检查。41 项一致性和 155 项基准脚本测试通过。

### b2be0a0 同文件单请求复算

每个任务重放 78 份原始记录。以下依次为 26 单/双线程、256 单/双线程、2048 双线程生成 8/128 的首字耗时比与解码速率比。所有生成 token 均与 llama.cpp 一致。

| 机器与格式 | 26×1 | 26×2 | 256×1 | 256×2 | 2048×2 / 8 | 2048×2 / 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Q4_0 AVX2 6975P-C](https://github.com/aiqubits/quantinfer/actions/runs/52443345530) | 0.888 / 1.366 | 0.952 / 1.357 | 1.058 / 1.416 | 1.081 / 1.372 | 1.013 / 2.367 | 1.015 / 2.539 |
| [Q5_K AVX‑512 9V74](https://github.com/aiqubits/quantinfer/actions/runs/52443352885) | 2.483 / 0.822 | 2.269 / 1.010 | 3.333 / 0.924 | 3.207 / 1.050 | 2.216 / 1.384 | 2.220 / 1.424 |

严格 Q4_0 在该主机六组完整请求通过。严格 Q5_K 在该主机六组首字超限，两组单线程解码不足。不同主机或指令集的结果不能合并。

### 严格 Q5_K 的 AVX‑512F 四面板解码

* [b2be0a0 的 EPYC 9V74 逐算子记录](https://github.com/aiqubits/quantinfer/actions/runs/52443352885) 中，双线程 26、256、2048 输入生成 8 个 token，投影分别占解码算子计时的 73.64%、62.90%、41.70%，占预填充的 93.46%、94.44%、77.73%。只优化单行内核不能解决长输入的首字差距。
* 对照 abe32ac，仍对每次激活广播计算四组 16 列。将高位平面的第 g 位旋转到每个 32 位索引的第 4 位，用三元逻辑替换该位。查两组 16 项表时只读取低 5 位。系数仍为 0～31 的精确 F32，解量化、激活乘法、按深度加法的顺序都不变。未要求 AVX‑512BW 或 AVX‑512VL，保留原布局及回退路径。
* 使用单个非零输入和单位比例，遍历高低两个字节的全部 65536 种组合及 8 个位位置，核对 524288 个输出位型。另以原有单面板内核覆盖 0、1、3、4、8、12 个输入块和不同倍率。
* Xeon 8370C，合成 Qwen3 各层尺寸的 196 个投影，使用 107520 个独立面板。五种解包初筛后，将两版实际四面板实现及另一个候选放进同一进程轮换，三组绑核每组各 21 轮。单、双线程各 63 组均逐位一致，选定版本进程 CPU 时间比为 0.9103、0.8900，墙钟比为 0.9094、0.9130。先把低字节扩成 32 位再移位的候选墙钟比为 0.9376、0.9239。本轮 290 项 Rust 测试、155 项基准脚本测试、41 项一致性脚本测试及 Clippy、无 SIMD 和 wasm32 编译检查通过。整机和 EPYC 另验。

### 5fa8a21 长输入增量与 KV 专项

* [严格配对](https://github.com/aiqubits/quantinfer/actions/runs/52445497014) 在 Xeon 6975P-C、glibc 2.43 上以 2e2af4f 为基准。双线程 2048 的三次首字为 14.147、14.154、14.180 秒和 12.559、12.590、12.565 秒，中位比 0.887711，改善 11.23%，仍未达到 15%。解码速率比 1.012453，峰值 RSS 比 1.000197。26、256 各单/双线程首字比为 0.981346、0.971326、0.954899、0.954637。五组工作区和 KV 分配比均为 1，三个长度各 9 次全词表 logits 和 28 层 KV 均一致。
* [内存计划](https://github.com/aiqubits/quantinfer/actions/runs/52445520201) 的 F32 AVX‑512 单线程 12 条记录全部在预算内，最大峰值 477561056 字节，最大 logits 绝对误差 7.92e-5。[F16 KV](https://github.com/aiqubits/quantinfer/actions/runs/52445501894) 在 EPYC 9V45 上四组质量、EOS 和三对计时通过，相对 F32 首字比 1.228445，解码速率比 1.133278，峰值 RSS 比 0.910238。F16 节省了容量，首字有代价。
* b2be0a0 在 Xeon 8573C 的 [Q4_K AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52443348980) 和 [Q6_K AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52443356413) 分别复算 78 份同文件原始记录。六组解码均通过，生成 token 一致。按 26 单双线程、256 单双线程、2048 双线程生成 8 和 128 的顺序，Q4_K 首字比为 1.335、1.380、1.538、1.596、1.336、1.345。Q6_K 为 1.043、1.084、1.493、1.552、1.322、1.324，只有前两组完整请求通过。
* [b2be0a0 公开扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52443376384) 复核参考和逐 token 分数，严格 Q4_0 的困惑度比 1.127081，PIQA 原始与归一化正确数为 174 和 183，与 4f04114 相同。[6577ef2 负载矩阵](https://github.com/aiqubits/quantinfer/actions/runs/52440167394) 在全部分片到齐后复算，19 项仅无压缩 Q4_0 包的基准计时波动超限，整组未通过。

### 5fa8a21 严格 Q4_0 及紧凑 KV，abe32ac 分页回放

* 对照同一份 GGUF，各复核 78 份记录，以下按 26 单/双线程、256 单/双线程、2048 双线程生成 8/128 排列。[AVX‑512，EPYC 9V74](https://github.com/aiqubits/quantinfer/actions/runs/52445510995) 首字耗时比分别为 1.196、1.214、1.423、1.435、1.255、1.251，解码速率比 1.508～1.829。[AVX2，EPYC 9V45](https://github.com/aiqubits/quantinfer/actions/runs/52445515785) 首字比为 1.391、1.391、1.617、1.643、1.375、1.396，解码速率比 1.214～1.972。AVX2 的 2048 生成 8 另有波动超限。所有输出 token 一致，十二组完整请求均未通过。
* 两台主机的 2048 双线程生成 8 的独立算子追踪，QKV、O、gate/up、down 合计占预填充计时 70.79% 和 78.57%，GQA 占 25.35% 和 18.17%。KV 追加占解码计时的 6.52% 和 6.85%。追踪单独采集，不替代无追踪的配对计时。
* [Q8_0 KV](https://github.com/aiqubits/quantinfer/actions/runs/52445506526) 在 Xeon 6973P-C 上复核源码摘要、四组质量、EOS 与独立进程三对原始计时。对 F32 的首字比为 1.033377，解码速率比 1.179357，峰值和常驻 RSS 比为 0.838604、0.832209，均在原门槛内。
* [abe32ac 的服务回放](https://github.com/aiqubits/quantinfer/actions/runs/52446001574) 稠密 140 轮、分页 135 轮，各轮四并发一次断连。32 token 分页完成 540 请求、135 断连，预留回收，最终 RSS 676540 KiB。分页相对稠密的吞吐、首字 P95、后续 token P95 比为 0.971575、1.009832、1.010264，跨重载 512 token 输出一致。两侧完整记录通过，八种篡改均被拒绝。
* [4f04114 的负载矩阵](https://github.com/aiqubits/quantinfer/actions/runs/52441744917) 原始分片与完整摘要一致。相对 3c591e6，15 份产物、19 项负载及 K 系列数值通过。[b2be0a0 的同一矩阵](https://github.com/aiqubits/quantinfer/actions/runs/52443380955) 复算时只有 Q6_K GGUF、256 输入、双线程的当前版预填充和首字计时波动超限，两者离散比均为 1.2787，整组未通过。

### 多 NUMA 回放核对每个副本的原始服务记录

单独和并发阶段的重放此前会复算配对比值、时间窗、CPU 与内存放置，却忽略服务端部分基础记录。对两节点合成报告的两个阶段分别删去一轮、伪造在线注意力命中、最终 RSS、拒绝计数、请求时长、测量窗口中的单轮耗时、预留状态或客户端 P99。16 份故障样本之前全能通过，现均拒绝。

采集和离线重放共用逐轮检查。在比较共同流之前，对每侧完整报告重新计算三种延迟各自的 P50、P95、P99，并核对派发、请求、时间和 RSS。abe32ac 的真实分页和稠密记录复算不变。测试覆盖双阶段、三个配对轮次、CPU 调度和 IMC 计数器。合成记录只检验回放逻辑，跨插槽性能仍需实机验收。 41 项一致性脚本和 155 项基准脚本测试通过。

### 严格 K 系列预填充面板和 Q5_K 双侧查表

对照 96bf3ef。AVX‑512F 的 8～128 行、32 列倍数路径在栈上对齐两组解量化临时区，仍为 2 × 256 × 16 个 F32。每个向量只需一条 64 字节缓存行，外部权重和目标地址无新增对齐限制。Q5_K 将同一个高字节展开一次，用于两个相邻分组。预填充与四面板解码共用五位查表，按深度写回，激活仍按原序逐次乘加。AVX2 和不支持的形状保留原有分派。

* 直接由两个版本提取内核，对 8、13、19、26、32、64、128 行和 (K,N) = (1024,1024)、(1024,2048)、(1024,3072)、(2048,1024)、(3072,1024) 做合成输入逐位对照。Xeon 8370C 三个逻辑核分开绑核，每核每形状 25 组正反交替计线程 CPU 时间。共 7875 组，含另一个使用 6 行尾部内核的候选。先对同一形状取中位数，再对形状取中位数。
* Q4_K、Q5_K、Q6_K 的比值分别为 0.94528、0.92991、0.98198，分别有 29、34、25 个形状小于 1。26 行五种形状的中位数为 0.9474、0.9434、0.9798。首轮最慢的 Q4_K 32×1024×1024 为 1.11771，Q6_K 64×1024×3072 为 1.06874。共享主机有抖动，另有部分测量与编译重叠。
* 单独复测首轮不低于 1 的 17 个形状，移除额外候选，用两个版本做 ABBA 和 BAAB，每核每形状 65 组，共 3315 组。Q4_K 六个均低于 1，Q5_K 的 64×1024×1024 为 1.00314。Q6_K 十个中有八个低于 1，13×1024×2048、64×1024×3072 为 1.01658、1.01445。保留小幅回退记录，未采用效果不稳定的 6 行尾部特化。待同文件整机复验。
* 单位激活覆盖高低字节所有 65536 种组合的 8 个位位置，分别验证解码与 8 行预填充的 524288 个结果。290 项 Rust 发布测试、155 项基准脚本和 41 项一致性脚本测试通过。Clippy、格式、无 SIMD CPU 及 wasm32 检查通过。
* [96bf3ef 的校准 Q4_0 标准质量](https://github.com/aiqubits/quantinfer/actions/runs/52447195885) 首台主机未通过 VNNI 检查，重跑后复算相同文件 5ab343f758ea，严格和 VNNI 的困惑度比分别为 1.139246、1.149108，PIQA 原始及归一化正确数均为 23、22。质量步骤不能替代原生 AMX 性能验收。

### 96bf3ef 的严格 Q5_K 解码和严格 Q4_0 HTTP

* [同文件 Q5_K](https://github.com/aiqubits/quantinfer/actions/runs/52447183201) 在 Xeon 8573C 上重放 78 份原始记录，六组生成 token 一致，作业按解码指标验收通过。按 26 单/双线程、256 单/双线程、2048 双线程生成 8/128，解码速率比依次为 1.169、1.092、1.173、1.152、1.749、1.829。首字耗时比为 1.544、1.613、2.050、2.092、1.542、1.546，完整请求均未通过。
* [严格 Q4_0 HTTP](https://github.com/aiqubits/quantinfer/actions/runs/52447199694) 在 Xeon 8370C 上用一个服务核和独立客户端核复算全部原始流、派发计数和每组五对成绩。以下为吞吐、P95 首字、P95 后续 token 耗时相对 llama.cpp 的比值。

| 输入 | 并发 | 吞吐 | P95 首字 | P95 后续 token | 复核 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 26 | 1 | 1.481 | 1.054 | 0.507 | 通过 |
| 26 | 4 | 1.116 | 1.069 | 0.841 | 通过 |
| 256 | 1 | 0.854 | 1.398 | 0.520 | 吞吐和首字未过 |
| 256 | 4 | 0.876 | 1.175 | 1.033 | 吞吐和首字未过 |

### 接近上下文容量时提前预留连续 F32 KV

* 对照 74a7b8b。Qwen3 的 2048 输入、128 行分块、2064 上下文上限，原有 28 层 K 和 V 分别从 128 行增长至 2048 行，首个解码输入使 56 个向量再次扩容。预填充期间用满 448 MiB。新路径提前预留到上限 451.5 MiB，逻辑有效数据仍为 448 MiB。原有写入、清空、复用和内存统计方式保留。
* 只对空缓存、完整分块至少 16 个、剩余容量不超过提示长度的 1/32、输入 ID 均在词表内的连续 F32 启用。提前预留遇到分配失败则停止，后续写入仍按实际需要检查分配。分页、F16、Q8_0、续写和较宽松的上下文维持按需增长。提示满 16 块时原几何增长已涉及至少四次扩容。即使立即结束，预留相比提示体积最多增加 3.125%，不改变配置上限。
* 用相同缓存源码、合成 28 层 × 8 个 KV 头 × 128 维测量预留方案。每次使用独立进程，每组交换顺序并轮流绑到三个逻辑核，计入分配、分块写入和后续单行写入，核对全部 K/V。这里只测缓存写入。并行编译期间初测 2048 输入追加 8 行，六对总墙钟耗时比为 1.074。停止并行编译后两轮各 12 对，总墙钟逐对中位比分别为 0.90751、0.96048，追加阶段线程 CPU 时间比分别为 0.28963、0.85255。两轮合并 24 对中有 15 对墙钟较短，逐对中位比 0.9372。两轮峰值 RSS 比均为 1.00000，结束时分配量均为 473432064 字节，容量变化由六次减至一次。
* 另测较宽松的容量和较短输入。2048 输入追加 128 行，上限 2184，预留方案的总墙钟中位比分别为 0.93288、1.06445。256 输入追加 8 行为 1.01489，1024 和 1536 输入追加 8 行为 1.00645 和 0.98233。这几种 128 行分块都保留原策略。
* 145 项 Rust 测试、Clippy、格式和运行时无默认特性编译通过。新增近容量分块预填充、后续逐行解码、清空复用、非法 ID、未触发边界及紧凑和分页缓存保持按需分配的测试。
* 校准 Q4_0（5ab343f758ea）双线程使用 5fa8a21 云端配对的 26、256、2048 输入序列，128 行分块。每种 ISA 各自对照改动前的 74a7b8b，8 个生成 token、9 轮全词表 logits、28 层 K/V、最终分配和工作区记录完全相同。AVX‑512 报告摘要前缀 37d3d2e3061e，AVX2 为 38f176f4a9ab。两个 2048 用例均观察到提前预留的 3.5 MiB，短输入不变。单次测量有双向波动（例如 AVX‑512 的 256 输入从 4.90 秒到 6.59 秒，AVX2 从 7.41 秒到 5.41 秒），未作为性能通过依据。

### 原生 AMX 证据随整机结果归档

* [96bf3ef 原生任务第二次执行](https://github.com/aiqubits/quantinfer/actions/runs/52447195885/job/162249427261) 在 Xeon 6973P-C 上取得 tile 权限。单矩阵与线程池各完成 2 个面板，单、双线程的分组各完成 6 个面板，无 VNNI 回退。用作业日志的原始纳秒值重算 128 行 QKV，每次 24 个面板。单线程 VNNI、AMX 中位数为 3186008、2949524 ns，逐对耗时比中位数 0.923775。双线程分别为 1534803、1422536 ns 和 0.906233。两个线程数均为 9 对中 9 对 AMX 较快。
* 归档 18116140111 的 78 份记录与 18114866888 的校准质量对照和候选摘要对应，同文件 5ab343f758ea，未启用在线注意力。26 单、双线程均全程使用 VNNI，256 单、双线程预填充各命中 3136 个 AMX 面板，2048 两组各命中 25088 个。按 26 单/双线程、256 单/双线程、2048 双线程生成 8/128 排列，首字耗时比为 0.717、0.833、0.680、0.769、0.741、0.741，解码速率比 1.293、1.180、1.337、1.274、2.216、2.484。六组完整请求和 token 全通过。此项只覆盖该版显式校准组合。
* 新增的归档功能保留上述原生日志行和探针的主机信息。与整机报告核对提交、内核版本、架构、glibc、CPU 型号、允许 CPU 范围和计算模式。QKV 探针的允许列表不代表逐核绑定。复用 96bf3ef 日志和比较报告组成离线兼容样本，逐对结果与原始日志相同。96bf3ef 当时没有单独的原生 JSON，新版自动归档仍待实际工作流复核。
* 本机无 AMX，2 项 tile 和 3 项投影测试验证了安全回退。单、双线程分组各走 3 次 VNNI，原生模式退出失败且没有生成原生归档。新旧命令行的模拟归档和重放、157 项基准脚本测试和 41 项一致性测试通过。工作流的触发规则、输入和权限与原版一致。

### 其余回放和未采用的 AVX‑512 注意力候选

* [b2be0a0 严格 F32](https://github.com/aiqubits/quantinfer/actions/runs/52443361688) 在 Xeon 8573C 上的 78 份记录通过单独的解码门槛，生成 token 一致，解码速率比 1.265～1.827。首字耗时比为 0.856、0.915、1.241、1.256、1.120、1.115。只有 26 输入的两组完整请求通过。
* [74a7b8b 严格 Q6_K](https://github.com/aiqubits/quantinfer/actions/runs/52449268709) 在 EPYC 9V74 上复算 78 份原始记录，输出 token 一致。六组解码速率比为 1.009、1.282、1.119、1.287、1.526、1.583，解码通过。首字耗时比 1.474、1.407、2.699、2.622、1.964、1.950，六组完整请求均未通过。独立追踪的 256 双线程生成 8 中，七个投影合计占预填充计时约 94.3%。不同主机的比例不可用作本次对齐改动的配对收益。
* [728fb0d 的服务回放](https://github.com/aiqubits/quantinfer/actions/runs/52449137347) 逐轮验证稠密与 32 token 分页，各完成 60 轮、240 请求、60 次主动断连。分页端最终 RSS 672192 KiB，预留回收，跨重载 512 token 一致。对照稠密的吞吐、首字 P95、后续 token P95 比为 1.001974、0.996505、1.008539，八个故障副本均被拒绝。
* 试验在有序 F32 GQA 的共同可见前缀上按四行查询分组，在两个头之间共享 V，每次处理两或三个 16 元素向量。八种起点和行数在三个逻辑核共 960 组交替正反顺序复测，逐位检查一致。两向量版本在起点 128、64 行时 CPU 耗时中位比为 0.9617，起点 960、64 行为 1.0427。起点 1920、128 行时两向量、三向量版本为 1.0128、1.0238。保留现有实现。

### 96bf3ef 整机负载与扩展质量、74a7b8b 严格 Q4_K

* [96bf3ef 负载矩阵](https://github.com/aiqubits/quantinfer/actions/runs/52447191736) 的七个分片按 3c591e6 独立复算，15 份产物、19 项负载和 K 系列数值检查通过。[校准 Q5_K 扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52447187406) 同文件 dc4ae115067d 在 AVX2 上逐项复算，严格与显式整数的困惑度比分别为 1.008038 和 1.010475，PIQA 原始、归一化正确数分别为 174、182 和 177、185，两侧质量通过。
* [74a7b8b 严格 Q4_K AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52449263484) 在 EPYC 9V74 上按 26 单双线程、256 单双线程、2048 双线程生成 8 和 128 的顺序，首字耗时比分别为 1.697、1.599、2.030、1.968、1.623、1.606，解码速率比 0.951、1.124、1.083、1.241、1.628、1.649。78 份记录中的生成 token 均一致，256 单线程计时波动超限，解码专项未通过，六组首字超限。

### 74a7b8b 严格 Q5_K、797e5e0 整机与内存

* [严格 Q5_K AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52449258336)，产物 18115389476，Xeon 8370C。按 26 单双线程、256 单双线程、2048 双线程生成 8 和 128 的顺序，六组首字耗时比为 1.178、1.208、1.668、1.790、1.364、1.359。解码速率比 1.171～1.849，六组解码通过，完整请求未通过。
* [严格 Q4_0 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52450518330)，产物 18114723425，EPYC 9V45。相同顺序的首字耗时比为 1.268、1.292、1.557、1.644、1.266、1.282。解码速率比 1.696～2.365，26 单线程计时波动超限。两轮各按 78 份报告重建判定，所有生成 token 均一致。
* [797e5e0 增量](https://github.com/aiqubits/quantinfer/actions/runs/52450503229)，产物 18115317559，EPYC 7763，双线程，参考 2e2af4f。26、256、2048 输入各三对，首字中位耗时比分别为 0.938181、0.982494、0.945561。2048 从 24.413 秒降至 23.084 秒，解码吞吐比 1.084151，峰值 RSS 比 1.000184，KV 分配相同。当前版解码耗时与速率离散比 1.3177，超过 1.25。以上仅作诊断，配对未通过，首字降幅也低于 15%。
* [AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52450513128) 和 [AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52450507836) 的单线程内存审计，产物 18114948888、18115487103。两侧最大独立 logits 误差均为 7.9155e−5，峰值请求分配均为 477561056 字节。逐组复核工作区、KV、分块和调度均通过。
* [49b0e8c 的 AMX 专项](https://github.com/aiqubits/quantinfer/actions/runs/52451578014) 首次执行在 VNNI 质量配对硬件预检停止，未产生原生证据。已重试未完成的作业。

### 紧凑 KV 写入与原生 Q8_0 舍入

相对 49b0e8c，F16 在写入前按绝对值位型检查能否舍入为有限半精度数，避免重复转换。65504 与 65536 的中点 65520 舍向后者，两种符号均拒绝。Q8_0 的块内最大值与非有限检查用一次整数归约完成，归一化数乘二后截断，保留半整数远离零的舍入规则。仍先检查完整 K、V，再分配和写入。量化尺度、格式、F32 和分页路径不变。

* Xeon 8370C 上对全部 4294967296 个 F32 位型检查两种存储的判定，另核对其中 4278190080 个有限值的 Q8 舍入，和原表达式一致。两版量化库另做 1048576 个块的逐项比较，986605 个有效块的尺度位型和全部编码一致，61971 个无效块拒绝一致。测试覆盖每个半步的相邻 F32 值、任意位置的非有限值和已含一行数据时拒绝无效 K 或 V。
* 本机 Rust 1.99.1、相同优化参数、单层非零合成数据。每种形状在三个逻辑 CPU 各固定单线程，预热后各 39 组 ABBA 或 BAAB，重复清空并复用容量，计入校验、转换和写入。每组比对解出的 K/V、序列长度及已分配字节。下表为每组两次线程 CPU 时间之和对原版的比值中位数，共 1404 组。整模型性能和公开质量另行验收。

| 行宽 | 行数 | F16 | Q8_0 |
| ---: | ---: | ---: | ---: |
| 32 | 1 | 0.4063 | 0.3608 |
| 128 | 1 | 0.2809 | 0.3289 |
| 1024 | 1 | 0.2383 | 0.3226 |
| 1024 | 26 | 0.2449 | 0.3092 |
| 1024 | 32 | 0.2412 | 0.3036 |
| 1024 | 128 | 0.2733 | 0.2869 |

量化和运行时发布构建 131 项通过，14 项默认忽略，Clippy、格式和无默认特性检查通过。wasm32 的量化包及独立缓存模块类型检查通过。本地完整运行时交叉检查在 zstd-sys 因环境缺少 Clang 停止。

### 96bf3ef 完整负载摘要与 74a7b8b 公开质量复算

[96bf3ef 负载矩阵](https://github.com/aiqubits/quantinfer/actions/runs/52447191736) 产物 18115847615 和七个原始分片复算完全一致，相对 3c591e6 的 15 份产物、19 组负载通过。

[74a7b8b 标准质量](https://github.com/aiqubits/quantinfer/actions/runs/52449273525) 参考产物 18115320728，逐项核对协议与测试代码摘要、1024 个逐 token 损失、32 道 PIQA 的两个选项及中间分块检查。七种格式均通过，单线程。

| 格式 | ISA | 困惑度比 | 正确 / 归一化正确 |
| --- | --- | ---: | ---: |
| F32 | AVX2 | 1.000000 | 22 / 23 |
| Q4_0 | AVX2 | 1.174256 | 23 / 23 |
| Q4_K | AVX‑512 | 1.139501 | 24 / 22 |
| Q5_K | AVX‑512 | 1.078441 | 23 / 23 |
| Q6_K | AVX‑512 | 1.011701 | 22 / 23 |
| Q8_0 | AVX‑512 | 0.998314 | 22 / 23 |
| 混合 | AVX‑512 | 0.998229 | 23 / 23 |

* [74a7b8b 的负载矩阵](https://github.com/aiqubits/quantinfer/actions/runs/52449252388) 七个原始分片复算只有 Q4_0 单文件、26 输入、双线程在参考 3c591e6 侧的预填充与首字耗时离散比 1.2669 超限。保留本次失败。
* [49b0e8c 的 AMX 专项](https://github.com/aiqubits/quantinfer/actions/runs/52451578014) 第二次执行的质量配对通过，参考 18116586012、质量 18117285823。相同校准 GGUF 5ab343f758ea，严格和 VNNI 困惑度比分别为 1.139246、1.149108，PIQA 均为 23/32 与归一化 22/32。第二、三次执行的对标节点均缺 amx_tile，原生归档仍需验证。

### 双组 RMSNorm 与按输入大小选择 AVX‑512 旋转

* 相对 bec23e3，融合 RMSNorm 和 RoPE 的内核同时处理两组八个头。两条归约链仍按原通道顺序累加。每组按其所属 token 选择旋转表，覆盖 8 和 24 头跨 token 的情况。末尾仅有八头时单独归约。宽通道旋转要求 AVX‑512F 且输入不超过 512 KiB，更大输入和限定 AVX2 的请求使用双组 AVX2，不新增缓冲。
* Xeon 8370C，单线程分别绑定三个逻辑 CPU，同一可写地址轮换三个版本及反序，交替使用共享和逐 token 表。宽度 64、128、256，8～32 头，56 组形状各 177 轮，共 9912 组。下表给出头宽 128 的线程 CPU 耗时比中位数。独立缓冲另在相同 56 种形状逐位比较。8 头、单 token 的 AVX2 仍仅有一组，测得约 1.5% 额外耗时。

| 头数 | token | 限定 AVX2 | 允许 AVX‑512 |
| ---: | ---: | ---: | ---: |
| 8 | 1 | 1.0152 | 0.9519 |
| 8 | 26 | 0.8976 | 0.6646 |
| 8 | 128 | 0.8822 | 0.6661 |
| 16 | 1 | 0.8984 | 0.7455 |
| 16 | 26 | 0.9102 | 0.6679 |
| 16 | 128 | 0.9471 | 0.9353 |

* 初版对 16 头 128 token 全部用 AVX‑512，五种地址对齐下最差耗时比 1.171。限制工作集后，同样测 0、4、16、32、48 字节偏移，耗时比 0.906～0.973。8、16 头各测八种长度、五种偏移和三个核，共 6000 组。16 头、256 token 两个偏移仍各有一条路径轻微超限，耗时比分别为 1.009 和 1.001。
* CPU 和 SIMD 后端发布版测试 148 项通过，另有 31 项默认忽略。格式、Clippy、CPU 无 SIMD 和 SIMD 包的 wasm32 检查通过。真实 28 层模型与服务对标单独核对。

### 96bf3ef 的 Q5_K 和 bec23e3 的 KV 复验

* [限定 AVX2 的校准 Q5_K](https://github.com/aiqubits/quantinfer/actions/runs/52447187406) 在 EPYC 7763 上回放 78 条原始测量。26、256 各一和双线程，2048 双线程输出 8 和 128 个 token。与 llama.cpp 相比，首字中位耗时比分别为 0.882、0.921、1.083、1.146、1.022、1.051，解码吞吐比为 1.445、1.285、1.564、1.419、1.762、1.903。六组生成序列与解码通过，256 双线程预填充和首字仍超限。该组预填充中投影共占 85.5%，GQA 占 9.4%。2048 输入 GQA 占 33.4%。
* 另外在本机测试了八个 AVX2 整数归约候选，32 行、256 输出，深度 1024、2048 和 3072，Q4_K 和 Q5_K 各形状 141 轮正反轮换。逐位核对通过，Q4_K 各形状候选中位耗时比为 1.035～1.168，Q5_K 单组最好 0.982，未在其余深度稳定复现。保留现有实现。
* [F16 KV](https://github.com/aiqubits/quantinfer/actions/runs/52453179654) 在 Xeon 8573C 相对 F32 的首字、解码吞吐、峰值和常驻 RSS 比为 1.142、0.944、0.918、0.918。[Q8_0 KV](https://github.com/aiqubits/quantinfer/actions/runs/52453184179) 在 Xeon 6975P-C 对应为 1.031、1.038、0.846、0.839。分别校验提交、协议、序列参考摘要、四条质量记录与原始配对数据，两种存储的 EOS 和各自的验收门槛均通过。

### c4bf3a2 的整模型与 HTTP

* Xeon 8370C，校准 Q4_0 文件 SHA-256 前缀 5ab343f758ea，双线程、预填充分块 128。分别限定 AVX2 和允许 AVX‑512，26、256 和 2048 输入与同一指令集 797e5e0 的记录逐字节相同。每种输入核对 28 层 KV、9 份完整 logits 摘要、8 个生成 token 和缓存工作区字节数。仅作为正确性检查。
* [单核严格 HTTP](https://github.com/aiqubits/quantinfer/actions/runs/52454823055) 在 EPYC 9V45 分开绑定服务核与客户端核。五对结果中，26 输入四路通过，单路 P95 首字比为 1.188。256 输入单路和四路吞吐比为 0.778、0.823，P95 首字比 1.505、1.253，四路 P95 每 token 耗时比 1.319，均未通过。

### AVX2 有序 softmax 和 SwiGLU 的异常值处理

* 相对 c4bf3a2，四组四路双精度多项式共用一次异常检测分支，每组单独保留修正掩码。SwiGLU 将相邻两组结果合并做八路除法和乘法。尾部继续按四路、单元素处理。保持原 glibc 版本检查和浮点运算顺序。
* Xeon 8370C，三处逻辑 CPU 分别绑定单线程，每个形状各 67 轮交替 ABBA 和 BAAB，按线程 CPU 时间统计，包含相同的输入拷贝。八列 softmax 从 8 到 32768 个位置共 18 组形状、3618 组配对，中位耗时比 0.912～0.981，26、256、2048 分别为 0.974、0.935、0.934。宽度 3072 的 SwiGLU 共 1407 组配对，1、4、16、26、32、64、128 行分别为 0.874、0.860、0.843、0.807、0.836、0.861、0.914。这些内核数字不代表整模型提升。
* SIMD 发布版测试 87 项通过，默认忽略 10 项。另单跑全位型扫描，AVX2 和 AVX‑512 各对所有 2³² 个 f32 输入逐位核对标量 exp。覆盖 65536 种修正掩码、全部 16 种 SwiGLU 尾长及两侧哨兵。格式、Clippy 和 wasm32 检查通过。

### c4bf3a2 的单请求、服务与 AMX 门槛

* [严格 Q4_0 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52454828296) 在 Xeon 6973P-C 上复算 78 条原始结果。26 和 256 各一、双线程，2048 双线程各输出 8 和 128，首字耗时比依次为 1.340、1.389、2.332、2.335、1.601、1.579，解码吞吐比为 1.380、1.213、1.393、1.298、2.532、2.461。六组解码通过，预填充和首字均未达标。
* [32 token 分页服务](https://github.com/aiqubits/quantinfer/actions/runs/52454833425) 在 303.16 秒内完成 72 轮四路、288 个请求和 72 次断开，预留全部释放。最终 RSS 695924 KiB，通过内存门槛。512 token 流内先后执行失败和成功的重载，旧流逐位一致，新别名生效，已移除别名被拒绝。
* [校准 Q4_0 标准质量](https://github.com/aiqubits/quantinfer/actions/runs/52454838679) 在相同权重 5ab343f758ea 上，严格与 VNNI 困惑度分别为 59.64171、60.15798，PIQA 原始与归一化各为 23 和 22，均通过。三次后续 CPU 任务在硬件预检阶段终止，均未得到原生 AMX 证据。

### 8a50b70 的整模型复验与严格 Q4_0 候选

* Xeon 8370C 的 AVX2 双线程，26、256、2048 输入再次核对 5ab343f758ea，完整探针输出与 c4bf3a2 逐字节相同。另在 [EPYC 9V74 的配对](https://github.com/aiqubits/quantinfer/actions/runs/52456316058) 复算产物 18116754295，按 2e2af4f 固定基准，五组常规门槛和三组 logits、28 层 KV 与容量复核通过。26 单、双线程首字比 0.9702、0.9609，256 为 0.9692、0.9599。2048 双线程首字比 0.9120，解码吞吐比 1.0839，峰值 RSS 比 1.00014，KV 与工作区分配比均为 1。首字降低 8.80%，未达到额外的 15% 目标。
* 本机严格 Q4_0 另试将 32 项归约树分成两半，每半解包后复用至 16 或 32 行。原序输入和按树重排输入均与原实现逐位相同。对五种投影尺寸、两种行数、三个 CPU，各轮换正反顺序测 25 轮。十种形状的跨核中位耗时比均高于 1，不替换原实现。

### 普通 RMSNorm 的 AVX‑512 有序归约

* 相对 8a50b70，普通输入与宽 GQA 的查询打包共用 16×16 转置。各通道乘方与累加次序不变。至少 16 行，宽度为 128～1024 且是 16 的倍数，输入不超过 256 KiB 时才考虑宽路径。32 字节对齐但未按 64 字节对齐的行在 1024 通道复核中耗时比达 1.041～1.051，保留 AVX2。残差直接融合到转置在 1024 通道测得 1.296～1.538，不采用。
* 本机比较 128、144、256、512、768、1024 六种宽度，16、24、26、32、64、128 行，五个地址偏移，三个 CPU 各 45 轮 ABBA 和 BAAB，共 24300 组，首轮另核对完整输出。取各偏移配对线程 CPU 耗时比的中位数。1024 通道各行数分别为 0.892、0.935、0.934、0.897、0.928、1.001。最后一组超过工作集上限，仍走原路径。128 通道 26 行有 0.7% 波动。另测 GQA 的打包函数，各核 1600 轮，中位耗时比 0.999、1.015、1.001。
* CPU 与 SIMD 后端发布版测试 150 项通过，另有 31 项默认忽略。覆盖未对齐输入、16 行与 256 KiB 边界、非 16 倍数列和尾行不写入。Clippy、格式、CPU 无 SIMD、SIMD 包 wasm32 检查通过。

### 严格 Q4_0 在两种 AMD 主机上的同文件回放

分别由 78 条原始记录复算。六组均通过解码吞吐门槛，预填充与首字都超限。下表为 QuantInfer / llama.cpp 的首字耗时比和解码吞吐比。两列使用不同的主机与提交，不能用两者之差推断指令集收益。

| 输入 | 线程 | 输出 | [8a50b70 EPYC 7763 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52456320215) | [23496b2 EPYC 9V45 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52457740055) |
| ---: | ---: | ---: | ---: | ---: |
| 26 | 1 | 8 | 1.306 / 1.029 | 1.268 / 1.902 |
| 26 | 2 | 8 | 1.322 / 1.075 | 1.276 / 1.795 |
| 256 | 1 | 8 | 1.521 / 1.152 | 1.565 / 2.015 |
| 256 | 2 | 8 | 1.543 / 1.142 | 1.596 / 1.743 |
| 2048 | 2 | 8 | 1.351 / 1.781 | 1.299 / 2.295 |
| 2048 | 2 | 128 | 1.366 / 1.760 | 1.300 / 2.309 |

### bec23e3 与 23496b2 的复核

* [bec23e3 负载矩阵](https://github.com/aiqubits/quantinfer/actions/runs/52453193610) 以 3c591e6 为基线重放七个分片，15 份产物和 19 个负载的结果与汇总包 18118482010 一致，均已通过。独立的 [Q8_0 KV 扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52453188586) 在 AVX‑512 单线程按 8192 个预测位置重新计算，F32 KV 与 Q8_0 KV 的困惑度为 61.86361 和 61.91665，比值 1.000857。256 题 PIQA 原始与归一化各命中 174、183。
* 23496b2 在本机 AVX‑512 双线程、128 行分块下，26、256、2048 输入的完整探针结果与 c4bf3a2 逐字节相同。[同提交标准质量](https://github.com/aiqubits/quantinfer/actions/runs/52457744999) 的严格与 VNNI 困惑度为 59.64171、60.15798，PIQA 均为 23、22。三次 CPU 任务均在预检中缺少 amx_tile，未执行 AMX 计时。

### 严格分页 F32 的末层查询与预填充分工

* 保留所有请求的完整 K/V。仅在末层原本可逐行选择、后端承诺单行等价、16/8/128、严格同类型面板，且整批都使用 F32 KV 时，对每个请求计算末尾一个查询。连续与分页可混合，任一紧凑缓存仍走原回退。五种面板的单层夹具覆盖页内起点、写时复制、跨页、并发的单行解码与不同长度的预填充，核对续写前后的 KV 和 logits。
* Qwen3-0.6B 校准 Q4_0、16 token 页、预填充块 128、双线程，限定 AVX2 与允许 AVX‑512 时分别对照 23496b2。26 输入分页查询行数从 728 降至 703，256 输入从 7040 降至 6913。每个请求的 9 份全词表摘要、8 个生成 token、28 层 K/V 摘要、KV 分配与工作区字节完全相同。两份模型同时驻留超出本机内存，改为逐进程串行复验，不使用这些单次计时判定性能。
* 双线程按头对均分全新提示时，第二个任务需要处理约 75% 的可见键。对至少 16 行、已有前缀短于本批行数的并行任务，改用现有因果分块的累计可见长度中点，按整行分工。较长历史、短尾和单行解码仍按头对分工。每个工作线程保持两条分数缓冲，未改变查询内部相加顺序。
* Xeon 8370C，固定两个工作线程，轮换三组绑核组合。每组 33 轮交替次序，逐位检查后对每轮墙钟时间取比。AVX2、AVX‑512 各十种形状，页长 16 或 32，前缀 0～64、输入 26～128，共 1980 组。各形状中位耗时比 0.731～0.973。新提示、16 token 页、26 和 128 行的 AVX2 为 0.767、0.836，AVX‑512 为 0.797、0.837。部分形状两线程 CPU 时间总和增加，最大中位比 1.124。此处只测分页注意力，不代替 HTTP 吞吐和尾延迟。
* 发布版 CPU 后端、运行时和 CLI 生成测试合计 174 项通过，默认忽略 35 项。包含追加未来非有限值、半页写入和两种分工的切换点。Clippy 与无 SIMD 构建通过。

### 23496b2 的内存与 F16 KV

* [内存专项](https://github.com/aiqubits/quantinfer/actions/runs/52457731013) 的产物 18117119772 已在本地按源提交复核。AVX‑512 单线程六种负载各两次，计入堆内存计划的分配、保留字节、逐层 KV、宽指令行数与独立参考均通过。最大独立 logits 误差 0.00007916，最高非权重请求分配 477561056 字节。
* [F16 KV](https://github.com/aiqubits/quantinfer/actions/runs/52457735583) 在 Xeon 6975P-C 上通过四条质量记录、EOS 和进程配对检查。与 F32 KV 相比，首字耗时比为 1.103，解码吞吐比为 0.959，峰值与常驻 RSS 比均为 0.918。

### 单页 F32 的短输入注意力

* 相对 e41b1d1，若所有可见 KV 均在第一页，且本次至少 16 行、可见长度不超过 64，直接借用可见前缀。AVX‑512 按八行计算，剩余的四行组与 AVX2 共用四行分块。最后不足四行经分页内核读取，绝对位置和查询指针一起前移。跨页仍然用覆盖全部可见位置的一次 softmax。
* 32 和 64 个位置以内的栈分数分别最多 8 和 16 KiB。新建缓存完成整块时不再保留堆分数。测试覆盖多种页长、未来的非有限值、页边界、长度上限、所有四种尾长、两个 ISA 和一至两个线程。
* 将两个版本的分页分工函数与同一组 SIMD 内核链接，独立构建并复用双线程池。固定三种 CPU 组合，每种形状和绑核各轮换次序测 71 轮，先做完整逐位对照。52 种形状共 11076 组，以下是各形状墙钟时间比的中位数。回退组包括跨页和 65 个可见位置，个别形状仍有波动。

| ISA | 线程 | 10 种单页形状范围 | 26 行，页长 32 | 64 行，页长 64 | 3 种回退形状范围 |
| --- | ---: | ---: | ---: | ---: | ---: |
| AVX2 | 1 | 0.577～0.685 | 0.648 | 0.613 | 1.005～1.029 |
| AVX2 | 2 | 0.510～0.654 | 0.616 | 0.576 | 0.935～0.993 |
| AVX‑512 | 1 | 0.283～0.497 | 0.415 | 0.296 | 0.971～1.020 |
| AVX‑512 | 2 | 0.280～0.481 | 0.420 | 0.320 | 0.902～1.038 |

* 校准 Q4_0 文件 5ab343f758ea，32 token 页和 32 行预填充分块。两种指令集各用双线程回放 26 和 256 输入，9 份全词表 logits 摘要、8 个生成 token、28 层 KV 摘要和 KV 分配与 e41b1d1 一致。26 输入预填充后的注意力工作区从 416 降至 208 字节，256 保持 4096 字节。以上内核配对和整模型状态核对不代表端到端服务验收。
* 发布版 CPU 后端、运行时与 CLI 生成测试合计 175 项通过，35 项默认忽略。检查过格式、Clippy 和 CPU 无 SIMD 构建。 另单跑分页长上下文探针，起点 0 的 128 行、起点 2047 的单行和起点 1920 的 128 行均与标量逐位一致。这三种均在回退范围内。

### AVX2 已有前缀的有序 F32 注意力

* 相对 571bdb5，已有至少 128 个位置、本次至少 32 行、可见总长度小于 512 的窄内核改用每个分区最多 32 KiB 栈分数。按各分区实际可见长度选择完整八通道分数组，256 个位置可放四组，511 个位置仍可放两组。不改变因果边界、点积、softmax 和 V 的归约顺序。F16、Q8_0 和宽内核保持原分配规则。
* Xeon 8370C 在三个逻辑核分别固定单线程，测量 24 种形状，轮换次序和反序各组合并 171 轮。八组分数相对一组在零前缀的 92 行耗时比为 1.083，在 128 前缀的 128 行为 0.851，因而保留较短前缀的原路径。另测 15 种形状，每种 96 轮，在 128 前缀的 128 行，二、四、八组与单组的线程 CPU 耗时比分别为 0.885、0.861、0.804。
* 用同一组 SIMD 内核链接两版分区实现，固定三种 CPU 组合，每组每种形状轮换次序和反序测 24 轮，每轮两次原版和两次候选，预热核对完整输出位型。表中为每轮墙钟耗时总和之比的中位数。空工作区命中的完整块无需额外堆分数。两个边界对照仍有调度波动。

| 已有位置 | 查询行数 | 单线程 | 双线程 |
| ---: | ---: | ---: | ---: |
| 127 | 32 | 0.967 | 1.063 |
| 128 | 32 | 0.895 | 0.862 |
| 128 | 64 | 0.831 | 0.946 |
| 128 | 128 | 0.853 | 0.937 |
| 256 | 128 | 0.925 | 0.907 |
| 384 | 124 | 0.906 | 0.930 |
| 448 | 60 | 0.913 | 0.937 |
| 384 | 128 | 1.001 | 1.000 |

* 用校准 Q4_0 文件 5ab343f758ea 双线程强制 AVX2 回放 26、256、2048 token，每组 9 份全词表 logits 摘要、8 个生成 token、28 层逐层 KV 摘要、分配及预填充后工作区与 c4bf3a2 一致，三组状态文件 SHA‑256 为 `38f176f4a9ab097e85cde583d0b117f71671aaea6c76fcd174800fd2e247d48f`。这次回放只核对正确性，2048 首字降幅仍需同机配对。
* 发布版 CPU 后端 62 项、运行时 100 项、CLI 生成 13 项通过，默认忽略 35 项。Clippy、格式与无 SIMD 构建通过。检查 31/32 行、127/128 起点和 511/512 长度的逐位结果。冷启动新路径保留分数为零，已有首块工作区的缓存继续检查解码时释放。

### 8a50b70、e41b1d1 与 571bdb5 的复验

* [8a50b70 校准 Q5_K](https://github.com/aiqubits/quantinfer/actions/runs/52456324455) 的 18117551998、18118852160 已按源码、协议与参考摘要复核。AVX2 单线程、同一份 dc4ae115067d，重算 256 题两种计分和 8192 个预测位置。浮点激活为 174、182 题，困惑度 55.329526，参考比 1.008038。整数路径为 177、185 题，困惑度 55.463324，参考比 1.010475。两侧公开质量与配对均通过。
* [e41b1d1 的 16 token 分页](https://github.com/aiqubits/quantinfer/actions/runs/52459390968) 已复核产物 18119267624。连续与分页共同 134 轮，分页侧 302.25 秒、536 次请求、134 次断连、四路并发。按共同轮次重算吞吐、首字 P95 和逐 token P95，分页与连续之比分别为 0.9947、1.0377、1.0379。全部门槛、RSS、配额回收和 512 token 流内重载通过。
* [571bdb5 内存专项](https://github.com/aiqubits/quantinfer/actions/runs/52460226235) 产物 18119402407 的 AVX2 单线程六种负载各两次均通过。逐层 KV、分配计划、保留字节、实际指令行数与独立参考均复核。最大独立 logits 误差 0.00007916，最高非权重请求分配 477561056 字节。

### F32 分页注意力的跨页分块

* 对比 46a73e3 的分页路径。至少 16 行且可见长度不超过 512 时，保留原有单页短输入路径，其他形状按逻辑次序索引已提交的 K 和 V 行。x86‑64 的两张索引表共 8 KiB。每个分区最多使用 32 KiB 栈分数，所有页共享一次归一化，跨页的八行 V 面板按实际地址读取。可见长度从 96 起支持按可见工作量分成两个八行对齐的分区。最后不足四行继续使用原来的分页头对内核。
* 本地原型逐位检查发现，单个宽分数组的 V 归约需要显式组装八个借用的头。逐头填充后复测了页长 1、7、16、32、64、128，增加了非整页面板、尾行、未来 NaN 及 95/96、256/257、512/513 边界检查。
* 将前后两个调度实现与同一组支持行引用的内核链接，Xeon 8370C 固定三种 CPU 组合，分别交替顺序测 17 轮，预热比较全部输出位型。35 种形状、两种指令集、单和双线程，共 7140 对。下表是墙钟时间比中位数，格式为已有位置、查询行数、每页行数。原单页分支和长输入回退作为对照，个别单页形状慢至 1.080，尚不能把内核收益视为整机服务收益。

| 已有位置 / 行 / 页长 | AVX2 单线程 | AVX2 双线程 | AVX‑512 单线程 | AVX‑512 双线程 |
| --- | ---: | ---: | ---: | ---: |
| 0 / 26 / 16 | 0.659 | 0.596 | 0.412 | 0.463 |
| 0 / 64 / 16 | 0.618 | 0.566 | 0.299 | 0.347 |
| 0 / 128 / 32 | 0.601 | 0.594 | 0.289 | 0.360 |
| 128 / 128 / 16 | 0.438 | 0.413 | 0.267 | 0.278 |
| 256 / 32 / 32 | 0.337 | 0.403 | 0.243 | 0.360 |
| 384 / 128 / 16 | 0.382 | 0.422 | 0.254 | 0.243 |
| 385 / 128 / 16 | 0.991 | 0.977 | 0.984 | 1.018 |

* 校准 Q4_0 文件 5ab343f758ea，双线程、32 token 页与 32 行分块。AVX2 和 AVX‑512 的 26 和 256 输入各核对 9 个位置的全词表 logits 摘要、8 个生成 token、28 层 KV 与实际分配，均与 571bdb5 一致。26 输入的预填充工作区仍为 208 字节，256 输入从 4096 字节降至 2048 字节。
* 发布版 CPU、SIMD、运行时和 CLI 共 263 项通过，45 项默认忽略。另单独运行分页长上下文探针，首个 128 行、位置 2047 的单行和位置 1920 起的 128 行均与标量逐位相同。Clippy、格式、无 SIMD 和 wasm32 检查通过。

### 571bdb5 的服务复验与 8a50b70 的 Q5_K 对照

* [571bdb5 的 32 token 分页](https://github.com/aiqubits/quantinfer/actions/runs/52460221997) 已复核产物 18119719167。分页侧 302.36 秒、236 请求、59 次断连，四路并发。重放共同 59 轮，用每轮交付量与完整流延迟重算，吞吐比 0.9953，首字与逐 token 延迟 P95 比为 1.0352、1.0135。配额回收、RSS 和 512 token 流内重载均通过。[同提交常规 CI](https://github.com/aiqubits/quantinfer/actions/runs/52460219751) 在更新 main 后取消。
* [8a50b70 的 AVX2 校准 Q5_K](https://github.com/aiqubits/quantinfer/actions/runs/52456324455) 已复核产物 18119477864。EPYC 9V45，整数激活、有序注意力，双方限制在 AVX2。相同 GGUF dc4ae115067d，对照 llama.cpp 0ec4027，重放 78 份原始记录。26、256 各单双线程，2048 双线程生成 8 和 128 个 token。六组五对的首字比分别为 0.887、0.930、1.036、1.091、1.009、1.003，解码吞吐比 1.643～2.215，完整请求比 0.683～0.975，全部达到门槛，未发现生成差异。

### 46a73e3 的严格 Q4_0 首字与 AMX 分派

* [严格 Q4_0 同机配对](https://github.com/aiqubits/quantinfer/actions/runs/52462342972) 的产物 18120955684 已复算，EPYC 9V74、glibc 2.43，自动选择 AVX‑512。相对 2e2af4f，26 单双、256 单双、2048 双线程首字比依次为 0.977922、0.959860、0.969303、0.956755、0.907971。最后一组中位数从 15.643 秒降至 14.204 秒，降幅 9.20%，仍低于 15% 目标。五组解码吞吐比 0.9882～1.0383，峰值 RSS 比不超过 1.0002，KV 与工作区比为 1。三种长度的 9 份 logits 与 28 层 KV 摘要均一致。该次 128 行整块未经过窄内核的新分支。

* [x86 SIMD 作业](https://github.com/aiqubits/quantinfer/actions/runs/52462320784/job/162294036034) 的 tile 布局与安全回退通过。单矩阵和线程池的 AMX 面板均为零，单线程和双线程的分组投影也均为零，各调用三次 VNNI。该结果不计原生 AMX 验收。[单独要求 AMX 的校准质量与整机对照](https://github.com/aiqubits/quantinfer/actions/runs/52463344427) 已启动。

### 严格 Q4_0 的指定 AVX2 配对与 46a73e3 的内存结果

* 新增手动 `ordered-exp-avx2` 选项，沿用 `ordered-exp` 的参考提交 2e2af4f、五种负载、交错顺序、指数验证、逐位状态、内存、解码与 2048 首字比上限 0.85。两版 CLI 的每次预热与计时均指定 AVX2，独立状态探针也应用相同限制。回放检查进程命令、请求与生效指令集、投影和注意力分派。默认自动选择模式未改动。
* 本地 159 项基准脚本测试通过，覆盖错误选择、预热漏标、重复或冲突的指令集和实际使用宽指令的负例。工作流语法、状态探针发布版构建检查与格式通过。
* [46a73e3 AVX2 单线程内存专项](https://github.com/aiqubits/quantinfer/actions/runs/52462326510) 已复核产物 18121550130。六组负载各两次，预填充分块从 1 到 128，逐层 KV、分派行数、峰值、保留字节与独立数值都通过。最高请求分配 477561056 字节，最大独立 logits 误差 0.00007916。
* 另在本地试将 AVX‑512 的八个键按头维度转置后供每两组查询复用。三颗逻辑核依次固定测量 417 组，覆盖 13 种起点和行数，全部逐位相同。轮换次序后各形状线程 CPU 时间比的中位数为 1.024～1.125。测量与编译重叠，仅用于筛选，未采用该方案。

### 从 513 到 2048 个可见位置的跨页注意力

* 相对 bb28674，F32 分页有序注意力在至少 64 行时借用未完成的输出尾部保存分数。按指令集和工作线程数预留完整分数组，两个工作线程分别写入互不重叠的输出与分数。两组索引在 x86‑64 共占 32 KiB。最大长度、宽指令和双线程同时出现时，预留分数需要 32 行输出。前缀按整个查询块向下对齐，返回后逐头对计算剩余全部行，覆盖临时内容。单行解码和超过 2048 的上下文保留原分派。
* 独立程序先核对 14 种形状的两种指令集和两种线程数，再固定三个 CPU 组合，每组每种形状交替测五对，测量时无本地编译和其他模型进程。表中为 360 对墙钟耗时比的分组中位数。分母是同版本的逐页头对计算，未包含投影和排队。

| 已有位置 / 行 / 页长 | AVX2 单线程 | AVX2 双线程 | AVX‑512 单线程 | AVX‑512 双线程 |
| --- | ---: | ---: | ---: | ---: |
| 449 / 64 / 16 | 0.460 | 0.554 | 0.333 | 0.473 |
| 896 / 128 / 16 | 0.472 | 0.461 | 0.317 | 0.334 |
| 960 / 64 / 32 | 0.553 | 0.549 | 0.401 | 0.439 |
| 1024 / 97 / 16 | 0.484 | 0.536 | 0.309 | 0.427 |
| 1920 / 128 / 16 | 0.500 | 0.466 | 0.278 | 0.427 |
| 1984 / 64 / 16 | 0.552 | 0.650 | 0.390 | 0.674 |

* CPU、SIMD、运行时和 CLI 发布版 264 项通过，45 项默认忽略。单独运行分页探针，与标量逐位相同。新增测试覆盖 63/64 行、非完整查询块、未来 NaN、2048/2049 的可见边界和工作区上限。Clippy、无 SIMD、wasm32 与格式检查通过。

* 校准 Q4_0 文件 5ab343f758ea 用两线程、16 token 页和 128 行分块回放。AVX2 与 AVX‑512 在 26、256、2048 位置分别处理 703、6913、55297 行分页查询。每组 9 个位置的全词表 logits 摘要、8 个生成 token、28 层 KV 摘要和实际 KV 分配均与 c4bf3a2 的同指令集连续 KV 相同。分页路径在预填充后保留 208、2048、32768 字节工作区，连续路径在预填充后为零。

### 46a73e3 的 AVX2 同文件对照和 bb28674 的原生 AMX

* [46a73e3 的 AVX2 严格扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52462338199) 复算参考 18120471455 与产物 18121781308。256 题两种计分为 174、183，8192 个预测位置的困惑度为 61.863607，参考比 1.127081，均通过。
* [bb28674 F16 KV](https://github.com/aiqubits/quantinfer/actions/runs/52463845943) 按对应提交复核产物 18120987423。EPYC 9V45 上四份质量记录和独立进程配对均通过，驻留内存比 0.9181、解码耗时比 1.0112，首字耗时增加 15.44%。[内存专项](https://github.com/aiqubits/quantinfer/actions/runs/52463818465) 的 18122055276 包含 AVX2 单线程 12 份记录，计划、实际分配、逐层状态与独立参考均通过，最大误差 0.00009251。
* [46a73e3 严格 Q4_0](https://github.com/aiqubits/quantinfer/actions/runs/52462333267) 在 Xeon 6973P‑C 上限定双方 AVX2，使用对应提交的脚本重放产物 18120382919 的 78 份原始记录。所有生成 token 一致。26 单双线程以及 2048 双线程生成 8 和 128 个 token 均通过，首字比分别为 0.897、0.944、1.052、1.064。256 两组首字比为 1.113、1.173，均超过 1.10，双线程测量还存在离散度超限。六组解码吞吐比为 1.350～2.695。256 双线程单独追踪中投影占预填充的 90.9%，GQA 占 4.8%。
* [46a73e3 标准质量](https://github.com/aiqubits/quantinfer/actions/runs/52463344427) 的参考 18121061117 和产物 18119349397 已复算。同一份 5ab343f758ea、AVX‑512 单线程，两条路径 PIQA 均为 23/32、归一化 22/32。严格路径与 VNNI 在线组合的困惑度分别为 59.64171 和 60.21015，参考比为 1.13925 与 1.15010。整机 AMX 作业前两次均缺少 amx_tile。
* [bb28674 原生 AMX 作业](https://github.com/aiqubits/quantinfer/actions/runs/52463808225/job/162298936294) 的单矩阵和线程池各命中两个面板，单、双线程的分组投影各命中六个面板，VNNI 回退均为零。分别复算 24 面板的九对原始时间，AMX 与 VNNI 的逐对耗时比中位数为 0.9552 和 0.8998，分别有 9 对和 8 对更快。整模型性能单独验收。

### 分开保留逐组计时和独立状态复核

* [1efc44b 强制 AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52464889956) 在 EPYC 7763 上测完全部五组。使用该版驱动重放产物 18121676788 的 40 份原始记录，检查两侧构建、指数扫描、命令行和实际 ISA。26 双线程的基线解码时间和吞吐最大最小比均为 1.2757，超出限制。26 单线程、256 单双线程和 2048 双线程首字比分别为 0.9857、0.9756、0.9671、0.9394。2048 的中位数由 24628.76 降至 23136.48 毫秒，相对 2e2af4f 仅降低 6.06%，未达到 15%。该轮没有状态快照，未通过验收。
* 旧流程因计时步骤返回非零而跳过两侧独立回放。现在完整采样、再次核对权重清单并记录结束主机后，计时失败也会运行两个探针。已拒绝组不再读取其中声明的文件路径。复核其余各组的分派和原始数据，检查两侧输出和完整 logits 与 KV 摘要。失败时记录每组错误或复算比值以及两份探针摘要，保持任务失败。没有改变基线、阈值、重试次数或触发条件。
* 新增测试使一个短输入基线样本翻倍，确认报告保留 2048 的独立比值、两侧状态摘要和非零退出码，再篡改最后一层 KV 确认仍会报错。配对专项 16 项和全部 benches 160 项通过，actionlint 通过。

### 线上验收复核

* [8a50b70 负载矩阵](https://github.com/aiqubits/quantinfer/actions/runs/52456329728) 的 8 个归档按源提交重放，所得 15 种产物、19 组负载及 K 格式质量与汇总产物 18121393239 一致。相对 3c591e6，最高首字比 0.7917，最低解码吞吐比 1.5209，最高峰值 RSS 比 1.0005。该矩阵使用内部基线。
* [46a73e3 原生 AMX](https://github.com/aiqubits/quantinfer/actions/runs/52463344427/job/162302153734) 第三次获得 Xeon 6975P-C。校准 5ab343f758ea、动态 Q8 和在线注意力与 llama.cpp 0ec4027 配对，每组五对。按源提交重放 18121846656 的 78 份记录，六组完整请求均通过，生成 token 全部一致。26 单双线程、256 单双线程和 2048 双线程生成 8、128 个 token 的首字比分别为 0.741、0.848、0.663、0.766、0.621、0.626，解码吞吐比为 1.304～2.784。计时含预热的 36 份 QuantInfer 记录中，26 输入未用 AMX，256 和 2048 输入分别每次命中 3136 和 25088 个面板。[18becb7 CI](https://github.com/aiqubits/quantinfer/actions/runs/52465675728/job/162305046766) 无 AMX，已验证回退。
* [bb28674 的 16 token 分页](https://github.com/aiqubits/quantinfer/actions/runs/52463812696) 核验产物 18121192089。连续 72 轮、分页 70 轮，取共同 70 轮重算。分页侧 300.84 秒、四路共 280 次请求、70 次断连。吞吐、首字 P95 与逐 token P95 比分别为 0.9754、1.0498、1.1207。RSS、配额回收、512 token 流内重载和性能门槛均通过。
* [bb28674 Q8_0 KV](https://github.com/aiqubits/quantinfer/actions/runs/52463851280) 产物 18121489298 中四份质量记录和 EOS 通过。EPYC 7763 独立进程配对重算的首字、解码耗时、峰值与常驻 RSS 比为 0.9571、0.9410、0.8458、0.8394。F32 参考解码耗时和吞吐的最大最小比均为 1.2759，稳定性未通过。

### 多 NUMA 的物理核和插槽核对

* 有固定线程数的服务采样在计时窗口前后读取所有服务 CPU、客户端 CPU 和 IMC 代表 CPU 的节点归属、物理插槽及 SMT 兄弟集合。两次读取必须一致，拓扑读取不计入计时。正常单机服务的命令和触发条件不变。
* 新的配对报告要求每个节点每一阶段都有完整拓扑。回放验证两侧和各轮拓扑相同，选定的服务核和客户端核互不共用物理核，副本间的物理核集合无交集。启用带宽时，服务与客户端所在插槽、代表 CPU 插槽和记录的 IMC 事件插槽必须相符。未分配给服务的兄弟线程可用作 PMU 代表。旧版缺少拓扑的回放不计入这项硬件验收。
* 31 项服务离线测试和全部 42 项 Python 一致性测试通过。覆盖跨节点兄弟重叠、拓扑中途变更、缺少代表 CPU、插槽不符、错误节点、零散和重复的兄弟列表。Xeon 8370C 本地实读 CPU 0、1、2 的三个兄弟集合并回放。进程的内存节点仅允许 0，未发现 IMC 计数器。多节点服务的带宽、扩展效率和尾延迟仍待实机测量。
* [18becb7 的 64 token 分页](https://github.com/aiqubits/quantinfer/actions/runs/52465679668) 产物 18121662868 的连续和分页各 60 轮。分页 303.52 秒，240 请求、60 次断连、四路并发，512 token 流内重载、RSS 和配额回收均通过。重算分页与连续的吞吐比 1.0017、首字 P95 比 0.9743、逐 token P95 比 0.9888。这组是单机对照。

### HTTP 双方的请求时间窗

* 两个服务器使用同一客户端的单调时钟，以纳秒记录每批起止、每条请求开始、请求体发送完毕及读完响应的时间。首字和逐 token 延迟仍只取 SSE 的输出 token 到达时间。重算批耗时并核对预热与五对样本的执行次序，单路请求必须不重叠。四路要求全部请求体在最早一条流收到最后一个 token 之前发出。客户端窗口用来核对并发，服务端实际合批仍由独立计数器检查。
* 17 项 HTTP 对标测试和全部 162 项 benches 测试通过。覆盖相邻批次重叠、批耗时与实测时间不符、串行流交叠、并发发送太晚、发送或完成时间与 token 到达不符、缺失或非整数时间。用本地 HTTP 模拟两侧 SSE，单路和四路各 48 条流通过时间窗重算。该测试只核对客户端和协议。过往产物需用产出时的源码重放。

### 62ab0a6 严格 AVX2 整模型增量

* [Xeon 6975P-C 配对](https://github.com/aiqubits/quantinfer/actions/runs/52467530662) 的 18122389126 在本地按源提交复算。两侧均强制 AVX2，glibc 2.43。五组原始计时、稳定性、输出、构建和指数扫描均通过。双线程 26、256、2048 输入分别核对 9 份全词表 logits 和 28 层 KV 摘要，逐位相同。
* 相对 2e2af4f，26 单双、256 单双、2048 双线程的首字比分别为 0.9903、0.9342、0.9849、0.9754、0.9593。2048 首字中位数从 18077.97 降至 17341.43 毫秒，降低 4.07%，未达 15% 目标。该组解码吞吐比 1.0995。五组峰值 RSS 比均不高于 1.0003，KV 和工作区分配均相同。

### 校准 Q4_0 VNNI 的非整八行输入

* 相对 4ce492b，显式动态 Q8 激活的 AVX‑512 VNNI 在深度 1024、2048、3072 时可把完整八行与一至四行的尾块组合。单线程至少一块，双线程至少三块，26 行从六次四行和一次两行变为三次八行和一次两行。余五至七行仍按四行切分。只知道行数的调用方、AVX2、严格浮点、Q8_0 权重、其他深度和更多线程保留原调度。完整的八行倍数仍按每线程至少一块的规则处理。
* Xeon 8370C，校准 GGUF 5ab343f758ea，选层 0、5、10、15、20、25 的投影与固定合成激活。保留原有权重布局。三组绑核分别测一至两线程，先核对完整输出位型。单矩阵比较每次轮换四行与八行的执行次序。单线程 20 种行数共 3000 对，19 种更快，25 行为 1.004。双线程覆盖新分派的 12 种行数共 1680 对，中位耗时比 0.684～0.948。双线程 18、19 行的单矩阵比为 1.056 和 1.052，保留细粒度分工。
* 再按一层的七个投影组合，QKV 和 Gate/Up 各成组，O 和 Down 独立。每轮按两种相反顺序各测一次，以下是八行加尾块与四行的每轮墙钟总和之比的中位数。26 行每种线程数 72 轮，其余各 24 轮。26 行在单、双线程下分别有 54 和 53 轮更快。该探针复用预先量化的输入，不含注意力、采样或模型加载。

| 行数 | 单线程 | 双线程 |
| ---: | ---: | ---: |
| 25 | 0.7973 | 0.8663 |
| 26 | 0.8321 | 0.8226 |
| 27 | 0.8476 | 0.8449 |
| 28 | 0.8742 | 0.8619 |
| 34 | 0.8719 | 0.8758 |
| 66 | 0.8448 | 0.9087 |

* 发布模式 CPU 和 SIMD 单测 62 与 89 项通过，默认跳过 31 项。另跑 `vnni_tile_probe`，八组完整输出位型相同。26 行的 1024×1024、1024×3072、2048×1024、3072×1024 各 15 对，八行加尾块相对四行的耗时比中位数为 0.794、0.800、0.814、0.658。原已使用八行的 8×1024×1024 比为 1.161，该形状分派没有变化。Clippy 零警告、格式和 wasm32 编译检查通过。
* 双线程真实模型 5ab343f758ea，128 行分块，有序注意力，26、256、2048 输入分别命中 196、392、3136 次 VNNI 预填充投影，严格投影均为零。与 4ce492b 对照，每组 8 个生成 token、9 份完整 logits 摘要、28 层 K/V 摘要、缓存和工作区分配全部一致，两份探针报告的 SHA‑256 均为 `0d747a0f840c9c8db052d2db8c5b6133db3e90c21b9137c92a95363b47f33ab3`。本次复核不计入严格 Q4_0 的首字增量目标。

### 未采用的全局权重对齐与服务回放

* 另测对 Q4_0 和 Q8_0 全部输出面板使用 64 字节对齐。Q4_0 六层 42 个真实投影、严格与整数两种模式、两种 ISA、单双线程和 1、128 行共 25200 对。单线程 VNNI 的解码投影每轮总耗时比中位数为 0.8857，双线程严格 AVX2 为 1.0476。两种 ISA 及两条算术路径在 26、256、2048 输入的生成、9 份 logits 和 28 层 KV、保留容量及工作区与各自对照一致。
* 双线程 26 输入、12 次解码的整模型试验，进程启动顺序相反的两轮各预热一次、实测七次。VNNI 解码耗时比分别为 0.954、0.890，严格 AVX2 为 1.081、0.845。单进程内耗时最大最小比最高超过 2，收益不稳。未改变公共类型、分配对齐和 AMX 接口。
* [9fd041a 单机分页服务](https://github.com/aiqubits/quantinfer/actions/runs/52468232204) 已重放产物 18123960096。32 token 页，连续与分页各 131 轮。分页侧 302.32 秒、524 请求、131 断连、四路并发。吞吐、首字 P95 和逐 token P95 比为 0.9981、1.0129、1.0043，RSS、配额回收及 512 token 流内重载均通过。

### 4ce492b 严格 Q4_0 的 HTTP 回放

* [单核短输入对标](https://github.com/aiqubits/quantinfer/actions/runs/52469231244) 的产物 18122584367 在本地核对脚本摘要和源码提交，按客户端共同时间轴复算预热及五对交替采样，生成结果相同。Xeon Platinum 8573C，服务在 CPU 0，客户端在 CPU 2。双方使用同一份 0d9f499a861a，llama.cpp 为 0ec4027。
* 下表给出 QuantInfer 与 llama.cpp 的比值。四组吞吐比均高于 0.90，逐 token P95 均低于 1.15。各批服务核的抢占时间占比均为零。256 输入单路的首字 P95 为 2934.36 和 2290.56 毫秒，超过 1.15 上限，整体未通过。

| 输入 | 并发 | 吞吐 | 首字 P95 | 逐 token P95 |
| ---: | ---: | ---: | ---: | ---: |
| 26 | 1 | 1.479 | 1.035 | 0.501 |
| 26 | 4 | 1.221 | 1.004 | 0.796 |
| 256 | 1 | 0.908 | 1.281 | 0.540 |
| 256 | 4 | 0.947 | 1.078 | 1.128 |

### 81263da 的公开任务复验

* [标准质量配对](https://github.com/aiqubits/quantinfer/actions/runs/52471952776) 的参考 18122724169 与产物 18124805779 已核对提交、参考文件摘要和配对条件。同一份 5ab343f758ea，单线程 AVX‑512。严格与 VNNI 在线组合在 PIQA 均答对 23/32，归一化均为 22/32，1024 个位置的困惑度为 59.64171 和 60.21015，均通过。候选命中 20384 次 VNNI 投影和 68320 行在线查询。该结果仅覆盖余一至四行的版本。
* [Q8_0 KV 独立进程复测](https://github.com/aiqubits/quantinfer/actions/runs/52471958533) 在 Xeon 6973P‑C 上通过。产物 18124112963 的源码、独立参考、协议和每次进程的原始记录均已核对。四项质量、存储核算和英文 EOS 通过。相对 F32 KV，常驻 RSS 比 0.8394，峰值 RSS 比 0.8457，解码耗时比 0.9548，首字耗时比 1.0390。F32 与 Q8_0 解码时间最大最小比分别为 1.0231、1.0049。本次结果独立记录，保留 bb28674 的基线波动失败。

### VNNI 五至七行内核与双线程尾块分工

* 接续 81263da。AVX‑512 VNNI 的 Q4_0 × 动态 Q8 路径对五至七行交错执行独立的整数点积，同一组权重只需解包一次。保留零点校正、逐块缩放和有序浮点累加。仍限深度 1024、2048、3072，单线程输入至少八行，双线程至少 24 行。整八行调度、余一至四行、Q8_0 权重、AVX2 和严格路径不变。
* Xeon 8370C，沿用 5ab343f758ea 的六层权重、固定激活、三组 CPU 亲和与交替顺序。最初把双线程 39 行直接分成五块，单矩阵首轮墙钟中位比 1.194，增加 330 对复测仍为 1.007。改为先对半分配行数，再算每线程所需的最少块数，39 行按 7、7、7、7、7、4 切分。37～39、53～55 行以此分工各 330 对，相对四行的中位比分别为 0.883、0.879、0.951、0.870、0.857、0.930。21 和 23 行固定八行在双线程首轮分别为 1.041、1.050，短输入保留原调度。
* 新分派的单矩阵单线程共 18 种行数、2370 对，各行数合并五种形状后的中位比为 0.596～0.921。双线程直接用八行的九种行数共 1035 对，范围 0.707～0.870。再按一层的七个投影组合交替先后顺序，每轮各测两次。单线程 15 种行数共 432 轮，各行数的墙钟中位比为 0.718～0.904，双线程 14 种行数共 450 轮，范围 0.782～0.942。下表每格 36 轮，分母为四行方案。输入已预先量化，未计入注意力及采样开销。

| 行数 | 单线程 | 双线程 |
| ---: | ---: | ---: |
| 29 | 0.8374 | 0.8016 |
| 30 | 0.8212 | 0.8438 |
| 31 | 0.7856 | 0.7888 |

* 另用实际调度函数对照固定四行，从 13 到 127 行选取 27 种形状，单、双线程各取第 0、5、10、15、20、25 层的投影权重。合计 324 组，每组七个投影的全部输出均为有限值且逐位相同。该轮包含未改动调度的短输入，不计时。
* 发布模式 CPU 与 SIMD 共 151 项通过，31 项默认跳过。另跑 `vnni_tile_probe`，每轮 20 种尺寸，各 15 对，全部输出逐位一致。29～31 行合成输入中，首轮 31×1024×1024 比为 1.102，其余 11 组较快。三个核分别绑核复测，取各核配对比中位数的中位数，31 行为 0.912，29 行为 1.026，其余均小于 1。再对同尺寸 K/V 的六层真实权重交替测量，各行数 720 对，29、30、31 行墙钟比中位数分别为 0.7672、0.7936、0.7946，每核分别统计均低于 1。格式、Clippy 零警告及 wasm32 编译通过。
* 与 81263da 在同一份校准模型上复核。对 2048 输入取前 29、254、2047 个 token，双线程、128 行分块，分别命中 196、392、3136 次 VNNI 预填充投影。另对前 39、55、70 个 token 各核对 196 次投影。两组均未回退到严格投影。每例的 8 个生成 token、9 次完整 logits 和全部 28 层 K/V 的 SHA‑256、缓存及工作区分配均与基准一致。两份探针结果的 SHA‑256 分别为 `2d6570c701759fcde3c04440d88107edea5a00b08dca727ec6998ad6f4b4a98c` 和 `d6c09237e124f611f8a473d91f3c9aad4c34572ed398f29b6e676797988d7e0d`。未据此认定整机性能通过。

### 81263da 的同文件 CPU 和 HTTP 独立回放

* [VNNI 在线组合](https://github.com/aiqubits/quantinfer/actions/runs/52471952776) 对比固定的 llama.cpp 0ec4027。两份报告的控制与候选摘要都指向公开质量产物 18124805779，使用 5ab343f758ea。该组合显式启用动态 Q8 和在线注意力。以下结果不计入严格 Q4_0 的增量验收。
* 单请求产物 18125406342，EPYC 9V45。核对 78 份记录，包括每组预热、五对计时和独立追踪。六组输出 token、稳定性和全请求门槛都通过。下表为 QuantInfer 相对参考的比值。

| 输入 | 线程 | 输出 | 首字耗时 | 解码吞吐 | 全请求耗时 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 26 | 1 | 8 | 0.4642 | 2.3208 | 0.4419 |
| 26 | 2 | 8 | 0.5852 | 1.8539 | 0.5512 |
| 256 | 1 | 8 | 0.5060 | 2.2151 | 0.4916 |
| 256 | 2 | 8 | 0.5885 | 1.7950 | 0.5801 |
| 2048 | 2 | 8 | 0.5803 | 2.4330 | 0.5678 |
| 2048 | 2 | 128 | 0.5870 | 2.4925 | 0.4707 |

* HTTP 产物 18125555848，Xeon Platinum 8573C，服务在 CPU 0，客户端在 CPU 2。按 26、256 输入各一、四路顺序复算时间窗与五对采样。吞吐比分别为 2.197、2.269、2.384、2.687。首字 P95 比为 0.400、0.397、0.399、0.335，逐 token P95 比为 0.482、0.447、0.518、0.406，四组均通过。

### 有序 F32 注意力的非整八行续写

* 相对 7dd7c7c。AVX‑512 在 128 个可见位置起，遇到未按八行对齐的输入时，先完成所有八行块，复用同一分数区处理余下的完整四行块，最后零到三行沿用原单查询内核。32～63 行只扩展至 256 个可见位置，64～127 行扩展至 2048 个位置。较长或更小的非整块、已对齐的输入、AVX2、紧凑 KV 和在线注意力均保留原分派。
* 新路径在 512 个可见位置以下用每线程最多 32 KiB 的栈分数，长前缀使用已有的分组分数预算。把原有双线程分界向下取整到八行，第一段需存分数的键数不增加，第二段结束位置不变。只有后一段可能需要一个四行块。单独统计八行块行数，四行尾块只计入完整行总数。更新了配对验收的逐层计数，保留旧基准的分派规则，并拒绝新报告中总行数正确但内核行数错误的情形。
* 在 Xeon 8370C 上，独立编译相同的分区函数，比较宽、窄两种调度。合成 F32 查询和 KV，单、双线程，CPU 亲和分别为 0+1、1+2、0+2，每轮交替先后顺序，核对有序块输出和工作区上界。首轮每种线程数 17 种形状共 522 对，补测每种线程数 18 种形状共 972 对。384 个历史位置加 37 行时，候选耗时比首轮单、双线程为 1.050、1.033，补测为 0.849、0.935。220 加 37 行双线程补测为 1.004。该范围只够一组宽分数，保留旧调度。
* 以下统计最终选择的形状，耗时比为候选相对原四行内核。每个形状先取配对墙钟比的中位数。低于 512 个可见位置时每形状首轮 36 对，其他 18 对，补测均为 54 对。没有形状增加分数工作区。固定的 2048 输入、128 行分块没有非整八行块，因此这项改动不计入严格首字增量门槛。

| 测试 | 线程 | 形状 | 对数 | 各形状耗时比范围 |
| --- | ---: | ---: | ---: | ---: |
| 首轮 | 1 | 16 | 486 | 0.5292～0.8681 |
| 首轮 | 2 | 16 | 486 | 0.5904～0.9458 |
| 补测 | 1 | 7 | 378 | 0.7527～0.8649 |
| 补测 | 2 | 7 | 378 | 0.7634～0.9266 |

* 发布版 CPU 和运行时分别通过 62、102 项，默认跳过 36 项。另跑 `gqa_mixed_width_probe`，同一缓存上先逐位比较完整结果，再测包含尾行的运行时调用。下表为 AVX‑512 混合路径与指定 AVX2 的 11 对墙钟耗时比中位数。Clippy 零警告、格式和关闭 SIMD 的编译检查通过。164 项 Python 基准测试通过。

| 起始位置 | 本批行数 | 单线程 | 双线程 |
| ---: | ---: | ---: | ---: |
| 128 | 37 | 0.7663 | 0.9138 |
| 128 | 126 | 0.6695 | 0.8933 |
| 384 | 127 | 0.7886 | 0.7679 |
| 448 | 67 | 0.7941 | 0.8289 |
| 896 | 119 | 0.7319 | 0.7668 |
| 1920 | 127 | 0.7818 | 0.8074 |

* 双线程、AVX‑512、严格 Q4_0、同一份校准模型 5ab343f758ea，按 128 行分块。对 2048 输入取前 165、254、511、2047 个 token。新旧预填充未命中 VNNI，完整分块查询总行数依次为 4428、6804、13716、55188。八行宽分块从 3456、3456、10368、51840 增至 4320、6696、13608、55080，与独立的 Python 计数一致。逐例核对 8 个生成 token、9 次完整 logits 和全部 28 层 K/V 摘要、缓存分配和保留工作区，前后报告逐字节一致，SHA‑256 均为 `d7bf15a938f5f2b063acb05bc4b92bf1e437847d9a26a89323067aa3da64ff73`。
* 另试把分组值归约的部分和从实际输出移至连续栈缓冲区，每行填充 0 或 16 个 F32。两路指令集各七种形状、每形状 36 轮，先逐位对照再交替三种实现的执行次序。AVX2 的两种候选最慢中位比分别为 1.118 和 1.050，AVX‑512 为 1.026 和 1.030。未采用。

### 7dd7c7c 的扩展任务及 a1d15f8 的内存复核

* [7dd7c7c 校准 Q4_0](https://github.com/aiqubits/quantinfer/actions/runs/52474758245) 前两次分配的机器不支持所需 VNNI，第三次完成。复算参考 18124413440 与产物 18126957746，核对源提交、参考摘要和同一份 5ab343f758ea。AVX‑512 单线程，两条路径都用有序注意力。严格与 VNNI 的 PIQA 均为 174/256，归一化分别为 183/256 和 185/256。8192 个位置的困惑度分别为 61.86361 和 62.15513，相对参考为 1.12708 和 1.13239。候选命中 163072 次 VNNI 投影，扩展配对通过。该版常规 CI 通过，模型一致性和校准量化运行取消。
* [a1d15f8 内存审计](https://github.com/aiqubits/quantinfer/actions/runs/52477925457) 的产物 18125818586 已核对源码、模型及参考摘要。原生 F32 权重和 KV，AVX‑512 单线程，26 输入按 26、7、1 行，2048 输入按 32、64、128 行，各测两次。12 次申请峰值均在预算内，同输入的 28 层 KV 摘要一致，最大 logits 误差 0.00008488。2048 输入各组保留 470679552 字节。按 128 行时峰值 477561056 字节，计划 483496960 字节。该组使用整块，未计作非整八行 Q4_0 的性能证据。
* 另在本机试过把有序注意力的多个连续键块交给同一对查询，再换查询组。三个核轮流执行，AVX2 与 AVX‑512 各五种前缀、每核每种 12 组，输出逐位一致。每批四块的 AVX‑512 耗时比为 0.928～1.087，每批十六块为 0.910～1.091，均有回退，保留原调度。

### 固定模型的 HTTP 指令集对照

* `quantinfer-server --cpu-isa avx2` 或 `--cpu-isa avx512` 对固定 `--model` 生效。启动时检查本机与构建支持。注册表、Studio、默认自动选择和显式 Q8 开关保持原有语义。严格 Q4_0 完成投影后按实际内核宽度统计 AVX‑512 次数，八通道次数可由严格总数减去该值。动态量化的 AVX2 计数独立保留。
* 在 `llama-cpu.yml` 的 `service_only=true` 模式下，严格 Q4_0 现在可以选 `avx2_only` 或 `require_avx512`。用同目录的特性探针核对 llama.cpp，要求它和服务链接同一个 GGML CPU 动态库。对每次预热和五对实测复核全部严格投影的宽度与总数，不改变线程、上下文、并发、生成序列及性能门槛。既有未限定宽度的报告仍可回放，不可用于限定宽度验收。
* 复算 18122584367 和 18125555848，前者仍未通过，后者通过。分别要求 AVX2 和 AVX‑512 时均按预期拒绝这两份旧报告。使用本机已有限定 AVX2 的 GGML 库验证特性检测，另检查 13 组工作流参数。166 项基准脚本测试、62 项 CPU 后端测试、8 项服务测试和 31 项服务一致性脚本测试通过。严格 Clippy 与未启用 SIMD 的服务编译检查通过。
* 本机在 CPU 1 单独启动各宽度的发布服务，使用校准 GGUF 5ab343f758ea 和同一组结束符屏蔽。26 与 256 输入各发一个请求，两个服务返回的八个 token 逐个相同。两种长度各有 1568、1759 次严格投影。AVX2 服务的宽内核计数均为零，AVX‑512 服务分别为 1568 和 1759。两侧 VNNI、AVX2 整数投影和在线注意力命中均为零。该检查验证分派与输出，跨框架五对服务性能另验。

### 常驻 F32 权重的 AVX‑512 短投影

* 相对 f73fb26，按单个工作线程收到的整次投影行数分派。9～12 行时每次加载两个 16 列面板，每个深度片只遍历一次，保留 18～24 个有序累加器。严格路径分开乘加，显式 FMA 仍按原顺序做单次舍入。未增加激活重排和临时分配。单行解码、其余行数、AVX2 和 K 系列不切换算法。
* 本机 Xeon 8370C。先试将所有 1～12 行尾部各自合并，64 行在部分 K 格式上出现回退。再限制到 26 行以内的 9～12 行尾部，K 系列 12 行的 15 种形状中仅 5 个更快。仅给 F32 启用时，完整投影 22～25 行收益也不稳定。最终只改完整 9～12 行，新增错开一个浮点数的输出和两端保护值检查。89 项 SIMD 发布测试通过，10 项默认忽略，严格 Clippy 通过。
* 两版源码在同一探针交替执行，先预热，再按 ABBA 和 BAAB 轮换，用线程 CPU 时间计算耗时比。合成输入按行数、模式和矩阵形状分别取中位数，再对形状取中位数。全宽使用 1024×1024、1024×2048、1024×3072、2048×1024、3072×1024。另按双线程分工把输出列减半，单独测量每个工作线程的尺寸。
* 全宽组共 4936 组，含 13、22～26、64、128 行对照。9～12 行严格和 FMA 共 40 个形状，38 个比值小于 1，四种行数的中位比为 0.897、0.855、0.803、0.915。严格 12 行的 1024×2048、3072×1024 分别为 1.002、1.069，各另测 156 组为 0.962、0.908。半宽含 13 行对照和这两项复测共 3912 组。半宽目标 40 个中 38 个低于 1，四种行数中位比为 0.825、0.780、0.804、0.872，最慢比为 1.012。
* 已按清单核对官方 `model.safetensors` 的 SHA‑256（f47f71177f32）。取全部 28 层 196 个 BF16 投影，精确展开为 F32 面板，使用固定种子的合成激活。对每个投影、行数和模式预热后测三组正反序，共 7056 组。每个输出元素均有限且逐位一致。先取每个投影的三组比值中位数，再取 196 个投影的中位数。括号内为比值低于 1 的投影数。

| 行数 | 严格 | FMA |
| ---: | ---: | ---: |
| 9 | 0.88673（127） | 0.89135（122） |
| 10 | 0.94639（118） | 0.90213（125） |
| 11 | 0.88636（121） | 0.77666（163） |
| 12 | 0.90911（126） | 0.86589（131） |
| 13，对照 | 0.99288（98） | 1.01569（95） |
| 26，对照 | 0.98694（104） | 1.00862（95） |

共享主机存在抢占，部分测试与编译重叠。对照行调度未变，FMA 略慢。整模型质量和长短请求回归需独立确认。现有 26、256、2048 整块对标不能证明 9～12 行短投影的端到端收益。

### 每轮合批与服务配对的共同区间

* 相对 7d80b03，连续、分页和多 NUMA 报告都按轮复核服务端实际生成 token、合批步数及参与序列数的增量。三个请求各收到八个 token，一个流在首个 token 后断连。客户端每轮实际收到 25 个，后端可能已经生成 25～32 个。每次合批包含 2～4 个序列，本轮参与合批的序列次数不得超过生成量。允许单轮串行，但用于比较的共同轮次内必须有合批，分页组在该区间内必须实际执行分页注意力。
* 34 项离线测试通过，包含计数缺失、倒退、超量、只有未配对的末轮合批或命中分页等负例。回放 11 份真实报告的 21 次压测，涵盖 1675 轮、6700 个请求，实际生成 43550 个 token。10 组连续与分页对照的复算结果与原报告完全相同。多 NUMA 的离线回放不计跨节点实机通过。
* [f73fb26 服务压测](https://github.com/aiqubits/quantinfer/actions/runs/52482872215) 产物 18128443754，已核对源码和参考摘要。单实例连续 KV 持续 302.0 秒，四路 133 轮共 532 个请求及 133 次断连，全部释放，末五轮 RSS 中位数 675804 KiB。热重载失败后原模型可用，成功切换后旧流仍逐个匹配 512 个 token，新别名生效并拒绝已移除的别名。

### f73fb26 严格 HTTP 与 a1d15f8 的负载复核

* [双方限定 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52482886229)，产物 18130250041。EPYC 9V74，服务在 CPU 0，客户端在 CPU 2。相同 GGUF 0d9f499a861a 和 llama.cpp 0ec4027。逐组复核预热与五对正式测量的分派、生成结果和客户端计时。四组输出一致。下表均为 QuantInfer 除以同机参考，吞吐下限 0.90，两项延迟上限均为 1.15。

| 输入 | 并发 | 吞吐比 | 首字 P95 比 | 后续 token P95 比 | 结论 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 26 | 1 | 1.108 | 1.101 | 0.617 | 通过 |
| 26 | 4 | 1.017 | 1.193 | 0.933 | 首字超限 |
| 256 | 1 | 0.758 | 1.451 | 0.752 | 吞吐和首字未达标 |
| 256 | 4 | 0.801 | 1.263 | 1.309 | 三项未达标 |

* [a1d15f8 负载矩阵](https://github.com/aiqubits/quantinfer/actions/runs/52477932262) 四个分组共 15 份产物及 19 组负载复算通过，逐项与汇总产物 18129465450 一致。Q4_K 和 Q6_K 各有标量、AVX2、AVX‑512 共 12 组数值报告，Q5_K 为标量及 AVX2 共 8 组。未将缺少的 Q5_K AVX‑512 计入。
* 本机另试严格 Q4_0 AVX‑512 按两组行分别归约奇数分量，或分别归约全部分量。五种合成矩阵、6～8 行、三个逻辑核各交替测 65 轮，首次核对输出逐位一致。八行的五种形状取各核耗时比的中位数，前者为 1.020～1.164，后者为 1.465～1.604。保留原内核。

### f73fb26 限定 AVX2 的服务与 a77f528 分页验收

* [f73fb26 HTTP](https://github.com/aiqubits/quantinfer/actions/runs/52482878873)，产物 18128823007，Xeon 8573C，服务 CPU 0，客户端 CPU 2。双方限定 AVX2，使用相同 GGUF 0d9f499a861a 和 llama.cpp 0ec4027。核对脚本、源码、运行指令集和每次实际投影，重新计算预热及五对正式请求。下列吞吐、首字和后续 token P95 比值均以同机参考为分母。输出相同，四组通过，256 单路首字非常接近 1.15 上限。另一台 EPYC 上的 AVX‑512 结果单独保留。

| 输入 | 并发 | 吞吐比 | 首字 P95 比 | 后续 token P95 比 |
| ---: | ---: | ---: | ---: | ---: |
| 26 | 1 | 1.239 | 1.011 | 0.677 |
| 26 | 4 | 1.095 | 1.000 | 0.905 |
| 256 | 1 | 0.935 | 1.149 | 0.695 |
| 256 | 4 | 0.962 | 1.034 | 1.093 |

* [a77f528 单实例四路压测](https://github.com/aiqubits/quantinfer/actions/runs/52485322675)，产物 18129423385。复核源码、驱动和参考摘要，逐轮重建合批次数、生成量、分页命中、内存和流延迟。连续 KV 和 32 token 页分别持续 301.97 和 302.16 秒，各 84 轮、336 个请求、84 次断连，合批 682 和 680 步。末五轮 RSS 中位数为 673628 和 672820 KiB。分页相对连续的交付吞吐、首字 P95 和后续 token P95 比为 0.9994、0.9992、0.9963。预留均清空，重载时的旧流逐位匹配 512 个 token，三项门槛均通过。该次未运行跨 NUMA 服务。

### 7d80b03 的严格与显式 FMA 常驻 F32 整模型复核

* [标准质量和 FMA 对照](https://github.com/aiqubits/quantinfer/actions/runs/52483694645) 产物 18129955081、18128088662、18130212439。GGUF 933bedbf059c。AVX‑512 单线程下，严格与显式 FMA 加在线注意力两侧 PIQA 均为 22/32，归一化均为 23/32。1024 个预测位置的困惑度分别为 52.351909 和 52.351900。显式组合在 Xeon 6975P-C 上的六组完整请求全部通过。
* [严格 F32 AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52483689260) 产物 18129594436，Xeon 6973P-C。两份性能报告分别按原始文件复算，包含每组预热、五对计时和单独追踪。两种配置的生成均与各自的 llama.cpp 0ec4027 相同。严格 F32 六组解码均超过 0.95，工作流按解码验收通过。256 输入两组首字和预填充仍超过 1.10，完整请求未达标。不同机器上的两列结果不可直接用于估算 FMA 增益。

| 输入 | 线程 | 输出 | 严格首字比 | 严格解码吞吐比 | FMA 在线首字比 | FMA 在线解码吞吐比 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 26 | 1 | 8 | 0.8996 | 1.2322 | 0.7403 | 1.2359 |
| 26 | 2 | 8 | 0.9430 | 0.9793 | 0.7823 | 1.1708 |
| 256 | 1 | 8 | 1.1192 | 1.2647 | 0.8397 | 1.2930 |
| 256 | 2 | 8 | 1.1462 | 1.0743 | 0.9086 | 1.2119 |
| 2048 | 2 | 8 | 0.9801 | 1.8901 | 0.7713 | 1.8551 |
| 2048 | 2 | 128 | 0.9854 | 1.8408 | 0.7758 | 1.8744 |

* 逐个比对 12 份独立算子追踪与报告中的计时。严格 F32 在 256 输入单、双线程时，七个投影共占预填充算子总时间的 93.07%、91.18%，GQA 占 3.89%、4.25%。2048 输入双线程生成八个 token 时对应 72.39% 和 24.04%。本轮的 9～12 行特化不覆盖这些完整 128 行分块。

### AVX‑512 有序指数和指定指令集的整模型配对

* 对照 a77f528。将指数参数按 ln(2)/16 归约到绝对值小于 0.022 的区间。16 个双精度缩放常量用两个寄存器查表，四次插值的相对误差折算为 F32 小于 0.00005 ulp。按 100 位精度重算了表项和系数。仍在距舍入中点小于 2⁻⁹ ulp、非有限值和区间外使用系统 expf，未核实的 glibc 版本和浮点控制字使用原回退。四个八通道向量共享异常分支，每个向量独立修复。SwiGLU 在完整块按 16 通道先除后乘。AVX2 保留七次式。
* Xeon 8370C，Rust 1.99.1 发布优化，分别固定逻辑核 0、1、2。用同一缓冲区交替正反次序，每组对照、候选各两次，以线程 CPU 时间和之比先取各核中位数，再取跨核中位数。softmax 的 19 个长度覆盖 8～16384 个键，包含屏蔽的异常分数，每个长度每核 51 组，耗时比 0.7407～0.9449。26、128、256、2048 处分别为 0.8736、0.8418、0.8729、0.8308。3072 列 SwiGLU 的八种行数覆盖 1～128，每种每核 51 组，耗时比 0.7188～0.9025，26 和 128 行为 0.7806 和 0.8441。
* 完整有序宽 GQA 另测 16 种形状共 498 组，耗时比 0.8179～1.3313。对短输入和较慢形状换一组数据各核再测 87 组，起点 0 的 24、32、64、128 行分别为 0.9332、0.9740、0.9827、0.9730，起点 200 的 56 行为 1.0266。共享主机波动较大，未计作整模型收益。AVX2 改查表或 gather 的多个候选在 2048 持平或变慢，均未采用。
* 严格常驻 F32 的独立试验将 13 行 32 列主块换成 8 行 48 列，分别按 128、256、512 深度复用。Qwen3 五种投影尺寸各测 64 和 128 行，每核 13 轮，所有结果逐位相同。跨核中位耗时比范围分别为 0.8724～1.1399、0.9000～1.1466、0.8714～1.2463，未采用。再试按深度分块重排激活，13、12、8 行主块包含重排的十组中位耗时比分别为 0.9463～1.1034、0.9301～1.1250、0.9187～1.1372，未采用。
* 发布版 SIMD 单测通过 90 项，10 项默认忽略。包含归约边界、四个向量混合修复、SwiGLU 尾部和屏蔽值检查。Clippy 和独立状态探针编译检查通过，基准脚本通过 169 项测试。
* 新增手动 `ordered-exp-avx512`，与原自动、限定 AVX2 共用固定基线 2e2af4f。两侧 CLI 和状态探针均指定 AVX‑512，回放检查每次预热与计时的参数、实际 ISA 和投影分派。保留原有五组输入、指数扫描、状态、稳定性、内存、解码和 2048 双线程首字比不高于 0.85 的门槛。

### 7fe83f6 指数扫描与服务压力测试的时长和轮数

* 在本机 Xeon 8370C、glibc 2.41 的发布构建中，手动运行 `ordered_exp::tests::all_f32_exp_patterns`，分别遍历 AVX2 和 AVX‑512 的全部 2³² 个 F32 位型，逐位对照系统 expf，两路均通过。[Linux SIMD](https://github.com/aiqubits/quantinfer/actions/runs/52490262550/job/162386348794) 在 glibc 2.43 上两项指数区间扫描均通过。该机器无可用 AMX，单矩阵、线程池和分组投影的 AMX 面板数均为零，单、双线程分组分别使用了三次 VNNI 回退。
* [严格 Q4_0 同文件对标](https://github.com/aiqubits/quantinfer/actions/runs/52490282509) 第一次分配的主机缺少 AVX‑512F，构建前退出，不计性能。第二次使用相同提交和选项，已通过硬件预检。独立的[增量](https://github.com/aiqubits/quantinfer/actions/runs/52490272772)、[HTTP](https://github.com/aiqubits/quantinfer/actions/runs/52490304478) 和[扩展质量](https://github.com/aiqubits/quantinfer/actions/runs/52490292621) 需要分别核验。
* 对每份服务记录重新核对请求的时长和轮数。连续与分页的配对在选择共同轮次前核对两份完整记录，多节点的每个独立及并发副本都须分别达标。36 项离线测试通过。重放 a77f528 产物 18129423385，原参数 300 秒、至少 10 轮复原相同的三个比值。把期望时长提高到 302 秒或把最少轮数提高到 85 都会被拒绝。多 NUMA 实机测量仍缺带宽与尾延迟证据。

### 7fe83f6 严格 Q4_0 模型状态和同文件回放

* 本机 Xeon 8370C，校准 GGUF 5ab343f758ea。用同一探针分别链接 a77f528 和 7fe83f6 的发布库，双线程 AVX‑512、严格投影、F32 KV、128 行分块，取长输入的前 26、127、256、2048 个 token。逐项比对每组 8 个生成 token、9 份全词表有限 logits、28 层完整 K/V 的逐位摘要、工作区和分配字节数。两份 JSON 完全相同，SHA‑256 为 `086ba19870c16ba2765b01303c37b3802d86bc5896e8796a0c55009f4ab7ca8e`。四组实际宽查询行数为 648、3240、6912、55296，无 VNNI 调用。宿主抢占严重，未将这两次单次计时用于验收。
* [AVX‑512 单请求第二次执行](https://github.com/aiqubits/quantinfer/actions/runs/52490282509/attempts/2)，产物 18132317135，EPYC 9V45，GGUF 0d9f499a861a，llama.cpp 0ec4027。逐项复算预热、五对测量及独立追踪。每组 token 相同、计时稳定，解码速度全部达标。六组首字和预填充均超过 1.10，完整请求未通过。表中三个比值以参考为分母，最后两列为 QuantInfer 预填充算子计时占比。

| 输入 | 线程 | 输出 | 首字比 | 解码吞吐比 | 请求耗时比 | 投影 | GQA |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 26 | 1 | 8 | 1.2718 | 1.9876 | 0.7673 | 93.38% | 0.79% |
| 26 | 2 | 8 | 1.3233 | 1.7880 | 0.7791 | 90.15% | 1.24% |
| 256 | 1 | 8 | 1.5647 | 2.0477 | 1.2784 | 94.70% | 3.28% |
| 256 | 2 | 8 | 1.6143 | 1.7490 | 1.2642 | 90.75% | 4.34% |
| 2048 | 2 | 8 | 1.2679 | 2.4483 | 1.1889 | 75.23% | 20.47% |
| 2048 | 2 | 128 | 1.2598 | 2.4103 | 0.7154 | 75.00% | 20.43% |

* [AVX‑512 HTTP](https://github.com/aiqubits/quantinfer/actions/runs/52490304478)，产物 18133280619。Xeon 8573C，服务 CPU 0、客户端 CPU 2，与上表相同的文件和参考版本。重新验证双方指令集、生成序列和五对性能，256 单路吞吐与首字超限，四路后续 token 超限。

| 输入 | 并发 | 吞吐比 | 首字 P95 比 | 后续 token P95 比 |
| ---: | ---: | ---: | ---: | ---: |
| 26 | 1 | 1.435 | 1.090 | 0.504 |
| 26 | 4 | 1.161 | 1.051 | 0.834 |
| 256 | 1 | 0.876 | 1.333 | 0.544 |
| 256 | 4 | 0.904 | 1.137 | 1.186 |

* 另试 AVX‑512 严格 Q4_0 的激活乘积查表。每块为每个输入预先计算与 −8～7 所有有符号值的乘积，按半字节查表并保留归约树。五种投影尺寸各测八行，每核 19 轮，三个逻辑核各自固定。所有输出逐位相同，计入建表和部分和读写，2、4、8 行分组的跨核耗时比范围为 1.522～4.719、1.454～2.421、1.561～2.847，未采用。

### 借用 KV 的默认面板和 AVX‑512 短解码

* `KvElement::head` 可以返回输入的切片，也可以将数据写入临时区。此前默认的八行面板丢弃返回值，借用时读取了未更新的临时区。现在按返回的数组填充对应行，原位解码不需要另一个缓冲区。内置连续 F32 和分页 F32 已覆盖面板方法，F16 和 Q8_0 的头写入临时区。该问题用实现公开接口的借用类型复现。
* 独立发布探针对比相同的连续 F32 数据。固定 32 单元一行、每四个单元引用同一个 128 维头。AVX2 与 AVX‑512 分别用 1～17 个键解码，修正前各有 10 组不一致，修正后均为零。起点 9、8 行宽预填充的 16384 个元素由全部不同变成全部相同。另加借用和原位展开交替的回归测试。
* Linux GNU 的 AVX‑512 单个 KV 头在 32～128 个可见位置时以四路求最大值。连续和分页均在收齐全部可见分数后调用，沿用有序指数、逐键分母和逐元素除法。四组头的长序列、AVX2 及其他区间沿用原实现。31～129 每个长度分别核对首、中、末峰值、带符号零、极小值及负无穷。发布版 SIMD 92 项通过、10 项默认忽略。Clippy、格式、wasm32 编译检查通过。
* Xeon 8370C，线程 CPU 时间，三个逻辑核分别固定，交替 ABBA、BAAB，先对每核计算配对比中位数，再取跨核中位数。单独 softmax 在启用区间内测 14 种长度，每核每种 61 组，耗时比 0.3588～0.5453。26、31、129 三个区间外的对照为 1.0052、0.9962、1.0024。AVX2 候选的单独算子更快，但 96 的同层完整解码和 127 的多层轮换分别为 1.1168 和 1.0841，未启用。
* 将 QK、softmax 和 V 一起测，按实际候选代码测 32、33、48、63、64、96、101、127、128，每核各 35 组。按层轮换 KV 的耗时比为 0.8039～0.9765，同层复用为 0.7192～1.1382，63、64 同层有退化。换种子每核再测 89 组，63、64 同层为 0.8960、0.9614，按层轮换为 0.9809、0.9635。未启用的 31 轮换两次达到 1.1218 和 1.1066，改为 28 层按 128 行间距轮换、每核各 87 组时为 0.9986，30 和 32 为 1.1216 和 0.8973。完整调用仍有波动，不能据此推算整机提速。

### 7fe83f6 双端限定 AVX‑512 的严格增量和扩展质量

* [严格 Q4_0 配对](https://github.com/aiqubits/quantinfer/actions/runs/52490272772)，产物 18133246179。EPYC 9V74，逻辑核 0、2 对应两个物理核，glibc 2.43，GGUF 0d9f499a861a。用本次驱动回放全部 40 条原始记录，验证两侧构建、每次指令集和实际算子、指数扫描、稳定性和逐位状态。两份独立状态文件的 SHA‑256 均为 `5244a256109121e401c82adea525531f3319687c50723c910c424b9d290b1ef9`，三种长度分别核对八个生成 token、九个位置全词表 logits 和 28 层完整 KV。各组 KV 分配及工作区字节数相同，CPU 抢占率均为零。
* 下表比值为 7fe83f6 / 2e2af4f。五组基本回归通过，2048 双线程首字中位数降低 **10.08%**，唯一未通过的增量门槛为 15%。在该次配对中需达到 13297.335 ms，实际还差 769.966 ms。回放保留失败结论，报告与上传的 `q4-result.json` 相同。该比值包含两次提交间的全部改动。

| 输入 | 线程 | 基线首字 ms | 候选首字 ms | 首字比 | 解码吞吐比 | 峰值 RSS 比 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 26 | 1 | 290.243 | 283.115 | 0.9754 | 1.0042 | 1.0003 |
| 26 | 2 | 164.662 | 155.310 | 0.9432 | 1.0392 | 1.0002 |
| 256 | 1 | 2751.166 | 2662.493 | 0.9678 | 1.0030 | 1.0002 |
| 256 | 2 | 1448.948 | 1378.063 | 0.9511 | 1.0113 | 1.0002 |
| 2048 | 2 | 15643.924 | 14067.301 | 0.8992 | 1.0642 | 1.0002 |

* [扩展公开质量](https://github.com/aiqubits/quantinfer/actions/runs/52490292621)，产物 18132266382、18132062739。此项用校准文件 5ab343f758ea，单线程 AVX‑512、严格面板 163072 次。按提交验证协议、测试源码和独立参考摘要，复核中间块与续写，并用两侧所有逐 token 负对数似然重算 256 道 PIQA 的两个选项、8192 个困惑度位置。原始答对数从参考的 176 到 174，正好达到下限，按长度归一后均为 183。困惑度从 54.888356 到 61.863607，比值 1.127081，低于 1.25 上限。质量通过。

### 1bf4572 的连续和分页服务验收

* [同机四路压测](https://github.com/aiqubits/quantinfer/actions/runs/52491722239)，产物 18133745709。核对提交、驱动和提示参考摘要后，按请求的 300 秒和至少 10 轮重新检查两侧每一轮。连续 KV 完成 123 轮、492 个请求，耗时 300.164 秒，合批 993 步。每页 32 个 token 的分页 KV 完成 128 轮、512 个请求，耗时 300.137 秒，合批 1032 步。分别完成 123、128 次主动断连，预留释放，末五轮 RSS 中位数为 676212、676476 KiB。
* 取共同的前 123 轮，分页相对连续的交付吞吐比为 1.0422，首字与后续 token 的 P95 比为 0.9610、0.9642。三个指标均通过。失败重载保持原注册表，成功重载后别名切换正确，旧流 512 个 token 逐位一致。此次为单机内部比较，未测跨 NUMA 扩展效率。

### 9396078 的 CPU 后端与内存复核

* 本机发布版 CPU 后端开启 SIMD，62 项通过，21 项默认忽略。[Linux SIMD 专项](https://github.com/aiqubits/quantinfer/actions/runs/52493214976/job/162396473586) 在 glibc 2.43 上两条有序指数扫描通过。该机器不具备可用的 AMX，单矩阵和分组的原生面板计数均为 0，分组单、双线程各有 3 次 VNNI 回退。
* [内存专项](https://github.com/aiqubits/quantinfer/actions/runs/52493232467)，产物 18132362941，模型 c3184a028628，单线程 AVX‑512。核对源码提交、模型与参考摘要。26 个 token 分为 1、7 或 26 行，2048 个 token 分为 32、64 或 128 行，每种各两次。12 次的分配峰值均不超过对应计划，同一长度的 28 层 KV 摘要一致，保留字节数等于 KV 与工作区之和。长输入三种分块的峰值分别为 472793312、474382560、477561056 字节，每次保留 470679552 字节，宽注意力均处理 57344 行。两种输入相对独立参考的最大 logits 绝对误差分别为 7.916×10⁻⁵、6.295×10⁻⁵。

### 9396078 的两种紧凑 KV 与分页服务

* [CI](https://github.com/aiqubits/quantinfer/actions/runs/52493214976) 和 [性能回归](https://github.com/aiqubits/quantinfer/actions/runs/52493215008) 通过。两个紧凑 KV 任务都用 F32 权重 d04640e20876，单线程，分别与同一机器上的 F32 KV 比较。复核源码、协议、驱动和参考摘要。对四种输入的 14 个预测位置重新取最大误差与最小 Top‑10 重叠，核实分块一致性和 28 层 KV 摘要数量。从日志和原始 profile 检查英文 EOS、两次预热及交替三对计时，重新计算的结果与上传报告一致。
* [F16 KV](https://github.com/aiqubits/quantinfer/actions/runs/52493218302)，产物 18133653264，Xeon 6975P‑C。最大 logits 误差 0.021640，最大 KL 为 2.245×10⁻⁷，最小 Top‑10 重叠 10。KV 与工作区合计占 F32 KV 的 0.5000，进程峰值和常驻 RSS 比均为 0.9181。首字比 1.0834，解码吞吐比 0.9722，均在协议范围内。
* [Q8_0 KV](https://github.com/aiqubits/quantinfer/actions/runs/52493225572)，产物 18133247544，EPYC 9V74。最大 logits 误差 0.507919，最大 KL 为 0.0003854，最小 Top‑10 重叠 9。KV 与工作区合计占 F32 KV 的 0.28125，峰值和常驻 RSS 比为 0.8458、0.8393，首字比 1.0056，解码吞吐比 1.0943。通过 Q8_0 的独立门槛。
* [分页服务](https://github.com/aiqubits/quantinfer/actions/runs/52493239693)，产物 18134221441。复核驱动、输入参考与时长，连续和 32 token 分页分别运行 302.087、302.390 秒，各 71 轮、284 请求、71 次断连，合批 574 和 570 步。分页相对连续的交付吞吐比 0.9990，首字及后续 P95 比 0.9960、0.9985，均通过，性能接近。另核实重载中的 512 个 token。

### 单 token 解码的加权结果写回

* 两个查询头的累加数组按连续切片读写，保留分段恢复次序。对比 9396078，Xeon 8370C 本机独立发布探针中的 AVX‑512 F32 分页与四组头共用函数由 2215 缩为 1471 个机器码字节，原先的 3136 字节栈空间和 76 条 rsp 相对访存均消失。AVX2 的连续 F32 仍走专用分块，紧凑存储和宽向量复用该写回逻辑。未更改可见长度、数据布局或数值精度。新增两个头逐项累加的标量对照，覆盖 Q8_0 八个 KV 头、九个长度和非正规尺度。发布版 SIMD 93 项通过、10 项默认忽略。Clippy、格式和 wasm32 编译检查通过。
* 单独试过直接读 Q8_0 编码，按 AVX2 的 32 列或 AVX‑512 的 128 列展开后立即使用。短输入较快，但 AVX2 的 256 行和 AVX‑512 的 1024 行按层轮换时，加权耗时比为 1.1667、1.6604，未引入第二套解码与分派。
* 最终代码对比原实现，三个逻辑核分别绑定，ABBA、BAAB 交替，统计配对线程 CPU 时间比的各核中位数，再跨核取中位数。单独加权每核 41 组，Q8_0 在 26 个位置的同层与多层轮换耗时比，AVX2 为 0.8931、0.8873，AVX‑512 为 0.8664、0.8337。AVX‑512 F32 每核 45 组，含点积和 softmax 的 26 位置同层与轮换为 0.9598、0.9560，127、256 位置轮换为 1.1292、1.0844。完整 Q8_0 解码 13 个长度的轮换比范围为 AVX2 0.8334～1.2278，AVX‑512 0.8685～1.0850。包含高抢占时段及部分与编译重叠的采样，不作为整模型通过的证据。
* AVX‑512 F32 按真实分组重测。1024、2048、4097 位置轮换四组头，每核 37 组为 0.9431、0.9873、1.0015，换种子复测前两个长度各 99 组为 0.9335、0.9530。32 token 分页的 26、256、1024、2048 位置两轮分别为 0.9579、1.2289、0.9255、1.0346 和 0.9608、1.0701、0.9950、0.9694。针对分页 256 的波动，另换种子每核 149 组测 255、256、257 个位置，分别为 1.0191、0.9513、0.9310。各形状预热用原路径逐位检查，分页完整服务和独立 KV 仍待本版专项确认。

### Q4_0 质量报告中的逐路径投影次数

* 校准 VNNI、显式 AVX2 动态 Q8 和 Q8_0 KV 的质量对照现在按冻结协议与参考选项长度重建前向次数。每个 129 token 的 WikiText 窗口预测 128 个位置。每题计最后一个上下文块，另加报告中的中间块。每个多于一个 token 的选项增加一次前向。每次应有 196 个投影，严格 F32 KV 对照每个中间块少算末层五个。两侧逐一核对严格、AVX2、VNNI 和 AMX 计数，不能混用。
* 用 9396078 的真实报告分别模拟 VNNI 零次、少一批、AMX 非零、对照只算一批、两侧中间块不一致和两侧同时漏算一批。旧版配对脚本接受了六种异常，修正后均拒绝，原始数据仍通过。生成端 Rust 断言一直独立执行，本次修正的是配对与后续复用。基准脚本 171 项测试通过。17 份带中间块计数的历史配对均通过新增检查。按当前协议完整回放通过 10 份，另 7 份旧产物缺少后续版本的中间块探针或四面板计数，未降低要求。
* [9396078 的标准配对](https://github.com/aiqubits/quantinfer/actions/runs/52493559346) 产物 18133572082、18133569150 和 [06233eb 的标准配对](https://github.com/aiqubits/quantinfer/actions/runs/52496069332) 产物 18134791020、18132889194。两次均为 5ab343f758ea、单线程 AVX‑512，核对参考、协议、测试源码及模型摘要。对照和候选各 20384 次投影，在线候选有 68320 个查询行。复算 1024 个预测位置和 32 题的两种选项，独立参考、严格 Q4_0、校准 VNNI 配在线注意力的困惑度分别为 52.351895、59.641710、60.210148，PIQA 原始为 22、23、23 题，归一化为 23、22、22 题。两个版本的配对质量通过。9396078 的双核 HTTP 首次只找到两个独立物理核，未执行计时。06233eb 的前两次原生 AMX 作业均在指令集预检退出，第三次通过指令集检查，性能另验。
* 9396078 的模型一致性和校准量化在后续推送时取消，未计为通过。

### 严格 AVX‑512 Q4_0 的四组归约试验

* 每个 32 项归约树按原次序分成四组八项，在激活重排时把同组的连续 16 或 32 行放在一起。解包后逐组复用权重，跨组和跨量化块保持原加法次序。比较整段重排和每 16 个量化块重排两种实现。Xeon 8370C，分别固定逻辑核 0、1、2，发布优化，按配对线程 CPU 时间比先取各核中位数再取跨核中位数。每种形状的预热输出逐位一致。
* 首轮每核每组 19 轮，32 行整段重排在 1024×3072 为 0.7695，1024×2048 为 1.1763。换输入种子各 53 轮，按 1024×1024、1024×2048、1024×3072、2048×1024、3072×1024 排列，32 行整段重排为 1.4672、1.1843、1.0052、1.1141、1.0392，分段为 1.1662、1.1044、1.1001、1.1593、1.0902。未复现收益，保留原内核。

### 校准 Q4_0、在线注意力与原生 AMX 交叉复验

* [9396078](https://github.com/aiqubits/quantinfer/actions/runs/52493559346) 产物 18134627556 与 [06233eb](https://github.com/aiqubits/quantinfer/actions/runs/52496069332) 产物 18135921226。两机均为 Xeon 6975P-C，GGUF 5ab343f758ea，llama.cpp 0ec4027。核对各自的质量摘要、实际路径和五对日志，逐组重建稳定性与性能判定。每组生成 token 完全相同，六组全请求均通过。两次均为显式量化加在线注意力，分别相对同机 llama.cpp，不能据此推算 AMX 对 VNNI 的净收益。

| 输入 / 线程 / 输出 | 9396078 VNNI 首字比 | 解码速率比 | 总耗时比 | 06233eb 要求 AMX 首字比 | 解码速率比 | 总耗时比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 26 / 1 / 8 | 0.6064 | 1.2958 | 0.7220 | 0.6078 | 1.3039 | 0.7221 |
| 26 / 2 / 8 | 0.7104 | 1.1928 | 0.7982 | 0.7200 | 1.1752 | 0.8122 |
| 256 / 1 / 8 | 0.7298 | 1.3895 | 0.7286 | 0.6519 | 1.3949 | 0.6764 |
| 256 / 2 / 8 | 0.8400 | 1.2410 | 0.8281 | 0.7605 | 1.2282 | 0.7798 |
| 2048 / 2 / 8 | 0.6590 | 2.6193 | 0.6308 | 0.6122 | 2.5807 | 0.5886 |
| 2048 / 2 / 128 | 0.6541 | 2.5226 | 0.4801 | 0.6164 | 2.5593 | 0.4621 |

* 06233eb 第三次分配到支持 AMX 的机器。将原生记录与比较报告绑定，复验 tile、单投影、线程池及分组投影。128 行 QKV 同机九对，单线程 VNNI 与 AMX 中位数 2.978473 和 2.785055 ms，逐对比值中位数 0.9465，9/9 更快。双线程 1.416100 和 1.356487 ms，比值 0.9511，8/9 更快。
* 9396078 双核短请求和 [8f470ae 双核长请求](https://github.com/aiqubits/quantinfer/actions/runs/52497677415) 各三次仅分配到两个物理核，缺独立客户端核心，均无 HTTP 样本。保持隔离要求，多 NUMA 仍待实机。
* 06233eb 的 [F16](https://github.com/aiqubits/quantinfer/actions/runs/52496057853) 与 [Q8_0](https://github.com/aiqubits/quantinfer/actions/runs/52496052224) KV 单线程配对分别回放产物 18135372960、18134806563。模型 d04640e20876，四组输入 14 个位置，各自同机以 F32 KV 为基准。EPYC 7763 AVX2 的 F16 峰值与常驻 RSS 比均为 0.9180，首字比 1.0671，解码速率比 0.9498，KV 与工作区比 0.5。Xeon 8573C AVX‑512 的 Q8_0 依次为 0.8458、0.8394、1.0545、1.0497、0.28125。数值和配对均通过。
* [06233eb 服务](https://github.com/aiqubits/quantinfer/actions/runs/52496063498) 产物 18135745371，连续与 32 token 分页分别 301.128、300.039 秒，131、136 轮，共 524、544 请求。共同 131 轮分页相对连续吞吐比 1.0422，P95 首字比 0.9729，P95 逐 token 耗时比 0.9745。末段常驻中位数 671884、714240 KiB，分页多 41.36 MiB，仍在门槛内。
* 8f470ae 的 [AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52497665369) 产物 18134289070、18134429871 和 [VNNI](https://github.com/aiqubits/quantinfer/actions/runs/52497677415) 产物 18134528076、18134519448 通过标准质量。分别重算 1024 个预测和 32 题，严格对照与在线候选各命中 20384 次预期投影。两机严格困惑度均为 59.641710，候选均为 60.210148，各得 23、22 题，独立参考均为 22、23 题。

### 严格 AVX2 Q4_0 的 32 项输入重排

* 保留五位索引反转和原有乘加树。连续与分段路径共用四次向量读取、四次交织、四次选择，按原顺序写出，未增加工作区。轮转所有输入位置，逐位检查有符号零、次正规数、无穷、极值和不同 NaN 载荷。发布版 SIMD 库 94 项通过、10 项按原设置忽略，格式、Clippy 与 wasm32 编译检查通过。
* Xeon 8370C 上单独测重排，分别固定逻辑核 0、1、2，ABBA 或 BAAB，127 轮，按配对线程 CPU 时间先取各核中位数再取跨核中位数。5×8、8×32、8×64、13×32、16×32、16×64、26×32、32×32（行×量化块）的新旧比值为 0.2950、0.4785、0.4879、0.5165、0.5394、0.5340、0.5361、0.6024。仅限重排部分。
* 用校准 GGUF 5ab343f758ea 的第 0、12、24 层权重与合成输入，完整投影每组预热核对输出位型。三个绑核组合，29 种尺寸与线程组合各 117 对，墙钟中位比 0.7594～1.1155。换种子，对其中 9 组以 ABBA 或 BAAB 各复测 171 次，进程 CPU 时间比 0.9420～1.0246，墙钟比 0.9265～1.0577。3072→1024 的 16 行单线程由 1.1155 变为 0.9841，26 行双线程由 1.0797 变为 1.0577。编译结束后单独测 26 行双线程，第三个种子共 513 组，进程 CPU 时间比 0.9846，墙钟比 0.9822。共享虚机存在高抢占及并行编译干扰，整模型首字仍需独立配对。
* 未部署的方案包括直接按索引读入、缩减重排空间和进一步拆分深投影。直接读在合成的 25 组中有 23 组较慢。真实权重的 64 KiB 自适应上限使 32 行 1024→1024 墙钟比增至 1.1253。再用五层权重测 11～16 行 3072→1024，每组 195 对，仅对超过 128 KiB 的输入分段，32 块、48 块、32 块配合新重排的最差中位比分别为 1.0850、1.1257、1.1725。保留原工作区上限和分段策略。

### 353a902 的 AVX2 增量与配对公开质量

* [严格 AVX2 首字配对](https://github.com/aiqubits/quantinfer/actions/runs/52500238970) 产物 18137110949。Xeon 6975P-C，glibc 2.43，GGUF 0d9f499a861a，两端限定 AVX2，以 2e2af4f 为基线。使用当次提交脚本重放全部 40 条原始记录，核对构建、指数扫描及实际分派，报告与上传文件相同。26、256、2048 三组逐一比对生成 token、九份全词表 logits 和 28 层 K/V，两份状态文件摘要均为 `8bcf4745c0e1f4781b520a31469e8f2442a568f127959c2c6e5137a0c4aff389`。KV 与工作区分配比均为 1。
* 五组基础回归均通过。双线程 2048 输入首字降低 **5.30%**，距 15384.410 ms 上限仍差 1755.312 ms，未达到 15% 目标。该增量涵盖基线以来全部改动，不能单独归因于重排。

| 输入 | 线程 | 基线首字 ms | 候选首字 ms | 首字比 | 解码吞吐比 | 峰值 RSS 比 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 26 | 1 | 355.445 | 349.734 | 0.9839 | 1.0067 | 1.00028 |
| 26 | 2 | 202.915 | 187.599 | 0.9245 | 1.0360 | 1.00022 |
| 256 | 1 | 3380.783 | 3282.992 | 0.9711 | 0.9977 | 1.00021 |
| 256 | 2 | 1750.375 | 1685.313 | 0.9628 | 0.9890 | 1.00023 |
| 2048 | 2 | 18099.306 | 17139.722 | 0.9470 | 1.1185 | 1.00015 |

* [同版 AVX2 标准质量](https://github.com/aiqubits/quantinfer/actions/runs/52500251987) 产物 18135931762 和 18135832873，5ab343f758ea。严格与显式动态 Q8 在线候选均命中 20384 个投影，逐项复算困惑度 59.641710、60.210148，参考 52.351895。两者原始及归一化得分同为 23/32 和 22/32，均通过。
* Xeon 8370C 分别固定逻辑核 0、1、2，交替 ABBA、BAAB 各组 43 轮。对 AVX2 指数尝试八次式、半步归约配合二选一缩放、按平方项用 Horner 求八次式，缩小中点回退区间。256 到 65536 个元素的六组配对线程 CPU 耗时比取跨核中位数，三种方案在 2048 个元素分别为 1.1884、1.2622、1.0261。另换种子，试两种八次式拆分及七次式嵌套，2048 处分别为 1.1805、1.1731、1.0021。均保留为本地试验。

### 对公开质量报告逐 token 复算

* 生成配对报告和复用配对进行 CLI、HTTP 比较时，按独立参考、冻结协议、源码与模型清单摘要验证。重新拼接 WikiText 窗口，按输入 ID 摘要核对题目与选项，按每个选项逐 token 重建总损失、归一化损失和并列时的选择。独立重算困惑度、两种准确率、逐 token 最大误差和原协议门槛。按真实上下文块及去掉首个目标的选项长度，核对预填充、在线查询、紧凑投影、K 系列和 F32 调用量。VNNI 校准摘要和 AVX2 一样要求一个指向 `imatrix.json` 的合法记录，工作流继续独立比较实际生成文件。
* 16 组使用当前评分源码的历史配对均通过，涵盖标准及扩展、Q4_0 的 VNNI 和 AVX2、Q8_0 KV、Q5_K 和 F32 FMA。另用各自提交的源码、协议等核对 23 组旧版输入，19 组通过新增复核。13bf08b 的三个严格 K 对照在旧策略中会多算 377 个查询行，记录为 542980，现行算法要求 542603。8871965 未记录上下文中间块计数。四组均不纳入现行覆盖证明。
* 分别在 18134519448、18134429871、18128088662 和 18116234714 上改动单个损失、汇总值、分数序列或评分源码摘要等十种字段。只看原配对检查均被接受，接入独立参考后全部 40 组被拒绝。基准脚本 178 项测试通过，工作流通过 actionlint。06233eb 的性能回归通过，常规 CI、模型一致性及校准量化取消。8f470ae 的常规 CI、模型一致性取消。

### 严格 AVX2 分段输入的首次填充

* 353a902 的 17～32 行宽投影在 2048 或 3072 输入通道时，会先将每个工作线程最多 128 KiB 的向量填零，再覆盖所有位置。现在连续与分段统一按完整输入行迭代，用已知长度的迭代器直接填入重排后的 32 项数组。只清空长度，复用已预留的容量。保持原内存上限、四行无堆分配回退、深投影 8 KiB 栈缓冲和逐块乘加顺序。发布版 SIMD 库 94 项通过、10 项默认忽略，格式、Clippy 与 wasm32 编译检查通过。
* Xeon 8370C 上分别固定逻辑核 0、1、2，四种填充策略各 95 组，宽投影用完整行迭代的重排耗时比为 0.6929～0.7608。换成与采用方案相同的循环，加入连续投影，在 5、8、13、16、17、24、26、32 行与 32、64、96 块的组合上，每核各 127 组 ABBA 或 BAAB，计线程 CPU 时间。24 组跨核中位比 0.6697～0.8614。此处仅测重排。
* 校准 GGUF 5ab343f758ea 的第 0、12、24 层与合成输入，五种形状、三种绑核。18 组形状与线程组合各 117 组，新旧输出预热逐位相同。完整投影每组墙钟中位比 0.9183～1.0431，合并 2106 组墙钟中位比 0.9946，进程 CPU 时间比 0.9912。共享主机波动较大，暂不能确认整模型增益。

### 严格 AVX2 HTTP 与多 NUMA 配置

* [353a902 单核短输入](https://github.com/aiqubits/quantinfer/actions/runs/52500258738)，产物 18136826761，Xeon 8573C，GGUF 0d9f499a861a，服务核 0、客户端核 2，两端均为 AVX2。按当时脚本核对原始请求、时间窗口、逐 token 输出、预热及实际路径，每组五对全部通过。以下为相对 llama.cpp 的比值。

| 输入 | 并发 | 吞吐 | P95 首字 | P95 逐 token |
| ---: | ---: | ---: | ---: | ---: |
| 26 | 1 | 1.267 | 0.996 | 0.667 |
| 26 | 4 | 1.106 | 0.927 | 0.890 |
| 256 | 1 | 0.950 | 1.129 | 0.673 |
| 256 | 4 | 0.987 | 1.011 | 1.071 |

* 原多 NUMA 回放只逐节点比较孤立运行和并发运行。两节点分别使用 32 和 16 token 页时，只要各自保持不变，旧算法就会接受。现要求所有节点共享页大小及每个服务的线程数，实测时按命令行核验所选节点、线程数和页大小。独立回放可指定相同目标。复现原例及所有节点均为 16、目标为 32 的例子，两者都被拒绝。同配置回放通过。47 项一致性测试通过。当前宿主仅有节点 0，尚无跨节点实测。
* [923dba6 的 VNNI 长输入](https://github.com/aiqubits/quantinfer/actions/runs/52502152897) 三次均在硬件预检终止，未测得质量或速度。353a902 的性能回归通过，CI、模型一致性取消。

### 923dba6 的五组真实质量复算

* [AVX2 整数格式](https://github.com/aiqubits/quantinfer/actions/runs/52502163184) 使用参考产物 18136826364，独立困惑度 52.351910。[校准 Q4_0 在线候选](https://github.com/aiqubits/quantinfer/actions/runs/52502158123) 使用 18136676442，独立困惑度 52.351899。标准集各 1024 次预测、32 题，参考均为原始 22、归一化 23。用该提交的脚本与评分源码复验五对，严格和整数侧各自通过，表中每对的 PIQA 得分一致。Q4_0 的质量结果与后续 HTTP 计时独立。

| 权重 | 配对产物 | GGUF 摘要前缀 | 严格困惑度 | 整数困惑度 | 原始答对 | 归一化答对 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Q4_K | 18137975530 | 8ab97d4d6cab | 62.632502 | 62.683931 | 24 | 23 |
| Q5_K | 18137660650 | bad6ff7bc23f | 58.549360 | 58.546623 | 23 | 22 |
| Q6_K | 18136652346 | 7121df88439d | 52.571705 | 53.275870 | 22 | 22 |
| Q8_0 | 18135464372 | efef1e1ba1a6 | 52.192129 | 51.997718 | 22 | 22 |
| Q4_0 | 18137286523 | 5ab343f758ea | 59.641710 | 60.210148 | 23 | 22 |

### 353a902 在 EPYC 7763 上的严格 AVX2 单请求

* [同一 GGUF 配对](https://github.com/aiqubits/quantinfer/actions/runs/52500245648) 产物 18136203148，0d9f499a861a，双方限定 AVX2，逻辑核 0、2，llama.cpp 0ec4027。用对应提交验证每组预热、五对计时、实际分派及独立追踪。所有输出一致且计时稳定，解码均达标，预填充及首字六组均超过 1.10，前五组总时间也超限。末两列为预填充算子合计中的占比。与另一台主机上的 HTTP 结果分别记录。

| 输入 / 线程 / 输出 | llama.cpp 首字 ms | QuantInfer 首字 ms | 首字比 | 解码速率比 | 总时间比 | 投影 | GQA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 26 / 1 / 8 | 356.680 | 468.149 | 1.3125 | 1.0093 | 1.1467 | 94.90% | 0.59% |
| 26 / 2 / 8 | 184.873 | 244.141 | 1.3206 | 1.0335 | 1.1270 | 92.73% | 1.23% |
| 256 / 1 / 8 | 3039.123 | 4583.315 | 1.5081 | 1.1126 | 1.4258 | 94.84% | 3.68% |
| 256 / 2 / 8 | 1546.714 | 2362.447 | 1.5274 | 1.1300 | 1.4263 | 92.84% | 4.14% |
| 2048 / 2 / 8 | 16930.561 | 22941.015 | 1.3550 | 1.7435 | 1.3271 | 77.19% | 20.31% |
| 2048 / 2 / 128 | 16978.718 | 22958.143 | 1.3522 | 1.7659 | 1.0351 | 76.76% | 20.54% |

* 在 4920a77 上单独试验每四项对一个 16 列面板同时处理两个半面板，共用输入广播，保持归约树。Xeon 8370C 上使用 5ab343f758ea 的第 0、12、24 层权重，五种形状各 13 和 32 行，单线程，三个绑核组合，各形状与行数组合 81 组，预热输出逐位相同。十组进程 CPU 时间比中位数均在 1.0221～1.1309，未采用。923dba6 的 CI 和模型一致性已取消。 353a902 的常规 CI、模型一致性和校准量化也已取消。

### 8f470ae 的 AVX2 扩展 Q8_0 KV 质量

* [配对产物](https://github.com/aiqubits/quantinfer/actions/runs/52497671203) 18135676194 与 18136368608，单线程 AVX2，5ab343f758ea。参考、严格 F32 KV 和 Q8_0 KV 的困惑度分别为 54.888356、61.863607、61.916651。量化 KV 相对同权重 F32 KV 的困惑度比为 1.000857。参考原始及归一化得分 176、183，两种 KV 均为 174、183，原始得分在允许少两题的边界上。用独立参考再算全部 8192 处预测及 256 题，严格投影各命中 163072 次，复算通过。

### 923dba6 的单核校准 AVX2 在线服务

* [质量配对后的短输入服务](https://github.com/aiqubits/quantinfer/actions/runs/52502158123) 产物 18137692188。EPYC 9V45，服务核 0、压测核 2，GGUF 5ab343f758ea。核对提交和驱动摘要后，以同版脚本重新计算所有结论。下表为 QuantInfer 相对 llama.cpp 的比值，四组均达到吞吐不低于 0.90、两项 P95 不超过 1.15 的要求。此结果限于校准权重、显式动态 Q8 激活和在线注意力的组合。

| 输入 / 并发 | 吞吐 | 首字 P95 | 每输出 token P95 |
| --- | ---: | ---: | ---: |
| 26 / 1 | 1.817 | 0.751 | 0.388 |
| 26 / 4 | 1.556 | 0.783 | 0.625 |
| 256 / 1 | 1.105 | 1.061 | 0.488 |
| 256 / 4 | 1.203 | 0.849 | 0.894 |

### 4920a77 严格 AVX2 分组试验

* Xeon 8370C 对照当前顺序，按归约树把四组八个激活各自排到相邻行，依次复用八个权重向量。使用 5ab343f758ea 的 0、12、24 层权重及合成输入，五个投影形状，13 和 32 行，单线程，交替 ABBA 与 BAAB，预热输出逐位一致。每个形状与行数组合 117 组的进程 CPU 耗时比为 0.9536～1.1029，临时数组移到外层后每项 153 组为 0.9557～1.0580。
* 仅测 32 行，每种形状和实现 171 组。单独固定行数后，1024×2048、1024×3072 耗时比分别为 0.9398、1.0477。同时改变布局后，五种形状按 1024×1024、1024×2048、1024×3072、2048×1024、3072×1024 排列为 1.0052、0.9581、0.9677、0.9829、0.9989，墙钟比 1.0129、0.9548、0.9676、0.9903、1.0076。未找到跨形状稳定的收益，保留原内核。

### 4920a77 与 2e2af4f 的有序 AVX2 增量

* [冻结基线配对](https://github.com/aiqubits/quantinfer/actions/runs/52503634994)，产物 18138276442。EPYC 9V74，glibc 2.43，双线程使用 CPU 0 和 2，GGUF 0d9f499a861a。用 4920a77 重新执行报告校验，五组常规门槛通过，状态文件的 SHA‑256 均为 8bcf4745c0e1…，工作区和 KV 分配字节数相同。2048 首字下降 6.79%，未达到 15% 的独立增量要求。

| 输入 / 线程 | 基线首字 ms | 当前首字 ms | 首字比 | 解码速率比 | 峰值 RSS 比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 26 / 1 | 523.466 | 515.236 | 0.9843 | 1.0043 | 1.00017 |
| 26 / 2 | 292.070 | 270.155 | 0.9250 | 1.0234 | 1.00022 |
| 256 / 1 | 5174.909 | 5022.426 | 0.9705 | 1.0031 | 1.00011 |
| 256 / 2 | 2686.448 | 2599.140 | 0.9675 | 0.9968 | 1.00019 |
| 2048 / 2 | 26785.812 | 24967.891 | 0.9321 | 1.0674 | 1.00014 |

### 4920a77 的 32 token 分页服务

* [服务压力回放](https://github.com/aiqubits/quantinfer/actions/runs/52503647517) 产物 18136814030。核对提交、参考文件及三个测试程序的摘要，复算分页和连续存储的逐轮比较。两侧四路各完成 68 轮、272 请求，分别运行 304.37、300.58 秒，最终 RSS 为 672404、704968 KiB，累计合批前向 548、550 步。分页相对连续存储的吞吐、首字 P95、后续每 token 延迟 P95 比分别为 0.9875、0.9658、1.0170，通过内部配对。分页 68 次断连后的预留清零，流式重载失败后旧别名可用，成功重载后旧流 512 个 token 仍逐位相同。

### 4920a77 与 llama.cpp 的严格 AVX2 对照

* [EPYC 7763 配对](https://github.com/aiqubits/quantinfer/actions/runs/52503641629)，产物 18137084660。双方限定 AVX2，GGUF 0d9f499a861a，llama.cpp 0ec4027。使用提交对应的校验程序复算每组预热、五对实测与追踪。六组输出一致、解码达标，但首字及预填充比均大于 1.10，只有 128 输出的总时间达标。与 353a902 的测试同型号，未假设是同一台机器。末两列为算子追踪中的预填充占比。

| 输入 / 线程 / 输出 | llama.cpp 首字 ms | QuantInfer 首字 ms | 首字比 | 解码速率比 | 总时间比 | 投影 | GQA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 26 / 1 / 8 | 358.929 | 467.787 | 1.3033 | 1.0180 | 1.1382 | 94.90% | 0.57% |
| 26 / 2 / 8 | 184.393 | 243.750 | 1.3219 | 1.0334 | 1.1260 | 92.93% | 1.18% |
| 256 / 1 / 8 | 3045.962 | 4587.126 | 1.5060 | 1.1364 | 1.4214 | 94.78% | 3.75% |
| 256 / 2 / 8 | 1545.219 | 2371.710 | 1.5349 | 1.1341 | 1.4303 | 92.74% | 4.22% |
| 2048 / 2 / 8 | 16974.360 | 22873.701 | 1.3475 | 1.7985 | 1.3196 | 76.94% | 20.52% |
| 2048 / 2 / 128 | 16932.982 | 22936.547 | 1.3545 | 1.7834 | 1.0351 | 76.79% | 20.53% |

### a6174ac 双核服务和压测核的复核

* 原先启动时检查物理核和推理线程数，保存的总线程数包含 HTTP 及其他后台线程。双核报告现在保留服务和压测三个逻辑 CPU 对应的插槽、节点、物理核。逐批在请求计时前后读取 QuantInfer 推理线程的用户和系统 CPU 时钟滴答之和。首次预热允许按需创建线程池，此后要求同一对线程持续存在、计数不倒退，且每批各自取得正增量。主机噪声、吞吐和延迟仍独立判定。旧版双核报告缺少证据，需要使用原提交回放。
* Xeon 8370C 上核验位置 0、1、2 对应节点 0 同插槽的三个独立核。用本地既有发布服务、校准 GGUF 5ab343f758ea 和 AVX‑512 严格投影检查采集，前两核运行服务，第三核运行客户端。26 输入、8 输出，串行四次、并发四路、再串行四次，12 份输出相同。两个推理线程三批各增加 1153/1102、720/749、707/918 个滴答。CPU 被抢占占比分别为 67.61%、51.70%、44.90%，超过 1% 上限。此次仅核对采集与回放，双核对标仍待验收。
* 181 项基准单元测试通过。重新核验单核报告 18137692188、18128823007 仍通过，旧双核短、长输入报告均因缺少位置记录被本版拒绝。

### 有序 GQA 的因果尾部点积

* 相对 4920a77。AVX2 的六键和八键分块、AVX‑512 的八键分块完成后，最多还剩七个键。按四、二、单键依次计算，只在独立键之间并行。每个点积仍从负零开始顺序完成 128 个维度，归一化与值的累加顺序不变。既有 AVX2 短路径已经能并行处理四个尾键，此次补齐两个尾键。未增加分数区或更改线程数。
* 扩展起点模八的全部余数，在同一批次内检查可见前缀、未来键和值含 NaN 或无穷的情况、未完成查询和尾部哨兵。Xeon 8370C 上相同合成 F32 输入，共 38 种指令集和形状组合，预热输出逐位相同。24 行取起点 0～7，32 行取起点 32～39、96、102、103。按 0、1、2 三颗逻辑核分别绑核，四轮，每项各 492 组交替 ABBA 和 BAAB。下表按是否新增了并行点积分类，耗时比取全部配对的中位数，最后一列按形状各自的中位数计数。

| 指令集 | 新增并行点积 | 配对组数 | 墙钟比 | 线程 CPU 时间比 | 提速形状 |
| --- | --- | ---: | ---: | ---: | ---: |
| AVX2 | 有 | 7380 | 0.9807 | 0.9791 | 10 / 15 |
| AVX2 | 无 | 1968 | 1.0077 | 1.0078 | 0 / 4 |
| AVX‑512 | 有 | 6888 | 0.9164 | 0.9154 | 14 / 14 |
| AVX‑512 | 无 | 2460 | 1.0007 | 1.0009 | 3 / 5 |

* AVX2 新增并行的各形状墙钟比为 0.9064～1.0644，最慢为起点 37 的 32 行。AVX‑512 对应范围 0.8569～0.9740。起点 0 的 24 行两侧比值分别为 1.0019 和 1.0021。本机调度噪声大，部分复测与格式和静态检查重叠，单次耗时比离散，保留整模型验收。另测仅在 AVX2 长输入加两键和对 AVX‑512 空尾另设分支，未看到对齐输入有稳定改善。直接用值面板解码的试验在短输入 Q8_0 上回退，改按 48、48、32 维累加也未稳定改善，均未合入。

### 4920a77 的校准 AVX2 扩展质量复验

* [任务质量](https://github.com/aiqubits/quantinfer/actions/runs/52503653644) 产物 18137857143 与 18138078730。对校准 GGUF 5ab343f758ea 用原提交的程序按独立参考逐项复算 8192 个预测位置和 256 道 PIQA。参考、严格投影、AVX2 动态 Q8 投影加在线注意力的困惑度依次为 54.888356、61.863607、62.120046。PIQA 原始得分分别为 176、174、176，按长度归一化后为 183、183、186，两路均通过。严格和动态投影各调用 163072 次，候选在线注意力覆盖 560896 行。4920a77 的常规 CI 和性能回归通过，模型一致性及校准量化被后续提交取消。

### 418f5d0 的长前缀与服务复核

* 发布模式 94 项 SIMD 测试通过，10 项手动测试按默认策略跳过。另单独执行其中两项有序 GQA 试验。在 Xeon 8370C 上 AVX2 和 AVX‑512 分别以一个和多个分数区核对 512、1024、2048、4096、8192 个可见位置和 64 个查询行，每次输出都逐位相同。多分数区复用 KV 的结果属于核内交叉检查，不能折算为相对 4920a77 的整机增量。
* 独立合成输入继续覆盖 24、32、64 个查询行。起点 37 的 32 行在 AVX2 上再次测量 507 组，墙钟耗时比 0.9681，未复现上轮 1.0644。起点 1984 的 64 行每种宽度各 21 组，墙钟比分别为 0.9979、0.9970，线程 CPU 比 0.9811、0.9970。与本地测试和编译有部分重叠。
* 起点 256 的 64 行 AVX2 和起点 960 的 64 行 AVX‑512 首次分别为 1.1488、1.1210。固定这两项重新编译对照探针，单独依次绑核，前者 303 组墙钟比 1.0016、线程 CPU 比 1.0054，后者 147 组分别为 0.9882、0.9875，未复现大幅回退。

### 418f5d0 的 F16 KV

* [F16 KV 验收](https://github.com/aiqubits/quantinfer/actions/runs/52508516406) 产物 18139717868，EPYC 9V45，AVX‑512，模型 d04640e20876。重新核对提交、驱动、协议、参考、模型摘要及原始记录。英语、中英历史、思考和 2048 长输入共 14 个位置，28 层 F16 KV 分块与整段结果相同。每个位置前十项全部重合，最大 logits 误差 0.021640，最大概率 KL 为 2.25×10⁻⁷ 以内。
* F16 相对 F32 的 KV 和工作区分配比为 0.5，进程级峰值和驻留 RSS 比均为 0.9180。核对 EOS 和交替实测后，加载、预填充、首字及解码速率比分别为 1.0098、1.1557、1.1557、0.9924。按紧凑 KV 协议通过，首字仍有额外开销。

### 418f5d0 与 2e2af4f 的 AVX‑512 配对

* [同机配对](https://github.com/aiqubits/quantinfer/actions/runs/52508487107)，产物 18140541082，EPYC 9V74、glibc 2.43、GGUF 0d9f499a861a。用本版驱动复核五组及整段状态，摘要均为 5244a2561091…，各组工作区与 KV 分配比均为 1。2048 首字降低 11.40%，常规门槛通过，未达到 15% 的额外要求。

| 输入 / 线程 | 基线首字 ms | 当前首字 ms | 首字比 | 解码速率比 | 峰值 RSS 比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 26 / 1 | 299.742 | 294.480 | 0.9824 | 1.0063 | 1.00018 |
| 26 / 2 | 172.470 | 168.987 | 0.9798 | 1.0107 | 1.00014 |
| 256 / 1 | 2879.374 | 2707.164 | 0.9402 | 1.0232 | 1.00009 |
| 256 / 2 | 1527.303 | 1421.850 | 0.9310 | 1.0268 | 1.00022 |
| 2048 / 2 | 16428.780 | 14555.319 | 0.8860 | 1.1092 | 1.00023 |

### 418f5d0 的 AVX‑512 短输入 HTTP

* [严格服务配对](https://github.com/aiqubits/quantinfer/actions/runs/52508505130)，首次主机缺少 AVX‑512F，在运行前退出。更换运行器后复核产物 18138369290。EPYC 9V45，服务核 0，压测核 2，双方限定 AVX‑512，GGUF 0d9f499a861a。基于每批原始计时、窗口、分派与每流事件重算。四组输出相同、采样稳定，首字 P95 均高于 1.15。两组 256 吞吐均低于 0.90，四路每 token 延迟也超过 1.15。此为跨框架比值，不能用作相邻提交的回退幅度。

| 输入 / 并发 | llama.cpp 首字 P95 ms | QuantInfer 首字 P95 ms | 吞吐比 | 首字 P95 比 | 每 token P95 比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 26 / 1 | 130.68 | 174.48 | 1.264 | 1.335 | 0.530 |
| 26 / 4 | 519.50 | 617.75 | 1.039 | 1.189 | 0.904 |
| 256 / 1 | 857.04 | 1366.69 | 0.769 | 1.595 | 0.528 |
| 256 / 4 | 4455.91 | 5704.50 | 0.799 | 1.280 | 1.333 |

* 另以单个分数区试验 AVX2 F32 从四键改用八键点积，17 个合成形状预热均逐位一致。进一步限制到连续存储、48～128 个可见位置，更换输入种子，12 组形状各测 213 组。起点 0 的 64 行墙钟比为 0.9587，但起点 0、64、96 分别补到 128 个位置时为 1.0399、1.0375、1.0505。保留单分数区原内核。

### 418f5d0 与 2e2af4f 的 AVX2 配对

* [冻结基线配对](https://github.com/aiqubits/quantinfer/actions/runs/52508497997)，产物 18139672135，EPYC 9V74、glibc 2.43、GGUF 0d9f499a861a。按 418f5d0 复算五组，状态摘要均为 8bcf4745c0e1…，工作区和 KV 分配比均为 1。2048 首字降低 6.52%，五组常规门槛通过，额外的 15% 降幅仍未达到。

| 输入 / 线程 | 基线首字 ms | 当前首字 ms | 首字比 | 解码速率比 | 峰值 RSS 比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 26 / 1 | 521.859 | 510.425 | 0.9781 | 1.0112 | 1.00012 |
| 26 / 2 | 291.256 | 272.767 | 0.9365 | 1.0115 | 1.00010 |
| 256 / 1 | 5164.588 | 5013.250 | 0.9707 | 1.0002 | 1.00015 |
| 256 / 2 | 2682.030 | 2598.684 | 0.9689 | 0.9985 | 1.00015 |
| 2048 / 2 | 26659.212 | 24920.114 | 0.9348 | 1.0673 | 1.00010 |

### 在占满预算的预填充块之间服务已开始输出的请求

* 对 418f5d0 的 [AVX‑512 单核四路 256 输入](https://github.com/aiqubits/quantinfer/actions/runs/52508505130) 复核。首个输出请求在其他三条流依次执行 128 token 的整块预填充时停顿。首批中该流前几个 token 抵达时间约为 1401、3484、5711 ms。对每批所有流分别求相邻 token 最大间隔，再取五批中位数，llama.cpp 为 585.91 ms，QuantInfer 为 2282.39 ms。该诊断排除首字和预热，独立于原吞吐及两项 P95 门槛。
* 允许多序列的分块调度在一个满额块完成、下一个请求又需要占满预算时，将已在等待解码的最早一条流提前一次。正常的同模型合批、令牌限额和超时检查继续生效。最后一块也按同样方式处理，刚生成首字的请求不会靠这次机会给自己插队。解码轮不会再提升其他流，被推迟的长提示仍在队首。只有一个 token 的提示词尾部仍按提示处理。单序列调度、普通批处理和非满额块保留原规则。
* 复核历史 HTTP 报告 18138369290、18137692188、18128823007，结果仍为未通过、通过、通过。新报告展示最大间隔的中位数。实际的首字、后续延迟、最长间隔和吞吐影响，需要在新提交的 HTTP、分页和断连专项上复测。
* 本机发布模式运行时单元测试 104 项通过、15 项手动跳过，末位置集成测试 13 项通过。小型 Qwen3 的四条流各 8 个提示 token、8 个生成 token，四序列、每轮最多四个输入 token，逐个请求对照输出一致，连续两次输出之间至多一轮未输出，最后 KV 预留归零。另测中途取消和公平性。基准测试 182 项通过，格式检查与 Clippy 通过。

### 418f5d0 的扩展质量和 AMX 硬件检查

* [扩展校准 Q4_0 任务](https://github.com/aiqubits/quantinfer/actions/runs/52509394957) 产物 18141015151 和 18141520987。按当时的源码复核固定参考和逐 token 分数，AVX‑512 上两侧模型摘要前缀均为 5ab343f758ea。PIQA 原始和按 token 归一化命中数依次为参考 176、183，严格路径 174、183，VNNI 174、185，分母均为 256。8192 个预测位置的困惑度依次为 54.888356、61.863607、62.155126。两侧质量门槛通过。
* 后续 AMX 对标的三次硬件检查分别在 162463012393、162463384315、162463749744 缺少 `amx_tile`。均在计时前终止。这轮没有原生 AMX 的性能证据。

### 33d6b8f 的服务复核

* [连续缓存和 32 token 分页对照](https://github.com/aiqubits/quantinfer/actions/runs/52511665521) 产物 18141761778。复核源码、参考、逐轮计数和门槛。连续布局 300.57 秒共 130 轮、520 请求，分页 300.01 秒共 135 轮、540 请求。两侧分别记录 1057、1096 次合批，最后 RSS 分别为 715292、676052 KiB。分页相对连续的吞吐、首字 P95、后续 token 耗时 P95 比值为 1.0406、0.9996、0.9938。135 次断连、预留归零和输出 512 token 期间热重载均通过。只覆盖单节点。
* [限定 AVX‑512 的 HTTP 对照](https://github.com/aiqubits/quantinfer/actions/runs/52511651933) 前两次分配缺少 AVX‑512F，第三次在 Xeon 6973P-C 执行，产物 18142150571，模型 0d9f499a861a，服务核 0、客户端核 2。下表按保存的 SSE 抵达时间重新验收，保留五个测量批次，最长间隔列依次为 llama.cpp 和 QuantInfer。四组首字均超限，256 输入吞吐及四路的后续 token 耗时也超限。不能以不同主机的绝对耗时推断调度改动的效果。

| 输入 / 并发 | 吞吐比 | 首字 P95 比 | 后续 P95 比 | 最长间隔中位数 ms |
| --- | ---: | ---: | ---: | ---: |
| 26 / 1 | 1.074 | 1.300 | 0.819 | 74.34 / 59.12 |
| 26 / 4 | 1.031 | 1.260 | 0.920 | 649.77 / 766.97 |
| 256 / 1 | 0.755 | 1.507 | 0.780 | 91.36 / 80.16 |
| 256 / 4 | 0.763 | 1.383 | 1.391 | 1048.12 / 1430.71 |

* [限定 AVX2 的 HTTP 对照](https://github.com/aiqubits/quantinfer/actions/runs/52511658249) 产物 18141588075。Xeon Platinum 8573C，服务核 0、客户端核 2，模型 0d9f499a861a。四组通过。四路 256 的最长间隔中位数为 llama.cpp 的 1.126 倍。较早 [f73fb26](https://github.com/aiqubits/quantinfer/actions/runs/52482878873) 同型号处理器上的该项为 7107.35 / 2211.18 ms，约 3.214 倍。两次独立运行只供诊断，尚无同机交替测量两个 QuantInfer 版本的结论。

| 输入 / 并发 | 吞吐比 | 首字 P95 比 | 后续 P95 比 | 最长间隔中位数 ms |
| --- | ---: | ---: | ---: | ---: |
| 26 / 1 | 1.235 | 0.995 | 0.679 | 101.55 / 71.98 |
| 26 / 4 | 1.086 | 0.996 | 0.901 | 1389.30 / 1382.76 |
| 256 / 1 | 0.937 | 1.141 | 0.711 | 118.37 / 95.51 |
| 256 / 4 | 0.956 | 1.055 | 1.063 | 2208.57 / 2485.88 |

### 严格 Q4_0 的 AVX‑512 行块试验

* 本机 Xeon Platinum 8370C 读取校准 GGUF 5ab343f758ea 第 0、12、24 层五种矩阵形状的实际权重，激活为固定种子的合成输入。交替比较每次最多六行和八行。截取 1024×48、2048×32、3072×16 的完整输出面板，逐位一致。分别固定三个逻辑核，每核每层测 69 轮。24 行进程 CPU 耗时比中位数依次为 0.988、1.005、1.010，64 行为 1.022、1.020、0.996。另试预先验证各输入行的切片以减少量化块内部的边界检查，八行、三种深度比值为 1.064、0.968、1.111。上述改法均未纳入默认内核。

### 418f5d0 的 AVX2 校准 Q4_K

* [扩展任务](https://github.com/aiqubits/quantinfer/actions/runs/52509758828) 产物 18140731281、18141733057。用当时的配对检查器强制两侧均为 AVX2，从参考和各位置分数重算通过。模型 a8faa882049d。PIQA 256 题原始和归一化命中数依次为参考 176、183，有序路径 175、181，整数路径 175、182。8192 个预测位置困惑度为 54.888355、58.222607、58.347572。后续整机验收单独记录。

### 在有序 AVX2 预填充中复用紧凑 KV

* 对照 33d6b8f。16 个查询头、8 个 KV 头、每头 128 维。一个工作区只有一组八通道分数时，将末尾尚未写入的完整输出行暂借给前面的查询组。对可见位置数 n，保留 `ceil(n / 129)` 行再向上对齐到四行。每行能容纳 2048 个 F32，前面查询的可见长度同时缩短。这样可用两组以上的分数，对每六个键只展开一次就能计算两个四行查询块。末尾用调用方原有分数缓冲重新计算并完整覆盖借用区。没有额外堆分配，保留所有乘加顺序和因果掩码。
* 仅处理每区 32～128 行且可见位置不超过 2048 的完整四行块。F16 从 256 个位置起，Q8_0 从 1024 起。Q8_0 的短输入收益不稳定，初测 32 行、512 个位置为 1.009。其他长度、F32、分页、原有多组分数和不足四行的尾部保留原规则。
* 在 Xeon Platinum 8370C 三个逻辑核上分别交替运行新旧 AVX2 内核，采用固定种子输入，每组先逐位核对结果。交换执行顺序，每轮按 ABBA 或 BAAB 测线程 CPU 时间。512 个位置以下每核 13 轮，其余 7 轮，先取每核比值中位数，再取三核中位数。F16 的 11 个形状中 10 个改善，形状间中位比 0.781。Q8_0 五个形状均改善，中位比 0.865。共享主机存在抢占和其他本地负载，仅作内核诊断。

| 查询行数 | 可见位置 | F16 新旧耗时比 | Q8_0 新旧耗时比 |
| ---: | --- | --- | --- |
| 32 | 256 / 512 / 1024 / 1536 / 2048 | 0.710 / 0.781 / 0.878 / 0.841 / 0.879 | 原路径 / 原路径 / 0.846 / 0.882 / 0.918 |
| 64 | 256 / 512 / 1024 / 2048 | 0.736 / 0.838 / 0.779 / 1.017 | 原路径 / 原路径 / 0.772 / 0.865 |
| 128 | 256 / 512 | 0.773 / 0.780 | 原路径 / 原路径 |

* 单组分数用逐块计算作对照，覆盖切换边界、末尾三行未处理区、借用区覆盖、非有限未来值及工作区哨兵。本机发布版 SIMD 测试 95 项通过、10 项手动跳过，Clippy、格式、wasm32 编译、185 项基准脚本测试及任务参考测试通过。复核 AVX‑512 的 18139717868 全部九个进程，原验收结果保持一致。
* `qwen3-kv.yml` 可手动指定 `cpu_isa=avx2` 或 `cpu_isa=avx512`，默认自动选择。质量和两个存储格式的 CLI 共用该选择，逐次核对独立 EOS、预热和计时进程。AVX2 紧凑 KV 的分数工作区上限为每个工作线程每个位置八个 F32。公开任务可联合使用 `kv_q8=true` 和 `avx2_only=true`，两侧分别核对请求与实际指令集。公开题目不能覆盖所有长前缀，2048 输入另用 KV 专项验收。

* 对 2048 个可见位置单独补测，每核每种配置 17 轮。按 32、64 行排列，F16 比值为 0.913、0.811，Q8_0 为 0.982、0.821。第一轮 F16 64 行的 1.7% 变慢未在三核中位数重现，单核仍有 1.054。保留两轮观测，整模型质量、内存和速度待主分支专项确认。

### 有序 GQA 的分数归一化

* 对照 c112503。AVX2 和 AVX‑512 的有序预填充在 64～8192 个位置内尝试复用每通道的双精度倒数。计算分母时按原来的键顺序相加，同时求所有查询可见部分的最小分子。对可能产生次正规结果的块、非有限分母、非默认浮点控制字以及末尾的因果三角区，继续逐项执行 F32 除法。更短和更长的输入跳过最小值检查。未改变指数、点积、因果掩码及值向量的归约次序。
* 对正常的二进制单精度分子、分母及正规结果，把精确商按二的幂缩放至 [1, 2)，得到分数 A/B，B 小于 2²⁴。这个区间内相邻 F32 的中点是奇数除以 2²⁴，距离精确商至少 1/(B × 2²⁴)，大于 2⁻⁴⁸。按最近舍入的 F64 倒数再乘分子的累计误差在该区间小于 2⁻⁵⁰，转换回 F32 不会跨越中点。保护条件对次正规数很重要。以 2⁻¹⁴⁹ 为单位，147 除以 98 正好在 1 和 2 中间，直接除法取偶数 2，未经保护的双精度倒数相乘会得到 1。新增测试在每个通道分别复现该例。
* 本机另用独立驱动遍历分母的 2²³ 种显式尾数，尾数序号对 13 取模作为无偏指数，每项测 16 个分子，包含正常结果下界和相邻浮点数。两种指令集各 134217728 个商与直接 F32 除法逐位一致。这覆盖全部分母尾数，未穷举所有指数与分子组合。
* Xeon Platinum 8370C 分别固定三个逻辑核。计时包括复制初始分数和完整因果 softmax，保留预热后的全部交替样本。每轮按 ABBA 或 BAAB 比较线程 CPU 耗时，表中为合并三核的逐轮比值中位数。两轮从相同种子生成有符号整数，分别乘以 2×10⁻⁹、10⁻⁸，每核每种形状各测 77、159 轮。首轮 AVX2 的 8192 位置有波动，复测仍保留原数据。

| 位置 | AVX2 首轮 | AVX2 扩大输入范围 | AVX‑512 首轮 | AVX‑512 扩大输入范围 |
| ---: | ---: | ---: | ---: | ---: |
| 26 | 1.0013 | 0.9941 | 0.9986 | 0.9995 |
| 64 | 0.9717 | 0.9731 | 0.9318 | 0.9145 |
| 128 | 0.9904 | 0.9662 | 0.9423 | 0.9137 |
| 256 | 0.9897 | 0.9615 | 0.9273 | 0.9094 |
| 512 | 0.9802 | 0.9612 | 0.9319 | 0.9211 |
| 1024 | 1.0056 | 0.9626 | 0.9456 | 0.9251 |
| 2048 | 0.9958 | 0.9682 | 0.9209 | 0.9215 |
| 4096 | 0.9899 | 0.9657 | 0.9472 | 0.9412 |
| 8192 | 1.0688 | 0.9667 | 0.9341 | 0.9616 |

* 发布版 SIMD 单元测试 97 项通过，另手动运行 AVX2、AVX‑512 分组 GQA 两项检查，单组和多组分数的输出逐位一致，最大可见位置数为 8192。Clippy、格式和 wasm32 编译通过。共享主机的算子耗时有波动。整机首字、解码、内存及与 llama.cpp 的对照仍需主分支配对。

### c112503 的 AVX2 紧凑 KV 和 e4cd93a 的严格 Q4_0 增量

* [AVX2 F16 KV](https://github.com/aiqubits/quantinfer/actions/runs/52515308826)，产物 18143666934，EPYC 9V74，模型 d04640e20876。核对源码、协议、参考摘要、逐位置质量、EOS、预热和所有计时进程的实际指令集，从原始报告重算通过。四组分块均一致，14 个位置的最大 logit 误差 0.014786，最大 KL 2.245e-7，前十重合至少 10。KV 与工作区占 F32 的 0.5，首字耗时比 0.9915，解码吞吐比 0.9950，峰值 RSS 比 0.9181。
* [AVX2 Q8_0 KV](https://github.com/aiqubits/quantinfer/actions/runs/52515314857)，产物 18143457806，EPYC 9V74，模型 d04640e20876。同样重算通过，四组分块均一致，14 个位置最大 logit 误差 0.507919，最大 KL 3.854e-4，前十重合至少 9。KV 与工作区占 F32 的 0.28125，首字耗时比 0.9642，解码吞吐比 1.0683，峰值 RSS 比 0.8458。
* e4cd93a 与 2e2af4f，GGUF 0d9f499a861a，glibc 2.43。以 e4cd93a 的检查器重放两次配对。每次的两端状态摘要相同，工作区与 KV 分配比均为 1。两台主机五组常规检查均通过，2048 双线程首字均未降低 15%。
* [AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52516903456)，产物 18142398144，Xeon 6975P-C，状态 5244a2561091…，2048 从 14341.04 降到 12396.12 ms，降低 13.56%。[AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52516911175)，产物 18142853840，EPYC 9V45，状态 8bcf4745c0e1…，2048 从 16315.95 降到 15566.93 ms，降低 4.59%。

| token / 线程 | AVX‑512 首字耗时比 | 解码吞吐比 | 峰值 RSS 比 | AVX2 首字耗时比 | 解码吞吐比 | 峰值 RSS 比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 26 / 1 | 0.9671 | 1.0156 | 1.0002 | 0.9810 | 0.9896 | 1.0001 |
| 26 / 2 | 0.9650 | 1.0162 | 1.0002 | 0.9379 | 1.0102 | 1.0002 |
| 256 / 1 | 0.9578 | 1.0214 | 1.0002 | 0.9802 | 1.0095 | 1.0002 |
| 256 / 2 | 0.9495 | 1.0217 | 1.0002 | 0.9791 | 1.0171 | 1.0001 |
| 2048 / 2 | 0.8644 | 1.1241 | 1.0002 | 0.9541 | 1.0099 | 1.0001 |

### 418f5d0 的 AVX2 校准 Q4_K 整机配对

* [同一轮扩展任务的整机阶段](https://github.com/aiqubits/quantinfer/actions/runs/52509758828)，产物 18141669915，EPYC 9V74，模型 a8faa882049d。用 418f5d0 的检查器从日志复算 5 对。六组贪心序列与 llama.cpp 相同，五组通过。按 26 单双线程、256 单双线程、2048 双线程生成 8 和 128 个 token 排列，首字耗时比分别为 0.7967、0.8339、0.8216、0.8763、0.8651、0.8650，解码吞吐比分别为 1.2708、1.4425、1.3676、1.4558、1.9507、1.8861。
* 256 单线程解码速度为 23.62、20.05、25.90、26.16、26.34 token/s。最大与最小值之比为 1.3141，超过稳定性上限 1.25。该组 llama.cpp 为 1.0060。尽管质量和速度中位数均过线，保留整机不通过的判断。

### F16 KV 的 128 维头整行转换

* 相对 e4cd93a，x86_64 检测到 AVX 和 F16C 后，在一次调用内连续转换 16 组八个元素。原通用路径在此次发布构建中每八个元素调用一次带 F16C 的函数。其他平台、无 F16C 主机沿用通用转换。未改变 KV 布局、分数空间或浮点累加次序。
* 覆盖全部 65,536 个半精度编码，与原转换逐位比较，并检查偏移输入和输出两侧的哨兵。独立转换 512 个头，交替 ABBA 和 BAAB 计时，预热后 157 轮。Xeon 8370C 三个逻辑核分别绑定测得中位耗时比 0.5091、0.3137、0.3262。
* 用确定性 F16 KV 和 F32 查询比较 16 个查询头、8 个 KV 头的完整有序 GQA。每次只给一组分数空间，AVX2 为 8 路，AVX‑512 为 16 路。检查所有输出位后，以线程 CPU 时间测每核配对中位数，取三个逻辑核的中位数。可见长度小于 512 时测 31 轮，其余测 7 轮。共享环境单核有波动，最慢比值为 1.222。

| 起点 + 行数 | AVX2 新旧耗时比 | AVX‑512 新旧耗时比 |
| --- | ---: | ---: |
| 0 + 8 | 0.883 | 0.802 |
| 0 + 24 | 0.745 | 0.644 |
| 32 + 32 | 0.829 | 0.814 |
| 96 + 32 | 0.792 | 0.890 |
| 224 + 32 | 0.857 | 0.816 |
| 480 + 32 | 0.777 | 0.894 |
| 992 + 32 | 0.762 | 0.777 |
| 2016 + 32 | 0.649 | 0.786 |
| 1984 + 64 | 0.738 | 0.691 |

* 这一版发布配置下 SIMD 单元测试通过 98 项，10 项默认忽略，Clippy、格式和 wasm32 编译通过。仅改动 F16 转换，整机质量、RSS 和性能须在新提交上分别指定 AVX2 和 AVX‑512 验收。

### e4cd93a 的严格 Q4_0 和 llama.cpp 对照

* [AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52516917686)，产物 18143432183，EPYC 9V74，模型 0d9f499a861a。按对应版本复核 5 对进程日志、贪心序列和独立算子追踪。六组序列相同，稳定性和解码速度均通过，预填充和首字均未通过。两个 256 及 2048 生成 8 个 token 的全请求额外超过 1.10 上限。下表前三个比值均以 llama.cpp 为分母，最后两列以独立追踪的预填充各算子耗时之和为分母。

| 输入 / 线程 / 输出 | 首字耗时比 | 解码吞吐比 | 请求耗时比 | 投影占比 | GQA 占比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 26 / 1 / 8 | 1.1984 | 1.4432 | 0.9189 | 94.62% | 0.68% |
| 26 / 2 / 8 | 1.2139 | 1.5669 | 0.8492 | 91.34% | 1.22% |
| 256 / 1 / 8 | 1.4263 | 1.5609 | 1.2974 | 94.24% | 4.08% |
| 256 / 2 / 8 | 1.4343 | 1.5338 | 1.2606 | 91.51% | 4.58% |
| 2048 / 2 / 8 | 1.2362 | 1.9200 | 1.2005 | 71.90% | 24.97% |
| 2048 / 2 / 128 | 1.2449 | 1.8756 | 0.9001 | 71.76% | 24.89% |

### 配对计时稳定性与有序 GQA 的诊断

* 同文件 CLI 报告为不稳定的组列出每项超限指标、对应运行时、最大最小值和预热后的配对编号。CPU 被宿主机占用的时间比例单列。请求耗时仍从每对进程自己的首字和解码速率合成，拒绝合成溢出的输入。保持原有 1.25 和 1% 上限以及摘要格式。
* 188 项基准测试通过。在本地保留的 204 份同文件报告上逐组检查摘要，1242 组全部一致，45 组不稳定且均给出具体原因。另对 18141669915、18143432183 从进程日志完整重算，前者精确定位到 QuantInfer 的 256 单线程解码，第 5 对 26.3426 和第 2 对 20.0457 token/s。后者仅性能差距超限。
* Xeon 8370C 上另试把有序 F32 GQA 的临时累加放入已经读取完的转置查询数组，最后写回各行。三个逻辑核分别固定，逐位相同后做交替配对，长度至少 512 时每核 9 轮。64 行、可见位置数 512、768、1024、1536、2048 的跨核中位耗时比在 AVX2 为 1.080、1.016、1.033、1.036、1.038，在 AVX‑512 为 0.915、0.984、1.092、1.108、1.011。保留现有写回路径。

### e4cd93a 的严格 Q4_0 AVX2 和 llama.cpp 对照

* [AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52516924233)，产物 18144312461，EPYC 7763，模型 0d9f499a861a。e4cd93a 与 d66e38e 两版检查器从进程日志复算结论相同。每组 5 对，六组贪心序列相同且稳定，解码达到对应门槛，六组预填充和首字均超限。全请求仅 2048 输入、128 输出通过。与 AVX‑512 报告相同，短输入的主要时间在矩阵投影。

| 输入 / 线程 / 输出 | 首字耗时比 | 解码吞吐比 | 请求耗时比 | 投影占比 | GQA 占比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 26 / 1 / 8 | 1.3070 | 1.0067 | 1.1483 | 94.65% | 0.60% |
| 26 / 2 / 8 | 1.3281 | 1.0313 | 1.1301 | 92.55% | 1.24% |
| 256 / 1 / 8 | 1.4938 | 1.1336 | 1.4104 | 94.87% | 3.69% |
| 256 / 2 / 8 | 1.5283 | 1.1079 | 1.4309 | 92.76% | 4.15% |
| 2048 / 2 / 8 | 1.3399 | 1.7215 | 1.3121 | 77.20% | 20.29% |
| 2048 / 2 / 128 | 1.3476 | 1.6869 | 1.0290 | 76.87% | 20.36% |

### c112503 的 Q8_0 KV 扩展质量和 62acd10 的 F16 KV 整机验收

* [Q8_0 KV](https://github.com/aiqubits/quantinfer/actions/runs/52515320875)，参考 18141613471、质量 18143648942，固定 AVX2，校准 Q4_0 模型 5ab343f758ea。使用 c112503 的配对检查器从分数重算通过。参考、F32 KV、Q8_0 KV 在 256 道 PIQA 的原始命中为 176、174、174，归一化命中均为 183。8192 个位置的困惑度分别为 54.888356、61.863607、61.916651。Q8_0 / F32 缓存困惑度比为 1.000857。
* 62acd10 [AVX2](https://github.com/aiqubits/quantinfer/actions/runs/52518765360) 产物 18144341567，[AVX‑512](https://github.com/aiqubits/quantinfer/actions/runs/52518771260) 产物 18145000826。模型 d04640e20876，重算冻结协议、四组逐位置质量和分块结果、首个 EOS 与所有进程的实际指令集、计时和内存。两边均通过，最大 logit 误差 0.021640，最大 KL 2.245e-7，前十重合均为 10，KV 与工作区占比 0.5。下表是同机 F16 / F32，对照组为 F32 缓存，不能据此估计相对旧版 F16 的增益。

| 处理器 / 指令集 | 首字耗时比 | 解码吞吐比 | 峰值 RSS 比 |
| --- | ---: | ---: | ---: |
| EPYC 9V45 / AVX2 | 0.9882 | 0.9781 | 0.9181 |
| Xeon 6973P-C / AVX‑512 | 1.0029 | 0.9304 | 0.9181 |

### 原生 Q8_0 的块编码和缓存写入

* 相对 d66e38e，保留峰值、非有限输入检查、尺度和除法。将幅值限幅到 127 后加上 2²³，此区间内相邻 F32 相差 1，结果的最低字节直接给出取整值。仅在恰好向下舍入了 0.5 时进一，最后恢复符号。这样精确保留半值远离零的规则。极小次正规尺度可能让比值达到 190，限幅必须在取低字节前完成。
* 在本机 Xeon 8370C，通用 x86_64 发布构建原先每块有 32 次标量浮点转整数，新内核直接用成组比较和打包，无需额外指令集。先试过加带符号的半单位前驱值再截断，仍生成逐项转换，且实测无稳定收益，未采用。
* 两个独立优化构建的量化库对 1048576 个固定种子的随机位型块比较是否拒绝、有效块的尺度和 32 个编码，全部相同。另测稠密有限输入，复用输出容量，单线程逐核绑定。每组转换至少 32768 个块，交替 ABBA、BAAB，预热后测 61 轮线程 CPU 时间。下表为新旧耗时比，仅涵盖量化和写入。共享主机有波动，须单独复核整模型质量和 KV 配对。

| 每批块数 | 逻辑核 0 | 逻辑核 1 | 逻辑核 2 | 跨核中位数 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.5851 | 0.6591 | 0.6504 | 0.6504 |
| 32 | 0.5978 | 0.5426 | 0.6490 | 0.5978 |
| 256 | 0.6395 | 0.6190 | 0.6536 | 0.6395 |
| 4096 | 0.6171 | 0.5927 | 0.5840 | 0.5927 |
| 8192 | 0.6417 | 0.6216 | 0.6798 | 0.6417 |

* 用独立程序逐项对比 d66e38e 的取整公式，另运行发布版 `all_finite_q8_inputs_match_scalar_rounding` 与标量 `round().clamp(-127., 127.)` 对照。两次均覆盖 4278190080 个有限 F32 位型，全部一致。新增次正规尺度越界检查，量化库默认 33 项通过，另单跑上述穷举 1 项。运行时 104 项通过、15 项默认忽略，含 10 项缓存测试。Clippy、格式和 wasm32 检查通过。

## 分阶段进度

| 优先级与轮次 | 已有实现与剩余证据 |
| --- | --- |
| P0 01 | 性能门槛、算子追踪、配对质量控制已落地。校准 Q4_0 严格路径的扩展质量检查通过。 |
| P0 02–04 | Q4 GGML 重排、严格 SIMD、动态 VNNI 分组均已接入。校准 VNNI 小样本与扩展配对均通过。严格路径整体验收未通过。7dd7c7c 的校准 VNNI 有序组合已通过 256 题与 8192 个困惑度位置的扩展配对。AVX2 新行块已通过内核配对和 26～2048 输入的整模型逐位复核。AVX‑512F 已增加五至八行有序块，双线程 16～48 行也按每线程行数分组。显式行循环和 AVX‑512F 查表已通过内核配对，整模型输出和解码通过，预填充六组均落后。97414ba 的严格 GGUF 双线程 2048 首字比 968f70f 降低 34.61%，五组全部达标。d51821a 八行交错 VNNI 加在线注意力八组五对全部通过。余一至七行的 VNNI 尾块已通过真实投影配对及整模型逐位复核，整机性能另验。1024aa7 批量量化后截至 2048 的六组均通过。显式 AVX2 整数路径已实现，26、256、2048 输入与 VNNI 逐位一致，标准与强制 AVX2 扩展质量通过。此前仅限定 Q4 点积时 256 输入首字未通过。限定双方 AVX2、启用在线注意力后，2440f38 截至 4096 的七组全项通过，d01f1b3 至 8192 的八组全项通过。 |
| P0 05 | 显式相同浮点输出头与嵌入共享，保留不同权重。共享 BF16 精确驻留已接入。改进版已通过内部配对。独立 BF16 头合成配对通过。TinyLlama 冷读输出、面板覆盖、125 MiB 权重节省和重新配对计时均通过。 |
| P0 06–07 | Q4_K、Q5_K、Q6_K 与 Q8_K 的直接整数点积已通过小样本质量配对。Q6_K 扩展质量与旧版解码对标通过。cbd4a2b 的 VNNI 在线组合通过六组整机对标。扩展 Q4_K、Q5_K 未校准的严格和整数路径均未通过。首轮校准 Q4_K、Q5_K 的两侧扩展质量均未达标。扩大局部搜索并按实际 F16 尺度重新拟合后，扩展质量仍未达标。第二组全块尺度通过抽样块误差检查，校准 Q4_K、Q5_K 扩展任务均仅严格路径通过。局部倍率降低激活误差，校准 Q5_K 整数路径扩展质量通过。十六档激活的校准 Q4_K 整数路径也通过扩展质量。四行复用已通过逐位检查与四种格式的标准质量验证。严格 GGML 的十六行复用、SIMD 解包和八列转置通过逐位与内核配对。GGML 单行字节转置通过逐位和内核配对。原生 QIF 十六行分块通过逐位、单层配对和工作负载矩阵。单行直接累加通过逐位检查，整机性能待验收。AVX2 校正与 AVX‑512 VNNI K 点积通过内核配对。701b114 的校准 Q5_K 通过解码对标，此前 Q6_K 双线程短输入仍未达标。新的 Q6_K 面板通过 AVX2 整机六组配对，VNNI 交错点积通过内核配对和整机六组解码，256、2048 输入的首字未达标。通用严格 AVX2 输出行已增加 8/24/32 行复用，Q6_K 短上下文解码及六组首字仍未达标。严格 Q6_K 的 AVX2 和 AVX‑512 常驻权重已通过逐位验证。3444104 限定 AVX2 的五组解码和一组首字通过。e7ae83e 限定 AVX‑512 的首次计时两组波动超限，复测六组解码通过，扩展质量通过，六组首字未通过。严格 Q4_K、Q5_K 新面板已覆盖 AVX2 和 AVX‑512，Q4_K 的 AVX‑512 五对解码通过，首字未达标。双步长 Q5_K 的在线和有序两种校准整数路径均通过扩展质量。Q4_K 已撤销双步长，16 输入独立倍率通过内核对照，在线与有序 AVX2 扩展质量均未通过。公共尺度拟合版在线组合通过扩展质量和 AVX2 六组整机对标，有序组合归一化 PIQA 仍差一题。峰值和整组误差筛选造成在线扩展质量回退，已撤回。新 127/126 两种起始尺度降低两批投影误差，有序与在线两组 AVX2 扩展质量通过，整机另验。 |
| P0 08–09 | 16/8/128 的因果 GQA 分块、双线程与 4K～32K 合成检查已覆盖。F32 宽内核在短输入上使用栈分数和混合宽度尾行，从 128 个可见位置起按查询数限制工作区，23496b2 与 571bdb5 的内存复验已通过。已有前缀的 AVX2 窄内核在 512 个可见位置以下已支持有界栈分组。非整八行的 F32 续写已通过混合宽度的逐位、工作区和双线程整模型复核。AVX‑512 共享查询转置后，严格增量为 9.12%，仍未通过，VNNI 与在线组合已通过标准及扩展质量、六组整机及四组单核短输入 HTTP 对标。QIF 2048 双线程内部目标已通过。其他头型的连续注意力已通过逐位检查，在线 softmax 与校准 VNNI 的标准质量通过，4K 和 8K 首轮及跨查询块对标均通过。有序 AVX2 和 AVX‑512 查询分块已通过内核配对、内存边界和整模型逐位核对。F32 解码值累加、长输入预取和连续 KV 四头分组通过单层配对，长输入整机待验收。AVX2 与 FMA 在线内核已通过抽样数值、单层配对及限定 AVX2 的 Q6_K 和 Q8_0 标准质量。八键并行通过逐位与单核对照，校准 Q4_0 双方限定 AVX2 的在线组合至 8192 输入八组均通过。有序 AVX2 共用向量 softmax，短输入分组通过三种 KV 的内核对照，5d9d136 双端限定 AVX2 的严格整机 26 输入通过，256 和 2048 首字超限。AVX‑512 及 AVX2 加 FMA 的短前缀向量指数和因果尾部打包已完成内核配对和真实模型逐位验证。打包后的整机验收待复核。453e63f、3c96d88 整机复核的增量降幅为 9.37%、9.81%。97f0fbd 在 AVX‑512 上首字降幅 5.72%，13bf08b 在 AVX2 上为 4.55%，均未达 15%。中间分块末层已在跨块真实 Q4_0 上逐位核验。 |
| P0 10 | QKV、Gate/Up 共用输入量化和一次线程池调度。双线程严格 K 面板已接入单行分组，AVX‑512 的严格 Q4_K、Q5_K 单、双线程已接入 64 列解码并通过内核配对，34f26e6 的 Q5_K 六组解码通过、预填充未通过。aa6af44 的 Q4_K、Q5_K、Q6_K 解码分别通过 5、2、6 组，完整请求仅 Q6_K 通过 1 组。Q4_0 动态分组整模型对照通过，W8A8 通过解码门槛，K 系列共享输入已通过 Q6_K 与校准 Q4_K 的标准任务和六组解码对标。32 行交错预填充已在 AVX2 和 AVX‑512 VNNI 上覆盖三种 K 格式。Q4_K、Q5_K 局部倍率的内核开销已降低，AVX2 标准质量已通过。8a50b70 的 AVX2 校准 Q5_K 整机六组均通过。 |
| P1 11–13 | W8A8 已通过小样本与扩展质量配对，旧 AVX2 五对性能未通过。新增 AVX2 四行与 VNNI 分组，AVX2 扩展质量通过，双线程短输入解码复测仍未达标。新增 AVX2 分组通过内核和六组解码对标。在线 Q8_0 首轮单线程两组计时波动，3f8d7f2 和 cc19610 复测六组全项通过。双线程 AVX2 F32 常驻权重已完成投影配对和六组解码验收。F32 分块、BF16/FP16 紧凑驻留和 F32 累加已接入。16/32 行权重复用的 48 组内核配对通过，八行复用已测单、双线程，F32 整模型短输入解码与全部预填充未达标。F32 单行四行权重循环已通过逐位检查和六组解码对标，首字仍落后。显式 FMA 预填充通过逐位参考、单层配对和 AVX2 整机标准质量，AVX‑512 收益不稳定，F32 FMA 同机六组解码通过，短输入首字仍落后。配合在线注意力通过扩展质量。原生 BF16 配对点积、三种紧凑布局和公开标准任务已通过，三种紧凑布局扩展质量均通过，原生性能因机器而异，整矩阵分组后的 F16 FMA 在 Xeon 8573C 上六组全项通过，cf9a200 在 EPYC 9V74 上短输入仍未通过。BF16 FMA 限定双方 AVX2 在 Xeon 8573C 上六组全项通过，在 EPYC 7763 上双线程短输入首字仍落后。BF16 原生点积六组解码通过，首字仍落后。df1e55b 的 F16、BF16 FMA 在线组合在各自的 Xeon 主机上六组均通过，F32 的 26 输入仍未通过。AVX2 F32 六行分块和双线程分列通过内核配对、整机标准质量和六组解码，8871965 的双线程 FMA 全请求均通过，单线程常驻权重的 FMA 配对有五组全请求通过，26 单线程波动超限。AVX‑512 双面板已通过标准质量。5d9d136 与 caf32fd 的 F32 FMA 在线组合均通过六组全请求。AVX‑512 BF16 FMA 的 13 行复用与双线程 26 行分列已复核标准公开质量和六组解码，首字仍落后。32 行 FMA 相邻权重读取已核对 196 个投影、标准公开质量和 Xeon 8573C 六组完整请求。严格 BF16 限定 1024 列，112 个投影已复核。 |
| P1 14–18 | 原地 SwiGLU 的 AVX‑512 和 AVX2 加 FMA 路径已通过指数全范围扫描与内核配对。共用七次多项式时两路在 glibc 2.41 核对了全部 2³² 个 F32 位型。7fe83f6 的 AVX‑512 查表和四次式也已通过相同的逐位遍历。输入和残差 RMSNorm 已增加有序八行 SIMD，普通 128～1024 宽输入可交替计算两组八行，AVX‑512 支持限长的 16 行有序归约。融合 RMSNorm 与 RoPE 已按两组八头交错，并按输入规模选择 16 通道旋转。已有逐次前向复用旋转表、原地 SwiGLU、单次指数 softmax、F16 KV 和 Top‑K 分区。贪心多路选择、有界小 K 已逐位核对候选并通过 24480 次采样对照。显式 Q8_0 KV 的存储、预算、直接 SIMD 和回退已接入。旧版进程配对通过，短输入数值与扩展 PIQA 未达标。旋转通道平衡通过含 2048 输入的数值和分配检查，独立进程配对通过，扩展 PIQA 得分为 173/256，距下限差一题。块间正交变换已通过短长输入数值、独立进程与扩展质量验收，PIQA 回到 174/256。F16 和 Q8_0 的 AVX‑512 预填充已通过独立进程配对，Q8_0 的 AVX2 扩展质量复核通过。041b33d 的 Q8_0 KV 通过 AVX‑512 标准质量及独立进程复测。AVX2 现可在单组分数内借用输出行共享紧凑 KV，新增指令集限定的独立进程与公开质量复测待验收。仍需完成全量回归。 |
| P1 19–22 | 多种 MHA、MQA、GQA 头型通过合成验证。LoRA 分组与直接累加通过合成逐位对照。T‑MAC 八列 AVX2 和十六列 AVX‑512F 的预打包路径通过逐位对照，加载后跨请求复用已通过合成模型验证。T‑MAC 直接生成位平面通过整模型输出和内存检查，短输入加载中位数降低，26、256 和 2048 同机五对曾通过。951e27e 在 2048 的解码复验失败，c539337 的三组复测全部通过。真实秩 8 适配器已通过 26 和 256 token 整模型复核。T‑MAC 2048 token 的生成、KV 与工作区对照通过，实际 AVX‑512F 命中已确认，TinyLlama 的 26、256 和 1920 token 已通过跨模型查表命中、输出复核和 AVX2 五对计时验收。 |
| P2 23–26 | 已有分页存储、直接分页 SIMD 注意力、批调度、克隆隔离与配对服务压测入口。严格 Q4_0 HTTP 已支持双方限定 AVX2 或 AVX‑512。f73fb26 的 AVX2 四组通过，AVX‑512 仅 26 单路全项通过。33d6b8f 的 AVX2 四组和单节点分页通过，AVX‑512 四组首字超限。a77f528 的连续与分页压测已逐轮核对生成和合批计数。严格分页 F32 已支持末层查询选择、双线程按可见长度分工、单页短输入和至 2048 个可见位置的跨页分块。内部连续和分页配对通过，968f70f、1ada339 的 32 token 分页复测通过，前缀克隆及回滚隔离压力通过，严格 Q4_0 跨框架四组均未通过，453e63f 的四组输出相同但 P95 首字仍超限，校准 VNNI 的 26 和 256 token 单核 HTTP 五对对标均通过。显式 AVX2 的双核 26、256 输入已核验四路合批及输出。双核 VNNI 服务已验证长短请求和短输入四路合批，单核 2048 token 顺序注意力对标未通过。显式在线注意力的单核长输入单路和四路均通过。显式 AVX2 加在线注意力的单核长输入也通过两种并发度。双核长短输入及两种并发度均因抢占率未通过。目标吞吐至少达到同条件参考的 90%，首字与逐 token 延迟 p95 不超过 115%。 |
| P2 27–30 | 已有可选 AMX 与回退及多节点并发服务测量入口。AMX 已复用 VNNI 面板，CI 分别报告 tile、单矩阵和分组投影的实际执行情况。手动验收要求原生分组、128 行 QKV 与整机逐阶段命中。Intel 插槽 IMC 读写带宽采集、按物理核隔离的客户端、同流尾延迟比较与节点内存权限核验已通过离线检查。AMX 有符号点积真机 128 行 QKV 逐位通过。交叠缩放与点积后，c573c99 与 041b33d 的单、双线程九对中位耗时均低于同机 VNNI，453e63f 的双线程逐对中位比为 1.0108。dacb18e、c573c99、3c96d88、96bf3ef 与 46a73e3 的校准 AMX 组合均已通过六组整机对标。多 NUMA 的调度、绑核、带宽和尾延迟仍需专用环境验证。 |
