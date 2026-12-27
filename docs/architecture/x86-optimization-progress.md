# x86 CPU 算子优化与验收记录

主场景为 Qwen3-0.6B、Q4_0、1～2 个物理核心、单请求。所有数字都绑定测量时的提交和输入。GGML 输出行与原生 QIF 使用不同量化轴，结果分开记录。严格路径默认启用原有算术顺序，动态 Q8 需显式选择。当前尚未通过整模型同机对标。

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
for probe in ggml_panel_probe ggml_group_probe top_k_probe integer_product_probe float_tile_probe gqa_thread_probe long_context_dispatch_4k_to_32k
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
- llama.cpp 固定在 `0ec4027a2a0183de87c007069adddc06e665f7de`。同一 GGUF、相同 token ID、绑核、贪心、F32 KV。预热后诊断测 3 对，正式测 5 对。要求输出一致、每项最大与最小耗时或速率之比不超过 1.25、steal 不超过 1%。Q4_0 预填充、首字和请求总时长均不超过对照的 110%，短上下文解码吞吐至少持平，2048 上下文至少达到 110%。现有其余格式的解码门槛为 95%。只认正式报告的 `accepted=true`。内部回归另按固定基线验收。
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

AVX2 的实验选项 `--integer-activations` 仅处理 GGML 输出行中的 Q4_K、Q5_K、Q6_K 和 Q8_0。K 系列每 256 项使用一个动态激活尺度和 16 个局部和，Q8_0 每 32 项一个尺度。每次投影只量化一次输入。原生 QIF、Q4_0 和严格默认模式保持原有路径。此选项与 `--q4-activation-q8`、内存预算和推理配置文件互斥。精度变化需通过配对质量评估。

以下是 `integer_product_probe` 的双线程、128×1024×1024、5 对中位耗时，包含输入量化。只与本机严格浮点激活实现比较。

| 权重 | 严格激活 ms | 动态激活 ms |
| --- | ---: | ---: |
| Q4_K | 57.4563 | 13.7895 |
| Q5_K | 71.6404 | 15.0208 |
| Q6_K | 73.0249 | 13.3325 |
| Q8_0 | 26.6684 | 12.0068 |

四种格式可共享一次独立参考计算，手动执行 `gh workflow run qwen3-task-quality.yml --ref main -f integer_only=all`。每种格式均需在同一权重上比较严格激活和动态激活，两份报告缺一不可。

## 正式对照与浮点投影

[f185ee3 严格 Q4 五对正式对照](https://github.com/aiqubits/quantinfer/actions/runs/52110755674) 未通过性能验收。六组输出均逐 token 一致，稳定性检查通过。26 token 双线程首字时间为 llama.cpp 的 1.825 倍，解码吞吐为 0.772 倍。2048 输入、128 输出、双线程的首字时间为 2.695 倍，解码吞吐为 1.159 倍，整请求时间为 1.810 倍。该组预填充 GQA 占算子时间 52%，解码 GQA 与输出头分别占 44% 和 27%。后续 8×2 GQA 需另行验收。

浮点投影按 4 个输入行和 16 或 32 个输出列分块，沿 K 轴每 64 个元素回写一次，保持逐元素乘加顺序。F16、BF16 权重通过原始位重排后以每元素 2 字节驻留，运算时扩展至 F32。仅将实际加载的紧凑投影计入内存节省，预算预检保留 F32 回退空间。以下是单进程双线程绑核、输入和输出均为 1024 列、六轮轮换执行的中位数。对照和候选使用相同的 F16 可表示权重。共享机器上的内核数据不作为正式验收证据。

| ISA / 输入行 | 旧 F32 ms | 分块 F32 ms | 分块 F16 ms |
| --- | ---: | ---: | ---: |
| AVX2 / 26 | 10.4545 | 6.2705 | 6.2066 |
| AVX2 / 128 | 65.5317 | 24.8893 | 22.7116 |
| AVX‑512 / 26 | 12.8123 | 6.1750 | 5.0638 |
| AVX‑512 / 128 | 67.0945 | 24.0243 | 18.0146 |

## 分阶段进度

| 优先级与轮次 | 已有实现与剩余证据 |
| --- | --- |
| P0 01 | 性能门槛、算子追踪、配对质量控制已落地。扩大到 256 题、8192 个预测位置仍待完成。 |
| P0 02–04 | Q4 GGML 重排、严格 SIMD、动态 VNNI 分组均已接入。待最新提交的校准质量及五对端到端验收。 |
| P0 05 | 显式相同浮点输出头与嵌入共享，保留不同权重。低精度驻留和独立头仍需优化。 |
| P0 06–07 | Q4_K、Q5_K、Q6_K 与 Q8_K 的直接整数点积已接入，待公开质量与对标。 |
| P0 08–09 | 16/8/128 的因果 GQA 分块、双线程与 4K～32K 合成检查已覆盖。在线 softmax、更多头型及长上下文端到端验收待完成。 |
| P0 10 | QKV、Gate/Up 共用输入量化和一次线程池调度。待整模型对照。 |
| P1 11–13 | W8A8 已接入，待公开质量与对标。F32 分块、BF16/FP16 紧凑驻留和 F32 累加已接入。可选 FMA 和原生低精度计算仍待验证。 |
| P1 14–18 | 已有 RMSNorm 与 RoPE 融合、逐次前向复用旋转表、原地 SwiGLU、单次指数 softmax、F16 KV 和 Top‑K 分区。仍需 SIMD 覆盖、量化 KV 和完整回归。 |
| P1 19–22 | LoRA、T‑MAC、工作区、ISA 分派、跨模型头型仍需逐项验证和性能测量。 |
| P2 23–26 | 已有分页存储和批调度基础。直接分页注意力、前缀隔离和连续批处理待服务压测。目标吞吐至少达到同条件参考的 90%，首字与逐 token 延迟 p95 不超过 115%。 |
| P2 27–30 | 已有可选 AMX 与回退。AMX 真机及多 NUMA 的调度、绑核、带宽和尾延迟仍需专用环境验证。 |
