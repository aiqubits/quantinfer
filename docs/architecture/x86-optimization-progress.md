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

Q4 仅重排完整 16 输出通道，每组 32 个输入。带符号的缩放、半字节及总权重字节数均保留。Q/K 置换先于重排。尾部尺寸、标量、非 x86 和已有 AMX 专用路径保留原实现。逐位比较分别对照原严格路径和原动态 Q8 路径。分组 QKV 和 Gate/Up 共享输入及线程池，LoRA 和混合精度保留独立投影。RoPE 表按本次请求各自的绝对位置生成，跨层复用。F16、F32 注意力均限制在两个独立查询范围，每个范围最多保留 8 行分数。32K 单线程合成测试使用 1 MiB 分数缓冲，双线程的规划上界为 2 MiB，另计解码及其他工作区。

```sh
cargo test --release --locked -p quantinfer-backend-cpu -p quantinfer-backend-cpu-simd -p quantinfer-runtime --features quantinfer-backend-cpu/simd --lib
for probe in ggml_panel_probe ggml_group_probe top_k_probe gqa_thread_probe long_context_dispatch_4k_to_32k
do
  cargo test --release --locked -p quantinfer-backend-cpu -p quantinfer-runtime --features quantinfer-backend-cpu/simd --lib "$probe" -- --ignored --nocapture --test-threads=1
done
```

## 质量与性能门槛

- [6e29a9a 校准质量](https://github.com/aiqubits/quantinfer/actions/runs/52108025659) 同一份 GGUF 的 F32 激活和 VNNI 均为 PIQA 23/32，按 token 归一化 22/32。1024 个 WikiText 预测位置的困惑度比值分别为 1.13925 与 1.14911。固定参考为 22/32 和 23/32，每项最多损失 2 题，困惑度比值上限 1.25。
- [该版未校准对照](https://github.com/aiqubits/quantinfer/actions/runs/52108029428) 只有 19/32 和 19/32。该次机器缺少 VNNI，整数侧没有有效报告。[4efe892 校准复测](https://github.com/aiqubits/quantinfer/actions/runs/52109339899) 的 F32 对照为 23/32 和 22/32，整数侧同样缺少指令集。早期校准通过不能替代当前版本复验。
- [f54e96f 内存检查](https://github.com/aiqubits/quantinfer/actions/runs/52108280503) 已通过。后续版本分别跟踪 [QIF 工作负载](https://github.com/aiqubits/quantinfer/actions/runs/52109450899)、[F16 KV](https://github.com/aiqubits/quantinfer/actions/runs/52110551487)、[内存](https://github.com/aiqubits/quantinfer/actions/runs/52110555553) 和 [GGUF 对照](https://github.com/aiqubits/quantinfer/actions/runs/52109334856)。
- llama.cpp 固定在 `0ec4027a2a0183de87c007069adddc06e665f7de`。同一 GGUF、相同 token ID、绑核、贪心、F32 KV。预热后诊断测 3 对，正式测 5 对。要求输出一致、每项最大与最小耗时或速率之比不超过 1.25、steal 不超过 1%。Q4_0 预填充、首字和请求总时长均不超过对照的 110%，短上下文解码吞吐至少持平，2048 上下文至少达到 110%。现有其余格式的解码门槛为 95%。只认正式报告的 `accepted=true`。内部回归另按固定基线验收。
- 手动对比默认使用严格路径。可选输入 `vnni_quality_run` 只接受相同 main 提交、校准质量已通过的执行号。复用验证集 token，重建并校验重要性矩阵与模型摘要，检查预填充和解码均有 VNNI 调用。缺少硬件或证据时终止。保持现有触发方式。

## 分阶段进度

| 优先级与轮次 | 已有实现与剩余证据 |
| --- | --- |
| P0 01 | 性能门槛、算子追踪、配对质量控制已落地。扩大到 256 题、8192 个预测位置仍待完成。 |
| P0 02–04 | Q4 GGML 重排、严格 SIMD、动态 VNNI 分组均已接入。待最新提交的校准质量及五对端到端验收。 |
| P0 05 | 显式相同浮点输出头与嵌入共享，保留不同权重。低精度驻留和独立头仍需优化。 |
| P0 06–07 | K 系列已有分块解码。Q4_K、Q5_K、Q6_K 与 Q8_K 的直接整数点积及质量门槛待完成。 |
| P0 08–09 | 16/8/128 的因果 GQA 分块、双线程与 4K～32K 合成检查已覆盖。在线 softmax、更多头型及长上下文端到端验收待完成。 |
| P0 10 | QKV、Gate/Up 共用输入量化和一次线程池调度。待整模型对照。 |
| P1 11–13 | 待验证 W8A8、F32 分块与可选 FMA、BF16/FP16 原生计算。 |
| P1 14–18 | 已有 RMSNorm 与 RoPE 融合、逐次前向复用旋转表、原地 SwiGLU、单次指数 softmax、F16 KV 和 Top‑K 分区。仍需 SIMD 覆盖、量化 KV 和完整回归。 |
| P1 19–22 | LoRA、T‑MAC、工作区、ISA 分派、跨模型头型仍需逐项验证和性能测量。 |
| P2 23–26 | 已有分页存储和批调度基础。直接分页注意力、前缀隔离和连续批处理待服务压测。目标吞吐至少达到同条件参考的 90%，首字与逐 token 延迟 p95 不超过 115%。 |
| P2 27–30 | 已有可选 AMX 与回退。AMX 真机及多 NUMA 的调度、绑核、带宽和尾延迟仍需专用环境验证。 |
