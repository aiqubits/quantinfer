# CPU execution

`CpuScalar` preserves the reference backend API and provider identity. Its
configuration can select runtime-checked SIMD kernels when compiled with
`--features simd` (facade/CLI: `--features cpu-simd`). Unsupported or uncompiled
ISAs use the scalar implementation. `CpuIsa::effective()` and
`CpuScalar::kernel_info(dtype, output_rows)` describe the device and baseline dispatch. Shape-specific calls are recorded in CLI profiles.

| In-memory weights | Native row-major | Output rows |
| --- | --- | --- |
| F32 | Scalar or SIMD scaled updates, ordered 4-row tiles | Tied head uses AVX2 row dots, lossless panels or scalar fallback |
| F16 / BF16 | Compact projections widen during SIMD multiply, with F32 fallback | Reordered before multiplication |
| Q8_0 / Q4_0 | AVX2/AVX-512 code conversion and scaled updates, scalar tails | SIMD block dot products or scalar |
| Q4_K / Q5_K / Q6_K | Bounded 256-element decoding, scalar or SIMD scaled updates | Bounded decoding and AVX2/AVX-512 block dot products, scalar fallback |

The native Q8_0/Q4_0 update kernels preserve the scalar multiply/add order;
they do not introduce FMA or activation quantization. Existing SIMD output-row
dot products use a different reduction order and are checked with numerical
tolerances. Quantized weights are never expanded to a full F32 matrix for
these operators. Dense CPU loaders retain Q4_0 as sixteen packed code bytes
and one F32 scale per block (20 bytes, previously 36 bytes). The 18-byte wire
encoding is unchanged. Kernels unpack at most one block into temporary codes;
quantizer APIs and backends that do not request packed weights retain the
existing logical-code representation.

K output-row dots use one 256-element decoded stack block, checked AVX2 or
AVX-512 dispatch, and ordinary multiply/add instructions. Vector products feed
the original scalar accumulation order, including the prior block accumulator.
An initial lane-reduction implementation exceeded the fixed 0.001 KV tolerance
on the 256-token Qwen3 case; the ordered accumulation preserves exact parity.
Real-model logits, every retained K/V value and greedy tokens are checked.
Native row-major reductions remain unchanged. Unsupported ISAs, including the current
NEON K output-row path, use scalar fallback. Kernel availability alone does not
establish a performance improvement; the workload matrix measures both layouts.

CPU loaders share a tied F32 embedding with its LM head when the head is absent
or its explicit floating values match the embedding transpose bit for bit.
Different explicit heads retain their own values. The shared head uses four
independent scalar reductions and the existing output-channel worker pool,
preserving each output's arithmetic order. `Tensor::as_f32()` materializes a
row-major compatibility view; mutation preserves independent values through
copy-on-write. Other backends retain their existing loading path.

Matrix tile sizes depend on the weight format and ISA. Large prefill jobs can
partition input rows. Short prefill and single-token decode can split output
channels. Small operations run directly to avoid scheduling overhead.

With `--fused-prefill` on AVX-512F, compact BF16 projections can use a
13-row by 32-column tile for groups of 13 or 26 rows when each job spans
at most 2048 output channels. Inputs stay in F32. Each output follows the
same depth order with one FMA per step.
For a 26-row projection with two workers, at least 1024 input channels and
1024–4096 output channels divisible by 64, each worker can take half the
columns. Joining the halves uses one temporary half-output buffer of at
most 208 KiB. If that reservation fails the backend partitions rows.
The default ordered path and native BF16 dot products keep their previous
arithmetic and dispatch.

Worker pools are created on demand, reused across calls, and capped by the
CPUs available to the process. A process-wide LRU retains at most four thread
configurations; in-flight calls retain their own pool reference. This preserves
the existing cheap, `Copy` backend handle. It does not reserve exclusive CPUs
for a request or eliminate contention between concurrent requests.

CLI `generate --threads N` selects parallelism for direct CPU inference;
package inference profiles supply their own thread count. `--profile` and
`--profile-report` include `cpu_execution`, showing the requested/effective
ISA, requested/effective threads, and dispatch by projection dtype/layout.
These are dispatch decisions, not hardware performance counters. Profiles
also include `resident_weight_estimate_bytes` and, on Linux,
`resident_rss_kib_after_load` measured after releasing the source reader.
`shared_lm_head_bytes` records the avoided independent F32 head allocation.
The post-load weight estimate deducts this and the additional savings of
`cpu_execution.tied_bf16_bytes` and `cpu_execution.compact_projection_bytes`.
On AVX2 and AVX-512, tied vocabularies divisible by 128 use shared panels
when all values have an exact BF16 representation. Embedding lookup reads
just the requested lanes. The output head widens the same bytes and keeps
the original F32 multiplication and addition order. The profile records
`tied_bf16_prefill` and `tied_bf16_decode` calls. Packing costs model setup
time. Flat F32 access materializes an independent compatibility buffer. Preflight budget checks remain conservative
and include an independent head because explicit equality is verified at load.
`peak_rss_kib` includes loading buffers and can remain unchanged even when
resident projection storage decreases.

Ordered AVX-512 F32 attention for 16 query heads, 8 KV heads and head
width 128 shares KV across up to four eight-row tiles. This applies to
aligned chunks of 32 to 128 rows once 128 positions are visible. Each
worker retains at most one score span per assigned tile. Grouping tapers
at 2 MiB per worker. A single span can exceed that size beyond 32K tokens.

Native dense decode releases the prefill score buffer when it stops using it.
`prefill_workspace_allocated_bytes` records retained workspace at the end of
prefill, and `workspace_allocated_bytes` records it after generation. Neither
measure includes temporary stack storage or replaces peak RSS.

With `--kv-page-tokens` the CPU server can traverse F32 pages directly for
16 query heads, 8 KV heads and head width 128. One score pair per worker
spans the visible prefix across pages. The server metric
`quantinfer_paged_gqa_rows_total` counts completed SIMD query rows across
layers on the decode scheduler. Other shapes keep the scalar page reader.

The ignored `qwen3_cpu_execution` facade test accepts a pinned real artifact
through `QUANTINFER_QWEN3_CPU_MODEL`, independent-reference prompts through
`QUANTINFER_QWEN3_SEQUENCE_REFERENCE`, and a report destination through
`QUANTINFER_QWEN3_CPU_REPORT`. It compares all available x86 ISAs at one/four
requested threads against scalar logits, tokens and native KV, using 26/256
token workloads and four cached decode steps. Each workload defaults to three
measurements (`QUANTINFER_QWEN3_CPU_SAMPLES=1..9`). Reports retain raw timings
and artifact hashes; timing is not asserted on a shared host. Remote scheduled
and manual model conformance also run this check with one measurement.

AVX-512 executes only on hosts that actually support it. Passing an unavailable
ISA exercises the scalar fallback and is not AVX-512 hardware validation.
