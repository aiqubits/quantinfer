# Benchmarks

Operator, runtime, quantization, and end-to-end performance measurements.

The first reproducible smoke benchmark covers Q8_0 quantization and CPU scalar
matrix multiplication.

```bash
cargo run -p quantinfer-xtask -- bench
```

It prints the iteration count, matrix shape, elapsed nanoseconds, and a numeric
checksum. The command is also executed by the GitHub Actions workflow.

## Real-model benchmark

Build the CLI in release mode and use a verified GGUF converted from the model
revision in `model-zoo/manifests`.

```bash
cargo build --release --locked -p quantinfer-cli
bash benches/real-model.sh target/release/quantinfer-cli \
  HuggingFaceTB/SmolLM2-135M 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 f32 /path/to/model.gguf
```

The benchmark uses five fixed input tokens, eight greedy output tokens, a
64-token context, and one CPU thread. It records model load time, prefill time,
time from prefill to the first selected token, throughput between the first
and last selected tokens, peak process RSS on Linux, and KV cache usage and
capacity. It also records the CPU model, source revision, GGUF hash, executable
hash and declared code commit (`QUANTINFER_BENCH_CODE_COMMIT`, or `GITHUB_SHA`
inside CI; otherwise `unknown`). Energy is marked unmeasured.

Model Conformance publishes reports for the F32, Q8_0 and Q4_0 variants of
both models. SmolLM2 quantized runs use the GGML output-row layout.

The `baselines/` directory records the i7-12700 single-thread measurements
and the available GitHub runner measurements.

Model Conformance checks peak RSS against a 10% allowance and verifies exact
KV cache sizes. On a CPU with a recorded timing baseline, it allows up to 35%
more prefill, first-token, and decode latency, and requires at least 70% of
baseline decode throughput. On other CPUs of the same architecture, it still
checks memory and publishes the timings.

To avoid skipping timing gates when GitHub assigns an unrecorded CPU, Model
Conformance also rebuilds pinned commit
`3cd5745116c3e5e6edf3ec20b943ddec201b4686` in a separate target directory with
the same Rust toolchain. For each model's F32, Q8_0 and Q4_0 variants, it runs
three fresh processes per executable, interleaving reference/current order,
and gates per-metric medians using the same limits above. Both sides use the
exact same GGUF file, CPU, token sequence and runtime configuration. Reports
must agree on these identities, KV sizes and generated tokens; missing or
non-finite metrics fail. Raw samples, medians, code commits and binary hashes
are uploaded. This measures regression relative to that fixed implementation;
it is not an absolute performance guarantee. File caches and host load remain
uncontrolled, and historical baseline checks still run separately.

```sh
python3 benches/paired-model.py --current-cli /path/current/quantinfer-cli \
  --current-commit FULL_SHA --reference-cli /path/reference/quantinfer-cli \
  --reference-commit 3cd5745116c3e5e6edf3ec20b943ddec201b4686 \
  --model-id HuggingFaceTB/SmolLM2-135M \
  --source-revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 \
  --variant f32 --model /path/model.gguf --output-prefix /tmp/smollm2-paired
```

| Model | Variant | Quality | Performance and memory | llama.cpp comparison |
| --- | --- | --- | --- | --- |
| Qwen3-0.6B | F32, Q8_0, Q4_0 | Transformers logits, prompt tokens, generation and EOS | Prefill, decode, peak RSS and KV cache | |
| Qwen3-0.6B | Q4_K | Weight and logit error, generation and EOS | | |
| Qwen3-0.6B | Native Q4_K, Q5_K, Q6_K | Fixed-prompt full logits/KL/Top-K, query-weight error, streaming/KV and QIF parity | | |
| SmolLM2-135M | F32, Q8_0, Q4_0 | Sampled logits, prompt tokens and generation | Prefill, decode, peak RSS and KV cache | GGML exports |
| SmolLM2-135M | Native Q4_K, Q5_K, Q6_K | Fixed-prompt full logits/KL/Top-K, query-weight error, streaming/KV and QIF parity | | |
| SmolLM2-135M | External F16 | Sampled logits, prompt tokens and generation | | |
| SmolLM2-135M | External Q8_0, Q4_0 | | | Metadata, tensor layout and generated tokens |

The SmolLM2 quantized CLI tests also verify termination by setting the EOS ID
to the first expected token for the fixed prompt.

## Qwen3 CPU workload matrix

The base1110b22 profile completed16 cases with one reference PACKAGE-zstd
spread failure1.7774. Its0648201 partition retained12/16 coverage; the current
combined extension below is the complete15/19 superset. Earlier failures stay
recorded and do not count as acceptance of this source.

CI partitions the full matrix into baseline, container, native K and GGUF
jobs, retaining all 15 artifacts/19 workload definitions. Each case still
compares both executables on the same host with the original warmup, three
alternating pairs and fixed gates. Hosts and available ISAs can differ between
shards; the combined report records each host instead of implying one machine.
The numerical K matrix runs in the native-K job. Explicit step timeouts leave
time to upload partial reports; an unfinished `running` report cannot pass.

`workload_matrix.py` requires every shard exactly once and re-reads all eight
process reports/logs per case, including warmups. It verifies digests, source
and checkpoint bindings, workload/dispatch identities, exact coverage, K
numerical records and recomputed timing/RSS gates. Missing, noisy or changed
samples fail even if a cached summary says passed. Python and Python-O negative
tests cover incomplete shards, old sources, altered gates and raw noise.
Partitioning addresses the old 180-minute timeout; it does not waive timing
instability. The old d1b0249 run retained17/19 completed cases, with three fixed
spread-gate failures, and remains failed/incomplete evidence.

`qwen3-workload.py` adds a Linux x86_64 acceptance matrix for the pinned
Qwen3-0.6B checkpoint. Both executables must be built in release mode with
`cpu-simd`, from the declared full commit SHAs, using separate target directories.
The reference is `3c591e6704056afc9a070ac5d2977138a04b1419`. The driver verifies
every source file against the model manifest and records converter, executable,
driver, artifact and raw-report SHA-256 digests.

The representative matrix covers F32, Q8_0, Q4_0 and Q4_K/Q5_K/Q6_K; native
row-major and GGML output-row storage; all six QIF profile/codec combinations;
26/256-token prompts and optional 2048-token chunked prefill. Native Q4_0 uses
both one thread and up to four physical cores at 26/256 tokens. Other cases use
the selected core count. This is a declared matrix, not all combinations of
every dimension. Synthetic long prompts repeat the same eight-token sentence
as the independent sequence reference. Eight greedy output tokens and explicit
EOS override 151935 keep the amount of work fixed; quality and actual EOS
semantics remain separate model-conformance gates.

K variants now run in both native QIF and GGML GGUF output-row storage, for a
total of 15 artifacts and 19 workloads with `--long-context`. Before performance
sampling, CI compares all K variants' available x86 kernels against scalar on
26/256-token prefill and cached decode, including every retained K/V value.
GGML K export uses the existing block encodings and standard file types 14/16/18.

All children share a fixed affinity mask containing one hardware thread per
physical core in one package/NUMA node. One fresh-process warmup per executable
precedes three recorded alternating pairs. This warms the OS file cache; it does
not control the CPU data cache or claim exclusive use of the machine. Reports
retain actual ISA/kernel dispatch, requested/effective threads, CPU governor and
frequency bounds, cgroup CPU quota, load and steal counters. A sample spread
above 1.25 (maximum/minimum for any timing metric), or CPU steal above 1%, fails
the group. No samples are discarded or automatically retried.

Three-sample medians allow latency at most 1.35 times the reference, throughput
at least 0.70 times, and peak/load-resident RSS and retained KV/workspace storage
at most 1.10 times. Logical KV size/capacity and generated tokens must agree.
Missing, non-finite or inconsistent measurements fail. These fixed limits
extend the existing regression policy, rather than promise an absolute speed.
Full PACKAGE payload inventories are checked before and after sampling. Models
are converted, measured and removed sequentially, so weights are not uploaded.
Failures retain the summary and completed raw samples.

Workload comparisons require both binaries to report the same requested/effective
CPU ISA and thread count. Missing or invalid identities fail; a Scalar build cannot
silently stand in for a SIMD build. The pinned workload reference was built with
`cpu-simd`; build the candidate with that feature for this original comparison.
To measure a Scalar optimization, use a separately labelled comparison against a
matching Scalar build, retaining the original reference and gate results. Individual
kernel dispatches may change as implementations improve; they remain recorded and
are stable within each binary's samples, rather than required to match across
revisions. This check does not change the latency, memory, spread or steal limits.

Each child, including both recorded warmups, also retains a SHA256-bound
`*.process.json` report. It records the unchanged command and affinity, outcome,
wall time, and waited-child CPU time, page-fault and context-switch deltas. The
sampler runs children serially; these resource deltas include their threads and
waited-for descendants. They exclude earlier children and the sampler's own CPU
work. A nonzero exit or timeout keeps its process report and still fails normally.

Before/after snapshots record the actual cgroup-v2 membership and CPU quota,
counters and pressure for its visible ancestry. Unavailable files, a membership
or quota change, and counter resets remain explicit; they are not zero values.
Cgroup counters include other tasks in those groups. Whole-process CPU use or
group throttling does not prove the cause of a particular model phase's delay.
These observations never exempt a sample from the original timing/steal gates.
The complete-matrix verifier checks their file hashes and CLI/artifact bindings;
historical reports retain their original measurement source and verifier.

```sh
python3 benches/qwen3-workload.py --source /path/qwen3 --output /tmp/workload-results \
  --current-cli /path/current/quantinfer-cli --current-commit FULL_CURRENT_SHA \
  --reference-cli /path/reference/quantinfer-cli \
  --reference-commit 3c591e6704056afc9a070ac5d2977138a04b1419 \
  --converter /path/current/quantinfer-convert --long-context
```

`--only q4_0-single-none` records an explicitly partial run. The dedicated
`Qwen3 CPU Workload Matrix` workflow executes the entire matrix including 2K
prefill, retains all raw JSON/stdout and gates the final result. Adding the
workflow does not itself count as a completed real-model acceptance run.

The native K matrix retains the original model-specific gates and adds the
budgets and artifact publication checks documented in
[quantization](../docs/quantization/README.md#native-k-quant-storage-and-quality-checks).
Its one-prompt probability comparison is not a task-accuracy/perplexity
benchmark. No K-format timing, RSS regression or llama.cpp parity gate is
implied by these quality rows.

## Optional generation phase resource observations

For a separate CPU diagnostic run, add `--trace-phase-resources` together with
`--profile-report NEW_REPORT.json`. The report adds `diagnostics.phase_resources`
for `model_read`, `model_setup`, `prefill` and `decode_loop`. Without the flag,
the observer performs no procfs reads and the diagnostics field is absent.
Existing workload/paired drivers do not enable this flag or change their gates.

On Linux, the observer uses the process-wide user/system clock ticks and minor/
major page faults from [proc stat](https://man7.org/linux/man-pages/man5/proc_pid_stat.5.html).
Worker threads are included; waited-for child process fields are excluded.
The clock frequency comes from the process's Linux `AT_CLKTCK` auxv entry,
not a hard-coded tick rate. Missing files/units, changed process identity and
decreasing counters remain explicitly unavailable; short phases may record zero
ticks. These are CPU accounting times, not cycles, instructions or frequency.

Observation windows enclose the existing wall timers and include counter-read
overhead. Model read/setup exclude tokenization and cache initialization between
phases. `decode_loop` includes token selection and the final forward and is not
the first-to-last-token interval used by `profile_decode_ms`. Only successful
generation publishes this profile; the workload's separate process report
continues to preserve failed/timeout outcomes. Instrumented runs are diagnostic
data and do not replace original acceptance samples or establish a historical
failure's cause. Keep the fixed reference and original failure records intact.

### Manual Qwen3 resource diagnostic

The workload workflow also has an explicit `resource_diagnostics=true` manual
mode. It runs only the separately named **not acceptance** diagnostic job.
PR, scheduled and default manual runs keep the complete original matrix and
strict aggregate. A successful diagnostic workflow does not satisfy acceptance.

This mode observes the original Qwen3-0.6B Q4 SINGLE-none, 256-token/two-worker
case with one retained warmup and three samples per binary, in the original
alternating order. The complete artifact SHA and all generated tokens must match
the preserved failed observation. The original `3c591e6` reference is retained;
a clean diagnostic copy gets only the recorded CLI observer patch and module.
Its identity is base commit + patch/module hashes, never the unmodified reference
identity. Builds use distinct target directories. The QIF converter output keeps
the original `temporary-model` basename because it is part of the model ID.

`benches/resource_diagnostic.py` keeps the eight profile/log/process records and
the optional raw [perf stat](https://man7.org/linux/man-pages/man1/perf-stat.1.html)
CSV. A no-model preflight probes user cycles/instructions/reference cycles and
software counters; missing tools or permissions are explicit unavailable data.
Counter values, units, run times and running percentages stay as original text,
without rescaling or treating unsupported counters as zero. The perf wrapper is
included in whole-child resource usage; the CLI phase counters exclude it.
No kernel or frequency controls are changed. Failed children are retained and
propagated without retry. The report has `acceptance_result: null` and never
turns a historical failure into a pass. This targeted diagnostic does not replay
the preceding full matrix or its host history, and by itself cannot establish
why a historical timing varied.

## QIF / SafeTensors / GGUF storage measurements

```sh
cargo run --release --locked -p quantinfer-xtask -- qif-bench \
  --qif /path/to/model.qif --gguf /path/to/model.gguf \
  --safetensors /path/to/model.safetensors \
  --qif-tensor token_embd.weight --gguf-tensor token_embd.weight \
  --safetensors-tensor model.embed_tokens.weight
```

Each artifact runs in a fresh child process so prior format allocations and
allocator state do not contaminate its RSS/page-fault measurements. The output
records process IDs, selected names, dtypes, raw tensor sizes, range byte counts
and hashes. Select corresponding tensors/variants explicitly; format-default
ordering is not a semantic mapping. Layout or quantization changes can make
raw range hashes differ even for related model weights.
The pinned SmolLM2 source checkpoint and converted artifacts can also have
different storage precision. Its CI selects the corresponding embedding by
name and requires identical QIF/GGUF range bytes; the original SafeTensors
dtype and range hash are reported, not assumed equal to converted F32 bytes.

`open_ns` includes all file reads performed while opening the reader, including
the current GGUF reader's eager full-file read. QIF and SafeTensors use their
file-backed control readers. All first-range operations materialize at most
4096 bytes; SafeTensors range timing includes opening/seeking its payload file.
`open_to_first_range_ns` measures the full interval including tensor lookup.
The different reader strategies are printed and should be considered when
interpreting individual phase timings.

QIF full verification is measured separately from open/range, including its own
resource deltas. SafeTensors and GGUF report checksum verification unsupported.
On Linux, RSS/page-fault counters come from procfs; `peak_rss_kb` is the process
high-water mark at the end of a phase, not an independently reset phase peak.
RSS deltas may be negative. Other platforms may omit these counters.

The OS file cache is **uncontrolled**. Process isolation does not create cold
storage caches or remove system load. These measurements compare the supplied
artifacts and current reader implementations; they do not establish an
intrinsic format speed advantage. Without paths the command remains an
in-memory synthetic smoke measurement, labelled `synthetic_memory`.

### Q4 prefill candidate pair

Run **Qwen3 Q4 prefill pair** manually on `main` to compare the selected
commit with an explicit ancestor SHA. The default baseline is the last main
commit before the 4×32 optimization. To check another baseline, pass its
full SHA as `baseline`. The 15% improvement gate is specific to this comparison
and is separate from the 15-artifact matrix against the historical reference.

```sh
gh workflow run q4-prefill.yml --ref main -f baseline=3c447510e679be87392c3755daf7885c839de301
```

For native row-major resident packed Q4_0, the x86 CPU backend shares decoded
weights across four input rows. Each output accumulates in input-channel order.
AVX2 processes two groups of eight packed bytes and AVX512 handles all sixteen.
Single-row decode and incomplete groups keep the previous update. Output-row
weights, non-aligned widths and other ISAs keep their original dispatch.
CPU profiles include `cpu_execution.packed_q4_prefill` only when at least one
4x32 tile ran. Its tile count covers all completed projection tiles during
prefill, measured on the calling thread outside the worker loops.

The pair uses two physical cores and the original sampler with
`--only q4_0-single-none --long-context`. It requires all five workloads
and all stability, token, resource and timing checks. The additional gate
requires the ratio of candidate to base 2,048-token median TTFT to be at
most 0.85. The flag `--retain-q4-for-replay` leaves the original single file in the
runner workspace as `paired/temporary-model`, excluded from the upload.
The same probe source built against each revision replays the
three two-thread prompts on the verified QIF. Digests cover the returned
prefill logits, eight decode outputs and both full KV arrays per layer.
The profile advances the last token for the fixed workload.

Extract the full artifact, keeping `build.sha256` beside `paired/`. At the
candidate revision, recompute with `python3 benches/q4_prefill.py paired --reference BASE_SHA --current CANDIDATE_SHA`.
The verifier checks both CLI digests for every workload, the converter
digest and the replay probe source against the build inventory.
Review unsuccessful runs with their original samples. No speed is implied for
other hosts, formats, thread counts or end-to-end HTTP requests.

#### Strict GGML Q4_0 prefill

Use `mode=ggml` for the same five cases, eight generated tokens, three measured
pairs and 0.85 long-prompt TTFT ceiling on one Q4_0 GGUF. The reference is
the last commit before the strict 16-channel kernel change. The same converter
produces a single GGML output-row file for both binaries. The verifier checks
each profiled process. Both binaries execute 196 strict projections on
the final prompt chunk and each decode step. Earlier chunks require 196
on the historical baseline and 191 on the candidate, which retains only
K and V in the last layer. The verifier rejects native or dynamic Q4 dispatch and
compares all logits and retained K/V digests on the two-thread prompts.
The default GGUF matrix shard still measures only 256 tokens for Q4_0.

```sh
base=968f70f9edbbf11764a4f5ef9ad5dcb216e6e032
gh workflow run q4-prefill.yml --ref main -f mode=ggml -f baseline="$base"
# From the measured revision after extracting the artifact
python3 benches/q4_prefill.py paired --mode ggml --reference "$base" --current "$(git rev-parse HEAD)"
```

#### Ordered exponential and SwiGLU comparison

Use `mode=ordered-exp` to compare strict GGML Q4_0 against the revision
immediately before vector SwiGLU. The host selects AVX2 with FMA or
AVX-512. Both builds use the same effective ISA and the same GGUF.
The Q4 panel, attention and tied-head checks include warmups. Keep
`exp-scan.log` next to `build.sha256` for offline verification. The
checker requires a successful AVX2 scan on the measured glibc and a
successful wide scan when the model uses AVX-512.

The same five workloads, three alternating measured pairs, state replay,
memory and decode gates apply. The 2,048-token two-thread TTFT ratio
must be at most 0.85. A kernel-only speedup cannot satisfy this gate.

```sh
base=2e2af4fb2f73b54347dbce4726d45f150da14758
gh workflow run q4-prefill.yml --ref main -f mode=ordered-exp -f baseline="$base"
# After unpacking qwen3-q4-pair at the measured candidate commit
python3 benches/q4_prefill.py paired --mode ordered-exp --reference "$base" --current "$(git rev-parse HEAD)"
```

To pin both CLIs and both independent state probes, replace `ordered-exp`
in both commands above with `ordered-exp-avx2` or `ordered-exp-avx512`.
The wide workflow checks for AVX2 and AVX-512F before building. A runner
without these features cannot supply a wide result. Verification checks
every recorded process command, requested and effective ISA, and actual
kernel counters, including warmups. The reference and the 0.85 TTFT limit
stay fixed. Report each pinned mode separately from automatic ISA selection.

#### Incremental GQA prefill

Use `mode=gqa` to isolate the change after the packed Q4 optimization. The
reference is pinned to the last main commit before this GQA implementation.
Both executables must report the original Q4 tile counts, including warmups.
The default `mode=q4` continues to support the older Q4 comparison and its
archived results.

```sh
base=e7ca0a231e3f25e2d153a07797fdf984907f1a88
gh workflow run q4-prefill.yml --ref main -f mode=gqa -f baseline="$base"
# With the extracted artifact at the candidate revision
python3 benches/q4_prefill.py paired --mode gqa --reference "$base" --current "$(git rev-parse HEAD)"
```

For 16 query heads, 8 KV heads and head width 128, each SIMD lane
represents one of two query heads at one position. The ordered kernels
accumulate head coordinates and visible keys in their original order.
The CLI reports complete four-row tiles in `cpu_execution.gqa_prefill`
and eight-row tiles in `cpu_execution.gqa_prefill_wide`. Both counts
exclude single-query suffixes and generation steps.

In ordered F32 KV prefill on AVX-512, chunks of at least 16 rows ending
before 128 visible positions use all complete eight-row tiles and then
one AVX2 tile if at least four rows remain. The score spans use 8 KiB
of stack through position 32 and 32 KiB thereafter, with no retained
heap scores. At 128 visible positions and above, aligned chunks of
32–128 rows use the wide kernel. Compact KV has separate eligibility
rules. Online attention reports its own counters.

For example, a 26-token prompt on the one- or two-worker strict GGUF
Q4_0 path executes 24 wide rows in 27 layers on AVX-512. The final
layer needs only the last query. The frozen ordered comparison binaries
use four-row tiles in all 28 layers. The older decode and GEMV references
borrowed the output suffix and completed 47,712 rows at 2,048 tokens.
The verifier checks each side's dispatch separately, unchanged state
digests and an additional 15% reduction in median two-thread TTFT.

Run the short F32 comparison on an AVX-512 machine with
`cargo test --release --locked -p quantinfer-runtime --features quantinfer-backend-cpu/simd --lib gqa_short_width_probe -- --ignored --nocapture --test-threads=1`.
It compares AVX2 and AVX-512 at 12 shapes, including mixed-width
suffixes, with 31 alternating pairs, bit checks and tile counts.

For a local one-layer diagnostic, run the following on an AVX2 machine.
It checks every returned float bit and prints all three interleaved timings
after warmup. The measurement excludes model projections and token selection.

```sh
cargo test --locked --release -p quantinfer-runtime --features quantinfer-backend-cpu/simd \
  --lib gqa_prefill_paired_measurements -- --ignored --nocapture --test-threads=1
```

### Single-token CPU attention

Run the one-layer ordered F32 GQA comparison (includes scalar checks) with
`cargo test --release --locked -p quantinfer-runtime --features quantinfer-backend-cpu/simd --lib gqa_decode_paired_measurements -- --ignored --nocapture`.

For the post-prefill baseline use
`gh workflow run q4-prefill.yml --ref main -f mode=decode -f baseline=a121420058a7597aea5c0227adb3ad761f3b6bd8`.
The regular eight-token profiles are retained. A second paired workload emits
128 tokens at 2048 input tokens on two cores. Both 2K medians must improve
decode throughput by 20% with at most 5% regression in short decode, TTFT
and peak RSS. The CLI times the intervals between emitted tokens (7 or 127),
while the profile updates KV after every non-EOS token (8 or 128 forwards).
The checker validates actual decode calls separately from prefill, compares
all generated IDs and replays eight steps for full logits and KV hashes.

### Native Q4 and tied-head projections

`cargo test --release --locked -p quantinfer-backend-cpu --features simd --lib decode_projection_probe -- --ignored --nocapture`
compares the previous unpacked-block and four-output reductions with the
single-row kernels. It allocates a 593.5 MiB F32 embedding once. The AVX2
output-row transpose works on eight rows at a time without a second table.

`gh workflow run q4-prefill.yml --ref main -f mode=gemv -f baseline=5765666ac8f94bbd074995e09778b8ca312b4eec`
checks short decode throughput (+15%), 2K decode (at least 95% of baseline),
TTFT and peak RSS (at most 105%). Profile fields `packed_q4_decode` and
`shared_f32_decode` record actual calls during decode, overriding the general
layout kernels in `matmul_dispatch` for those operations.

For a shared BF16 embedding, run
`cargo test --release --locked -p quantinfer-backend-cpu --features simd --lib tied_service_probe -- --ignored --nocapture --test-threads=1`.
The probe uses a synthetic 151936 by 1024 table. It checks each output bit
and reports five paired timings against independent row projections on one
and two workers. On two workers, a batch of two to four rows can divide the
vocabulary on a 128-column boundary and reuse each panel across requests.
The one-worker four-row case already shared panels before this change.
Large single-row AVX-512F scans prefetch the four cache lines 32 channels
ahead within a panel. Both paths preserve hidden-channel accumulation order.

For GGML K weights with `--integer-activations`, inspect `matmul_dispatch`
for the actual product kernel. The benchmark checks `k_q8_k_avx2` or
`k_q8_k_avx512_vnni` against the selected ISA and the integer call totals
for both phases. AVX-512 without BW or VNNI uses the AVX2 kernel.
For Qwen3-0.6B, each 128-token prefill chunk (including a partial chunk)
and each decode step must record 196 projections and 112 Q8_K input batches.
The `k_input_batches_prefill` and `k_input_batches_decode` counters include
one batch each for QKV, attention output, gate/up and down per layer.
The public likelihood scorer checks these totals for every context chunk,
perplexity window and nonempty continuation. It records integer calls in
Q4_K, Q5_K, Q6_K, Q8_0 order and checks the strict control for zero calls.

With integer activations, Q4_K and Q5_K use one signed byte per input
and a local multiplier from 1 through 16. Q4_K chooses its multiplier
per 16 inputs. The two candidate grids map the peak magnitude to 127 or
126 using the same multipliers. The second must reduce the squared
error of individual inputs and the sum of that error and the squared
32-input group sum errors divided by 32. Ties keep the full range.
The selected codes use a common least-squares scale over 256 inputs.
Q5_K uses one
multiplier per 32 inputs and can select a second
block step if it lowers squared errors for both individual values and
group sums. The scale and minimum correction both use the multiplier.
Q6_K retains the uniform block step. The GGUF file, strict arithmetic
and Q8_0 format remain unchanged.

For the 1–2 core comparison, AVX2 and AVX-512 VNNI pack 24–32
Q4_K, Q5_K or Q6_K inputs into one 32-row panel, splitting output
columns between workers. Only real rows count toward
`k_panel_rows_prefill`. A 26-token Qwen3 request reports 5096 panel
rows and none during decode. Longer complete tiles divide by rows.
The public scorer also verifies `k_panel_rows` over the eligible
perplexity, context and continuation batches.
Measure the actual packed and four-row kernels with
`cargo test --release --locked -p quantinfer-backend-cpu --features simd --lib k_panel_probe -- --ignored --nocapture --test-threads=1`.
The probe checks each output bit after every interleaved pair.

Run `cargo test --release --locked -p quantinfer-backend-cpu --features simd --lib grouped_k_probe -- --ignored --nocapture --test-threads=1`
to compare shared and independent QKV projections on identical inputs.

For GGML Q8_0 with `--integer-activations`, `ggml_q8_prefill` and
`ggml_q8_decode` report actual 16-channel projections split into `avx2_calls`
and AVX-512 `vnni_calls`. AVX2 handles the panel in two halves. Matrices with
output tails retain the output-row kernel. For Qwen3-0.6B every projection is
aligned, so the benchmark requires complete panel coverage on the same kernel
in both phases. Run `cargo test --release --locked -p quantinfer-backend-cpu --features simd --lib w8_panel_probe -- --ignored --nocapture --test-threads=1`
to compare both layouts with identical inputs and activation quantization.

`cargo test --release --locked -p quantinfer-backend-cpu --features simd --lib integer_tile_probe -- --ignored --nocapture --test-threads=1`
compares four independent AVX2 dot products with a four-row tile on identical
Q4_K, Q5_K, Q6_K and Q8_0 blocks. Both paths use the same quantized inputs.

### Measured Qwen3-0.6B native Q4_0 decode throughput

Each column gives the ratio of candidate to baseline median tokens/s from
its own same-runner pair. [GQA](https://github.com/aiqubits/quantinfer/actions/runs/52070458518)
compares `5765666` with `a121420`. [GEMV](https://github.com/aiqubits/quantinfer/actions/runs/52070821074)
compares `56f995f` with `5765666`. Use a fresh pair to measure combined
gains or compare subsequent revisions.

| Prompt tokens | Threads | Output tokens | GQA | GEMV |
| ---: | ---: | ---: | ---: | ---: |
| 26 | 1 | 8 | 0.974× | 3.062× |
| 26 | 2 | 8 | 1.011× | 1.800× |
| 256 | 1 | 8 | 1.048× | 2.941× |
| 256 | 2 | 8 | 1.084× | 1.779× |
| 2048 | 2 | 8 | 1.627× | 1.554× |
| 2048 | 2 | 128 | 1.692× | 1.565× |

All TTFT and peak RSS ratios stayed below 1.05. On the 128-output case,
TTFT changed by −0.28% and +1.86%, respectively. Each run passed its
dispatch, generated-token and model-state checks.

### Long attention and half-precision cache

The ordered x86 16:8:128 prefill uses eight F32 scores per visible key
for each four-position tile, or sixteen for an eight-position AVX-512
tile. A second worker can use a separate span. The F32 path may borrow
an output suffix on short prompts, or batch multiple spans on long
prompts with up to 2 MiB per worker for grouped tiles.

F16 and Q8_0 KV use AVX-512 for chunks of at least 32 positions divisible by
eight. Other chunks retain four-position AVX2 tiles and per-token tails.
The KV acceptance driver verifies dispatch counts and the compact wide
prefill workspace bound. Q8_0 addresses 32 physical blocks per row. Single-token decode converts eight half keys at
a time with F16C and accumulates converted values directly with AVX-512
or AVX2 plus F16C. Short tails and CPUs missing the corresponding
instructions use the portable conversion path. No layer copy is needed.

Request workspace telemetry counts retained capacity, excluding
transient kernel stack and heap storage. The dense memory plan reserves
the retained scores alongside the larger of sampler and projection space.
Above 4096 positions it also budgets sixteen score rows for decode,
or 2 MiB at 32K, covering grouped and individual head pairs.

Run `cargo test --release --locked -p quantinfer-runtime --features quantinfer-backend-cpu/simd --lib long_context_dispatch -- --ignored --nocapture`
to check the last 32- and 128-row chunks at 4K through 32K on AVX2 hosts.
This checks kernel coverage with synthetic KV. The ordinary attention suite
compares nonzero inputs to the ordered scalar reference.

### Per-operator diagnostics

For Qwen3, pass `--trace-cpu-operators --profile-report report.json --backend cpu`
to `generate`. The opt-in `metrics.cpu_execution.operator_timings` object
splits prefill and decode. Each entry has `calls` and cumulative wall time
`elapsed_ns` on the caller including worker completion. Timed spans cover
the linear projections, RMSNorm, RoPE tables, Q/K rotation, KV append,
attention, activation, residual and output head. They omit sampling,
embedding and other overhead. Run this separately from acceptance pairs
so timing instrumentation never affects the baseline.

### Same-file CPU comparison with llama.cpp

Dispatch `gh workflow run llama-cpu.yml --ref main`. This builds the pinned
GGUF interop revision's C API, verifies the Qwen3-0.6B source hashes and
converts one GGML-layout Q4_0 GGUF. The two executables receive identical
integer prompts, CPU affinity, thread counts, F32 KV, chunk size 128,
greedy sampling and fixed output lengths. A warmup pair precedes three
alternating measurements per case. Loading and tokenization are excluded.
The comparison artifact records per-process timings, IDs, the first different
generated token, hashes, spread and CPU steal. Inspect the differing suffixes
before comparing decode throughput. Native QIF has a different block layout.
Use `-f accept=true` for five pairs with enforced speed and token gates.

The driver saves each reference probe JSON alongside the CLI profiles and
logs. Both this driver and the HTTP comparison save the first eight
Linux /proc/stat counters for each selected server or CLI CPU, before
and after each CLI case or HTTP batch. Replay recalculates the fraction of
stolen ticks across those CPUs. Missing, stagnant or decreasing counters
invalidate the sample. The two guest fields overlap user time and are
excluded. The original 1% limit still applies.

For unstable cases the summary lists CPU steal above the limit and every
runtime and metric whose maximum exceeds 1.25 times its minimum. Pair 1 is
the first measured pair after warmup, regardless of process order. The
request time uses TTFT and decode rate from the same sample. The extreme
pair numbers can therefore differ across metrics.

The CLI driver checks the input IDs, requested threads and context, generated IDs,
decode duration and rate for both runtimes. Each QuantInfer profile must
also match the CLI and whole-GGUF hashes, dispatch counts and contiguous
F32 KV usage. This model uses 229376 bytes per cached token. Capacity
includes eight spare slots. A separate operator trace must reproduce the
measured run's output. The driver expands grouped projections into their
logical operations and checks calls for all 28 layers, including cache-only
chunks and the final query. The trace table reports shares of summed operator
time per phase. Decode includes the last forward pass, even though its logits
are unused. Use the paired samples for latency and throughput gates.
To recheck an extracted artifact with the matching revision of the driver, run

```bash
PYTHONPATH=benches python3 - results <<'PYTHON'
import json, sys
from pathlib import Path
from llama_compare import comparison_table, finalize
directory = Path(sys.argv[1])
report = json.loads((directory / 'comparison.json').read_text())
finalize(report, directory)
print(comparison_table(report))
sys.exit(0 if report['full_request_accepted'] else 1)
PYTHON
```

Older archives without per-process reference JSON support summary checks
only. A full-request replay also checks latency for formats with a
decode-only workflow gate.

For strict Q4_0 and K weights on AVX-512, add `-f require_avx512=true` to this manual
CLI run, or pass `--require-avx512` to the local comparison. The workflow
checks the host before downloading the model. The driver records the
pinned reference's compiled CPU features and checks the selected kernel and
both phases of every QuantInfer report, including warmups. A missing
feature or dispatch mismatch leaves this configuration unmeasured.
The reference uses its native build for this option. It can also report
AMX or VNNI support. These flags describe compiled capabilities and cannot
identify which instructions executed a particular reference projection.

For strict Q4_0 on AVX2 use
`gh workflow run llama-cpu.yml --ref main -f avx2_only=true -f accept=true`.
For two-thread strict Q4_0, the last chunk uses a full input tile per
worker at 8–16 or 24–32 rows on AVX2 and 5–15 on AVX-512. The
`ggml_q4_prefill` counters report 137 `short_by_weight` projections
(Q/K/V, gate/up and final K/V) and 54 `short_by_column` projections
(O and down). Both workers write directly into the result and interleave
the half-rows in place after joining, with 8 KiB of stack scratch.
These are subsets of `strict_calls`. Single-token decode, full 128-row
chunks, larger worker pools and integer projections keep their dispatch.

Add `-f dtype=q4_k`, `-f dtype=q5_k` or `-f dtype=q6_k` for strict K weights.
On both ISAs Q4_K, Q5_K and Q6_K must use resident panels throughout.
The generic tiled row counters must remain zero. Each intermediate chunk
executes 191 full projections, including only K and V in the last layer.
On one or two workers the ordered path also processes 191 projections
across the final chunk and evaluates Q, O, gate, up and down in the last
layer only for its last row. A 26-token prompt therefore has 4971 projected
rows. A 129-token prompt has 24644 across two chunks (128 × 191 + 196).
Each decode token uses all 196 projections.
Full-sequence evaluation and calibration retain every row. Q6_K stores four
six-bit codes in three bytes. On AVX-512 all three strict K formats pair
adjacent 16-column panels for workers handling 8–128 rows and widths
divisible by 32. The two 256-deep stripes occupy 32 KiB of worker stack.
Other shapes keep the token kernel. The profile counts completed rows
in `paired_k_rows_prefill` once per logical row. The comparison
checks this count independently of total resident rows, including uneven
prompt tails, and rejects any paired decode hits. On AVX2, Q4_K and
Q5_K decode one 16 KiB panel into the ordered 6×16 kernel for 8–128
rows per worker. Q5_K retains the token kernel for exactly 16 rows.
`avx2_affine_rows_prefill` counts only completed 6×16 projections by
row, so a 33-token Q5_K chunk on two workers contributes 17 rows per
projection. These counts exclude single-token decode.

On two threads, strict Q4_K, Q5_K and Q6_K split the five Qwen3 projection
shapes by output columns for 8–15, 17–23 and 25–32 rows. Both workers process
the entire input, and each finishes half of each row. The halves share
the output allocation. Reordering uses 8 KiB of stack scratch and no
second output buffer. `k_column_splits_prefill` counts completed projections, so a
128+8 prompt contributes 191 splits on the last-position path. Neither
the 128-row chunk nor single-token decode contributes a split. In a
32-row Q5_K prompt both AVX2 workers process 32 rows, contributing 32
logical rows per projection to `avx2_affine_rows_prefill`.

Strict AVX-512F Q4_K and Q5_K share a single activation across four
16-column panels for the five Qwen3 projection shapes on one or two
workers. Each column retains its own ordered sum. Q4_K uses a 16-entry
permutation to decode each nibble. Q5_K rotates the selected high-plane bit
into position four, combines it with the nibble, and looks up a coefficient
in two 16-entry vectors. This needs only AVX-512F and leaves the packed layout
unchanged. The profiler counts completed projections in
`quad_affine_gemv_prefill` and `quad_affine_gemv_decode`. Ordered
prefill requires five in the last chunk, or 196 if it has just one
row. Decode requires 196 per token. Other shapes keep the 16-column
kernel and other formats must report zero hits. Strict Q5_K
on AVX2 reads two coordinates at a time from both bit planes and extracts
each group's high bit with a fixed shift. While consuming a block it
prefetches the next block's parameters and fifth-bit plane within the
same 16 output columns. Integer activations use separate kernels.

On two CPU workers, strict K panels share a pool submission across QKV
and another across gate/up for single input rows. Both workers may take
independent output tiles within a matrix. This preserves input order and the
per-projection counters. The Qwen3 comparison checks
`decode_k_panel_row_groups` for 56 groups per generated token and
`prefill_k_panel_row_groups` for one gate/up group when the final chunk
has multiple rows or 56 groups for a one-row tail. Intermediate chunks
have no one-row groups. Both counts must be zero on one worker. A mixed
group or a matrix below the parallel work threshold uses individual
projections.

The manual workflow builds the reference with native detection disabled
and pins QuantInfer to AVX2. The local equivalent is `--avx2-only` with
an AVX2-only reference build. Both require AVX2, FMA, F16C and BMI2 in
the reference and reject AVX-512, AVX-VNNI and AMX. The driver checks
the requested and effective ISA, strict projection kernel, attention and
both projection phases on every invocation. This uses the standard strict
GGUF. Run the calibrated quality check separately. Integer and FMA
comparisons still require the corresponding quality evidence.

Check `acceptance_scope` before interpreting `accepted`. Q4_0 gates full
requests. Other formats retain their decode throughput, output and stability
gates. For all formats `full_request_accepted` also requires prefill, TTFT and
total request time at most 1.10 times the reference on every case. Per-case
`latency_over_limit` lists any missed latency targets. Diagnostics never
receive either acceptance flag. The Actions step summary shows the gate
result and full-request result together with each latency and throughput
ratio. Finalization verifies the entire ordered workload matrix, fixed
prompt IDs, generated lengths, medians and gates against the paired
samples, including the extra inputs selected by `--max-prompt`.

For the pinned Qwen3-0.6B GGUF, every measured process and trace must
report all seven projections in all 28 layers for every prefill chunk and
every profiled decode step. Profiling includes the last output token's
forward pass. Both strict and dynamic Q4_0 must use the selected 16-column
panels. F32 must report all prefill projections on the floating-point tile
path and zero such calls for single-token decode. Integer runs must account
for the selected format alone. A partial fallback or a missing counter
invalidates the run.

For a strict HTTP comparison, select `-f service_only=true`. This
measures 26 and 256 input tokens with one or four simultaneous streams on
a single server core. The driver runs on another core. Every case has 20
measured streams per server. Prompt reuse, mismatched greedy tokens,
missing projection calls or missing multi-request batches invalidate a run.
See `results/service.json` in the `qwen3-llama-service` artifact for the
raw streams and the throughput, p95 TTFT and p95 TPOT gates. The Actions
summary reports per-case ratios and failed checks. For a local replay
of a completed artifact from the same protocol, run

```bash
PYTHONPATH=benches python3 - results/service.json <<'PYTHON'
import json, sys
from llama_service import finalize, service_table
with open(sys.argv[1]) as source:
    report = json.load(source)
finalize(report)
print(service_table(report))
sys.exit(0 if report["accepted"] else 1)
PYTHON
```

Replay checks the selected profile's prompts, stream counts, arrivals,
completion and operator counters (including warm-up), and recomputes the
latency, throughput and noise gates. The client records each batch and stream
on one monotonic clock in nanoseconds. Replaying those windows verifies
alternating server order, measured batch duration and serial request
separation. For four streams, all request bodies must have been sent
before the first stream receives its last token. Server counters separately
check QuantInfer batching. To expose stalls hidden by average TPOT, the service
summary also takes the largest interval between consecutive tokens within any
stream of each measured batch and reports the median across the five batches.
This diagnostic excludes TTFT and does not change acceptance.
Replay cannot independently verify host
affinity, binary identity or paired quality from the stream file alone.

The `dual` and `dual-long` profiles need two server cores and a separate
client core on the same package and NUMA node. The report keeps the CPU
locations from Linux sysfs. Replay checks for distinct physical cores and
compares the per-thread user and system CPU ticks collected outside each
QuantInfer batch. The first warm-up can create the pool. Both inference
workers must then persist and accrue CPU time in every batch. These counters
show participation only. The latency, throughput and noise checks still apply.

To compare the two strict Q4_0 servers on AVX2, run
`gh workflow run llama-cpu.yml --ref main -f service_only=true -f avx2_only=true`.
For AVX-512 select `-f require_avx512=true` in place of `-f avx2_only=true`.
These runs use the existing five-pair service gates. The default continues
to use automatic ISA selection. Calibrated integer service runs have their
own quality requirements and cannot be combined with these controls.

For local tests, give `llama_service.py` the option `--cpu-isa avx2` or
`--cpu-isa avx512` and put a build of `llama_cpu_probe.cpp` named `probe`
beside `llama-server`. The driver checks that both link the same shared
GGML CPU library and verifies its compiled features. It passes the ISA to
QuantInfer and checks the strict projection width on every batch. Replay
can require the recorded ISA with `finalize(report, require_isa="avx2")` or
`finalize(report, require_isa="avx512")`.

### Ordered x86 softmax and SwiGLU

On x86-64 Linux with glibc 2.31 through 2.44 and the default SIMD
floating-point control mode, ordered GQA evaluates exponentials in
binary64 vectors. A single shared key supplies two vectors on both
AVX-512 and AVX2 with FMA. Only scores in [-80, 0] qualify.
Values near an F32 rounding midpoint and all other
scores use the host scalar exponential. AVX-512 uses a 16-entry table and
a degree-four polynomial on the remainder after reduction by multiples of
ln(2)/16. AVX2 uses a degree-seven polynomial after reduction by multiples
of ln(2). Both check four vectors together and repair individual lanes
with the scalar function. Both kernels track four independent
maxima per lane across the common prefix. They finish the exponential
and ordered denominator sum in blocks of 16 visible keys, followed by
the residual and the packed causal tail. Only the maximum search is
regrouped. The denominator and weighted value reductions retain their
original order.

For single-token decode on Linux x86-64 with glibc, AVX-512 uses
the same exponential for a pair of query heads with 32 through 128
visible keys. The kernel normalizes the full prefix once per head, even
when KV data crosses page boundaries. It keeps key order for the sum
and divides by the denominator. Longer four-pair tiles retain scalar
normalization.

In-place SwiGLU uses the same exponential for at least 2,048 elements,
accepting both signs in
[-80, 80]. It retains division before multiplication and a scalar tail.

Use `bash benches/check_ordered_exp.sh` to run the applicable release
tests on this host. Each test requires its specified vector path and compares the output bits against the system expf for every F32
input with magnitude from 2⁻²⁷ through 80, including a block crossing
each cutoff. Smaller magnitudes round to one. The normal unit
suite also covers the triangular mask, exceptional inputs and short tails.

```sh
cargo test --release --locked -p quantinfer-backend-cpu-simd --lib \
  ordered_exp::tests::scan_ordered_exp_inputs -- --exact --ignored
cargo test --release --locked -p quantinfer-backend-cpu-simd --lib \
  ordered_exp::tests::scan_avx2_exp_inputs -- --exact --ignored
```

Run the paired in-place SwiGLU probe on one pinned core. The output gives
the requested ISA, vector eligibility for this buffer, and the median
of 51 alternating elapsed-time ratios against the scalar expression.
Only rows with `vector=true` exercise the SIMD exponential.

```sh
taskset -c 0 cargo test --release --locked -p quantinfer-backend-cpu \
  --features simd --lib tests::swiglu_probe -- --exact --ignored --nocapture
```

### Online prefill with integer activations

For GGML Q8_0 and K projections the CLI accepts
`--integer-activations --online-attention`. This combination changes
rounding. Validate it separately from ordered attention, using
`gh workflow run qwen3-task-quality.yml --ref main -f integer_only=q8_0 -f online_attention=true -f compare_cpu=true`.
Replace `q8_0` with a K dtype for a single-format pair. The strict control
keeps F32 activations and ordered attention. A performance run uses the
candidate's attention mode only after the pair passes on the exact GGUF.

The AVX2 + FMA kernel processes four query rows and two heads per tile,
in pairs of complete tiles. The AVX-512F kernel processes eight rows per
tile. Both use 64-key blocks, F32 KV, and ordered attention for the
remaining rows and decode. The profile must report `gqa_online_4x2` or
`gqa_online_8x2` for the effective ISA. The CPU comparison checks both
attention and projection counts in the same sample. Run
`cargo test --release --locked -p quantinfer-backend-cpu-simd --lib avx2_online_probe -- --ignored --nocapture --test-threads=1`
for the isolated one-layer comparison.

### Experimental VNNI Q4 × Q8

Use `generate --backend cpu --q4-activation-q8` with a CPU SIMD build and
GGML output-row Q4_0 projections only. The model must be compatible with
an x86 AVX-VNNI or AVX512-VNNI + VL kernel. Failure to meet these conditions
is an explicit error. The option is incompatible with a pinned inference
profile or memory budget. Activation scratch stores one temporary Q8 block
per 32 input elements. The weights and artifact are unchanged. F32 activation
arithmetic remains the default for all layouts.

The Q8 scale is max(abs(x))/127 for each block. Round to nearest with
ties away from zero. Zero blocks contribute zero. VNNI computes unsigned
weight codes times signed activations, subtracting eight times the signed
activation sum. This changes logits. Run the separate public quality check
`gh workflow run qwen3-task-quality.yml --ref main -f vnni_only=true` to
measure perplexity and PIQA against the independent F32 reference. Each
run includes a control using the same weights with F32 activations. A runner
without VNNI cannot satisfy this check. The first uncalibrated Q4 × Q8
run failed both PIQA accuracy thresholds. See the [quality report](../docs/architecture/qwen3-public-quality.md)
for results and the separate validation-only calibration command.

### Selecting a CPU dispatch level for local measurements

By default `generate --backend cpu` selects the host ISA. To measure
AVX2 dispatch even on a wider machine, add `--cpu-isa avx2`. The option
also accepts `scalar`, `avx512` and `neon`. Unavailable selections and
combinations with an inference profile are rejected. This sets the CPU
backend before projection and attention kernels are selected. Individual
kernels still check extra features such as FMA or VNNI.

For a calibrated GGML Q4_0 model, combine `--cpu-isa avx2` with
`--q4-activation-q8-avx2 --online-attention` and record a fresh
`--profile-report`. Verify both `requested_isa` and `effective_isa` in
`metrics.cpu_execution`, along with Q4 prefill, decode, and the online
attention kernel. The Q4 option alone only selects the byte products.
A local dispatch override leaves the reference program and host unchanged.

### Experimental AVX2 Q4 × Q8

On x86-64 with AVX2, use `generate --backend cpu --q4-activation-q8-avx2`
with the same GGML layout, SIMD build, and restrictions as the VNNI mode.
The AVX2 kernel uses pairwise byte products, identical activation rounding
and the same signed correction. It is selected explicitly even on wider
hosts. The CLI rejects combining the two Q4 flags or adding
`--integer-activations`. The latter selects K and Q8_0 projections only.

To evaluate calibrated Q4_0 and online attention, run
`gh workflow run qwen3-task-quality.yml --ref main -f integer_only=q4_0 -f online_attention=true -f compare_cpu=true`.
This first scores a strict control on the same GGUF. Both prefill and
decode must report exactly the expected `avx2_calls` on the candidate,
zero VNNI and strict calls, and no AMX tiles. Only Q4 products are forced
to AVX2. For a separate comparison on AVX2, add `-f avx2_only=true`
to the command above. Both quality runs and the profiled QuantInfer
CLI must report Avx2 for requested and effective dispatch. The reference
uses a separate AVX2, F16C, BMI2 and FMA build. The driver records
its compiled features and rejects AVX-512, VNNI or AMX. This option
also supports integer K and Q8_0 pairs and floating FMA pairs. Omit
`-f compare_cpu=true` for quality only.
The existing `integer_only=all` matrix continues to cover K and Q8_0.

### Calibrated Q4_0 HTTP comparison

With a `cpu-simd` server build, specify `--model qwen3=model.gguf` and
choose one option for that fixed model. Use `--q4-activation-q8 qwen3`
for VNNI or `--q4-activation-q8-avx2 qwen3` for AVX2 byte products.
The name must occur in a `--model` option. All seven projections per
layer must load as GGML Q4_0 panels and the selected instruction set must
be available. Other models retain strict execution. The counters
`quantinfer_q4_strict_calls_total`, `quantinfer_q4_vnni_calls_total` and
`quantinfer_q4_avx2_calls_total` on `/metrics` aggregate across all models.
Both options change logits. Check calibration and public quality separately
before deployment.

The HTTP driver counts 196 projections per Qwen3 forward across all
warm-up and timed requests, minus five for each intermediate 128-token
chunk of each strict Q4_0 request. It accounts for one forward per
prompt chunk and seven more to generate eight tokens. Full
chunks occupy the entire token budget. Each group of N sequences sharing a
forward reduces the total by N minus one. The driver uses the changes in
`quantinfer_batched_sequences_total` and `quantinfer_batched_forward_steps_total`
to calculate this reduction independently of the projection counters.
A missing sequence counter, a partial fallback or a mixed path fails the run.

The same GGUF must also use the shared BF16 head for every sampling step.
Non-final prompt chunks advance KV without projecting vocabulary logits.
For four requests generating eight tokens each, the required delta of
`quantinfer_tied_head_calls_total` is 32 minus batched sequences plus
batched forward steps. At 2048 input tokens and concurrency one this is
32 calls for 92 model forwards, saving 60 vocabulary projections. The
check applies to both warm-ups and measured requests. Older reports
without this counter require the driver from their original commit.

For measured comparisons run
`gh workflow run qwen3-task-quality.yml --ref main -f vnni_imatrix=true -f compare_service=true`.
For AVX2, replace `-f vnni_imatrix=true` with `-f integer_only=q4_0`.
Only a passing calibration and matching public quality pair enables HTTP timing.
The driver checks the exact source commit, model hash and actual kernel
dispatch. Both servers consume the same calibrated GGUF and use F32 KV.

For online attention on AVX-512F or AVX2 with FMA, add `--online-attention qwen3` to the
server command with either Q4_0 option. Both flags must name the same
fixed model. Every layer needs 16 query heads, 8 KV heads and width 128.
Use contiguous F32 KV and at least eight context and batch tokens. This
option changes rounding during prefill. Incomplete eight-row tiles and
single-token decode retain ordered attention. Other models are unaffected.

To test 2048-token HTTP prompts run
`gh workflow run qwen3-task-quality.yml --ref main -f vnni_imatrix=true -f online_attention=true -f compare_service=true -f service_profile=long`.
The measured server follows the validated quality report. For each batch of
four requests the driver checks the change in
`quantinfer_online_gqa_rows_total` against the number of complete eight-row
tiles in each prompt, multiplied by eight rows, 28 layers and four requests.
The ordered service must report zero online rows. The same checks cover
warm-up and timed pairs, sequential and concurrent requests.

### Experimental Linux AMX prefill

Build with `cargo build --release --locked -p quantinfer-cli --features cpu-amx`
on Linux x86-64 using a C compiler with AMX intrinsics. The same explicit
`--q4-activation-q8` flag and VNNI requirements apply. This feature adds an
AMX-INT8 kernel for complete 16-row by 16-output panels of GGML Q4_0.
Each 32-element dot product uses signed Q8 activations, unsigned weight
codes and the same correction and per-block scales as VNNI.

Workers check CPUID and request Linux XTILEDATA permission before using
tiles. A missing capability or permission, an unaligned matrix or single-row
decode uses VNNI. Only completed AMX prefill panels count toward
`cpu_execution.amx_prefill.panels` in the profile report. The regular build
has no AMX C dependency. Validate both output parity and throughput on the
target server before enabling this experimental build for production.

The resident layout is shared with VNNI, including grouped QKV and gate/up
inputs. A partial 16-row stripe sends that entire prefill chunk to VNNI.
A denied worker discards its whole projection group and retries on VNNI.
For a native run, pass the AMX-enabled binary as `--cli` to
`benches/llama_compare.py` and use `--require-amx --vnni-quality DIRECTORY`
with the same validated Q4_0 model and commit. For 2048 tokens the report
must contain 25088 completed 16-row stripes, zero VNNI prefill calls and
196 VNNI calls per decode step. The 26-token case must use VNNI throughout.
A partial fallback fails the native coverage check.

To validate a Linux x86-64 runner, use `bash benches/check_amx.sh require-native`.
This requires both pool workers to acquire tile state and compares all
128×4096 QKV output values with direct VNNI. The log contains nine
interleaved pairs per thread count after warmup. Each sample includes
activation quantization. The summary includes the runner CPU model, allowed
CPUs, median times and the median of the nine paired AMX/VNNI ratios.
Replay the raw QKV lines with `python3 benches/amx_report.py LOG --require-native`.
The two thread counts must each have nine complete samples with 24 AMX
panels per call. These timings are diagnostic. The regular CI step
also accepts safe fallback and labels unavailable measurements separately.

For full CLI acceptance on main, run
`gh workflow run qwen3-task-quality.yml --ref main -f vnni_imatrix=true -f online_attention=true -f compare_cpu=true -f require_amx=true`.
The comparison starts only after paired activation quality passes. It repeats
the native checks on its own runner and verifies every measured dispatch.
The native workflow adds `amx-native.json` to the same artifact as
`results/comparison.json`. From the repository root with the artifact
extracted to `RUN`, replay both sets of QKV samples and check the tile,
projection, grouped dispatch, commit and host metadata with
`python3 benches/amx_report.py RUN/amx-native.json --comparison RUN/results/comparison.json`.
The CLI's pinned CPUs must be a subset of the probe's allowed CPUs.
This check does not replace replay of the request timings and outputs.

Hosted runners may lack tile support. A missing feature or failed permission
check leaves native performance unverified. The fallback build remains the
default for all existing comparisons.

### Socket memory traffic during NUMA service measurements

On a dedicated Linux x86-64 host, add `--numa-nodes 0 1 --numa-imc-bandwidth`
to the normal `tests/conformance/qwen3_service_soak.py` invocation. The
optional counters measure total DRAM traffic on each physical socket while
its replica serves the timed requests. File-backed shared pages, other
processes and remote accesses can contribute to that traffic. Interpret
the measurements alongside replica throughput, tail latency and page
placement. Leave out `--numa-imc-bandwidth` for affinity and page data alone.

This mode needs a distinct socket for each selected node, access to its
Intel `uncore_imc_<index>` PMU representatives and permission to count
system-wide events. Discovery uses the original allowed CPUs on each
node, so the kernel's representative can be outside the selected service
workers. It uses the kernel's event encodings, verifies the
64-byte CAS units and preflights all read/write counters before the soak.
Discovery and replay reject duplicate PMU types under different names
and channels with identical read and write encodings. Paired replay
requires the same channel names, types and event encodings on every
socket. Representative CPUs can differ by socket. Each bandwidth
measurement must retain its socket-wide, all-process scope.
It does not change host permissions. Missing counters, multiplexing or a
measurement interval differing from the timed replica by over 1% fail the
requested measurement. Each `numa_diagnostic.replicas.<node>.numa.imc`
record preserves the event configurations, raw read and write counts,
enabled and running times and decimal GB/s for each direction.

For per-node controls, add
`--numa-nodes 0 1 --numa-threads 2 --numa-scaling-pairs 5` to the service
soak. Each node needs two physical service cores and a separate client
core for this example. Each pair runs every replica by itself and then all
replicas concurrently, reversing the phase order on alternate pairs. The
duration and minimum number of rounds apply to every phase on each node.
The default service checks run once before the pairs. After loading, the
driver verifies that the pool masks allow each worker to use a distinct
physical service core. The report records one feasible assignment under
`loaded.possible_cpu_by_worker`. This checks CPU eligibility only. The
scheduler chooses the actual CPU for each worker.

With fixed threads, the driver records the NUMA node, physical package
and Linux SMT sibling list of every selected CPU in `numa.cpu_topology`.
It checks the same topology again after measurement. Replay checks for
physical core overlap within a replica and across nodes, including the
separate driver CPU. It also verifies the socket of each IMC counter
against the worker and PMU representative CPUs. An IMC representative
may be an unused sibling of a selected CPU.

With at least two fixed service threads per node, the driver also reads
user and system CPU ticks for each Linux inference thread after the first
and last rounds. Round one can create the pool and is excluded from this
counter. The worker IDs and task start times must persist, and each worker
must accumulate CPU time. Each replica's `numa.worker_activity` includes
both snapshots, the clock tick frequency and the CPU seconds per thread.
The `worker_cpu_seconds_per_token` scaling ratio uses the sum of these
seconds divided by the tokens delivered after round one (25 per round).
For each pool thread, these snapshots also include the last CPU observed
in Linux task stat field 39. Both samples must belong to the service CPU
set. They do not trace migrations between samples.

On kernels exposing task `schedstat`, each read records cumulative runtime
in nanoseconds and the two monotonic timestamps bracketing the read.
`worker_activity.scheduling.average_running_workers` divides the sum of
the runtime deltas by the interval enclosing all reads. A value near two
means the pool consumed about two CPU seconds per wall second. Individual
task overlap requires a separate scheduler trace.
When scheduler accounting is unavailable for all workers, this field is
null and tick-based costs remain available. Replay rejects partial
counters, inconsistent coverage and out-of-set CPU samples. Older
tick-only reports remain replayable on their own.

The optional `numa_scaling` report keeps each pair and the medians of
its ratios. The aggregate rate counts delivered tokens over the entire
concurrent interval. Efficiency divides that rate by the sum of the
isolated rates. Check the common overlap divided by the longest interval
before interpreting efficiency. Per-node ratios compare concurrent with
isolated throughput and P95/P99 first-token, subsequent-token and total
latencies. With scheduler runtime available the per-node
`average_running_workers` ratio also compares concurrent and isolated
pool utilization. Each node compares the same prefix of completed streams in
both phases. Each pair records the count per node in `paired_streams`.
Throughput still covers the entire timed phase. When IMC measurement is
enabled, per-node ratios also report socket read and write rates after
checking that both phases used the same PMUs and event configurations.
Ratios above one indicate higher throughput, longer latency or greater
socket traffic for the corresponding metric.
These measurements describe scaling on the selected host. They do not
establish performance relative to another server. A run without the
scaling option keeps the existing `numa_diagnostic` report.

Replay checks every isolated and concurrent service round before comparing
the common stream prefix. Keep the raw rounds, dispatch and completion
counters, RSS samples and all stream timings along with the reported P50,
P95 and P99 values. A matching throughput ratio alone cannot establish
that the run met the service checks.

For a recorded five-pair run with IMC counters, two service threads on
each of nodes 0 and 1 and 32-token KV pages, replay the measurements from
the repository root at the revision that produced the report.

```bash
PYTHONPATH=tests/conformance python3 - service-quality.json <<'PYTHON'
import json, sys
from pathlib import Path
from numa_service import verify_scaling

report = json.loads(Path(sys.argv[1]).read_text())
verify_scaling(report["numa_scaling"], 5, require_imc=True, require_topology=True,
               duration_seconds=300, minimum_rounds=10,
               nodes=[0, 1], threads=2, kv_page_tokens=32)
print(report["numa_scaling"]["median_ratios"])
PYTHON
```

Supply the requested pair count, duration, minimum rounds, nodes, threads per
node and KV page size. Use zero for dense KV. The duration, round count and
service settings apply to every replica in every phase. If replay omits the
placement options, it still checks that all nodes used the same thread
count and KV page size.
The same keyword arguments to `compare_paged` check both dense and paged runs
before selecting a common prefix. Omit `require_imc=True` for runs
without bandwidth counters. Replay checks per-replica timing, request
and disconnect counts, paired streams, worker CPU time when applicable,
disjoint service and client CPU IDs, phase order and placement. For both
startup and loaded snapshots it verifies each thread's CPU mask and
memory-node permissions, recomputes the local shares of mapped and
anonymous memory, and checks that each pool worker can run on a distinct
assigned CPU. New snapshots include the leader PID at both endpoints.
These endpoints cannot establish page locality throughout the run.
The recorded monotonic windows must show that isolated replicas ran
separately and that successive phases and pairs ran in the declared order.
Replay recalculates the common active interval and aggregate throughput over
the entire wall interval. For IMC runs it recomputes rates from CAS and
active nanoseconds for both directions of each channel. The check
rejects multiplexed events, a missing direction, shared sockets and
inconsistent summaries. It cannot reconstruct hardware topology from
the CPU IDs alone. Keep the original machine and placement records.

### Fused floating-point prefill

For a CPU model whose projection weights are F32, F16 or BF16, add
`--fused-prefill` to `quantinfer-cli generate` with a SIMD build. This opts
into F32 fused multiply-add for eligible multi-row tiles with at least eight
input rows. It requires AVX2 with FMA or AVX-512F. F16 on AVX2 also needs
F16C for compact weights. The model loader retains its normal fallback for
unsupported compact formats. Decode still uses ordered products. The change
in rounding can affect logits. Inspect `prefill_fused_float_calls` in the
CPU execution report for actual dispatch.

For row-major F32 projections on AVX-512F the fused kernel prefetches the next
weight rows within each depth block. On two workers, 24–31 input rows,
at least 512 input columns and 512–4096 output columns divisible by 64,
each worker can process half the output columns. This uses up to 248 KiB
of extra scratch per active projection. Allocation failure retains row
partitioning. Both paths accumulate in identical depth order.

For one or two workers on AVX2 with FMA or AVX-512F, GGML F32 projections can retain
16-column stripes in place of the ordinary row-major copy. Both dimensions
must be in 1024–4096, with depth divisible by 512 and output width by 128.
A single worker visits the entire projection directly. AVX2 prefetches four
weight streams for single-worker decode. AVX-512 pairs two adjacent stripes
in a 13×32 prefill tile with 256 depth steps per slice. For a projection
of 9–12 rows, both ordered and fused F32 kernels keep all active rows in
registers during one pass over each slice. Larger projections keep their
original tail decomposition. Decode prefetches eight streams for widths
divisible by 128 and four for other worker splits. With two workers,
eight to 32 rows split the columns with 8 KiB of stack scratch for interleaving. Larger prompts split
rows. Single-token decode and short tails retain
separate multiply and add operations. Add `-f avx2_only=true` to the
fused workflow below to check all 196 resident projections per chunk
and per decode step on both worker counts. Ordered F32 uses 191 panels
on intermediate chunks. In the final multi-row chunk it dispatches the
last O, gate, up and down as four one-row products. A single-row final
chunk and each decode step still dispatch all 196 one-row products.
For the same layout with separate multiplies and adds in every phase, use
`gh workflow run llama-cpu.yml --ref main -f dtype=f32 -f avx2_only=true -f accept=true`.
For the AVX-512 path use
`gh workflow run llama-cpu.yml --ref main -f dtype=f32 -f require_avx512=true -f accept=true -f trace=true`.
Both strict comparisons check the physical layout and reject any FMA hits.

For the same-GGUF F32 evaluation, run
`gh workflow run qwen3-task-quality.yml --ref main -f fused_prefill=true -f online_attention=true -f compare_cpu=true`.
Both sides must clear the independent F32 token likelihood gate. The
candidate uses fused projections and, when requested, online attention.
The benchmark verifies the GGUF digest, source revision and both reports.
For standalone AVX2 quality coverage on a wider host, select `avx2_only=true`
with either `fused_prefill=true` or `integer_only=q6_k` and omit performance
comparisons. This limits both QuantInfer runs to AVX2. The independent
reference still uses its own execution settings.

### Independent BF16 vocabulary head on cold file pages

Use two physical cores on one Linux NUMA node and a private, writable
model file. The script asks Linux to evict only this file before each
fresh process, then checks the file pages with `mincore`. No system-wide
cache settings are changed. This does not control storage or hypervisor
caches.

For the TinyLlama diagnostic, build the CLI with
`cargo build --release --locked -p quantinfer-cli --features cpu-simd` on
`a0ee4fb` and the candidate, saving each binary separately. Use
`TinyLlama/TinyLlama-1.1B-Chat-v1.0` at revision
`fe8a4ea1ffedaf415f4da2f062534de366a451e6`. Check SHA-256 before conversion.

```sh
echo '486bedda3a6988332e60d9638a09ca4b260d34ebcf1b19e22cf3b140b63d8fe9  config.json
6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933  model.safetensors' | sha256sum --check
cargo run --release --locked -p quantinfer-convert -- --config config.json \
  --weights model.safetensors --quantize q4_0 --output untied.qif
GITHUB_SHA=$(git rev-parse HEAD) python3 benches/independent_head.py \
  --baseline ./baseline --candidate ./candidate --model untied.qif --output cold-run
```

The script checks one warm-up and five alternating process pairs with
26 fixed token IDs and eight greedy outputs. It requires matching hashes
for the profiled file and executables, identical tokens and KV size, and
a weight estimate reduced exactly by the independent panel size. Each
candidate must use the panel once in prefill and eight times in decode.
`comparison.json` retains the samples. Treat timing as diagnostic if
`summary.stable_cold_samples` is false. Residual pages, CPU steal over
1% or any measured metric with maximum/minimum over 1.25 disqualify a run.

### TinyLlama CPU acceptance

These manual runs on main use a separate machine for each comparison.
Both binaries in one comparison run on the same machine with the same
features. Only reports, hashes, revisions and generation logs are archived.

```sh
gh workflow run tinyllama-cpu.yml --ref main -f workload=independent-head
gh workflow run tinyllama-cpu.yml --ref main -f workload=tmac
```

The first run applies the cold-file checks above. The pinned QIF must
save exactly 125 MiB of resident weights. Measured resident RSS must also
decrease. A noisy run still archives its samples and fails acceptance.

The second run compares with `3896189` using TheBloke's TinyLlama 1.1B
Chat v1.0 Q4_0 GGUF at `52e7645ba7c309695bec7ac98f4f005b139cf465`.
The driver repeats the 26 input IDs to form 256 and 1920 token prompts.
It checks all seven LUT4 projections in each of 22 layers, requires an
untied output, and rejects Qwen3 grouped decode counts. The same spread,
steal, memory, latency and throughput limits apply as in the Qwen3 T-MAC
driver. Run the existing Qwen3 comparison without `--tinyllama`.

### Replay a paired public quality report

Use the source revision that produced both reports and its independent
reference artifact. For a standard or extended activation pair run

```sh
GITHUB_SHA=$(git rev-parse HEAD) \
QUANTINFER_QWEN3_TASK_REFERENCE=reference/reference.json \
python3 benches/paired_quality.py quality/control.json quality/task-quality.json
```

For Q8_0 KV add `--kv-q8` before the two paths. The public quality job and
the CPU and HTTP comparison jobs supply the reference automatically. Replay
checks scoring source files, protocol, input IDs, actual forward sizes and
operator counts. It recalculates both PIQA predictions per question, the
per-token errors, perplexity and the frozen limits. Running the local script
without the reference retains the structural pair checks only.

### Strict AVX2 Q4_0 quality

Run `gh workflow run qwen3-task-quality.yml --ref main -f avx2_only=true`
with the other selectors left at their defaults to score calibrated GGML
Q4_0 using strict floating activations on AVX2. Add `-f cohort=extended`
for 256 PIQA questions. The scorer verifies the effective ISA and every
strict Q4_0 projection for the actual context chunks and continuations.
This selection does not request a timing comparison.

The strict Q4_0, K and F32 GGUF controls also record `intermediate_chunk`
on supported CPU backends. The scorer takes 136 consecutive tokens and
one continuation from the first two perplexity windows, removing their
one-token overlap. It compares two full forwards with a 128-token
cache-only chunk followed by an eight-token last-position forward. Both
paths must agree bit for bit at the prompt end and after the continuation.
The report includes the full-vocabulary and per-layer KV digests and
checks 392 versus 387 panel calls, or 26656 versus 25988 panel rows for K.
The probe runs before the scored counters and does not change the samples
used for perplexity or PIQA.

For the isolated strict kernel comparison on AVX2, run
`cargo test --release --locked -p quantinfer-backend-cpu --features simd --lib strict_avx2_panel_probe -- --ignored --nocapture --test-threads=1`.
Use `strict_avx512_panel_probe` in the same command for AVX-512F.
Each pair uses identical packed weights and inputs, checks every output
bit and prints the two tile heights. On AVX2 the probe includes activation
reordering. For more than 16 rows it compares the original 16-row limit
with the depth-aware traversal and skips identical choices. At depths
1024, 2048 and 3072, workers can share a panel across up to 32 rows
when the pool has one or two workers and averages at least 24 rows each.
Wide tiles reorder only 1024 inputs per pass, using at most 128 KiB of
temporary storage per worker. The next pass resumes the same ordered sum.
A failed reservation falls back to smaller tiles. Smaller AVX2 tests
and all AVX-512F tests use a four-row baseline.
AVX-512F shares decoded weights directly across five to eight input rows
and retains the same reduction tree and block order.

Strict Q4_0 single-row projections with two workers use four contiguous
output ranges when both dimensions are 1024–3072. Ranges start on
16-column boundaries. The worker that finishes first can take another
range. The input reduction and block order are unchanged.

For AVX2 RMSNorm, plain inputs with at least 16 rows and 128–1024
channels divisible by eight interleave two independent eight-row sums.
An extra eight complete rows use one sum. Residual normalization, wider
rows and RMSNorm with RoPE retain eight-row groups. Incomplete groups
use the scalar tail.

### Native BF16 dot products

Use `quantinfer-cli generate --bf16-prefill` with a `cpu-simd` build on
AVX-512F, BW and BF16 hardware. All transformer projection matrices must be
BF16 with output widths divisible by 32. Use a chunk size of at least eight
and omit inference profiles, memory budgets and `--fused-prefill`. This
experimental option rounds activations to BF16 and uses VDPBF16PS with F32
accumulators. Small final chunks and single-token decode retain the ordered
kernels. Quality must be assessed separately for this rounding mode.

With two workers, 16–32 input rows, at least 1,024 input columns and
1,024–4,096 output columns divisible by 64, each worker can compute half
the output columns. This lets each worker reuse interleaved BF16 pairs
across all the input rows. The weights keep their original layout. The
two halves occupy disjoint regions of one output allocation. Interleaving
uses 8 KiB of stack scratch. Both paths use the same BF16 pair order.

The CLI rejects a missing instruction set or partial projection dispatch.
With `--profile-report`, check `metrics.cpu_execution.prefill_bf16_dot_calls`
against the number of projection matrices times the number of chunks of
eight or more rows. The optional paired kernel check compares resident BF16
weights using FMA and native BF16 on one and two workers.

```sh
cargo test --release --locked -p quantinfer-backend-cpu --features simd \
  --lib native_bf16_prefill_probe -- --ignored --nocapture --test-threads=1
```

Use the public task workflow to compare strict compact weights and one
opt-in projection kernel on identical GGML output rows. Select
`compact_prefill=f16_fma`, `bf16_fma` or `bf16_dot`. Both reports must pass
the same frozen accuracy and perplexity limits. Online attention and
performance comparisons are separate. The verifier checks 196 projection
matrices, all scored batches including tails, and candidate calls on chunks
of at least eight rows. An unsupported ISA fails the preflight.

```sh
gh workflow run qwen3-task-quality.yml --ref main -f compact_prefill=bf16_dot
```

### T-MAC Q4_0 streaming regression

On `main`, dispatch `gh workflow run tmac.yml --ref main -f paired_model=true`.
The manual job builds both the candidate and pre-streaming commit
`38961892fa0b12aa75ebc8fa31248e6c9320f72f` with `cpu-simd,tmac`. It converts
the pinned Qwen3-0.6B source to one GGML Q4_0 file without calibration. Both
CLIs run on one pinned x86 core, with 128-row prefill chunks, F32 KV, and
32 greedy output tokens. At each of 26, 256 and 2048 input tokens, the
warmup pair and five alternating pairs must agree on tokens and on KV,
workspace and shared head sizes. The current CLI's
`metrics.tmac_execution` reports actual prefill and decode projections, rows
and output elements by kernel. Every eligible output must use the host's
16-column AVX-512F or 8-column AVX2 implementation. The CLI profiler writes
the final emitted token to KV, so decode has 32 forward calls.

For contiguous F32 KV at 1024 through 32768 visible tokens, one or two
workers traverse four KV heads per task in 32-token tiles. Each query
still normalizes over all visible tokens. The decode stage reports
`grouped_gqa_rows` for this subset of the single-token GQA calls.
The paired T-MAC check requires all 896 layer calls in the 2048-token
case to use the grouped traversal and no such calls at 26 or 256 tokens.
Short prompts, contexts above 32768, larger worker pools, compact KV,
and paged KV keep the per-head path. Through 4096 tokens the grouped
score buffer uses at most 128 KiB per worker on the stack. Longer
contexts use heap scores in both implementations. Grouping reduces
eight allocations to two per layer and keeps the total allocated bytes
per layer constant. Each worker can hold up to 1 MiB of live scores
instead of 256 KiB at 32768 tokens. The KV layout is unchanged.

Native-axis Q4_0 groups 32 output channels in a block. When the T-MAC
backend selects the packed CPU fallback for this layout, the phase report
includes `native_q4_cpu_calls` separately. LUT4 projection, row and output
counts only cover actual input-axis lookup products. The Qwen3 streaming
gate rejects a phase containing fallback calls.

`paired/summary.json` includes all runs and both binary digests. Reject
steal above 1% or a measured timing spread above 1.25. Require median
load, prefill, TTFT, decode time and RSS ratios at most 1.10 and decode
throughput at least 0.95. This gate covers internal regressions only.

### Compact floating-point projections against llama.cpp

Add `-f online_attention=true` to a compact prefill pair to evaluate
online attention on the candidate only. F16 FMA, BF16 FMA and native
BF16 dot all require separate quality evidence for this combination.
Both sides use F32 KV. The Rust scorer checks the exact number of full
eight-query groups across the evaluation batches. The timing driver reads
the mode from the matching quality report, verifies the arithmetic and
requires every eligible query row to use online attention.

Run `gh workflow run qwen3-task-quality.yml --ref main -f compact_prefill=f16_fma -f compare_cpu=true`.
The other paired modes are `bf16_fma` and `bf16_dot`. Each checks both
the ordered control and the requested arithmetic on the same compact
GGML projection weights. Only a successful pair can launch the six-case
comparison. The comparison rebuilds the GGUF, checks its SHA-256 and
source commit against the pair, checks SIMD availability on the timing
host, and requires all 196 projections with 880803840 bytes of compact
resident weights. Every eligible prefill call must use the selected
arithmetic, and every decode call must use ordered accumulation. As with
F32, the non-Q4 gate covers decode only. Check the separate prefill,
TTFT and request ratios for full-request performance.
