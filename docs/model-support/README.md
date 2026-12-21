# Model support

The current delivery scope is the pinned Qwen3-0.6B Dense checkpoint on Linux
x86_64. The [software MVP delivery index](../architecture/qwen3-software-mvp-closeout.md)
records source-specific acceptance, package/ABI versions, actual build options
and retained failures. Implemented capabilities below do not certify every
model/format/ISA combination. PR #60 attention optimization and further physical
host performance work remain deferred and unmerged.

QuantInfer separates model semantics from file formats. A model adapter reads
architecture configuration and emits `ModelSpec`, tensor roles, attention,
normalization, FFN, positional encoding, vocabulary, and LM-head semantics.
SafeTensors, sharded SafeTensors, GGUF, and the current QIF artifact currently
map storage into those roles. Historical QIF v1 remains only as an internal
fixture path. The public QIF API is available through
`quantinfer_format::qif`, including package and compressed profiles.

## Supported dense models

### Qwen3 Dense

The Qwen3 adapter validates grouped-query attention, head dimension, Q/K
normalization, RoPE, vocabulary, tied embeddings, and the supported
`Qwen3ForCausalLM` architecture. It supports F32, Q8_0, Q4_0, Q4_K, Q5_K,
Q6_K, KV cache, deterministic generation, official chat templates, and
optional PEFT LoRA projections. Sliding-window attention and custom RoPE
scaling are rejected explicitly until their execution semantics are added.
Current x86 real-model acceptance is limited to the pinned Qwen3-0.6B
checkpoint; larger checkpoints are outside this acceptance matrix.

Pass `--tokenizer-config tokenizer_config.json` together with `--tokenizer`
when converting to bind an official chat template to the artifact. The exact
UTF-8 configuration and its SHA-256 are stored as string metadata under
`quantinfer.tokenizer.config_json` and `quantinfer.tokenizer.config_sha256`.
The configuration is limited to 16 MiB and its template is compiled before
publication. Native QIF profiles/codecs and GGUF preserve this information.
The runtime validates the configuration digest before using its template;
compatible GGUF `tokenizer.chat_template` strings are also supported.

CLI `--chat` prefers the artifact's template and retains the existing Qwen3
single-turn renderer for older artifacts. `--messages MESSAGES.json` and
optional `--tools TOOLS.json` require an artifact-bound template and accept
JSON arrays for multi-turn history and structured tool calls. HTTP generation
accepts exactly one of `prompt`, `tokens`, or `messages`; `tools` and
`enable_thinking` accompany structured messages. Raw prompts remain raw text.

Generation uses `DecoderModel::forward_last` to project only the last hidden
position while advancing all input KV state. `forward` still returns logits
for every input position. `prefill_last` and `generate_stream_with_prefill`
bound prompt activation buffers by a caller-selected chunk size; CLI exposes
this as `--prefill-chunk-size N`. Dense prefill projects the final row once,
after every chunk has advanced the KV state.
CPU loaders retain Q4_0 projection codes in packed form with F32 scales,
using 20 bytes per 32 values instead of the logical representation's 36 bytes.
This changes no QIF/GGUF bytes or quantization values. Tied floating embedding/head
weights share storage on CPU when the head is absent or verified equal to the
embedding transpose. A different explicit head keeps its original values.
The CPU head operator consumes the shared layout directly; flat tensor access
can materialize a compatible row-major view. Profile reports expose the saved
head bytes and actual dispatch; preflight memory budgets remain conservative.

CPU `--threads N` enables output-channel parallelism during single-token decode
and row parallelism during prefill. Inference profiles supply their own thread
count. With `cpu-simd`, native row-major Q8_0/Q4_0 projections use AVX2/AVX-512
updates when available; unavailable ISAs retain the scalar fallback. Profile
reports include the actual dispatch decisions by dtype/layout and the effective
thread count. See [CPU execution](../../backends/cpu/README.md) for the K-quant,
worker-pool and numerical-reduction boundaries.

### Llama Dense

The Llama adapter covers the decoder-only dense layout used by the pinned
SmolLM2-135M fixture, including GQA, RoPE, RMSNorm, F32/Q8_0/Q4_0 execution,
KV cache, and tokenizer metadata. Its independent Transformers reference is
exercised in model conformance CI.

## Quantization and adapters

Native GGUF execution supports Q8_0, Q4_0, Q4_K, Q5_K, and Q6_K. Calibration
statistics and imatrix channel weights are collected through the CLI and are
attached to conversion metadata. Mixed-precision policies are validated against
the model manifest and memory plan.

External SafeTensors adapters cover GPTQ, AWQ, AutoRound, and LLM Compressor
W4A16 layouts. PEFT LoRA adapters are loaded from `adapter_config.json` and
SafeTensors factors and can be attached to loaded dense models or registry
entries.

## Adding a model

1. Add a semantic adapter under `crates/quantinfer-model/src`.
2. Keep source tensor names and format parsing in the adapter/reader boundary.
3. Add a small synthetic fixture for shapes and tensor roles.
4. Add a pinned external artifact, tokenizer vectors, and independent logits
   or generation references under `tests/conformance`.
5. Register the model in the conformance workflow and document unsupported
   configuration fields with an explicit error.

Weights are never committed to the repository. CI downloads a fixed revision,
verifies its checksum, and records the exact artifact in the job summary.
