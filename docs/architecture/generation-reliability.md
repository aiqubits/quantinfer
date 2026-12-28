# Dense CPU conversion and generation checks

## Convert and validate

The default SafeTensors path checks architecture options, source shapes and
required tensors before quantization. It validates the staged artifact and runs
one CPU forward pass on token zero, checking shape and finite logits. The QIF
probe reads layers sequentially. A successful probe does not measure model
accuracy. Container-only operations such as `from-gguf` can carry arbitrary
tensors. Use `verify --model` to require an executable dense QIF.

```sh
quantinfer-convert --config config.json --weights model.safetensors \
  --tokenizer tokenizer.json --tokenizer-config tokenizer_config.json \
  --generation-config generation_config.json --quantize q4_0 --output model.qif
quantinfer-cli verify --input model.qif --model --json
```

The converter prints `quantization_report=` followed by JSON. Fractions count
physical tensor elements and tensor payload bytes before container compression.
They include unquantized embeddings, normalization and output tensors. An
unaligned projection appears in `fallbacks`. A non-float request that encodes no
quantized tensors fails. Check file size separately for storage comparisons.

Use `--projection-dtype bf16` or `--projection-dtype f16` to store the
seven attention and MLP matrices per layer in compact floating point. This
works with QIF, native GGUF and GGML output-row GGUF. Norms, the vocabulary
head and the input embedding retain their defaults. The projection setting
is mutually exclusive with integer quantization and mixed-precision plans.
Check `tensors_by_storage` and the manifest when comparing file layouts.

```sh
quantinfer-convert --config config.json --weights model.safetensors \
  --tokenizer tokenizer.json --tokenizer-pre qwen2 --gguf-layout ggml \
  --projection-dtype bf16 --output-format gguf --output projections-bf16.gguf
```

Optional native QIF flags `--embedding-dtype f16|bf16` and
`--deduplicate-tied-head` affect the embedding and LM head. Deduplication
requires tied weights and matching SHA-256 over decoded F32 values in their
original source order before rounding. Different explicit heads are rejected
when deduplication is requested. Defaults retain separate explicit heads and
F32 storage. A smaller file may still expand to F32 in memory. Validate compact
variants separately. The mixed precision optimizer assumes its original
storage costs and cannot be combined with these options.

Use new output paths. File publication uses same-filesystem hard links without
overwriting existing files. The GGUF manifest is installed last. Installation
errors roll back files installed by that invocation. A process crash may leave
unreferenced files. On Linux, `--replace-package` atomically exchanges an entire
dedicated GGUF directory containing `model.gguf`, `manifest.json` and
`checksums.sha256`. Both inventories and checksums must validate. This is an
explicit replacement operation. Keep a separate backup if rollback after
successful replacement is required.

## Text, stopping and reproducibility

Qwen3 uses NFC and byte-level BPE with Unicode-aware segmentation. For the
pinned Qwen3 vocabulary, exports without a generation configuration retain
legacy native metadata to reproduce the frozen GGUF and QIF bytes. Readers
recognize the original stop markers. Supplying the generation configuration
embeds the original JSON, digest and stop IDs. Other sampling parameters in
that file do not change the greedy default.

The model stop list applies to prompt, messages and token IDs. Override it
with CLI `--eos-token-id` or HTTP `eos_token_id`. For a fixed length use
`--ignore-eos`, HTTP `ignore_eos: true`, C `QUANTINFER_EOS_DISABLED` or Python
`eos_token_id=None`. An explicit override and ignore flag conflict. Sampling
uses the request seed and emitted token index, so an interleaved request does
not consume another stream's randomness. Rust callers using exhaustive
`GenerationConfig` literals must add `additional_eos_token_ids` or use
`..Default::default()` and `with_eos_ids`. Existing seeded stochastic sequences
change. The terminal token is returned without an extra KV update. The frozen
CLI `--profile` benchmark still processes the last non-EOS token.

HTTP `ignore_eos` disables early termination while leaving all token IDs
eligible for selection. To exclude specific IDs, send `suppress_token_ids`
as an array of vocabulary IDs to `/v1/generate`. Exclusions are request-local,
apply before greedy selection, top-k and top-p, and work with streaming.
Duplicate entries are ignored. Out-of-vocabulary entries and suppression of
every candidate return HTTP 400. The default is an empty list. Rust sessions
can use `DecodeSession::with_suppressed_tokens`.

Strict detokenization rejects invalid UTF-8. Generated text uses replacement
characters for incomplete or invalid sequences. SSE clients should concatenate
token IDs before decoding. Stream and non-stream responses preserve the ID and
finish reason. HTTP preprocessing runs on bounded blocking workers. Deadlines
cover preprocessing and queueing. In-flight CPU operations cannot be preempted.
Long prefills yield between `--max-batch-tokens` chunks. The server defaults to
F32 KV. Use `--kv-cache-dtype f16` to opt in. KV capacity is separate from total
process RSS, reload overlap, logits and sampling workspace.

## Reproduce locally on Linux

```sh
cargo build --locked -p quantinfer-c -p quantinfer-cli -p quantinfer-server -p quantinfer-convert
python3 tests/conformance/generation_contract.py
python3 -m pip install tokenizers==0.22.1 jinja2==3.1.6
python3 tests/conformance/generation_contract.py --qwen3 /path/to/pinned-tokenizer-files
cargo test --locked -p quantinfer --test sampling_memory -- --nocapture
python3 tests/conformance/qwen3_heldout.py --server target/release/quantinfer-server \
  --model model.qif --output heldout.json
```

The optional tokenizer directory contains `tokenizer.json`,
`tokenizer_config.json` and `generation_config.json` from the pinned manifest.
The generation contract uses synthetic weights. It checks the original
calibration and holdout token digests against an independent tokenizer.
The six new generation cases are a small published diagnostic set kept out of
calibration. They are insufficient to certify quality. Report per-case outputs
alongside the existing public task and perplexity gates. Follow the
[historical evidence instructions](../../scripts/README.md) to distinguish
old results from reruns at the candidate commit.

### SmolLM2 calibration input

The pinned SmolLM2-135M F32 GGUF now contains the tokenizer hash, token types,
BOS/EOS insertion flags, pre-tokenizer and stop IDs. The SmolLM pre-tokenizer
isolates digits before applying GPT-2 byte-level splitting. The previous file
hash began with `2549efaf` and the new one begins with `d2724edf`. Both have the same 272
tensor descriptors and identical tensor payloads. The full file digest and
the numeric calibration and validation digests are checked separately.
To reproduce the latter, load the pinned `tokenizer.json` with Hugging Face
Tokenizers 0.22.1. Encode each JSON string in the respective GPTQ fixture
with `add_special_tokens=False` and hash the concatenated UTF-8 lines
`{"tokens":[1,2,...]}` with no spaces and a trailing LF on every line.
