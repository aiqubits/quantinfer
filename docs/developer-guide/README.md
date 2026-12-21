# Developer guide

The repository is a Cargo virtual workspace. Keep dependency direction
one-way: core tensor contracts do not depend on model, format, runtime, or
vendor crates; optional backends and bindings depend on the public contracts.

## Local checks

Before pushing a commit, run the same checks as the fast CI job:

```sh
cargo fmt --all -- --check
cargo check --workspace --locked
cargo test --workspace --locked
cargo run --locked -p quantinfer-xtask -- bench
cargo clippy --workspace --all-targets --locked -- -D warnings
git diff --check
```

The local conformance task checks ByteTokenizer, a synthetic chat prompt and
small Q8_0/Q4_0 tensors. It downloads no artifacts and executes no real model:

```sh
cargo run --locked -p quantinfer-xtask -- conformance-synthetic
```

`conformance` remains a compatible alias. Both commands report
`conformance_scope=synthetic` and `real_model_acceptance=not_executed`, followed
by the existing `conformance_ok` result. Success here or in `cargo test
--workspace` does not establish Qwen3 model acceptance.

## Real Qwen3 acceptance

The [Model Conformance workflow](../../.github/workflows/model-conformance.yml)
downloads checksum-verified artifacts from the pinned model manifest and runs
independent reference and real-model tests. To request its existing Qwen-only
full scope on an approved branch or tag:

```sh
gh workflow run model-conformance.yml --ref <APPROVED_BRANCH_OR_TAG> \
  -f model_scope=qwen3-0.6b
gh run list --workflow model-conformance.yml --event workflow_dispatch
gh run view <RUN_ID> --json headSha,event,status,conclusion,url
gh run download <RUN_ID> --dir <EMPTY_REPORT_DIRECTORY>
```

Record the actual run ID and `headSha`; a branch name is not an immutable
acceptance identity. Inspect `qwen3-scope.json` and original job results against
the [smoke/full matrix](../architecture/qwen3-acceptance-scope.md). The full
scope includes 36 native publication combinations and the independent 2K
sequence; the CPU dispatch matrix uses short/256-token inputs. Conditional
skips are not passes. Public task quality, calibrated quantization, memory,
F16 KV and service-soak workflows retain their separately documented scopes.

For local real-model execution, use the fixed inputs, environment variables
and test commands in that workflow; its artifact preparation is not performed
by `xtask conformance`. Keep model revision/checksums and existing numerical,
quality, resource and benchmark protocols. Performance observations and known
failures retain their original outcomes even when optimization is deferred.

## Change boundaries

Format readers return validated storage descriptors. Model adapters create
semantic roles. Quantization providers own inspect/validate/quantize/dequantize
and export layout. Runtime providers resolve capabilities. Kernel backends
perform numerical operations. Do not infer a capability from a filename or
silently re-quantize a tensor while converting formats.

Every new quantized layout needs a descriptor, validation errors, a synthetic
round trip, a runtime dispatch test, and a conformance or numerical gate when
an external reference exists. Keep unsafe code in optional backend crates; the
core, scalar CPU backend, and kernel contracts remain safe Rust.

## Commit and CI workflow

Use small independently buildable pull requests. Review the exact final head
and its checks before merging; after merge, verify the actual main commit and
the workflows it triggered. Keep failures and skipped steps explicit instead
of treating the workflow name as proof of coverage. Changes touching a provider
should also update its path-filtered workflow and capability documentation.
