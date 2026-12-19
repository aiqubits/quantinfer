# Qwen3-0.6B calibrated regression inputs

These synthetic inputs were declared before the first Qwen3 GPTQ/AWQ/AutoRound
run. Thirteen calibration conversations and six separate holdouts cover English,
Chinese, history, and thinking mode. They are a bounded regression set, not an
unbiased task benchmark or evidence of general model accuracy. Holdout activations are never supplied
to per-weight optimization. After the first profile feedback these samples are
development regression checks for profile selection, not fresh blind evaluation.
The quality gates remain fixed at KL <= 0.5 nat and Top-10
overlap >= 6 for every holdout. Failures must retain their reports and must not
be addressed by silently changing these inputs or thresholds.

`tests/conformance/qwen3_calibration_prompts.py` verifies the pinned source files
and Transformers version, then renders the model's official chat template into
immutable token JSONL. The preparation report records both source and rendered
dataset hashes and each conversation's length. The workflow uses 4-bit weights,
32-value groups, a 96-token context, 256 MiB of statistics budget and 512 MiB of
quantizer workspace budget. AutoRound uses 32 iterations and four threads.

The real-model test checks all 196 projections, independent F32 logits, unchanged
nonprojection payloads (except AWQ's declared normalization folds), publication
parity, exact SINGLE/PACKAGE weight and cached-generation parity, and rejection
of insufficient budgets without publishing an artifact. Task accuracy and
perplexity remain separate acceptance items.

The initial AWQ 20-point profile failed the fifth regression input: KL was
0.0001225766 but Top-10 overlap was 5, below the unchanged threshold of 6.
The next profile uses a 40-point calibration-only scale grid, containing all
20 original ratios. Its acceptance remains pending. Inputs and quality gates
were not changed. The pre-EOS-fix GPTQ and AutoRound runs met the numeric,
payload, and container gates, but their generation evaluator ignored artifact
EOS. The corrected evaluator records its EOS ID and is being revalidated.

Quality failures retain diagnostic sidecars with all sample measurements and
projection records while publishing no model. Failure reports explicitly mark
quality failed and artifact/payload verification false. Task accuracy and
perplexity remain separate acceptance items.

The 40-point AWQ profile also failed locally (fifth input Top-10 4), while the
same profile passed on a remote CPU (Top-10 6). Source tensor/token data match,
but later-layer quantized payloads differ; backend provenance is now reported.
The complete-projection clipping guard fixes an independently reproduced loss
problem, but did not resolve this Qwen3 failure.

The next AWQ calibration profile appends eight raw 64-token WikiText validation
windows to the unchanged 13 conversations (21 samples / 831 rows). These first
512 validation tokens were selected independently for the public task/mixed
precision protocol before its model scores were evaluated. The six development
holdouts and every KL/Top-10 gate remain unchanged. This is an explicit
calibration-data expansion, not a change to expected validation results.
`wikitext-validation-512.json` records source revision/SHA, tokenizer SHA,
selection and attribution. Its derived data retain CC-BY-SA-3.0 / GFDL licensing:
[WikiText / Salesforce](https://huggingface.co/datasets/Salesforce/wikitext),
[CC-BY-SA-3.0](https://creativecommons.org/licenses/by-sa/3.0/).
GPTQ and AutoRound continue using the original 13 calibration conversations.
