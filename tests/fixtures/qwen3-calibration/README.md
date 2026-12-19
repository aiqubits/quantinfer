# Qwen3-0.6B calibrated regression inputs

These synthetic inputs were declared before the first Qwen3 GPTQ/AWQ/AutoRound
run. Thirteen calibration conversations and six separate holdouts cover English,
Chinese, history, and thinking mode. They are a bounded regression set, not an
unbiased task benchmark or evidence of general model accuracy. No holdout is used
for optimization, and the quality gates are fixed at KL <= 0.5 nat and Top-10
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
