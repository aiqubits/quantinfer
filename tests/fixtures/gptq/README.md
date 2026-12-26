# Whole-model GPTQ fixed prompts

The 13 calibration prompts are synthetic declarations, not a training dataset.
The workflow observes actual projection activations for each prompt and starts
a fresh cache each time. The first three prompts (21 token rows) were also used
by the earlier single-projection test and a failed initial whole-model run.

The initial whole-model Q4_0 run exceeded the unchanged 0.5-nat KL gate on the
first development-validation prompt (0.5525935556259604). Before the expanded
calibration run, ten calibration prompts and two additional validation prompts
were declared. The first two validation lines are development samples; the
last two were newly declared before that expanded run. No validation line is
included in calibration. These are a bounded regression set, not an unbiased
benchmark or evidence of general task accuracy.

The real-model workflow keeps maximum KL 0.5 and minimum Top-10 overlap 6 for
each of the four validation inputs. It records exact dataset hashes, every
projection's calibration row count and source/packed hashes, and verifies
published-model parity. Numeric quality and container parity are separate gates.

## SmolLM2-135M GPTQ calibration supplement

The 13-prompt configuration was reproduced with KL 0.639789 and Top-10
overlap 5 on the first validation input. The original file remains intact for
AWQ and AutoRound. For SmolLM2 whole-model GPTQ, append the 24 synthetic
examples in `smollm2-supplement.jsonl` to the original prompts in file order.
They cover everyday prose, dialogue, instructions, quantities, code and
structured data. This raises the number of observed activation rows from 159
to 787 for a model with 576 hidden channels. No validation prompt was added.
The original four validation prompts and per-prompt thresholds are unchanged.
The corpus was expanded after observing failures on these examples. Treat
all four as development regressions, not an independent accuracy estimate.

```sh
cat tests/fixtures/gptq/calibration.jsonl tests/fixtures/gptq/smollm2-supplement.jsonl > smollm2-calibration.jsonl
quantinfer-convert gptq --input smollm2-f32.gguf --dataset smollm2-calibration.jsonl \
  --validation-dataset tests/fixtures/gptq/validation.jsonl --max-sequence-length 64 \
  --maximum-kl 0.5 --minimum-top10-overlap 6 --output smollm2-gptq.qif --report smollm2-quality.json
```

Use the pinned SmolLM2 tokenizer with no automatic special tokens. The test
checks the hashes of both the JSONL files and the numeric token sequences.
See [generation reliability](../../../docs/architecture/generation-reliability.md)
for the digest encoding and source artifact details.
