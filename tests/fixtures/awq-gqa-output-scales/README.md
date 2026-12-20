# Shared GQA V/O scales

The converter previously skipped V/O scaling when query and KV widths differed.
A GQA value channel can still be scaled if every query head sharing that KV head
uses the same inverse output-channel compensation. This fixture uses eight
query heads, two KV heads and eight dimensions per head.

The frozen input, Q, K, V and O F32 tensors use independent synthetic seed 0
from a fixed 0..15 search; no checkpoint, calibration text or heldout input is
accessed. Each KV channel has a distinct magnitude, repeated across its four
query heads. Average absolute attention-output statistics are tied across these
heads before the unchanged forty-point scale search. Both V and O are quantized
for each candidate, together with Q and K, using the refined signed F16 grid.

Independent Torch and the actual Rust Qwen3 attention runtime agree on all forty
losses and the selected ratio 23/40. Quantized attention MSE changes from
0.00297641684 at identity to 0.00005866725. Floating attention is preserved to
less than 1e-5. This demonstrates a possible improvement on synthetic data; it
is not evidence that a real checkpoint passes its heldout quality gates.

Run `python tests/conformance/awq_gqa_output_reference.py` in the existing Torch
reference environment, and the named converter regression
`shared_gqa_output_scales_preserve_float_attention_and_reduce_quantized_loss`.
The JSON records the exact byte digest, dimensions, profile and all forty losses.
