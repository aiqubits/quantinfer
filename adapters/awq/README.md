# AWQ

The adapter reads AutoAWQ packed checkpoints and also exposes the native
`AwqProvider` for calibration and weight production. See the
[converter workflow](../../tools/quantinfer-convert/README.md#awq) for
model-level calibration, artifact publication and quality validation.

The provider searches channel scales from mean absolute calibration
activations. For each ratio it evaluates the active model operation with
simulated quantized weights and selects the minimum reconstruction loss.
For attention and SwiGLU scale search, the converter also packs the companion
Output or Down projection at that search stage. Leaving that projection in
floating point can select a worse candidate for quantized execution. The
floating block remains the reconstruction reference; reports identify the
quantized companion roles and temporary weights are restored on errors.
For grouped-query attention, V/O scaling shares one channel scale among every
query head using the same KV head. Calibration statistics are averaged across
those repeated channels. Each of the unchanged grid candidates quantizes Q, K,
the compensated V and the scaled O, and scores the complete attention block.
Reports record the head mapping and objective. The independent
[GQA fixture](../../tests/fixtures/awq-gqa-output-scales/README.md) checks all
forty losses and floating equivalence on synthetic inputs; real-model quality
gates remain separate.
Down scale search evaluates the complete quantized SwiGLU block. Folding a
Down input scale changes the Up projection before its final quantization;
the search therefore quantizes Gate and each compensated Up candidate alongside
the scaled Down candidate. The floating FFN remains the reference. The provider's
`search_scales_with_quantized_weights` callback exposes those stored-grid
candidates and their channel scales; the existing effective-matrix callback
continues to support linear or externally supplied objectives.
The converter folds the winning scales into adjacent projections and
normalizations, with compensation that preserves the mathematical function
before quantization. The clipping search evaluates ten shrink factors
from 1.00 to 0.55 against token-output error for each input group and
output channel. The Gram matrix retains the within-group correlations.
The converter checks the complete projection and then the fully quantized
attention or SwiGLU block on the same calibration inputs before accepting
clipping. Improving each linear projection can still worsen the combined
nonlinear block. Reports retain both losses and both acceptance decisions;
a rejected block keeps its original transformed floating weights.

The signed QIF profile freezes each positive group scale to F16 before
rounding, with a nearest-even signed code grid. A group can span multiple
32-value Q4_0 or Q8_0 storage blocks. This profile uses the search and
compensation described by [AWQ](https://arxiv.org/abs/2306.00978) and the
pinned [scaling code](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_scale.py)
and [clipping code](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_clip.py).
The native profile uses symmetric signed F16 grids and supports both
four-bit and eight-bit output.

The optional `with_group_scale_refinement(true)` provider mode (converter
`awq --refine-group-scales`) retains the original max-absolute grid as a
candidate and fits signed group scales on the stored F16 grid. Four fixed
seeds and at most four least-squares updates use constant extra workspace;
the selected grid must lower reconstruction SSE. Both scale search and
clipping use this same production quantizer, including negative scales
permitted by Q4_0/Q8_0 storage. The default profile remains available.
The [refined Torch vectors](../../tests/golden/awq-signed-f16-refined-profile.json)
independently cover the complete 40-point search, clipping and codes for
both bit widths and both group sizes. Qwen3 uses the explicit refined mode;
its whole-model holdouts and artifact/resource gates remain separate.

Four [Torch vectors](../../tests/golden/awq-signed-profile.json) cover both
bit widths and two group sizes, including a final partial group. The
[independent reference](../../tests/conformance/awq_reference.py) directly
computes the token outputs for each candidate. Tests check ratio, channel
scales, clipping bounds, losses and encoded codes/scales. The whole-model
acceptance case uses SmolLM2 and compares the published SINGLE and PACKAGE
weights and outputs.

The [Down compensation fixture](../../tests/fixtures/awq-down-scale-context/README.md)
and [Torch check](../../tests/conformance/awq_down_scale_reference.py) cover all
forty candidate losses on independent synthetic inputs. The actual CPU FFN
regressions check the linear proxy's worse selection, the complete-block
selection and restoration after evaluation/budget errors. Real checkpoint
holdouts remain a separate acceptance gate.
