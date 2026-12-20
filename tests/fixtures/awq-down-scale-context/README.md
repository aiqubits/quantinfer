# Down-scale compensation counterexample

This fixture contains synthetic F32 matrices with shapes `[16,64]`, `[64,128]`,
`[64,128]`, `[128,64]`: inputs, gate, up and down. It uses no checkpoint,
calibration prompt or holdout. Its SHA-256 is
`d9e6f93f53d108664b2beaaffca432769225e4aa15cc6094d4f1e1b7f646f126`.

The native profile is fixed at four bits, group 32, forty scale ratios and the
existing signed F16 group-scale refinement. The ordinary linear Down objective
selects ratio 0.225. Folding that transform divides Up output channels, whose
subsequent quantization also changes. Independent Torch reconstruction measures
full FFN MSE 0.07182285 for the linear selection versus 0.06639796 without Down
scaling. The latter is also the best full-FFN choice among the same forty ratios.

The matrices were generated with CPython `random.Random(3)`. The bounded search
covered seeds 0..31 and stopped at the first example where the linear selection
worsened both the unscaled and best complete FFN errors by at least 5%. Frozen
F32 bytes avoid relying on a random generator or BLAS-specific regeneration.
The earlier frozen Gate/Up fixture was checked first: its linear and complete
Down selections agreed, so it was not a counterexample to this separate issue.

Run `python tests/conformance/awq_down_scale_reference.py` in the existing Torch
reference environment to recheck all forty losses. The Rust test
`down_scale_linear_proxy_can_worsen_quantized_ffn` loads the same bytes, uses
the provider's linear search and the actual quantized CPU FFN, and compares the
two measured losses with this independent reference. Its assertions must execute
before this fixture supports a claim about Rust runtime behavior. This fixture
does not establish a real-model quality result or change the holdout gates.

`down_scale_search_scores_quantized_compensation_and_restores_weights` checks
the complete FFN objective against all forty frozen losses, selects ratio zero,
and checks restoration after evaluation and workspace rejection. CI lists both
registered test names and requires two passing, nonignored tests in the
AWQ-only configuration before the broader feature checks.
