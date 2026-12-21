# Qwen3-0.6B/x86 software MVP evidence inventory

`manifest.json` binds nine required review categories and three separately
reported observations. The JSON review files retain their original bytes.
Their digests are inventory integrity checks, not proof of remote authenticity
or a new independent numerical audit. Original API artifact IDs/digests,
checkout identities and detailed scope remain in each review. Historical local
paths and next-step notes in those frozen reviews are provenance, not current
instructions or claims that temporary files are distributed here.

The model acceptance baseline is main
`ff0ea010c23348befcdd34a067d777e8f2cdac95`, after Q8 PR #58 and CI PR #59.
The accepted Q8 producer is `a26b88c19a8275e9d2c1d0ada0c0546de3ca4074`
(actual PR checkout `6c75a96a8ec0dfd1b28e5f5bdffbdea8d85165f1`).
The 483 tracked execution, model, numerical-test and original benchmark/model
workflow files listed in `execution-source.json` are identical between those
two sources. The source diff was checked before recording their digests.
Fast CI orchestration, xtask, this inventory tool and documentation are outside
that model-source binding; their own changed-source checks remain mandatory.

The required categories cover baseline software CI, actual main model smoke,
three K numerical variants, seven public-quality variants, three calibrated
algorithms, bounded memory/service and the original F32-weight/F16-KV test.
Main smoke is 18 native combinations/256-token independent long input, not
36/2K full acceptance. K numerical coverage is 12/8/12 actual rows, with each
shard's real ISA set. F16 KV results do not certify Q8+F16 quality. Other earlier
full conformance reports retain their producer identities; they are not
relabelled as new main execution.

The 2026-12-21 user decision defers performance optimization until an actual
controlled x86 environment is available. The unmerged attention PR #60 and its
failed original matrix remain separately recorded; the 1.2814 spread is not
turned into a pass. Existing SmolLM2 GPTQ failure remains outside this Qwen-only
acceptance, and its whole Model Conformance workflow remains failed. Actual
main smoke skipped the CPU configuration matrix/heap steps; separate evidence
does not change those skipped outcomes.

Run the [offline checker](../../../../scripts/README.md) from a Git checkout.
The output describes evidence completeness and reviewed outcomes, not a
universal hardware/model guarantee or formal release approval. New inference
changes require new scoped acceptance; changes only to delivery tooling and
docs still require their actual PR and merged-main software CI.
