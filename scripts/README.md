# Scripts

CI, model download, and benchmark orchestration scripts.

## Software acceptance evidence inventory

```sh
pinned=ff0ea010c23348befcdd34a067d777e8f2cdac95
git fetch --no-tags --depth=1 origin "$pinned"
git worktree add --detach /tmp/qi-historical "$pinned"
python3 scripts/acceptance_summary.py \
  --repository /tmp/qi-historical --candidate "$PWD" \
  --manifest docs/architecture/evidence/qwen3-software-mvp-2026-12/manifest.json \
  --output /tmp/qwen3-software-evidence-summary.json
python3 -m unittest discover -s scripts -p 'test_*.py'
```

This offline command checks the pinned Qwen3-0.6B/x86 inventory, report digests,
source identities, required coverage and reviewed outcomes. It compares the
tracked execution/model/test/protocol files with a source digest snapshot; it
needs a Git checkout, not the producer's complete Git history. See the
[inventory boundaries](../docs/architecture/evidence/qwen3-software-mvp-2026-12/README.md).

Exit 0 means the inventory is valid and all nine required, already reviewed
software evidence categories passed. Exit 1 retains a required reviewed
failure. Exit 2 means evidence/source/coverage could not be verified; the output
then says `not_verified`, replacing any old positive output. Output must be
outside the evidence directory to avoid overwriting inputs.

The command does not download or execute a model, redo the independent audits,
authenticate remote artifacts, or establish that current delivery CI passed.
Those CI results still require the exact PR/main checkout and original reports.
Deferred attention performance remains `failed`, the out-of-scope GPTQ result
remains `failed`, and the main push CPU matrix remains `not_executed`.
`all_recorded_checks_passed` is therefore false even for a valid inventory.

The historical worktree must match every bound path and digest. The candidate
section records changed paths, commit and required reruns. Its model acceptance
remains `not_verified` until new reports are reviewed at that commit. Keep
historical and candidate inventories separate.
