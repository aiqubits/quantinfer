# QuantInfer development workflow

For future iterations, work directly on `main`. Sync with `origin/main` using a
fast-forward, preserve existing edits, run the relevant tests, and push the
requested changes directly to `main`. Do not create a development branch or
open a pull request unless the user explicitly changes this workflow.

Check GitHub Actions on the exact pushed commit without waiting for CI to
finish. Keep iterating on `main`, report pending or skipped checks separately
and fix observed regressions with follow-up commits. Never force-push to
`main`.

For Qwen3 changes, use the existing manual workflows on `main` for relevant
checks that would otherwise run on pull requests. Select the workload matrix,
service tests, F16 KV checks, memory audit or public task quality tests
according to the change. Keep their existing triggers unless asked to change
them.
