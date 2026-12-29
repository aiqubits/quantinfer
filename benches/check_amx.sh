#!/usr/bin/env bash
# Run on Linux x86-64. CI accepts safe fallback. Native measurements must
# verify every path on this runner, before building the comparison tools.
set -euo pipefail
mode=${1:-allow-fallback}
[[ $mode == allow-fallback || $mode == require-native ]] || exit 2
[[ $# -le 1 || ( $# -eq 2 && $mode == require-native ) ]] || exit 2
logs=$(mktemp -d)
trap 'rm -rf "$logs"' EXIT
cargo test --release --locked -p quantinfer-backend-cpu-simd --features amx --lib amx::tests:: \
    -- --show-output | tee "$logs/tile"
cargo test --release --locked -p quantinfer-backend-cpu --features amx --lib dynamic_q8 \
    -- --show-output --test-threads=1 | tee "$logs/projection"

tile=$(grep -Fx -e 'verified native AMX-INT8' -e 'AMX unavailable, verified tile layout and safe decline' "$logs/tile")
projection=$(grep -E '^AMX projection (threads=[12] single_panels=[02] pool_panels=[02]|skipped because VNNI is unavailable)$' "$logs/projection")
groups='skipped because VNNI is unavailable'
if [[ "$projection" == 'AMX projection threads='* ]]; then
    groups=$(grep -E '^AMX group threads=[12] (panels=0 vnni_calls=3|panels=6 vnni_calls=0)$' "$logs/projection")
    test "$(wc -l <<< "$groups")" -eq 2
fi
qkv=$(grep '^AMX QKV threads=' "$logs/projection" || true)
{
    echo '### Linux x86-64 AMX execution'
    printf '%s\n\n' "$tile" "$projection" "$groups" "${qkv:-No native QKV measurements}"
} >> "${GITHUB_STEP_SUMMARY:-/dev/stdout}"

report_args=(--current-host)
if [[ $mode == require-native ]]; then
    if [[ "$tile" != 'verified native AMX-INT8' ||
          "$projection" != 'AMX projection threads=2 single_panels=2 pool_panels=2' ]]; then
        echo 'Native AMX tile or two-thread projection unavailable. No CPU pair measured.' >&2
        exit 1
    fi
    for threads in 1 2; do
        grep -Fxq "AMX group threads=$threads panels=6 vnni_calls=0" "$logs/projection"
    done
    report_args+=(--require-native)
    if [[ $# -eq 2 ]]; then report_args+=(--archive "$2"); fi
fi
cat "$logs/tile" "$logs/projection" > "$logs/combined"
python3 benches/amx_report.py "$logs/combined" "${report_args[@]}" > "$logs/timings"
cat "$logs/timings"
if [[ -n ${GITHUB_STEP_SUMMARY:-} ]]; then cat "$logs/timings" >> "$GITHUB_STEP_SUMMARY"; fi
