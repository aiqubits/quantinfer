#!/usr/bin/env bash
# Run on the benchmark host as well as the general Linux SIMD runner.
set -euo pipefail
libc=$(getconf GNU_LIBC_VERSION 2>/dev/null || echo unknown)
echo "Checking AVX-512 ordered expf with $libc"
if ! grep -qw avx512f /proc/cpuinfo || [[ ! "$libc" =~ ^glibc\ 2\.(3[1-9]|4[0-4])$ ]]; then
    echo "::notice::Ordered expf scan skipped on this CPU or libc"
    echo "AVX-512 ordered expf scan skipped ($libc). This host uses the scalar fallback." >> "${GITHUB_STEP_SUMMARY:-/dev/null}"
    exit 0
fi
test_name=ordered_exp::tests::scan_ordered_exp_inputs
log=$(mktemp)
trap 'rm -f "$log"' EXIT
cargo test --release --locked -p quantinfer-backend-cpu-simd --lib "$test_name" \
    -- --exact --ignored | tee "$log"
grep -Fx "test $test_name ... ok" "$log"
echo "AVX-512 ordered expf scan passed against $libc." >> "${GITHUB_STEP_SUMMARY:-/dev/null}"
