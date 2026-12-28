#!/usr/bin/env bash
# Run on the benchmark host as well as the general Linux SIMD runner.
set -euo pipefail
libc=$(getconf GNU_LIBC_VERSION 2>/dev/null || echo unknown)
echo "Checking ordered expf with $libc"
summary=${GITHUB_STEP_SUMMARY:-/dev/null}
log=$(mktemp)
trap 'rm -f "$log"' EXIT

check_exp_path() {
    local isa=$1 test_name=ordered_exp::tests::$2 flag
    shift 2
    for flag in "$@"; do
        if ! grep -qw "$flag" /proc/cpuinfo || [[ ! "$libc" =~ ^glibc\ 2\.(3[1-9]|4[0-4])$ ]]; then
            echo "::notice::Ordered expf scan skipped for $isa on this CPU or libc"
            echo "$isa ordered expf scan skipped ($libc)." >> "$summary"
            return
        fi
    done
    cargo test --release --locked -p quantinfer-backend-cpu-simd --lib "$test_name" \
        -- --exact --ignored | tee "$log"
    grep -Fx "test $test_name ... ok" "$log"
    echo "$isa ordered expf scan passed against $libc." >> "$summary"
}

check_exp_path AVX2 scan_avx2_exp_inputs avx2 fma
check_exp_path AVX-512 scan_ordered_exp_inputs avx512f
