//! Direct F16 KV decode. Eight keys are converted before the register
//! transpose. Both query heads share every converted value vector.
use super::{x86::transpose_registers, D, KV};
use std::arch::x86_64::*;

#[target_feature(enable = "avx2,f16c")]
pub(super) fn dots(q: &[f32], keys: &[half::f16], offset: usize) -> [__m256; 2] {
    let keys = keys.as_chunks::<KV>().0;
    let mut sums = [_mm256_set1_ps(-0.0); 2];
    for d in (0..D).step_by(8) {
        let rows = std::array::from_fn(|i| {
            let row = &keys[i][offset + d..][..8];
            // SAFETY: eight half values fill exactly one unaligned load.
            unsafe { _mm256_cvtph_ps(_mm_loadu_si128(row.as_ptr().cast())) }
        });
        for (j, col) in transpose_registers(rows).into_iter().enumerate() {
            for h in 0..2 {
                let x = _mm256_set1_ps(q[h * D + d + j]);
                sums[h] = _mm256_add_ps(sums[h], _mm256_mul_ps(col, x));
            }
        }
    }
    sums
}

// Keep eight accumulators per query. AVX2 processes each half of the
// head separately, while AVX-512 handles the entire head in one pass.
macro_rules! values {
    ($name:ident, $isa:literal, $lanes:literal, $zero:ident, $set:ident,
     $load:ident, $convert:ident, $add:ident, $mul:ident, $store:ident) => {
        #[target_feature(enable = $isa)]
        pub(super) fn $name(
            v: &[half::f16],
            offset: usize,
            scores: [&mut [f32]; 2],
            out: &mut [f32],
        ) {
            const WIDTH: usize = 8 * $lanes;
            for base in (0..D).step_by(WIDTH) {
                let mut sums = [[$zero(); 8]; 2];
                for (i, src) in v.chunks_exact(KV).enumerate() {
                    let weights = [$set(scores[0][i]), $set(scores[1][i])];
                    let head = &src[offset + base..][..WIDTH];
                    for (j, row) in head.chunks_exact($lanes).enumerate() {
                        // SAFETY: exactly one full vector of half values.
                        let x = unsafe { $convert($load(row.as_ptr().cast())) };
                        for h in 0..2 {
                            sums[h][j] = $add(sums[h][j], $mul(weights[h], x));
                        }
                    }
                }
                for (dst, row) in out.chunks_exact_mut(D).zip(sums) {
                    for (col, x) in dst[base..].chunks_exact_mut($lanes).zip(row) {
                        // SAFETY: each output chunk contains a full vector.
                        unsafe { $store(col.as_mut_ptr(), x) };
                    }
                }
            }
        }
    };
}
values!(
    values256,
    "avx2,f16c",
    8,
    _mm256_setzero_ps,
    _mm256_set1_ps,
    _mm_loadu_si128,
    _mm256_cvtph_ps,
    _mm256_add_ps,
    _mm256_mul_ps,
    _mm256_storeu_ps
);
values!(
    values512,
    "avx512f",
    16,
    _mm512_setzero_ps,
    _mm512_set1_ps,
    _mm256_loadu_si256,
    _mm512_cvtph_ps,
    _mm512_add_ps,
    _mm512_mul_ps,
    _mm512_storeu_ps
);
