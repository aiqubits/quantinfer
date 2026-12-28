//! AVX2 Q4_K/Q5_K multi-row prefill. Each lane of an i32 accumulator
//! represents one input row. Keep byte-pair partial sums in signed words
//! only while their worst case fits without wrapping.
use super::{scale_and_min, Packed, Q4KBlock, Q5KBlock};
use std::arch::x86_64::*;

// Interleave one pair of bytes from each half. All eight lanes
// can then be broadcast directly against the packed activation words.
#[inline]
#[target_feature(enable = "avx2")]
fn interleave(plane: &[u8; 32]) -> __m256i {
    // SAFETY: the input contains two complete, possibly unaligned halves.
    let lo = unsafe { _mm_loadu_si128(plane.as_ptr().cast()) };
    let hi = unsafe { _mm_loadu_si128(plane.as_ptr().add(16).cast()) };
    _mm256_inserti128_si256::<1>(
        _mm256_castsi128_si256(_mm_unpacklo_epi16(lo, hi)),
        _mm_unpackhi_epi16(lo, hi),
    )
}

#[inline]
#[target_feature(enable = "avx2")]
fn affine(
    a: [&Packed; 2],
    s: &[u8; 12],
    low: &[u8; 128],
    high: Option<&[u8; 32]>,
    scale: f32,
    minimum: f32,
) -> [__m256; 4] {
    let mut sum = [_mm256_setzero_si256(); 4];
    let mut mins = sum;
    let upper = high.map(|h| interleave(h));
    for g in 0..8 {
        let packed = interleave(&low.as_chunks::<32>().0[g / 2]);
        let nibble = if g % 2 == 0 {
            packed
        } else {
            _mm256_srli_epi16::<4>(packed)
        };
        let mut codes = _mm256_and_si256(nibble, _mm256_set1_epi8(15));
        if let Some(hi) = upper {
            let plane = _mm256_srl_epi16(hi, _mm_cvtsi32_si128(g as i32));
            codes = _mm256_or_si256(
                codes,
                _mm256_slli_epi16::<4>(_mm256_and_si256(plane, _mm256_set1_epi8(1))),
            );
        }

        let (sc, m) = scale_and_min(s, g);
        let mut sums = [_mm256_setzero_si256(); 4];
        let scales: [_; 4] = std::array::from_fn(|r| {
            // SAFETY: each 64-byte row holds 16 pairs of local factors.
            let factors =
                unsafe { _mm256_load_si256(a[r / 2].sums[8 + g].as_ptr().add(r % 2 * 8).cast()) };
            _mm256_mullo_epi16(factors, _mm256_set1_epi16(sc.into()))
        });
        let mut d = [_mm256_setzero_si256(); 4];
        for j in 0..8 {
            let w = _mm256_permutevar8x32_epi32(codes, _mm256_set1_epi32(j as i32));
            for r in 0..4 {
                // SAFETY: each 64-byte aligned word row is two full AVX2 vectors.
                let v = unsafe {
                    _mm256_load_si256(a[r / 2].bytes[g * 8 + j].as_ptr().add(r % 2 * 8).cast())
                };
                sums[r] = _mm256_add_epi16(sums[r], _mm256_maddubs_epi16(w, v));
                // Q4: 8 * 2 * 15 * 127 = 30480. Q5 needs two halves
                // of 4 * 2 * 31 * 127 = 31496. Widen before adding them.
                if j == 3 && high.is_some() {
                    d[r] = _mm256_madd_epi16(sums[r], scales[r]);
                    sums[r] = _mm256_setzero_si256();
                }
            }
        }
        for r in 0..4 {
            let dots = _mm256_add_epi32(d[r], _mm256_madd_epi16(sums[r], scales[r]));
            // SAFETY: each row holds sixteen pairs of signed sums.
            let pair =
                unsafe { _mm256_load_si256(a[r / 2].sums[g].as_ptr().add(r % 2 * 8).cast()) };
            mins[r] = _mm256_add_epi32(
                mins[r],
                _mm256_madd_epi16(pair, _mm256_set1_epi16(m.into())),
            );
            sum[r] = _mm256_add_epi32(sum[r], dots);
        }
    }
    std::array::from_fn(|r| {
        // SAFETY: each scale row contains two aligned groups of eight floats.
        let row = unsafe { _mm256_load_ps(a[r / 2].scales.as_ptr().add(r % 2 * 8)) };
        _mm256_mul_ps(
            row,
            _mm256_sub_ps(
                _mm256_mul_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(sum[r])),
                _mm256_mul_ps(_mm256_set1_ps(minimum), _mm256_cvtepi32_ps(mins[r])),
            ),
        )
    })
}
macro_rules! product {
    ($name:ident,$weight:ty,$b:ident,$high:expr) => {
        #[target_feature(enable = "avx2")]
        pub(super) fn $name(x: &[Vec<Packed>; 2], weights: &[$weight]) -> [f32; 32] {
            let mut acc = [_mm256_setzero_ps(); 4];
            for (k, $b) in weights.iter().enumerate() {
                let v = affine(
                    [&x[0][k], &x[1][k]],
                    &$b.scales,
                    &$b.values,
                    $high,
                    $b.scale,
                    $b.min_scale,
                );
                for i in 0..4 {
                    acc[i] = _mm256_add_ps(acc[i], v[i]);
                }
            }
            // SAFETY: four consecutive AVX2 registers contain exactly 32 f32 lanes.
            unsafe { std::mem::transmute::<[__m256; 4], [f32; 32]>(acc) }
        }
    };
}
product!(q4, Q4KBlock, b, None);
product!(q5, Q5KBlock, b, Some(&b.high_bits));

#[target_feature(enable = "avx2")]
pub(super) fn q6(x: &[Vec<Packed>; 2], weights: &[super::Q6KBlock]) -> [f32; 32] {
    let mut acc = [_mm256_setzero_ps(); 4];
    for (k, b) in weights.iter().enumerate() {
        let a = [&x[0][k], &x[1][k]];
        let mut dots = [_mm256_setzero_si256(); 4];
        for i in 0..8 {
            let codes = super::super::x86::q6_codes(b, i);
            for half in 0..2 {
                let g = i * 2 + half;
                let mut partial = [_mm256_setzero_si256(); 4];
                for j in 0..4 {
                    let word = _mm256_permutevar8x32_epi32(
                        codes,
                        _mm256_set1_epi32((half * 4 + j) as i32),
                    );
                    for r in 0..4 {
                        // SAFETY: one aligned row contains two complete AVX2 vectors.
                        let input = unsafe {
                            _mm256_load_si256(
                                a[r / 2].bytes[4 * g + j].as_ptr().add(r % 2 * 8).cast(),
                            )
                        };
                        // The saturating two-input product fits (2*63*127).
                        // Keep the four sums in the ring modulo 2^16 until
                        // the precomputed unsigned-code offset is removed.
                        partial[r] =
                            _mm256_add_epi16(partial[r], _mm256_maddubs_epi16(word, input));
                    }
                }
                let scale = _mm256_set1_epi16(i16::from(b.scales[g]));
                for r in 0..4 {
                    // SAFETY: eight pairs of signed offsets per aligned vector.
                    let bias = unsafe {
                        _mm256_load_si256(a[r / 2].sums[g].as_ptr().add(r % 2 * 8).cast())
                    };
                    // Eight corrected products per lane, at most 8*32*127
                    // in magnitude. Widen when applying the signed scale.
                    let value = _mm256_sub_epi16(partial[r], bias);
                    dots[r] = _mm256_add_epi32(dots[r], _mm256_madd_epi16(value, scale));
                }
            }
        }
        for r in 0..4 {
            // SAFETY: each scale row contains two aligned groups of eight floats.
            let row = unsafe { _mm256_load_ps(a[r / 2].scales.as_ptr().add(r % 2 * 8)) };
            let v = _mm256_mul_ps(
                _mm256_mul_ps(row, _mm256_set1_ps(b.scale)),
                _mm256_cvtepi32_ps(dots[r]),
            );
            acc[r] = _mm256_add_ps(acc[r], v);
        }
    }
    // SAFETY: the four consecutive vectors hold exactly 32 ordered f32 values.
    unsafe { std::mem::transmute::<[__m256; 4], [f32; 32]>(acc) }
}
