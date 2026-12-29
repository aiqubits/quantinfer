//! Ordered softmax probabilities. Only the fully visible prefix is eligible.
//!
//! For normal binary32 operands whose quotient is normal, scale the exact
//! quotient into [1, 2). It is A/B with integer B < 2^24 (the denominator
//! significand). A binary32 rounding midpoint here is odd/2^24. It cannot
//! equal A/B, and their distance is at least 1/(B * 2^24) > 2^-48.
//! One binary64 reciprocal and one binary64 product, each rounded to
//! nearest, have combined absolute error below 2^-50 in this interval.
//! Rounding that product to binary32 thus gives the same bits as division.
//!
//! The same argument does not cover subnormal results. Require every
//! numerator to be at least MIN_POSITIVE * total, an exact power-of-two
//! scaling for totals >= 1. A nonfinite visible score poisons its total.
//! The minimum starts at one, so an infinite total also fails the check.
//! Keep hardware division for the causal tail, including masked NaNs.

use std::arch::x86_64::*;

#[inline]
pub(super) fn in_range(len: usize) -> bool {
    (64..=8192).contains(&len)
}

#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn narrow(scores: &mut [[f32; 8]], common: usize, totals: __m256, minimum: __m256) {
    let mut done = 0;
    if in_range(scores.len()) && crate::fp_env::default_mode() {
        let floor = _mm256_mul_ps(totals, _mm256_set1_ps(f32::MIN_POSITIVE));
        let valid = _mm256_cmp_ps::<_CMP_GE_OQ>(totals, _mm256_set1_ps(1.));
        let normal = _mm256_cmp_ps::<_CMP_GE_OQ>(minimum, floor);
        if _mm256_movemask_ps(_mm256_and_ps(valid, normal)) == 0xff {
            let one = _mm256_set1_pd(1.);
            let lo = _mm256_div_pd(one, _mm256_cvtps_pd(_mm256_castps256_ps128(totals)));
            let hi = _mm256_div_pd(one, _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(totals)));
            for row in &mut scores[..common] {
                // SAFETY: each row holds two complete groups of four floats.
                unsafe {
                    let a = row.as_mut_ptr();
                    let b = a.add(4);
                    let x = _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(a)), lo);
                    let y = _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(b)), hi);
                    _mm_storeu_ps(a, _mm256_cvtpd_ps(x));
                    _mm_storeu_ps(b, _mm256_cvtpd_ps(y));
                }
            }
            done = common;
        }
    }
    for row in &mut scores[done..] {
        // SAFETY: one complete eight-float row.
        unsafe {
            let x = row.as_mut_ptr();
            _mm256_storeu_ps(x, _mm256_div_ps(_mm256_loadu_ps(x), totals));
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
pub(super) fn wide(scores: &mut [[f32; 16]], common: usize, totals: __m512, minimum: __m512) {
    let mut done = 0;
    if in_range(scores.len()) && crate::fp_env::default_mode() {
        let floor = _mm512_mul_ps(totals, _mm512_set1_ps(f32::MIN_POSITIVE));
        let valid = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(totals, _mm512_set1_ps(1.));
        let normal = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(minimum, floor);
        if valid & normal == u16::MAX {
            let one = _mm512_set1_pd(1.);
            let lo = _mm512_div_pd(one, _mm512_cvtps_pd(_mm512_castps512_ps256(totals)));
            // Extract via the 64-bit view to require only AVX-512F.
            let upper = _mm512_extractf64x4_pd::<1>(_mm512_castps_pd(totals));
            let hi = _mm512_div_pd(one, _mm512_cvtps_pd(_mm256_castpd_ps(upper)));
            for row in &mut scores[..common] {
                // SAFETY: each row holds two complete groups of eight floats.
                unsafe {
                    let a = row.as_mut_ptr();
                    let b = a.add(8);
                    let x = _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(a)), lo);
                    let y = _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(b)), hi);
                    _mm256_storeu_ps(a, _mm512_cvtpd_ps(x));
                    _mm256_storeu_ps(b, _mm512_cvtpd_ps(y));
                }
            }
            done = common;
        }
    }
    for row in &mut scores[done..] {
        // SAFETY: one complete sixteen-float row.
        unsafe {
            let x = row.as_mut_ptr();
            _mm512_storeu_ps(x, _mm512_div_ps(_mm512_loadu_ps(x), totals));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check<const N: usize>(divide: impl Fn(&mut [[f32; N]], [f32; N], [f32; N])) {
        let mut state = 7_u32;
        let mut random = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state
        };
        for len in [63, 64, 65, 257, 2048, 8192, 8193] {
            let mut x = vec![[0.; N]; len];
            for _ in 0..8 {
                let d: [f32; N] =
                    std::array::from_fn(|_| f32::from_bits(1f32.to_bits() + random() % (12 << 23)));
                let floor = d.map(|v| v * f32::MIN_POSITIVE);
                for row in &mut x {
                    for v in row {
                        *v = f32::from_bits(1f32.to_bits() - random() % (110 << 23));
                    }
                }
                x[0] = floor;
                x[1] = floor.map(f32::next_up);
                x[2] = [1.; N];
                let original = x.clone();
                divide(&mut x, d, floor);
                for (row, input) in x.iter().zip(original) {
                    for i in 0..N {
                        assert_eq!(row[i].to_bits(), (input[i] / d[i]).to_bits());
                    }
                }
            }
        }

        // 147 / 98 is exactly halfway between the first two positive
        // subnormals in units of 2^-149. A rounded f64 reciprocal followed
        // by multiplication would return the lower, odd significand.
        for lane in 0..N {
            let mut x = [[1.; N]; 128];
            x[0][lane] = f32::from_bits(147);
            let minimum = x[0];
            divide(&mut x, [98.; N], minimum);
            assert_eq!(x[0][lane].to_bits(), 2);
        }
    }

    #[test]
    fn reciprocal_paths_match_division_and_protect_subnormal_ties() {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was detected and both arrays contain eight floats.
            check::<8>(|rows, d, min| unsafe {
                narrow(
                    rows,
                    rows.len() - 3,
                    _mm256_loadu_ps(d.as_ptr()),
                    _mm256_loadu_ps(min.as_ptr()),
                );
            });
        }
        if std::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F was detected and both arrays contain sixteen floats.
            check::<16>(|rows, d, min| unsafe {
                wide(
                    rows,
                    rows.len() - 7,
                    _mm512_loadu_ps(d.as_ptr()),
                    _mm512_loadu_ps(min.as_ptr()),
                );
            });
        }
    }
}
