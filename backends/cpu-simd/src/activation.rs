//! Symmetric dynamic activations for GGML projections. The 32- and
//! 256-value formats share rounding, but each has one scale per block.

pub(crate) fn quantize<const N: usize>(row: &[f32; N]) -> Option<([i8; N], f32)> {
    const { assert!(N == 32 || N == 256) };
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is available. Both supported lengths consist of whole tiles.
        return unsafe { avx2(row) };
    }
    scalar(row)
}

fn scalar<const N: usize>(row: &[f32; N]) -> Option<([i8; N], f32)> {
    if !row.iter().all(|x| x.is_finite()) {
        return None;
    }
    let peak = row.iter().map(|x| x.abs()).fold(0., f32::max);
    let scale = peak / 127.;
    if peak != 0. && scale == 0. {
        return None;
    }
    let bytes = if peak == 0. {
        [0; N]
    } else {
        row.map(|x| (x / scale).round().clamp(-127., 127.) as i8)
    };
    Some((bytes, scale))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn avx2<const N: usize>(row: &[f32; N]) -> Option<([i8; N], f32)> {
    use std::arch::x86_64::*;
    let mut maximum = _mm256_setzero_ps();
    let mut invalid = maximum;
    for chunk in row.as_chunks::<8>().0 {
        // SAFETY: chunk holds exactly one vector.
        let x = unsafe { _mm256_loadu_ps(chunk.as_ptr()) };
        let v = _mm256_andnot_ps(_mm256_set1_ps(-0.), x);
        let bad = _mm256_cmp_ps::<_CMP_NLE_UQ>(v, _mm256_set1_ps(f32::MAX));
        invalid = _mm256_or_ps(invalid, bad);
        maximum = _mm256_max_ps(maximum, v);
    }
    if _mm256_movemask_ps(invalid) != 0 {
        return None;
    }
    let halves = _mm_max_ps(
        _mm256_castps256_ps128(maximum),
        _mm256_extractf128_ps::<1>(maximum),
    );
    let pair = _mm_max_ps(halves, _mm_movehl_ps(halves, halves));
    let peak = _mm_cvtss_f32(_mm_max_ss(pair, _mm_shuffle_ps::<0x55>(pair, pair)));
    let scale = peak / 127.;

    let mut output = [0i8; N];
    if scale == 0. {
        return (peak == 0.).then_some((output, scale));
    }
    for (src, bytes) in row
        .as_chunks::<32>()
        .0
        .iter()
        .zip(output.as_chunks_mut::<32>().0)
    {
        let [a, b, c, d] = std::array::from_fn(|i| {
            // SAFETY: four complete, potentially unaligned eight-float ranges.
            let input = unsafe { _mm256_loadu_ps(src.as_ptr().add(i * 8)) };
            let abs = _mm256_andnot_ps(_mm256_set1_ps(-0.), input);
            let x = _mm256_div_ps(abs, _mm256_set1_ps(scale));
            // Round ties away from zero, matching f32::round. Adding 0.5
            // before truncation would misround the float just below 0.5.
            let whole = _mm256_cvttps_epi32(x);
            let frac = _mm256_sub_ps(x, _mm256_cvtepi32_ps(whole));
            let carry = _mm256_cmp_ps::<_CMP_GE_OQ>(frac, _mm256_set1_ps(0.5));
            let code = _mm256_sub_epi32(whole, _mm256_castps_si256(carry));
            _mm256_sign_epi32(
                _mm256_min_epi32(code, _mm256_set1_epi32(127)),
                _mm256_castps_si256(input),
            )
        });
        // Packs are lane-local. Restore consecutive groups of four bytes.
        let packed = _mm256_packs_epi16(_mm256_packs_epi32(a, b), _mm256_packs_epi32(c, d));
        let packed = _mm256_permutevar8x32_epi32(packed, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        // SAFETY: exactly 32 initialized bytes fit the destination.
        unsafe { _mm256_storeu_si256(bytes.as_mut_ptr().cast(), packed) };
    }
    Some((output, scale))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn activation_bytes_preserve_rounding_order_and_validation() {
        fn check<const N: usize>(row: [f32; N]) {
            let expected = scalar(&row);
            let actual = quantize(&row);
            assert_eq!(actual.is_some(), expected.is_some());
            if let (Some((a, x)), Some((b, y))) = (actual, expected) {
                assert_eq!(a, b);
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
        for i in 0..32 {
            for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, -127.] {
                let mut row = [-0.; 32];
                row[i] = value;
                check(row);
            }
        }
        for i in 0..127 {
            let half = i as f32 + 0.5;
            let mut row = [
                half.next_down(),
                half,
                half.next_up(),
                -half.next_down(),
                -half,
                -half.next_up(),
                0.,
                -0.,
            ]
            .repeat(4);
            row[31] = 127.;
            check::<32>(row.try_into().unwrap());
        }
        let mut seed = 12345u32;
        for gain in [
            0.,
            f32::from_bits(1),
            f32::from_bits(80),
            f32::MIN_POSITIVE,
            1.,
            1e18,
            f32::MAX,
        ] {
            for _ in 0..256 {
                let data: [f32; 256] = std::array::from_fn(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    seed as i32 as f32 / 2147483648. * gain
                });
                check(data);
                check::<32>(data[..32].try_into().unwrap());
            }
        }
    }
}
