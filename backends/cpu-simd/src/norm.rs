//! Ordered RMS normalization for token rows and split-half RoPE for heads.
//! One lane per row or head keeps the scalar channel reduction unchanged.

/// Returns false without writing if the shape or ISA is unsupported.
pub fn rms_norm_rope(
    input: &mut [f32],
    heads: usize,
    weight: &[f32],
    epsilon: f32,
    cos: &[f32],
    sin: &[f32],
) -> bool {
    rms_norm_rope_for_isa(
        crate::SimdIsa::Avx2,
        input,
        heads,
        weight,
        epsilon,
        cos,
        sin,
    )
}

/// Like [`rms_norm_rope`], with an explicit upper bound on the SIMD ISA.
/// The AVX-512 path keeps the ordered eight-lane reductions and widens
/// the channel-wise rotation only.
pub fn rms_norm_rope_for_isa(
    isa: crate::SimdIsa,
    input: &mut [f32],
    heads: usize,
    weight: &[f32],
    epsilon: f32,
    cos: &[f32],
    sin: &[f32],
) -> bool {
    let width = weight.len();
    let Some(stride) = heads.checked_mul(width) else {
        return false;
    };
    if heads == 0
        || !heads.is_multiple_of(8)
        || !matches!(width, 64 | 128 | 256)
        || !input.len().is_multiple_of(stride)
        || cos.len() != sin.len()
        || (cos.len() != width / 2 && cos.len() != input.len() / stride * (width / 2))
    {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    if isa != crate::SimdIsa::Neon && std::arch::is_x86_feature_detected!("avx2") {
        // Wide stores help on small working sets. Larger in-place buffers
        // lose that advantage on some hosts, especially across cache lines.
        let wide = isa == crate::SimdIsa::Avx512
            && input.len() <= 128 * 1024
            && std::arch::is_x86_feature_detected!("avx512f");
        let run = match (width, wide) {
            (64, false) => run256::<64>,
            (128, false) => run256::<128>,
            (256, false) => run256::<256>,
            (64, true) => run512::<64>,
            (128, true) => run512::<128>,
            (256, true) => run512::<256>,
            _ => unreachable!(),
        };
        // SAFETY: the chosen ISA is present. Every token has complete
        // groups of eight heads and either a shared or per-token table.
        unsafe { run(input, heads / 8, weight, epsilon, cos, sin) };
        return true;
    }
    let _ = (isa, epsilon);
    false
}

#[cfg(target_arch = "x86_64")]
macro_rules! rope_kernel {
    ($name:ident, $isa:literal, $lanes:literal, $set:ident, $load:ident, $mul:ident, $sub:ident, $add:ident, $store:ident) => {
        #[target_feature(enable = $isa)]
        fn $name<const D: usize>(
            input: &mut [f32],
            groups_per_token: usize,
            weight: &[f32],
            epsilon: f32,
            cos: &[f32],
            sin: &[f32],
        ) {
            use std::arch::x86_64::*;
            let half = D / 2;
            // Two independent square sums hide the latency of the ordered
            // reduction. The pair can straddle a token (e.g. 8 or 24 heads).
            for (pair, rows) in input.chunks_mut(16 * D).enumerate() {
                let scales = if rows.len() == 16 * D {
                    inverse_scales::<2>(rows, D, epsilon)
                } else {
                    [inverse_scales::<1>(rows, D, epsilon)[0], [0.; 8]]
                };
                for (g, (group, scales)) in rows.chunks_exact_mut(8 * D).zip(scales).enumerate() {
                    let token = (pair * 2 + g) / groups_per_token;
                    let base = if cos.len() == half { 0 } else { token * half };
                    let c = &cos[base..base + half];
                    let s = &sin[base..base + half];
                    for (row, scale) in group.as_chunks_mut::<D>().0.iter_mut().zip(scales) {
                        let inv = $set(scale);
                        for i in (0..half).step_by($lanes) {
                            // SAFETY: D/2 is divisible by both vector widths.
                            // Each table slice covers exactly one half-head.
                            unsafe {
                                let x = $load(row.as_ptr().add(i));
                                let y = $load(row.as_ptr().add(i + half));
                                let w0 = $load(weight.as_ptr().add(i));
                                let w1 = $load(weight.as_ptr().add(i + half));
                                let a = $mul($mul(x, inv), w0);
                                let b = $mul($mul(y, inv), w1);
                                let cos = $load(c.as_ptr().add(i));
                                let sin = $load(s.as_ptr().add(i));
                                let lo = $sub($mul(a, cos), $mul(b, sin));
                                let hi = $add($mul(a, sin), $mul(b, cos));
                                $store(row.as_mut_ptr().add(i), lo);
                                $store(row.as_mut_ptr().add(i + half), hi);
                            }
                        }
                    }
                }
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
rope_kernel!(
    run256,
    "avx2",
    8,
    _mm256_set1_ps,
    _mm256_loadu_ps,
    _mm256_mul_ps,
    _mm256_sub_ps,
    _mm256_add_ps,
    _mm256_storeu_ps
);
#[cfg(target_arch = "x86_64")]
rope_kernel!(
    run512,
    "avx2,avx512f",
    16,
    _mm512_set1_ps,
    _mm512_loadu_ps,
    _mm512_mul_ps,
    _mm512_sub_ps,
    _mm512_add_ps,
    _mm512_storeu_ps
);

/// Normalize complete groups of eight contiguous rows. When `residual`
/// is provided, add the input into it first and normalize the sum.
/// Returns the number of elements consumed, leaving the tail untouched.
/// Plain rows up to 1024 channels use two independent eight-row sums
/// when their combined input fits in 64 KiB.
pub fn rms_norm_rows(
    input: &[f32],
    residual: Option<&mut [f32]>,
    weight: &[f32],
    epsilon: f32,
    out: &mut [f32],
) -> usize {
    rms_norm_rows_for_isa(crate::SimdIsa::Avx2, input, residual, weight, epsilon, out)
}

/// Like [`rms_norm_rows`], with an explicit upper bound on the SIMD ISA.
/// Plain inputs up to 256 KiB can use a 16-row AVX-512 transpose.
pub fn rms_norm_rows_for_isa(
    isa: crate::SimdIsa,
    input: &[f32],
    residual: Option<&mut [f32]>,
    weight: &[f32],
    epsilon: f32,
    out: &mut [f32],
) -> usize {
    let width = weight.len();
    if width < 128
        || !width.is_multiple_of(8)
        || !input.len().is_multiple_of(width)
        || input.len() / width < 8
        || input.len() != out.len()
        || residual.as_ref().is_some_and(|r| r.len() != input.len())
    {
        return 0;
    }
    #[cfg(target_arch = "x86_64")]
    if isa != crate::SimdIsa::Neon && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: all buffers have the same complete rows, with a stride
        // divisible by eight. AVX2 was checked above.
        return unsafe {
            // Two groups hide the dependency between consecutive adds.
            // Keep the eight-row working set for wider and residual rows.
            if residual.is_none() && width <= 1024 && input.len() / width >= 16 {
                // A wider reduction is useful on small inputs. For larger
                // working sets keep the two independent eight-row sums.
                let pair = if isa == crate::SimdIsa::Avx512
                    && width.is_multiple_of(16)
                    && input.len() <= 64 * 1024
                    // Half-line aligned rows favor two aligned AVX2 reads.
                    && input.as_ptr().addr() % 64 != 32
                    && std::arch::is_x86_feature_detected!("avx512f")
                {
                    normalize16(input, weight, epsilon, out)
                } else {
                    normalize::<2>(input, None, weight, epsilon, out)
                };
                if input.len() - pair < 8 * width {
                    return pair;
                }
                pair + normalize::<1>(&input[pair..], None, weight, epsilon, &mut out[pair..])
            } else {
                normalize::<1>(input, residual, weight, epsilon, out)
            }
        };
    }
    let _ = (isa, epsilon);
    0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn normalize<const GROUPS: usize>(
    input: &[f32],
    mut residual: Option<&mut [f32]>,
    weight: &[f32],
    epsilon: f32,
    out: &mut [f32],
) -> usize {
    use std::arch::x86_64::*;
    let width = weight.len();
    let block = GROUPS * 8 * width;
    let full = input.len() / block * block;
    for start in (0..full).step_by(block) {
        let x = &input[start..start + block];
        let rows = if let Some(r) = residual.as_deref_mut() {
            let dst = &mut r[start..start + block];
            for (v, y) in x.iter().zip(dst.iter_mut()) {
                let sum = *v + *y;
                *y = sum;
            }
            &*dst
        } else {
            x
        };
        let scales = inverse_scales::<GROUPS>(rows, width, epsilon);
        let output = &mut out[start..start + block];
        for (row, scale) in scales.into_iter().flatten().enumerate() {
            let inv = _mm256_set1_ps(scale);
            for d in (0..width).step_by(8) {
                let i = row * width + d;
                // SAFETY: the row and the weight vector span this
                // eight-channel group, and the output is exclusive.
                unsafe {
                    let x = _mm256_loadu_ps(rows.as_ptr().add(i));
                    let w = _mm256_loadu_ps(weight.as_ptr().add(d));
                    let v = _mm256_mul_ps(_mm256_mul_ps(x, inv), w);
                    _mm256_storeu_ps(output.as_mut_ptr().add(i), v);
                }
            }
        }
    }
    full
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn inverse_scales<const GROUPS: usize>(
    rows: &[f32],
    width: usize,
    epsilon: f32,
) -> [[f32; 8]; GROUPS] {
    use crate::decode::x86::transpose;
    use std::arch::x86_64::*;
    // Interleave two independent sums when 16 rows are available.
    // Each lane still visits its own row in the original channel order.
    let mut sums = [_mm256_set1_ps(-0.); GROUPS];
    for i in (0..width).step_by(8) {
        for (g, sum) in sums.iter_mut().enumerate() {
            for v in transpose(&rows[g * 8 * width..], width, i) {
                *sum = _mm256_add_ps(*sum, _mm256_mul_ps(v, v));
            }
        }
    }
    sums.map(|sum| {
        let mean = _mm256_div_ps(sum, _mm256_set1_ps(width as f32));
        let rms = _mm256_sqrt_ps(_mm256_add_ps(mean, _mm256_set1_ps(epsilon)));
        let inv = _mm256_div_ps(_mm256_set1_ps(1.), rms);
        let mut scales = [0.; 8];
        // SAFETY: scales contains one vector.
        unsafe { _mm256_storeu_ps(scales.as_mut_ptr(), inv) };
        scales
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn normalize16(input: &[f32], weight: &[f32], epsilon: f32, out: &mut [f32]) -> usize {
    use crate::decode::x86::transpose16;
    use std::arch::x86_64::*;
    let width = weight.len();
    assert!(width.is_multiple_of(16) && width > 0);
    let block = 16 * width;
    let full = input.len() / block * block;
    for start in (0..full).step_by(block) {
        let rows = &input[start..start + block];
        let output = &mut out[start..start + block];
        let mut sum = _mm512_set1_ps(-0.);
        for col in (0..width).step_by(16) {
            let mut tile = [_mm512_setzero_ps(); 16];
            // SAFETY: transpose16 requests rows 0..16. Each row
            // contains a full vector at every such column offset.
            transpose16(&mut tile, |row| unsafe {
                _mm512_loadu_ps(rows.as_ptr().add(row * width + col))
            });
            // Each lane accumulates one row in increasing channel order.
            for v in tile {
                sum = _mm512_add_ps(sum, _mm512_mul_ps(v, v));
            }
        }
        let mean = _mm512_div_ps(sum, _mm512_set1_ps(width as f32));
        let rms = _mm512_sqrt_ps(_mm512_add_ps(mean, _mm512_set1_ps(epsilon)));
        let inv = _mm512_div_ps(_mm512_set1_ps(1.), rms);
        let mut scales = [0.; 16];
        // SAFETY: scales holds one vector.
        unsafe { _mm512_storeu_ps(scales.as_mut_ptr(), inv) };
        for (row, scale) in scales.into_iter().enumerate() {
            let inv = _mm512_set1_ps(scale);
            for col in (0..width).step_by(16) {
                let i = row * width + col;
                // SAFETY: all three spans have a complete group here.
                unsafe {
                    let x = _mm512_loadu_ps(rows.as_ptr().add(i));
                    let w = _mm512_loadu_ps(weight.as_ptr().add(col));
                    let v = _mm512_mul_ps(_mm512_mul_ps(x, inv), w);
                    _mm512_storeu_ps(output.as_mut_ptr().add(i), v);
                }
            }
        }
    }
    full
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_bad_strides_and_tables_before_writing() {
        let mut rows = vec![1.; 2048];
        let w = [1.; 128];
        for (heads, n, c, s) in [
            (usize::MAX, 2048, 64, 64),
            (0, 2048, 64, 64),
            (4, 2048, 64, 64),
            (8, 2047, 64, 64),
            (8, 2048, 128, 64),
            (8, 2048, 96, 96),
        ] {
            assert!(!rms_norm_rope(
                &mut rows[..n],
                heads,
                &w,
                1e-6,
                &w[..c],
                &w[..s]
            ));
        }
        assert_eq!(rows, [1.; 2048]);
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            assert!(rms_norm_rope(&mut rows, 8, &w, 1e-6, &w, &w));
            assert_eq!(rows[0], 0.);
        }
    }

    #[test]
    fn rope_preserves_token_tables_on_both_sides_of_the_wide_limit() {
        use crate::SimdIsa;
        let w = [1.; 128];
        // A pair of eight-head groups uses adjacent tokens, including
        // an unpaired tail just below and above the 512 KiB boundary.
        for tokens in [127, 128, 129] {
            let input: Vec<_> = (0..tokens * 8 * 128)
                .map(|i| (i % 113) as f32 - 56.)
                .collect();
            let c: Vec<_> = (0..tokens * 64).map(|i| (i as f32).cos()).collect();
            let s: Vec<_> = (0..tokens * 64).map(|i| (i as f32).sin()).collect();
            let mut expected = input.clone();
            assert!(!rms_norm_rope_for_isa(
                SimdIsa::Neon,
                &mut expected,
                8,
                &w,
                1e-6,
                &c,
                &s
            ));
            assert_eq!(expected, input);
            if !rms_norm_rope(&mut expected, 8, &w, 1e-6, &c, &s) {
                continue;
            }
            let mut actual = input;
            assert!(rms_norm_rope_for_isa(
                SimdIsa::Avx512,
                &mut actual,
                8,
                &w,
                1e-6,
                &c,
                &s
            ));
            assert!(actual
                .iter()
                .zip(expected)
                .all(|(x, y)| x.to_bits() == y.to_bits()));
        }
    }

    #[test]
    fn ordered_rows_respect_isa_width_and_working_set_boundaries() {
        use crate::SimdIsa;
        for (width, rows) in [
            (128, 15),
            (128, 16),
            (136, 24),
            (144, 26),
            (512, 31),
            (1024, 63),
            (1024, 64),
            (1024, 65),
            (1040, 32),
        ] {
            let input: Vec<_> = (0..=width * rows)
                .map(|i| ((i * 31 % 337) as f32 - 168.) / 17.)
                .collect();
            let weight: Vec<_> = (0..width).map(|i| (i % 33) as f32 / 7. - 2.).collect();
            let input = &input[1..];
            for isa in [SimdIsa::Avx512, SimdIsa::Avx2, SimdIsa::Neon] {
                let mut out = vec![-47.; input.len() + 2];
                let done = rms_norm_rows_for_isa(
                    isa,
                    input,
                    None,
                    &weight,
                    1e-6,
                    &mut out[1..=input.len()],
                );
                let expected = 0;
                #[cfg(target_arch = "x86_64")]
                let expected =
                    if isa != SimdIsa::Neon && std::arch::is_x86_feature_detected!("avx2") {
                        rows / 8 * 8 * width
                    } else {
                        expected
                    };
                assert_eq!(done, expected);
                assert_eq!(out[0], -47.);
                assert!(out[done + 1..].iter().all(|&v| v == -47.));
                for (src, dst) in input[..done]
                    .chunks_exact(width)
                    .zip(out[1..][..done].chunks_exact(width))
                {
                    let sum = src.iter().map(|v| v * v).sum::<f32>();
                    let inv = (sum / width as f32 + 1e-6).sqrt().recip();
                    for ((&x, &w), &y) in src.iter().zip(&weight).zip(dst) {
                        assert_eq!(y.to_bits(), (x * inv * w).to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn residual_rows_limit_writes_to_complete_groups() {
        let input = [2.; 9 * 128];
        let mut residual = [3.; 9 * 128];
        let mut output = [-1.; 9 * 128];
        let weight = [0.5; 128];
        for (n, r, w, y) in [
            (7 * 128, 7 * 128, 128, 7 * 128),
            (1151, 1151, 128, 1151),
            (1152, 1152, 128, 1151),
            (1152, 1151, 128, 1152),
            (1152, 1152, 0, 1152),
            (1152, 1152, 64, 1152),
        ] {
            assert_eq!(
                rms_norm_rows(
                    &input[..n],
                    Some(&mut residual[..r]),
                    &weight[..w],
                    0.,
                    &mut output[..y],
                ),
                0
            );
            assert_eq!(residual, [3.; 9 * 128]);
            assert_eq!(output, [-1.; 9 * 128]);
        }
        let count = rms_norm_rows(&input, Some(&mut residual), &weight, 0., &mut output);
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            assert_eq!(count, 8 * 128);
            assert_eq!(residual[..count], [5.; 8 * 128]);
            assert_eq!(output[..count], [0.5; 8 * 128]);
        } else {
            assert_eq!(count, 0);
        }
        assert!(residual[count..].iter().all(|&r| r == 3.));
        assert!(output[count..].iter().all(|&r| r == -1.));
    }
}
