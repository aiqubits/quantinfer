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
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present and each token consists of full eight-head groups.
        unsafe {
            match width {
                64 => run::<64>(input, stride, weight, epsilon, cos, sin),
                128 => run::<128>(input, stride, weight, epsilon, cos, sin),
                256 => run::<256>(input, stride, weight, epsilon, cos, sin),
                _ => unreachable!(),
            }
        }
        return true;
    }
    let _ = epsilon;
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn run<const D: usize>(
    input: &mut [f32],
    stride: usize,
    weight: &[f32],
    epsilon: f32,
    cos: &[f32],
    sin: &[f32],
) {
    use std::arch::x86_64::*;
    let half = D / 2;
    for (t, token) in input.chunks_exact_mut(stride).enumerate() {
        let base = if cos.len() == half { 0 } else { t * half };
        let c = &cos[base..base + half];
        let s = &sin[base..base + half];
        for group in token.chunks_exact_mut(8 * D) {
            let [scales] = inverse_scales::<1>(group, D, epsilon);
            for (row, scale) in group.as_chunks_mut::<D>().0.iter_mut().zip(scales) {
                let inv = _mm256_set1_ps(scale);
                for i in (0..half).step_by(8) {
                    // SAFETY: both halves of row and weight have a multiple of eight channels,
                    // and the current token has one half-width of entries in each table.
                    unsafe {
                        let x = _mm256_loadu_ps(row.as_ptr().add(i));
                        let y = _mm256_loadu_ps(row.as_ptr().add(i + half));
                        let w0 = _mm256_loadu_ps(weight.as_ptr().add(i));
                        let w1 = _mm256_loadu_ps(weight.as_ptr().add(i + half));
                        let a = _mm256_mul_ps(_mm256_mul_ps(x, inv), w0);
                        let b = _mm256_mul_ps(_mm256_mul_ps(y, inv), w1);
                        let cos = _mm256_loadu_ps(c.as_ptr().add(i));
                        let sin = _mm256_loadu_ps(s.as_ptr().add(i));
                        let lo = _mm256_sub_ps(_mm256_mul_ps(a, cos), _mm256_mul_ps(b, sin));
                        let hi = _mm256_add_ps(_mm256_mul_ps(a, sin), _mm256_mul_ps(b, cos));
                        _mm256_storeu_ps(row.as_mut_ptr().add(i), lo);
                        _mm256_storeu_ps(row.as_mut_ptr().add(i + half), hi);
                    }
                }
            }
        }
    }
}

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
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: all buffers have the same complete rows, with a stride
        // divisible by eight. AVX2 was checked above.
        return unsafe {
            // Two groups hide the dependency between consecutive adds.
            // Keep the eight-row working set for wider and residual rows.
            if residual.is_none() && width <= 1024 && input.len() / width >= 16 {
                let pair = normalize::<2>(input, None, weight, epsilon, out);
                if input.len() - pair < 8 * width {
                    return pair;
                }
                pair + normalize::<1>(&input[pair..], None, weight, epsilon, &mut out[pair..])
            } else {
                normalize::<1>(input, residual, weight, epsilon, out)
            }
        };
    }
    let _ = epsilon;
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
