//! Ordered RMS normalization and split-half RoPE for whole groups of heads.
//! One lane per head keeps the scalar channel reduction unchanged.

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
    use crate::decode::x86::transpose;
    use std::arch::x86_64::*;
    let half = D / 2;
    for (t, token) in input.chunks_exact_mut(stride).enumerate() {
        let base = if cos.len() == half { 0 } else { t * half };
        let c = &cos[base..base + half];
        let s = &sin[base..base + half];
        for group in token.chunks_exact_mut(8 * D) {
            let mut sums = _mm256_set1_ps(-0.);
            for d in (0..D).step_by(8) {
                for v in transpose(group, D, d) {
                    sums = _mm256_add_ps(sums, _mm256_mul_ps(v, v));
                }
            }
            let mean = _mm256_div_ps(sums, _mm256_set1_ps(D as f32));
            let rms = _mm256_sqrt_ps(_mm256_add_ps(mean, _mm256_set1_ps(epsilon)));
            let inv = _mm256_div_ps(_mm256_set1_ps(1.), rms);
            let mut scales = [0.; 8];
            // SAFETY: scales spans one vector.
            unsafe { _mm256_storeu_ps(scales.as_mut_ptr(), inv) };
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
}
