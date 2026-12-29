//! Ordered exponentials for AVX2 with FMA. Evaluate four lanes at a time.
use std::arch::x86_64::*;

pub(crate) fn supported() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

#[inline(never)]
pub(crate) fn exponentiate(values: &mut [f32]) {
    // One shared key in a four-query tile already supplies two vectors.
    if values.len() < 8 || !supported() || !super::available() {
        for v in values {
            *v = v.exp();
        }
        return;
    }
    // SAFETY: checked AVX2 and FMA on this host.
    unsafe { packed(values) }
}

#[target_feature(enable = "avx2,fma")]
fn packed(values: &mut [f32]) {
    let (chunks, tail) = values.as_chunks_mut::<4>();
    for chunk in chunks {
        // SAFETY: each array holds four readable and writable f32 values.
        unsafe {
            let x = _mm_loadu_ps(chunk.as_ptr());
            _mm_storeu_ps(chunk.as_mut_ptr(), apply(x));
        }
    }
    for v in tail {
        *v = v.exp();
    }
}

#[target_feature(enable = "avx2,fma")]
pub(super) fn swiglu(gate: &mut [f32], up: &[f32]) {
    let (gates, tail) = gate.as_chunks_mut::<4>();
    let (ups, rest) = up.as_chunks::<4>();
    for (g, u) in gates.iter_mut().zip(ups) {
        // SAFETY: each array holds four elements, including unaligned starts.
        unsafe {
            let x = _mm_loadu_ps(g.as_ptr());
            let exp = apply(_mm_xor_ps(x, _mm_set1_ps(-0.0)));
            let silu = _mm_div_ps(x, _mm_add_ps(_mm_set1_ps(1.), exp));
            _mm_storeu_ps(g.as_mut_ptr(), _mm_mul_ps(silu, _mm_loadu_ps(u.as_ptr())));
        }
    }
    for (g, u) in tail.iter_mut().zip(rest) {
        *g = *g / (1. + (-*g).exp()) * u;
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn apply(chunk: __m128) -> __m128 {
    let input = _mm256_cvtps_pd(chunk);
    let b = _mm256_set1_pd;
    let valid = _mm256_cmp_pd::<_CMP_LE_OQ>(_mm256_andnot_pd(b(-0.), input), b(80.));
    let x = _mm256_and_pd(valid, input);

    // The spacing at 1.5 * 2^52 is one. With round-to-nearest, the low
    // bits of biased encode n = round(x / ln(2)), including negative n.
    let bias = b(6_755_399_441_055_744.);
    let biased = _mm256_fmadd_pd(x, b(std::f64::consts::LOG2_E), bias);
    let n = _mm256_sub_pd(biased, bias);
    let r = _mm256_fnmadd_pd(n, b(std::f64::consts::LN_2), x);

    // Interpolate exp at the 8 Chebyshev roots on [-0.347, 0.347].
    // Coefficients rounded to binary64 from mpmath.chebyfit(exp, [-a,a], 8)
    // at 100 digits, a = mpf("0.347"). The absolute error is at most
    // exp(a)*a^8 / (128*8!). Even after dividing by exp(-a), allowing
    // 1e-13 for range reduction and evaluation and multiplying by 2^24,
    // the error is below 0.0014 f32 ulp. |n| <= 116 keeps scaling normal.
    let r2 = _mm256_mul_pd(r, r);
    let r4 = _mm256_mul_pd(r2, r2);
    let pair = |a, c| _mm256_fmadd_pd(r, b(c), b(a));
    let lo = _mm256_fmadd_pd(
        r2,
        pair(0.500000010852759, 0.1666666678719516),
        pair(0.9999999999591618, 0.9999999999954646),
    );
    let hi = _mm256_fmadd_pd(
        r2,
        pair(0.0013948725566063458, 0.00019907732801207004),
        pair(0.04166621610603964, 0.00833328329295277),
    );
    let value = _mm256_fmadd_pd(r4, hi, lo);
    let adjustment = _mm256_slli_epi64::<52>(_mm256_castpd_si256(biased));
    let bits = _mm256_add_epi64(_mm256_castpd_si256(value), adjustment);

    // Low 29 bits in [2^28-2^21, 2^28+2^21) are within 1/256 ulp
    // of the midpoint. This covers both error bounds combined
    // (0.0014 here + 0.0017 in glibc). Recompute only those lanes
    // and non-finite or out-of-range arguments via the system expf.
    let shifted = _mm256_add_epi64(bits, _mm256_set1_epi64x(1 << 21));
    let bucket = _mm256_and_si256(shifted, _mm256_set1_epi64x((1 << 29) - (1 << 22)));
    let near = _mm256_cmpeq_epi64(bucket, _mm256_set1_epi64x(1 << 28));
    let exact = _mm256_andnot_pd(_mm256_castsi256_pd(near), valid);
    let mut fallback = !_mm256_movemask_pd(exact) & 15;
    let result = _mm256_cvtpd_ps(_mm256_castsi256_pd(bits));
    if fallback == 0 {
        return result;
    }
    let mut input = [0.; 4];
    let mut output = [0.; 4];
    // SAFETY: both arrays hold four f32 values.
    unsafe {
        _mm_storeu_ps(input.as_mut_ptr(), chunk);
        _mm_storeu_ps(output.as_mut_ptr(), result);
    }
    while fallback != 0 {
        let i = fallback.trailing_zeros() as usize;
        output[i] = input[i].exp();
        fallback &= fallback - 1;
    }
    // SAFETY: output holds four f32 values.
    unsafe { _mm_loadu_ps(output.as_ptr()) }
}
