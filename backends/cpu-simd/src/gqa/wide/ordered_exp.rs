//! Ordered softmax on Linux x86-64. Only use the vector result when it
//! and the system expf must round to the same f32.
use std::arch::x86_64::*;
use std::ffi::CStr;
use std::sync::OnceLock;

fn supported_version(version: &str) -> bool {
    version
        .strip_prefix("2.")
        .and_then(|v| v.parse::<u32>().ok())
        .is_some_and(|v| (31..=42).contains(&v))
}

fn available() -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    if !*SUPPORTED.get_or_init(|| {
        unsafe extern "C" {
            fn gnu_get_libc_version() -> *const std::ffi::c_char;
        }
        // SAFETY: glibc returns a non-null, static, NUL-terminated string.
        unsafe { CStr::from_ptr(gnu_get_libc_version()) }
            .to_str()
            .is_ok_and(supported_version)
    }) {
        return false;
    }
    let mut csr = 0u32;
    // SAFETY: STMXCSR stores the current thread's 32-bit SIMD control
    // word in a writable u32. It does not change the floating-point state.
    unsafe {
        std::arch::asm!("stmxcsr [{ptr}]", ptr = in(reg) &mut csr, options(nostack, preserves_flags));
    }
    default_rounding(csr)
}

fn default_rounding(csr: u32) -> bool {
    // Require round-to-nearest, masked exceptions, and no DAZ or FTZ.
    // Ignore sticky flags raised by preceding arithmetic.
    csr & 0xffc0 == 0x1f80
}

#[target_feature(enable = "avx512f")]
pub(super) fn exponentiate(values: &mut [f32]) {
    if values.len() < 128 * super::WIDTH || !available() {
        for v in values {
            *v = v.exp();
        }
        return;
    }
    let (chunks, tail) = values.as_chunks_mut::<8>();
    for chunk in chunks {
        apply(chunk);
    }
    for v in tail {
        *v = v.exp();
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
fn apply(chunk: &mut [f32; 8]) {
    // SAFETY: the input is one full unaligned eight-float vector.
    let input = _mm512_cvtps_pd(unsafe { _mm256_loadu_ps(chunk.as_ptr()) });
    let b = _mm512_set1_pd;
    let valid = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(input, b(-80.))
        & _mm512_cmp_pd_mask::<_CMP_LE_OQ>(input, b(0.));
    let x = _mm512_maskz_mov_pd(valid, input);
    let n = _mm512_roundscale_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
        _mm512_mul_pd(x, b(std::f64::consts::LOG2_E)),
    );
    let r = _mm512_fnmadd_pd(n, b(std::f64::consts::LN_2), x);

    // |r| < 0.347 and |n| <= 116. The degree-10 Taylor remainder is
    // below 3.2e-13. Including binary64 range reduction and evaluation
    // the error is below 1e-5 f32 ulp. Scaling stays normal even in f32.
    let r2 = _mm512_mul_pd(r, r);
    let r4 = _mm512_mul_pd(r2, r2);
    let pair = |a, c| _mm512_fmadd_pd(r, b(c), b(a));
    let lo = _mm512_fmadd_pd(r2, pair(0.5, 1. / 6.), pair(1., 1.));
    let mid = _mm512_fmadd_pd(r2, pair(1. / 720., 1. / 5040.), pair(1. / 24., 1. / 120.));
    let hi = _mm512_fmadd_pd(r2, b(1. / 3628800.), pair(1. / 40320., 1. / 362880.));
    let value = _mm512_scalef_pd(_mm512_fmadd_pd(r4, _mm512_fmadd_pd(r4, hi, mid), lo), n);

    // glibc 2.31..=2.42 sysdeps/ieee754/flt-32/e_expf.c specifies a
    // pre-round relative error of 1.69 * 2^-34 (< 0.0017 f32 ulp).
    // Binary64 has 29 more fraction bits. Within 2^-8 ulp of a rounding
    // midpoint, or outside the normal domain above, use scalar expf.
    let low = _mm512_and_epi64(_mm512_castpd_si512(value), _mm512_set1_epi64((1 << 29) - 1));
    let distance = _mm512_abs_epi64(_mm512_sub_epi64(low, _mm512_set1_epi64(1 << 28)));
    let mut fallback = !valid | _mm512_cmplt_epi64_mask(distance, _mm512_set1_epi64(1 << 21));
    let mut output = [0.; 8];
    // SAFETY: output holds eight f32 elements.
    unsafe { _mm256_storeu_ps(output.as_mut_ptr(), _mm512_cvtpd_ps(value)) };
    while fallback != 0 {
        let i = fallback.trailing_zeros() as usize;
        output[i] = chunk[i].exp();
        fallback &= fallback - 1;
    }
    *chunk = output;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_checked_libm_and_rounding_modes_are_eligible() {
        for v in ["2.31", "2.39", "2.42"] {
            assert!(supported_version(v));
        }
        for v in ["2.3", "2.30", "2.43", "3.31", "2.41-custom", ""] {
            assert!(!supported_version(v));
        }
        assert!(default_rounding(0x1fbf));
        for bit in 6..16 {
            assert!(!default_rounding(0x1f80 ^ (1 << bit)));
        }
    }

    fn check(values: &mut [f32]) {
        let reference = values.to_vec();
        // SAFETY: callers checked AVX-512F.
        unsafe {
            exponentiate(values);
        }
        for (x, &actual) in reference.iter().zip(values.iter()) {
            assert_eq!(
                actual.to_bits(),
                x.exp().to_bits(),
                "x={x:?} bits={:x}",
                x.to_bits()
            );
        }
    }

    #[test]
    fn scalar_bits_at_range_reduction_rounding_and_tail_boundaries() {
        if !is_x86_feature_detected!("avx512f") {
            return;
        }
        let mut values = Vec::new();
        for i in 0..=116 {
            let x = -(i as f32 + 0.5) * std::f32::consts::LN_2;
            for offset in -16i32..=16 {
                values.push(f32::from_bits(x.to_bits().wrapping_add_signed(offset)));
            }
        }
        // Include near-midpoints in every lane as well as exceptional lanes.
        for i in 0..2048 {
            let y = f32::from_bits(0x3f00_0000 + i * 3977);
            let midpoint = (f64::from(y) + f64::from(y.next_up())) * 0.5;
            values.push(midpoint.ln() as f32);
        }
        for v in [
            0.,
            -0.,
            1.,
            f32::MIN_POSITIVE,
            -f32::from_bits(1),
            -80.,
            (-80f32).next_down(),
            -88.,
            -105.,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NAN,
        ] {
            values.extend([v; 8]);
        }
        for length in [127, 2047, 2048, 2051, values.len()] {
            check(&mut values[..length].to_vec());
        }
    }

    #[test]
    #[ignore = "release-only exhaustive comparison with the local glibc expf"]
    fn scan_ordered_exp_inputs() {
        assert!(
            is_x86_feature_detected!("avx512f") && available(),
            "eligible host required"
        );
        // Above -2^-27 exp(x) rounds to 1 with substantial margin.
        let mut values = [0.; 8192];
        for start in (0xb200_0000u32..=0xc2a0_0000).step_by(values.len()) {
            for (i, x) in values.iter_mut().enumerate() {
                *x = f32::from_bits(start + i as u32);
            }
            check(&mut values);
        }
    }
}
