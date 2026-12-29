//! Ordered exponentials on Linux x86-64. Only use the vector result when it
//! and the system expf must round to the same f32.
use crate::SimdIsa;
use std::arch::x86_64::*;
use std::ffi::CStr;
use std::sync::OnceLock;

pub(crate) mod avx2;

fn supported_version(version: &str) -> bool {
    version
        .strip_prefix("2.")
        .and_then(|v| v.parse::<u32>().ok())
        .is_some_and(|v| (31..=44).contains(&v))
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
    // Even the first shared key supplies two vectors (16 scores).
    // The caller packs the causal tail in whole eight-lane groups.
    if values.len() < 16 || !available() {
        for v in values {
            *v = v.exp();
        }
        return;
    }
    let (chunks, tail) = values.as_chunks_mut::<8>();
    let (groups, chunks) = chunks.as_chunks_mut::<4>();
    for group in groups {
        let input = group.each_ref().map(|x| {
            // SAFETY: the group contains four whole eight-lane vectors.
            unsafe { _mm256_loadu_ps(x.as_ptr()) }
        });
        for (dst, y) in group.iter_mut().zip(four_vectors(input)) {
            // SAFETY: each output covers the same eight lanes as the load.
            unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), y) };
        }
    }
    for chunk in chunks {
        // SAFETY: chunk holds eight readable and writable f32 values.
        unsafe {
            let x = _mm256_loadu_ps(chunk.as_ptr());
            _mm256_storeu_ps(chunk.as_mut_ptr(), apply(x));
        }
    }
    for v in tail {
        *v = v.exp();
    }
}

/// Try the AVX-512 in-place activation, leaving the input intact on a miss.
pub fn swiglu_in_place(gate: &mut [f32], up: &[f32]) -> bool {
    swiglu_in_place_for(SimdIsa::Avx512, gate, up)
}

/// Apply SiLU(gate) * up without an intermediate buffer. On a dispatch
/// miss the inputs are untouched and the caller should use scalar math.
pub fn swiglu_in_place_for(isa: SimdIsa, gate: &mut [f32], up: &[f32]) -> bool {
    if gate.len() < 2048 || gate.len() != up.len() || !available() {
        return false;
    }
    match isa {
        SimdIsa::Avx512 if is_x86_feature_detected!("avx512f") => {
            // SAFETY: AVX-512F was checked on this host.
            unsafe { swiglu(gate, up) };
        }
        SimdIsa::Avx2 if avx2::supported() => {
            // SAFETY: both AVX2 and FMA were checked on this host.
            unsafe { avx2::swiglu(gate, up) };
        }
        _ => return false,
    }
    true
}

#[target_feature(enable = "avx512f")]
fn swiglu(gate: &mut [f32], up: &[f32]) {
    let (blocks, gate) = gate.as_chunks_mut::<32>();
    let (values, up) = up.as_chunks::<32>();
    for (g, u) in blocks.iter_mut().zip(values) {
        let negated = std::array::from_fn(|i| {
            // SAFETY: four disjoint eight-lane reads fit in g.
            let x = unsafe { _mm256_loadu_ps(g.as_ptr().add(i * 8)) };
            _mm256_xor_ps(x, _mm256_set1_ps(-0.))
        });
        let exp = four_vectors(negated);
        for j in 0..2 {
            // AVX-512F can insert a 256-bit half through the f64 intrinsic.
            // These casts preserve the original f32 lanes bit for bit.
            let halves = _mm512_insertf64x4::<1>(
                _mm512_castpd256_pd512(_mm256_castps_pd(exp[2 * j])),
                _mm256_castps_pd(exp[2 * j + 1]),
            );
            let denominator = _mm512_add_ps(_mm512_set1_ps(1.), _mm512_castpd_ps(halves));
            // SAFETY: g and u each hold two complete sixteen-lane halves.
            unsafe {
                let dst = g.as_mut_ptr().add(j * 16);
                let silu = _mm512_div_ps(_mm512_loadu_ps(dst), denominator);
                let scale = _mm512_loadu_ps(u.as_ptr().add(j * 16));
                _mm512_storeu_ps(dst, _mm512_mul_ps(silu, scale));
            }
        }
    }
    let (gates, tail) = gate.as_chunks_mut::<8>();
    let (ups, rest) = up.as_chunks::<8>();
    for (g, u) in gates.iter_mut().zip(ups) {
        // SAFETY: each array holds exactly eight elements. XOR negates
        // the gate including signed zero. Preserve division before multiply.
        unsafe {
            let x = _mm256_loadu_ps(g.as_ptr());
            let exp = apply(_mm256_xor_ps(x, _mm256_set1_ps(-0.0)));
            let silu = _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1.), exp));
            _mm256_storeu_ps(
                g.as_mut_ptr(),
                _mm256_mul_ps(silu, _mm256_loadu_ps(u.as_ptr())),
            );
        }
    }
    for (g, u) in tail.iter_mut().zip(rest) {
        *g = *g / (1. + (-*g).exp()) * u;
    }
}

// Check the original f32 bits independently of the conversion to f64.
// Clearing the sign orders magnitudes as unsigned integers. Both infinities
// and every NaN sort above 80. Only the low eight lanes hold input values.
#[inline]
#[target_feature(enable = "avx512f")]
fn polynomial_lanes(chunk: __m256) -> u8 {
    let bits = _mm512_zextsi256_si512(_mm256_castps_si256(chunk));
    let magnitude = _mm512_and_epi32(bits, _mm512_set1_epi32(i32::MAX));
    _mm512_cmple_epu32_mask(magnitude, _mm512_set1_epi32(80f32.to_bits() as i32)) as u8
}

#[inline]
#[target_feature(enable = "avx512f")]
fn polynomial(chunk: __m256) -> (__m256, u8) {
    let input = _mm512_cvtps_pd(chunk);
    let b = _mm512_set1_pd;
    let valid = polynomial_lanes(chunk);
    let x = _mm512_maskz_mov_pd(valid, input);
    // Round 16*x/ln(2) to n. The bias leaves n in the low bits of index,
    // including for negative arguments. Write n = 16*k + i, 0 <= i < 16.
    // Entry i is bits(round_f64(2^(i/16))) - (i << 48), evaluated at
    // 100 decimal digits. Adding n << 48 restores the fraction and adds
    // k to the binary64 exponent. |n| <= 1847 keeps the scale normal.
    let bias = b(6_755_399_441_055_744.);
    let biased = _mm512_fmadd_pd(x, b(std::f64::consts::LOG2_E * 16.), bias);
    let index = _mm512_castpd_si512(biased);
    let lower = _mm512_setr_epi64(
        0x3ff0_0000_0000_0000,
        0x3fef_b558_6cf9_890f,
        0x3fef_72b8_3c7d_517b,
        0x3fef_387a_6e75_6238,
        0x3fef_06fe_0a31_b715,
        0x3fee_dea6_4c12_3422,
        0x3fee_bfda_d536_2a27,
        0x3fee_ab07_dd48_5429,
    );
    let upper = _mm512_setr_epi64(
        0x3fee_a09e_667f_3bcd,
        0x3fee_a114_73eb_0187,
        0x3fee_ace5_422a_a0db,
        0x3fee_c491_82a3_f090,
        0x3fee_e89f_995a_d3ad,
        0x3fef_199b_dd85_529c,
        0x3fef_5818_dcfb_a487,
        0x3fef_a4af_a2a4_90da,
    );
    let table = _mm512_permutex2var_epi64(lower, index, upper);
    let scale = _mm512_castsi512_pd(_mm512_add_epi64(table, _mm512_slli_epi64::<48>(index)));
    let n = _mm512_sub_pd(biased, bias);
    let r = _mm512_fnmadd_pd(n, b(std::f64::consts::LN_2 / 16.), x);

    // mpmath.chebyfit(exp, [-a, a], 5) at 100 digits, a = 0.022 > ln(2)/32.
    // The absolute interpolation error is at most exp(a)*a^5/(16*5!).
    // Divide by exp(-a), allow 1e-13 for reduction and binary64 rounding,
    // then multiply by 2^24 to bound the error below 0.00005 f32 ulp.
    let r2 = _mm512_mul_pd(r, r);
    let lo = _mm512_fmadd_pd(r, b(0.4999999998983253), b(0.9999999993899495));
    let hi = _mm512_fmadd_pd(r, b(0.04166750695170688), b(0.16667170839143292));
    let value = _mm512_fmadd_pd(r, _mm512_fmadd_pd(r2, hi, lo), b(1.));
    let bits = _mm512_castpd_si512(_mm512_mul_pd(value, scale));

    // glibc 2.31..=2.44 sysdeps/ieee754/flt-32/e_expf.c specifies a
    // pre-round relative error of 1.69 * 2^-34 (< 0.0017 f32 ulp).
    // Binary64 has 29 more fraction bits. Within 2^-9 ulp of a rounding
    // midpoint (more than both errors combined), use the system expf.
    let low = _mm512_and_epi64(bits, _mm512_set1_epi64((1 << 29) - 1));
    let distance = _mm512_abs_epi64(_mm512_sub_epi64(low, _mm512_set1_epi64(1 << 28)));
    let fallback = !valid | _mm512_cmplt_epi64_mask(distance, _mm512_set1_epi64(1 << 20));
    (_mm512_cvtpd_ps(_mm512_castsi512_pd(bits)), fallback)
}

#[inline]
#[target_feature(enable = "avx512f")]
fn four_vectors(input: [__m256; 4]) -> [__m256; 4] {
    // Branch once per 32 scores, preserving each vector's repair mask.
    let mut results = input.map(|x| polynomial(x));
    if results.iter().fold(0, |flags, &(_, mask)| flags | mask) != 0 {
        for (x, (y, mask)) in input.into_iter().zip(&mut results) {
            if *mask != 0 {
                *y = repair(x, *y, *mask);
            }
        }
    }
    results.map(|(result, _)| result)
}

#[inline]
#[target_feature(enable = "avx512f")]
fn apply(chunk: __m256) -> __m256 {
    let (result, fallback) = polynomial(chunk);
    if fallback == 0 {
        return result;
    }
    repair(chunk, result, fallback)
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f")]
fn repair(chunk: __m256, result: __m256, mut fallback: u8) -> __m256 {
    let mut input = [0.; 8];
    let mut output = [0.; 8];
    // SAFETY: both arrays hold eight f32 elements.
    unsafe {
        _mm256_storeu_ps(input.as_mut_ptr(), chunk);
        _mm256_storeu_ps(output.as_mut_ptr(), result);
    }
    while fallback != 0 {
        let i = fallback.trailing_zeros() as usize;
        output[i] = input[i].exp();
        fallback &= fallback - 1;
    }
    // SAFETY: output holds eight f32 elements.
    unsafe { _mm256_loadu_ps(output.as_ptr()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_checked_libm_and_rounding_modes_are_eligible() {
        for v in ["2.31", "2.39", "2.42", "2.43", "2.44"] {
            assert!(supported_version(v));
        }
        for v in ["2.3", "2.30", "2.45", "3.31", "2.41-custom", ""] {
            assert!(!supported_version(v));
        }
        assert!(default_rounding(0x1fbf));
        for bit in 6..16 {
            assert!(!default_rounding(0x1f80 ^ (1 << bit)));
        }
    }

    fn check(values: &mut [f32], isa: SimdIsa) {
        let reference = values.to_vec();
        match isa {
            SimdIsa::Avx512 => {
                assert!(is_x86_feature_detected!("avx512f"));
                // SAFETY: checked AVX-512F above.
                unsafe { exponentiate(values) };
            }
            SimdIsa::Avx2 => avx2::exponentiate(values),
            SimdIsa::Neon => unreachable!(),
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
    fn polynomial_domain_matches_both_signs_in_every_lane() {
        if !is_x86_feature_detected!("avx512f") {
            return;
        }
        let mut inputs = [
            0.0,
            f32::from_bits(1),
            80f32.next_down(),
            80.0,
            80f32.next_up(),
            f32::INFINITY,
            f32::from_bits(0x7f80_0001),
            f32::NAN,
        ];
        for _ in 0..8 {
            for sign in [0, 1 << 31] {
                let values = inputs.map(|x| f32::from_bits(x.to_bits() | sign));
                let mut expected = 0u8;
                for (i, &x) in values.iter().enumerate() {
                    if (-80.0..=80.0).contains(&x) {
                        expected |= 1 << i;
                    }
                }
                // SAFETY: detected AVX-512F and values holds eight floats.
                let lanes = unsafe { polynomial_lanes(_mm256_loadu_ps(values.as_ptr())) };
                assert_eq!(lanes, expected);
            }
            inputs.rotate_left(1);
        }
    }

    #[test]
    fn scalar_bits_at_range_reduction_rounding_and_tail_boundaries() {
        let mut values = Vec::new();
        // Half steps in ln(2)/16 cover both reduction grids, table
        // wraparound and changes in the output exponent at both edges.
        for step in 1..=233 * 16 {
            let x = -(step as f32 * (0.5 / 16.)) * std::f32::consts::LN_2;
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
            f32::from_bits(0x3200_0000).next_down(),
            f32::from_bits(0x3200_0000),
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
        values.extend_from_within(..);
        let half = values.len() / 2;
        for v in &mut values[half..] {
            *v = -*v;
        }
        for length in [
            127,
            1023,
            1024,
            1027,
            2047,
            2048,
            2051,
            4095,
            4096,
            4099,
            values.len(),
        ] {
            check(&mut values[..length].to_vec(), SimdIsa::Avx2);
            if is_x86_feature_detected!("avx512f") {
                check(&mut values[..length].to_vec(), SimdIsa::Avx512);
            }
        }
    }

    #[test]
    fn avx2_repairs_every_subset_of_a_four_vector_group() {
        if !avx2::supported() || !available() {
            return;
        }
        for mask in 0..=u16::MAX {
            // exp(0) is exactly one. Out-of-domain arguments need a
            // distinct result in every lane when the slow path runs.
            let mut values: [f32; 16] = std::array::from_fn(|i| {
                if mask & (1 << i) == 0 {
                    0.
                } else {
                    -81. - i as f32
                }
            });
            check(&mut values, SimdIsa::Avx2);
        }
    }

    #[test]
    fn wide_repairs_keep_all_four_masks_and_the_tail_independent() {
        if !is_x86_feature_detected!("avx512f") || !available() {
            return;
        }
        for mask in 0..=u16::MAX {
            // Each vector sees every possible repair mask. Adjacent
            // vectors use different rotations and complementary lanes.
            let flags = u32::from(mask) | (u32::from(!mask.rotate_left(5)) << 16);
            let mut values: [f32; 47] = std::array::from_fn(|i| {
                if flags & (1 << (i % 32)) == 0 {
                    (i as f32 - 20.) / 16.
                } else {
                    -81. - (i % 32) as f32 / 2.
                }
            });
            check(&mut values, SimdIsa::Avx512);
        }
    }

    #[test]
    fn short_score_spans_match_libm_at_both_dispatch_boundaries() {
        let inputs = [
            -0.,
            -0.75,
            -80.,
            (-80f32).next_down(),
            -105.,
            f32::NEG_INFINITY,
            f32::NAN,
            0.,
        ];
        for len in 0..=33 {
            for offset in 0..inputs.len() {
                let mut values = [123f32; 35];
                let span = &mut values[1..1 + len];
                for (i, x) in span.iter_mut().enumerate() {
                    *x = inputs[(i + offset) % inputs.len()];
                }
                let mut narrow = values;
                check(&mut narrow[1..1 + len], SimdIsa::Avx2);
                assert_eq!(narrow[0], 123.);
                assert_eq!(narrow[1 + len], 123.);
                if is_x86_feature_detected!("avx512f") {
                    check(&mut values[1..1 + len], SimdIsa::Avx512);
                    assert_eq!(values[0], 123.);
                    assert_eq!(values[1 + len], 123.);
                }
            }
        }
    }

    #[test]
    fn swiglu_keeps_scalar_bits_and_declines_without_writes() {
        for (isa, supported) in [
            (SimdIsa::Avx512, is_x86_feature_detected!("avx512f")),
            (SimdIsa::Avx2, avx2::supported()),
            (SimdIsa::Neon, false),
        ] {
            check_swiglu(isa, supported);
        }
    }

    fn check_swiglu(isa: SimdIsa, supported: bool) {
        let mut gate = vec![1.; 2056];
        let up = vec![2.; 2056];
        assert!(!swiglu_in_place_for(isa, &mut gate, &up[..2055]));
        assert!(!swiglu_in_place_for(isa, &mut gate[..2047], &up[..2047]));
        assert_eq!(gate, vec![1.; 2056]);
        if !supported || !available() {
            assert!(!swiglu_in_place_for(isa, &mut gate, &up));
            assert_eq!(gate, vec![1.; 2056]);
            return;
        }
        let special = [
            0.,
            -0.,
            f32::from_bits(1),
            -f32::MIN_POSITIVE,
            80.,
            -80.,
            80f32.next_up(),
            (-80f32).next_down(),
            90.,
            -105.,
            f32::MAX,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NAN,
        ];
        // Cover every remainder for both 16- and 32-element groups,
        // with sentinels on both sides of the unaligned input.
        let source: Vec<_> = (0..2081)
            .map(|i| {
                if i % 29 < special.len() {
                    special[i % 29]
                } else {
                    (i % 997) as f32 * 0.164 - 82.
                }
            })
            .collect();
        gate.resize(source.len(), 0.);
        let up: Vec<_> = (0..source.len())
            .map(|i| (i % 31) as f32 * 0.25 - 3.)
            .collect();
        for n in 2048..2080 {
            gate.copy_from_slice(&source);
            assert!(swiglu_in_place_for(isa, &mut gate[1..=n], &up[1..=n]));
            assert_eq!(gate[0].to_bits(), source[0].to_bits());
            assert_eq!(gate[n + 1].to_bits(), source[n + 1].to_bits());
            for i in 1..=n {
                let g = source[i];
                let reference = g / (1. + (-g).exp()) * up[i];
                assert!(
                    gate[i].to_bits() == reference.to_bits()
                        || gate[i].is_nan() && reference.is_nan()
                );
            }
        }
    }

    // Below 2^-27 exp(x) rounds to 1 with substantial margin. The regular
    // host checks also cover the first block of the scalar fallback range.
    const REDUCED: std::ops::RangeInclusive<u32> = 0x3200_0000..=0x42a0_0000;

    #[test]
    #[ignore = "release-only exhaustive comparison with the local glibc expf"]
    fn scan_ordered_exp_inputs() {
        assert!(
            is_x86_feature_detected!("avx512f") && available(),
            "eligible host required"
        );
        scan(SimdIsa::Avx512, REDUCED);
    }

    #[test]
    #[ignore = "release-only exhaustive comparison with the local glibc expf"]
    fn scan_avx2_exp_inputs() {
        assert!(avx2::supported() && available(), "eligible host required");
        scan(SimdIsa::Avx2, REDUCED);
    }

    #[test]
    #[ignore = "manual release check of every f32 bit pattern on both x86 paths"]
    fn all_f32_exp_patterns() {
        assert!(
            is_x86_feature_detected!("avx512f") && avx2::supported() && available(),
            "eligible host required"
        );
        for isa in [SimdIsa::Avx2, SimdIsa::Avx512] {
            scan(isa, 0..=0x7fff_ffff);
        }
    }

    fn scan(isa: SimdIsa, magnitudes: std::ops::RangeInclusive<u32>) {
        let mut values = [0.; 8192];
        for sign in [0, 1 << 31] {
            for start in magnitudes.clone().step_by(values.len()) {
                for (i, x) in values.iter_mut().enumerate() {
                    *x = f32::from_bits(sign | (start + i as u32));
                }
                check(&mut values, isa);
            }
        }
    }
}
