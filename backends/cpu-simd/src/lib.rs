//! Runtime-checked SIMD kernels for the CPU backend.

#![forbid(unsafe_op_in_unsafe_fn)]

#[cfg(all(feature = "amx", target_os = "linux", target_arch = "x86_64"))]
mod amx;
#[cfg(all(feature = "amx", target_os = "linux", target_arch = "x86_64"))]
pub use amx::{amx_int8_available, amx_output_panel, amx_panel};

mod decode;
pub use decode::GqaDecode;

#[cfg(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"))]
mod ordered_exp;
#[cfg(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"))]
pub use ordered_exp::{swiglu_in_place, swiglu_in_place_for};

#[cfg(target_arch = "x86_64")]
mod fp_env;
mod gqa;
pub use gqa::{
    gqa_online, gqa_online_avx2, gqa_prefill_16x8x128, gqa_wide, gqa_with_buffer, gqa_with_scores,
    DenseAttention, KvElement,
};

mod lora;
pub use lora::LoraTile;

mod affine_panels;
pub use affine_panels::{StrictAffineK, StrictQ5K};

mod q6_panels;
pub use q6_panels::StrictQ6K;

mod ordered_k;
pub use ordered_k::{OrderedKRow, OrderedKTile};

mod f32_panels;
pub use f32_panels::F32PanelKernel;

mod float_tiles;
pub use float_tiles::FloatTile;

mod activation;
mod integer;
pub use integer::{ActivationQ8K, AffineQ8K, IntegerDot, KDecode16, KDecoder, KRows32};

mod vnni;
pub use vnni::{ActivationQ8, Q4Q8Dot, VnniDot};

mod norm;
pub use norm::{rms_norm_rope, rms_norm_rope_for_isa, rms_norm_rows, rms_norm_rows_for_isa};

mod tied;
pub use tied::TiedHead;

mod gemv;
pub use gemv::{shared_f32_gemv, PackedQ4Gemv, RowGemv};

mod panels;
pub use panels::PanelKernel;

mod packed_q4;
pub use packed_q4::PackedQ4Rows;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdIsa {
    Avx2,
    Avx512,
    Neon,
}

type ScaledAddFn = unsafe fn(&mut [f32], &[f32], f32);

#[derive(Debug, Clone, Copy)]
pub struct ScaledAdd(ScaledAddFn);

impl ScaledAdd {
    pub fn for_isa(isa: SimdIsa) -> Option<Self> {
        match isa {
            #[cfg(target_arch = "x86_64")]
            SimdIsa::Avx2 if std::arch::is_x86_feature_detected!("avx2") => Some(Self(x86::avx2)),
            #[cfg(target_arch = "x86_64")]
            SimdIsa::Avx512 if std::arch::is_x86_feature_detected!("avx512f") => {
                Some(Self(x86::avx512))
            }
            #[cfg(target_arch = "aarch64")]
            SimdIsa::Neon if std::arch::is_aarch64_feature_detected!("neon") => {
                Some(Self(arm::neon))
            }
            _ => None,
        }
    }

    /// Add the scaled input to the output. The two slices must have equal lengths.
    pub fn apply(self, output: &mut [f32], input: &[f32], factor: f32) {
        assert_eq!(output.len(), input.len());
        // SAFETY: The constructor checks CPU support and the slices have equal lengths.
        unsafe { (self.0)(output, input, factor) }
    }
}

type Q8AddFn = unsafe fn(&mut [f32; 32], f32, f32, &[i8; 32]);
type Q4AddFn = unsafe fn(&mut [f32; 32], f32, f32, &[u8; 32]);

/// Contiguous output-channel updates for native row-major Q8_0/Q4_0.
/// Multiplication and addition order matches the scalar reference (no FMA).
#[derive(Debug, Clone, Copy)]
pub struct QuantizedAdd {
    q8: Q8AddFn,
    q4: Q4AddFn,
}

impl QuantizedAdd {
    pub fn for_isa(isa: SimdIsa) -> Option<Self> {
        match isa {
            #[cfg(target_arch = "x86_64")]
            SimdIsa::Avx2 if std::arch::is_x86_feature_detected!("avx2") => Some(Self {
                q8: x86::q8_add_avx2,
                q4: x86::q4_add_avx2,
            }),
            #[cfg(target_arch = "x86_64")]
            SimdIsa::Avx512 if std::arch::is_x86_feature_detected!("avx512f") => Some(Self {
                q8: x86::q8_add_avx512,
                q4: x86::q4_add_avx512,
            }),
            _ => None,
        }
    }

    pub fn q8(self, output: &mut [f32; 32], left: f32, scale: f32, values: &[i8; 32]) {
        // SAFETY: ISA checked by constructor; all arrays contain 32 values.
        unsafe { (self.q8)(output, left, scale, values) }
    }

    pub fn q4(self, output: &mut [f32; 32], left: f32, scale: f32, values: &[u8; 32]) {
        // SAFETY: ISA checked by constructor; all arrays contain 32 values.
        unsafe { (self.q4)(output, left, scale, values) }
    }
}

type Q8DotFn = unsafe fn(&[f32; 32], f32, &[i8; 32]) -> f32;
type Q4DotFn = unsafe fn(&[f32; 32], f32, &[u8; 32]) -> f32;

/// Dot product for one bounded, decoded K-quant block. No full weight matrix
/// is materialized. Only x86 implementations are currently provided.
#[derive(Debug, Clone, Copy)]
pub struct DecodedKDot(unsafe fn(f32, &[f32; 256], &[f32; 256]) -> f32);

impl DecodedKDot {
    pub fn for_isa(isa: SimdIsa) -> Option<Self> {
        match isa {
            #[cfg(target_arch = "x86_64")]
            SimdIsa::Avx2 if std::arch::is_x86_feature_detected!("avx2") => {
                Some(Self(x86::decoded_k_avx2))
            }
            #[cfg(target_arch = "x86_64")]
            SimdIsa::Avx512 if std::arch::is_x86_feature_detected!("avx512f") => {
                Some(Self(x86::decoded_k_avx512))
            }
            _ => None,
        }
    }

    pub fn apply(self, initial: f32, input: &[f32; 256], weights: &[f32; 256]) -> f32 {
        // SAFETY: constructor checks the ISA; both arrays contain 256 values.
        unsafe { (self.0)(initial, input, weights) }
    }
}

/// SIMD dot products for the block layouts used by GGML output-row weights.
/// The constructor performs runtime ISA detection; callers can keep the
/// scalar kernel as the fallback when an ISA is unavailable.
/// The x86 paths share a fixed 32-product pairwise tree, independent of width.
#[derive(Debug, Clone, Copy)]
pub struct QuantizedDot {
    q8: Q8DotFn,
    q4: Q4DotFn,
}

impl QuantizedDot {
    pub fn for_isa(isa: SimdIsa) -> Option<Self> {
        match isa {
            #[cfg(target_arch = "x86_64")]
            SimdIsa::Avx2 if std::arch::is_x86_feature_detected!("avx2") => Some(Self {
                q8: x86::q8_avx2,
                q4: x86::q4_avx2,
            }),
            #[cfg(target_arch = "x86_64")]
            SimdIsa::Avx512 if std::arch::is_x86_feature_detected!("avx512f") => Some(Self {
                q8: x86::q8_avx512,
                q4: x86::q4_avx512,
            }),
            #[cfg(target_arch = "aarch64")]
            SimdIsa::Neon if std::arch::is_aarch64_feature_detected!("neon") => Some(Self {
                q8: arm::q8_neon,
                q4: arm::q4_neon,
            }),
            _ => None,
        }
    }

    pub fn q8(self, input: &[f32; 32], scale: f32, values: &[i8; 32]) -> f32 {
        // SAFETY: the constructor checks the target ISA and all block arrays
        // are fixed at 32 elements.
        unsafe { (self.q8)(input, scale, values) }
    }

    pub fn q4(self, input: &[f32; 32], scale: f32, values: &[u8; 32]) -> f32 {
        // SAFETY: the constructor checks the target ISA and all block arrays
        // are fixed at 32 elements.
        unsafe { (self.q4)(input, scale, values) }
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
fn scalar_tail(output: &mut [f32], input: &[f32], factor: f32) {
    for (out, &value) in output.iter_mut().zip(input) {
        *out += factor * value;
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn decoded_k_avx2(
        mut sum: f32,
        input: &[f32; 256],
        weights: &[f32; 256],
    ) -> f32 {
        for index in (0..256).step_by(8) {
            // SAFETY: fixed-size arrays; each iteration accesses eight values.
            let mut products = [0.0; 8];
            unsafe {
                let left = _mm256_loadu_ps(input.as_ptr().add(index));
                let right = _mm256_loadu_ps(weights.as_ptr().add(index));
                _mm256_storeu_ps(products.as_mut_ptr(), _mm256_mul_ps(left, right));
            }
            // Preserve the scalar order, including the accumulator from previous
            // blocks. Larger KV values amplify even small lane-reduction changes.
            for value in products {
                sum += value;
            }
        }
        sum
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn decoded_k_avx512(
        mut sum: f32,
        input: &[f32; 256],
        weights: &[f32; 256],
    ) -> f32 {
        for index in (0..256).step_by(16) {
            // SAFETY: fixed-size arrays; each iteration accesses sixteen values.
            let mut products = [0.0; 16];
            unsafe {
                let left = _mm512_loadu_ps(input.as_ptr().add(index));
                let right = _mm512_loadu_ps(weights.as_ptr().add(index));
                _mm512_storeu_ps(products.as_mut_ptr(), _mm512_mul_ps(left, right));
            }
            for value in products {
                sum += value;
            }
        }
        sum
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn q8_add_avx2(
        output: &mut [f32; 32],
        left: f32,
        scale: f32,
        values: &[i8; 32],
    ) {
        let factors = _mm256_set1_ps(left);
        let scales = _mm256_set1_ps(scale);
        for index in (0..32).step_by(8) {
            // SAFETY: fixed 32-element arrays; each iteration accesses 8 elements.
            unsafe {
                let codes = _mm_loadl_epi64(values.as_ptr().add(index).cast());
                let weights =
                    _mm256_mul_ps(scales, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(codes)));
                let previous = _mm256_loadu_ps(output.as_ptr().add(index));
                let result = _mm256_add_ps(previous, _mm256_mul_ps(factors, weights));
                _mm256_storeu_ps(output.as_mut_ptr().add(index), result);
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn q8_add_avx512(
        output: &mut [f32; 32],
        left: f32,
        scale: f32,
        values: &[i8; 32],
    ) {
        let factors = _mm512_set1_ps(left);
        let scales = _mm512_set1_ps(scale);
        for index in (0..32).step_by(16) {
            // SAFETY: fixed 32-element arrays; each iteration accesses 16 elements.
            unsafe {
                let codes = _mm_loadu_si128(values.as_ptr().add(index).cast());
                let weights =
                    _mm512_mul_ps(scales, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(codes)));
                let previous = _mm512_loadu_ps(output.as_ptr().add(index));
                let result = _mm512_add_ps(previous, _mm512_mul_ps(factors, weights));
                _mm512_storeu_ps(output.as_mut_ptr().add(index), result);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn q4_add_avx2(
        output: &mut [f32; 32],
        left: f32,
        scale: f32,
        values: &[u8; 32],
    ) {
        let factors = _mm256_set1_ps(left);
        let scales = _mm256_set1_ps(scale);
        for index in (0..32).step_by(8) {
            // SAFETY: fixed 32-element arrays; each iteration accesses 8 elements.
            unsafe {
                let codes = _mm_loadl_epi64(values.as_ptr().add(index).cast());
                let weights = _mm256_mul_ps(
                    scales,
                    _mm256_sub_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(codes)),
                        _mm256_set1_ps(8.0),
                    ),
                );
                let previous = _mm256_loadu_ps(output.as_ptr().add(index));
                let result = _mm256_add_ps(previous, _mm256_mul_ps(factors, weights));
                _mm256_storeu_ps(output.as_mut_ptr().add(index), result);
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn q4_add_avx512(
        output: &mut [f32; 32],
        left: f32,
        scale: f32,
        values: &[u8; 32],
    ) {
        let factors = _mm512_set1_ps(left);
        let scales = _mm512_set1_ps(scale);
        for index in (0..32).step_by(16) {
            // SAFETY: fixed 32-element arrays; each iteration accesses 16 elements.
            unsafe {
                let codes = _mm_loadu_si128(values.as_ptr().add(index).cast());
                let weights = _mm512_mul_ps(
                    scales,
                    _mm512_sub_ps(
                        _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(codes)),
                        _mm512_set1_ps(8.0),
                    ),
                );
                let previous = _mm512_loadu_ps(output.as_ptr().add(index));
                let result = _mm512_add_ps(previous, _mm512_mul_ps(factors, weights));
                _mm512_storeu_ps(output.as_mut_ptr().add(index), result);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn q8_avx2(input: &[f32; 32], scale: f32, values: &[i8; 32]) -> f32 {
        let mut sums = [_mm256_setzero_ps(); 2];
        for start in [0, 16] {
            for (lane, sum) in sums.iter_mut().enumerate() {
                let index = start + lane * 8;
                // SAFETY: each slice has 32 elements and index advances by eight.
                let lhs = unsafe { _mm256_loadu_ps(input.as_ptr().add(index)) };
                let codes = unsafe { _mm_loadl_epi64(values.as_ptr().add(index).cast()) };
                let codes = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(codes));
                *sum = _mm256_add_ps(*sum, _mm256_mul_ps(lhs, codes));
            }
        }
        // SAFETY: this function is compiled with AVX2 and receives a valid
        // accumulator produced by the AVX2 loop above.
        unsafe { horizontal_sum_avx2(_mm256_add_ps(sums[0], sums[1])) * scale }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn q4_avx2(input: &[f32; 32], scale: f32, values: &[u8; 32]) -> f32 {
        let mut sums = [_mm256_setzero_ps(); 2];
        let offset = _mm256_set1_ps(8.0);
        // Preserve the same 16-lane tree as AVX512: pair positions i/i+16
        // before reducing lanes. Four sequential 8-lane updates differ.
        for start in [0, 16] {
            for (lane, sum) in sums.iter_mut().enumerate() {
                let index = start + lane * 8;
                // SAFETY: each slice has 32 elements and index advances by eight.
                let lhs = unsafe { _mm256_loadu_ps(input.as_ptr().add(index)) };
                let codes = unsafe { _mm_loadl_epi64(values.as_ptr().add(index).cast()) };
                let codes = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(codes)), offset);
                *sum = _mm256_add_ps(*sum, _mm256_mul_ps(lhs, codes));
            }
        }
        // SAFETY: this function is compiled with AVX2 and receives a valid
        // accumulator produced by the AVX2 loop above.
        unsafe { horizontal_sum_avx2(_mm256_add_ps(sums[0], sums[1])) * scale }
    }

    #[inline]
    unsafe fn horizontal_sum_avx2(value: __m256) -> f32 {
        // SAFETY: the caller guarantees AVX2; each intrinsic operates on the
        // local register value and does not access memory.
        unsafe {
            let high = _mm256_extractf128_ps(value, 1);
            let low = _mm256_castps256_ps128(value);
            let sum = _mm_add_ps(low, high);
            let sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
            let sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
            _mm_cvtss_f32(sum)
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn horizontal_sum_avx512(value: __m512) -> f32 {
        // SAFETY: AVX512F is enabled; casts/extraction touch registers only.
        // Spell out the tree rather than using an unordered reduction intrinsic.
        unsafe {
            let low = _mm512_castps512_ps256(value);
            let high = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(value)));
            horizontal_sum_avx2(_mm256_add_ps(low, high))
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn avx2(output: &mut [f32], input: &[f32], factor: f32) {
        let (output, output_tail) = output.as_chunks_mut::<8>();
        let (input, input_tail) = input.as_chunks::<8>();
        let factors = _mm256_set1_ps(factor);
        for (out, values) in output.iter_mut().zip(input) {
            // SAFETY: Each input and output array has eight accessible elements.
            unsafe {
                let previous = _mm256_loadu_ps(out.as_ptr());
                let values = _mm256_loadu_ps(values.as_ptr());
                let sum = _mm256_add_ps(previous, _mm256_mul_ps(factors, values));
                _mm256_storeu_ps(out.as_mut_ptr(), sum);
            }
        }
        super::scalar_tail(output_tail, input_tail, factor);
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn avx512(output: &mut [f32], input: &[f32], factor: f32) {
        let (output, output_tail) = output.as_chunks_mut::<16>();
        let (input, input_tail) = input.as_chunks::<16>();
        let factors = _mm512_set1_ps(factor);
        for (out, values) in output.iter_mut().zip(input) {
            // SAFETY: Each input and output array has sixteen accessible elements.
            unsafe {
                let previous = _mm512_loadu_ps(out.as_ptr());
                let values = _mm512_loadu_ps(values.as_ptr());
                let sum = _mm512_add_ps(previous, _mm512_mul_ps(factors, values));
                _mm512_storeu_ps(out.as_mut_ptr(), sum);
            }
        }
        super::scalar_tail(output_tail, input_tail, factor);
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn q8_avx512(input: &[f32; 32], scale: f32, values: &[i8; 32]) -> f32 {
        let mut sum = _mm512_setzero_ps();
        for index in (0..32).step_by(16) {
            // SAFETY: each slice has 32 elements and index advances by sixteen.
            let lhs = unsafe { _mm512_loadu_ps(input.as_ptr().add(index)) };
            let codes = unsafe { _mm_loadu_si128(values.as_ptr().add(index).cast()) };
            let codes = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(codes));
            sum = _mm512_add_ps(sum, _mm512_mul_ps(lhs, codes));
        }
        // SAFETY: this function has the same checked AVX512F feature.
        unsafe { horizontal_sum_avx512(sum) * scale }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn q4_avx512(input: &[f32; 32], scale: f32, values: &[u8; 32]) -> f32 {
        let mut sum = _mm512_setzero_ps();
        let offset = _mm512_set1_ps(8.0);
        for index in (0..32).step_by(16) {
            // SAFETY: each slice has 32 elements and index advances by sixteen.
            let lhs = unsafe { _mm512_loadu_ps(input.as_ptr().add(index)) };
            let codes = unsafe { _mm_loadu_si128(values.as_ptr().add(index).cast()) };
            let codes = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(codes)), offset);
            sum = _mm512_add_ps(sum, _mm512_mul_ps(lhs, codes));
        }
        // SAFETY: this function has the same checked AVX512F feature.
        unsafe { horizontal_sum_avx512(sum) * scale }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn q8_neon(input: &[f32; 32], scale: f32, values: &[i8; 32]) -> f32 {
        let mut sum = vdupq_n_f32(0.0);
        for index in (0..32).step_by(8) {
            // SAFETY: each slice has 32 elements and index advances by eight.
            let lhs_low = unsafe { vld1q_f32(input.as_ptr().add(index)) };
            let lhs_high = unsafe { vld1q_f32(input.as_ptr().add(index + 4)) };
            let codes = unsafe { vld1_s8(values.as_ptr().add(index)) };
            let codes = vmovl_s8(codes);
            let low = vcvtq_f32_s32(vmovl_s16(vget_low_s16(codes)));
            let high = vcvtq_f32_s32(vmovl_s16(vget_high_s16(codes)));
            sum = vaddq_f32(sum, vmulq_f32(lhs_low, low));
            sum = vaddq_f32(sum, vmulq_f32(lhs_high, high));
        }
        (vaddvq_f32(sum)) * scale
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn q4_neon(input: &[f32; 32], scale: f32, values: &[u8; 32]) -> f32 {
        let mut sum = vdupq_n_f32(0.0);
        let offset = vdupq_n_f32(8.0);
        for index in (0..32).step_by(8) {
            // SAFETY: each slice has 32 elements and index advances by eight.
            let lhs_low = unsafe { vld1q_f32(input.as_ptr().add(index)) };
            let lhs_high = unsafe { vld1q_f32(input.as_ptr().add(index + 4)) };
            let codes = unsafe { vld1_u8(values.as_ptr().add(index)) };
            let codes = vmovl_u8(codes);
            let low = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(codes))), offset);
            let high = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(codes))), offset);
            sum = vaddq_f32(sum, vmulq_f32(lhs_low, low));
            sum = vaddq_f32(sum, vmulq_f32(lhs_high, high));
        }
        (vaddvq_f32(sum)) * scale
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon(output: &mut [f32], input: &[f32], factor: f32) {
        let (output, output_tail) = output.as_chunks_mut::<4>();
        let (input, input_tail) = input.as_chunks::<4>();
        let factors = vdupq_n_f32(factor);
        for (out, values) in output.iter_mut().zip(input) {
            // SAFETY: Each input and output array has four accessible elements.
            unsafe {
                let previous = vld1q_f32(out.as_ptr());
                let values = vld1q_f32(values.as_ptr());
                let sum = vaddq_f32(previous, vmulq_f32(factors, values));
                vst1q_f32(out.as_mut_ptr(), sum);
            }
        }
        super::scalar_tail(output_tail, input_tail, factor);
    }
}

#[cfg(test)]
mod tests {
    use super::{DecodedKDot, QuantizedAdd, QuantizedDot, ScaledAdd, SimdIsa};

    #[test]
    fn native_quantized_updates_preserve_scalar_rounding_and_memory_bounds() {
        let q8 = std::array::from_fn(|i| (i as i16 * 7 - 128) as i8);
        let q4 = std::array::from_fn(|i| (i % 16) as u8);
        for isa in [SimdIsa::Avx2, SimdIsa::Avx512, SimdIsa::Neon] {
            let Some(kernel) = QuantizedAdd::for_isa(isa) else {
                continue;
            };
            for scale in [0.037, -0.23, 0.0] {
                let mut q8_actual = [0.13; 34];
                let mut q4_actual = [0.13; 34];
                let mut q8_expected = [0.13; 32];
                let mut q4_expected = [0.13; 32];
                for left in [1.123, -0.347] {
                    kernel.q8(
                        (&mut q8_actual[1..33]).try_into().unwrap(),
                        left,
                        scale,
                        &q8,
                    );
                    kernel.q4(
                        (&mut q4_actual[1..33]).try_into().unwrap(),
                        left,
                        scale,
                        &q4,
                    );
                    for i in 0..32 {
                        q8_expected[i] += left * (scale * f32::from(q8[i]));
                        q4_expected[i] += left * (scale * (f32::from(q4[i]) - 8.0));
                    }
                }
                assert_eq!(q8_actual[1..33], q8_expected, "{isa:?}");
                assert_eq!(q4_actual[1..33], q4_expected, "{isa:?}");
                assert_eq!((q8_actual[0], q8_actual[33]), (0.13, 0.13));
                assert_eq!((q4_actual[0], q4_actual[33]), (0.13, 0.13));
            }
            println!("verified native quantized updates {isa:?}");
        }
    }

    #[test]
    fn available_kernels_match_the_scalar_reference() {
        for isa in [SimdIsa::Avx2, SimdIsa::Avx512, SimdIsa::Neon] {
            let Some(kernel) = ScaledAdd::for_isa(isa) else {
                continue;
            };
            let input: Vec<_> = (0..38).map(|index| index as f32 / 7.0 - 3.0).collect();
            let mut output = [0.1; 39];
            let input = &input[1..];
            let values = &mut output[1..38];
            for factor in [1.123, -0.347] {
                kernel.apply(values, input, factor);
            }
            for (&actual, &value) in values.iter().zip(input) {
                let expected = (0.1 + value * 1.123) + value * -0.347;
                assert_eq!(actual.to_bits(), expected.to_bits(), "{isa:?}");
            }
            assert_eq!((output[0], output[38]), (0.1, 0.1));
            println!("verified {isa:?}");
        }
    }

    #[test]
    fn quantized_dot_matches_scalar_reference() {
        let input: [f32; 32] = std::array::from_fn(|index| index as f32 / 11.0 - 1.5);
        let q8: [i8; 32] = std::array::from_fn(|index| (index as i8 % 17) - 8);
        let q4: [u8; 32] = std::array::from_fn(|index| (index % 16) as u8);
        let expected_q8 = 0.37
            * input
                .iter()
                .zip(q8)
                .map(|(&left, right)| left * f32::from(right))
                .sum::<f32>();
        let expected_q4 = -0.23
            * input
                .iter()
                .zip(q4)
                .map(|(&left, right)| left * (f32::from(right) - 8.0))
                .sum::<f32>();
        for isa in [SimdIsa::Avx2, SimdIsa::Avx512, SimdIsa::Neon] {
            let Some(kernel) = QuantizedDot::for_isa(isa) else {
                continue;
            };
            assert!(
                (kernel.q8(&input, 0.37, &q8) - expected_q8).abs() < 1e-4,
                "{isa:?}"
            );
            assert!(
                (kernel.q4(&input, -0.23, &q4) - expected_q4).abs() < 1e-4,
                "{isa:?}"
            );
        }
    }

    #[test]
    fn x86_quantized_dot_preserves_small_terms_with_one_fixed_tree() {
        let mut input = [0_f32; 32];
        input[0] = 1.;
        input[8] = 2_f32.powi(-25);
        input[16] = -1.;
        input[24] = 2_f32.powi(-25);
        for isa in [SimdIsa::Avx2, SimdIsa::Avx512] {
            let Some(kernel) = QuantizedDot::for_isa(isa) else {
                continue;
            };
            for scale in [1_f32, -0.125, 0.0009765625] {
                let expected = (2_f32.powi(-24) * scale).to_bits();
                assert_eq!(
                    kernel.q4(&input, scale, &[9; 32]).to_bits(),
                    expected,
                    "{isa:?}"
                );
                assert_eq!(
                    kernel.q8(&input, scale, &[1; 32]).to_bits(),
                    expected,
                    "{isa:?}"
                );
            }
            println!("verified fixed Q4/Q8 reduction tree on {isa:?}");
        }
    }

    #[test]
    fn decoded_k_dot_matches_independent_f64_with_unaligned_inputs() {
        for factor in [0.0_f32, 1e-5, 1.0, 1e5] {
            // Offset slices deliberately avoid relying on SIMD alignment.
            let input: [f32; 258] =
                std::array::from_fn(|i| ((i * 37 % 101) as f32 / 17.0 - 3.0) * factor);
            let weights: [f32; 258] =
                std::array::from_fn(|i| ((i * 53 % 127) as f32 / 11.0 - 5.0) * factor);
            let input: &[f32; 256] = input[1..257].try_into().unwrap();
            let weights: &[f32; 256] = weights[1..257].try_into().unwrap();
            let products: Vec<_> = input
                .iter()
                .zip(weights)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .collect();
            let expected: f64 = products.iter().sum();
            let magnitude: f64 = products.iter().map(|p| p.abs()).sum();
            for isa in [SimdIsa::Avx2, SimdIsa::Avx512, SimdIsa::Neon] {
                let Some(dot) = DecodedKDot::for_isa(isa) else {
                    continue;
                };
                let actual = f64::from(dot.apply(0.0, input, weights));
                // Standard accumulation error bound, independent of F32 lane order.
                assert!(
                    (actual - expected).abs()
                        <= 64.0 * f64::from(f32::EPSILON) * magnitude.max(1.0),
                    "{isa:?}"
                );
                let expected = input
                    .iter()
                    .zip(weights)
                    .fold(1.234_f32, |sum, (&a, &b)| sum + a * b);
                assert_eq!(
                    dot.apply(1.234, input, weights).to_bits(),
                    expected.to_bits(),
                    "{isa:?}"
                );
            }
        }
        assert!(DecodedKDot::for_isa(SimdIsa::Neon).is_none());
    }
}
