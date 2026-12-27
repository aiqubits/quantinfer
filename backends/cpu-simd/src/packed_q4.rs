//! Four independent input rows share each decoded native Q4_0 block.
//! Accumulate in ascending input-channel order, without FMA or reassociation.

use super::SimdIsa;
use quantinfer_core::PackedQ4_0Block;

#[derive(Clone, Copy)]
pub struct PackedQ4Rows(unsafe fn(&[f32], &[PackedQ4_0Block], &mut [f32]));

impl PackedQ4Rows {
    pub fn for_isa(isa: SimdIsa) -> Option<Self> {
        match isa {
            #[cfg(target_arch = "x86_64")]
            SimdIsa::Avx2 if std::arch::is_x86_feature_detected!("avx2") => Some(Self(x86::avx2)),
            #[cfg(target_arch = "x86_64")]
            SimdIsa::Avx512 if std::arch::is_x86_feature_detected!("avx512f") => {
                Some(Self(x86::avx512))
            }
            _ => None,
        }
    }

    /// Compute four contiguous rows of [4, inner] x [inner, columns].
    /// The output width must be a multiple of 32. The result overwrites output.
    pub fn apply(self, input: &[f32], blocks: &[PackedQ4_0Block], output: &mut [f32]) {
        assert!(!input.is_empty() && input.len().is_multiple_of(4));
        assert!(!output.is_empty() && output.len().is_multiple_of(4 * 32));
        assert_eq!(
            (input.len() / 4).checked_mul(output.len() / (4 * 32)),
            Some(blocks.len())
        );
        // SAFETY: the constructor checks the ISA. Complete rows and blocks
        // were checked above, and no output aliases either input.
        unsafe { (self.0)(input, blocks, output) }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::PackedQ4_0Block;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn avx512(input: &[f32], blocks: &[PackedQ4_0Block], output: &mut [f32]) {
        let inner = input.len() / 4;
        let columns = output.len() / 4;
        let stride = columns / 32;
        for col in 0..stride {
            let mut low = [_mm512_setzero_ps(); 4];
            let mut high = low;
            for k in 0..inner {
                let block = &blocks[k * stride + col];
                // SAFETY: the packed field has exactly 16 bytes. An unaligned
                // load preserves low (channels 0..16) and high (16..32) codes.
                let bytes = unsafe { _mm_loadu_si128(block.values.as_ptr().cast()) };
                let codes = _mm512_cvtepu8_epi32(bytes);
                let scale = _mm512_set1_ps(block.scale);
                let weights = |x| {
                    _mm512_mul_ps(
                        scale,
                        _mm512_sub_ps(_mm512_cvtepi32_ps(x), _mm512_set1_ps(8.0)),
                    )
                };
                let a = weights(_mm512_and_si512(codes, _mm512_set1_epi32(15)));
                let b = weights(_mm512_srli_epi32::<4>(codes));
                for r in 0..4 {
                    let left = _mm512_set1_ps(input[r * inner + k]);
                    low[r] = _mm512_add_ps(low[r], _mm512_mul_ps(left, a));
                    high[r] = _mm512_add_ps(high[r], _mm512_mul_ps(left, b));
                }
            }
            for r in 0..4 {
                let start = r * columns + col * 32;
                // SAFETY: each aligned-width row has stride complete blocks.
                unsafe {
                    _mm512_storeu_ps(output.as_mut_ptr().add(start), low[r]);
                    _mm512_storeu_ps(output.as_mut_ptr().add(start + 16), high[r]);
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn avx2(input: &[f32], blocks: &[PackedQ4_0Block], output: &mut [f32]) {
        let inner = input.len() / 4;
        let columns = output.len() / 4;
        let stride = columns / 32;
        for col in 0..stride {
            // Eight bytes encode two eight-lane vectors. Keep eight independent
            // sums live per half block to fit in the AVX2 register file.
            for offset in [0, 8] {
                let mut low = [_mm256_setzero_ps(); 4];
                let mut high = low;
                for k in 0..inner {
                    let block = &blocks[k * stride + col];
                    // SAFETY: offset is 0 or 8 in a 16-byte field.
                    let bytes =
                        unsafe { _mm_loadl_epi64(block.values.as_ptr().add(offset).cast()) };
                    let codes = _mm256_cvtepu8_epi32(bytes);
                    let scale = _mm256_set1_ps(block.scale);
                    let weights = |x| {
                        _mm256_mul_ps(
                            scale,
                            _mm256_sub_ps(_mm256_cvtepi32_ps(x), _mm256_set1_ps(8.0)),
                        )
                    };
                    let a = weights(_mm256_and_si256(codes, _mm256_set1_epi32(15)));
                    let b = weights(_mm256_srli_epi32::<4>(codes));
                    for r in 0..4 {
                        let left = _mm256_set1_ps(input[r * inner + k]);
                        low[r] = _mm256_add_ps(low[r], _mm256_mul_ps(left, a));
                        high[r] = _mm256_add_ps(high[r], _mm256_mul_ps(left, b));
                    }
                }
                for r in 0..4 {
                    let start = r * columns + col * 32 + offset;
                    // SAFETY: each pair writes lanes within the same 32-wide block.
                    unsafe {
                        _mm256_storeu_ps(output.as_mut_ptr().add(start), low[r]);
                        _mm256_storeu_ps(output.as_mut_ptr().add(start + 16), high[r]);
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
    fn checked_tile_rejects_bad_dimensions_before_simd() {
        for isa in [SimdIsa::Avx2, SimdIsa::Avx512] {
            let Some(kernel) = PackedQ4Rows::for_isa(isa) else {
                continue;
            };
            let block = PackedQ4_0Block {
                scale: 1.,
                values: [0x17; 16],
            };
            for (inputs, outputs, count) in [
                (3, 128, 1),
                (8, 128, 1),
                (4, 127, 1),
                (4, 0, 0),
                (0, 128, 0),
                (4, 256, 1),
            ] {
                assert!(std::panic::catch_unwind(|| {
                    kernel.apply(
                        &vec![1.; inputs],
                        &vec![block.clone(); count],
                        &mut vec![0.; outputs],
                    )
                })
                .is_err());
            }
        }
    }
}
