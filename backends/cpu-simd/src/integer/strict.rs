//! Bounded dequantization for strict GGML and native QIF products. No
//! activation rounding, allocation or change to the downstream reduction.
use crate::SimdIsa;
use quantinfer_core::{Q4KBlock, Q5KBlock, Q6KBlock};

#[cfg(target_arch = "x86_64")]
mod rows;

/// An ordered dot product across sixteen independent output rows.
pub struct KDecode16<B>(unsafe fn(&[f32; 256], [&B; 16], &mut [f32; 16]));

impl<B> KDecode16<B> {
    pub fn accumulate(&self, input: &[f32; 256], weights: [&B; 16], sums: &mut [f32; 16]) {
        // SAFETY: constructors check the ISA and the array types fix the bounds.
        unsafe { (self.0)(input, weights, sums) }
    }
}

type BlockOp<B> = unsafe fn(&B, &mut [f32; 256], f32);

pub struct KDecoder<B> {
    expand: BlockOp<B>,
    add: BlockOp<B>,
}

impl<B> KDecoder<B> {
    pub fn decode(&self, block: &B, out: &mut [f32; 256]) {
        // SAFETY: constructors check all required features.
        unsafe { (self.expand)(block, out, 0.) }
    }

    /// Accumulate one native block without writing expanded weights to scratch.
    /// The multiply and add round separately, in scalar input order.
    pub fn accumulate(&self, block: &B, factor: f32, out: &mut [f32; 256]) {
        // SAFETY: both operators have the same feature requirements and bounds.
        unsafe { (self.add)(block, out, factor) }
    }
}

macro_rules! decoder {
    ($block:ty,$name:ident) => {
        impl KDecode16<$block> {
            pub fn $name(isa: SimdIsa) -> Option<Self> {
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") {
                    match isa {
                        SimdIsa::Avx2 => return Some(Self(rows::narrow::$name)),
                        SimdIsa::Avx512 if std::arch::is_x86_feature_detected!("avx512f") => {
                            return Some(Self(rows::wide::$name));
                        }
                        _ => {}
                    }
                }
                let _ = isa;
                None
            }
        }
        impl KDecoder<$block> {
            pub fn $name(isa: SimdIsa) -> Option<Self> {
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") {
                    match isa {
                        SimdIsa::Avx2 => {
                            return Some(Self {
                                expand: x86::narrow::$name::<false>,
                                add: x86::narrow::$name::<true>,
                            })
                        }
                        SimdIsa::Avx512 if std::arch::is_x86_feature_detected!("avx512f") => {
                            return Some(Self {
                                expand: x86::wide::$name::<false>,
                                add: x86::wide::$name::<true>,
                            })
                        }
                        _ => {}
                    }
                }
                let _ = isa;
                None
            }
        }
    };
}
decoder!(Q4KBlock, q4);
decoder!(Q5KBlock, q5);
decoder!(Q6KBlock, q6);

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::super::x86::{affine_codes, affine_params, load, q6_codes};
    use super::*;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    fn scaled(bytes: __m128i, factor: f32) -> [f32; 8] {
        let values = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
        let mut out = [0.; 8];
        // SAFETY: the result has exactly eight floats.
        unsafe {
            _mm256_storeu_ps(
                out.as_mut_ptr(),
                _mm256_mul_ps(values, _mm256_set1_ps(factor)),
            )
        };
        out
    }

    // Both widths unpack the same 32 codes. Q6_K uses two signed scales
    // and has no subtraction.
    macro_rules! kernels {
        ($module:ident, $isa:literal, $lanes:literal, $set:ident, $extend:ident,
         $float:ident, $mul:ident, $sub:ident, $add:ident, $load:ident, $store:ident) => {
            pub(super) mod $module {
                use super::*;
                #[target_feature(enable=$isa)]
                fn write<const AFFINE: bool, const ADD: bool>(
                    bytes: __m128i,
                    scale: f32,
                    min: f32,
                    factor: f32,
                    dst: &mut [f32; 16],
                ) {
                    for (i, chunk) in dst.as_chunks_mut::<$lanes>().0.iter_mut().enumerate() {
                        let part = if i == 0 {
                            bytes
                        } else {
                            _mm_srli_si128::<8>(bytes)
                        };
                        let v = $mul($set(scale), $float($extend(part)));
                        let v = if AFFINE { $sub(v, $set(min)) } else { v };
                        let v = if ADD {
                            // SAFETY: chunk contains one complete unaligned vector.
                            let prev = unsafe { $load(chunk.as_ptr()) };
                            $add(prev, $mul($set(factor), v))
                        } else {
                            v
                        };
                        // SAFETY: chunk contains one complete unaligned vector.
                        unsafe { $store(chunk.as_mut_ptr(), v) };
                    }
                }

                #[target_feature(enable=$isa)]
                fn affine<const ADD: bool>(
                    s: f32,
                    m: f32,
                    params: &[u8; 12],
                    low: &[u8; 128],
                    high: Option<&[u8; 32]>,
                    out: &mut [f32; 256],
                    factor: f32,
                ) {
                    let (a, b) = affine_params(params);
                    let scales = scaled(a, s);
                    let mins = scaled(b, m);
                    let bits = high.map(|x| load(x));
                    for (g, dst) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                        let codes = affine_codes(low, bits, g);
                        let halves = dst.as_chunks_mut::<16>().0;
                        write::<true, ADD>(
                            _mm256_castsi256_si128(codes),
                            scales[g],
                            mins[g],
                            factor,
                            &mut halves[0],
                        );
                        write::<true, ADD>(
                            _mm256_extracti128_si256::<1>(codes),
                            scales[g],
                            mins[g],
                            factor,
                            &mut halves[1],
                        );
                    }
                }
                #[target_feature(enable=$isa)]
                pub(in super::super) fn q4<const ADD: bool>(
                    b: &Q4KBlock,
                    out: &mut [f32; 256],
                    factor: f32,
                ) {
                    affine::<ADD>(
                        b.scale,
                        b.min_scale,
                        &b.scales,
                        &b.values,
                        None,
                        out,
                        factor,
                    );
                }
                #[target_feature(enable=$isa)]
                pub(in super::super) fn q5<const ADD: bool>(
                    b: &Q5KBlock,
                    out: &mut [f32; 256],
                    factor: f32,
                ) {
                    affine::<ADD>(
                        b.scale,
                        b.min_scale,
                        &b.scales,
                        &b.values,
                        Some(&b.high_bits),
                        out,
                        factor,
                    );
                }
                #[target_feature(enable=$isa)]
                pub(in super::super) fn q6<const ADD: bool>(
                    b: &Q6KBlock,
                    out: &mut [f32; 256],
                    factor: f32,
                ) {
                    for (g, dst) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                        let codes = _mm256_sub_epi8(q6_codes(b, g), _mm256_set1_epi8(32));
                        let halves = dst.as_chunks_mut::<16>().0;
                        write::<false, ADD>(
                            _mm256_castsi256_si128(codes),
                            b.scale * f32::from(b.scales[2 * g]),
                            0.,
                            factor,
                            &mut halves[0],
                        );
                        write::<false, ADD>(
                            _mm256_extracti128_si256::<1>(codes),
                            b.scale * f32::from(b.scales[2 * g + 1]),
                            0.,
                            factor,
                            &mut halves[1],
                        );
                    }
                }
            }
        };
    }
    kernels!(
        narrow,
        "avx2",
        8,
        _mm256_set1_ps,
        _mm256_cvtepi8_epi32,
        _mm256_cvtepi32_ps,
        _mm256_mul_ps,
        _mm256_sub_ps,
        _mm256_add_ps,
        _mm256_loadu_ps,
        _mm256_storeu_ps
    );
    kernels!(
        wide,
        "avx2,avx512f",
        16,
        _mm512_set1_ps,
        _mm512_cvtepi8_epi32,
        _mm512_cvtepi32_ps,
        _mm512_mul_ps,
        _mm512_sub_ps,
        _mm512_add_ps,
        _mm512_loadu_ps,
        _mm512_storeu_ps
    );
}
