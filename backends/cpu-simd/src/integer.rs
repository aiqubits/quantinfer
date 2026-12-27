//! Direct output-row products with symmetric dynamic activations. The native
//! QIF axis is different. Callers must explicitly select this lossy path.
use super::ActivationQ8;
use quantinfer_core::{Q4KBlock, Q5KBlock, Q6KBlock, Q8_0Block};

#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
#[derive(Clone, Debug)]
pub struct ActivationQ8K {
    bytes: [i8; 256],
    sums: [i16; 16],
    scale: f32,
}

impl ActivationQ8K {
    pub fn quantize(x: &[f32; 256]) -> Option<Self> {
        let (bytes, scale) = crate::activation::quantize(x)?;
        Some(Self::pack(bytes, scale))
    }

    /// Quantize a projection input once before reusing it over output rows.
    pub fn quantize_blocks(isa: crate::SimdIsa, rows: &[[f32; 256]]) -> Option<Vec<Self>> {
        crate::activation::batch(isa, rows, Self::pack)
    }

    fn pack(bytes: [i8; 256], scale: f32) -> Self {
        let sums = std::array::from_fn(|i| {
            bytes[i * 16..i * 16 + 16]
                .iter()
                .map(|&q| i16::from(q))
                .sum()
        });
        Self { bytes, sums, scale }
    }
}

type Product<A, W> = unsafe fn(&[A], &[W]) -> f32;

#[derive(Clone, Copy, Debug)]
pub struct IntegerDot {
    q4: Product<ActivationQ8K, Q4KBlock>,
    q5: Product<ActivationQ8K, Q5KBlock>,
    q6: Product<ActivationQ8K, Q6KBlock>,
    q8: Product<ActivationQ8, Q8_0Block>,
}

macro_rules! checked_product {
    ($name:ident,$a:ty,$w:ty) => {
        pub fn $name(&self, x: &[$a], w: &[$w]) -> f32 {
            assert_eq!(x.len(), w.len());
            // SAFETY: construction checks AVX2. Both buffers have one
            // complete block per iteration, with no partial tail.
            unsafe { (self.$name)(x, w) }
        }
    };
}

impl IntegerDot {
    pub fn avx2() -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            return Some(Self {
                q4: x86::q4,
                q5: x86::q5,
                q6: x86::q6,
                q8: x86::q8,
            });
        }
        None
    }
    checked_product!(q4, ActivationQ8K, Q4KBlock);
    checked_product!(q5, ActivationQ8K, Q5KBlock);
    checked_product!(q6, ActivationQ8K, Q6KBlock);
    checked_product!(q8, ActivationQ8, Q8_0Block);
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    fn sum(x: __m256i) -> i32 {
        let half = _mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256::<1>(x));
        let pair = _mm_add_epi32(half, _mm_shuffle_epi32::<0x4e>(half));
        _mm_cvtsi128_si32(_mm_add_epi32(pair, _mm_shuffle_epi32::<0xb1>(pair)))
    }

    #[target_feature(enable = "avx2")]
    fn load(bytes: &[u8; 32]) -> __m256i {
        // SAFETY: unaligned load of exactly one complete 32-byte row.
        unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) }
    }

    #[target_feature(enable = "avx2")]
    fn load_signed(bytes: &[i8; 32]) -> __m256i {
        // SAFETY: unaligned load of exactly one complete 32-byte row.
        unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) }
    }

    #[target_feature(enable = "avx2")]
    fn signed_pairs(w: __m256i, x: __m256i) -> __m256i {
        // The unsigned magnitude may be 128. Activations exclude -128,
        // so sign transfer is exact and 2*128*127 fits signed i16.
        _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w))
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn q8(x: &[ActivationQ8], w: &[Q8_0Block]) -> f32 {
        let mut result = 0.;
        for (a, b) in x.iter().zip(w) {
            let pairs = signed_pairs(load_signed(&b.values), load_signed(&a.bytes));
            let dot = sum(_mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
            result += (a.scale * b.scale) * dot as f32;
        }
        result
    }

    #[target_feature(enable = "avx2")]
    fn affine(
        a: &ActivationQ8K,
        scales: &[u8; 12],
        low: &[u8; 128],
        high: Option<&[u8; 32]>,
    ) -> (i32, i32) {
        let mut total = _mm256_setzero_si256();
        let mut correction = 0;
        let high = high.map(|bytes| load(bytes));
        let mask = _mm256_set1_epi8(15);
        for (g, chunk) in a.bytes.as_chunks::<32>().0.iter().enumerate() {
            let (s, m) = if g < 4 {
                (scales[g] & 63, scales[g + 4] & 63)
            } else {
                (
                    (scales[g + 4] & 15) | ((scales[g - 4] >> 6) << 4),
                    (scales[g + 4] >> 4) | ((scales[g] >> 6) << 4),
                )
            };
            let packed = load(&low.as_chunks::<32>().0[g / 2]);
            let mut codes = _mm256_and_si256(
                if g % 2 == 0 {
                    packed
                } else {
                    _mm256_srli_epi16::<4>(packed)
                },
                mask,
            );
            if let Some(bits) = high {
                let flag = _mm256_set1_epi8((1u8 << g) as i8);
                let present = _mm256_cmpeq_epi8(_mm256_and_si256(bits, flag), flag);
                codes = _mm256_or_si256(codes, _mm256_and_si256(present, _mm256_set1_epi8(16)));
            }
            // Q5_K uses at most 31*127*2 per signed i16 pair.
            let pairs = _mm256_maddubs_epi16(codes, load_signed(chunk));
            total = _mm256_add_epi32(
                total,
                _mm256_madd_epi16(pairs, _mm256_set1_epi16(i16::from(s))),
            );
            correction += i32::from(m) * i32::from(a.sums[2 * g] + a.sums[2 * g + 1]);
        }
        (sum(total), correction)
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn q4(x: &[ActivationQ8K], w: &[Q4KBlock]) -> f32 {
        let mut result = 0.;
        for (a, b) in x.iter().zip(w) {
            let (weighted, mins) = affine(a, &b.scales, &b.values, None);
            result += a.scale * (b.scale * weighted as f32 - b.min_scale * mins as f32);
        }
        result
    }
    #[target_feature(enable = "avx2")]
    pub(super) fn q5(x: &[ActivationQ8K], w: &[Q5KBlock]) -> f32 {
        let mut result = 0.;
        for (a, b) in x.iter().zip(w) {
            let (weighted, mins) = affine(a, &b.scales, &b.values, Some(&b.high_bits));
            result += a.scale * (b.scale * weighted as f32 - b.min_scale * mins as f32);
        }
        result
    }
    #[target_feature(enable = "avx2")]
    pub(super) fn q6(x: &[ActivationQ8K], w: &[Q6KBlock]) -> f32 {
        let mut result = 0.;
        for (a, b) in x.iter().zip(w) {
            let mut acc = _mm256_setzero_si256();
            for (i, chunk) in a.bytes.as_chunks::<32>().0.iter().enumerate() {
                let low = load(&b.low_bits.as_chunks::<32>().0[i / 4 * 2 + i % 2]);
                let low = if i % 4 < 2 {
                    low
                } else {
                    _mm256_srli_epi16::<4>(low)
                };
                let high = load(&b.high_bits.as_chunks::<32>().0[i / 4]);
                let high = _mm256_srl_epi16(high, _mm_cvtsi32_si128((i % 4 * 2) as i32));
                let code = _mm256_or_si256(
                    _mm256_and_si256(low, _mm256_set1_epi8(15)),
                    _mm256_and_si256(_mm256_slli_epi16::<4>(high), _mm256_set1_epi8(48)),
                );
                let signed = _mm256_sub_epi8(code, _mm256_set1_epi8(32));
                let pairs = signed_pairs(signed, load_signed(chunk));
                let scale = _mm256_set_m128i(
                    _mm_set1_epi16(i16::from(b.scales[2 * i + 1])),
                    _mm_set1_epi16(i16::from(b.scales[2 * i])),
                );
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, scale));
            }
            result += (a.scale * b.scale) * sum(acc) as f32;
        }
        result
    }
}

#[cfg(test)]
mod activation_tests {
    use super::*;
    use crate::SimdIsa;

    #[test]
    fn batched_activation_corrections_match_per_block_quantization() {
        let mut seed = 4621u32;
        let input: Vec<[f32; 256]> = (0..133)
            .map(|i| {
                std::array::from_fn(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    if i % 19 == 0 {
                        0.
                    } else {
                        seed as i32 as f32 * 1e-8
                    }
                })
            })
            .collect();
        for isa in [SimdIsa::Avx2, SimdIsa::Avx512] {
            let wide = ActivationQ8K::quantize_blocks(isa, &input).unwrap();
            assert_eq!(wide.len(), input.len());
            for (block, row) in wide.iter().zip(&input) {
                let expected = ActivationQ8K::quantize(row).unwrap();
                assert_eq!(block.bytes, expected.bytes);
                assert_eq!(block.sums, expected.sums);
                assert_eq!(block.scale.to_bits(), expected.scale.to_bits());
            }
            let rows = input.as_flattened().as_chunks::<32>().0;
            let short = ActivationQ8::quantize_blocks(isa, rows).unwrap();
            assert_eq!(short.len(), rows.len());
            for (block, row) in short.iter().zip(rows) {
                let expected = ActivationQ8::quantize(row).unwrap();
                assert_eq!(block.bytes, expected.bytes);
                assert_eq!(block.correction, expected.correction);
                assert_eq!(block.scale.to_bits(), expected.scale.to_bits());
            }
        }
    }

    #[test]
    #[ignore = "single-core paired projection input quantization probe"]
    fn activation_quantize_probe() {
        fn measure<const N: usize, A>(
            single: fn(&[f32; N]) -> Option<A>,
            batch: impl Fn(SimdIsa, &[[f32; N]]) -> Option<Vec<A>>,
        ) {
            for floats in [1024, 26 * 1024, 128 * 1024, 128 * 3072] {
                let rows: Vec<[f32; N]> = (0..floats / N)
                    .map(|r| std::array::from_fn(|i| ((r * 59 + i * 7) % 193) as f32 / 11. - 7.))
                    .collect();
                let mut times = [[0.; 15]; 2];
                let repeat = (262144 / floats).max(1);
                for pair in 0..=15 {
                    for i in [pair % 2, 1 - pair % 2] {
                        let start = std::time::Instant::now();
                        for _ in 0..repeat {
                            let x = std::hint::black_box(&rows);
                            let output = if i == 0 {
                                x.iter().map(single).collect::<Option<Vec<_>>>()
                            } else {
                                batch(SimdIsa::Avx512, x)
                            };
                            std::hint::black_box(output.unwrap());
                        }
                        if pair > 0 {
                            times[i][pair - 1] =
                                start.elapsed().as_secs_f64() * 1e6 / repeat as f64;
                        }
                    }
                }
                let mut ratios: [f64; 15] = std::array::from_fn(|i| times[1][i] / times[0][i]);
                ratios.sort_by(f64::total_cmp);
                for t in &mut times {
                    t.sort_by(f64::total_cmp);
                }
                eprintln!(
                    "activation block={N} floats={floats} single={:.2} batch={:.2} us paired={:.3}",
                    times[0][7], times[1][7], ratios[7]
                );
            }
        }
        measure(ActivationQ8::quantize, ActivationQ8::quantize_blocks);
        measure(ActivationQ8K::quantize, ActivationQ8K::quantize_blocks);
    }
}
