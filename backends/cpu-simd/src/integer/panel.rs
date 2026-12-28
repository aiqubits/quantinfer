//! Interleave up to 32 Q8_K rows. Each broadcast weight word serves
//! two AVX-512 VNNI vectors or four AVX2 vectors of signed inputs.
//! Floating block sums retain the original order.
use super::{ActivationQ8K, IntegerDot, Q4KBlock, Q5KBlock, Q6KBlock};

/// A checked K product batch. AVX2 supports local affine products and uniform Q6_K.
/// Shares one temporary activation panel across all outputs and projections.
pub struct KRows32 {
    #[cfg(target_arch = "x86_64")]
    data: [Vec<Packed>; 2],
    #[cfg(target_arch = "x86_64")]
    local: bool,
    #[cfg(target_arch = "x86_64")]
    split: bool,
    #[cfg(target_arch = "x86_64")]
    isa: crate::SimdIsa,
}

macro_rules! product {
    ($name:ident,$weight:ty,$kernel:ident,$local:literal $(,$narrow:ident)?) => {
        pub fn $name(&self, weights: &[$weight]) -> [f32; 32] {
            #[cfg(target_arch = "x86_64")]
            {
                assert_eq!(weights.len(), self.data[0].len());
                assert_eq!(self.local, $local);
                $(if self.isa == crate::SimdIsa::Avx2 {
                    // SAFETY: pack_rows requires an AVX2 IntegerDot. Both
                    // halves contain exactly one panel per weight block.
                    return unsafe { avx2::$narrow(&self.data,weights) };
                })?
                // Uniform Q4/5 panels are VNNI-only. Reject a
                // mismatched AVX2 Q6 panel before entering a wide kernel.
                assert_eq!(self.isa, crate::SimdIsa::Avx512);
                // SAFETY: AVX-512 panels require an AVX-512 VNNI IntegerDot.
                unsafe {
                    if $local && self.split {
                        $kernel::<$local, true>(&self.data, weights)
                    } else {
                        $kernel::<$local, false>(&self.data, weights)
                    }
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = weights;
                unreachable!("K panels are only constructed on x86-64")
            }
        }
    };
}
impl KRows32 {
    /// Full uniform panels that also permit Q4_K and Q5_K (VNNI only).
    pub fn pack(dot: IntegerDot, rows: &[ActivationQ8K]) -> Option<Self> {
        if dot.k_isa() != crate::SimdIsa::Avx512 || !rows.len().is_multiple_of(32) {
            return None;
        }
        Self::pack_rows(dot, rows, rows.len() / 32)
    }

    /// On AVX2, uniform panels are only valid for Q6_K.
    /// Pack 17 to 32 complete rows. Columns for absent rows have zero
    /// bytes and scales. Callers only copy the original number of rows.
    pub fn pack_rows<const N: usize>(
        dot: IntegerDot,
        rows: &[ActivationQ8K<N>],
        stride: usize,
    ) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if (dot.k_isa() == crate::SimdIsa::Avx512 || dot.k_isa() == crate::SimdIsa::Avx2)
            && stride > 0
            && rows.len().is_multiple_of(stride)
            && (17..=32).contains(&(rows.len() / stride))
        {
            let (a, b) = rows.split_at(16 * stride);
            return Some(Self {
                data: [pack(a, stride, dot.k_isa())?, pack(b, stride, dot.k_isa())?],
                local: N != 0,
                // Choose once per panel. Q5_K normally shares one factor
                // across both halves and can add the products before scaling.
                split: N != 0
                    && dot.k_isa() == crate::SimdIsa::Avx512
                    && rows
                        .iter()
                        .any(|a| a.factors.as_chunks::<2>().0.iter().any(|[x, y]| x != y)),
                isa: dot.k_isa(),
            });
        }
        let _ = (dot, rows, stride);
        None
    }

    product!(q4, Q4KBlock, q4, false);
    product!(q5, Q5KBlock, q5, false);
    product!(local_q4, Q4KBlock, q4, true, q4);
    product!(local_q5, Q5KBlock, q5, true, q5);
    product!(q6, Q6KBlock, q6, false, q6);
}

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

// Keep the original 5184 bytes per panel. Sixteen signed inputs times
// the largest local factor fit in i16. Each 16-value half has its own factor.
// Before Q6 bias correction 256 * 127 * 63 * 128 * 8 still fits in i32.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct Packed {
    bytes: [[i32; 16]; 64],
    sums: [[i32; 16]; 16],
    scales: [f32; 16],
}
#[cfg(target_arch = "x86_64")]
fn pack<const N: usize>(
    x: &[ActivationQ8K<N>],
    blocks: usize,
    isa: crate::SimdIsa,
) -> Option<Vec<Packed>> {
    const { assert!(std::mem::size_of::<Packed>() == 5184) };
    let rows = x.len() / blocks;
    let mut packed = Vec::new();
    packed.try_reserve_exact(blocks).ok()?;
    for b in 0..blocks {
        let mut block = Packed {
            bytes: [[0; 16]; 64],
            sums: [[0; 16]; 16],
            scales: [0.; 16],
        };
        for r in 0..rows {
            let a = &x[r * blocks + b];
            if N != 0 && isa == crate::SimdIsa::Avx2 {
                // Accumulate the first and second halves in separate i16
                // lanes so each half can keep its own signed multiplier.
                for (g, group) in a.bytes.as_chunks::<32>().0.iter().enumerate() {
                    for j in 0..8 {
                        let bytes = group.as_chunks::<2>().0;
                        let lo = u16::from_le_bytes(bytes[j].map(|v| v as u8));
                        let hi = u16::from_le_bytes(bytes[8 + j].map(|v| v as u8));
                        block.bytes[g * 8 + j][r] = i32::from(lo) | (i32::from(hi) << 16);
                    }
                }
            } else {
                for (g, word) in a.bytes.as_chunks::<4>().0.iter().enumerate() {
                    block.bytes[g][r] = i32::from_le_bytes(word.map(|v| v as u8));
                }
            }
            if N == 0 && isa == crate::SimdIsa::Avx2 {
                // Each pair of input bytes in a word feeds one maddubs
                // lane. Precompute its unsigned Q6_K offset once per row.
                for (g, half) in a.bytes.as_chunks::<16>().0.iter().enumerate() {
                    let mut offsets = [0i16; 2];
                    for &[a, b, c, d] in half.as_chunks::<4>().0 {
                        offsets[0] += i16::from(a) + i16::from(b);
                        offsets[1] += i16::from(c) + i16::from(d);
                    }
                    let [lo, hi] = offsets.map(|v| v * 32);
                    block.sums[g][r] = i32::from(lo as u16) | (i32::from(hi) << 16);
                }
            } else if N == 0 {
                for (g, &v) in a.sums.iter().enumerate() {
                    // Seed the unsigned Q6 dot with its signed correction.
                    // Uniform Q4/Q5 undo the common factor after summing minima.
                    block.sums[g][r] = -32 * i32::from(v);
                }
            } else {
                for (g, &[lo, hi]) in a.sums.as_chunks::<2>().0.iter().enumerate() {
                    block.sums[g][r] = i32::from(lo as u16) | (i32::from(hi) << 16);
                    block.sums[8 + g][r] =
                        i32::from(a.factors[2 * g]) | (i32::from(a.factors[2 * g + 1]) << 16);
                }
            }
            block.scales[r] = a.scale;
        }
        packed.push(block);
    }
    Some(packed)
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn scale_and_min(p: &[u8; 12], g: usize) -> (u8, u8) {
    if g < 4 {
        (p[g] & 63, p[g + 4] & 63)
    } else {
        (
            (p[g + 4] & 15) | ((p[g - 4] >> 6) << 4),
            (p[g + 4] >> 4) | ((p[g] >> 6) << 4),
        )
    }
}
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
fn affine<const LOCAL: bool, const SPLIT: bool>(
    x: &[&Packed; 2],
    s: &[u8; 12],
    low: &[u8; 128],
    hi: Option<&[u8; 32]>,
    scale: f32,
    minimum: f32,
) -> [__m512; 2] {
    let mut dots = [_mm512_setzero_si512(); 2];
    let mut mins = [_mm512_setzero_si512(); 2];
    for g in 0..8 {
        // The group index selects the low or high nibble of eight
        // consecutive words. Bit g of each extra Q5 byte is the fifth bit.
        let (sc, min) = scale_and_min(s, g);
        // Two independent chains of four words per row.
        let mut partial = [_mm512_setzero_si512(); 2];
        let mut dot = [_mm512_setzero_si512(); 2];
        for j in 0..8 {
            let val = u32::from_le_bytes(low.as_chunks::<4>().0[(g / 2) * 8 + j]);
            let mut w = (val >> (4 * (g % 2))) & 0x0f0f0f0f;
            if let Some(hi) = hi {
                let h = u32::from_le_bytes(hi.as_chunks::<4>().0[j]);
                w |= ((h >> g) & 0x01010101) << 4;
            }
            for r in 0..2 {
                // SAFETY: each aligned row of the activation panel spans 64 bytes.
                let a = unsafe { _mm512_load_si512(x[r].bytes[8 * g + j].as_ptr().cast()) };
                let acc = if j < 4 { &mut partial[r] } else { &mut dot[r] };
                *acc = _mm512_dpbusd_epi32(*acc, _mm512_set1_epi32(w as i32), a);
            }
        }
        for r in 0..2 {
            if LOCAL {
                // SAFETY: pairs of signed 16-element sums and factors each
                // occupy one complete aligned vector per 32-element group.
                let sums = unsafe { _mm512_load_si512(x[r].sums[g].as_ptr().cast()) };
                let factors = unsafe { _mm512_load_si512(x[r].sums[8 + g].as_ptr().cast()) };
                dots[r] = if !SPLIT {
                    // A u6 broadcast leaves the high word zero. Its low
                    // word holds the full product, at most 16 * 63.
                    let scale = _mm512_mullo_epi16(factors, _mm512_set1_epi32(sc.into()));
                    let both = _mm512_add_epi32(dot[r], partial[r]);
                    _mm512_add_epi32(dots[r], _mm512_mullo_epi32(both, scale))
                } else if hi.is_none() {
                    let scales = _mm512_mullo_epi16(factors, _mm512_set1_epi16(sc.into()));
                    // Sixteen Q4 products fit a signed word (16*15*127=30480).
                    // Pair the first half's low word with the second half's
                    // low word and multiply each by its own local factor.
                    let pair = _mm512_mask_blend_epi16(
                        0xaaaa_aaaa,
                        partial[r],
                        _mm512_slli_epi32::<16>(dot[r]),
                    );
                    _mm512_dpwssd_epi32(dots[r], pair, scales)
                } else {
                    // Q5 partial products can exceed i16. Widen both factors.
                    let scales = _mm512_mullo_epi16(factors, _mm512_set1_epi16(sc.into()));
                    let lo = _mm512_and_si512(scales, _mm512_set1_epi32(65535));
                    let hi = _mm512_srli_epi32::<16>(scales);
                    let value = _mm512_add_epi32(
                        _mm512_mullo_epi32(partial[r], lo),
                        _mm512_mullo_epi32(dot[r], hi),
                    );
                    _mm512_add_epi32(dots[r], value)
                };
                mins[r] = _mm512_dpwssd_epi32(mins[r], sums, _mm512_set1_epi16(min.into()));
            } else {
                dot[r] = _mm512_add_epi32(dot[r], partial[r]);
                // SAFETY: each aligned row holds sixteen complete group sums.
                let sums = unsafe {
                    _mm512_add_epi32(
                        _mm512_load_si512(x[r].sums[2 * g].as_ptr().cast()),
                        _mm512_load_si512(x[r].sums[2 * g + 1].as_ptr().cast()),
                    )
                };
                dots[r] = _mm512_add_epi32(
                    dots[r],
                    _mm512_mullo_epi32(dot[r], _mm512_set1_epi32(sc.into())),
                );
                mins[r] = _mm512_add_epi32(
                    mins[r],
                    _mm512_mullo_epi32(sums, _mm512_set1_epi32(min.into())),
                );
            }
        }
    }
    std::array::from_fn(|r| {
        if !LOCAL {
            // All terms carry the same -32. The unscaled magnitude is
            // bounded by 256 * 127 * 63. Restore it before converting to F32.
            mins[r] = _mm512_srai_epi32::<5>(_mm512_sub_epi32(_mm512_setzero_si512(), mins[r]));
        }
        // SAFETY: the scales field is one aligned vector.
        let row = unsafe { _mm512_load_ps(x[r].scales.as_ptr()) };
        _mm512_mul_ps(
            row,
            _mm512_sub_ps(
                _mm512_mul_ps(_mm512_set1_ps(scale), _mm512_cvtepi32_ps(dots[r])),
                _mm512_mul_ps(_mm512_set1_ps(minimum), _mm512_cvtepi32_ps(mins[r])),
            ),
        )
    })
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
fn q4<const LOCAL: bool, const SPLIT: bool>(
    x: &[Vec<Packed>; 2],
    weights: &[Q4KBlock],
) -> [f32; 32] {
    let mut acc = [_mm512_setzero_ps(); 2];
    for (i, b) in weights.iter().enumerate() {
        let a = [&x[0][i], &x[1][i]];
        let vals = affine::<LOCAL, SPLIT>(&a, &b.scales, &b.values, None, b.scale, b.min_scale);
        for r in 0..2 {
            acc[r] = _mm512_add_ps(acc[r], vals[r]);
        }
    }
    // SAFETY: two consecutive 16-lane F32 vectors contain exactly
    // 32 ordered F32 values. All bit patterns are valid.
    unsafe { std::mem::transmute::<[__m512; 2], [f32; 32]>(acc) }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
fn q5<const LOCAL: bool, const SPLIT: bool>(
    x: &[Vec<Packed>; 2],
    weights: &[Q5KBlock],
) -> [f32; 32] {
    let mut acc = [_mm512_setzero_ps(); 2];
    for (i, b) in weights.iter().enumerate() {
        let a = [&x[0][i], &x[1][i]];
        let vals = affine::<LOCAL, SPLIT>(
            &a,
            &b.scales,
            &b.values,
            Some(&b.high_bits),
            b.scale,
            b.min_scale,
        );
        for r in 0..2 {
            acc[r] = _mm512_add_ps(acc[r], vals[r]);
        }
    }
    // SAFETY: two consecutive 16-lane F32 vectors contain exactly
    // 32 ordered F32 values. All bit patterns are valid.
    unsafe { std::mem::transmute::<[__m512; 2], [f32; 32]>(acc) }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512vnni")]
fn q6<const LOCAL: bool, const SPLIT: bool>(
    x: &[Vec<Packed>; 2],
    weights: &[Q6KBlock],
) -> [f32; 32] {
    // Four blocks cover the 1024-wide Qwen3 projections. Retain the
    // streaming decoder for other widths, including the wider FFN input.
    if weights.len() == 4 {
        q6_panel::<true>(x, weights)
    } else {
        q6_panel::<false>(x, weights)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512vnni")]
fn q6_panel<const EXPAND: bool>(x: &[Vec<Packed>; 2], weights: &[Q6KBlock]) -> [f32; 32] {
    let mut acc = [_mm512_setzero_ps(); 2];
    for (i, b) in weights.iter().enumerate() {
        let a = [&x[0][i], &x[1][i]];
        let mut dots = [_mm512_setzero_si512(); 2];
        // A temporary 256-byte block supplies four-code broadcasts
        // directly. Both paths keep four independent VNNI accumulators.
        let words = if EXPAND { q6_words(b) } else { [[0; 16]; 4] };
        for i in 0..8 {
            let codes = if EXPAND {
                _mm512_setzero_si512()
            } else {
                _mm512_castsi256_si512(super::x86::q6_codes(b, i))
            };
            // SAFETY: each aligned vector holds sixteen signed corrections.
            let mut dots16 = [0, 1].map(|h| {
                a.map(|p| unsafe { _mm512_load_si512(p.sums[2 * i + h].as_ptr().cast()) })
            });
            for j in 0..4 {
                for (half, dot) in dots16.iter_mut().enumerate() {
                    let word = 4 * half + j;
                    let w = if EXPAND {
                        _mm512_set1_epi32(words[i / 2][8 * (i % 2) + word])
                    } else {
                        _mm512_permutexvar_epi32(_mm512_set1_epi32(word as i32), codes)
                    };
                    for r in 0..2 {
                        // SAFETY: this aligned row contains sixteen four-byte words.
                        let input = unsafe {
                            _mm512_load_si512(a[r].bytes[8 * i + 4 * half + j].as_ptr().cast())
                        };
                        dot[r] = _mm512_dpbusd_epi32(dot[r], w, input);
                    }
                }
            }
            for (half, dot) in dots16.into_iter().enumerate() {
                let scale = _mm512_set1_epi32(i32::from(b.scales[2 * i + half]));
                for r in 0..2 {
                    dots[r] = _mm512_add_epi32(dots[r], _mm512_mullo_epi32(dot[r], scale));
                }
            }
        }
        for r in 0..2 {
            // SAFETY: the scales field is one aligned vector.
            let row = unsafe { _mm512_load_ps(a[r].scales.as_ptr()) };
            acc[r] = _mm512_add_ps(
                acc[r],
                _mm512_mul_ps(
                    _mm512_mul_ps(row, _mm512_set1_ps(b.scale)),
                    _mm512_cvtepi32_ps(dots[r]),
                ),
            );
        }
    }
    // SAFETY: two consecutive 16-lane F32 vectors contain exactly
    // 32 ordered F32 values. All bit patterns are valid.
    unsafe { std::mem::transmute::<[__m512; 2], [f32; 32]>(acc) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f")]
fn q6_words(b: &Q6KBlock) -> [[i32; 16]; 4] {
    let mut table = [[0i32; 16]; 4];
    for j in 0..2 {
        // SAFETY: each 128-code half spans 64 low bytes and 32 high bytes.
        let low = unsafe { _mm512_loadu_si512(b.low_bits.as_ptr().add(j * 64).cast()) };
        let high = unsafe { _mm256_loadu_si256(b.high_bits.as_ptr().add(j * 32).cast()) };
        // Pair adjacent 32-code planes. Bits 0..1 and 4..5 then
        // contain the high bits of the low and high nibbles. Masks
        // discard any neighbours shifted across byte boundaries.
        let pair =
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(high), _mm256_srli_epi32::<2>(high));
        let first = _mm512_or_si512(
            _mm512_and_si512(low, _mm512_set1_epi8(15)),
            _mm512_and_si512(_mm512_slli_epi32::<4>(pair), _mm512_set1_epi8(48)),
        );
        let second = _mm512_or_si512(
            _mm512_and_si512(_mm512_srli_epi32::<4>(low), _mm512_set1_epi8(15)),
            _mm512_and_si512(pair, _mm512_set1_epi8(48)),
        );
        // SAFETY: a vector consists of exactly sixteen initialized i32 words.
        table[j * 2] = unsafe { std::mem::transmute::<__m512i, [i32; 16]>(first) };
        table[j * 2 + 1] = unsafe { std::mem::transmute::<__m512i, [i32; 16]>(second) };
    }
    table
}

#[cfg(all(test, target_arch = "x86_64"))]
#[test]
fn q6_broadcast_words_preserve_every_plane_and_byte() {
    if !std::arch::is_x86_feature_detected!("avx2")
        || !std::arch::is_x86_feature_detected!("avx512f")
    {
        return;
    }
    // Every position takes every unsigned code. Successive planes
    // differ, exposing swapped halves and cross-byte shift leaks.
    for seed in 0..64 {
        let mut b = Q6KBlock {
            low_bits: [0; 128],
            high_bits: [0; 64],
            scales: [1; 16],
            scale: 1.,
        };
        let expected = std::array::from_fn::<_, 256, _>(|i| {
            let value = ((seed + 37 * i + 13 * (i / 32)) % 64) as u8;
            let plane = i / 32 % 4;
            b.low_bits[i / 128 * 64 + i % 64] |= (value & 15) << (4 * (plane / 2));
            b.high_bits[i / 128 * 32 + i % 32] |= (value >> 4) << (2 * plane);
            value
        });
        // SAFETY: both features were detected and b is a full block.
        let actual = unsafe { q6_words(&b) };
        for (&word, chunk) in actual
            .as_flattened()
            .iter()
            .zip(expected.as_chunks::<4>().0)
        {
            assert_eq!(word.to_le_bytes(), *chunk);
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
#[test]
fn q6_panels_match_single_row_products_across_four_block_boundary() {
    let Some(dot) = IntegerDot::for_isa(crate::SimdIsa::Avx512) else {
        return;
    };
    if dot.k_isa() != crate::SimdIsa::Avx512 {
        return;
    }
    let weights: [Q6KBlock; 5] = std::array::from_fn(|i| Q6KBlock {
        scale: (i as f32 - 1.5) * 0.00071,
        scales: std::array::from_fn(|j| [-128, 1, 127, -1, 0][(i + j) % 5]),
        low_bits: std::array::from_fn(|j| (73 * i + 57 * j) as u8),
        high_bits: std::array::from_fn(|j| (51 * i + 29 * j) as u8),
    });
    for stride in [3, 4, 5] {
        for rows in [17, 26, 32] {
            let x: Vec<_> = (0..stride * rows)
                .map(|i| {
                    ActivationQ8K::<0>::pack(
                        std::array::from_fn(|j| match i % 5 {
                            0 => -127,
                            1 => 127,
                            _ => ((i * 17 + j * 29) as i8).max(-127),
                        }),
                        0.0021 * (1 + i % 7) as f32,
                    )
                })
                .collect();
            let packed = KRows32::pack_rows(dot, &x, stride).unwrap();
            let w = &weights[..stride];
            let result = packed.q6(w);
            for (v, row) in result.iter().zip(x.chunks_exact(stride)) {
                assert_eq!(v.to_bits(), dot.q6(row, w).to_bits());
            }
            assert!(result[rows..].iter().all(|&v| v == 0.));
        }
    }
}
