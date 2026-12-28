//! Interleave 32 Q8_K input rows. Each pair of VNNI instructions
//! uses one broadcast weight word and two vectors of four signed input
//! bytes per row. The scalar order of the floating block sums is unchanged.
use super::{ActivationQ8K, IntegerDot, Q4KBlock, Q5KBlock, Q6KBlock};

/// Complete set of 32 rows, available only on a VNNI-enabled K dispatch.
/// Shares one temporary activation panel across all outputs and projections.
pub struct KRows32 {
    #[cfg(target_arch = "x86_64")]
    data: [Vec<Packed>; 2],
}

macro_rules! product {
    ($name:ident,$weight:ty) => {
        pub fn $name(&self, weights: &[$weight]) -> [f32; 32] {
            #[cfg(target_arch = "x86_64")]
            {
                assert_eq!(weights.len(), self.data[0].len());
                // SAFETY: pack requires an IntegerDot constructed with AVX-512F
                // and VNNI detected on this host. Both halves have equal lengths.
                unsafe { $name(&self.data, weights) }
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
    pub fn pack(dot: IntegerDot, rows: &[ActivationQ8K]) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if dot.k_isa() == crate::SimdIsa::Avx512
            && !rows.is_empty()
            && rows.len().is_multiple_of(32)
        {
            let (a, b) = rows.split_at(rows.len() / 2);
            return Some(Self {
                data: [pack(a)?, pack(b)?],
            });
        }
        let _ = (dot, rows);
        None
    }

    product!(q4, Q4KBlock);
    product!(q5, Q5KBlock);
    product!(q6, Q6KBlock);
}

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

// All three fields start on a 64-byte boundary. The integer ranges are
// bounded by 256 * 127 * 63 * 128, including the Q6 signed correction.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct Packed {
    bytes: [[i32; 16]; 64],
    sums: [[i32; 16]; 16],
    scales: [f32; 16],
}
#[cfg(target_arch = "x86_64")]
fn pack(x: &[ActivationQ8K]) -> Option<Vec<Packed>> {
    let blocks = x.len() / 16;
    let mut packed = Vec::new();
    packed.try_reserve_exact(blocks).ok()?;
    for b in 0..blocks {
        let mut block = Packed {
            bytes: [[0; 16]; 64],
            sums: [[0; 16]; 16],
            scales: [0.; 16],
        };
        for r in 0..16 {
            let a = &x[r * blocks + b];
            for (g, word) in a.bytes.as_chunks::<4>().0.iter().enumerate() {
                block.bytes[g][r] = i32::from_le_bytes(word.map(|v| v as u8));
            }
            for (g, &v) in a.sums.iter().enumerate() {
                block.sums[g][r] = v as i32;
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
#[target_feature(enable = "avx512f,avx512vnni")]
fn affine(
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
                dot[r] = _mm512_dpbusd_epi32(dot[r], _mm512_set1_epi32(w as i32), a);
            }
        }
        for r in 0..2 {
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
    std::array::from_fn(|r| {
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
#[target_feature(enable = "avx512f,avx512vnni")]
fn q4(x: &[Vec<Packed>; 2], weights: &[Q4KBlock]) -> [f32; 32] {
    let mut acc = [_mm512_setzero_ps(); 2];
    for (i, b) in weights.iter().enumerate() {
        let a = [&x[0][i], &x[1][i]];
        let vals = affine(&a, &b.scales, &b.values, None, b.scale, b.min_scale);
        for r in 0..2 {
            acc[r] = _mm512_add_ps(acc[r], vals[r]);
        }
    }
    // SAFETY: two consecutive 16-lane F32 vectors contain exactly
    // 32 ordered F32 values. All bit patterns are valid.
    unsafe { std::mem::transmute::<[__m512; 2], [f32; 32]>(acc) }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni")]
fn q5(x: &[Vec<Packed>; 2], weights: &[Q5KBlock]) -> [f32; 32] {
    let mut acc = [_mm512_setzero_ps(); 2];
    for (i, b) in weights.iter().enumerate() {
        let a = [&x[0][i], &x[1][i]];
        let vals = affine(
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
#[target_feature(enable = "avx512f,avx512vnni")]
fn q6(x: &[Vec<Packed>; 2], weights: &[Q6KBlock]) -> [f32; 32] {
    let mut acc = [_mm512_setzero_ps(); 2];
    for (i, b) in weights.iter().enumerate() {
        let a = [&x[0][i], &x[1][i]];
        let mut dots = [_mm512_setzero_si512(); 2];
        for g in 0..16 {
            let mut dot = [_mm512_setzero_si512(); 2];
            for j in 0..4 {
                // Each half of a Q6_K block has four groups of 32
                // codes. The same two planes supply two 16-code scales.
                let lo = u32::from_le_bytes(
                    b.low_bits.as_chunks::<4>().0[(g / 8) * 16 + (g % 4) * 4 + j],
                );
                let hi = u32::from_le_bytes(
                    b.high_bits.as_chunks::<4>().0[(g / 8) * 8 + (g % 2) * 4 + j],
                );
                let codes = ((lo >> ((g / 4 % 2) * 4)) & 0x0f0f0f0f)
                    | (((hi >> ((g / 2 % 4) * 2)) & 0x03030303) << 4);
                for r in 0..2 {
                    // SAFETY: this aligned row contains sixteen four-byte words.
                    let input = unsafe { _mm512_load_si512(a[r].bytes[4 * g + j].as_ptr().cast()) };
                    dot[r] = _mm512_dpbusd_epi32(dot[r], _mm512_set1_epi32(codes as i32), input);
                }
            }
            for r in 0..2 {
                // SAFETY: each aligned row holds sixteen complete group sums.
                let bias = unsafe {
                    _mm512_slli_epi32::<5>(_mm512_load_si512(a[r].sums[g].as_ptr().cast()))
                };
                dots[r] = _mm512_add_epi32(
                    dots[r],
                    _mm512_mullo_epi32(
                        _mm512_sub_epi32(dot[r], bias),
                        _mm512_set1_epi32(b.scales[g] as i32),
                    ),
                );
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
