//! Strict Q4_K and Q5_K. Decode across output channels, prefill across tokens.
//! Keep separate multiplies and additions in ascending input order.

use super::SimdIsa;
use quantinfer_core::AffineKPanel;

#[derive(Clone, Copy)]
pub struct StrictAffineK<const H: usize> {
    row: unsafe fn(&[[f32; 256]], &[AffineKPanel<H>], &mut [f32; 16]),
    batch: unsafe fn(&[f32], &[AffineKPanel<H>], &mut [f32], usize, usize),
}

pub type StrictQ5K = StrictAffineK<32>;

impl<const H: usize> StrictAffineK<H> {
    pub fn for_isa(isa: SimdIsa) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if matches!(H, 0 | 32)
            && isa == SimdIsa::Avx512
            && std::arch::is_x86_feature_detected!("avx512f")
        {
            return Some(Self {
                row: x86::row,
                batch: x86::batch,
            });
        }
        let _ = isa;
        None
    }

    pub fn row(self, x: &[[f32; 256]], panels: &[AffineKPanel<H>], out: &mut [f32; 16]) {
        assert_eq!(x.len(), panels.len());
        // SAFETY: feature detection at construction, one panel per input block.
        unsafe { (self.row)(x, panels, out) }
    }

    pub fn batch(self, x: &[f32], panels: &[AffineKPanel<H>], out: &mut [f32], k: usize, n: usize) {
        assert!(k > 0 && k.is_multiple_of(256) && n > 0 && n.is_multiple_of(16));
        assert_eq!((k / 256).checked_mul(n / 16), Some(panels.len()));
        assert!(x.len().is_multiple_of(k));
        assert_eq!((x.len() / k).checked_mul(n), Some(out.len()));
        // SAFETY: feature detection at construction. Dimensions checked above.
        unsafe { (self.batch)(x, panels, out, k, n) }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::AffineKPanel;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn unpack<const H: usize, const ORDERED: bool>(
        b: &AffineKPanel<H>,
        mut consume: impl FnMut(usize, __m512),
    ) {
        // SAFETY: all loads read one complete, fixed-size field or row of
        // the panel. No alignment beyond that of the scalar type is needed.
        unsafe {
            let d = _mm512_cvtph_ps(_mm256_loadu_si256(b.scale.as_ptr().cast()));
            let m = _mm512_cvtph_ps(_mm256_loadu_si256(b.min.as_ptr().cast()));
            let param = |j: usize| {
                _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                    b.params[j].as_ptr().cast(),
                )))
            };
            // A scale has at most 11 significand bits (binary16), a
            // multiplier six and a code five. Both products are exact in
            // F32, so fmsub performs the same single rounding as subtract.
            // The subsequent activation product and sum must stay separate.
            for pair in 0..4 {
                let g = pair * 2;
                let scales = [g, g + 1].map(|i| _mm512_mul_ps(d, param(i)));
                let mins = [g, g + 1].map(|i| _mm512_mul_ps(m, param(i + 8)));
                let masks = [g, g + 1].map(|i| _mm_set1_epi8((1u8 << i) as i8));
                // GEMV needs ascending K. The prefill scratch, on the
                // other hand, can consume both nibbles of each byte now.
                for pass in 0..if ORDERED { 2 } else { 1 } {
                    for j in 0..32 {
                        let low = _mm_loadu_si128(b.low[pair * 32 + j].as_ptr().cast());
                        let high = if H == 32 {
                            _mm_loadu_si128(b.high[j].as_ptr().cast())
                        } else {
                            _mm_setzero_si128()
                        };
                        let mut emit = |side: usize| {
                            let nibble = if side == 0 {
                                low
                            } else {
                                _mm_srli_epi16::<4>(low)
                            };
                            let mut codes = _mm_and_si128(nibble, _mm_set1_epi8(15));
                            if H == 32 {
                                let mask = masks[side];
                                let bit = _mm_cmpeq_epi8(_mm_and_si128(high, mask), mask);
                                codes = _mm_or_si128(codes, _mm_and_si128(bit, _mm_set1_epi8(16)));
                            }
                            let q = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(codes));
                            consume(
                                (g + side) * 32 + j,
                                _mm512_fmsub_ps(scales[side], q, mins[side]),
                            );
                        };
                        if ORDERED {
                            emit(pass);
                        } else {
                            emit(0);
                            emit(1);
                        }
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn row<const H: usize>(
        x: &[[f32; 256]],
        panels: &[AffineKPanel<H>],
        out: &mut [f32; 16],
    ) {
        let mut sum = _mm512_setzero_ps();
        // SAFETY: AVX-512F is enabled, output has exactly sixteen lanes.
        unsafe {
            for (a, b) in x.iter().zip(panels) {
                unpack::<H, true>(b, |i, v| {
                    sum = _mm512_add_ps(sum, _mm512_mul_ps(v, _mm512_set1_ps(a[i])));
                });
            }
            _mm512_storeu_ps(out.as_mut_ptr(), sum);
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn step<const R: usize, const L: usize, const N: usize, const H: usize>(
        x: &[[f32; R]; 256],
        b: &AffineKPanel<H>,
        out: &mut [[f32; R]; 16],
    ) {
        const {
            assert!(R == 16 * L && N * L == 16);
        }
        let mut decoded = [[0.; 16]; 256];
        // SAFETY: each of the L contiguous vectors fits a row of R
        // elements. Each of the N sums belongs to a different output.
        unsafe {
            unpack::<H, false>(b, |i, v| _mm512_storeu_ps(decoded[i].as_mut_ptr(), v));
            for (group, dst) in out.as_chunks_mut::<N>().0.iter_mut().enumerate() {
                let mut sums: [[_; L]; N] = std::array::from_fn(|r| {
                    std::array::from_fn(|i| _mm512_loadu_ps(dst[r].as_ptr().add(16 * i)))
                });
                for (w, a) in decoded.iter().zip(x) {
                    let values: [_; L] =
                        std::array::from_fn(|i| _mm512_loadu_ps(a.as_ptr().add(i * 16)));
                    for (col, sum) in sums.iter_mut().enumerate() {
                        let v = _mm512_set1_ps(w[group * N + col]);
                        for (s, input) in sum.iter_mut().zip(values) {
                            *s = _mm512_add_ps(*s, _mm512_mul_ps(input, v));
                        }
                    }
                }
                for (row, acc) in dst.iter_mut().zip(sums) {
                    for (i, v) in acc.into_iter().enumerate() {
                        _mm512_storeu_ps(row.as_mut_ptr().add(i * 16), v);
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn tile<const R: usize, const L: usize, const N: usize, const H: usize>(
        x: &[f32],
        w: &[AffineKPanel<H>],
        y: &mut [f32],
        k: usize,
        n: usize,
    ) {
        let mut a = [[0.; R]; 256];
        let stride = k / 256;
        for index in 0..stride {
            for (r, src) in x.chunks_exact(k).enumerate() {
                for (v, val) in a.iter_mut().zip(&src[index * 256..]) {
                    v[r] = *val;
                }
            }
            for (group, panels) in w.chunks_exact(stride).enumerate() {
                let col = group * 16;
                let mut sums = [[0.; R]; 16];
                // Between K blocks a complete tile can live in the result
                // in accumulation order. Transpose it just once at the end.
                // Partial tiles must never store inactive lanes.
                let full = y.len() / n == R;
                if index != 0 {
                    for (r, row) in y.chunks_exact(n).enumerate() {
                        if full {
                            sums.as_flattened_mut()[r * 16..][..16]
                                .copy_from_slice(&row[col..col + 16]);
                        } else {
                            for (s, v) in sums.iter_mut().zip(&row[col..]) {
                                s[r] = *v;
                            }
                        }
                    }
                }
                // SAFETY: AVX-512F enabled. Inactive token lanes are
                // zero-filled and cannot contribute to active lanes.
                unsafe {
                    step::<R, L, N, H>(&a, &panels[index], &mut sums);
                }
                for (r, row) in y.chunks_exact_mut(n).enumerate() {
                    if full && index + 1 < stride {
                        row[col..col + 16].copy_from_slice(&sums.as_flattened()[r * 16..][..16]);
                    } else {
                        for (s, v) in sums.iter().zip(&mut row[col..]) {
                            *v = s[r];
                        }
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn batch<const H: usize>(
        mut x: &[f32],
        w: &[AffineKPanel<H>],
        mut y: &mut [f32],
        k: usize,
        n: usize,
    ) {
        while !x.is_empty() {
            let count = (x.len() / k).min(64);
            let (src, tail) = x.split_at(count * k);
            let (dst, rest) = y.split_at_mut(count * n);
            // SAFETY: all specializations use the same checked AVX-512F
            // feature set and cover every active row.
            unsafe {
                match count {
                    1..=16 => tile::<16, 1, 16, H>(src, w, dst, k, n),
                    17..=32 => tile::<32, 2, 8, H>(src, w, dst, k, n),
                    _ => tile::<64, 4, 4, H>(src, w, dst, k, n),
                }
            }
            x = tail;
            y = rest;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn extreme_scales<const H: usize>() {
        assert!(StrictAffineK::<H>::for_isa(SimdIsa::Avx2).is_none());
        let Some(kernel) = StrictAffineK::<H>::for_isa(SimdIsa::Avx512) else {
            return;
        };
        let bits = [
            0, 0x8000, 1, 0x8001, 0x03ff, 0x0400, 0x7bff, 0xfbff, 0x3555, 0xb555, 0x7aff, 0xfaaf,
            0x0101, 0x8203, 0x4f37, 0xc397,
        ];
        let panel = AffineKPanel::<H> {
            scale: bits,
            min: std::array::from_fn(|j| bits[15 - j]),
            params: std::array::from_fn(|i| [63 - i as u8; 16]),
            low: [[255; 16]; 128],
            high: [[255; 16]; H],
        };
        // Exercise both unpack orders and independently check all eight
        // sub-blocks against the two separately rounded scalar operations.
        let x: [[f32; 256]; 8] = std::array::from_fn(|i| {
            std::array::from_fn(|j| if j == i * 32 + 31 { 1. } else { 0. })
        });
        let mut y = [0.; 8 * 16];
        kernel.batch(
            x.as_flattened(),
            std::slice::from_ref(&panel),
            &mut y,
            256,
            16,
        );
        for (g, input) in x.iter().enumerate() {
            let mut row = [0.; 16];
            kernel.row(
                std::slice::from_ref(input),
                std::slice::from_ref(&panel),
                &mut row,
            );
            for (lane, value) in row.into_iter().enumerate() {
                let d = half::f16::from_bits(panel.scale[lane]).to_f32()
                    * f32::from(panel.params[g][lane]);
                let m = half::f16::from_bits(panel.min[lane]).to_f32()
                    * f32::from(panel.params[g + 8][lane]);
                let q = if H == 0 { 15. } else { 31. };
                let expected = 0.0 + (d * q - m);
                assert_eq!(value.to_bits(), expected.to_bits());
                assert_eq!(y[g * 16 + lane].to_bits(), expected.to_bits());
            }
        }
    }

    #[test]
    fn affine_scale_products_are_exact_for_finite_half_extremes() {
        extreme_scales::<0>();
        extreme_scales::<32>();
    }
}
