//! Strict Q5_K. Decode across output channels, prefill across tokens.
//! Keep separate multiplies and additions in ascending input order.

use super::SimdIsa;
use quantinfer_core::Q5KPanel;

#[derive(Clone, Copy)]
pub struct StrictQ5K {
    row: unsafe fn(&[[f32; 256]], &[Q5KPanel], &mut [f32; 16]),
    batch: unsafe fn(&[f32], &[Q5KPanel], &mut [f32], usize, usize),
}

impl StrictQ5K {
    pub fn for_isa(isa: SimdIsa) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if isa == SimdIsa::Avx512 && std::arch::is_x86_feature_detected!("avx512f") {
            return Some(Self {
                row: x86::row,
                batch: x86::batch,
            });
        }
        let _ = isa;
        None
    }

    pub fn row(self, x: &[[f32; 256]], panels: &[Q5KPanel], out: &mut [f32; 16]) {
        assert_eq!(x.len(), panels.len());
        // SAFETY: feature detection at construction, one panel per input block.
        unsafe { (self.row)(x, panels, out) }
    }

    pub fn batch(self, x: &[f32], panels: &[Q5KPanel], out: &mut [f32], k: usize, n: usize) {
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
    use super::Q5KPanel;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn unpack(b: &Q5KPanel, mut consume: impl FnMut(usize, __m512)) {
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
            for g in 0..8 {
                let scale = _mm512_mul_ps(d, param(g));
                let min = _mm512_mul_ps(m, param(g + 8));
                let mask = _mm_set1_epi8((1u8 << g) as i8);
                for j in 0..32 {
                    let low = _mm_loadu_si128(b.low[(g / 2) * 32 + j].as_ptr().cast());
                    let high = _mm_loadu_si128(b.high[j].as_ptr().cast());
                    let nibble = if g % 2 == 0 {
                        low
                    } else {
                        _mm_srli_epi16::<4>(low)
                    };
                    let bit = _mm_cmpeq_epi8(_mm_and_si128(high, mask), mask);
                    let codes = _mm_or_si128(
                        _mm_and_si128(nibble, _mm_set1_epi8(15)),
                        _mm_and_si128(bit, _mm_set1_epi8(16)),
                    );
                    let q = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(codes));
                    consume(g * 32 + j, _mm512_sub_ps(_mm512_mul_ps(scale, q), min));
                }
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn row(x: &[[f32; 256]], panels: &[Q5KPanel], out: &mut [f32; 16]) {
        let mut sum = _mm512_setzero_ps();
        // SAFETY: AVX-512F is enabled, output has exactly sixteen lanes.
        unsafe {
            for (a, b) in x.iter().zip(panels) {
                unpack(b, |i, v| {
                    sum = _mm512_add_ps(sum, _mm512_mul_ps(v, _mm512_set1_ps(a[i])));
                });
            }
            _mm512_storeu_ps(out.as_mut_ptr(), sum);
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn step<const R: usize, const L: usize, const N: usize>(
        x: &[[f32; R]; 256],
        b: &Q5KPanel,
        out: &mut [[f32; R]; 16],
    ) {
        const {
            assert!(R == 16 * L && N * L == 16);
        }
        let mut decoded = [[0.; 16]; 256];
        // SAFETY: each of the L contiguous vectors fits a row of R
        // elements. Each of the N sums belongs to a different output.
        unsafe {
            unpack(b, |i, v| _mm512_storeu_ps(decoded[i].as_mut_ptr(), v));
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
    unsafe fn tile<const R: usize, const L: usize, const N: usize>(
        x: &[f32],
        w: &[Q5KPanel],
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
                if index != 0 {
                    for (r, row) in y.chunks_exact(n).enumerate() {
                        for (s, v) in sums.iter_mut().zip(&row[col..]) {
                            s[r] = *v;
                        }
                    }
                }
                // SAFETY: AVX-512F enabled. Inactive token lanes are
                // zero-filled and cannot contribute to active lanes.
                unsafe {
                    step::<R, L, N>(&a, &panels[index], &mut sums);
                }
                for (r, row) in y.chunks_exact_mut(n).enumerate() {
                    for (s, v) in sums.iter().zip(&mut row[col..]) {
                        *v = s[r];
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn batch(
        mut x: &[f32],
        w: &[Q5KPanel],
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
                    1..=16 => tile::<16, 1, 16>(src, w, dst, k, n),
                    17..=32 => tile::<32, 2, 8>(src, w, dst, k, n),
                    _ => tile::<64, 4, 4>(src, w, dst, k, n),
                }
            }
            x = tail;
            y = rest;
        }
    }
}
