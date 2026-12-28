//! Strict Q6_K. Decode in input order for GEMV, reuse 16 or 32 KiB
//! across rows for prefill without forming a full floating-point matrix.
use super::SimdIsa;
use quantinfer_core::Q6KPanel;

#[derive(Clone, Copy)]
pub struct StrictQ6K {
    row: unsafe fn(&[[f32; 256]], &[Q6KPanel], &mut [f32; 16]),
    batch: crate::affine_panels::KBatch<Q6KPanel>,
}

impl StrictQ6K {
    pub fn for_isa(isa: SimdIsa) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if isa == SimdIsa::Avx512 && std::arch::is_x86_feature_detected!("avx512f") {
            return Some(Self {
                row: x86::row512,
                batch: x86::dispatch,
            });
        }
        #[cfg(target_arch = "x86_64")]
        if isa == SimdIsa::Avx2
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return Some(Self {
                row: x86::row,
                batch: x86::batch,
            });
        }
        let _ = isa;
        None
    }

    pub fn row(self, x: &[[f32; 256]], panels: &[Q6KPanel], out: &mut [f32; 16]) {
        assert_eq!(x.len(), panels.len());
        // SAFETY: feature detection at construction, one panel per input block.
        unsafe { (self.row)(x, panels, out) }
    }

    pub fn batch(self, x: &[f32], panels: &[Q6KPanel], out: &mut [f32], k: usize, n: usize) {
        self.batch_paired_rows(x, panels, out, k, n);
    }

    /// Compute the same projection as batch and return the number of
    /// input rows processed by paired 16-column AVX-512 panels.
    pub fn batch_paired_rows(
        self,
        x: &[f32],
        panels: &[Q6KPanel],
        out: &mut [f32],
        k: usize,
        n: usize,
    ) -> usize {
        assert!(k > 0 && k.is_multiple_of(256) && n > 0 && n.is_multiple_of(16));
        assert_eq!((k / 256).checked_mul(n / 16), Some(panels.len()));
        assert!(x.len().is_multiple_of(k));
        assert_eq!((x.len() / k).checked_mul(n), Some(out.len()));
        // SAFETY: feature detection at construction. Dimensions checked above.
        if unsafe { (self.batch)(x, panels, out, k, n) } {
            x.len() / k
        } else {
            0
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Q6KPanel;
    use std::arch::x86_64::*;

    #[inline]
    fn codes(parts: &[[u8; 16]; 3]) -> [__m128i; 4] {
        // SAFETY: SSE2 is mandatory on x86-64. Each packed row is 16 bytes.
        unsafe {
            let [first, second, third] =
                parts.each_ref().map(|r| _mm_loadu_si128(r.as_ptr().cast()));
            // Mask after shifting to exclude bits from the adjacent byte.
            let fourth = _mm_or_si128(
                _mm_and_si128(_mm_srli_epi16::<6>(first), _mm_set1_epi8(3)),
                _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<4>(second), _mm_set1_epi8(12)),
                    _mm_and_si128(_mm_srli_epi16::<2>(third), _mm_set1_epi8(48)),
                ),
            );
            [first, second, third, fourth]
        }
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    fn unpack(b: &Q6KPanel, mut consume: impl FnMut(usize, [__m256; 2])) {
        // SAFETY: each scale and code row contains 16 lanes. The two scale
        // vector loads split the 16 f32 values into consecutive halves.
        unsafe {
            let two = |v: __m128i| {
                [v, _mm_srli_si128::<8>(v)].map(|x| _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(x)))
            };
            let d: [__m256; 2] =
                std::array::from_fn(|i| _mm256_loadu_ps(b.scale.as_ptr().add(8 * i)));
            for (g, s) in b.scales.iter().enumerate() {
                let factors = two(_mm_loadu_si128(s.as_ptr().cast()));
                let scale: [__m256; 2] = std::array::from_fn(|i| _mm256_mul_ps(d[i], factors[i]));
                for (j, parts) in b.codes[g * 4..g * 4 + 4].iter().enumerate() {
                    for (l, v) in codes(parts).into_iter().enumerate() {
                        let v = two(_mm_sub_epi8(
                            _mm_and_si128(v, _mm_set1_epi8(63)),
                            _mm_set1_epi8(32),
                        ));
                        consume(
                            16 * g + 4 * j + l,
                            std::array::from_fn(|i| _mm256_mul_ps(v[i], scale[i])),
                        );
                    }
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn unpack512(b: &Q6KPanel, mut consume: impl FnMut(usize, __m512)) {
        // SAFETY: the scales hold exactly 16 floats and each signed
        // sub-block scale row contains 16 bytes.
        unsafe {
            let wide = |v| _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v));
            let d = _mm512_loadu_ps(b.scale.as_ptr());
            for (g, s) in b.scales.iter().enumerate() {
                let scale = _mm512_mul_ps(d, wide(_mm_loadu_si128(s.as_ptr().cast())));
                for (j, parts) in b.codes[g * 4..g * 4 + 4].iter().enumerate() {
                    for (l, v) in codes(parts).into_iter().enumerate() {
                        let q = wide(_mm_sub_epi8(
                            _mm_and_si128(v, _mm_set1_epi8(63)),
                            _mm_set1_epi8(32),
                        ));
                        consume(16 * g + 4 * j + l, _mm512_mul_ps(q, scale));
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) fn row512(x: &[[f32; 256]], panels: &[Q6KPanel], out: &mut [f32; 16]) {
        let mut sums = _mm512_setzero_ps();
        for (a, b) in x.iter().zip(panels) {
            unpack512(b, |i, v| {
                let val = _mm512_set1_ps(a[i]);
                sums = _mm512_add_ps(sums, _mm512_mul_ps(val, v));
            });
        }
        // SAFETY: the destination spans exactly one full vector.
        unsafe { _mm512_storeu_ps(out.as_mut_ptr(), sums) }
    }

    use crate::affine_panels::x86::{batch512, prefill, token_tile};

    prefill!(
        step512,
        "avx512f",
        16,
        16,
        unpack512,
        |v| [v],
        _mm512_loadu_ps,
        _mm512_storeu_ps,
        _mm512_set1_ps,
        _mm512_mul_ps,
        _mm512_add_ps,
        Q6KPanel
    );
    token_tile!(tile512, step512, "avx512f", Q6KPanel);
    batch512!(batch512, tile512, Q6KPanel);

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn dispatch(
        x: &[f32],
        w: &[Q6KPanel],
        y: &mut [f32],
        k: usize,
        n: usize,
    ) -> bool {
        let paired = crate::f32_panels::wide::paired_k(x, w, y, k, n, |panel, dst| {
            // SAFETY: the unpacker visits all 256 complete output vectors.
            unsafe {
                unpack512(panel, |i, v| _mm512_storeu_ps(dst[i].as_mut_ptr(), v));
            }
        });
        if !paired {
            // SAFETY: the public batch method checked the dimensions and ISA.
            unsafe {
                batch512(x, w, y, k, n);
            }
        }
        paired
    }
    #[target_feature(enable = "avx2")]
    pub(super) fn row(x: &[[f32; 256]], panels: &[Q6KPanel], out: &mut [f32; 16]) {
        let mut sums = [_mm256_setzero_ps(); 2];
        for (a, b) in x.iter().zip(panels) {
            unpack(b, |i, pair| {
                let val = _mm256_set1_ps(a[i]);
                for (sum, v) in sums.iter_mut().zip(pair) {
                    *sum = _mm256_add_ps(*sum, _mm256_mul_ps(val, v));
                }
            })
        }
        // SAFETY: each destination chunk contains eight floats.
        for (dst, s) in out.as_chunks_mut::<8>().0.iter_mut().zip(sums) {
            unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), s) }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn batch(x: &[f32], w: &[Q6KPanel], y: &mut [f32], k: usize, n: usize) -> bool {
        for (j, stripe) in w.chunks_exact(k / 256).enumerate() {
            for (d, b) in stripe.iter().enumerate() {
                let mut data = [[0f32; 16]; 256];
                unpack(b, |i, pair| {
                    for (dst, v) in data[i].as_chunks_mut::<8>().0.iter_mut().zip(pair) {
                        // SAFETY: both halves of the row contain eight floats.
                        unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), v) }
                    }
                });
                crate::f32_panels::x86::update::<false, 256>(x, y, &data, k, n, j * 16, d * 256);
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quantinfer_core::{Q6KBlock, Q6KOutputPanels};

    #[test]
    fn strict_q6_preserves_signed_extremes_and_rejects_partial_tiles() {
        assert!(StrictQ6K::for_isa(SimdIsa::Neon).is_none());
        for isa in [SimdIsa::Avx2, SimdIsa::Avx512] {
            if let Some(kernel) = StrictQ6K::for_isa(isa) {
                check_signed_extremes(kernel);
            }
        }
    }
    fn check_signed_extremes(kernel: StrictQ6K) {
        let k = 512;
        let panels = Q6KOutputPanels::from_output_blocks(&vec![k, 16].into(), |lane, d| Q6KBlock {
            scale: if d == 0 { 0.037 } else { -0.054 },
            scales: std::array::from_fn(|i| {
                if (i + lane) % 2 == 0 {
                    i8::MIN
                } else {
                    i8::MAX
                }
            }),
            low_bits: std::array::from_fn(|i| (lane * 37 + i * 17 + d) as u8),
            high_bits: std::array::from_fn(|i| (lane * 59 + i * 43 + d) as u8),
        })
        .unwrap();
        let blocks = panels.to_output_rows().unwrap();
        let x: Vec<f32> = (0..65 * k).map(|i| ((i % 33) as f32 - 16.) / 13.).collect();
        let mut expected = [0f32; 65 * 16];
        for (src, dst) in x.chunks_exact(k).zip(expected.as_chunks_mut::<16>().0) {
            for (sum, row) in dst.iter_mut().zip(blocks.blocks().as_chunks::<2>().0) {
                for (a, b) in src.as_chunks::<256>().0.iter().zip(row) {
                    for (i, &input) in a.iter().enumerate() {
                        let lo = (b.low_bits[i / 128 * 64 + i % 64] >> ((i % 128 / 64) * 4)) & 15;
                        let hi = (b.high_bits[i / 128 * 32 + i % 32] >> ((i % 128 / 32) * 2)) & 3;
                        let scale = b.scale * b.scales[i / 16] as f32;
                        *sum += input * (scale * ((lo + hi * 16) as f32 - 32.));
                    }
                }
            }
        }
        let w = panels.panels();
        let mut row = [f32::NAN; 16];
        kernel.row(x[..k].as_chunks::<256>().0, w, &mut row);
        assert_eq!(row.map(f32::to_bits), expected.map(f32::to_bits)[..16]);
        for rows in (1..=12).chain([32, 33, 63, 64, 65]) {
            let mut out = vec![f32::NAN; rows * 16];
            kernel.batch(&x[..rows * k], w, &mut out, k, 16);
            assert!(out
                .iter()
                .zip(expected)
                .all(|(&a, b)| a.to_bits() == b.to_bits()));
        }
        for (len, width, cols, p, count) in [
            (511, 512, 16, 2, 16),
            (512, 512, 16, 1, 16),
            (512, 512, 16, 2, 15),
            (512, 512, 15, 2, 15),
            (511, 511, 16, 2, 16),
        ] {
            assert!(std::panic::catch_unwind(|| kernel.batch(
                &x[..len],
                &w[..p],
                &mut vec![0.; count],
                width,
                cols
            ))
            .is_err());
        }
        assert!(std::panic::catch_unwind(|| kernel.row(&[[0.; 256]], w, &mut [0.; 16])).is_err());
    }
}
