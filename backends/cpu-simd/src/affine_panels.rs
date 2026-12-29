//! Strict Q4_K and Q5_K. Use output panels or token tiles for prefill.
//! Keep separate multiplies and additions in ascending input order.

use super::SimdIsa;
use quantinfer_core::AffineKPanel;

pub(crate) type KBatch<P, R = bool> = unsafe fn(&[f32], &[P], &mut [f32], usize, usize) -> R;

#[derive(Clone, Copy)]
pub struct StrictAffineK<const H: usize> {
    row: unsafe fn(&[[f32; 256]], &[AffineKPanel<H>], &mut [f32; 16]),
    batch: KBatch<AffineKPanel<H>, (usize, usize)>,
    pair_decode: bool,
    quad_decode: bool,
}

pub type StrictQ5K = StrictAffineK<32>;

impl<const H: usize> StrictAffineK<H> {
    pub fn for_isa(isa: SimdIsa) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if matches!(H, 0 | 32) {
            match isa {
                SimdIsa::Avx512 if std::arch::is_x86_feature_detected!("avx512f") => {
                    return Some(Self {
                        row: x86::row,
                        batch: x86::dispatch,
                        pair_decode: false,
                        quad_decode: true,
                    })
                }
                SimdIsa::Avx2
                    if std::arch::is_x86_feature_detected!("avx2")
                        && std::arch::is_x86_feature_detected!("fma")
                        && std::arch::is_x86_feature_detected!("f16c") =>
                {
                    return Some(Self {
                        row: x86::row256,
                        batch: x86::batch256,
                        pair_decode: H == 0,
                        quad_decode: false,
                    })
                }
                _ => {}
            }
        }
        let _ = isa;
        None
    }

    pub fn row(self, x: &[[f32; 256]], panels: &[AffineKPanel<H>], out: &mut [f32; 16]) {
        assert_eq!(x.len(), panels.len());
        // SAFETY: feature detection at construction, one panel per input block.
        unsafe { (self.row)(x, panels, out) }
    }

    /// True only for the AVX2 Q4_K single-row kernel.
    pub fn pairs_decode_columns(self) -> bool {
        self.pair_decode
    }

    /// The two consecutive output panels each span the full input depth.
    pub fn row_pair(self, x: &[[f32; 256]], panels: &[AffineKPanel<H>], out: &mut [f32; 32]) {
        assert!(self.pair_decode);
        assert_eq!(panels.len(), x.len() * 2);
        #[cfg(target_arch = "x86_64")]
        // SAFETY: construction checked AVX2, FMA and F16C, and only
        // Q4_K can select this path. Both panel lengths are checked above.
        unsafe {
            x86::row_pair256(x, panels, out)
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = out;
    }

    /// Whether this instance can share one activation across 64 outputs.
    pub fn supports_row_quad(self) -> bool {
        self.quad_decode
    }

    /// Project four consecutive panels, each covering the full input.
    pub fn row_quad(self, x: &[[f32; 256]], panels: &[AffineKPanel<H>], out: &mut [f32; 64]) {
        assert!(self.quad_decode);
        assert_eq!(x.len().checked_mul(4), Some(panels.len()));
        #[cfg(target_arch = "x86_64")]
        // SAFETY: only an AVX-512F instance with H = 0 or 32 enables this.
        unsafe {
            x86::row_quad(x, panels, out)
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = out;
    }

    pub fn batch(self, x: &[f32], panels: &[AffineKPanel<H>], out: &mut [f32], k: usize, n: usize) {
        self.batch_paired_rows(x, panels, out, k, n);
    }

    /// Compute the same projection as batch and return the number of
    /// input rows processed by paired 16-column AVX-512 panels.
    pub fn batch_paired_rows(
        self,
        x: &[f32],
        panels: &[AffineKPanel<H>],
        out: &mut [f32],
        k: usize,
        n: usize,
    ) -> usize {
        self.batch_output_rows(x, panels, out, k, n).0
    }

    /// Compute the projection and report rows processed across output
    /// columns as (paired AVX-512 panels, single AVX2 panels). Rows
    /// handled by the token kernel are excluded from both counts.
    pub fn batch_output_rows(
        self,
        x: &[f32],
        panels: &[AffineKPanel<H>],
        out: &mut [f32],
        k: usize,
        n: usize,
    ) -> (usize, usize) {
        assert!(k > 0 && k.is_multiple_of(256) && n > 0 && n.is_multiple_of(16));
        assert_eq!((k / 256).checked_mul(n / 16), Some(panels.len()));
        assert!(x.len().is_multiple_of(k));
        assert_eq!((x.len() / k).checked_mul(n), Some(out.len()));
        // SAFETY: feature detection at construction. Dimensions checked above.
        unsafe { (self.batch)(x, panels, out, k, n) }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86 {
    use super::AffineKPanel;
    use std::arch::x86_64::*;

    // GEMV needs increasing K. Prefill can decode both nibbles of a
    // byte together. Keep the per-pair scale vectors local to each ISA.
    macro_rules! visit_codes {
        ($b:ident, $pair:ident, $g:ident, $high:ident, $ordered:ident, $emit:expr) => {{
            let masks = [$g, $g + 1].map(|i| _mm_set1_epi8((1u8 << i) as i8));
            for pass in 0..if $ordered { 2 } else { 1 } {
                for j in 0..32 {
                    let low = _mm_loadu_si128($b.low[$pair * 32 + j].as_ptr().cast());
                    let high = if $high == 32 {
                        _mm_loadu_si128($b.high[j].as_ptr().cast())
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
                        if $high == 32 {
                            let mask = masks[side];
                            let bit = _mm_cmpeq_epi8(_mm_and_si128(high, mask), mask);
                            codes = _mm_or_si128(codes, _mm_and_si128(bit, _mm_set1_epi8(16)));
                        }
                        $emit(($g + side) * 32 + j, codes, side);
                    };
                    if ORDERED {
                        emit(pass);
                    } else {
                        emit(0);
                        emit(1);
                    }
                }
            }
        }};
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn low_codes() -> __m512 {
        _mm512_setr_ps(
            0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15.,
        )
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn lookup_q5(low: __m128i, high: __m512i, g: usize) -> __m512 {
        let upper = _mm512_setr_ps(
            16., 17., 18., 19., 20., 21., 22., 23., 24., 25., 26., 27., 28., 29., 30., 31.,
        );
        // Rotate bit g of each widened high byte to bit 4.
        // VPROLVD uses the low five count bits, so groups
        // 5..7 rotate right by one to three positions.
        let fifth = _mm512_rolv_epi32(high, _mm512_set1_epi32(4 - g as i32));
        // 0xca selects fifth where the mask is set and
        // low elsewhere. Only bits 0..4 index the tables,
        // so adjacent nibble bits cannot affect the lookup.
        let index = _mm512_ternarylogic_epi32::<0xca>(
            _mm512_set1_epi32(16),
            fifth,
            _mm512_cvtepu8_epi32(low),
        );
        _mm512_permutex2var_ps(low_codes(), index, upper)
    }

    // A scale has at most 11 significand bits (binary16), a
    // multiplier six and a code five. Both products are exact in
    // F32, so fmsub performs the same single rounding as subtract.
    // The subsequent activation product and sum must stay separate.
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
            if H == 0 && ORDERED {
                // Each 32-byte load supplies two consecutive inputs across
                // 16 outputs. Only the low or high nibble belongs to the
                // current group. Feed GEMV the two rows in depth order.
                for g in 0..8 {
                    let scale = _mm512_mul_ps(d, param(g));
                    let offset = _mm512_mul_ps(m, param(g + 8));
                    let rows = &b.low[g / 2 * 32..][..32];
                    for (j, pair) in rows.as_chunks::<2>().0.iter().enumerate() {
                        let bytes = _mm256_loadu_si256(pair.as_ptr().cast());
                        let bits = if g % 2 == 0 {
                            bytes
                        } else {
                            _mm256_srli_epi16::<4>(bytes)
                        };
                        let codes = _mm256_and_si256(bits, _mm256_set1_epi8(15));
                        let mut emit = |i, raw| {
                            let q = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(raw));
                            consume(i, _mm512_fmsub_ps(scale, q, offset));
                        };
                        let i = g * 32 + 2 * j;
                        emit(i, _mm256_castsi256_si128(codes));
                        emit(i + 1, _mm256_extracti128_si256::<1>(codes));
                    }
                }
                return;
            }
            for pair in 0..4 {
                let g = pair * 2;
                let scales = [g, g + 1].map(|i| _mm512_mul_ps(d, param(i)));
                let mins = [g, g + 1].map(|i| _mm512_mul_ps(m, param(i + 8)));
                if H == 32 && !ORDERED {
                    // Both sides can reuse the same widened high bytes.
                    // Store in depth order so the dot product stays ordered.
                    for j in 0..32 {
                        let raw = _mm_loadu_si128(b.low[pair * 32 + j].as_ptr().cast());
                        let high = _mm512_cvtepu8_epi32(_mm_loadu_si128(b.high[j].as_ptr().cast()));
                        for (side, low) in [raw, _mm_srli_epi16::<4>(raw)].into_iter().enumerate() {
                            let q = lookup_q5(low, high, g + side);
                            consume(
                                (g + side) * 32 + j,
                                _mm512_fmsub_ps(scales[side], q, mins[side]),
                            );
                        }
                    }
                    continue;
                }
                visit_codes!(b, pair, g, H, ORDERED, |i, codes, side: usize| {
                    let q = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(codes));
                    consume(i, _mm512_fmsub_ps(scales[side], q, mins[side]));
                });
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn unpack256<const H: usize, const ORDERED: bool>(
        b: &AffineKPanel<H>,
        mut consume: impl FnMut(usize, [__m256; 2]),
    ) {
        // SAFETY: two eight-lane loads cover one field of 16 binary16s.
        // Each parameter row has 16 bytes and is split in register.
        unsafe {
            let read = |p: &[u16; 16]| {
                [0, 8].map(|i| _mm256_cvtph_ps(_mm_loadu_si128(p[i..].as_ptr().cast())))
            };
            let d = read(&b.scale);
            let m = read(&b.min);
            let halves = |v: __m128i| {
                [v, _mm_srli_si128::<8>(v)].map(|x| _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(x)))
            };
            let param = |j: usize| halves(_mm_loadu_si128(b.params[j].as_ptr().cast()));
            let mul = |a: [__m256; 2], b: [__m256; 2]| {
                [_mm256_mul_ps(a[0], b[0]), _mm256_mul_ps(a[1], b[1])]
            };
            if H == 32 && ORDERED {
                // A pair of adjacent input coordinates spans 32 bytes of
                // each plane. Align group g's high bits with bit 4 of each
                // byte. The mask discards any carry from a neighboring byte.
                let low = b.low.as_chunks::<2>().0;
                let high = b.high.as_chunks::<2>().0;
                macro_rules! group {
                    ($g:literal, $shift:ident, $amount:literal) => {{
                        let [d0, d1] = mul(d, param($g));
                        let [m0, m1] = mul(m, param($g + 8));
                        let lo = &low[($g / 2) * 16..][..16];
                        for (j, (a, h)) in lo.iter().zip(high).enumerate() {
                            // SAFETY: each pair contains two complete 16-byte rows.
                            let a = _mm256_loadu_si256(a.as_ptr().cast());
                            let h = _mm256_loadu_si256(h.as_ptr().cast());
                            let bits = _mm256_srli_epi16::<{ ($g % 2) * 4 }>(a);
                            let codes = _mm256_or_si256(
                                _mm256_and_si256(bits, _mm256_set1_epi8(15)),
                                _mm256_and_si256($shift::<$amount>(h), _mm256_set1_epi8(16)),
                            );
                            // Keep both halves in ascending input order for GEMV.
                            let mut emit = |i, raw| {
                                let [l, r] = halves(raw);
                                consume(
                                    i,
                                    [_mm256_fmsub_ps(d0, l, m0), _mm256_fmsub_ps(d1, r, m1)],
                                );
                            };
                            let i = $g * 32 + 2 * j;
                            emit(i, _mm256_castsi256_si128(codes));
                            emit(i + 1, _mm256_extracti128_si256::<1>(codes));
                        }
                    }};
                }
                group!(0, _mm256_slli_epi16, 4);
                group!(1, _mm256_slli_epi16, 3);
                group!(2, _mm256_slli_epi16, 2);
                group!(3, _mm256_slli_epi16, 1);
                group!(4, _mm256_srli_epi16, 0);
                group!(5, _mm256_srli_epi16, 1);
                group!(6, _mm256_srli_epi16, 2);
                group!(7, _mm256_srli_epi16, 3);
                return;
            }
            for pair in 0..4 {
                let g = pair * 2;
                let scales = [g, g + 1].map(|i| mul(d, param(i)));
                let mins = [g, g + 1].map(|i| mul(m, param(i + 8)));
                visit_codes!(b, pair, g, H, ORDERED, |i, codes, side: usize| {
                    let q = halves(codes);
                    let [d0, d1] = scales[side];
                    let [m0, m1] = mins[side];
                    consume(
                        i,
                        [_mm256_fmsub_ps(d0, q[0], m0), _mm256_fmsub_ps(d1, q[1], m1)],
                    );
                });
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

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn row256<const H: usize>(
        x: &[[f32; 256]],
        panels: &[AffineKPanel<H>],
        out: &mut [f32; 16],
    ) {
        let mut sum = [_mm256_setzero_ps(); 2];
        // SAFETY: AVX2, FMA and F16C are enabled, output has exactly sixteen lanes.
        unsafe {
            for (k, (a, b)) in x.iter().zip(panels).enumerate() {
                if H == 32 {
                    // The low nibbles stream in order. Bring in the next
                    // Q5_K block's parameters and separate fifth-bit plane
                    // early, within the same sixteen output columns.
                    if let Some(next) = panels.get(k + 1) {
                        _mm_prefetch::<_MM_HINT_T0>(next.scale.as_ptr().cast());
                        for row in next.params.iter().step_by(4) {
                            _mm_prefetch::<_MM_HINT_T0>(row.as_ptr().cast());
                        }
                        for row in next.high.iter().step_by(4) {
                            _mm_prefetch::<_MM_HINT_T0>(row.as_ptr().cast());
                        }
                    }
                }
                unpack256::<H, true>(b, |i, v| {
                    let input = _mm256_set1_ps(a[i]);
                    for (s, w) in sum.iter_mut().zip(v) {
                        *s = _mm256_add_ps(*s, _mm256_mul_ps(w, input));
                    }
                });
            }
            for (dst, s) in out.as_chunks_mut::<8>().0.iter_mut().zip(sum) {
                _mm256_storeu_ps(dst.as_mut_ptr(), s);
            }
        }
    }

    /// Four independent 16-column reductions share each activation.
    /// Q4_K uses the low four index bits of VPERMPS, while Q5_K also
    /// needs the selected bit from its separate high plane.
    #[target_feature(enable = "avx512f")]
    pub(super) fn row_quad<const H: usize>(
        x: &[[f32; 256]],
        panels: &[AffineKPanel<H>],
        out: &mut [f32; 64],
    ) {
        let mut sums = [_mm512_setzero_ps(); 4];
        // SAFETY: row_quad's public entry checks four complete stripes.
        // All parameter and code loads fit one unaligned 16-output field.
        unsafe {
            for (k, input) in x.iter().enumerate() {
                let blocks: [_; 4] = std::array::from_fn(|i| &panels[i * x.len() + k]);
                let d =
                    blocks.map(|b| _mm512_cvtph_ps(_mm256_loadu_si256(b.scale.as_ptr().cast())));
                let m = blocks.map(|b| _mm512_cvtph_ps(_mm256_loadu_si256(b.min.as_ptr().cast())));
                let params = |g: usize| {
                    blocks.map(|b| {
                        _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                            b.params[g].as_ptr().cast(),
                        )))
                    })
                };
                for g in 0..8 {
                    let scales = params(g);
                    let mins = params(g + 8);
                    let scale: [_; 4] = std::array::from_fn(|i| _mm512_mul_ps(d[i], scales[i]));
                    let offset: [_; 4] = std::array::from_fn(|i| _mm512_mul_ps(m[i], mins[i]));
                    for j in 0..32 {
                        let a = _mm512_set1_ps(input[g * 32 + j]);
                        for i in 0..4 {
                            let block = blocks[i];
                            let raw = _mm_loadu_si128(block.low[g / 2 * 32 + j].as_ptr().cast());
                            let q = if H == 0 {
                                let indices = _mm512_cvtepu8_epi32(raw);
                                let bits = if g % 2 == 0 {
                                    indices
                                } else {
                                    _mm512_srli_epi32::<4>(indices)
                                };
                                _mm512_permutexvar_ps(bits, low_codes())
                            } else {
                                let high = _mm_loadu_si128(block.high[j].as_ptr().cast());
                                let low = if g % 2 == 0 {
                                    raw
                                } else {
                                    _mm_srli_epi16::<4>(raw)
                                };
                                lookup_q5(low, _mm512_cvtepu8_epi32(high), g)
                            };
                            // Only dequantization has an exact product.
                            let w = _mm512_fmsub_ps(scale[i], q, offset[i]);
                            sums[i] = _mm512_add_ps(sums[i], _mm512_mul_ps(a, w));
                        }
                    }
                }
            }
            for (dst, v) in out.as_chunks_mut::<16>().0.iter_mut().zip(sums) {
                _mm512_storeu_ps(dst.as_mut_ptr(), v);
            }
        }
    }

    // Process two complete 16-output panels per input broadcast. Each
    // accumulator sees the same sequence as the single-panel row kernel.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn row_pair256<const H: usize>(
        x: &[[f32; 256]],
        panels: &[AffineKPanel<H>],
        out: &mut [f32; 32],
    ) {
        let mut sums = [[_mm256_setzero_ps(); 2]; 2];
        // SAFETY: the public entry requires Q4_K with two panels per block.
        // All parameter, code and destination vectors are unaligned loads
        // or stores covering either one full field or one of its two halves.
        unsafe {
            for (k, a) in x.iter().enumerate() {
                let weights = [&panels[k], &panels[x.len() + k]];
                let read = |p: &[u16; 16]| {
                    [0, 8].map(|i| _mm256_cvtph_ps(_mm_loadu_si128(p[i..].as_ptr().cast())))
                };
                let d = weights.map(|b| read(&b.scale));
                let m = weights.map(|b| read(&b.min));
                for pair in 0..4 {
                    let params = |t: [[__m256; 2]; 2], index: usize| -> [[__m256; 2]; 2] {
                        std::array::from_fn(|p| {
                            std::array::from_fn(|i| {
                                let raw = _mm_loadl_epi64(
                                    weights[p].params[index][8 * i..].as_ptr().cast(),
                                );
                                _mm256_mul_ps(
                                    t[p][i],
                                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(raw)),
                                )
                            })
                        })
                    };
                    // Consecutive groups of 32 coordinates occupy the low
                    // and high nibbles. Consume the entire low group first.
                    macro_rules! half {
                        ($side:literal) => {{
                            let g = 2 * pair + $side;
                            let ds = params(d, g);
                            let ms = params(m, g + 8);
                            for j in 0..32 {
                                let y = _mm256_set1_ps(a[g * 32 + j]);
                                for p in 0..2 {
                                    let src = weights[p].low[pair * 32 + j].as_ptr();
                                    let v = _mm_loadu_si128(src.cast());
                                    let n = _mm_and_si128(
                                        _mm_srli_epi16::<{ 4 * $side }>(v),
                                        _mm_set1_epi8(15),
                                    );
                                    let codes = [n, _mm_srli_si128::<8>(n)];
                                    for (i, c) in codes.into_iter().enumerate() {
                                        let q = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c));
                                        // The scaled integer is exact in F32. Only
                                        // the dequantization subtraction is fused.
                                        let w = _mm256_fmsub_ps(ds[p][i], q, ms[p][i]);
                                        sums[p][i] = _mm256_add_ps(sums[p][i], _mm256_mul_ps(y, w));
                                    }
                                }
                            }
                        }};
                    }
                    half!(0);
                    half!(1);
                }
            }
            for (dst, &v) in out
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .zip(sums.as_flattened())
            {
                _mm256_storeu_ps(dst.as_mut_ptr(), v);
            }
        }
    }

    // Affine blocks have an extra const parameter for their high bits.
    // Keep the unpacker statically bound in each generated hot loop.
    // AVX2 has 16 registers, AVX-512 has 32. Leave half for
    // activations, broadcasts and temporaries in each specialization.
    macro_rules! prefill {
        ($name:ident,$isa:literal,$width:literal,$registers:literal,$unpack:ident,
         $parts:expr, $load:ident, $store:ident, $set1:ident, $mul:ident, $add:ident, $panel:ty $(, $h:ident)?) => {
            #[target_feature(enable = $isa)]
            unsafe fn $name<const R: usize, const L: usize, const N: usize $(, const $h: usize)?>(
                x: &[[f32; R]; 256],
                b: &$panel,
                out: &mut [[f32; R]; 16],
            ) {
                const {
                    assert!(R == $width * L && N * L == $registers && 16 % N == 0);
                }
                let mut decoded = [[0.; 16]; 256];
                // SAFETY: each of the L contiguous vectors fits a row of R
                // elements. Each of the N sums belongs to a different output.
                unsafe {
                    $unpack $(::<$h, false>)?(b, |i, v| {
                        let parts: [_; 16 / $width] = $parts(v);
                        for (dst, part) in
                            decoded[i].as_chunks_mut::<$width>().0.iter_mut().zip(parts)
                        {
                            $store(dst.as_mut_ptr(), part);
                        }
                    });
                    // At 64 tokens a full activation tile alone spans 64 KiB.
                    // Reuse a 16 KiB slice across output groups, storing the
                    // partial sums in the existing tile in increasing K order.
                    let depth = if $width == 16 && L == 4 { 64 } else { 256 };
                    for (decoded, x) in decoded.chunks_exact(depth).zip(x.chunks_exact(depth)) {
                        for (group, dst) in out.as_chunks_mut::<N>().0.iter_mut().enumerate() {
                            let mut sums: [[_; L]; N] = std::array::from_fn(|r| {
                                std::array::from_fn(|i| $load(dst[r].as_ptr().add($width * i)))
                            });
                            for (w, a) in decoded.iter().zip(x) {
                                let values: [_; L] =
                                    std::array::from_fn(|i| $load(a.as_ptr().add(i * $width)));
                                for (col, sum) in sums.iter_mut().enumerate() {
                                    let v = $set1(w[group * N + col]);
                                    for (s, input) in sum.iter_mut().zip(values) {
                                        *s = $add(*s, $mul(input, v));
                                    }
                                }
                            }
                            for (row, acc) in dst.iter_mut().zip(sums) {
                                for (i, v) in acc.into_iter().enumerate() {
                                    $store(row.as_mut_ptr().add(i * $width), v);
                                }
                            }
                        }
                    }
                }
            }
        };
    }

    prefill!(
        step,
        "avx512f",
        16,
        16,
        unpack,
        |v| [v],
        _mm512_loadu_ps,
        _mm512_storeu_ps,
        _mm512_set1_ps,
        _mm512_mul_ps,
        _mm512_add_ps,
        AffineKPanel<H>,
        H
    );
    prefill!(
        step256,
        "avx2,fma,f16c",
        8,
        8,
        unpack256,
        std::convert::identity,
        _mm256_loadu_ps,
        _mm256_storeu_ps,
        _mm256_set1_ps,
        _mm256_mul_ps,
        _mm256_add_ps,
        AffineKPanel<H>,
        H
    );

    macro_rules! token_tile {
        ($name:ident, $step:ident, $isa:literal, $panel:ty $(, $h:ident)?) => {
            #[target_feature(enable = $isa)]
            unsafe fn $name<const R: usize, const L: usize, const N: usize $(, const $h: usize)?>(
                x: &[f32],
                w: &[$panel],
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
                        // SAFETY: Same ISA as the step kernel. Inactive token lanes are
                        // zero-filled and cannot contribute to active lanes.
                        unsafe {
                            $step::<R, L, N $(, $h)?>(&a, &panels[index], &mut sums);
                        }
                        for (r, row) in y.chunks_exact_mut(n).enumerate() {
                            if full && index + 1 < stride {
                                row[col..col + 16]
                                    .copy_from_slice(&sums.as_flattened()[r * 16..][..16]);
                            } else {
                                for (s, v) in sums.iter().zip(&mut row[col..]) {
                                    *v = s[r];
                                }
                            }
                        }
                    }
                }
            }
        };
    }

    token_tile!(tile, step, "avx512f", AffineKPanel<H>, H);
    token_tile!(tile256, step256, "avx2,fma,f16c", AffineKPanel<H>, H);

    macro_rules! batch512 {
        ($name:ident, $tile:ident, $panel:ty $(,$h:ident)?) => {
            #[target_feature(enable = "avx512f")]
            pub(super) unsafe fn $name $(<const $h:usize>)?(
                mut x: &[f32],
                w: &[$panel],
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
                            1..=16 => $tile::<16, 1, 16 $(, $h)?>(src, w, dst, k, n),
                            17..=32 => $tile::<32, 2, 8 $(, $h)?>(src, w, dst, k, n),
                            _ => $tile::<64, 4, 4 $(, $h)?>(src, w, dst, k, n),
                        }
                    }
                    x = tail;
                    y = rest;
                }
            }

        };
    }
    pub(crate) use {batch512, prefill, token_tile};
    batch512!(batch, tile, AffineKPanel<H>, H);

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn dispatch<const H: usize>(
        x: &[f32],
        w: &[AffineKPanel<H>],
        y: &mut [f32],
        k: usize,
        n: usize,
    ) -> (usize, usize) {
        let paired = crate::f32_panels::wide::paired_k(x, w, y, k, n, |panel, dst| {
            // SAFETY: the unpacker visits all 256 complete output vectors.
            unsafe {
                unpack::<H, false>(panel, |i, v| _mm512_storeu_ps(dst[i].as_mut_ptr(), v));
            }
        });
        if !paired {
            // SAFETY: the public batch method checked the dimensions and ISA.
            unsafe {
                batch(x, w, y, k, n);
            }
        }
        (if paired { x.len() / k } else { 0 }, 0)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn batch256<const H: usize>(
        mut x: &[f32],
        w: &[AffineKPanel<H>],
        mut y: &mut [f32],
        k: usize,
        n: usize,
    ) -> (usize, usize) {
        let rows = x.len() / k;
        // Keep the full 16-row token tile for Q5_K. The 6x16 column
        // kernel is faster for the neighboring partial tiles.
        if (8..=128).contains(&rows) && !(H == 32 && rows == 16) {
            let mut data = [[0.; 16]; 256];
            for (j, stripe) in w.chunks_exact(k / 256).enumerate() {
                for (d, b) in stripe.iter().enumerate() {
                    // SAFETY: this function enables AVX2, FMA and F16C.
                    // Each decoded vector pair fills one 16-element row.
                    unsafe {
                        unpack256::<H, false>(b, |i, pair| {
                            for (dst, v) in data[i].as_chunks_mut::<8>().0.iter_mut().zip(pair) {
                                _mm256_storeu_ps(dst.as_mut_ptr(), v);
                            }
                        });
                    }
                    crate::f32_panels::x86::update::<false, 256>(
                        x,
                        y,
                        &data,
                        k,
                        n,
                        j * 16,
                        d * 256,
                    );
                }
            }
            return (0, rows);
        }
        while !x.is_empty() {
            let count = (x.len() / k).min(32);
            let (src, tail) = x.split_at(count * k);
            let (dst, rest) = y.split_at_mut(count * n);
            // SAFETY: all specializations use the same checked AVX2/FMA/F16C
            // feature set and cover every active row.
            unsafe {
                match count {
                    1..=16 => tile256::<16, 2, 4, H>(src, w, dst, k, n),
                    _ => tile256::<32, 4, 2, H>(src, w, dst, k, n),
                }
            }
            x = tail;
            y = rest;
        }
        (0, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_fixture<const H: usize>(count: usize) -> ([[f32; 256]; 12], Vec<AffineKPanel<H>>) {
        let scales = [
            0, 0x8000, 1, 0x8001, 0x03ff, 0x0400, 0x7bff, 0xfbff, 0x3555, 0xb555, 0x7aff, 0xfaaf,
            0x0101, 0x8203, 0x4f37, 0xc397,
        ];
        let mut state = 123_u32;
        let mut byte = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 24) as u8
        };
        let panels: Vec<AffineKPanel<H>> = (0..count)
            .map(|i| AffineKPanel {
                scale: std::array::from_fn(|j| scales[(j + i) % 16]),
                min: std::array::from_fn(|j| scales[(15 - j + 3 * i) % 16]),
                params: std::array::from_fn(|_| std::array::from_fn(|_| byte() & 63)),
                low: std::array::from_fn(|_| std::array::from_fn(|_| byte())),
                high: std::array::from_fn(|_| std::array::from_fn(|_| byte())),
            })
            .collect();
        let x: [[f32; 256]; 12] =
            std::array::from_fn(|_| std::array::from_fn(|_| (byte() as f32 - 125.) / 87.));
        (x, panels)
    }

    #[test]
    fn wide_q5_decode_and_prefill_select_every_high_bit_and_low_nibble() {
        let Some(kernel) = StrictQ5K::for_isa(SimdIsa::Avx512) else {
            return;
        };
        // Unit scale, no offset. One nonzero activation exposes the raw
        // code. Vary both entire bytes, including the 11 unrelated bits.
        let mut panels = vec![
            AffineKPanel::<32> {
                scale: [0x3c00; 16],
                min: [0; 16],
                params: [[1; 16]; 16],
                low: [[0; 16]; 128],
                high: [[0; 16]; 32],
            };
            4
        ];
        let mut inputs = [[0.; 256]; 8];
        for (g, row) in inputs.iter_mut().enumerate() {
            row[32 * g + (g * 9) % 32] = 1.;
        }
        for base in (0..65536usize).step_by(64) {
            let mut expected = [[0.; 64]; 8];
            for (g, row) in expected.iter_mut().enumerate() {
                let j = (g * 9) % 32;
                for (i, code) in row.iter_mut().enumerate() {
                    let raw = (base + i) as u8;
                    let high = ((base + i) >> 8) as u8;
                    let panel = &mut panels[i / 16];
                    panel.low[g / 2 * 32 + j][i % 16] = raw;
                    panel.high[j][i % 16] = high;
                    let nibble = (raw >> (4 * (g % 2))) & 15;
                    *code = f32::from(nibble | (((high >> g) & 1) << 4));
                }
            }
            let mut batch = [[f32::NAN; 64]; 8];
            let rows = kernel.batch_paired_rows(
                inputs.as_flattened(),
                &panels,
                batch.as_flattened_mut(),
                256,
                64,
            );
            assert_eq!(rows, 8);
            for g in 0..8 {
                let mut out = [f32::NAN; 64];
                kernel.row_quad(std::slice::from_ref(&inputs[g]), &panels, &mut out);
                for actual in [out, batch[g]] {
                    assert_eq!(
                        actual.map(f32::to_bits),
                        expected[g].map(f32::to_bits),
                        "group {g} base {base}"
                    );
                }
            }
        }
    }

    #[test]
    fn wide_decode_matches_four_independent_panels() {
        fn check<const H: usize>() {
            let Some(kernel) = StrictAffineK::<H>::for_isa(SimdIsa::Avx512) else {
                return;
            };
            assert!(kernel.supports_row_quad());
            if let Some(narrow) = StrictAffineK::<H>::for_isa(SimdIsa::Avx2) {
                assert!(!narrow.supports_row_quad());
            }
            let (x, panels) = decode_fixture::<H>(48);
            for n in [0, 1, 3, 4, 8, 12] {
                let mut actual = [f32::NAN; 66];
                kernel.row_quad(
                    &x[..n],
                    &panels[..4 * n],
                    (&mut actual[1..65]).try_into().unwrap(),
                );
                assert!(actual[0].is_nan() && actual[65].is_nan());
                for i in 0..4 {
                    let mut expected = [0.; 16];
                    kernel.row(&x[..n], &panels[i * n..][..n], &mut expected);
                    for (j, value) in expected.into_iter().enumerate() {
                        assert!(value.is_finite());
                        assert_eq!(
                            actual[1 + i * 16 + j].to_bits(),
                            value.to_bits(),
                            "H={H} n={n} i={i} j={j}"
                        );
                    }
                }
            }
            for size in [47, 49] {
                let bad = vec![panels[0].clone(); size];
                assert!(
                    std::panic::catch_unwind(|| kernel.row_quad(&x, &bad, &mut [0.; 64])).is_err()
                );
            }
        }
        check::<0>();
        check::<32>();
    }

    #[test]
    fn avx2_q4_decode_pairs_match_independent_panels_in_depth_order() {
        let Some(kernel) = StrictAffineK::<0>::for_isa(SimdIsa::Avx2) else {
            return;
        };
        assert!(kernel.pairs_decode_columns());
        if let Some(q5) = StrictAffineK::<32>::for_isa(SimdIsa::Avx2) {
            assert!(!q5.pairs_decode_columns());
        }
        if let Some(wide) = StrictAffineK::<0>::for_isa(SimdIsa::Avx512) {
            assert!(!wide.pairs_decode_columns());
        }
        let (x, panels) = decode_fixture::<0>(24);
        for n in [1, 3, 4, 8, 12] {
            let mut expected = [0.; 32];
            for (dst, w) in expected
                .as_chunks_mut::<16>()
                .0
                .iter_mut()
                .zip(panels.chunks_exact(n))
            {
                kernel.row(&x[..n], w, dst);
            }
            let mut actual = [f32::NAN; 34];
            kernel.row_pair(
                &x[..n],
                &panels[..2 * n],
                (&mut actual[1..33]).try_into().unwrap(),
            );
            assert!(actual[0].is_nan() && actual[33].is_nan());
            assert!(actual[1..33]
                .iter()
                .zip(expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        assert!(
            std::panic::catch_unwind(|| kernel.row_pair(&x, &panels[..23], &mut [0.; 32])).is_err()
        );
    }

    fn extreme_scales<const H: usize>(isa: SimdIsa) {
        let Some(kernel) = StrictAffineK::<H>::for_isa(isa) else {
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

        // Cross all four K slices, then the 64-token tile boundary.
        let x: Vec<[f32; 256]> = (0..65)
            .map(|r| std::array::from_fn(|d| ((r * 43 + d * 71) % 371) as f32 / 29. - 6.))
            .collect();
        let mut expected = vec![0.; 65 * 16];
        for (input, out) in x.iter().zip(expected.as_chunks_mut::<16>().0) {
            kernel.row(
                std::slice::from_ref(input),
                std::slice::from_ref(&panel),
                out,
            );
        }
        for rows in [32, 33, 63, 64, 65] {
            let mut out = vec![f32::NAN; rows * 16];
            kernel.batch(
                x[..rows].as_flattened(),
                std::slice::from_ref(&panel),
                &mut out,
                256,
                16,
            );
            assert!(out
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    #[test]
    fn affine_decode_isolates_every_high_bit_and_nibble() {
        for isa in [SimdIsa::Avx2, SimdIsa::Avx512] {
            check_one_hot::<0>(isa);
            check_one_hot::<32>(isa);
        }
    }

    fn check_one_hot<const H: usize>(isa: SimdIsa) {
        let Some(kernel) = StrictAffineK::<H>::for_isa(isa) else {
            return;
        };
        let panel = AffineKPanel::<H> {
            scale: [0x3c00; 16],
            min: [0; 16],
            params: [[1; 16]; 16],
            low: std::array::from_fn(|j| std::array::from_fn(|lane| (j * 37 + lane * 59) as u8)),
            high: std::array::from_fn(|j| std::array::from_fn(|lane| (j * 16 + lane) as u8)),
        };
        for i in 0..256 {
            let mut x = [0.; 256];
            x[i] = 1.;
            let mut out = [f32::NAN; 16];
            kernel.row(&[x], std::slice::from_ref(&panel), &mut out);
            for (lane, value) in out.into_iter().enumerate() {
                let group = i / 32;
                let low = panel.low[group / 2 * 32 + i % 32][lane];
                let high = if H == 32 { panel.high[i % 32][lane] } else { 0 };
                let code = ((low >> (group % 2 * 4)) & 15) | (((high >> group) & 1) << 4);
                assert_eq!(
                    value.to_bits(),
                    f32::from(code).to_bits(),
                    "i={i}, lane={lane}"
                );
            }
        }
    }

    #[test]
    fn avx2_q5_decode_uses_only_the_selected_depth_blocks() {
        let Some(kernel) = StrictAffineK::<32>::for_isa(SimdIsa::Avx2) else {
            return;
        };
        let panels: Vec<_> = (0..12)
            .map(|b| AffineKPanel {
                scale: [0x3c00; 16],
                min: [0; 16],
                params: [[1; 16]; 16],
                low: [[b | b << 4; 16]; 128],
                high: [std::array::from_fn(|i| if i == usize::from(b) { 255 } else { 0 }); 32],
            })
            .collect();
        let x = [[1.; 256]; 12];
        for blocks in [1, 2, 3, 4, 8, 12] {
            let mut output = [f32::NAN; 16];
            kernel.row(&x[..blocks], &panels[..blocks], &mut output);
            for (lane, value) in output.into_iter().enumerate() {
                let codes = blocks * (blocks - 1) / 2 + if lane < blocks { 16 } else { 0 };
                assert_eq!(value.to_bits(), ((codes * 256) as f32).to_bits());
            }
        }
    }

    #[test]
    fn affine_scale_products_are_exact_for_finite_half_extremes() {
        assert!(StrictAffineK::<0>::for_isa(SimdIsa::Neon).is_none());
        for isa in [SimdIsa::Avx2, SimdIsa::Avx512] {
            #[cfg(target_arch = "x86_64")]
            {
                let available = if isa == SimdIsa::Avx2 {
                    std::arch::is_x86_feature_detected!("avx2")
                        && std::arch::is_x86_feature_detected!("fma")
                        && std::arch::is_x86_feature_detected!("f16c")
                } else {
                    std::arch::is_x86_feature_detected!("avx512f")
                };
                assert_eq!(StrictAffineK::<0>::for_isa(isa).is_some(), available);
                assert_eq!(StrictAffineK::<32>::for_isa(isa).is_some(), available);
            }
            assert!(StrictAffineK::<1>::for_isa(isa).is_none());
            extreme_scales::<0>(isa);
            extreme_scales::<32>(isa);
        }
    }
}
