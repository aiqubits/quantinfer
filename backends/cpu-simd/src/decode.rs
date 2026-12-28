//! Single-token 16:8:128 GQA. Each task owns the two outputs for one KV head.
//! Keys are transposed eight at a time, so every lane reduces in scalar order.
use super::SimdIsa;
const D: usize = 128;
const KV: usize = 8 * D;
const STACK_ROWS: usize = 4096;

#[derive(Clone, Copy)]
pub struct GqaDecode {
    isa: SimdIsa,
}

impl GqaDecode {
    pub fn for_isa(isa: SimdIsa) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2")
            && (isa == SimdIsa::Avx2
                || (isa == SimdIsa::Avx512 && std::arch::is_x86_feature_detected!("avx512f")))
        {
            return Some(Self { isa });
        }
        let _ = isa;
        None
    }

    /// All KV rows supplied here must be visible to this query.
    pub fn pair<T: crate::KvElement>(
        self,
        head: usize,
        q: &[f32],
        k: &[T],
        v: &[T],
        out: &mut [f32],
    ) {
        assert!(head < 8 && q.len() == 2 * D && out.len() == 2 * D);
        assert!(
            !k.is_empty()
                && matches!(T::ROW, 32 | KV)
                && k.len().is_multiple_of(T::ROW)
                && k.len() == v.len()
        );
        let n = k.len() / T::ROW;
        let mut stack;
        let mut heap;
        let scores = if n <= STACK_ROWS {
            stack = [0.0; 2 * STACK_ROWS];
            &mut stack[..2 * n]
        } else {
            heap = vec![0.0; 2 * n];
            &mut heap[..]
        };
        let (a, b) = scores.split_at_mut(n);
        let mut scores = [a, b];
        // SAFETY: construction requires AVX2. Buffers contain complete rows and
        // the selected head is in range. Both score arrays have one entry per row.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::dots(q, k, head * D, &mut scores);
        }
        Self::normalize(&mut scores);
        // SAFETY: the constructor also checks AVX512F when selected. The
        // slices above cover two complete outputs and every visible value.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            match self.isa {
                SimdIsa::Avx512 => x86::values512(v, head * D, scores, out, false),
                SimdIsa::Avx2 => x86::values256(v, head * D, scores, out, false),
                _ => unreachable!(),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = self.isa;
    }

    fn normalize(scores: &mut [&mut [f32]; 2]) {
        for row in scores {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let denominator = row
                .iter_mut()
                .map(|x| {
                    *x = (*x - max).exp();
                    *x
                })
                .sum::<f32>();
            for x in row.iter_mut() {
                *x /= denominator;
            }
        }
    }

    /// Score only the prefix described by the caller-owned score slice.
    /// No KV data is copied. The two heads share page traversal and each
    /// softmax spans the entire visible history, including the final page.
    pub fn paged_pair(
        self,
        head: usize,
        q: &[f32],
        keys: &[std::sync::Arc<Vec<f32>>],
        values: &[std::sync::Arc<Vec<f32>>],
        out: &mut [f32],
        scratch: &mut [f32],
    ) {
        assert!(head < 8 && q.len() == 2 * D && out.len() == 2 * D);
        assert!(!scratch.is_empty() && scratch.len().is_multiple_of(2));
        let n = scratch.len() / 2;
        let (a, b) = scratch.split_at_mut(n);
        let mut pos = 0;
        for page in keys {
            let count = (page.len() / KV).min(n - pos);
            let end = pos + count;
            // SAFETY: construction guarantees AVX2. Only complete, visible
            // rows are passed and both score slices hold exactly count rows.
            #[cfg(target_arch = "x86_64")]
            unsafe {
                x86::dots(
                    q,
                    &page[..count * KV],
                    head * D,
                    &mut [&mut a[pos..end], &mut b[pos..end]],
                );
            }
            pos = end;
            if pos == n {
                break;
            }
        }
        assert_eq!(pos, n);
        Self::normalize(&mut [a, b]);
        pos = 0;
        for page in values {
            let count = (page.len() / KV).min(n - pos);
            let end = pos + count;
            // SAFETY: same validated prefix and checked ISA as contiguous
            // decode. Continue the exact sums from the preceding page.
            #[cfg(target_arch = "x86_64")]
            unsafe {
                let scores = [&mut a[pos..end], &mut b[pos..end]];
                let data = &page[..count * KV];
                match self.isa {
                    SimdIsa::Avx512 => x86::values512(data, head * D, scores, out, pos != 0),
                    SimdIsa::Avx2 => x86::values256(data, head * D, scores, out, pos != 0),
                    _ => unreachable!(),
                }
            }
            pos = end;
            if pos == n {
                break;
            }
        }
        assert_eq!(pos, n);
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86 {
    use super::D;
    use std::arch::x86_64::*;

    /// Transpose an in-bounds 8x8 patch without gathering strided scalars.
    #[target_feature(enable = "avx2")]
    pub(crate) fn transpose(rows: &[f32], stride: usize, start: usize) -> [__m256; 8] {
        assert!(stride <= rows.len() / 8 && start <= stride.saturating_sub(8) && stride >= 8);
        // SAFETY: eight complete rows, eight contiguous elements per load.
        let x: [__m256; 8] = std::array::from_fn(|i| unsafe {
            _mm256_loadu_ps(rows.as_ptr().add(i * stride + start))
        });
        transpose_registers(x)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn transpose_registers(x: [__m256; 8]) -> [__m256; 8] {
        let a = _mm256_unpacklo_ps(x[0], x[1]);
        let b = _mm256_unpackhi_ps(x[0], x[1]);
        let c = _mm256_unpacklo_ps(x[2], x[3]);
        let d = _mm256_unpackhi_ps(x[2], x[3]);
        let e = _mm256_unpacklo_ps(x[4], x[5]);
        let f = _mm256_unpackhi_ps(x[4], x[5]);
        let g = _mm256_unpacklo_ps(x[6], x[7]);
        let h = _mm256_unpackhi_ps(x[6], x[7]);
        let x = [
            _mm256_shuffle_ps::<0x44>(a, c),
            _mm256_shuffle_ps::<0xee>(a, c),
            _mm256_shuffle_ps::<0x44>(b, d),
            _mm256_shuffle_ps::<0xee>(b, d),
            _mm256_shuffle_ps::<0x44>(e, g),
            _mm256_shuffle_ps::<0xee>(e, g),
            _mm256_shuffle_ps::<0x44>(f, h),
            _mm256_shuffle_ps::<0xee>(f, h),
        ];
        [
            _mm256_permute2f128_ps::<0x20>(x[0], x[4]),
            _mm256_permute2f128_ps::<0x20>(x[1], x[5]),
            _mm256_permute2f128_ps::<0x20>(x[2], x[6]),
            _mm256_permute2f128_ps::<0x20>(x[3], x[7]),
            _mm256_permute2f128_ps::<0x31>(x[0], x[4]),
            _mm256_permute2f128_ps::<0x31>(x[1], x[5]),
            _mm256_permute2f128_ps::<0x31>(x[2], x[6]),
            _mm256_permute2f128_ps::<0x31>(x[3], x[7]),
        ]
    }

    // Form four registers holding consecutive pairs of columns. Each
    // column has the signed codes of eight keys in sequence order.
    #[target_feature(enable = "avx2")]
    fn byte_columns(x: [__m128i; 8]) -> [__m128i; 4] {
        let a = _mm_unpacklo_epi8(x[0], x[1]);
        let b = _mm_unpacklo_epi8(x[2], x[3]);
        let c = _mm_unpacklo_epi8(x[4], x[5]);
        let d = _mm_unpacklo_epi8(x[6], x[7]);
        let ab0 = _mm_unpacklo_epi16(a, b);
        let ab1 = _mm_unpackhi_epi16(a, b);
        let cd0 = _mm_unpacklo_epi16(c, d);
        let cd1 = _mm_unpackhi_epi16(c, d);
        [
            _mm_unpacklo_epi32(ab0, cd0),
            _mm_unpackhi_epi32(ab0, cd0),
            _mm_unpacklo_epi32(ab1, cd1),
            _mm_unpackhi_epi32(ab1, cd1),
        ]
    }

    #[target_feature(enable = "avx2")]
    fn q8_dots(
        q: &[f32],
        rows: &[[quantinfer_core::Q8_0Block; 32]; 8],
        offset: usize,
    ) -> [__m256; 2] {
        let mut sums = [_mm256_set1_ps(-0.0); 2];
        for block in 0..4 {
            let keys = rows.each_ref().map(|row| &row[offset / 32 + block]);
            let scales = keys.map(|key| key.scale);
            // SAFETY: exactly eight contiguous F32 scales.
            let scales = unsafe { _mm256_loadu_ps(scales.as_ptr()) };
            for start in (0..32).step_by(8) {
                let codes = keys.map(|key| {
                    let bytes = &key.values[start..start + 8];
                    // SAFETY: loadl reads the eight bytes checked above.
                    unsafe { _mm_loadl_epi64(bytes.as_ptr().cast()) }
                });
                for (pair, cols) in byte_columns(codes).into_iter().enumerate() {
                    for (side, col) in [cols, _mm_srli_si128::<8>(cols)].into_iter().enumerate() {
                        let d = block * 32 + start + pair * 2 + side;
                        let signed = _mm256_cvtepi8_epi32(col);
                        // Match explicit dequantization before the dot product.
                        // Scaling a partial sum instead changes the rounding.
                        let k = _mm256_mul_ps(_mm256_cvtepi32_ps(signed), scales);
                        for h in 0..2 {
                            let x = _mm256_set1_ps(q[h * D + d]);
                            sums[h] = _mm256_add_ps(sums[h], _mm256_mul_ps(k, x));
                        }
                    }
                }
            }
        }
        sums
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn dots<T: crate::KvElement>(
        q: &[f32],
        k: &[T],
        offset: usize,
        scores: &mut [&mut [f32]; 2],
    ) {
        let scale = (D as f32).sqrt().recip();
        let chunks = k.chunks_exact(8 * T::ROW);
        let tail = chunks.remainder();
        for (i, rows) in chunks.enumerate() {
            let sums = if let Some(blocks) = T::q8_panel(rows) {
                q8_dots(q, blocks, offset)
            } else {
                let mut tile = [0.; 8 * D];
                let (rows, stride, base) = T::panel(rows, offset, &mut tile);
                let mut sums = [_mm256_set1_ps(-0.0); 2];
                for d in (0..D).step_by(8) {
                    for (j, col) in transpose(rows, stride, base + d).into_iter().enumerate() {
                        for h in 0..2 {
                            let x = _mm256_set1_ps(q[h * D + d + j]);
                            sums[h] = _mm256_add_ps(sums[h], _mm256_mul_ps(col, x));
                        }
                    }
                }
                sums
            };
            for h in 0..2 {
                let dst = &mut scores[h][i * 8..i * 8 + 8];
                // SAFETY: the destination slice contains exactly eight scores.
                unsafe {
                    _mm256_storeu_ps(
                        dst.as_mut_ptr(),
                        _mm256_mul_ps(sums[h], _mm256_set1_ps(scale)),
                    )
                };
            }
        }
        let start = (k.len() - tail.len()) / T::ROW;
        for (i, key) in tail.chunks_exact(T::ROW).enumerate() {
            let mut tile = [0.; D];
            let key = T::head(key, offset, &mut tile);
            for h in 0..2 {
                scores[h][start + i] = q[h * D..(h + 1) * D]
                    .iter()
                    .zip(key)
                    .map(|(x, y)| x * y)
                    .sum::<f32>()
                    * scale;
            }
        }
    }

    macro_rules! weighted {
        ($name:ident,$isa:literal,$lanes:literal,$zero:ident,$set:ident,$load:ident,$mul:ident,$add:ident,$store:ident) => {
            #[target_feature(enable=$isa)]
            pub(super) fn $name<T: crate::KvElement>(
                v: &[T],
                offset: usize,
                scores: [&mut [f32]; 2],
                out: &mut [f32],
                resume: bool,
            ) {
                let mut sums = [[$zero(); D / $lanes]; 2];
                if resume {
                    for (src, dst) in out.chunks_exact($lanes).zip(sums.iter_mut().flatten()) {
                        // SAFETY: each initialized output chunk holds one vector.
                        *dst = unsafe { $load(src.as_ptr()) };
                    }
                }
                for (i, row) in v.chunks_exact(T::ROW).enumerate() {
                    let weights = [$set(scores[0][i]), $set(scores[1][i])];
                    let mut tile = [0.; D];
                    for (j, col) in T::head(row, offset, &mut tile)
                        .chunks_exact($lanes)
                        .enumerate()
                    {
                        // SAFETY: each chunk contains a full vector.
                        let x = unsafe { $load(col.as_ptr()) };
                        for h in 0..2 {
                            sums[h][j] = $add(sums[h][j], $mul(weights[h], x));
                        }
                    }
                }
                for (dst, x) in out.chunks_exact_mut($lanes).zip(sums.into_iter().flatten()) {
                    // SAFETY: each destination contains one full vector.
                    unsafe { $store(dst.as_mut_ptr(), x) };
                }
            }
        };
    }
    weighted!(
        values256,
        "avx2",
        8,
        _mm256_setzero_ps,
        _mm256_set1_ps,
        _mm256_loadu_ps,
        _mm256_mul_ps,
        _mm256_add_ps,
        _mm256_storeu_ps
    );
    weighted!(
        values512,
        "avx512f",
        16,
        _mm512_setzero_ps,
        _mm512_set1_ps,
        _mm512_loadu_ps,
        _mm512_mul_ps,
        _mm512_add_ps,
        _mm512_storeu_ps
    );
}
