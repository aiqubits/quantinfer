//! Single-token 16:8:128 GQA. Each KV head feeds two adjacent query outputs.
//! Keys are transposed eight at a time, so every lane reduces in scalar order.
use super::SimdIsa;
#[cfg(target_arch = "x86_64")]
mod half_rows;

const D: usize = 128;
const KV: usize = 8 * D;
const SHORT_ROWS: usize = 256;
const STACK_ROWS: usize = 4096;
// Eight f32 score rows per token. Bound each long task to one MiB.
const GROUPED_ROWS: usize = 32768;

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

    fn pair_rows<T: crate::KvElement>(
        head: usize,
        q: &[f32],
        k: &[T],
        v: &[T],
        out: &[f32],
    ) -> usize {
        assert!(head < 8 && q.len() == 2 * D && out.len() == 2 * D);
        assert!(
            !k.is_empty()
                && matches!(T::ROW, 32 | KV)
                && k.len().is_multiple_of(T::ROW)
                && k.len() == v.len()
        );
        k.len() / T::ROW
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
        let n = Self::pair_rows(head, q, k, v, out);
        let mut stack;
        let mut heap;
        // Short contexts visit this path once per KV head. Initialize
        // only 2 KiB of scores per call instead of the full 32 KiB.
        let mut short;
        let scores = if n <= SHORT_ROWS {
            short = [0.; 2 * SHORT_ROWS];
            &mut short[..2 * n]
        } else if n <= STACK_ROWS {
            stack = [0.0; 2 * STACK_ROWS];
            &mut stack[..2 * n]
        } else {
            heap = vec![0.0; 2 * n];
            &mut heap[..]
        };
        self.run_pair(head, q, k, v, out, scores);
    }

    /// Compute a visible key/value prefix in caller-owned storage. Each
    /// query has exactly one writable score per key, with no padding.
    pub fn pair_with_scores<T: crate::KvElement>(
        self,
        head: usize,
        q: &[f32],
        k: &[T],
        v: &[T],
        out: &mut [f32],
        scores: &mut [f32],
    ) {
        let n = Self::pair_rows(head, q, k, v, out);
        assert_eq!(scores.len(), 2 * n);
        self.run_pair(head, q, k, v, out, scores);
    }

    fn run_pair<T: crate::KvElement>(
        self,
        head: usize,
        q: &[f32],
        k: &[T],
        v: &[T],
        out: &mut [f32],
        scores: &mut [f32],
    ) {
        let n = scores.len() / 2;
        let (a, b) = scores.split_at_mut(n);
        let mut scores = [a, b];
        // SAFETY: construction requires AVX2. Buffers contain complete rows and
        // the selected head is in range. Both score arrays have one entry per row.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::dots(q, k, head * D, &mut scores);
        }
        self.normalize_pair(&mut scores);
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
        let _ = (self.isa, head, q, k, v, out);
    }

    /// For long contiguous F32 contexts, reuse a 32-row span of KV pages
    /// across four adjacent KV heads. Two disjoint tasks cover the layer.
    /// Retain independent heads for more workers or compact storage.
    pub fn pairs_per_task<T: crate::KvElement>(rows: usize, workers: usize) -> usize {
        if workers <= 2
            && (1024..=GROUPED_ROWS).contains(&rows)
            && T::ROW == KV
            && size_of::<T>() == size_of::<f32>()
        {
            4
        } else {
            1
        }
    }

    /// Decode four adjacent pairs with one normalization over the entire
    /// visible sequence for each query. No copy of keys or values.
    #[inline(never)]
    pub fn four_pairs<T: crate::KvElement>(
        self,
        first: usize,
        q: &[f32],
        k: &[T],
        v: &[T],
        out: &mut [f32],
    ) {
        const TILE: usize = 32;
        assert!(first <= 4 && q.len() == 8 * D && out.len() == 8 * D);
        assert!(T::ROW == KV && !k.is_empty() && k.len().is_multiple_of(KV) && k.len() == v.len());
        let n = k.len() / KV;
        assert!(n <= GROUPED_ROWS);
        // Preserve the stack-only path through 4K. Longer sequences already
        // use heap scores in pair(). Combine four allocations per task and
        // keep the total number of score elements across the layer unchanged.
        let mut stack;
        let mut heap;
        let scores = if n <= STACK_ROWS {
            stack = [0.; 8 * STACK_ROWS];
            &mut stack[..8 * n]
        } else {
            heap = vec![0.; 8 * n];
            &mut heap[..]
        };
        for (tile, rows) in k.chunks(TILE * KV).enumerate() {
            let start = tile * TILE;
            let end = start + rows.len() / KV;
            for (j, pair) in scores.chunks_exact_mut(2 * n).enumerate() {
                let (s, t) = pair.split_at_mut(n);
                let query = &q[2 * j * D..][..2 * D];
                // SAFETY: construction checked AVX2. Each tile contains
                // complete visible KV rows and two matching score slices.
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    x86::dots(
                        query,
                        rows,
                        (first + j) * D,
                        &mut [&mut s[start..end], &mut t[start..end]],
                    )
                };
                #[cfg(not(target_arch = "x86_64"))]
                let _ = (query, s, t, start, end);
            }
        }
        for pair in scores.chunks_exact_mut(2 * n) {
            let (s, t) = pair.split_at_mut(n);
            Self::normalize(&mut [s, t]);
        }
        for (tile, rows) in v.chunks(TILE * KV).enumerate() {
            let start = tile * TILE;
            let end = start + rows.len() / KV;
            for (j, pair) in scores.chunks_exact_mut(2 * n).enumerate() {
                let (s, t) = pair.split_at_mut(n);
                let weights = [&mut s[start..end], &mut t[start..end]];
                let offset = (first + j) * D;
                let dst = &mut out[2 * j * D..][..2 * D];
                // SAFETY: same bounds and checked ISA as pair(). Each tile
                // resumes exactly the preceding tile's ordered accumulators.
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    match self.isa {
                        SimdIsa::Avx512 => x86::values512(rows, offset, weights, dst, start != 0),
                        SimdIsa::Avx2 => x86::values256(rows, offset, weights, dst, start != 0),
                        _ => unreachable!(),
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                let _ = (weights, offset, dst);
            }
        }
    }

    fn normalize_pair(self, scores: &mut [&mut [f32]; 2]) {
        // A complete score span is available for both continuous and
        // paged KV. Longer contexts and four-pair tiles keep the scalar path.
        #[cfg(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"))]
        if self.isa == SimdIsa::Avx512 && (32..=128).contains(&scores[0].len()) {
            for row in scores {
                // SAFETY: the constructor checked AVX-512F for this ISA.
                unsafe { x86::normalize_short(row) };
            }
            return;
        }
        Self::normalize(scores);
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
        self.normalize_pair(&mut [a, b]);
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
    use super::{half_rows, D, KV};
    use std::arch::x86_64::*;

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[target_feature(enable = "avx512f")]
    pub(super) fn normalize_short(row: &mut [f32]) {
        let (blocks, tail) = row.as_chunks_mut::<16>();
        let (groups, rest) = blocks.as_chunks::<4>();
        // Keep the running maximum as the second operand to ignore NaNs
        // like f32::max. Ties between signed zeros have identical expf.
        let mut peaks = [_mm512_set1_ps(f32::NEG_INFINITY); 4];
        for group in groups {
            for (peak, chunk) in peaks.iter_mut().zip(group) {
                // SAFETY: each chunk contains sixteen scores.
                let v = unsafe { _mm512_loadu_ps(chunk.as_ptr()) };
                *peak = _mm512_max_ps(v, *peak);
            }
        }
        let [a, b, c, d] = peaks;
        let mut peak = _mm512_max_ps(_mm512_max_ps(a, b), _mm512_max_ps(c, d));
        for chunk in rest {
            // SAFETY: the residual vectors are also complete.
            peak = _mm512_max_ps(unsafe { _mm512_loadu_ps(chunk.as_ptr()) }, peak);
        }
        let max = tail
            .iter()
            .copied()
            .fold(_mm512_reduce_max_ps(peak), f32::max);
        let m = _mm512_set1_ps(max);
        for chunk in blocks {
            // SAFETY: each input and output is one exclusive vector.
            unsafe {
                let v = _mm512_loadu_ps(chunk.as_ptr());
                _mm512_storeu_ps(chunk.as_mut_ptr(), _mm512_sub_ps(v, m));
            }
        }
        for v in tail {
            *v -= max;
        }
        crate::ordered_exp::exponentiate(row);
        // Preserve the original key order and the final division.
        let denominator = row.iter().copied().sum::<f32>();
        let d = _mm512_set1_ps(denominator);
        let (chunks, tail) = row.as_chunks_mut::<16>();
        for chunk in chunks {
            // SAFETY: each input and output is one exclusive vector.
            unsafe {
                let v = _mm512_loadu_ps(chunk.as_ptr());
                _mm512_storeu_ps(chunk.as_mut_ptr(), _mm512_div_ps(v, d));
            }
        }
        for v in tail {
            *v /= denominator;
        }
    }

    /// Load sixteen rows of a 16x16 tile and write its columns to `t`.
    #[inline]
    #[target_feature(enable = "avx512f")]
    pub(crate) fn transpose16(t: &mut [__m512; 16], load: impl Fn(usize) -> __m512) {
        // First transpose four independent 4x4 squares within each group.
        for r in (0..16).step_by(4) {
            let [a, b, c, d] = std::array::from_fn(|i| load(r + i));
            let ab0 = _mm512_unpacklo_ps(a, b);
            let ab1 = _mm512_unpackhi_ps(a, b);
            let cd0 = _mm512_unpacklo_ps(c, d);
            let cd1 = _mm512_unpackhi_ps(c, d);
            t[r] = _mm512_shuffle_ps::<0x44>(ab0, cd0);
            t[r + 1] = _mm512_shuffle_ps::<0xee>(ab0, cd0);
            t[r + 2] = _mm512_shuffle_ps::<0x44>(ab1, cd1);
            t[r + 3] = _mm512_shuffle_ps::<0xee>(ab1, cd1);
        }
        // Join matching quarters from all four groups of rows.
        for j in 0..4 {
            let a = _mm512_shuffle_f32x4::<0x88>(t[j], t[j + 4]);
            let b = _mm512_shuffle_f32x4::<0xdd>(t[j], t[j + 4]);
            let c = _mm512_shuffle_f32x4::<0x88>(t[j + 8], t[j + 12]);
            let d = _mm512_shuffle_f32x4::<0xdd>(t[j + 8], t[j + 12]);
            t[j] = _mm512_shuffle_f32x4::<0x88>(a, c);
            t[j + 4] = _mm512_shuffle_f32x4::<0x88>(b, d);
            t[j + 8] = _mm512_shuffle_f32x4::<0xdd>(a, c);
            t[j + 12] = _mm512_shuffle_f32x4::<0xdd>(b, d);
        }
    }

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

    const STREAM_ROWS: usize = 4096;

    // At 32 MiB or more, the K and V walks with a 4 KiB stride can miss
    // cache on each token. Only prefetch direct F32 storage. Compact
    // heads would spend cycles decoding the same data twice. All
    // reads, including lookahead, go through the element accessor.
    fn direct_f32<T: crate::KvElement>() -> bool {
        T::ROW == KV && size_of::<T>() == size_of::<f32>()
    }

    #[inline]
    #[target_feature(enable = "sse")]
    fn ahead<T: crate::KvElement, const N: usize>(rows: &[T], start: usize, offset: usize) {
        let Some(block) = rows.get(start * T::ROW..).and_then(|r| r.get(..N * T::ROW)) else {
            return;
        };
        for row in block.chunks_exact(T::ROW) {
            let mut scratch = [0.; D];
            for line in T::head(row, offset, &mut scratch).as_chunks::<16>().0 {
                _mm_prefetch::<_MM_HINT_T0>(line.as_ptr().cast());
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn dots<T: crate::KvElement>(
        q: &[f32],
        k: &[T],
        offset: usize,
        scores: &mut [&mut [f32]; 2],
    ) {
        if direct_f32::<T>() && k.len() / T::ROW >= STREAM_ROWS {
            dot_rows::<T, true>(q, k, offset, scores);
        } else {
            dot_rows::<T, false>(q, k, offset, scores);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn dot_rows<T: crate::KvElement, const STREAM: bool>(
        q: &[f32],
        k: &[T],
        offset: usize,
        scores: &mut [&mut [f32]; 2],
    ) {
        let scale = (D as f32).sqrt().recip();
        let chunks = k.chunks_exact(8 * T::ROW);
        let tail = chunks.remainder();
        for (i, rows) in chunks.enumerate() {
            if STREAM {
                ahead::<T, 8>(k, i * 8 + 8, offset);
            }
            score_tile(q, rows, offset, scores, i * 8, scale);
        }
        let start = (k.len() - tail.len()) / T::ROW;
        // A complete tile ending at the last visible key can repeat some
        // scores. Each lane overwrites its own score in exactly the same
        // order. Only the visible prefix contributes to normalization.
        if start != 0 && tail.len() >= 2 * T::ROW {
            let last = k.len() / T::ROW - 8;
            return score_tile(q, &k[last * T::ROW..], offset, scores, last, scale);
        }
        if !tail.is_empty() {
            short_scores(q, tail, offset, scores, start, scale);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn add_columns(q: &[f32], d: usize, cols: [__m256; 8], sums: &mut [__m256; 2]) {
        for (j, col) in cols.into_iter().enumerate() {
            for h in 0..2 {
                let x = _mm256_set1_ps(q[h * D + d + j]);
                sums[h] = _mm256_add_ps(sums[h], _mm256_mul_ps(col, x));
            }
        }
    }

    // A short page, chunk or single trailing key can fill fewer than eight lanes.
    // Borrow each complete head once, expanding compact storage only for
    // the rows present. Unused lanes never enter normalization.
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn short_scores<T: crate::KvElement>(
        q: &[f32],
        rows: &[T],
        offset: usize,
        scores: &mut [&mut [f32]; 2],
        start: usize,
        scale: f32,
    ) {
        let mut decoded = [[0.; D]; 8];
        let mut keys = [&[0.; D]; 8];
        for ((slot, tmp), row) in keys
            .iter_mut()
            .zip(&mut decoded)
            .zip(rows.chunks_exact(T::ROW))
        {
            *slot = T::head(row, offset, tmp);
        }
        let mut sums = [_mm256_set1_ps(-0.0); 2];
        for d in (0..D).step_by(8) {
            // SAFETY: all eight head references cover exactly D values.
            let vectors = keys.map(|key| unsafe { _mm256_loadu_ps(key.as_ptr().add(d)) });
            add_columns(q, d, transpose_registers(vectors), &mut sums);
        }
        let n = rows.len() / T::ROW;
        for (dst, sum) in scores.iter_mut().zip(sums) {
            let mut values = [0.; 8];
            // SAFETY: values has eight elements.
            unsafe {
                _mm256_storeu_ps(
                    values.as_mut_ptr(),
                    _mm256_mul_ps(sum, _mm256_set1_ps(scale)),
                )
            };
            dst[start..start + n].copy_from_slice(&values[..n]);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn score_tile<T: crate::KvElement>(
        q: &[f32],
        rows: &[T],
        offset: usize,
        scores: &mut [&mut [f32]; 2],
        start: usize,
        scale: f32,
    ) {
        let sums = if let Some(keys) =
            T::f16_rows(rows).filter(|_| std::arch::is_x86_feature_detected!("f16c"))
        {
            // SAFETY: the caller checks AVX2, and F16C is checked above.
            unsafe { half_rows::dots(q, keys, offset) }
        } else if let Some(blocks) = T::q8_panel(rows) {
            q8_dots(q, blocks, offset)
        } else {
            let mut tile = [0.; 8 * D];
            let (rows, stride, base) = T::panel(rows, offset, &mut tile);
            let mut sums = [_mm256_set1_ps(-0.0); 2];
            for d in (0..D).step_by(8) {
                add_columns(q, d, transpose(rows, stride, base + d), &mut sums);
            }
            sums
        };
        for h in 0..2 {
            let dst = &mut scores[h][start..start + 8];
            // SAFETY: the destination slice contains exactly eight scores.
            unsafe {
                _mm256_storeu_ps(
                    dst.as_mut_ptr(),
                    _mm256_mul_ps(sums[h], _mm256_set1_ps(scale)),
                )
            };
        }
    }

    // The full two-head accumulator requires 32 YMM registers. Keep
    // 32 coordinates per head in eight registers for eight token rows
    // and resume from the output. Page boundaries preserve the sums.
    #[target_feature(enable = "avx2")]
    fn values_tiled<T: crate::KvElement, const STREAM: bool>(
        v: &[T],
        offset: usize,
        scores: [&mut [f32]; 2],
        out: &mut [f32],
        resume: bool,
    ) {
        if !resume {
            out.fill(0.);
        }
        for (i, block) in v.chunks(8 * T::ROW).enumerate() {
            if STREAM {
                ahead::<T, 8>(v, i * 8 + 8, offset);
            }
            for j in (0..D).step_by(32) {
                let mut sums: [[__m256; 4]; 2] = std::array::from_fn(|h| {
                    std::array::from_fn(|u| {
                        let part = &out[h * D + j + 8 * u..][..8];
                        // SAFETY: each checked slice contains eight initialized floats.
                        unsafe { _mm256_loadu_ps(part.as_ptr()) }
                    })
                });
                for (r, row) in block.chunks_exact(T::ROW).enumerate() {
                    let mut decoded = [0.; D];
                    let cols = T::head(row, offset, &mut decoded);
                    let weights = [
                        _mm256_set1_ps(scores[0][8 * i + r]),
                        _mm256_set1_ps(scores[1][8 * i + r]),
                    ];
                    for (u, part) in cols[j..j + 32].as_chunks::<8>().0.iter().enumerate() {
                        // SAFETY: exactly eight values per chunk, no alignment required.
                        let x = unsafe { _mm256_loadu_ps(part.as_ptr()) };
                        for h in 0..2 {
                            sums[h][u] = _mm256_add_ps(sums[h][u], _mm256_mul_ps(x, weights[h]))
                        }
                    }
                }
                for (h, group) in sums.iter().enumerate() {
                    for (u, x) in group.iter().enumerate() {
                        let part = &mut out[h * D + j + 8 * u..][..8];
                        // SAFETY: one full output vector inside this head.
                        unsafe { _mm256_storeu_ps(part.as_mut_ptr(), *x) }
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn values256<T: crate::KvElement>(
        v: &[T],
        offset: usize,
        scores: [&mut [f32]; 2],
        out: &mut [f32],
        resume: bool,
    ) {
        if let Some(rows) = T::f16_rows(v).filter(|rows| {
            !resume && rows.len() >= 8 * KV && std::arch::is_x86_feature_detected!("f16c")
        }) {
            // SAFETY: AVX2 is required by the caller and F16C checked above.
            return unsafe { half_rows::values256(rows, offset, scores, out) };
        }
        if !direct_f32::<T>() {
            values256_full::<T, false>(v, offset, scores, out, resume);
        } else if v.len() / T::ROW >= STREAM_ROWS {
            values_tiled::<T, true>(v, offset, scores, out, resume);
        } else {
            values_tiled::<T, false>(v, offset, scores, out, resume);
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) fn values512<T: crate::KvElement>(
        v: &[T],
        offset: usize,
        scores: [&mut [f32]; 2],
        out: &mut [f32],
        resume: bool,
    ) {
        if let Some(rows) = T::f16_rows(v).filter(|rows| !resume && rows.len() >= 8 * KV) {
            return half_rows::values512(rows, offset, scores, out);
        }
        if direct_f32::<T>() && v.len() / T::ROW >= STREAM_ROWS {
            values512_full::<T, true>(v, offset, scores, out, resume);
        } else {
            values512_full::<T, false>(v, offset, scores, out, resume);
        }
    }

    macro_rules! weighted {
        ($name:ident,$isa:literal,$lanes:literal,$zero:ident,$set:ident,$load:ident,$mul:ident,$add:ident,$store:ident) => {
            #[target_feature(enable=$isa)]
            pub(super) fn $name<T: crate::KvElement, const STREAM: bool>(
                v: &[T],
                offset: usize,
                scores: [&mut [f32]; 2],
                out: &mut [f32],
                resume: bool,
            ) {
                let mut sums = [[$zero(); D / $lanes]; 2];
                if resume {
                    for (src, dst) in out.chunks_exact($lanes).zip(sums.as_flattened_mut()) {
                        // SAFETY: each initialized output chunk holds one vector.
                        *dst = unsafe { $load(src.as_ptr()) };
                    }
                }
                for (i, row) in v.chunks_exact(T::ROW).enumerate() {
                    if STREAM {
                        ahead::<T, 1>(v, i + 8, offset);
                    }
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
                // Keep the two contiguous heads borrowed. Consuming the
                // nested arrays via flatten can copy full vectors to the
                // stack on every page and 32-token decode tile.
                for (dst, x) in out
                    .chunks_exact_mut($lanes)
                    .zip(sums.as_flattened().iter().copied())
                {
                    // SAFETY: each destination contains one full vector.
                    unsafe { $store(dst.as_mut_ptr(), x) };
                }
            }
        };
    }
    weighted!(
        values256_full,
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
        values512_full,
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

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn data(n: usize, mut seed: u32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed as i32 as f32 / (1u32 << 30) as f32
            })
            .collect()
    }

    fn equal_bits(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (i, (a, b)) in a.iter().zip(b).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "element {i}");
        }
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    fn short_decode_normalization_matches_ordered_scalar_across_tails() {
        let Some(kernel) = GqaDecode::for_isa(SimdIsa::Avx512) else {
            return;
        };
        for n in 31..=129 {
            for peak in [0, n / 2, n - 1] {
                let mut a = data(n, n as u32);
                a[peak] = 3.;
                let mut b = vec![-0.; n];
                for (i, value) in b.iter_mut().enumerate().skip(1) {
                    *value = [
                        0.,
                        -0.,
                        -f32::from_bits(1),
                        -80.,
                        -81.,
                        -105.,
                        f32::NEG_INFINITY,
                    ][i % 7];
                }
                b[peak] = 0.;
                let (mut left, mut right) = (a.clone(), b.clone());
                GqaDecode::normalize(&mut [&mut left, &mut right]);
                kernel.normalize_pair(&mut [&mut a, &mut b]);
                equal_bits(&a, &left);
                equal_bits(&b, &right);
            }
        }
    }

    #[test]
    fn score_tail_matches_scalar_for_each_storage_and_remainder() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        const ROWS: usize = 33;
        let mut keys = data(ROWS * KV, 95);
        for (index, key) in keys.iter_mut().step_by(47).enumerate() {
            *key = [0., -0., f32::from_bits(1), -f32::MIN_POSITIVE][index % 4];
        }
        let queries = data(2 * D, 812);
        let half: Vec<_> = keys.iter().copied().map(half::f16::from_f32).collect();
        let quantized: Vec<_> = keys
            .as_chunks::<32>()
            .0
            .iter()
            .enumerate()
            .map(|(i, row)| quantinfer_core::Q8_0Block {
                scale: (1 + i % 7) as f32 / 131.0,
                values: std::array::from_fn(|j| (row[j] * 63.0) as i8),
            })
            .collect();

        fn check<T: crate::KvElement>(keys: &[T], q: &[f32]) {
            let scale = (D as f32).sqrt().recip();
            for n in 1..=ROWS {
                let visible = &keys[..n * T::ROW];
                for offset in [0, 7 * D] {
                    let mut a = [f32::NAN; ROWS + 1];
                    let mut b = [f32::NAN; ROWS + 1];
                    // SAFETY: AVX2 checked above. The score slices cover
                    // every complete visible row and two query heads.
                    unsafe {
                        x86::dots(q, visible, offset, &mut [&mut a[..n], &mut b[..n]]);
                    }
                    assert!(a[n].is_nan() && b[n].is_nan());
                    for (i, row) in visible.chunks_exact(T::ROW).enumerate() {
                        let mut tmp = [0.; D];
                        let key = T::head(row, offset, &mut tmp);
                        for (head, score) in q.as_chunks::<D>().0.iter().zip([a[i], b[i]]) {
                            let expected =
                                head.iter().zip(key).map(|(x, y)| x * y).sum::<f32>() * scale;
                            assert_eq!(score.to_bits(), expected.to_bits(), "rows {n}, row {i}");
                        }
                    }
                }
            }
        }
        check(&keys, &queries);
        check(&half, &queries);
        check(&quantized, &queries);
    }

    #[test]
    fn q8_value_heads_follow_key_order_across_block_and_vector_boundaries() {
        use quantinfer_core::Q8_0Block;
        let v: Vec<_> = (0..257 * 32)
            .map(|i| Q8_0Block {
                scale: match i % 19 {
                    0 => f32::from_bits(1),
                    1 => 0.,
                    _ => (1 + i % 13) as f32 / 173.,
                },
                values: std::array::from_fn(|j| (i * 53 + j * 29) as i8),
            })
            .collect();
        let mut a = data(257, 787);
        let mut b = data(257, 123);
        for isa in [SimdIsa::Avx2, SimdIsa::Avx512] {
            if GqaDecode::for_isa(isa).is_none() {
                continue;
            }
            for n in [1, 7, 8, 26, 31, 32, 33, 127, 257] {
                let rows = &v[..n * 32];
                for head in 0..8 {
                    let mut expected = [0.; 2 * D];
                    for (i, row) in rows.as_chunks::<32>().0.iter().enumerate() {
                        for j in 0..D {
                            let block = &row[head * 4 + j / 32];
                            let x = f32::from(block.values[j % 32]) * block.scale;
                            expected[j] += a[i] * x;
                            expected[D + j] += b[i] * x;
                        }
                    }
                    let mut got = [f32::NAN; 2 * D];
                    let scores = [&mut a[..n], &mut b[..n]];
                    // SAFETY: the constructor checked the selected ISA. The
                    // scores span exactly n complete rows for the head pair.
                    unsafe {
                        match isa {
                            SimdIsa::Avx2 => {
                                x86::values256(rows, head * D, scores, &mut got, false)
                            }
                            SimdIsa::Avx512 => {
                                x86::values512(rows, head * D, scores, &mut got, false)
                            }
                            _ => unreachable!(),
                        }
                    }
                    equal_bits(&got, &expected);
                }
            }
        }
    }

    #[test]
    fn half_decode_matches_expanded_keys_and_values_across_vector_tails() {
        use half::f16;

        let half_data = |seed| {
            let mut rows: Vec<_> = data(1031 * KV, seed)
                .into_iter()
                .map(f16::from_f32)
                .collect();
            for (i, x) in rows.iter_mut().step_by(53).enumerate() {
                *x = f16::from_bits([0x0001, 0x8000, 0x03ff, 0x8001][i % 4]);
            }
            let expanded = rows.iter().map(|x| x.to_f32()).collect::<Vec<_>>();
            (rows, expanded)
        };
        let q = data(2 * D, 93);
        let (key, fk) = half_data(13);
        let (value, fv) = half_data(125);
        for isa in [SimdIsa::Avx2, SimdIsa::Avx512] {
            let Some(kernel) = GqaDecode::for_isa(isa) else {
                continue;
            };
            for n in [1, 7, 8, 9, 15, 26, 32, 33, 255, 256, 257, 1031] {
                let end = n * KV;
                for head in 0..8 {
                    let mut expected = [0.; 2 * D];
                    let mut actual = [f32::NAN; 2 * D];
                    kernel.pair(head, &q, &fk[..end], &fv[..end], &mut expected);
                    kernel.pair(head, &q, &key[..end], &value[..end], &mut actual);
                    equal_bits(&expected, &actual);
                }
            }
            // Public grouped entry points also allow half rows. Later
            // tiles have to continue the preceding partial sums.
            let q = data(KV, 47);
            let mut expected = [0.; KV];
            let mut actual = [f32::NAN; KV];
            kernel.four_pairs(4, &q, &fk, &fv, &mut expected);
            kernel.four_pairs(4, &q, &key, &value, &mut actual);
            equal_bits(&expected, &actual);
        }
    }

    #[test]
    fn grouped_decode_matches_both_pairs_with_short_and_full_tiles() {
        assert_eq!(GqaDecode::pairs_per_task::<f32>(1023, 1), 1);
        assert_eq!(GqaDecode::pairs_per_task::<f32>(1024, 2), 4);
        assert_eq!(GqaDecode::pairs_per_task::<f32>(2048, 3), 1);
        assert_eq!(GqaDecode::pairs_per_task::<half::f16>(2048, 1), 1);
        assert_eq!(
            GqaDecode::pairs_per_task::<quantinfer_core::Q8_0Block>(2048, 1),
            1
        );
        assert_eq!(GqaDecode::pairs_per_task::<f32>(STACK_ROWS, 1), 4);
        assert_eq!(GqaDecode::pairs_per_task::<f32>(STACK_ROWS + 1, 1), 4);
        assert_eq!(GqaDecode::pairs_per_task::<f32>(GROUPED_ROWS, 2), 4);
        assert_eq!(GqaDecode::pairs_per_task::<f32>(GROUPED_ROWS + 1, 1), 1);
        let q = data(2 * KV, 47);
        let k = data((STACK_ROWS + 33) * KV, 13);
        let v = data(k.len(), 125);
        for isa in [SimdIsa::Avx2, SimdIsa::Avx512] {
            let Some(kernel) = GqaDecode::for_isa(isa) else {
                continue;
            };
            for n in [
                1,
                7,
                8,
                31,
                32,
                33,
                SHORT_ROWS - 1,
                SHORT_ROWS,
                SHORT_ROWS + 1,
                1024,
                1031,
                2049,
                2080,
                STACK_ROWS,
                STACK_ROWS + 1,
                STACK_ROWS + 33,
            ] {
                let k = &k[..n * KV];
                let v = &v[..n * KV];
                let mut expected = [0.; 2 * KV];
                let mut got = [f32::NAN; 2 * KV];
                for (head, dst) in expected
                    .as_chunks_mut::<{ 2 * D }>()
                    .0
                    .iter_mut()
                    .enumerate()
                {
                    kernel.pair(head, &q[head * 2 * D..][..2 * D], k, v, dst);
                }
                for (i, dst) in got.as_chunks_mut::<KV>().0.iter_mut().enumerate() {
                    kernel.four_pairs(4 * i, &q[i * KV..][..KV], k, v, dst);
                }
                equal_bits(&expected, &got);
            }
        }
    }

    #[test]
    fn split_pages_resume_value_accumulators_and_skip_invisible_rows() {
        let q = data(2 * D, 100);
        for isa in [SimdIsa::Avx2, SimdIsa::Avx512] {
            let Some(kernel) = GqaDecode::for_isa(isa) else {
                continue;
            };
            for split in 1..=17 {
                let n = split + 13;
                let mut keys = data((n + 3) * KV, 77);
                let mut values = data((n + 3) * KV, 310);
                keys[n * KV..].fill(f32::NAN);
                values[n * KV..].fill(f32::INFINITY);
                let pages = |x: &[f32]| {
                    x.chunks(split * KV)
                        .map(|s| Arc::new(s.to_vec()))
                        .collect::<Vec<_>>()
                };
                let k = pages(&keys);
                let v = pages(&values);
                let mut out = [f32::NAN; 2 * D];
                let mut expected = [0.; 2 * D];
                let mut scores = vec![f32::NAN; 2 * n];
                for head in [0, 7] {
                    kernel.pair(head, &q, &keys[..n * KV], &values[..n * KV], &mut expected);
                    kernel.paged_pair(head, &q, &k, &v, &mut out, &mut scores);
                    assert!(out.iter().all(|x| x.is_finite()));
                    equal_bits(&expected, &out);
                }
            }
        }
    }

    // Measure both implementations with the same scratch layout. This also
    // keeps the short AVX-512 case as an unchanged control.
    fn layer(
        isa: SimdIsa,
        baseline: bool,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        out: &mut [f32],
        scratch: &mut [f32],
    ) {
        for (head, dst) in out.as_chunks_mut::<{ 2 * D }>().0.iter_mut().enumerate() {
            let offset = head * D;
            let (a, b) = scratch.split_at_mut(k.len() / KV);
            let mut scores = [a, b];
            let query = &q[2 * offset..][..2 * D];
            // SAFETY: the probe checks AVX2 and the selected ISA. Each call
            // has a full pair of heads and two score slices of visible length.
            unsafe {
                if baseline {
                    x86::dot_rows::<_, false>(query, k, offset, &mut scores);
                } else {
                    x86::dots(query, k, offset, &mut scores);
                }
                GqaDecode::normalize(&mut scores);
                match (isa, baseline) {
                    (SimdIsa::Avx512, true) => {
                        x86::values512_full::<_, false>(v, offset, scores, dst, false)
                    }
                    (SimdIsa::Avx512, false) => x86::values512(v, offset, scores, dst, false),
                    (SimdIsa::Avx2, true) => {
                        x86::values256_full::<_, false>(v, offset, scores, dst, false)
                    }
                    (SimdIsa::Avx2, false) => x86::values256(v, offset, scores, dst, false),
                    _ => unreachable!(),
                }
            }
        }
    }

    #[test]
    #[ignore = "release only, nine paired contiguous decode measurements"]
    fn decode_stream_probe() {
        let q = data(2 * KV, 91);
        let keys = data(16384 * KV, 77);
        let values = data(keys.len(), 310);
        for isa in [SimdIsa::Avx2, SimdIsa::Avx512] {
            if GqaDecode::for_isa(isa).is_none() {
                continue;
            }
            for n in [26, 256, 2048, 4096, 8193, 16384] {
                let mut scores = vec![0.; 2 * n];
                let mut out = [[0.; 2 * KV]; 2];
                let mut times = [[0u128; 9]; 2];
                let loops = (4096 / n).max(1);
                for i in 0..10 {
                    for j in [i % 2, 1 - i % 2] {
                        let begin = std::time::Instant::now();
                        for _ in 0..loops {
                            layer(
                                isa,
                                j == 0,
                                &q,
                                &keys[..n * KV],
                                &values[..n * KV],
                                &mut out[j],
                                &mut scores,
                            );
                            std::hint::black_box(&out[j]);
                        }
                        let elapsed = begin.elapsed().as_nanos();
                        if i != 0 {
                            times[j][i - 1] = elapsed / loops as u128;
                        }
                    }
                    equal_bits(&out[0], &out[1]);
                }
                for t in &mut times {
                    t.sort_unstable();
                }
                eprintln!(
                    "decode {isa:?} n={n} full_ns={} candidate_ns={} ratio={:.4}",
                    times[0][4],
                    times[1][4],
                    times[1][4] as f64 / times[0][4] as f64
                );
            }
        }
    }
}
