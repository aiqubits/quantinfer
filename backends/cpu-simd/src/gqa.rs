//! Four causal query positions share a KV head. Two query heads per position
//! occupy adjacent AVX2 lanes. Neither dot products nor softmax are reassociated.

#[cfg(target_arch = "x86_64")]
mod batched;
mod dense;
#[cfg(target_arch = "x86_64")]
mod divide;
pub use dense::DenseAttention;

mod online;
pub use online::{gqa_online, gqa_online_avx2};

mod wide;
pub use wide::gqa_wide;

const DIM: usize = 128;
const KV: usize = 8 * DIM;
const Q: usize = 2 * KV;
const ROWS: usize = 4;
const LANES: usize = ROWS * 2;

/// Read only the visible 128-wide head. Offsets count logical values.
/// Conversion of compact types is bounded by the current key or value tile.
pub trait KvElement: Sized + Sync {
    /// Number of physical storage units per token for 8 heads of width 128.
    const ROW: usize = KV;
    /// Allow the backend to partition extra score spans for long prefills.
    const BATCH_PREFILL: bool = false;
    /// Borrow complete half rows for fused SIMD conversion.
    fn f16_rows(_input: &[Self]) -> Option<&[half::f16]> {
        None
    }
    /// Native blocks for an eight-key panel, when the decoder can transpose
    /// signed bytes before expanding them. Other types use the F32 panel.
    fn q8_panel(_input: &[Self]) -> Option<&[[quantinfer_core::Q8_0Block; 32]; 8]> {
        None
    }
    /// Return a head borrowed from the input or decoded into scratch.
    fn head<'a>(input: &'a [Self], offset: usize, scratch: &'a mut [f32; 128]) -> &'a [f32; 128];
    fn panel<'a>(
        input: &'a [Self],
        offset: usize,
        scratch: &'a mut [f32; 1024],
    ) -> (&'a [f32], usize, usize) {
        for (i, out) in scratch.as_chunks_mut::<DIM>().0.iter_mut().enumerate() {
            // A borrowed head need not write to scratch. For an in-place
            // decoder the source and destination are already the same array.
            *out = *Self::head(&input[i * Self::ROW..(i + 1) * Self::ROW], offset, out);
        }
        (scratch, DIM, 0)
    }
}

impl KvElement for f32 {
    const BATCH_PREFILL: bool = true;
    #[inline]
    fn head<'a>(input: &'a [Self], offset: usize, _: &'a mut [f32; 128]) -> &'a [f32; 128] {
        input[offset..offset + DIM].try_into().unwrap()
    }
    #[inline]
    fn panel<'a>(
        input: &'a [Self],
        offset: usize,
        _: &'a mut [f32; 1024],
    ) -> (&'a [f32], usize, usize) {
        (input, KV, offset)
    }
}

// Expand a whole head in one target-feature call. Calling the generic
// slice converter from an AVX2-only function can cross the F16C
// feature boundary once per eight elements.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx,f16c")]
fn expand_half(src: &[half::f16; DIM], dst: &mut [f32; DIM]) {
    use std::arch::x86_64::*;
    for (x, y) in src
        .as_chunks::<8>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<8>().0)
    {
        // SAFETY: each source contains eight half values and each destination
        // contains eight floats. Both vector accesses permit unaligned data.
        unsafe {
            let v = _mm256_cvtph_ps(_mm_loadu_si128(x.as_ptr().cast()));
            _mm256_storeu_ps(y.as_mut_ptr(), v);
        }
    }
}

impl KvElement for half::f16 {
    #[inline]
    fn f16_rows(input: &[Self]) -> Option<&[half::f16]> {
        Some(input)
    }

    #[inline]
    fn head<'a>(input: &'a [Self], offset: usize, scratch: &'a mut [f32; 128]) -> &'a [f32; 128] {
        use half::slice::HalfFloatSliceExt;
        let src = &input[offset..offset + DIM];
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx") && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: both features were checked and src is exactly one head.
            unsafe { expand_half(src.try_into().unwrap(), scratch) };
            return scratch;
        }
        src.convert_to_f32_slice(scratch);
        scratch
    }
}

impl KvElement for quantinfer_core::Q8_0Block {
    const ROW: usize = KV / quantinfer_core::Q8_0_BLOCK_SIZE;

    #[inline]
    fn q8_panel(input: &[Self]) -> Option<&[[Self; 32]; 8]> {
        let (rows, tail) = input.as_chunks::<32>();
        if !tail.is_empty() {
            return None;
        }
        rows.try_into().ok()
    }

    #[inline(always)]
    fn head<'a>(input: &'a [Self], offset: usize, scratch: &'a mut [f32; DIM]) -> &'a [f32; DIM] {
        use quantinfer_core::Q8_0_BLOCK_SIZE as BLOCK;
        let first = offset / BLOCK;
        for (block, dst) in input[first..first + DIM / BLOCK]
            .iter()
            .zip(scratch.as_chunks_mut::<BLOCK>().0)
        {
            for (out, &code) in dst.iter_mut().zip(&block.values) {
                *out = f32::from(code) * block.scale;
            }
        }
        scratch
    }
}

/// Ordered F32 GQA for 16 query heads, 8 KV heads and head width 128.
/// Returns None for inconsistent buffers, Some(0) for scalar fallback, or
/// the number of complete output tokens. Pass a zeroed query-shaped output.
/// All rows remaining for scalar evaluation stay zero.
pub fn gqa_prefill_16x8x128(
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    start: usize,
    output: &mut [f32],
) -> Option<usize> {
    gqa_with_scores(queries, keys, values, start, output, None)
}

/// With caller-provided scores, all complete four-row groups can use SIMD.
/// Without them, the output suffix holds scratch for small F32 prompts.
pub fn gqa_with_scores<T: KvElement>(
    queries: &[f32],
    keys: &[T],
    values: &[T],
    start: usize,
    output: &mut [f32],
    scratch: Option<&mut Vec<f32>>,
) -> Option<usize> {
    run(
        queries,
        keys,
        values,
        start,
        output,
        scratch.map(Scores::Grow),
    )
}

/// Use caller-partitioned score storage for complete query tiles. Each
/// partition is exclusive to one worker. The causal offset is absolute.
/// Each extra complete 8-lane score span allows another four queries
/// to reuse the same key and value loads, up to 32 queries in flight.
pub fn gqa_with_buffer<T: KvElement>(
    queries: &[f32],
    keys: &[T],
    values: &[T],
    start: usize,
    output: &mut [f32],
    scores: &mut [f32],
) -> Option<usize> {
    run(
        queries,
        keys,
        values,
        start,
        output,
        Some(Scores::Slice(scores)),
    )
}

#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
enum Scores<'a> {
    Grow(&'a mut Vec<f32>),
    Slice(&'a mut [f32]),
}

fn run<T: KvElement>(
    queries: &[f32],
    keys: &[T],
    values: &[T],
    start: usize,
    output: &mut [f32],
    scratch: Option<Scores<'_>>,
) -> Option<usize> {
    match T::ROW {
        KV => run_strided::<T, KV>(queries, keys, values, start, output, scratch),
        1 => run_strided::<T, 1>(queries, keys, values, start, output, scratch),
        32 => run_strided::<T, 32>(queries, keys, values, start, output, scratch),
        _ => None,
    }
}

fn run_strided<T: KvElement, const STRIDE: usize>(
    queries: &[f32],
    keys: &[T],
    values: &[T],
    start: usize,
    output: &mut [f32],
    scratch: Option<Scores<'_>>,
) -> Option<usize> {
    let (queries, q_tail) = queries.as_chunks::<Q>();
    let (keys, k_tail) = keys.as_chunks::<STRIDE>();
    let end = start.checked_add(queries.len())?;
    if !q_tail.is_empty()
        || !k_tail.is_empty()
        || keys.len() < end
        || values.len() != keys.len() * STRIDE
        || output.len() != queries.len() * Q
    {
        return None;
    }
    let spare = if scratch.is_some() {
        0
    } else {
        end.div_ceil(Q / LANES)
    };
    let rows = queries.len().saturating_sub(spare) / ROWS * ROWS;
    if (scratch.is_none() && end <= 256) || rows == 0 {
        return Some(0);
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        let (prefix, suffix) = output.split_at_mut(rows * Q);
        let count = end.checked_mul(LANES)?;
        let borrowed = scratch.is_none();
        let scores = match scratch {
            Some(Scores::Grow(buf)) => {
                if buf.len() < count {
                    buf.try_reserve_exact(count - buf.len()).ok()?;
                    buf.resize(count, 0.);
                }
                &mut buf[..count]
            }
            Some(Scores::Slice(buf)) => {
                let groups = (buf.len() / count).clamp(1, 8);
                buf.get_mut(..count * groups)?
            }
            None => &mut suffix[..count],
        };
        // SAFETY: AVX2 is available. The checked complete rows and disjoint
        // slices bound the output prefix and all visible KV and score rows.
        unsafe {
            if scores.len() > count {
                batched::prefill(
                    &queries[..rows],
                    keys,
                    values.as_chunks::<STRIDE>().0,
                    start,
                    prefix.as_chunks_mut::<Q>().0,
                    scores.as_chunks_mut::<LANES>().0,
                );
            } else {
                x86::prefill(
                    &queries[..rows],
                    keys,
                    values.as_chunks::<STRIDE>().0,
                    start,
                    prefix.as_chunks_mut::<Q>().0,
                    scores.as_chunks_mut::<LANES>().0,
                );
            }
        }
        if borrowed {
            scores.fill(0.0);
        }
        return Some(rows);
    }
    Some(0)
}

// Once the visible K + V footprint exceeds about 7 MiB, finish
// successive query tiles for one KV head before streaming another.
// Below that threshold keep the original short-prefix traversal.
#[cfg(target_arch = "x86_64")]
fn head_first<T: KvElement>(end: usize) -> bool {
    let bytes_per_token = 2 * T::ROW * size_of::<T>();
    end > (7 * 1024 * 1024) / bytes_per_token.max(1)
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    // Generic GQA kernels can be instantiated by a downstream crate.
    // Keep vector loads and stores in their inner loops across that boundary.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn load(row: &[f32; LANES]) -> __m256 {
        // SAFETY: exactly eight initialized floats, no alignment required.
        unsafe { _mm256_loadu_ps(row.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn store(row: &mut [f32; LANES], data: __m256) {
        // SAFETY: the exclusive row has room for all eight floats.
        unsafe { _mm256_storeu_ps(row.as_mut_ptr(), data) }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn prefill<T: KvElement, const STRIDE: usize>(
        queries: &[[f32; Q]],
        keys: &[[T; STRIDE]],
        values: &[[T; STRIDE]],
        start: usize,
        output: &mut [[f32; Q]],
        scores: &mut [[f32; LANES]],
    ) {
        let prefix = batched::compact_prefix(queries, keys, values, start, output);
        let queries = &queries[prefix..];
        let output = &mut output[prefix..];
        let start = start + prefix;
        let tiles = queries.as_chunks::<ROWS>().0;
        let outputs = output.as_chunks_mut::<ROWS>().0;
        let span = if head_first::<T>(start + queries.len()) {
            tiles.len().max(1)
        } else {
            1
        };
        for (batch, (queries, outputs)) in
            tiles.chunks(span).zip(outputs.chunks_mut(span)).enumerate()
        {
            for head in 0..8 {
                let offset = head * DIM;
                for (index, (query, out)) in queries.iter().zip(outputs.iter_mut()).enumerate() {
                    let end = start + (batch * span + index + 1) * ROWS;
                    let scores = &mut scores[..end];
                    let mut transposed = [_mm256_setzero_ps(); DIM];
                    for (d, column) in transposed.iter_mut().enumerate() {
                        let row = std::array::from_fn(|lane| {
                            query[lane / 2][offset * 2 + (lane % 2) * DIM + d]
                        });
                        *column = load(&row);
                    }
                    // Interleave four independent keys to hide add latency. Each
                    // lane still accumulates dimensions 0..128 in the same order.
                    let full = end / 4 * 4;
                    for k in (0..full).step_by(4) {
                        dot::<4, _, STRIDE>(
                            &transposed,
                            &keys[k..k + 4],
                            offset,
                            &mut scores[k..k + 4],
                        );
                    }
                    for k in full..end {
                        dot::<1, _, STRIDE>(
                            &transposed,
                            &keys[k..k + 1],
                            offset,
                            &mut scores[k..k + 1],
                        );
                    }
                    normalize(scores);
                    weighted_sum(&values[..end], offset, scores, out);
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn dot<const N: usize, T: KvElement, const STRIDE: usize>(
        query: &[__m256; DIM],
        keys: &[[T; STRIDE]],
        offset: usize,
        scores: &mut [[f32; LANES]],
    ) {
        let mut decoded = [[0.; DIM]; N];
        let mut iter = keys.iter();
        let rows = decoded
            .each_mut()
            .map(|dst| T::head(iter.next().unwrap(), offset, dst));
        let mut sums = [_mm256_set1_ps(-0.0); N];
        for (d, &q) in query.iter().enumerate() {
            for i in 0..N {
                let k = _mm256_set1_ps(rows[i][d]);
                sums[i] = _mm256_add_ps(sums[i], _mm256_mul_ps(q, k));
            }
        }
        let scale = _mm256_set1_ps((DIM as f32).sqrt().recip());
        for i in 0..N {
            store(&mut scores[i], _mm256_mul_ps(sums[i], scale));
        }
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    use crate::ordered_exp::avx2::exponentiate;

    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    // Keep scalar exp separate from vector operations to avoid spilling
    // live vector accumulators across every libm call.
    #[inline(never)]
    fn exponentiate(values: &mut [f32]) {
        for v in values {
            *v = v.exp();
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn normalize(scores: &mut [[f32; LANES]]) {
        // One tile holds two heads for each of four causal positions.
        // Keep every visible lane's denominator in key order.
        debug_assert!(scores.len() >= ROWS);
        // Across the last ROWS - 1 keys, exactly half the lanes are visible.
        const TAIL_SCORES: usize = (ROWS - 1) * LANES / 2;
        let track_minimum = crate::gqa::divide::in_range(scores.len());
        let common = scores.len() - (ROWS - 1);
        let (visible, tail) = scores.split_at_mut(common);
        // Four independent chains hide MAXPS latency. The second operand
        // keeps the running maximum on NaN. Either sign of a tied zero
        // gives the same exponential. Only the maximum is regrouped.
        let (groups, leftover) = visible.as_chunks::<4>();
        let mut maxima = [_mm256_set1_ps(f32::NEG_INFINITY); 4];
        for group in groups {
            for (peak, row) in maxima.iter_mut().zip(group) {
                *peak = _mm256_max_ps(load(row), *peak);
            }
        }
        let [a, b, c, d] = maxima;
        let mut peaks = _mm256_max_ps(_mm256_max_ps(a, b), _mm256_max_ps(c, d));
        for row in leftover {
            peaks = _mm256_max_ps(load(row), peaks);
        }
        peaks = _mm256_max_ps(_mm256_blend_ps::<0xfc>(peaks, load(&tail[0])), peaks);
        peaks = _mm256_max_ps(_mm256_blend_ps::<0xf0>(peaks, load(&tail[1])), peaks);
        peaks = _mm256_max_ps(_mm256_blend_ps::<0xc0>(peaks, load(&tail[2])), peaks);
        // Finish each full block while it is hot. Keep the exact key
        // order across blocks and pack only the final causal triangle.
        const BLOCK: usize = 16;
        let (blocks, rest) = visible.as_chunks_mut::<BLOCK>();
        let mut minimum = _mm256_set1_ps(1.);
        let mut totals = _mm256_setzero_ps();
        for block in blocks {
            for row in block.iter_mut() {
                store(row, _mm256_sub_ps(load(row), peaks));
            }
            exponentiate(block.as_flattened_mut());
            for row in block {
                if track_minimum {
                    minimum = _mm256_min_ps(minimum, load(row));
                }
                totals = _mm256_add_ps(totals, load(row));
            }
        }
        let first = common - rest.len();
        for row in rest {
            store(row, _mm256_sub_ps(load(row), peaks));
        }
        // Pack the last key's two scores into the first key's two
        // inactive lanes. The middle key contributes four more scores.
        let swap = _mm256_setr_epi32(6, 7, 2, 3, 4, 5, 0, 1);
        let pair = _mm256_blend_ps::<3>(
            load(&tail[0]),
            _mm256_permutevar8x32_ps(load(&tail[2]), swap),
        );
        let max_pair = _mm256_blend_ps::<3>(peaks, _mm256_permutevar8x32_ps(peaks, swap));
        store(&mut tail[0], _mm256_sub_ps(pair, max_pair));
        let mid = _mm_sub_ps(
            _mm256_extractf128_ps::<1>(load(&tail[1])),
            _mm256_extractf128_ps::<1>(peaks),
        );
        store(&mut tail[1], _mm256_zextps128_ps256(mid));
        exponentiate(&mut scores.as_flattened_mut()[first * LANES..common * LANES + TAIL_SCORES]);
        let (visible, tail) = scores.split_at_mut(common);
        for row in &visible[first..] {
            if track_minimum {
                minimum = _mm256_min_ps(minimum, load(row));
            }
            totals = _mm256_add_ps(totals, load(row));
        }
        // Restore key order and poison the unused slots. A future
        // key must never participate in either reduction.
        let masked = _mm256_set1_ps(f32::NAN);
        let pair = load(&tail[0]);
        let a = _mm256_blend_ps::<0xfc>(masked, pair);
        let b = _mm256_permute2f128_ps::<0x20>(masked, load(&tail[1]));
        let c = _mm256_blend_ps::<0xc0>(masked, _mm256_permutevar8x32_ps(pair, swap));
        store(&mut tail[0], a);
        store(&mut tail[1], b);
        store(&mut tail[2], c);
        totals = _mm256_blend_ps::<0xfc>(totals, _mm256_add_ps(totals, a));
        totals = _mm256_blend_ps::<0xf0>(totals, _mm256_add_ps(totals, b));
        totals = _mm256_blend_ps::<0xc0>(totals, _mm256_add_ps(totals, c));
        crate::gqa::divide::narrow(scores, common, totals, minimum);
    }

    #[target_feature(enable = "avx2")]
    fn weighted_sum<T: KvElement, const STRIDE: usize>(
        values: &[[T; STRIDE]],
        offset: usize,
        scores: &[[f32; LANES]],
        out: &mut [[f32; Q]],
    ) {
        let mut sums = [[_mm256_setzero_ps(); DIM / LANES]; LANES];
        for (k, (row, weights)) in values.iter().zip(scores).enumerate() {
            let mut decoded = [0.; DIM];
            let cols = T::head(row, offset, &mut decoded).as_chunks::<LANES>().0;
            // Mask the future values as well as the scores. Multiplication by
            // zero would still propagate non-finite values from future tokens.
            let first = (k + ROWS).saturating_sub(values.len()) * 2;
            for lane in first..LANES {
                let w = _mm256_set1_ps(weights[lane]);
                for (sum, column) in sums[lane].iter_mut().zip(cols) {
                    *sum = _mm256_add_ps(*sum, _mm256_mul_ps(w, load(column)));
                }
            }
        }
        for (lane, row) in sums.iter().enumerate() {
            let start = offset * 2 + (lane % 2) * DIM;
            let columns = out[lane / 2][start..start + DIM].as_chunks_mut::<LANES>().0;
            for (col, &sum) in columns.iter_mut().zip(row) {
                store(col, sum);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_heads_preserve_every_encoding_with_unaligned_storage() {
        use half::{f16, slice::HalfFloatSliceExt};
        // Offset both slices by one. Cover all half encodings, including
        // NaN payloads, signed zero, infinities and subnormal values.
        let mut input = [f16::ZERO; DIM + 1];
        let mut output = [17.; DIM + 2];
        let mut expected = [0.; DIM];
        for base in (0..=u16::MAX).step_by(DIM) {
            for (i, v) in input[1..].iter_mut().enumerate() {
                *v = f16::from_bits(base + i as u16);
            }
            input[1..].convert_to_f32_slice(&mut expected);
            let scratch = (&mut output[1..=DIM]).try_into().unwrap();
            let actual = <f16 as KvElement>::head(&input, 1, scratch);
            assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
            assert_eq!(output[0], 17.);
            assert_eq!(output[DIM + 1], 17.);
        }
    }

    #[test]
    fn default_panel_accepts_both_borrowed_and_decoded_heads() {
        struct Row([f32; KV], bool);
        impl KvElement for Row {
            const ROW: usize = 1;
            fn head<'a>(
                input: &'a [Self],
                offset: usize,
                scratch: &'a mut [f32; DIM],
            ) -> &'a [f32; DIM] {
                let Row(row, borrowed) = &input[0];
                let head = row[offset..offset + DIM].try_into().unwrap();
                if *borrowed {
                    head
                } else {
                    *scratch = *head;
                    scratch
                }
            }
        }

        let rows: Vec<_> = (0..8)
            .map(|r| Row(std::array::from_fn(|d| (r * KV + d) as f32), r % 2 == 0))
            .collect();
        let mut scratch = [f32::NAN; 8 * DIM];
        for offset in [0, 3 * DIM, 7 * DIM] {
            let (panel, stride, base) = Row::panel(&rows, offset, &mut scratch);
            for (i, row) in rows.iter().enumerate() {
                let start = base + i * stride;
                assert_eq!(panel[start..start + DIM], row.0[offset..offset + DIM]);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    pub(super) fn check_causal_softmax<const WIDTH: usize>(
        normalize: impl Fn(&mut [[f32; WIDTH]]),
    ) {
        let rows = WIDTH / 2;
        // Cover every possible residual after a complete 16-key block,
        // including an empty residual followed by the packed triangle.
        for n in (rows..=rows + 48).chain([63, 64, 65, 128, 2048, 4099, 8192, 8193]) {
            let mut scores = vec![[f32::NAN; WIDTH]; n];
            for lane in 0..WIDTH {
                let count = n - (rows - 1) + lane / 2;
                for (i, row) in scores[..count].iter_mut().enumerate() {
                    row[lane] = match i % 11 {
                        // Make the last visible key the maximum in each
                        // lane, including both halves of every packed pair.
                        _ if matches!(n, 63..=65 | 128 | 8192 | 8193) => {
                            ((i * 71 + lane * 13) % 101) as f32 / 7.
                        }
                        _ if n <= rows * 3 => (i * (lane + 1)) as f32 / 17.,
                        // Force tied maxima of both signs in different
                        // comparison chains, including across blocks.
                        _ if lane < 2 => {
                            if (i + lane) % 2 == 0 {
                                -0.
                            } else {
                                0.
                            }
                        }
                        0 => -0.,
                        1 => 0.,
                        2 => -106.,
                        3 => f32::NEG_INFINITY,
                        4 => -90.,
                        _ => ((i * 13 + lane) % 89) as f32 / 21. - 2.,
                    };
                }
                for (i, row) in scores[count..].iter_mut().enumerate() {
                    row[lane] = [f32::NAN, f32::INFINITY, f32::MAX][(i + lane) % 3];
                }
            }
            let original = scores.clone();
            normalize(&mut scores);
            for lane in 0..WIDTH {
                let count = n - (rows - 1) + lane / 2;
                let visible = &original[..count];
                let max = visible
                    .iter()
                    .map(|r| r[lane])
                    .fold(f32::NEG_INFINITY, f32::max);
                let denom = visible.iter().map(|r| (r[lane] - max).exp()).sum::<f32>();
                for (row, expected) in scores.iter().zip(visible) {
                    assert_eq!(
                        row[lane].to_bits(),
                        ((expected[lane] - max).exp() / denom).to_bits()
                    );
                }
                assert!(scores[count..].iter().all(|r| r[lane].is_nan()));
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_softmax_preserves_visible_order_and_excludes_future_scores() {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available and each tile contains at least four rows.
            check_causal_softmax::<LANES>(|scores| unsafe { x86::normalize(scores) });
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn traversal_order_accounts_for_the_physical_cache_width() {
        assert!(!head_first::<f32>(896));
        assert!(head_first::<f32>(897));
        assert!(!head_first::<half::f16>(1792));
        assert!(head_first::<half::f16>(1793));
        assert!(!head_first::<quantinfer_core::Q8_0Block>(3185));
        assert!(head_first::<quantinfer_core::Q8_0Block>(3186));
        assert!(head_first::<f32>(usize::MAX));
    }

    #[test]
    fn gqa_rejects_incomplete_and_overflowing_views_before_dispatch() {
        let q = vec![0.0; 8 * Q];
        let kv = vec![0.0; 260 * KV];
        let mut out = vec![0.0; q.len()];
        assert_eq!(gqa_prefill_16x8x128(&q[1..], &kv, &kv, 252, &mut out), None);
        assert_eq!(gqa_prefill_16x8x128(&q, &kv[1..], &kv, 252, &mut out), None);
        assert_eq!(gqa_prefill_16x8x128(&q, &kv, &kv[1..], 252, &mut out), None);
        assert_eq!(gqa_prefill_16x8x128(&q, &kv, &kv, 252, &mut out[1..]), None);
        for start in [253, usize::MAX] {
            assert_eq!(gqa_prefill_16x8x128(&q, &kv, &kv, start, &mut out), None);
        }
        // Short prompt and insufficient output tail, respectively.
        assert_eq!(gqa_prefill_16x8x128(&q, &kv, &kv, 248, &mut out), Some(0));
        assert_eq!(
            gqa_prefill_16x8x128(&q[..4 * Q], &kv, &kv, 256, &mut out[..4 * Q]),
            Some(0)
        );
        assert!(out.iter().all(|x| x.to_bits() == 0));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn gqa_masks_both_future_keys_and_values_and_clears_scratch() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let q = vec![1.0; 10 * Q];
        let mut keys = vec![0.0; 261 * KV];
        let mut values = vec![0.0; 261 * KV];
        for (head, value) in values[..KV].chunks_mut(DIM).enumerate() {
            value.fill(head as f32 + 1.0);
        }
        // Only lanes for the fourth query should see key 254. The first
        // three must ignore its extreme score AND its non-finite value.
        keys[254 * KV..255 * KV].fill(1000.0);
        values[254 * KV..255 * KV].fill(f32::NAN);
        let mut output = vec![0.0; q.len()];
        assert_eq!(
            gqa_prefill_16x8x128(&q, &keys, &values, 251, &mut output),
            Some(8)
        );
        for i in 0..3 {
            for head in 0..16 {
                let weight = 1.0 / (252 + i) as f32;
                let expected = weight * (head / 2 + 1) as f32;
                let offset = i * Q + head * DIM;
                assert!(output[offset..offset + DIM]
                    .iter()
                    .all(|x| x.to_bits() == expected.to_bits()));
            }
        }
        assert!(output[3 * Q..8 * Q].iter().all(|x| x.is_nan()));
        assert!(output[8 * Q..].iter().all(|x| x.to_bits() == 0));
    }
}
