//! AVX-512 GQA. Eight causal query rows share one pair of query heads.
//! Keep the order of both reductions, including the masked triangular tail.
#[cfg(target_arch = "x86_64")]
use super::DIM;
use super::{KvElement, KV, Q};
#[cfg(target_arch = "x86_64")]
mod batched;
const ROWS: usize = 8;
const WIDTH: usize = 16;

/// One 16-lane score span per visible position is sufficient. Up to four
/// spans allow the F32 kernel to share KV panels across adjacent tiles.
pub fn gqa_wide<T: KvElement>(
    queries: &[f32],
    keys: &[T],
    values: &[T],
    start: usize,
    output: &mut [f32],
    scores: &mut [f32],
) -> Option<usize> {
    let rows = queries.len() / Q;
    let end = start.checked_add(rows)?;
    if !matches!(T::ROW, KV | 32)
        || !queries.len().is_multiple_of(ROWS * Q)
        || !keys.len().is_multiple_of(T::ROW)
        || keys.len() != values.len()
        || keys.len() / T::ROW < end
        || queries.len() != output.len()
        || scores.len() < end.checked_mul(WIDTH)?
    {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: the runtime ISA check covers all AVX-512 operations. Full
        // query tiles, KV visibility, and scratch extents are verified above.
        unsafe {
            let q = queries.as_chunks::<Q>().0;
            let out = output.as_chunks_mut::<Q>().0;
            let scratch = scores.as_chunks_mut::<WIDTH>().0;
            if T::ROW == 32 {
                // Q8_0 keeps 32 blocks of 32 elements per physical row.
                // Only the current head tile is expanded by KvElement.
                x86::run(
                    q,
                    keys.as_chunks::<32>().0,
                    values.as_chunks::<32>().0,
                    start,
                    out,
                    scratch,
                );
            } else {
                let kernel = if T::BATCH_PREFILL && rows >= ROWS * 2 && scratch.len() / end >= 2 {
                    batched::run::<T, KV>
                } else {
                    x86::run::<T, KV>
                };
                kernel(
                    q,
                    keys.as_chunks::<KV>().0,
                    values.as_chunks::<KV>().0,
                    start,
                    out,
                    scratch,
                );
            }
        };
        return Some(rows);
    }
    Some(0)
}

// Each output vector interleaves two heads of eight queries.
// Transpose sixteen contiguous coordinates per pass without gathers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub(super) fn pack_queries(
    query: &[[f32; Q]; ROWS],
    offset: usize,
    dst: &mut [std::arch::x86_64::__m512; DIM],
) {
    use std::arch::x86_64::*;
    for (block, t) in dst.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
        // First transpose each 4x4 quarter within a 128-bit lane.
        for r in (0..WIDTH).step_by(4) {
            let [a, b, c, d] = std::array::from_fn(|i| {
                let lane = r + i;
                let start = offset * 2 + (lane % 2) * DIM;
                x86::load(&query[lane / 2][start..].as_chunks::<WIDTH>().0[block])
            });
            let ab0 = _mm512_unpacklo_ps(a, b);
            let ab1 = _mm512_unpackhi_ps(a, b);
            let cd0 = _mm512_unpacklo_ps(c, d);
            let cd1 = _mm512_unpackhi_ps(c, d);
            t[r] = _mm512_shuffle_ps::<0x44>(ab0, cd0);
            t[r + 1] = _mm512_shuffle_ps::<0xee>(ab0, cd0);
            t[r + 2] = _mm512_shuffle_ps::<0x44>(ab1, cd1);
            t[r + 3] = _mm512_shuffle_ps::<0xee>(ab1, cd1);
        }
        // Join matching quarters from all four groups of heads.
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
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::super::head_first;
    use super::*;
    use std::arch::x86_64::*;

    // Generic GQA kernels can be instantiated by a downstream crate.
    // Keep vector loads and stores in their inner loops across that boundary.
    #[inline]
    #[target_feature(enable = "avx512f")]
    pub(super) fn load(x: &[f32; WIDTH]) -> __m512 {
        // SAFETY: a whole vector is readable, without an alignment requirement.
        unsafe { _mm512_loadu_ps(x.as_ptr()) }
    }
    #[inline]
    #[target_feature(enable = "avx512f")]
    pub(super) fn store(y: &mut [f32; WIDTH], v: __m512) {
        // SAFETY: a whole vector is exclusively writable.
        unsafe { _mm512_storeu_ps(y.as_mut_ptr(), v) }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) fn run<T: KvElement, const STRIDE: usize>(
        queries: &[[f32; Q]],
        keys: &[[T; STRIDE]],
        values: &[[T; STRIDE]],
        start: usize,
        output: &mut [[f32; Q]],
        scores: &mut [[f32; WIDTH]],
    ) {
        let end = start + queries.len();
        let compact = STRIDE == 32 || T::f16_rows(keys.as_flattened()).is_some();
        // Reserve enough complete output tiles for two score spans. Each
        // span needs at most end * WIDTH floats. The final queries overwrite
        // every borrowed coordinate using the caller's single score span.
        let mut prefix = 0;
        if compact && queries.len() >= 3 * ROWS {
            let reserve = end.div_ceil(Q / (2 * WIDTH)).next_multiple_of(ROWS);
            if queries.len() >= reserve + 2 * ROWS {
                prefix = queries.len() - reserve;
                let (dst, unused) = output.split_at_mut(prefix);
                super::batched::run(
                    &queries[..prefix],
                    keys,
                    values,
                    start,
                    dst,
                    unused.as_flattened_mut().as_chunks_mut::<WIDTH>().0,
                );
            }
        }
        let queries = &queries[prefix..];
        let output = &mut output[prefix..];
        let start = start + prefix;
        if compact && end > 32 {
            run_tiles::<_, STRIDE, 2>(queries, keys, values, start, output, scores);
        } else {
            run_tiles::<_, STRIDE, 1>(queries, keys, values, start, output, scores);
        }
    }

    #[target_feature(enable = "avx512f")]
    fn run_tiles<T: KvElement, const STRIDE: usize, const HEADS: usize>(
        queries: &[[f32; Q]],
        keys: &[[T; STRIDE]],
        values: &[[T; STRIDE]],
        start: usize,
        output: &mut [[f32; Q]],
        scores: &mut [[f32; WIDTH]],
    ) {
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
                    let mut q = [_mm512_setzero_ps(); DIM];
                    pack_queries(query, offset, &mut q);
                    let scores = &mut scores[..end];
                    // Interleave eight independent key reductions on compact
                    // tiles, retaining dimension order in every lane.
                    let mut k = 0;
                    if HEADS == 2 {
                        while k + 8 <= end {
                            dot::<8, _, STRIDE>(&q, &keys[k..k + 8], offset, &mut scores[k..k + 8]);
                            k += 8;
                        }
                    }
                    let full = end / 4 * 4;
                    for k in (k..full).step_by(4) {
                        dot::<4, _, STRIDE>(&q, &keys[k..k + 4], offset, &mut scores[k..k + 4]);
                    }
                    for k in full..end {
                        dot::<1, _, STRIDE>(&q, &keys[k..k + 1], offset, &mut scores[k..k + 1]);
                    }
                    normalize(scores);
                    reduce_values::<_, STRIDE, HEADS>(&values[..end], offset, scores, out);
                }
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) fn dot<const N: usize, T: KvElement, const STRIDE: usize>(
        q: &[__m512; DIM],
        keys: &[[T; STRIDE]],
        offset: usize,
        scores: &mut [[f32; WIDTH]],
    ) {
        let mut decoded = [[0.; DIM]; N];
        let mut it = keys.iter();
        let k = decoded
            .each_mut()
            .map(|dst| T::head(it.next().unwrap(), offset, dst));
        let mut sums = [_mm512_set1_ps(-0.); N];
        for (d, &v) in q.iter().enumerate() {
            for i in 0..N {
                sums[i] = _mm512_add_ps(sums[i], _mm512_mul_ps(v, _mm512_set1_ps(k[i][d])));
            }
        }
        let scale = _mm512_set1_ps((DIM as f32).sqrt().recip());
        for (out, v) in scores.iter_mut().zip(sums) {
            store(out, _mm512_mul_ps(v, scale));
        }
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    use crate::ordered_exp::exponentiate;

    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    // Keep scalar exp separate from vector operations to avoid spilling
    // live vector accumulators across every libm call.
    #[inline(never)]
    fn exponentiate(values: &mut [f32]) {
        for v in values {
            *v = v.exp();
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) fn normalize(scores: &mut [[f32; WIDTH]]) {
        // Each key in the tail excludes one more pair of query heads.
        let active = |i: usize| u16::MAX << (2 * (i + 1));
        // Across the last ROWS - 1 keys, exactly half the lanes are visible.
        const TAIL_SCORES: usize = (ROWS - 1) * WIDTH / 2;
        let common = scores.len() - (ROWS - 1);
        let (visible, tail) = scores.split_at_mut(common);
        // Four independent chains hide MAXPS latency. The second operand
        // keeps the running maximum on NaN. Either sign of a tied zero
        // gives the same exponential. Only the maximum is regrouped.
        let (groups, leftover) = visible.as_chunks::<4>();
        let mut maxima = [_mm512_set1_ps(f32::NEG_INFINITY); 4];
        for group in groups {
            for (peak, row) in maxima.iter_mut().zip(group) {
                *peak = _mm512_max_ps(load(row), *peak);
            }
        }
        let [a, b, c, d] = maxima;
        let mut peaks = _mm512_max_ps(_mm512_max_ps(a, b), _mm512_max_ps(c, d));
        for row in leftover {
            peaks = _mm512_max_ps(load(row), peaks);
        }
        for (i, row) in tail.iter().enumerate() {
            peaks = _mm512_mask_max_ps(peaks, active(i), load(row), peaks);
        }
        // Finish each full block while it is hot. Keep the exact key
        // order across blocks and pack only the final causal triangle.
        const BLOCK: usize = 16;
        let (blocks, rest) = visible.as_chunks_mut::<BLOCK>();
        let mut totals = _mm512_setzero_ps();
        for block in blocks {
            for row in block.iter_mut() {
                store(row, _mm512_sub_ps(load(row), peaks));
            }
            exponentiate(block.as_flattened_mut());
            for row in block {
                totals = _mm512_add_ps(totals, load(row));
            }
        }
        let first = common - rest.len();
        for row in rest {
            store(row, _mm512_sub_ps(load(row), peaks));
        }
        // Each row loses two lanes to the causal mask. Pack the last
        // three rows into the unused lanes of the first three rows.
        let center = (ROWS - 1) / 2;
        for i in 0..center {
            let j = 2 * center - i;
            let a = _mm512_maskz_sub_ps(active(i), load(&tail[i]), peaks);
            let b = _mm512_maskz_sub_ps(active(j), load(&tail[j]), peaks);
            store(&mut tail[i], _mm512_mask_compress_ps(a, active(j), b));
        }
        let mid = _mm512_maskz_sub_ps(active(center), load(&tail[center]), peaks);
        store(
            &mut tail[center],
            _mm512_maskz_compress_ps(active(center), mid),
        );
        exponentiate(&mut scores.as_flattened_mut()[first * WIDTH..common * WIDTH + TAIL_SCORES]);
        let (visible, tail) = scores.split_at_mut(common);
        for row in &visible[first..] {
            totals = _mm512_add_ps(totals, load(row));
        }
        // Restore key order and poison the unused slots. A future
        // key must never participate in either reduction.
        let masked = _mm512_set1_ps(f32::NAN);
        for i in 0..center {
            let j = 2 * center - i;
            let pair = load(&tail[i]);
            store(&mut tail[j], _mm512_mask_expand_ps(masked, active(j), pair));
            store(&mut tail[i], _mm512_mask_mov_ps(masked, active(i), pair));
        }
        let mid = _mm512_mask_expand_ps(masked, active(center), load(&tail[center]));
        store(&mut tail[center], mid);
        for (i, row) in tail.iter().enumerate() {
            totals = _mm512_mask_add_ps(totals, active(i), totals, load(row));
        }
        for row in scores {
            store(row, _mm512_div_ps(load(row), totals));
        }
    }

    #[target_feature(enable = "avx512f")]
    fn reduce_values<T: KvElement, const STRIDE: usize, const HEADS: usize>(
        values: &[[T; STRIDE]],
        offset: usize,
        scores: &[[f32; WIDTH]],
        out: &mut [[f32; Q]; ROWS],
    ) {
        let mut totals = [[_mm512_setzero_ps(); DIM / WIDTH]; WIDTH];
        // For keys visible to every query, reuse each weight across
        // 128 contiguous channels. Keep the ordered sums in registers.
        let full = (values.len() - (ROWS - 1)) / 8 * 8;
        for k in (0..full).step_by(8) {
            let mut decoded = [0.; 1024];
            let (data, stride, base) =
                T::panel(values[k..k + 8].as_flattened(), offset, &mut decoded);
            for (group, rows) in totals.as_chunks_mut::<HEADS>().0.iter_mut().enumerate() {
                let mut acc = *rows;
                for (i, weights) in scores[k..k + 8].iter().enumerate() {
                    let p = base + i * stride;
                    let cols = data[p..p + DIM].as_chunks::<WIDTH>().0;
                    let w: [__m512; HEADS] =
                        std::array::from_fn(|h| _mm512_set1_ps(weights[group * HEADS + h]));
                    for (j, col) in cols.iter().enumerate() {
                        let v = load(col);
                        for h in 0..HEADS {
                            acc[h][j] = _mm512_add_ps(acc[h][j], _mm512_mul_ps(w[h], v));
                        }
                    }
                }
                *rows = acc;
            }
        }
        for k in full..values.len() {
            let mut decoded = [0.; DIM];
            let cols = T::head(&values[k], offset, &mut decoded)
                .as_chunks::<WIDTH>()
                .0;
            let first = (k + ROWS).saturating_sub(values.len()) * 2;
            // Omit masked lanes entirely, including for nonfinite future KV.
            for (row, &w) in totals[first..].iter_mut().zip(&scores[k][first..]) {
                let w = _mm512_set1_ps(w);
                for (a, col) in row.iter_mut().zip(cols) {
                    *a = _mm512_add_ps(*a, _mm512_mul_ps(w, load(col)));
                }
            }
        }
        for (lane, row) in totals.iter().enumerate() {
            let start = offset * 2 + lane % 2 * DIM;
            let cols = out[lane / 2][start..start + DIM].as_chunks_mut::<WIDTH>().0;
            for (dst, &v) in cols.iter_mut().zip(row) {
                store(dst, v);
            }
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::gqa_with_buffer;
    fn data(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 73 % 257) as f32 - 120.) / 71.)
            .collect()
    }
    #[test]
    fn wide_query_columns_preserve_both_heads_and_all_coordinate_bits() {
        if !std::arch::is_x86_feature_detected!("avx512f") {
            return;
        }
        let mut data: Vec<_> = (0..ROWS * Q).map(|i| f32::from_bits(i as u32)).collect();
        data[DIM - 1] = -0.0;
        data[DIM] = f32::from_bits(0x7fc0_4321);
        data[ROWS * Q - 1] = f32::NEG_INFINITY;
        let query = &data.as_chunks::<Q>().0.as_chunks::<ROWS>().0[0];
        // SAFETY: AVX-512F is available and the arrays hold whole tiles.
        unsafe {
            let mut columns = [x86::load(&[0.; WIDTH]); DIM];
            for head in 0..KV / DIM {
                pack_queries(query, head * DIM, &mut columns);
                for (d, &column) in columns.iter().enumerate() {
                    let mut packed = [0.; WIDTH];
                    x86::store(&mut packed, column);
                    for (lane, value) in packed.iter().enumerate() {
                        let row = &query[lane / 2];
                        let index = (2 * head + lane % 2) * DIM + d;
                        assert_eq!(value.to_bits(), row[index].to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn softmax_keeps_order_with_extreme_scores_and_poisoned_triangles() {
        if !std::arch::is_x86_feature_detected!("avx512f") {
            return;
        }
        // SAFETY: AVX512F is available and each tile contains at least eight rows.
        super::super::tests::check_causal_softmax::<WIDTH>(|scores| unsafe {
            super::x86::normalize(scores)
        });
    }

    #[test]
    fn batched_wide_pairs_cover_odd_tiles_and_never_read_a_masked_value() {
        if !std::arch::is_x86_feature_detected!("avx512f") {
            return;
        }
        for (start, rows) in [
            (0, 16),
            (7, 24),
            (8, 24),
            (9, 24),
            (31, 40),
            (192, 64),
            (501, 56),
            (1001, 72),
        ] {
            let end = start + rows;
            let q = data(rows * Q);
            let mut k = data(end * KV);
            let mut v = data(k.len());
            v.reverse();
            k[(end - 1) * KV..].fill(f32::NAN);
            v[(end - 1) * KV..].fill(f32::INFINITY);
            let mut scores = vec![f32::NAN; end * WIDTH * 5];
            let mut expected = vec![0.; q.len()];
            assert_eq!(
                gqa_wide(&q, &k, &v, start, &mut expected, &mut scores[..end * WIDTH]),
                Some(rows)
            );
            for groups in 2..=5 {
                let mut out = vec![f32::NAN; q.len()];
                scores.fill(f32::NAN);
                assert_eq!(
                    gqa_wide(
                        &q,
                        &k,
                        &v,
                        start,
                        &mut out,
                        &mut scores[..groups * end * WIDTH]
                    ),
                    Some(rows)
                );
                let split = (rows - 1) * Q;
                assert!(out[..split]
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
                assert!(out[split..].iter().all(|v| v.is_nan()));
                assert!(scores[4 * end * WIDTH..].iter().all(|v| v.is_nan()));
            }
        }
    }

    #[test]
    fn matches_ordered_avx2_and_ignores_invisible_values() {
        if !std::arch::is_x86_feature_detected!("avx512f") {
            return;
        }
        let q = data(16 * Q);
        let keys = data(1024 * KV);
        let mut scores = vec![0.; 1024 * 16];
        let mut reference = vec![0.; q.len()];
        let mut output = vec![0.; q.len()];
        for start in [0, 1, 6, 127, 257, 880, 881, 1008] {
            let mut values = keys.clone();
            values[(start + 15) * KV..].fill(f32::NAN);
            assert_eq!(
                gqa_with_buffer(&q, &keys, &values, start, &mut reference, &mut scores),
                Some(16)
            );
            assert_eq!(
                gqa_wide(&q, &keys, &values, start, &mut output, &mut scores),
                Some(16)
            );
            assert!(output[15 * Q..].iter().all(|v| v.is_nan()));
            for (&a, &b) in output[..15 * Q].iter().zip(&reference) {
                assert!(a.is_finite());
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        assert!(gqa_wide(&q, &keys, &keys, 0, &mut output, &mut scores[..255]).is_none());
        assert!(gqa_wide(&q, &keys, &keys, usize::MAX, &mut output, &mut scores).is_none());
        assert!(gqa_wide(
            &q[..12 * Q],
            &keys,
            &keys,
            0,
            &mut output[..12 * Q],
            &mut scores
        )
        .is_none());
    }
    #[test]
    fn single_span_pairs_match_narrow_at_every_eight_key_remainder() {
        use half::f16;
        use quantinfer_core::Q8_0Block;
        if !std::arch::is_x86_feature_detected!("avx512f")
            || !std::arch::is_x86_feature_detected!("avx2")
        {
            return;
        }

        fn compare<T: KvElement>(keys: &[T], values: &[T]) {
            let query = data(32 * Q);
            for start in 64..72 {
                let end = start + 32;
                let mut expected = vec![0.; query.len()];
                let mut actual = vec![f32::NAN; query.len()];
                let mut scratch = vec![f32::NAN; end * WIDTH + 1];
                let k = &keys[..end * T::ROW];
                let v = &values[..end * T::ROW];
                assert_eq!(
                    gqa_with_buffer(&query, k, v, start, &mut expected, &mut scratch[..end * 8]),
                    Some(32)
                );
                scratch.fill(f32::NAN);
                assert_eq!(
                    gqa_wide(
                        &query,
                        k,
                        v,
                        start,
                        &mut actual,
                        &mut scratch[..end * WIDTH]
                    ),
                    Some(32)
                );
                assert!(scratch[end * WIDTH].is_nan());
                assert!(
                    actual
                        .iter()
                        .zip(expected)
                        .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()),
                    "start={start}"
                );
            }
        }

        let keys = data(103 * KV);
        let values = keys.iter().copied().rev().collect::<Vec<_>>();
        compare(&keys, &values);
        let halves = |v: &[f32]| v.iter().copied().map(f16::from_f32).collect::<Vec<_>>();
        compare(&halves(&keys), &halves(&values));
        let signed = |v: &[f32]| {
            v.as_chunks::<32>()
                .0
                .iter()
                .enumerate()
                .map(|(i, x)| Q8_0Block {
                    scale: (1 + i % 7) as f32 / 111.,
                    values: x.map(|a| (a * 80.) as i8),
                })
                .collect::<Vec<_>>()
        };
        compare(&signed(&keys), &signed(&values));
    }

    #[test]
    fn compact_prefix_overwrites_borrowed_rows_and_respects_one_score_span() {
        use half::f16;
        use quantinfer_core::Q8_0Block;

        if !std::arch::is_x86_feature_detected!("avx512f") {
            return;
        }
        fn check<T: KvElement>(start: usize, rows: usize, keys: &[T], values: &[T]) {
            let query = data(rows * Q);
            let span = (start + rows) * WIDTH;
            let mut scores = vec![f32::NAN; span + 1];
            let mut actual = vec![f32::NAN; query.len() + 2];
            actual[0] = 17.;
            actual[query.len() + 1] = -19.;
            let mut expected = vec![0.; query.len()];
            // One query tile at a time never borrows output as scratch.
            for (i, (q, dst)) in query
                .as_chunks::<{ ROWS * Q }>()
                .0
                .iter()
                .zip(expected.as_chunks_mut::<{ ROWS * Q }>().0)
                .enumerate()
            {
                assert_eq!(
                    gqa_wide(q, keys, values, start + i * ROWS, dst, &mut scores[..span]),
                    Some(ROWS)
                );
            }
            scores.fill(f32::NAN);
            assert_eq!(
                gqa_wide(
                    &query,
                    keys,
                    values,
                    start,
                    &mut actual[1..=query.len()],
                    &mut scores[..span]
                ),
                Some(rows)
            );
            assert!(scores[span].is_nan());
            assert_eq!(actual[0], 17.);
            assert_eq!(actual[query.len() + 1], -19.);
            assert!(
                actual[1..=query.len()]
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
                "start={start} rows={rows}"
            );
        }

        // Cross a change of suffix size and exercise the single-span
        // fallback when fewer than two tiles fit before the suffix.
        for (start, rows) in [
            (0, 24),
            (472, 40),
            (473, 40),
            (960, 64),
            (961, 64),
            (2016, 32),
            (1984, 64),
        ] {
            let n = start + rows;
            let mut halves: Vec<_> = data(n * KV).into_iter().map(f16::from_f32).collect();
            let keys = halves.clone();
            halves.reverse();
            check(start, rows, &keys, &halves);
            let mut blocks: Vec<_> = (0..n * 32)
                .map(|i| Q8_0Block {
                    scale: (1 + i % 7) as f32 / 111.,
                    values: std::array::from_fn(|j| (i * 17 + j * 113) as i8),
                })
                .collect();
            let keys = blocks.clone();
            blocks.reverse();
            check(start, rows, &keys, &blocks);
        }
    }

    #[test]
    fn q8_stride_and_triangular_mask_match_narrow_tiles() {
        use quantinfer_core::Q8_0Block;
        if !std::arch::is_x86_feature_detected!("avx512f")
            || !std::arch::is_x86_feature_detected!("avx2")
        {
            return;
        }
        let queries = data(ROWS * Q);
        let compact: Vec<_> = (0..3 * ROWS * 32)
            .map(|i| Q8_0Block {
                scale: (1 + i % 7) as f32 / 111.,
                values: std::array::from_fn(|j| (i * 17 + j * 113) as i8),
            })
            .collect();
        let mut scratch = vec![f32::NAN; 3 * ROWS * WIDTH];
        let mut expected = vec![0.; queries.len()];
        let mut actual = expected.clone();
        for tail in 1..=ROWS {
            let start = ROWS + tail;
            let mut blocks = compact.clone();
            for b in &mut blocks[(start + tail) * 32..] {
                b.scale = f32::NAN;
            }
            let keys = &blocks[..blocks.len() - 1];
            assert!(gqa_wide(&queries, keys, keys, start, &mut actual, &mut scratch).is_none());
            assert_eq!(
                gqa_with_buffer(
                    &queries,
                    &blocks,
                    &blocks,
                    start,
                    &mut expected,
                    &mut scratch
                ),
                Some(ROWS)
            );
            assert_eq!(
                gqa_wide(&queries, &blocks, &blocks, start, &mut actual, &mut scratch),
                Some(ROWS)
            );
            for (a, b) in actual[..tail * Q].iter().zip(&expected) {
                assert!(a.is_finite());
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }

    #[test]
    fn compact_panels_mask_every_future_key_and_value_in_the_tail() {
        if !std::arch::is_x86_feature_detected!("avx512f")
            || !std::arch::is_x86_feature_detected!("avx2")
        {
            return;
        }
        let q = data(ROWS * Q);
        let compact = data(3 * ROWS * KV)
            .into_iter()
            .map(half::f16::from_f32)
            .collect::<Vec<_>>();
        let mut scratch = vec![f32::NAN; 3 * ROWS * WIDTH];
        let mut expected = vec![0.; q.len()];
        let mut actual = expected.clone();
        for tail in 1..ROWS {
            let start = ROWS + tail;
            let mut keys = compact.clone();
            let mut values = compact.clone();
            let hidden = (start + tail) * KV;
            keys[hidden..].fill(half::f16::NAN);
            values[hidden..].fill(half::f16::INFINITY);
            assert_eq!(
                gqa_with_buffer(&q, &keys, &values, start, &mut expected, &mut scratch),
                Some(ROWS)
            );
            assert_eq!(
                gqa_wide(&q, &keys, &values, start, &mut actual, &mut scratch),
                Some(ROWS)
            );
            for (a, b) in actual[..tail * Q].iter().zip(&expected) {
                assert!(a.is_finite());
                assert_eq!(a.to_bits(), b.to_bits());
            }
            assert!(actual[tail * Q..].iter().all(|x| x.is_nan()));
        }
    }

    #[test]
    #[ignore = "compare ordered AVX2 and AVX512 GQA on matching causal tiles"]
    fn gqa_width_probe() {
        assert!(std::arch::is_x86_feature_detected!("avx512f"));
        let q = data(128 * Q);
        let kv = data(2048 * KV);
        let mut output = vec![0.; q.len()];
        let mut scores = vec![0.; 2048 * 16];
        for start in [0, 128, 384, 896, 1920] {
            let mut run = |wide| {
                let op = if wide {
                    gqa_wide::<f32>
                } else {
                    gqa_with_buffer::<f32>
                };
                let begin = std::time::Instant::now();
                let span = (start + 128) * if wide { 16 } else { 8 };
                assert_eq!(
                    op(&q, &kv, &kv, start, &mut output, &mut scores[..span]),
                    Some(128)
                );
                begin.elapsed().as_secs_f64() * 1000.
            };
            run(false);
            run(true);
            let mut times = [[0.; 5]; 2];
            let [old, new] = &mut times;
            for (i, (t0, t1)) in old.iter_mut().zip(new).enumerate() {
                let pair = [t0, t1];
                for j in [i % 2, 1 - i % 2] {
                    *pair[j] = run(j == 1);
                }
            }
            for t in &mut times {
                t.sort_by(f64::total_cmp)
            }
            eprintln!(
                "GQA start={start} AVX2={:.3} AVX512={:.3} ms",
                times[0][2], times[1][2]
            );
        }
    }
}
