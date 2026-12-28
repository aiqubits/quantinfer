//! AVX-512 GQA. Eight causal query rows share one pair of query heads.
//! Keep the order of both reductions, including the masked triangular tail.
use super::{KvElement, DIM, KV, Q};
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
                    batched::run::<T>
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

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::super::head_first;
    use super::*;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512f")]
    pub(super) fn load(x: &[f32; WIDTH]) -> __m512 {
        // SAFETY: a whole vector is readable, without an alignment requirement.
        unsafe { _mm512_loadu_ps(x.as_ptr()) }
    }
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
                    for (d, col) in q.iter_mut().enumerate() {
                        *col = load(&std::array::from_fn(|i| {
                            query[i / 2][offset * 2 + i % 2 * DIM + d]
                        }));
                    }
                    let scores = &mut scores[..end];
                    let full = end / 4 * 4;
                    for k in (0..full).step_by(4) {
                        dot::<4, _, STRIDE>(&q, &keys[k..k + 4], offset, &mut scores[k..k + 4]);
                    }
                    for k in full..end {
                        dot::<1, _, STRIDE>(&q, &keys[k..k + 1], offset, &mut scores[k..k + 1]);
                    }
                    normalize(scores);
                    reduce_values(&values[..end], offset, scores, out);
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
        let (visible, tail) = scores.split_at_mut(scores.len() - (ROWS - 1));
        let mut peaks = _mm512_set1_ps(f32::NEG_INFINITY);
        for row in visible.iter() {
            // MAXPS returns its second operand on NaN, so each lane
            // keeps its non-NaN running maximum like f32::max.
            peaks = _mm512_max_ps(load(row), peaks);
        }
        let mut maximum = [0.; WIDTH];
        store(&mut maximum, peaks);
        for (i, row) in tail.iter().enumerate() {
            for j in (i + 1) * 2..WIDTH {
                maximum[j] = maximum[j].max(row[j]);
            }
        }
        let peak = load(&maximum);
        for row in visible.iter_mut() {
            store(row, _mm512_sub_ps(load(row), peak));
        }
        exponentiate(visible.as_flattened_mut());
        let mut totals = _mm512_setzero_ps();
        for row in visible {
            totals = _mm512_add_ps(totals, load(row));
        }
        let mut denominator = [0.; WIDTH];
        store(&mut denominator, totals);
        for (i, row) in tail.iter_mut().enumerate() {
            for j in (i + 1) * 2..WIDTH {
                row[j] = (row[j] - maximum[j]).exp();
                denominator[j] += row[j];
            }
        }
        let denom = load(&denominator);
        for score in scores {
            store(score, _mm512_div_ps(load(score), denom));
        }
    }

    #[target_feature(enable = "avx512f")]
    fn reduce_values<T: KvElement, const STRIDE: usize>(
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
            for (lane, row) in totals.iter_mut().enumerate() {
                let mut acc = *row;
                for (i, weights) in scores[k..k + 8].iter().enumerate() {
                    let p = base + i * stride;
                    let cols = data[p..p + DIM].as_chunks::<WIDTH>().0;
                    let w = _mm512_set1_ps(weights[lane]);
                    for (a, col) in acc.iter_mut().zip(cols) {
                        *a = _mm512_add_ps(*a, _mm512_mul_ps(w, load(col)));
                    }
                }
                *row = acc;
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
    fn softmax_keeps_order_with_extreme_scores_and_poisoned_triangles() {
        if !std::arch::is_x86_feature_detected!("avx512f") {
            return;
        }
        for n in [8, 9, 31, 128, 2048, 4099] {
            let mut scores = vec![[f32::NAN; WIDTH]; n];
            for lane in 0..WIDTH {
                let count = n - (ROWS - 1) + lane / 2;
                for (i, row) in scores[..count].iter_mut().enumerate() {
                    row[lane] = match i % 11 {
                        0 => -0.,
                        1 => 0.,
                        2 => -106.,
                        3 => f32::NEG_INFINITY,
                        4 => -90.,
                        _ => ((i * 13 + lane) % 89) as f32 / 21. - 2.,
                    };
                }
            }
            let original = scores.clone();
            // SAFETY: AVX512F is available and every tile has at least eight rows.
            unsafe { super::x86::normalize(&mut scores) };
            for lane in 0..WIDTH {
                let count = n - (ROWS - 1) + lane / 2;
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
