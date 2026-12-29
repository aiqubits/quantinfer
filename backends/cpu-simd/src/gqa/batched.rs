//! Ordered AVX2 prefill. Each iteration reuses the same key and value
//! panel across up to eight four-query tiles from one head.
use super::{
    x86::{dot, load, normalize, store},
    KvElement, DIM, LANES, Q, ROWS,
};
use std::arch::x86_64::*;

const PAIRED_KEYS: usize = 6;

#[target_feature(enable = "avx2")]
pub(super) fn prefill<T: KvElement, const STRIDE: usize>(
    queries: &[[f32; Q]],
    keys: &[[T; STRIDE]],
    values: &[[T; STRIDE]],
    start: usize,
    output: &mut [[f32; Q]],
    buf: &mut [[f32; LANES]],
) {
    // Use a different register layout for the short causal triangle.
    if start + queries.len() <= 32 {
        run::<T, STRIDE, true, 8>(queries, keys, values, start, output, buf);
    } else if T::BATCH_PREFILL
        && queries.len() >= 2 * ROWS
        && (512..=2048).contains(&(start + queries.len()))
    {
        run::<T, STRIDE, false, PAIRED_KEYS>(queries, keys, values, start, output, buf);
    } else {
        run::<T, STRIDE, false, 8>(queries, keys, values, start, output, buf);
    }
}

// A compact cache has one eight-lane score span. Borrow the final output
// tiles to share each group of six decoded keys across two query tiles.
// The caller overwrites every borrowed row using its original score span.
#[target_feature(enable = "avx2")]
pub(super) fn compact_prefix<T: KvElement, const STRIDE: usize>(
    queries: &[[f32; Q]],
    keys: &[[T; STRIDE]],
    values: &[[T; STRIDE]],
    start: usize,
    output: &mut [[f32; Q]],
) -> usize {
    let end = start + queries.len();
    if !(32..=128).contains(&queries.len())
        || !(256..=2048).contains(&end)
        || !(T::f16_rows(keys.as_flattened()).is_some() || (STRIDE == 32 && end >= 1024))
    {
        return 0;
    }
    // A suffix of r rows must fit 2 * LANES * (end - r) floats.
    // At most 16 rows are needed through 2048 keys, leaving at least
    // four complete tiles even for a 32-row input.
    let reserve = end.div_ceil(Q / (2 * LANES) + 1).next_multiple_of(ROWS);
    let prefix = queries.len() - reserve;
    let (dst, unused) = output.split_at_mut(prefix);
    let buf = unused.as_flattened_mut().as_chunks_mut::<LANES>().0;
    debug_assert!(buf.len() >= 2 * (start + prefix));
    run::<T, STRIDE, false, PAIRED_KEYS>(&queries[..prefix], keys, values, start, dst, buf);
    prefix
}

#[target_feature(enable = "avx2")]
#[inline(never)]
fn run<T: KvElement, const STRIDE: usize, const SHORT: bool, const STEP: usize>(
    queries: &[[f32; Q]],
    keys: &[[T; STRIDE]],
    values: &[[T; STRIDE]],
    start: usize,
    output: &mut [[f32; Q]],
    buf: &mut [[f32; LANES]],
) {
    let tiles = queries.as_chunks::<ROWS>().0;
    let outputs = output.as_chunks_mut::<ROWS>().0;
    let groups = (buf.len() / (start + queries.len())).min(8);
    debug_assert!(groups > 0);
    let mut transposed = [[_mm256_setzero_ps(); DIM]; 8];
    for head in 0..8 {
        let offset = head * DIM;
        for (batch, (qs, outs)) in tiles
            .chunks(groups)
            .zip(outputs.chunks_mut(groups))
            .enumerate()
        {
            let begin = start + batch * groups * ROWS;
            let end = begin + qs.len() * ROWS;
            for (query, tr) in qs.iter().zip(&mut transposed) {
                for (d, col) in tr.iter_mut().enumerate() {
                    *col = load(&std::array::from_fn(|lane| {
                        query[lane / 2][offset * 2 + (lane % 2) * DIM + d]
                    }));
                }
            }
            let buf = &mut buf[..end * qs.len()];
            // All tiles can see keys through the first query position.
            // Reuse each common key block across queries. The remaining
            // causal triangle is scored per tile, including an odd tile.
            let full = (begin + 1) / STEP * STEP;
            for k in (0..full).step_by(STEP) {
                let shared = &keys[k..k + STEP];
                if STEP == PAIRED_KEYS {
                    let mut pairs = buf.chunks_exact_mut(2 * end);
                    for (query, scores) in transposed.as_chunks::<2>().0.iter().zip(&mut pairs) {
                        let (a, b) = scores.split_at_mut(end);
                        paired_dot(
                            query,
                            shared,
                            offset,
                            &mut a[k..k + STEP],
                            &mut b[k..k + STEP],
                        );
                    }
                    let tail = pairs.into_remainder();
                    if !tail.is_empty() {
                        dot::<STEP, _, STRIDE>(
                            &transposed[qs.len() - 1],
                            shared,
                            offset,
                            &mut tail[k..k + STEP],
                        );
                    }
                } else {
                    for (q, score) in transposed.iter().zip(buf.chunks_exact_mut(end)) {
                        dot::<STEP, _, STRIDE>(q, shared, offset, &mut score[k..k + STEP]);
                    }
                }
            }
            for (i, (q, score)) in transposed.iter().zip(buf.chunks_exact_mut(end)).enumerate() {
                let n = begin + (i + 1) * ROWS;
                let tail_end = n / STEP * STEP;
                for k in (full..tail_end).step_by(STEP) {
                    dot::<STEP, _, STRIDE>(q, &keys[k..k + STEP], offset, &mut score[k..k + STEP]);
                }
                // Interleave independent keys even in the causal tail. Each
                // dot keeps dimension order and reads only the visible prefix.
                let mut k = tail_end;
                if n - k >= 4 {
                    dot::<4, _, STRIDE>(q, &keys[k..k + 4], offset, &mut score[k..k + 4]);
                    k += 4;
                }
                if n - k >= 2 {
                    dot::<2, _, STRIDE>(q, &keys[k..k + 2], offset, &mut score[k..k + 2]);
                    k += 2;
                }
                for tail in k..n {
                    dot::<1, _, STRIDE>(
                        q,
                        &keys[tail..tail + 1],
                        offset,
                        &mut score[tail..tail + 1],
                    );
                }
                normalize(&mut score[..n]);
            }
            weighted::<T, STRIDE, SHORT>(outs, &values[..end], offset, buf, begin);
        }
    }
}

// Two query tiles share each broadcast. Twelve accumulators leave
// room for both queries, the current key and one temporary on AVX2.
#[target_feature(enable = "avx2")]
fn paired_dot<T: KvElement, const STRIDE: usize>(
    queries: &[[__m256; DIM]; 2],
    keys: &[[T; STRIDE]],
    offset: usize,
    first: &mut [[f32; LANES]],
    second: &mut [[f32; LANES]],
) {
    let mut decoded = [[0.; DIM]; PAIRED_KEYS];
    let mut rows = keys.iter();
    let keys = decoded
        .each_mut()
        .map(|dst| T::head(rows.next().unwrap(), offset, dst));
    let mut sums = [[_mm256_set1_ps(-0.); PAIRED_KEYS]; 2];
    for (d, (&x, &y)) in queries[0].iter().zip(&queries[1]).enumerate() {
        for (i, key) in keys.iter().enumerate() {
            let v = _mm256_set1_ps(key[d]);
            sums[0][i] = _mm256_add_ps(sums[0][i], _mm256_mul_ps(x, v));
            sums[1][i] = _mm256_add_ps(sums[1][i], _mm256_mul_ps(y, v));
        }
    }
    let scale = _mm256_set1_ps((DIM as f32).sqrt().recip());
    for i in 0..PAIRED_KEYS {
        store(&mut first[i], _mm256_mul_ps(sums[0][i], scale));
        store(&mut second[i], _mm256_mul_ps(sums[1][i], scale));
    }
}

/// Keep up to 16 values per head in a local panel. Initialize the
/// first panel from zero. Never visit a masked NaN or infinity.
#[target_feature(enable = "avx2")]
fn weighted<T: KvElement, const STRIDE: usize, const SHORT: bool>(
    outputs: &mut [[[f32; Q]; ROWS]],
    values: &[[T; STRIDE]],
    offset: usize,
    buf: &[[f32; LANES]],
    begin: usize,
) {
    const PANEL: usize = 16;
    let end = values.len();
    for (index, block) in values.chunks(PANEL).enumerate() {
        let k = index * PANEL;
        let mut panel = [[0.; DIM]; PANEL];
        for (row, src) in panel.iter_mut().zip(block) {
            let mut tmp = [0.; DIM];
            row.copy_from_slice(T::head(src, offset, &mut tmp));
        }
        for (i, (out, scores)) in outputs.iter_mut().zip(buf.chunks_exact(end)).enumerate() {
            if !SHORT {
                // Load 32 coordinates once for the two heads at this position.
                const COLS: usize = 4;
                for (r, row) in out.iter_mut().enumerate() {
                    let visible = begin + i * ROWS + r + 1;
                    let count = visible.saturating_sub(k).min(block.len());
                    if count == 0 {
                        continue;
                    }
                    let pair = &mut row[2 * offset..][..2 * DIM];
                    let heads = pair.as_chunks_mut::<DIM>().0;
                    for b in (0..DIM / LANES).step_by(COLS) {
                        let mut acc = [[_mm256_setzero_ps(); COLS]; 2];
                        if k != 0 {
                            for (a, head) in acc.iter_mut().zip(heads.iter()) {
                                let prev = &head.as_chunks::<LANES>().0[b..][..COLS];
                                *a = std::array::from_fn(|j| load(&prev[j]));
                            }
                        }
                        for (src, score) in panel.iter().zip(&scores[k..k + count]) {
                            let weights = [
                                _mm256_set1_ps(score[2 * r]),
                                _mm256_set1_ps(score[2 * r + 1]),
                            ];
                            let data = &src.as_chunks::<LANES>().0[b..][..COLS];
                            for (j, col) in data.iter().enumerate() {
                                let v = load(col);
                                for (a, &w) in acc.iter_mut().zip(&weights) {
                                    a[j] = _mm256_add_ps(a[j], _mm256_mul_ps(w, v));
                                }
                            }
                        }
                        for (a, head) in acc.iter().zip(heads.iter_mut()) {
                            let cols = &mut head.as_chunks_mut::<LANES>().0[b..][..COLS];
                            for (dst, &v) in cols.iter_mut().zip(a) {
                                store(dst, v);
                            }
                        }
                    }
                }
                continue;
            }
            // The short triangle uses 64 coordinates per lane.
            for lane in 0..LANES {
                let visible = begin + i * ROWS + lane / 2 + 1;
                let count = visible.saturating_sub(k).min(block.len());
                if count == 0 {
                    continue;
                }
                let dst = &mut out[lane / 2][offset * 2 + (lane % 2) * DIM..][..DIM];
                for (b, cols) in dst.as_chunks_mut::<64>().0.iter_mut().enumerate() {
                    let parts = cols.as_chunks_mut::<LANES>().0;
                    let mut acc: [__m256; 8] = if k == 0 {
                        [_mm256_setzero_ps(); 8]
                    } else {
                        std::array::from_fn(|i| load(&parts[i]))
                    };
                    for (src, score) in panel.iter().zip(&scores[k..k + count]) {
                        let w = _mm256_set1_ps(score[lane]);
                        let data = src.as_chunks::<64>().0[b].as_chunks::<LANES>().0;
                        for (a, col) in acc.iter_mut().zip(data) {
                            *a = _mm256_add_ps(*a, _mm256_mul_ps(w, load(col)));
                        }
                    }
                    for (p, v) in parts.iter_mut().zip(acc) {
                        store(p, v);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{gqa_with_buffer, KV, LANES, Q, ROWS};

    fn data(len: usize, mut seed: u32) -> Vec<f32> {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed as i32 as f32 / (1u32 << 30) as f32
            })
            .collect()
    }

    #[test]
    fn batched_tiles_preserve_offsets_causal_mask_and_output_tail() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        for (start, rows) in [
            (0, 4),
            // Each tile advances by four, so four successive starts
            // cover all eight remainders on both sides of the short path.
            (0, 24),
            (1, 24),
            (2, 24),
            (3, 24),
            (32, 24),
            (33, 24),
            (34, 24),
            (35, 24),
            (7, 17),
            (4, 28),
            (5, 28),
            // A pair can end on either side of a 16-value panel boundary.
            (13, 20),
            (14, 20),
            (29, 36),
            (92, 36),
            (93, 36),
            (253, 36),
            // Boundaries of the shared six-key loop. Vary the visible
            // prefix modulo six and finish on an odd tile or partial row.
            (499, 12),
            (500, 12),
            (497, 17),
            (503, 14),
            (502, 14),
            (507, 11),
            (479, 65),
            (2036, 12),
            (2037, 12),
            (2001, 19),
        ] {
            let end = start + rows;
            let complete = rows / ROWS * ROWS;
            let query = data(rows * Q, 62);
            let mut keys = data(end * KV, 117);
            let mut values = data(end * KV, 79);
            // The last complete query is the only one allowed to see these.
            keys[(start + complete - 1) * KV..].fill(f32::NAN);
            values[(start + complete - 1) * KV..].fill(f32::INFINITY);
            let span = end * LANES;
            let mut scores = vec![f32::NAN; span * 9];
            let mut expected = vec![-123.; rows * Q];
            assert_eq!(
                gqa_with_buffer(
                    &query,
                    &keys,
                    &values,
                    start,
                    &mut expected,
                    &mut scores[..span - 1]
                ),
                None
            );
            for groups in [1, 2, 3, 4, 8, 9] {
                scores.fill(f32::NAN);
                let mut out = vec![-123.; rows * Q];
                out[..complete * Q].fill(f32::NAN);
                assert_eq!(
                    gqa_with_buffer(
                        &query,
                        &keys,
                        &values,
                        start,
                        &mut out,
                        &mut scores[..groups * span]
                    ),
                    Some(complete)
                );
                let limit = (complete - 1) * Q;
                assert!(out[..limit].iter().all(|x| x.is_finite()));
                assert!(out[limit..complete * Q].iter().all(|x| x.is_nan()));
                assert!(out[complete * Q..].iter().all(|&x| x == -123.));
                assert!(scores[groups.min(8) * span..].iter().all(|x| x.is_nan()));
                if groups == 1 {
                    expected = out;
                } else {
                    assert!(
                        out[..limit]
                            .iter()
                            .zip(&expected)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "start={start} rows={rows} groups={groups}"
                    );
                }
            }
        }
    }

    #[test]
    fn compact_single_span_reuses_only_complete_output_rows() {
        use super::KvElement;
        use half::f16;
        use quantinfer_core::Q8_0Block;

        if !std::is_x86_feature_detected!("avx2") {
            return;
        }

        fn check<T: KvElement>(end: usize, rows: usize, keys: &[T], values: &[T]) {
            let start = end - rows;
            let query = data((rows + 3) * Q, 73);
            let mut expected = vec![0.; rows * Q];
            let span = (end + 3) * LANES;
            let mut scratch = vec![f32::NAN; span + 1];
            for (i, dst) in expected
                .as_chunks_mut::<{ ROWS * Q }>()
                .0
                .iter_mut()
                .enumerate()
            {
                let offset = i * ROWS;
                // A single tile cannot borrow any output.
                assert_eq!(
                    gqa_with_buffer(
                        &query[offset * Q..(offset + ROWS) * Q],
                        keys,
                        values,
                        start + offset,
                        dst,
                        &mut scratch[..span],
                    ),
                    Some(ROWS),
                );
            }
            scratch.fill(f32::NAN);
            let mut actual = vec![f32::NAN; query.len()];
            actual[rows * Q..].fill(17.);
            assert_eq!(
                gqa_with_buffer(
                    &query,
                    keys,
                    values,
                    start,
                    &mut actual,
                    &mut scratch[..span]
                ),
                Some(rows),
            );
            assert!(scratch[span].is_nan());
            assert!(actual[rows * Q..].iter().all(|&x| x == 17.));
            assert!(
                expected
                    .iter()
                    .zip(actual)
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
                "end={end} rows={rows}"
            );
        }

        let data = data(2052 * KV, 147);
        let mut halves: Vec<_> = data.iter().copied().map(f16::from_f32).collect();
        let keys = halves.clone();
        halves.reverse();
        for (end, rows) in [
            (255, 32),
            (256, 32),
            (516, 36),
            (517, 36),
            (1025, 64),
            (2048, 32),
            (2049, 32),
        ] {
            check(end, rows, &keys, &halves);
        }
        let mut blocks: Vec<_> = data
            .as_chunks::<32>()
            .0
            .iter()
            .map(|block| Q8_0Block {
                scale: 1. / 64.,
                values: block.map(|x| (x * 64.) as i8),
            })
            .collect();
        let keys = blocks.clone();
        blocks.reverse();
        for (end, rows) in [(1023, 32), (1024, 32), (1033, 32), (2048, 64)] {
            check(end, rows, &keys, &blocks);
        }
    }

    #[test]
    fn compact_tiles_preserve_mask_and_ignore_old_output() {
        use super::KvElement;
        use half::f16;
        use quantinfer_core::Q8_0Block;

        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        fn compare<T: KvElement>(start: usize, rows: usize, keys: &[T], values: &[T]) {
            let mut expected = vec![0.; rows * Q];
            let query = data(rows * Q, 73);
            for groups in [1, 2, 8] {
                let mut out = vec![f32::NAN; rows * Q];
                let mut scores = vec![f32::NAN; (start + rows) * LANES * groups];
                assert_eq!(
                    gqa_with_buffer(&query, keys, values, start, &mut out, &mut scores),
                    Some(rows)
                );
                let limit = (rows - 1) * Q;
                assert!(out[..limit].iter().all(|x| x.is_finite()));
                assert!(out[limit..].iter().all(|x| x.is_nan()));
                if groups == 1 {
                    expected = out;
                } else {
                    assert!(out[..limit]
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                }
            }
        }
        for (start, rows) in [
            (0, 16),
            (1, 16),
            (6, 28),
            (4, 28),
            (5, 28),
            // A pair can end on either side of a 16-value panel boundary.
            (13, 20),
            (14, 20),
            (29, 36),
            (92, 36),
            (93, 36),
            (997, 36),
        ] {
            let end = start + rows;
            let data = data(end * KV, 147);
            let keys: Vec<_> = data.iter().copied().map(f16::from_f32).collect();
            let mut values = keys.clone();
            values[(end - 1) * KV..].fill(f16::NAN);
            compare(start, rows, &keys, &values);

            let keys: Vec<_> = data
                .as_chunks::<32>()
                .0
                .iter()
                .map(|block| Q8_0Block {
                    scale: 1. / 64.,
                    values: block.map(|x| (x * 64.) as i8),
                })
                .collect();
            let mut values = keys.clone();
            for block in &mut values[(end - 1) * (KV / 32)..] {
                block.scale = f32::NAN;
            }
            compare(start, rows, &keys, &values);
        }
    }

    #[test]
    #[ignore = "paired measurements of single and batched ordered AVX2 query tiles"]
    fn gqa_avx2_batch_probe() {
        assert!(std::is_x86_feature_detected!("avx2"));
        batch_probe(false);
    }

    #[test]
    #[ignore = "paired measurements of single and batched ordered AVX-512 query tiles"]
    fn gqa_avx512_batch_probe() {
        assert!(std::is_x86_feature_detected!("avx512f"));
        batch_probe(true);
    }

    fn batch_probe(wide: bool) {
        let (isa, width) = if wide { ("AVX512", 16) } else { ("AVX2", 8) };
        let op = if wide {
            crate::gqa_wide::<f32>
        } else {
            gqa_with_buffer::<f32>
        };
        let query = data(128 * Q, 101);
        let keys = data(8192 * KV, 32);
        let values = data(8192 * KV, 87);
        let short = [(16, 16), (24, 24), (26, 26), (32, 32), (32, 24)];
        let long = [512, 1024, 2048, 4096, 8192].map(|end| (end, 64));
        let extra = [(2048, 128), (4096, 32)];
        for (end, rows) in short.into_iter().chain(extra).filter(|_| !wide).chain(long) {
            let query = &query[..rows * Q];
            let lanes = 64.min(rows / ROWS * LANES);
            let mut scores = vec![0.; end * lanes];
            let mut expected = vec![0.; query.len()];
            let mut out = expected.clone();
            let mut times = [[0u128; 7]; 2];
            for i in 0..8 {
                for j in [i % 2, 1 - i % 2] {
                    let span = end * [width, lanes][j];
                    let start = std::time::Instant::now();
                    let done = op(
                        query,
                        &keys,
                        &values,
                        end - rows,
                        &mut out,
                        &mut scores[..span],
                    );
                    let elapsed = start.elapsed().as_nanos();
                    assert_eq!(done, Some(rows / ROWS * ROWS));
                    if i == 0 && j == 0 {
                        expected.copy_from_slice(&out);
                    } else {
                        assert!(expected
                            .iter()
                            .zip(&out)
                            .all(|(x, y)| x.to_bits() == y.to_bits()));
                    }
                    if i > 0 {
                        times[j][i - 1] = elapsed;
                    }
                }
            }
            for t in &mut times {
                t.sort_unstable();
            }
            eprintln!(
                "GQA {isa} end={end} rows={rows} single_ns={} batched_ns={} ratio={:.4}",
                times[0][3],
                times[1][3],
                times[1][3] as f64 / times[0][3] as f64
            );
        }
    }
}
