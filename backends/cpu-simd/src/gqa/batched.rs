//! Ordered AVX2 prefill. Each iteration reuses the same key and value
//! panel across up to eight four-query tiles from one head.
use super::{
    x86::{dot, load, normalize, store},
    KvElement, DIM, LANES, Q, ROWS,
};
use std::arch::x86_64::*;

const STEP: usize = 8;

#[target_feature(enable = "avx2")]
pub(super) fn prefill<T: KvElement, const STRIDE: usize>(
    queries: &[[f32; Q]],
    keys: &[[T; STRIDE]],
    values: &[[T; STRIDE]],
    start: usize,
    output: &mut [[f32; Q]],
    buf: &mut [[f32; LANES]],
) {
    // Specialize once so the streaming loop keeps its original shape.
    if start + queries.len() <= 32 {
        run::<T, STRIDE, true>(queries, keys, values, start, output, buf);
    } else {
        run::<T, STRIDE, false>(queries, keys, values, start, output, buf);
    }
}

#[target_feature(enable = "avx2")]
#[inline(never)]
fn run<T: KvElement, const STRIDE: usize, const SHORT: bool>(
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
    // The short path initializes each complete output lane in registers.
    // The streaming path accumulates in the checked output prefix.
    if !SHORT {
        for row in outputs.iter_mut().flatten() {
            row.fill(0.);
        }
    }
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
            // Reuse each eight-key block before advancing through KV.
            let full = (begin + 1) / STEP * STEP;
            for k in (0..full).step_by(STEP) {
                for (q, score) in transposed.iter().zip(buf.chunks_exact_mut(end)) {
                    dot::<STEP, _, STRIDE>(q, &keys[k..k + STEP], offset, &mut score[k..k + STEP]);
                }
            }
            for (i, (q, score)) in transposed.iter().zip(buf.chunks_exact_mut(end)).enumerate() {
                let n = begin + (i + 1) * ROWS;
                let tail_end = n / STEP * STEP;
                for k in (full..tail_end).step_by(STEP) {
                    dot::<STEP, _, STRIDE>(q, &keys[k..k + STEP], offset, &mut score[k..k + STEP]);
                }
                let mut last = tail_end;
                if SHORT && n - last >= 4 {
                    dot::<4, _, STRIDE>(
                        q,
                        &keys[last..last + 4],
                        offset,
                        &mut score[last..last + 4],
                    );
                    last += 4;
                }
                for k in last..n {
                    dot::<1, _, STRIDE>(q, &keys[k..k + 1], offset, &mut score[k..k + 1]);
                }
                normalize(&mut score[..n]);
            }
            if SHORT {
                short_values(outs, &values[..end], offset, buf, begin);
                continue;
            }
            // Keep 64 coordinates in eight registers for eight successive
            // keys. Accumulate in the original order without contracting.
            for k in (0..full).step_by(STEP) {
                let mut decoded = [0.; 1024];
                let (data, stride, base) =
                    T::panel(values[k..k + STEP].as_flattened(), offset, &mut decoded);
                for (out, scores) in outs.iter_mut().zip(buf.chunks_exact(end)) {
                    for lane in 0..LANES {
                        let dst = &mut out[lane / 2][offset * 2 + (lane % 2) * DIM..][..DIM];
                        for (b, cols) in dst.as_chunks_mut::<64>().0.iter_mut().enumerate() {
                            let parts = cols.as_chunks_mut::<LANES>().0;
                            let mut acc: [__m256; 8] = std::array::from_fn(|i| load(&parts[i]));
                            for (i, row) in scores[k..k + STEP].iter().enumerate() {
                                let w = _mm256_set1_ps(row[lane]);
                                let first = base + i * stride + b * 64;
                                let src = data[first..first + 64].as_chunks::<LANES>().0;
                                for (a, col) in acc.iter_mut().zip(src) {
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
            // The triangle cannot multiply by a zero weight. NaNs in a
            // masked value must not propagate into an earlier query.
            for (i, (out, scores)) in outs.iter_mut().zip(buf.chunks_exact(end)).enumerate() {
                for k in full..begin + (i + 1) * ROWS {
                    let mut decoded = [0.; DIM];
                    let cols = T::head(&values[k], offset, &mut decoded)
                        .as_chunks::<LANES>()
                        .0;
                    for (lane, &weight) in scores[k]
                        .iter()
                        .enumerate()
                        .skip(k.saturating_sub(begin + i * ROWS) * 2)
                    {
                        let dst = &mut out[lane / 2][offset * 2 + (lane % 2) * DIM..][..DIM];
                        let w = _mm256_set1_ps(weight);
                        for (p, col) in dst.as_chunks_mut::<LANES>().0.iter_mut().zip(cols) {
                            store(p, _mm256_add_ps(load(p), _mm256_mul_ps(w, load(col))));
                        }
                    }
                }
            }
        }
    }
}

/// On a short prompt the causal tail can cover the entire batch.
/// Decode each value head once, then keep each lane's 64 partial sums
/// across its visible keys. Never multiply by a masked NaN or infinity.
#[target_feature(enable = "avx2")]
fn short_values<T: KvElement, const STRIDE: usize>(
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
            (0, 24),
            (2, 24),
            (7, 17),
            (4, 28),
            (5, 28),
            (92, 36),
            (93, 36),
            (253, 36),
            (479, 65),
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
    fn compact_short_tiles_preserve_mask_and_ignore_old_output() {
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
            (92, 36),
            (93, 36),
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
        let query = data(64 * Q, 101);
        let keys = data(8192 * KV, 32);
        let values = data(8192 * KV, 87);
        let short = [(16, 16), (24, 24), (26, 26), (32, 32), (32, 24)];
        let long = [512, 1024, 2048, 4096, 8192].map(|end| (end, 64));
        for (end, rows) in short.into_iter().filter(|_| !wide).chain(long) {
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
