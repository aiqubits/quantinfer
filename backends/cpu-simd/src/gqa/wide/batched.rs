//! Reuse one head across up to four eight-row tiles. The public
//! entry validates the causal extent and all complete output rows.
use super::{
    pack_queries,
    x86::{dot, load, normalize, store},
    KvElement, DIM, Q, ROWS, WIDTH,
};
use std::arch::x86_64::*;

const PANEL: usize = 32;
const GROUPS: usize = 4;
const STEP: usize = 8;

#[target_feature(enable = "avx512f")]
pub(super) fn run<T: KvElement, const STRIDE: usize>(
    queries: &[[f32; Q]],
    keys: &[[T; STRIDE]],
    values: &[[T; STRIDE]],
    start: usize,
    output: &mut [[f32; Q]],
    buf: &mut [[f32; WIDTH]],
) {
    let tiles = queries.as_chunks::<ROWS>().0;
    let outputs = output.as_chunks_mut::<ROWS>().0;
    let groups = (buf.len() / (start + queries.len())).min(GROUPS);
    debug_assert!(groups > 0);
    let mut transposed = [[_mm512_setzero_ps(); DIM]; GROUPS];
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
                pack_queries(query, offset, tr);
            }
            let buf = &mut buf[..end * qs.len()];
            // All tiles can see keys through the first query position.
            // Reuse each eight-key block before advancing through KV.
            let full = (begin + 1) / STEP * STEP;
            for k in (0..full).step_by(STEP) {
                let mut paired = 0;
                while paired + 2 <= qs.len() {
                    dot_pair(
                        &transposed[paired..paired + 2],
                        &keys[k..k + STEP],
                        offset,
                        &mut buf[paired * end + k..],
                        end,
                    );
                    paired += 2;
                }
                for (q, score) in transposed
                    .iter()
                    .zip(buf.chunks_exact_mut(end))
                    .skip(paired)
                {
                    dot::<STEP, _, STRIDE>(q, &keys[k..k + STEP], offset, &mut score[k..k + STEP]);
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
            // Copy each value head once for all visible queries in the batch.
            // A token's two query heads share one loaded vector, with eight
            // independent ordered accumulators per head. Exclude the entire
            // masked suffix before multiplying, even for non-finite values.
            for k in (0..end).step_by(PANEL) {
                let mut panel = [[0.; DIM]; PANEL];
                for (row, src) in panel.iter_mut().zip(&values[k..end]) {
                    let mut temp = [0.; DIM];
                    row.copy_from_slice(T::head(src, offset, &mut temp));
                }
                for (i, (out, scores)) in outs.iter_mut().zip(buf.chunks_exact(end)).enumerate() {
                    for (r, row) in out.iter_mut().enumerate() {
                        let visible = (begin + i * ROWS + r + 1).saturating_sub(k).min(PANEL);
                        if visible == 0 {
                            continue;
                        }
                        let dst = row[2 * offset..][..2 * DIM].as_chunks_mut::<WIDTH>().0;
                        let mut acc: [__m512; 2 * DIM / WIDTH] = if k == 0 {
                            [_mm512_setzero_ps(); 2 * DIM / WIDTH]
                        } else {
                            std::array::from_fn(|d| load(&dst[d]))
                        };
                        for (src, score) in panel.iter().zip(&scores[k..k + visible]) {
                            let left = _mm512_set1_ps(score[2 * r]);
                            let right = _mm512_set1_ps(score[2 * r + 1]);
                            for (d, col) in src.as_chunks::<WIDTH>().0.iter().enumerate() {
                                let x = load(col);
                                acc[d] = _mm512_add_ps(acc[d], _mm512_mul_ps(left, x));
                                acc[d + DIM / WIDTH] =
                                    _mm512_add_ps(acc[d + DIM / WIDTH], _mm512_mul_ps(right, x));
                            }
                        }
                        for (p, v) in dst.iter_mut().zip(acc) {
                            store(p, v);
                        }
                    }
                }
            }
        }
    }
}

// Sixteen independent ordered accumulators reuse each key broadcast
// for two transposed query tiles before advancing one head coordinate.
#[target_feature(enable = "avx512f")]
fn dot_pair<T: KvElement, const STRIDE: usize>(
    q: &[[__m512; DIM]],
    keys: &[[T; STRIDE]],
    offset: usize,
    scores: &mut [[f32; WIDTH]],
    stride: usize,
) {
    let mut decoded = [[0.; DIM]; STEP];
    let mut it = keys.iter();
    let k = decoded
        .each_mut()
        .map(|dst| T::head(it.next().unwrap(), offset, dst));
    let mut sums = [[_mm512_set1_ps(-0.); STEP]; 2];
    for d in 0..DIM {
        let cols: [__m512; 2] = std::array::from_fn(|i| q[i][d]);
        for i in 0..STEP {
            let v = _mm512_set1_ps(k[i][d]);
            for g in 0..2 {
                sums[g][i] = _mm512_add_ps(sums[g][i], _mm512_mul_ps(cols[g], v));
            }
        }
    }
    let scale = _mm512_set1_ps((DIM as f32).sqrt().recip());
    for (group, acc) in sums.into_iter().enumerate() {
        for (i, v) in acc.into_iter().enumerate() {
            store(&mut scores[group * stride + i], _mm512_mul_ps(v, scale));
        }
    }
}
