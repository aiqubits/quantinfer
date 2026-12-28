//! Reuse one head across up to four eight-row tiles. The public
//! entry validates the causal extent and all complete output rows.
use super::{
    x86::{dot, load, normalize, store},
    KvElement, DIM, KV, Q, ROWS, WIDTH,
};
use std::arch::x86_64::*;

const PANEL: usize = 32;
const GROUPS: usize = 4;
const STEP: usize = 8;

#[target_feature(enable = "avx512f")]
pub(super) fn run<T: KvElement>(
    queries: &[[f32; Q]],
    keys: &[[T; KV]],
    values: &[[T; KV]],
    start: usize,
    output: &mut [[f32; Q]],
    buf: &mut [[f32; WIDTH]],
) {
    let tiles = queries.as_chunks::<ROWS>().0;
    let outputs = output.as_chunks_mut::<ROWS>().0;
    let groups = (buf.len() / (start + queries.len())).min(GROUPS);
    debug_assert!(groups > 0);
    // Start a fresh sum even when output is recycled from a prior layer.
    for row in outputs.iter_mut().flatten() {
        row.fill(0.);
    }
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
                    dot::<STEP, _>(q, &keys[k..k + STEP], offset, &mut score[k..k + STEP]);
                }
            }
            for (i, (q, score)) in transposed.iter().zip(buf.chunks_exact_mut(end)).enumerate() {
                let n = begin + (i + 1) * ROWS;
                let tail_end = n / STEP * STEP;
                for k in (full..tail_end).step_by(STEP) {
                    dot::<STEP, _>(q, &keys[k..k + STEP], offset, &mut score[k..k + STEP]);
                }
                for k in tail_end..n {
                    dot::<1, _>(q, &keys[k..k + 1], offset, &mut score[k..k + 1]);
                }
                normalize(&mut score[..n]);
            }
            // Read 32 consecutive values of this head into 16 KiB
            // to avoid the 4 KiB row stride during repeated reductions.
            let full = (begin + 1) / PANEL * PANEL;
            for k in (0..full).step_by(PANEL) {
                let mut panel = [[0.; DIM]; PANEL];
                for (row, src) in panel.iter_mut().zip(&values[k..k + PANEL]) {
                    let mut temp = [0.; DIM];
                    row.copy_from_slice(T::head(src, offset, &mut temp));
                }
                for (out, scores) in outs.iter_mut().zip(buf.chunks_exact(end)) {
                    for lane in 0..WIDTH {
                        let dst = &mut out[lane / 2][offset * 2 + (lane % 2) * DIM..][..DIM];
                        let parts = dst.as_chunks_mut::<WIDTH>().0;
                        let mut acc: [__m512; DIM / WIDTH] =
                            std::array::from_fn(|i| load(&parts[i]));
                        for (src, row) in panel.iter().zip(&scores[k..k + PANEL]) {
                            let w = _mm512_set1_ps(row[lane]);
                            for (a, col) in acc.iter_mut().zip(src.as_chunks::<WIDTH>().0) {
                                *a = _mm512_add_ps(*a, _mm512_mul_ps(w, load(col)));
                            }
                        }
                        for (p, v) in parts.iter_mut().zip(acc) {
                            store(p, v);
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
                        .as_chunks::<WIDTH>()
                        .0;
                    for (lane, &weight) in scores[k]
                        .iter()
                        .enumerate()
                        .skip(k.saturating_sub(begin + i * ROWS) * 2)
                    {
                        let dst = &mut out[lane / 2][offset * 2 + (lane % 2) * DIM..][..DIM];
                        let w = _mm512_set1_ps(weight);
                        for (p, col) in dst.as_chunks_mut::<WIDTH>().0.iter_mut().zip(cols) {
                            store(p, _mm512_add_ps(load(p), _mm512_mul_ps(w, load(col))));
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
fn dot_pair<T: KvElement>(
    q: &[[__m512; DIM]],
    keys: &[[T; KV]],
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
