//! AVX2 + FMA online prefill. Two four-row tiles cover the same eight-row
//! prefix as the wider kernel. Both use the same ordered 64-key blocks.
use super::{BLOCK, DIM, KV, Q};
use crate::decode::x86::transpose_registers;
use std::arch::x86_64::*;

const ROWS: usize = 4;
const LANES: usize = 2 * ROWS;
const GROUP: usize = 8;

#[target_feature(enable = "avx2,fma")]
fn load(x: &[f32; LANES]) -> __m256 {
    // SAFETY: all eight floats are initialized. Alignment is not required.
    unsafe { _mm256_loadu_ps(x.as_ptr()) }
}

#[target_feature(enable = "avx2,fma")]
fn lanes(v: __m256) -> [f32; LANES] {
    let mut dst = [0.; LANES];
    // SAFETY: the destination holds one complete vector.
    unsafe {
        _mm256_storeu_ps(dst.as_mut_ptr(), v);
    }
    dst
}

#[target_feature(enable = "avx2,fma")]
fn exp_neg(x: __m256) -> __m256 {
    let x = _mm256_max_ps(_mm256_set1_ps(-104.), x);
    let n = _mm256_round_ps::<8>(_mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)));
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.6933594), x);
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-0.00021219444), r);
    let mut y = _mm256_set1_ps(1. / 5040.);
    for c in [1. / 720., 1. / 120., 1. / 24., 1. / 6., 0.5, 1., 1.] {
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(c));
    }
    // AVX2 has no SCALEF. Split 2^n into two normal factors, so only
    // the final product can underflow. Clamped n lies in [-150, 0].
    let n = _mm256_cvttps_epi32(n);
    let hi = _mm256_max_epi32(n, _mm256_set1_epi32(-126));
    let lo = _mm256_sub_epi32(n, hi);
    let power = |n| {
        _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
            n,
            _mm256_set1_epi32(127),
        )))
    };
    _mm256_mul_ps(_mm256_mul_ps(y, power(lo)), power(hi))
}

#[target_feature(enable = "avx2,fma")]
fn visible(skip: usize) -> __m256 {
    // Each query row owns two lanes. The last three keys can hide
    // one, two or three of the earliest rows, even across a block edge.
    _mm256_castsi256_ps(_mm256_cmpgt_epi32(
        _mm256_setr_epi32(1, 1, 2, 2, 3, 3, 4, 4),
        _mm256_set1_epi32(skip as i32),
    ))
}

#[target_feature(enable = "avx2,fma")]
fn dots<const N: usize>(q: &[__m256; DIM], keys: &[[f32; DIM]; N], dst: &mut [__m256; N]) {
    let mut sums = [_mm256_setzero_ps(); N];
    for (d, &col) in q.iter().enumerate() {
        for i in 0..N {
            sums[i] = _mm256_fmadd_ps(col, _mm256_set1_ps(keys[i][d]), sums[i]);
        }
    }
    let scale = _mm256_set1_ps((DIM as f32).sqrt().recip());
    for (out, v) in dst.iter_mut().zip(sums) {
        *out = _mm256_mul_ps(v, scale);
    }
}

#[derive(Clone, Copy)]
struct Tile {
    q: [__m256; DIM],
    sums: [__m256; DIM],
    peak: __m256,
    denom: __m256,
}

impl Tile {
    #[target_feature(enable = "avx2,fma")]
    fn advance(&mut self, keys: &[[f32; DIM]], values: &[[f32; DIM]], k: usize, end: usize) {
        let mut buf = [_mm256_setzero_ps(); BLOCK];
        let count = (end - k).min(BLOCK);
        let scores = &mut buf[..count];
        // Eight independent FMA chains reuse one query column. The smaller
        // groups finish the causal tail without reading the next key.
        let (octets, tail) = scores.as_chunks_mut::<8>();
        let (heads, rest) = keys[..count].as_chunks::<8>();
        for (dst, src) in octets.iter_mut().zip(heads) {
            dots(&self.q, src, dst);
        }
        let (quads, tail) = tail.as_chunks_mut::<4>();
        let (heads, rest) = rest.as_chunks::<4>();
        for (dst, src) in quads.iter_mut().zip(heads) {
            dots(&self.q, src, dst);
        }
        for (dst, src) in tail.iter_mut().zip(rest) {
            dots(
                &self.q,
                std::array::from_ref(src),
                std::array::from_mut(dst),
            );
        }
        let shared = end - (ROWS - 1);
        let full = shared.saturating_sub(k).min(scores.len());
        let hidden = k.saturating_sub(shared);
        for (j, v) in scores[full..].iter_mut().enumerate() {
            *v = _mm256_blendv_ps(
                _mm256_set1_ps(f32::NEG_INFINITY),
                *v,
                visible(hidden + j + 1),
            );
        }
        let old = self.peak;
        for &v in scores.iter() {
            self.peak = _mm256_max_ps(v, self.peak);
        }
        let rescale = exp_neg(_mm256_sub_ps(old, self.peak));
        self.denom = _mm256_mul_ps(self.denom, rescale);
        for v in scores.iter_mut() {
            *v = exp_neg(_mm256_sub_ps(*v, self.peak));
            self.denom = _mm256_add_ps(self.denom, *v);
        }
        // Hold eight channels in registers and reuse the score across all
        // of them. Select the old sum for every invisible value, even NaN.
        for (i, part) in self.sums.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let mut acc = *part;
            for v in &mut acc {
                *v = _mm256_mul_ps(*v, rescale);
            }
            let base = i * 8;
            for (row, &score) in values.iter().zip(&scores[..full]) {
                for (v, &x) in acc.iter_mut().zip(&row[base..base + 8]) {
                    *v = _mm256_fmadd_ps(score, _mm256_set1_ps(x), *v);
                }
            }
            for (j, (row, &score)) in values[full..].iter().zip(&scores[full..]).enumerate() {
                let mask = visible(hidden + j + 1);
                for (v, &x) in acc.iter_mut().zip(&row[base..base + 8]) {
                    let next = _mm256_fmadd_ps(score, _mm256_set1_ps(x), *v);
                    *v = _mm256_blendv_ps(*v, next, mask);
                }
            }
            *part = acc;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
pub(super) fn run(
    queries: &[[f32; Q]],
    keys: &[[f32; KV]],
    values: &[[f32; KV]],
    start: usize,
    output: &mut [[f32; Q]],
) {
    let empty = Tile {
        q: [_mm256_setzero_ps(); DIM],
        sums: [_mm256_setzero_ps(); DIM],
        peak: _mm256_set1_ps(f32::MIN),
        denom: _mm256_setzero_ps(),
    };
    let mut kbuf = [[0.; DIM]; BLOCK];
    let mut vbuf = [[0.; DIM]; BLOCK];
    let mut group = [empty; GROUP];
    for head in 0..8 {
        let offset = head * DIM;
        for (g, (q, out)) in queries
            .chunks(GROUP * ROWS)
            .zip(output.chunks_mut(GROUP * ROWS))
            .enumerate()
        {
            let begin = start + g * GROUP * ROWS;
            let last = begin + q.len();
            let states = &mut group[..q.len() / ROWS];
            for (state, rows) in states.iter_mut().zip(q.as_chunks::<ROWS>().0) {
                state.peak = empty.peak;
                state.denom = empty.denom;
                state.sums.fill(_mm256_setzero_ps());
                for (d, cols) in state.q.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                    let mut block = [_mm256_setzero_ps(); 8];
                    for (i, v) in block.iter_mut().enumerate() {
                        let base = offset * 2 + i % 2 * DIM + d * 8;
                        *v = load(rows[i / 2][base..base + 8].try_into().unwrap());
                    }
                    *cols = transpose_registers(block);
                }
            }
            for k in (0..last).step_by(BLOCK) {
                let count = (last - k).min(BLOCK);
                for j in 0..count {
                    kbuf[j].copy_from_slice(&keys[k + j][offset..offset + DIM]);
                    vbuf[j].copy_from_slice(&values[k + j][offset..offset + DIM]);
                }
                for (i, tile) in states.iter_mut().enumerate() {
                    let end = begin + (i + 1) * ROWS;
                    if k < end {
                        tile.advance(&kbuf[..count], &vbuf[..count], k, end);
                    }
                }
            }
            for (tile, rows) in states.iter().zip(out.as_chunks_mut::<ROWS>().0) {
                for (d, block) in tile.sums.as_chunks::<8>().0.iter().enumerate() {
                    let mut cols = *block;
                    for v in &mut cols {
                        *v = _mm256_div_ps(*v, tile.denom);
                    }
                    for (i, v) in transpose_registers(cols).into_iter().enumerate() {
                        let base = offset * 2 + i % 2 * DIM + d * 8;
                        rows[i / 2][base..base + 8].copy_from_slice(&lanes(v));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{gqa_online, gqa_online_avx2, gqa_with_buffer};
    fn available() -> bool {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    fn values(n: usize, mut seed: u32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32 as f32) / 1073741824.
            })
            .collect()
    }

    #[test]
    fn avx2_online_keeps_key_dot_order_for_full_and_tail_groups() {
        if !available() {
            return;
        }
        #[target_feature(enable = "avx2,fma")]
        fn check<const N: usize>() {
            let queries = values(DIM * LANES, 67);
            let keys = values(N * DIM, 89);
            let keys: &[[f32; DIM]; N] = keys.as_chunks::<DIM>().0.try_into().unwrap();
            let mut q = [_mm256_setzero_ps(); DIM];
            for (column, data) in q.iter_mut().zip(queries.as_chunks::<LANES>().0) {
                *column = load(data);
            }
            let mut scores = [_mm256_setzero_ps(); N];
            dots(&q, keys, &mut scores);
            for (score, key) in scores.into_iter().zip(keys) {
                for (lane, got) in lanes(score).into_iter().enumerate() {
                    let sum = key.iter().enumerate().fold(0.0_f32, |acc, (d, &v)| {
                        queries[d * LANES + lane].mul_add(v, acc)
                    });
                    assert_eq!(got.to_bits(), (sum * (DIM as f32).sqrt().recip()).to_bits());
                }
            }
        }
        // SAFETY: both features were checked before entering the SIMD test.
        unsafe {
            check::<8>();
            check::<4>();
            check::<1>();
        }
    }

    #[test]
    fn avx2_exp_preserves_subnormals_and_zero() {
        if !available() {
            return;
        }
        // SAFETY: AVX2 and FMA were both checked above.
        let exp = |a| unsafe { lanes(exp_neg(load(&a))) };
        for i in 0..=16384 {
            let x = std::array::from_fn(|j| -((8 * i + j) as f32) / 1024.);
            for (v, z) in x.into_iter().zip(exp(x)) {
                let want = v.exp();
                assert!(
                    (z - want).abs() <= 2e-7 * want + f32::from_bits(1),
                    "{v} {want} {z}"
                );
            }
        }
        assert_eq!(exp([0.; 8]), [1.; 8]);
        assert_eq!(exp([f32::NEG_INFINITY; 8]), [0.; 8]);
        assert!(exp([f32::NAN; 8])[0].is_nan());
    }

    #[test]
    fn avx2_online_checks_views_and_skips_masked_nonfinite_values() {
        let q = values(9 * Q, 1);
        let kv = values(73 * KV, 2);
        let mut out = vec![-1.; 9 * Q];
        assert_eq!(gqa_online_avx2(&q, &kv, &kv, usize::MAX, &mut out), None);
        assert_eq!(gqa_online_avx2(&q, &kv, &kv, 65, &mut out), None);
        assert_eq!(gqa_online_avx2(&q, &kv[1..], &kv, 0, &mut out), None);
        assert_eq!(
            gqa_online_avx2(&q[..7 * Q], &kv, &kv, 0, &mut out[..7 * Q]),
            Some(0)
        );
        if !available() {
            assert_eq!(gqa_online_avx2(&q, &kv, &kv, 0, &mut out), Some(0));
            assert!(out.iter().all(|&x| x == -1.));
            return;
        }
        for start in 56..=64 {
            for poison in 1..8 {
                let mut k = kv.clone();
                let mut v = kv.clone();
                k[(start + poison) * KV..].fill(f32::NAN);
                v[(start + poison) * KV..].fill(f32::INFINITY);
                assert_eq!(gqa_online_avx2(&q, &k, &v, start, &mut out), Some(8));
                assert!(out[..poison * Q].iter().all(|x| x.is_finite()));
                assert!(out[8 * Q..].iter().all(|&x| x == -1.));
                let mut exact = vec![0.; 8 * Q];
                assert_eq!(
                    gqa_with_buffer(
                        &q[..8 * Q],
                        &kv,
                        &kv,
                        start,
                        &mut exact,
                        &mut vec![0.; 73 * 8]
                    ),
                    Some(8)
                );
                for (a, b) in out[..poison * Q].iter().zip(exact) {
                    assert!((a - b).abs() < 2e-5);
                }
            }
        }
    }

    #[test]
    fn avx2_online_agrees_across_widths_groups_and_prefixes() {
        if !available() {
            return;
        }
        for (start, rows) in [(0, 8), (57, 26), (61, 39), (1919, 64), (1920, 128)] {
            let n = rows / 8 * 8;
            let q = values(rows * Q, 11);
            let k = values((start + rows) * KV, 12);
            let v = values(k.len(), 13);
            let mut actual = vec![43.; q.len()];
            let mut expected = actual.clone();
            assert_eq!(gqa_online_avx2(&q, &k, &v, start, &mut actual), Some(n));
            if gqa_online(&q, &k, &v, start, &mut expected) == Some(n) {
                for (i, (x, y)) in actual.iter().zip(&expected).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "at {start} {rows} {i}");
                }
            }
            let mut scratch = vec![0.; (start + rows) * 8];
            assert_eq!(
                gqa_with_buffer(
                    &q[..n * Q],
                    &k,
                    &v,
                    start,
                    &mut expected[..n * Q],
                    &mut scratch
                ),
                Some(n)
            );
            assert!(actual[..n * Q]
                .iter()
                .zip(&expected)
                .all(|(a, b)| (a - b).abs() < 2e-5));
            assert!(actual[n * Q..].iter().all(|&x| x == 43.));
        }
    }

    #[test]
    #[ignore = "paired AVX2 FMA online and ordered GQA on 16/8/128 F32"]
    fn avx2_online_probe() {
        assert!(available());
        for (start, rows) in [(0, 24), (0, 128), (384, 128), (1920, 128), (8064, 128)] {
            let q = values(rows * Q, 22);
            let k = values((start + rows) * KV, 23);
            let v = values(k.len(), 24);
            let mut a = vec![0.; q.len()];
            let mut b = a.clone();
            let mut scratch = vec![0.; (start + rows) * 8];
            let mut ratios = vec![];
            for round in 0..6 {
                let mut times = [0.; 2];
                for i in [round % 2, 1 - round % 2] {
                    let now = std::time::Instant::now();
                    let done = if i == 0 {
                        gqa_with_buffer(&q, &k, &v, start, &mut a, &mut scratch)
                    } else {
                        gqa_online_avx2(&q, &k, &v, start, &mut b)
                    };
                    times[i] = now.elapsed().as_secs_f64();
                    assert_eq!(done, Some(rows));
                }
                assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 2e-5));
                if round != 0 {
                    ratios.push(times[1] / times[0]);
                }
            }
            ratios.sort_by(f64::total_cmp);
            eprintln!("avx2 online {start}+{rows} ratio={:.4}", ratios[2]);
        }
    }
}
