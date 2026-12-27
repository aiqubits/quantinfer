//! Experimental blockwise online softmax. For a fixed query tile keep only
//! the running maximum, denominator, and unnormalized weighted values.
use super::{DIM, KV, Q};
#[cfg(target_arch = "x86_64")]
const ROWS: usize = 8;
#[cfg(target_arch = "x86_64")]
const LANES: usize = 16;
#[cfg(target_arch = "x86_64")]
const BLOCK: usize = 64;

/// AVX-512F F32 prefill for 16 query heads sharing 8 KV heads, width 128.
/// Uses FMA and different rounding from the ordered kernel. Returns the
/// number of complete query rows and never modifies an unprocessed suffix.
pub fn gqa_online(
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    start: usize,
    out: &mut [f32],
) -> Option<usize> {
    let rows = queries.len() / Q;
    if !queries.len().is_multiple_of(Q)
        || queries.len() != out.len()
        || keys.len() != values.len()
        || !keys.len().is_multiple_of(KV)
        || start.checked_add(rows)? > keys.len() / KV
    {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    if rows >= ROWS && std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: runtime feature detection and complete Q/K/V rows above.
        // Each tile's last visible key is within the checked causal prefix.
        unsafe {
            x86::run(
                queries.as_chunks::<Q>().0,
                keys.as_chunks::<KV>().0,
                values.as_chunks::<KV>().0,
                start,
                out.as_chunks_mut::<Q>().0,
            );
        }
        return Some(rows / ROWS * ROWS);
    }
    Some(0)
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;
    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) fn load(row: &[f32; LANES]) -> __m512 {
        // SAFETY: row holds exactly sixteen floats.
        unsafe { _mm512_loadu_ps(row.as_ptr()) }
    }
    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) fn lanes(v: __m512) -> [f32; LANES] {
        let mut row = [0.; LANES];
        // SAFETY: row is an exclusive sixteen-element array.
        unsafe {
            _mm512_storeu_ps(row.as_mut_ptr(), v);
        }
        row
    }

    // x is a non-positive difference of maxima or scores. Reduce it to
    // n*ln(2) + r, |r| <= ln(2)/2. Use the degree-seven Taylor expansion
    // for exp(r). SCALEF handles the final power of two and underflow.
    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) fn exp_neg(x: __m512) -> __m512 {
        let x = _mm512_max_ps(_mm512_set1_ps(-104.), x);
        let n =
            _mm512_roundscale_ps::<8>(_mm512_mul_ps(x, _mm512_set1_ps(std::f32::consts::LOG2_E)));
        let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.6933594), x);
        let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-0.00021219444), r);
        let mut y = _mm512_set1_ps(1. / 5040.);
        for c in [1. / 720., 1. / 120., 1. / 24., 1. / 6., 0.5, 1., 1.] {
            y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(c));
        }
        _mm512_scalef_ps(y, n)
    }

    #[target_feature(enable = "avx512f")]
    fn dots<const N: usize>(
        q: &[__m512; DIM],
        keys: &[[f32; KV]],
        offset: usize,
        dst: &mut [__m512],
    ) {
        let heads: [&[f32; DIM]; N] =
            std::array::from_fn(|i| keys[i][offset..offset + DIM].try_into().unwrap());
        let mut sums = [_mm512_setzero_ps(); N];
        for (d, &col) in q.iter().enumerate() {
            for i in 0..N {
                sums[i] = _mm512_fmadd_ps(col, _mm512_set1_ps(heads[i][d]), sums[i]);
            }
        }
        let scale = _mm512_set1_ps((DIM as f32).sqrt().recip());
        for (out, v) in dst.iter_mut().zip(sums) {
            *out = _mm512_mul_ps(v, scale);
        }
    }

    // Each lane holds one query head, each register one output dimension.
    // The last seven keys have a triangular mask. Do not multiply masked
    // values by zero as that would leak NaNs from later positions.
    #[target_feature(enable = "avx512f")]
    fn weighted(
        sums: &mut [__m512; DIM],
        v: &[[f32; KV]],
        offset: usize,
        scores: &[__m512],
        rescale: __m512,
        full: usize,
        masked: usize,
    ) {
        for (part, acc) in sums.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            let mut y = *acc;
            for x in &mut y {
                *x = _mm512_mul_ps(*x, rescale);
            }
            let base = offset + part * 16;
            for (row, &score) in v.iter().zip(&scores[..full]) {
                for (s, &val) in y.iter_mut().zip(&row[base..base + 16]) {
                    *s = _mm512_fmadd_ps(score, _mm512_set1_ps(val), *s);
                }
            }
            for (j, (row, &score)) in v[full..].iter().zip(&scores[full..]).enumerate() {
                let mask = u16::MAX << ((masked + j + 1) * 2);
                for (s, &val) in y.iter_mut().zip(&row[base..base + 16]) {
                    *s = _mm512_mask3_fmadd_ps(score, _mm512_set1_ps(val), *s, mask);
                }
            }
            *acc = y;
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) fn run(
        queries: &[[f32; Q]],
        keys: &[[f32; KV]],
        values: &[[f32; KV]],
        start: usize,
        output: &mut [[f32; Q]],
    ) {
        let tiles = queries.as_chunks::<ROWS>().0;
        let outputs = output.as_chunks_mut::<ROWS>().0;
        for head in 0..8 {
            let offset = head * DIM;
            for (tile, (queries, out)) in tiles.iter().zip(outputs.iter_mut()).enumerate() {
                let end = start + (tile + 1) * ROWS;
                let shared = end - (ROWS - 1);
                let mut q = [_mm512_setzero_ps(); DIM];
                for (d, col) in q.iter_mut().enumerate() {
                    *col = load(&std::array::from_fn(|i| {
                        queries[i / 2][offset * 2 + i % 2 * DIM + d]
                    }));
                }
                let mut sums = [_mm512_setzero_ps(); DIM];
                let mut peak = _mm512_set1_ps(f32::MIN);
                let mut denom = _mm512_setzero_ps();
                let mut buf = [_mm512_setzero_ps(); BLOCK];
                for k in (0..end).step_by(BLOCK) {
                    let n = (end - k).min(BLOCK);
                    let scores = &mut buf[..n];
                    let aligned = n / 8 * 8;
                    for j in (0..aligned).step_by(8) {
                        dots::<8>(&q, &keys[k + j..k + j + 8], offset, &mut scores[j..j + 8]);
                    }
                    for j in aligned..n {
                        dots::<1>(&q, &keys[k + j..k + j + 1], offset, &mut scores[j..j + 1]);
                    }
                    let full = shared.saturating_sub(k).min(n);
                    let masked = k.saturating_sub(shared);
                    for (i, score) in scores[full..].iter_mut().enumerate() {
                        let mask = u16::MAX << ((masked + i + 1) * 2);
                        *score =
                            _mm512_mask_mov_ps(_mm512_set1_ps(f32::NEG_INFINITY), mask, *score);
                    }
                    let old = peak;
                    for &score in scores.iter() {
                        peak = _mm512_max_ps(score, peak);
                    }
                    let rescale = exp_neg(_mm512_sub_ps(old, peak));
                    denom = _mm512_mul_ps(denom, rescale);
                    for score in scores.iter_mut() {
                        *score = exp_neg(_mm512_sub_ps(*score, peak));
                        denom = _mm512_add_ps(denom, *score);
                    }
                    weighted(
                        &mut sums,
                        &values[k..k + n],
                        offset,
                        scores,
                        rescale,
                        full,
                        masked,
                    );
                }
                for (d, sum) in sums.into_iter().enumerate() {
                    let column = lanes(_mm512_div_ps(sum, denom));
                    for (i, v) in column.into_iter().enumerate() {
                        out[i / 2][offset * 2 + i % 2 * DIM + d] = v;
                    }
                }
            }
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::gqa_wide;

    fn data(len: usize, mut seed: u32) -> Vec<f32> {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed as i32 as f32 / (1u32 << 30) as f32
            })
            .collect()
    }

    #[test]
    fn exp_accuracy_across_underflow_and_reduction_boundaries() {
        if !std::arch::is_x86_feature_detected!("avx512f") {
            return;
        }
        // SAFETY: this test is guarded by AVX-512F detection above.
        let exp = |x| unsafe { x86::lanes(x86::exp_neg(x86::load(&x))) };
        for i in 0..=8192 {
            let input = std::array::from_fn(|j| -((i * LANES + j) as f32) / 1024.);
            for (x, a) in input.into_iter().zip(exp(input)) {
                let expected = x.exp();
                assert!(
                    (a - expected).abs() <= 2e-7 * expected + f32::from_bits(1),
                    "{x}: {expected} vs {a}"
                );
            }
        }
        assert_eq!(exp([f32::NEG_INFINITY; LANES]), [0.; LANES]);
        assert_eq!(exp([0.; LANES]), [1.; LANES]);
        assert!(exp([f32::NAN; LANES])[0].is_nan());
    }

    #[test]
    fn invalid_or_partial_views_leave_output_alone() {
        let q = vec![0.; 9 * Q];
        let kv = vec![1.; 10 * KV];
        let mut out = vec![-1.; q.len()];
        for start in [2, usize::MAX] {
            assert_eq!(gqa_online(&q, &kv, &kv, start, &mut out), None);
        }
        assert_eq!(gqa_online(&q[1..], &kv, &kv, 0, &mut out[1..]), None);
        assert_eq!(gqa_online(&q, &kv, &kv, 0, &mut out[1..]), None);
        assert_eq!(gqa_online(&q, &kv[1..], &kv[1..], 0, &mut out), None);
        assert_eq!(gqa_online(&q, &kv, &kv[KV..], 0, &mut out), None);
        assert_eq!(
            gqa_online(&q[..7 * Q], &kv, &kv, 0, &mut out[..7 * Q]),
            Some(0)
        );
        assert!(out.iter().all(|&x| x == -1.));
        if std::arch::is_x86_feature_detected!("avx512f") {
            assert_eq!(gqa_online(&q, &kv, &kv, 1, &mut out), Some(8));
            assert!(out[..8 * Q].iter().all(|&x| x == 1.));
            assert!(out[8 * Q..].iter().all(|&x| x == -1.));
        }
    }

    #[test]
    fn causal_lanes_across_block_edges_ignore_poisoned_keys_and_values() {
        if !std::arch::is_x86_feature_detected!("avx512f") {
            return;
        }
        let q = data(8 * Q, 43);
        let mut actual = vec![0.; q.len()];
        let mut expected = actual.clone();
        let mut scores = vec![0.; 72 * 16];
        for end in 63..=71 {
            let mut k = data(end * KV, 11);
            let mut v = data(end * KV, 25);
            assert_eq!(
                gqa_wide(&q, &k, &v, end - 8, &mut expected, &mut scores),
                Some(8)
            );
            for visible in (1..8).rev() {
                let poison = (end - 8 + visible) * KV;
                k[poison..].fill(f32::NAN);
                v[poison..].fill(f32::NAN);
                assert_eq!(gqa_online(&q, &k, &v, end - 8, &mut actual), Some(8));
                for (a, b) in actual[..Q * visible].iter().zip(&expected) {
                    assert!((a - b).abs() < 2e-5);
                }
                assert!(actual[Q * visible..].iter().all(|x| x.is_nan()));
            }
        }
    }

    #[test]
    fn later_maxima_rescale_running_sum_and_denominator() {
        if !std::arch::is_x86_feature_detected!("avx512f") {
            return;
        }
        let q = vec![1.; 8 * Q];
        let mut k = vec![-100.; 136 * KV];
        let mut v = vec![100.; 136 * KV];
        k[64 * KV..128 * KV].fill(1.);
        k[128 * KV..].fill(1.125);
        v[64 * KV..128 * KV].fill(-1.);
        v[128 * KV..].fill(1.);
        let mut out = vec![0.; q.len()];
        assert_eq!(gqa_online(&q, &k, &v, 128, &mut out), Some(8));
        for (i, row) in out.as_chunks::<Q>().0.iter().enumerate() {
            let n = (i + 1) as f32;
            let prev = 64. * (-0.125 * (DIM as f32).sqrt()).exp();
            let expected = (n - prev) / (n + prev);
            assert!(row.iter().all(|&x| (x - expected).abs() < 2e-6));
        }
    }

    #[test]
    #[ignore = "five alternating online and ordered AVX-512 pairs"]
    fn online_gqa_probe() {
        assert!(std::arch::is_x86_feature_detected!("avx512f"));
        let q = data(128 * Q, 134);
        let k = data(2048 * KV, 36);
        let v = data(2048 * KV, 47);
        let mut output = vec![0.; q.len()];
        let mut reference = output.clone();
        let mut scores = vec![0.; 2048 * 16];
        for end in [128, 256, 512, 1024, 2048] {
            let mut ms = [[0.; 5]; 2];
            let mut err = 0f32;
            for r in 0..=5 {
                for i in [r % 2, 1 - r % 2] {
                    let t = std::time::Instant::now();
                    let n = if i == 0 {
                        gqa_wide(&q, &k, &v, end - 128, &mut reference, &mut scores)
                    } else {
                        gqa_online(&q, &k, &v, end - 128, &mut output)
                    };
                    let elapsed = t.elapsed().as_secs_f64() * 1000.;
                    assert_eq!(n, Some(128));
                    if r != 0 {
                        ms[i][r - 1] = elapsed;
                    }
                }
                for (a, b) in output.iter().zip(&reference) {
                    let e = (a - b).abs();
                    assert!(e < 2e-5);
                    err = err.max(e);
                }
            }
            for v in &mut ms {
                v.sort_by(f64::total_cmp);
            }
            eprintln!(
                "end={end} ordered={:.3} online={:.3} ms max_err={err:e}",
                ms[0][2], ms[1][2]
            );
        }
    }
}
