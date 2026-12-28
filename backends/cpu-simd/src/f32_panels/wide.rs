//! Pair two 16-output panels per activation broadcast. Thirteen rows fit
//! 26 accumulators in the register file and divide a 26-token prompt evenly.
use std::arch::x86_64::*;

const DEPTH: usize = 256;

#[target_feature(enable = "avx512f")]
pub(super) fn apply(x: &[f32], w: &[[f32; 16]], y: &mut [f32], k: usize, n: usize, fused: bool) {
    if !fused && x.len() / k < 8 {
        if n.is_multiple_of(128) {
            decode::<8>(x, w, y, k, n);
        } else {
            // The two-worker column split can leave 64-column groups.
            decode::<4>(x, w, y, k, n);
        }
    } else if fused {
        batch::<true>(x, w, y, k, n);
    } else {
        batch::<false>(x, w, y, k, n);
    }
}

#[target_feature(enable = "avx512f")]
fn decode<const STREAMS: usize>(x: &[f32], w: &[[f32; 16]], y: &mut [f32], k: usize, n: usize) {
    const AHEAD: usize = 12;
    for (input, out) in x.chunks_exact(k).zip(y.chunks_exact_mut(n)) {
        for (panels, dst) in w
            .chunks_exact(STREAMS * k)
            .zip(out.chunks_exact_mut(16 * STREAMS))
        {
            let mut sums = [_mm512_setzero_ps(); STREAMS];
            for (d, &value) in input.iter().enumerate() {
                let a = _mm512_set1_ps(value);
                for (j, sum) in sums.iter_mut().enumerate() {
                    let index = j * k + d;
                    if d + AHEAD < k {
                        // SAFETY: lookahead stays inside stream j of this complete group.
                        let next = unsafe { panels.get_unchecked(index + AHEAD) };
                        _mm_prefetch::<_MM_HINT_T0>(next.as_ptr().cast());
                    }
                    // SAFETY: j < STREAMS, d < k, and each row is 16 floats.
                    let b = unsafe { _mm512_loadu_ps(panels.get_unchecked(index).as_ptr()) };
                    *sum = _mm512_add_ps(*sum, _mm512_mul_ps(a, b));
                }
            }
            for (row, sum) in dst.as_chunks_mut::<16>().0.iter_mut().zip(sums) {
                // SAFETY: each exclusive destination spans a full vector.
                unsafe { _mm512_storeu_ps(row.as_mut_ptr(), sum) }
            }
        }
    }
}

#[target_feature(enable = "avx512f")]
fn batch<const FUSED: bool>(x: &[f32], w: &[[f32; 16]], y: &mut [f32], k: usize, n: usize) {
    let rows = x.len() / k;
    for (index, stripe) in w.chunks_exact(2 * k).enumerate() {
        let col = index * 32;
        let (left, right) = stripe.split_at(k);
        for (part, panels) in left
            .as_chunks::<DEPTH>()
            .0
            .iter()
            .zip(right.as_chunks::<DEPTH>().0)
            .enumerate()
        {
            let base = part * DEPTH;
            let mut r = 0;
            macro_rules! take {
                ($m:literal) => {{
                    // SAFETY: each call covers at most rows-r complete rows.
                    // The current panel selects two valid output vectors and
                    // a complete 256-element slice of each input row.
                    unsafe {
                        tile::<$m, FUSED>(&x[r * k..], &mut y[r * n..], panels, k, n, col, base)
                    }
                    r += $m;
                }};
            }
            while r + 13 <= rows {
                take!(13);
            }
            // Handle the last 0..12 rows without padded work or stores.
            if rows - r >= 8 {
                take!(8);
            }
            if rows - r >= 4 {
                take!(4);
            }
            if rows - r >= 2 {
                take!(2);
            }
            if rows - r == 1 {
                take!(1);
            }
            debug_assert_eq!(r, rows);
        }
    }
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn tile<const M: usize, const FUSED: bool>(
    x: &[f32],
    y: &mut [f32],
    (left, right): (&[[f32; 16]; DEPTH], &[[f32; 16]; DEPTH]),
    k: usize,
    n: usize,
    col: usize,
    base: usize,
) {
    let mut sums = [[_mm512_setzero_ps(); 2]; M];
    // SAFETY: the caller checked M rows, col+32 <= n, base+DEPTH <= k.
    // Both panels contain exactly DEPTH complete vectors.
    unsafe {
        if base != 0 {
            for (r, pair) in sums.iter_mut().enumerate() {
                let src = y.as_ptr().add(r * n + col);
                *pair = [_mm512_loadu_ps(src), _mm512_loadu_ps(src.add(16))];
            }
        }
        for (d, (lo, hi)) in left.iter().zip(right).enumerate() {
            let lo = _mm512_loadu_ps(lo.as_ptr());
            let hi = _mm512_loadu_ps(hi.as_ptr());
            for (r, pair) in sums.iter_mut().enumerate() {
                let a = _mm512_set1_ps(*x.get_unchecked(r * k + base + d));
                if FUSED {
                    pair[0] = _mm512_fmadd_ps(a, lo, pair[0]);
                    pair[1] = _mm512_fmadd_ps(a, hi, pair[1]);
                } else {
                    pair[0] = _mm512_add_ps(pair[0], _mm512_mul_ps(a, lo));
                    pair[1] = _mm512_add_ps(pair[1], _mm512_mul_ps(a, hi));
                }
            }
        }
        for (r, pair) in sums.into_iter().enumerate() {
            let dst = y.as_mut_ptr().add(r * n + col);
            _mm512_storeu_ps(dst, pair[0]);
            _mm512_storeu_ps(dst.add(16), pair[1]);
        }
    }
}
