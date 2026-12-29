//! F32 accumulation using the two BF16 words in each 32-bit lane.
//! Unlike the native BF16 dot kernel, activations remain full precision.
use std::arch::x86_64::*;

const DEPTH: usize = 64;

#[target_feature(enable = "avx512f")]
pub(super) fn blocked<const FUSED: bool>(x: &[f32], w: &[u16], y: &mut [f32], k: usize, n: usize) {
    // Use the separate multiply and add kernel only on the measured
    // projection sizes. Wider jobs benefit only from the FMA variant.
    let eligible = if FUSED {
        k >= DEPTH && n.is_multiple_of(64)
    } else {
        n == 1024 && matches!(k, 1024 | 2048 | 3072)
    };
    if !eligible || x.len() / k != 32 {
        return if FUSED {
            super::x86::fma_bf16_512::<true>(x, w, y, k, n)
        } else {
            super::x86::bf16_512::<true>(x, w, y, k, n)
        };
    }
    // Four six-row groups keep 24 accumulators and four weight
    // vectors live. Finish with eight rows and two vectors.
    for base in (0..k).step_by(DEPTH) {
        let depth = base..(base + DEPTH).min(k);
        tile::<6, 4, FUSED>(&x[..24 * k], w, &mut y[..24 * n], k, n, depth.clone());
        tile::<8, 2, FUSED>(&x[24 * k..], w, &mut y[24 * n..], k, n, depth);
    }
}

#[target_feature(enable = "avx512f")]
fn tile<const M: usize, const W: usize, const FUSED: bool>(
    x: &[f32],
    w: &[u16],
    y: &mut [f32],
    k: usize,
    n: usize,
    depth: std::ops::Range<usize>,
) {
    let lo = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    let hi = _mm512_add_epi32(lo, _mm512_set1_epi32(8));
    for (input, dst) in x.chunks_exact(M * k).zip(y.chunks_exact_mut(M * n)) {
        for col in (0..n).step_by(W * 16) {
            let mut sums = [[_mm512_setzero_ps(); W]; M];
            if depth.start != 0 {
                for (r, row) in sums.iter_mut().enumerate() {
                    for (i, sum) in row.iter_mut().enumerate() {
                        // SAFETY: the previous depth block wrote all W vectors
                        // for each of the M complete rows, still in lane order.
                        *sum = unsafe { _mm512_loadu_ps(dst.as_ptr().add(r * n + col + 16 * i)) };
                    }
                }
            }
            for d in depth.clone() {
                let mut weights = [_mm512_setzero_ps(); W];
                for (i, pair) in weights.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    // SAFETY: FloatTile::apply checked k rows of n elements.
                    // Each 32-column pair fits within the current column group.
                    let bits =
                        unsafe { _mm512_loadu_si512(w.as_ptr().add(d * n + col + 32 * i).cast()) };
                    pair[0] = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(bits));
                    pair[1] =
                        _mm512_castsi512_ps(_mm512_and_si512(bits, _mm512_set1_epi32(-65536)));
                }
                for (r, row) in sums.iter_mut().enumerate() {
                    // SAFETY: d < k and input contains M complete rows.
                    let v = _mm512_set1_ps(unsafe { *input.get_unchecked(r * k + d) });
                    for (sum, weight) in row.iter_mut().zip(weights) {
                        *sum = if FUSED {
                            _mm512_fmadd_ps(v, weight, *sum)
                        } else {
                            _mm512_add_ps(*sum, _mm512_mul_ps(v, weight))
                        };
                    }
                }
            }
            for (r, row) in sums.iter().enumerate() {
                for (i, &[even, odd]) in row.as_chunks::<2>().0.iter().enumerate() {
                    // Undo the even/odd split just once per output, after the
                    // last depth block, even when it is shorter than DEPTH.
                    let (a, b) = if depth.end == k {
                        (
                            _mm512_permutex2var_ps(even, lo, odd),
                            _mm512_permutex2var_ps(even, hi, odd),
                        )
                    } else {
                        (even, odd)
                    };
                    // SAFETY: n is a multiple of 16 * W and r < M.
                    unsafe {
                        let p = dst.as_mut_ptr().add(r * n + col + 32 * i);
                        _mm512_storeu_ps(p, a);
                        _mm512_storeu_ps(p.add(16), b);
                    }
                }
            }
        }
    }
}
