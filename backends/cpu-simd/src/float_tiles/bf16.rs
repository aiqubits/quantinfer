//! Paired BF16 products and F32 accumulators. Convert each activation
//! block once, keeping resident BF16 weights in their original order.
use std::arch::x86_64::*;

const BLOCK: usize = 64;
const PAIRS: usize = BLOCK / 2;
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
fn pack(row: &[f32], dst: &mut [i32; PAIRS]) {
    for (chunk, group) in row.chunks(32).zip(dst.as_chunks_mut::<16>().0) {
        let mut pad = [0.; 32];
        let src = if chunk.len() == 32 {
            chunk
        } else {
            pad[..chunk.len()].copy_from_slice(chunk);
            &pad
        };
        // SAFETY: src has 32 elements. A BF16 pair occupies one i32.
        unsafe {
            let lo = _mm512_loadu_ps(src.as_ptr());
            let hi = _mm512_loadu_ps(src.as_ptr().add(16));
            let pair = _mm512_cvtne2ps_pbh(hi, lo);
            *group = std::mem::transmute::<__m512bh, [i32; 16]>(pair);
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
fn tile<const M: usize>(x: &[f32], w: &[u16], y: &mut [f32], k: usize, n: usize, base: usize) {
    let mut packed = [[0i32; PAIRS]; M];
    let depth = (k - base).min(BLOCK);
    for (src, dst) in x.chunks_exact(k).zip(&mut packed) {
        pack(&src[base..base + depth], dst);
    }
    for col in (0..n).step_by(32) {
        let mut sums = [[_mm512_setzero_ps(); 2]; M];
        if base != 0 {
            for (row, acc) in y.chunks_exact(n).zip(&mut sums) {
                // SAFETY: 32 columns are available in every row.
                unsafe {
                    acc[0] = _mm512_loadu_ps(row[col..].as_ptr());
                    acc[1] = _mm512_loadu_ps(row[col + 16..].as_ptr());
                }
            }
        }
        for pair in 0..depth.div_ceil(2) {
            let r = base + pair * 2;
            // SAFETY: apply checked k*n weights and 32-column alignment.
            // r < base + depth <= k. A full even block always has a
            // second row, and an odd final K row pairs with zero.
            let weights = unsafe {
                let p = w.as_ptr().add(r * n + col);
                let a = _mm512_loadu_si512(p.cast());
                let b = if depth == BLOCK || r + 1 < k {
                    _mm512_loadu_si512(p.add(n).cast())
                } else {
                    _mm512_setzero_si512()
                };
                // Interleave adjacent K rows within each 128-bit lane.
                // Keep the resulting column order across depth blocks.
                [_mm512_unpacklo_epi16(a, b), _mm512_unpackhi_epi16(a, b)]
                    .map(|v| std::mem::transmute::<__m512i, __m512bh>(v))
            };
            for (row, acc) in packed.iter().zip(&mut sums) {
                // SAFETY: broadcast the two adjacent BF16 bit patterns together.
                let x = unsafe {
                    std::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(row[pair]))
                };
                for i in 0..2 {
                    acc[i] = _mm512_dpbf16_ps(acc[i], x, weights[i]);
                }
            }
        }
        for (row, acc) in y.chunks_exact_mut(n).zip(sums) {
            // Only the final store returns to ordinary column order.
            // Each lane holds four low or four high paired products.
            let acc = if base + depth == k {
                let low = _mm512_setr_epi32(0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23);
                let high = _mm512_add_epi32(low, _mm512_set1_epi32(8));
                [low, high].map(|idx| _mm512_permutex2var_ps(acc[0], idx, acc[1]))
            } else {
                acc
            };
            // SAFETY: the checked output stride is a multiple of 32.
            unsafe {
                _mm512_storeu_ps(row[col..].as_mut_ptr(), acc[0]);
                _mm512_storeu_ps(row[col + 16..].as_mut_ptr(), acc[1]);
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
pub(super) fn run(x: &[f32], w: &[u16], y: &mut [f32], k: usize, n: usize) {
    // Reuse the same 64 weight rows over the full projection job
    // before moving on to the next slice of the inner dimension.
    for base in (0..k).step_by(BLOCK) {
        for (left, out) in x.chunks(k * 8).zip(y.chunks_mut(n * 8)) {
            match left.len() / k {
                1 => tile::<1>(left, w, out, k, n, base),
                2 => tile::<2>(left, w, out, k, n, base),
                3 => tile::<3>(left, w, out, k, n, base),
                4 => tile::<4>(left, w, out, k, n, base),
                5 => tile::<5>(left, w, out, k, n, base),
                6 => tile::<6>(left, w, out, k, n, base),
                7 => tile::<7>(left, w, out, k, n, base),
                8 => tile::<8>(left, w, out, k, n, base),
                _ => unreachable!("a register tile has one to eight rows"),
            }
        }
    }
}
