//! Paired BF16 products and F32 accumulators. Convert each activation
//! block once, keeping resident BF16 weights in their original order.
use std::arch::x86_64::*;

const BLOCK: usize = 64;
const PAIRS: usize = BLOCK / 2;
const LO: [i16; 32] = indices(0);
const HI: [i16; 32] = indices(16);

const fn indices(base: i16) -> [i16; 32] {
    let mut dst = [0; 32];
    let mut i = 0;
    while i < 16 {
        dst[2 * i] = base + i as i16;
        dst[2 * i + 1] = base + 32 + i as i16;
        i += 1;
    }
    dst
}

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
fn tile<const M: usize>(x: &[f32], w: &[u16], y: &mut [f32], k: usize, n: usize) {
    // SAFETY: both index tables cover exactly one ZMM register.
    let (lo, hi) = unsafe {
        (
            _mm512_loadu_si512(LO.as_ptr().cast()),
            _mm512_loadu_si512(HI.as_ptr().cast()),
        )
    };
    let mut packed = [[0i32; PAIRS]; M];
    for base in (0..k).step_by(BLOCK) {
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
                // SAFETY: every loaded weight row has a full 32-column
                // block. An odd final K row pairs with an explicit zero.
                let weights = unsafe {
                    let a = _mm512_loadu_si512(w[r * n + col..].as_ptr().cast());
                    let b = if r + 1 < k {
                        _mm512_loadu_si512(w[(r + 1) * n + col..].as_ptr().cast())
                    } else {
                        _mm512_setzero_si512()
                    };
                    [lo, hi].map(|idx| {
                        std::mem::transmute::<__m512i, __m512bh>(_mm512_permutex2var_epi16(
                            a, idx, b,
                        ))
                    })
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
                // SAFETY: the checked output stride is a multiple of 32.
                unsafe {
                    _mm512_storeu_ps(row[col..].as_mut_ptr(), acc[0]);
                    _mm512_storeu_ps(row[col + 16..].as_mut_ptr(), acc[1]);
                }
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
pub(super) fn run(x: &[f32], w: &[u16], y: &mut [f32], k: usize, n: usize) {
    for (left, out) in x.chunks(k * 8).zip(y.chunks_mut(n * 8)) {
        match left.len() / k {
            1 => tile::<1>(left, w, out, k, n),
            2 => tile::<2>(left, w, out, k, n),
            3 => tile::<3>(left, w, out, k, n),
            4 => tile::<4>(left, w, out, k, n),
            5 => tile::<5>(left, w, out, k, n),
            6 => tile::<6>(left, w, out, k, n),
            7 => tile::<7>(left, w, out, k, n),
            8 => tile::<8>(left, w, out, k, n),
            _ => unreachable!("a register tile has one to eight rows"),
        }
    }
}
