//! Paired BF16 products and F32 accumulators. Convert each activation
//! block once. Share interleaved pairs across adjacent register tiles
//! without changing resident weights or the order of the dot products.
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

type Pair = [__m512bh; 2];

// A 32-column view of up to BLOCK consecutive rows of the projection.
#[derive(Clone, Copy)]
struct Panel<'a> {
    data: &'a [u16],
    n: usize,
    stride: usize,
    col: usize,
    base: usize,
    depth: usize,
    k: usize,
}

impl Panel<'_> {
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
    fn pair(self, pair: usize) -> Pair {
        let row = self.base + 2 * pair;
        debug_assert!(row < self.base + self.depth && self.base + self.depth <= self.k);
        debug_assert!(
            self.col + 32 <= self.n && self.data.len() >= (self.k - 1) * self.stride + self.n
        );
        // SAFETY: each row exposes n columns at its original stride. An odd
        // final depth has a zero partner, as in the activation pack.
        unsafe {
            let p = self.data.as_ptr().add(row * self.stride + self.col);
            let a = _mm512_loadu_si512(p.cast());
            let b = if row + 1 < self.k {
                _mm512_loadu_si512(p.add(self.stride).cast())
            } else {
                _mm512_setzero_si512()
            };
            [_mm512_unpacklo_epi16(a, b), _mm512_unpackhi_epi16(a, b)]
                .map(|v| std::mem::transmute::<__m512i, __m512bh>(v))
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
fn tile<const M: usize, const REUSE: bool, const SAVE: bool>(
    packed: &[[i32; PAIRS]],
    panel: Panel<'_>,
    cache: &mut [Pair; PAIRS],
    y: &mut [f32],
) {
    let Panel {
        col,
        n,
        base,
        depth,
        k,
        ..
    } = panel;
    debug_assert_eq!(M, packed.len());
    let first = base == 0;
    let last = base + depth == k;
    let packed = &packed[..M];
    let mut sums = [[_mm512_setzero_ps(); 2]; M];
    if !first {
        for (row, acc) in y.chunks_exact(n).zip(&mut sums) {
            // SAFETY: 32 columns are available in every row.
            unsafe {
                acc[0] = _mm512_loadu_ps(row[col..].as_ptr());
                acc[1] = _mm512_loadu_ps(row[col + 16..].as_ptr());
            }
        }
    }
    for (pair, slot) in cache.iter_mut().take(depth.div_ceil(2)).enumerate() {
        let weights = if REUSE { *slot } else { panel.pair(pair) };
        if SAVE {
            *slot = weights;
        }
        for (row, acc) in packed.iter().zip(&mut sums) {
            // SAFETY: broadcast the two adjacent BF16 bit patterns together.
            let x =
                unsafe { std::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(row[pair])) };
            for i in 0..2 {
                acc[i] = _mm512_dpbf16_ps(acc[i], x, weights[i]);
            }
        }
    }
    for (row, acc) in y.chunks_exact_mut(n).zip(sums) {
        // Only the final store returns to ordinary column order.
        // Each lane holds four low or four high paired products.
        let acc = if last {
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

#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
pub(super) fn run<const PARTS: usize>(x: &[f32], w: &[u16], y: &mut [f32], k: usize, n: usize) {
    // The caller limits each job to 32 rows. Activation bits and
    // interleaved weights each occupy 4 KiB, independent of k and n.
    // A split job starts at the first column of its half. The right
    // view ends exactly after the last n-column group of the last row.
    debug_assert!(PARTS == 1 || PARTS == 2);
    let m = x.len() / k;
    let mut packed = [[0i32; PAIRS]; 32];
    // SAFETY: zero is a valid BF16 pattern. A reused pair is always
    // written by the first eight rows of the same depth/column block.
    let mut cache =
        [[unsafe { std::mem::transmute::<__m512i, __m512bh>(_mm512_setzero_si512()) }; 2]; PAIRS];
    for base in (0..k).step_by(BLOCK) {
        let depth = (k - base).min(BLOCK);
        for (src, dst) in x.chunks_exact(k).zip(&mut packed) {
            pack(&src[base..base + depth], dst);
        }
        for col in (0..n).step_by(32) {
            let panel = Panel {
                data: w,
                stride: n * PARTS,
                n,
                k,
                base,
                col,
                depth,
            };
            let mut groups = packed[..m].chunks(8).zip(y.chunks_mut(n * 8));
            // Compute the first eight rows directly from the weights,
            // saving each pair for the other groups in this column block.
            if m > 8 {
                let (lhs, out) = groups.next().expect("more than one group");
                tile::<8, false, true>(lhs, panel, &mut cache, out);
            }
            for (lhs, out) in groups {
                macro_rules! apply {
                    ($rows:expr) => {
                        if m > 8 {
                            tile::<$rows, true, false>(lhs, panel, &mut cache, out)
                        } else {
                            tile::<$rows, false, false>(lhs, panel, &mut cache, out)
                        }
                    };
                }
                match lhs.len() {
                    1 => apply!(1),
                    2 => apply!(2),
                    3 => apply!(3),
                    4 => apply!(4),
                    5 => apply!(5),
                    6 => apply!(6),
                    7 => apply!(7),
                    8 => apply!(8),
                    _ => unreachable!("a register tile has one to eight rows"),
                }
            }
        }
    }
}
