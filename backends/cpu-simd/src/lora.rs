//! Small-rank adapter projection without a full M x N delta. Preserve the
//! ordered F32 sums, applying scale only after the rank reduction.
use crate::SimdIsa;

type Run = unsafe fn(&[f32], &[f32], &[f32], f32, &mut [f32]);

pub struct LoraTile<'a> {
    down: &'a [f32],
    up: &'a [f32],
    width: usize,
    columns: usize,
    scale: f32,
    run: Run,
}

impl<'a> LoraTile<'a> {
    pub fn new(
        isa: SimdIsa,
        rank: usize,
        down: &'a [f32],
        up: &'a [f32],
        scale: f32,
    ) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if matches!(isa, SimdIsa::Avx2 | SimdIsa::Avx512)
            && std::arch::is_x86_feature_detected!("avx2")
        {
            let run: Run = match rank {
                1 => apply::<1>,
                4 => apply::<4>,
                8 => apply::<8>,
                16 => apply::<16>,
                32 => apply::<32>,
                64 => apply::<64>,
                _ => return None,
            };
            if down.is_empty()
                || up.is_empty()
                || !down.len().is_multiple_of(rank)
                || !up.len().is_multiple_of(rank * 32)
                || !scale.is_finite()
            {
                return None;
            }
            return Some(Self {
                down,
                up,
                width: down.len() / rank,
                columns: up.len() / rank,
                scale,
                run,
            });
        }
        let _ = (isa, rank, down, up, scale);
        None
    }

    pub fn apply(&self, input: &[f32], output: &mut [f32]) {
        assert!(input.len().is_multiple_of(self.width));
        assert_eq!(
            (input.len() / self.width).checked_mul(self.columns),
            Some(output.len())
        );
        // SAFETY: AVX2 is detected by new. All dimensions are checked before
        // dispatch, and every output block contains exactly 32 columns.
        unsafe { (self.run)(input, self.down, self.up, self.scale, output) }
    }
}

// Fixed-size arrays let LLVM vectorize across independent channels without
// changing the reduction order. Hold only one rank vector and one output tile.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn apply<const R: usize>(input: &[f32], down: &[f32], up: &[f32], scale: f32, output: &mut [f32]) {
    let d = down.as_chunks::<R>().0;
    let u = up.as_chunks::<32>().0;
    let stride = u.len() / R;
    for (row, out) in input
        .chunks_exact(d.len())
        .zip(output.as_chunks_mut::<32>().0.chunks_exact_mut(stride))
    {
        let mut low = [0.; R];
        for (&x, w) in row.iter().zip(d) {
            for (sum, &v) in low.iter_mut().zip(w) {
                *sum += x * v;
            }
        }
        for (index, tile) in out.iter_mut().enumerate() {
            let mut delta = [0.; 32];
            for (r, &x) in low.iter().enumerate() {
                let w = &u[r * stride + index];
                for (sum, &v) in delta.iter_mut().zip(w) {
                    *sum += x * v;
                }
            }
            for (dst, &sum) in tile.iter_mut().zip(&delta) {
                *dst += scale * sum;
            }
        }
    }
}
