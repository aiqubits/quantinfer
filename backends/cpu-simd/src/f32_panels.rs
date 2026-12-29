//! F32 projections laid out as [output / 16, depth, 16] at model load.
//! Both kernels stream 32 KiB slices in order, 512×16 or 256×32.

use crate::SimdIsa;

#[cfg(target_arch = "x86_64")]
pub(crate) mod wide;

type Run = unsafe fn(&[f32], &[[f32; 16]], &mut [f32], usize, usize, bool);

#[derive(Clone, Copy)]
pub struct F32PanelKernel(Run);

impl F32PanelKernel {
    pub fn for_isa(isa: SimdIsa) -> Option<Self> {
        Self::for_workers(isa, 2)
    }

    /// AVX2 prefetches four decode streams on the single-worker path.
    pub fn for_workers(isa: SimdIsa, workers: usize) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if isa == SimdIsa::Avx512
            && (1..=2).contains(&workers)
            && std::arch::is_x86_feature_detected!("avx512f")
        {
            return Some(Self(wide::apply));
        }
        #[cfg(target_arch = "x86_64")]
        if isa == SimdIsa::Avx2
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return match workers {
                1 => Some(Self(x86::apply::<true>)),
                2 => Some(Self(x86::apply::<false>)),
                _ => None,
            };
        }
        let _ = (isa, workers);
        None
    }

    /// Use ordered products for decode and short prompt tails. The caller
    /// selects fusion for the whole projection, not separately per worker.
    pub fn apply(self, x: &[f32], w: &[[f32; 16]], y: &mut [f32], k: usize, n: usize, fused: bool) {
        assert!(k > 0 && k.is_multiple_of(512) && n > 0 && n.is_multiple_of(64));
        assert!(x.len().is_multiple_of(k));
        assert_eq!((x.len() / k).checked_mul(n), Some(y.len()));
        assert_eq!(k.checked_mul(n / 16), Some(w.len()));
        // SAFETY: the constructor checked the required instruction set. All three buffers
        // cover complete rows, 512-deep slices and groups of four panels.
        unsafe { (self.0)(x, w, y, k, n, fused) }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86 {
    use std::arch::x86_64::*;

    const DEPTH: usize = 512;

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn apply<const PREFETCH: bool>(
        x: &[f32],
        w: &[[f32; 16]],
        y: &mut [f32],
        k: usize,
        n: usize,
        fused: bool,
    ) {
        if !fused && x.len() / k < 8 {
            for (input, out) in x.chunks_exact(k).zip(y.chunks_exact_mut(n)) {
                for (dst, panels) in out
                    .as_chunks_mut::<64>()
                    .0
                    .iter_mut()
                    .zip(w.chunks_exact(4 * k))
                {
                    let mut sums = [[_mm256_setzero_ps(); 2]; 4];
                    for (d, value) in input.iter().enumerate() {
                        let factor = _mm256_set1_ps(*value);
                        for (j, pair) in sums.iter_mut().enumerate() {
                            // Four independent 64-byte streams. Limit lookahead to
                            // the current panel, including the final depth slice.
                            if PREFETCH && d + 24 < k {
                                let next = &panels[j * k + d + 24];
                                _mm_prefetch::<_MM_HINT_T0>(next.as_ptr().cast());
                            }
                            for (i, sum) in pair.iter_mut().enumerate() {
                                // SAFETY: j < 4, d < k and both halves of each
                                // 16-float row hold a complete unaligned vector.
                                let v = unsafe {
                                    let row = panels.get_unchecked(j * k + d);
                                    _mm256_loadu_ps(row.as_ptr().add(i * 8))
                                };
                                *sum = _mm256_add_ps(*sum, _mm256_mul_ps(factor, v));
                            }
                        }
                    }
                    for (s, p) in sums.as_flattened().iter().zip(dst.as_chunks_mut::<8>().0) {
                        // SAFETY: the chunk has eight exclusive elements.
                        unsafe { _mm256_storeu_ps(p.as_mut_ptr(), *s) }
                    }
                }
            }
            return;
        }

        if fused {
            batch::<true>(x, w, y, k, n);
        } else {
            batch::<false>(x, w, y, k, n);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    fn batch<const FUSED: bool>(x: &[f32], w: &[[f32; 16]], y: &mut [f32], k: usize, n: usize) {
        for (index, stripe) in w.chunks_exact(k).enumerate() {
            let col = index * 16;
            for (i, panel) in stripe.as_chunks::<DEPTH>().0.iter().enumerate() {
                let base = i * DEPTH;
                update::<FUSED, DEPTH>(x, y, panel, k, n, col, base);
            }
        }
    }

    /// Accumulate one decoded stripe across the worker's input rows.
    /// Only the first depth slice initializes the output accumulators.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub(crate) fn update<const FUSED: bool, const D: usize>(
        x: &[f32],
        y: &mut [f32],
        panel: &[[f32; 16]; D],
        k: usize,
        n: usize,
        col: usize,
        base: usize,
    ) {
        assert!(k > 0 && n > 0 && x.len().is_multiple_of(k));
        let m = x.len() / k;
        assert_eq!(m.checked_mul(n), Some(y.len()));
        assert!(col <= n && n - col >= 16 && base <= k && k - base >= D);
        let full = m / 6 * 6;
        for r in (0..full).step_by(6) {
            tile::<6, FUSED, D>(&x[r * k..], &mut y[r * n..], panel, k, n, col, base);
        }
        let x = &x[full * k..];
        let y = &mut y[full * n..];
        match m - full {
            0 => (),
            1 => tile::<1, FUSED, D>(x, y, panel, k, n, col, base),
            2 => tile::<2, FUSED, D>(x, y, panel, k, n, col, base),
            3 => tile::<3, FUSED, D>(x, y, panel, k, n, col, base),
            4 => tile::<4, FUSED, D>(x, y, panel, k, n, col, base),
            5 => tile::<5, FUSED, D>(x, y, panel, k, n, col, base),
            _ => unreachable!(),
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn tile<const M: usize, const FUSED: bool, const D: usize>(
        x: &[f32],
        y: &mut [f32],
        panel: &[[f32; 16]; D],
        k: usize,
        n: usize,
        col: usize,
        base: usize,
    ) {
        let mut sums = [[_mm256_setzero_ps(); 2]; M];
        // SAFETY: update passes at least M rows, col + 16 <= n and
        // base + D <= k. Both weight loads cover half of one row.
        unsafe {
            if base != 0 {
                for (r, pair) in sums.iter_mut().enumerate() {
                    let p = y.as_ptr().add(r * n + col);
                    pair[0] = _mm256_loadu_ps(p);
                    pair[1] = _mm256_loadu_ps(p.add(8));
                }
            }
            for (i, row) in panel.iter().enumerate() {
                let a = _mm256_loadu_ps(row.as_ptr());
                let b = _mm256_loadu_ps(row.as_ptr().add(8));
                for (r, pair) in sums.iter_mut().enumerate() {
                    let v = _mm256_set1_ps(*x.get_unchecked(r * k + base + i));
                    if FUSED {
                        pair[0] = _mm256_fmadd_ps(v, a, pair[0]);
                        pair[1] = _mm256_fmadd_ps(v, b, pair[1]);
                    } else {
                        pair[0] = _mm256_add_ps(pair[0], _mm256_mul_ps(v, a));
                        pair[1] = _mm256_add_ps(pair[1], _mm256_mul_ps(v, b));
                    }
                }
            }
            for (r, pair) in sums.into_iter().enumerate() {
                let p = y.as_mut_ptr().add(r * n + col);
                _mm256_storeu_ps(p, pair[0]);
                _mm256_storeu_ps(p.add(8), pair[1]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_and_fused_panels_match_every_tail_and_resume_depth_in_order() {
        assert!(F32PanelKernel::for_isa(SimdIsa::Neon).is_none());
        for isa in [SimdIsa::Avx2, SimdIsa::Avx512] {
            check_isa(isa);
        }
    }

    fn check_isa(isa: SimdIsa) {
        for workers in [0, 3, usize::MAX] {
            assert!(F32PanelKernel::for_workers(isa, workers).is_none());
        }
        let Some(kernel) = F32PanelKernel::for_isa(isa) else {
            return;
        };
        let (k, n) = (1024, 128);
        let x: Vec<f32> = (0..26 * k)
            .map(|i| ((i * 31 % 227) as f32 - 108.) / 71.)
            .collect();
        let w: Vec<[f32; 16]> = (0..n / 16 * k)
            .map(|i| std::array::from_fn(|j| ((i * 149 + j * 29) % 821) as f32 / 211. - 2.))
            .collect();
        for fused in [false, true] {
            let mut expected = vec![0f32; 26 * n];
            for (src, out) in x.chunks_exact(k).zip(expected.chunks_exact_mut(n)) {
                for (panel, dst) in w.chunks_exact(k).zip(out.as_chunks_mut::<16>().0) {
                    for (&v, row) in src.iter().zip(panel) {
                        for (a, &b) in dst.iter_mut().zip(row) {
                            *a = if fused { v.mul_add(b, *a) } else { *a + v * b };
                        }
                    }
                }
            }
            for (workers, kernel) in [
                (1, F32PanelKernel::for_workers(isa, 1).unwrap()),
                (2, kernel),
            ] {
                for m in 1..=26 {
                    let mut guarded = vec![f32::NAN; m * n + 2];
                    let out = &mut guarded[1..=m * n];
                    kernel.apply(&x[..m * k], &w, out, k, n, fused);
                    assert!(
                        out.iter()
                            .zip(&expected)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "m={m} fused={fused} workers={workers}"
                    );
                    assert!(guarded[0].is_nan() && guarded[m * n + 1].is_nan());
                }
            }
        }
        // Worker halves may contain exactly four 16-column streams.
        for m in [1, 7] {
            let mut full = vec![f32::NAN; m * n];
            kernel.apply(&x[..m * k], &w, &mut full, k, n, false);
            let mut half = vec![f32::NAN; m * n / 2];
            kernel.apply(&x[..m * k], &w[..w.len() / 2], &mut half, k, n / 2, false);
            for (a, b) in full.chunks_exact(n).zip(half.chunks_exact(n / 2)) {
                assert!(a.iter().zip(b).all(|(v, w)| v.to_bits() == w.to_bits()));
            }
        }
        for (rows, k, n, panels, len) in [
            (1, 511, 128, 4088, 128),
            (1, 512, 48, 1536, 48),
            (1, 512, 64, 2047, 64),
            (1, 512, 64, 2048, 63),
        ] {
            assert!(std::panic::catch_unwind(|| kernel.apply(
                &x[..rows * k],
                &w[..panels],
                &mut vec![0.; len],
                k,
                n,
                true
            ))
            .is_err());
        }
    }
}
