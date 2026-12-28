//! A tied vocabulary table in [vocab / 128, hidden, 128] order.
//! Expand exactly, then accumulate in increasing hidden-channel order.
use super::SimdIsa;
use quantinfer_core::TIED_PANEL;

type Run = unsafe fn(&[f32], &[u16], &mut [f32]);
#[derive(Clone, Copy, Debug)]
pub struct TiedHead(Run);

impl TiedHead {
    pub fn for_isa(isa: SimdIsa) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        match isa {
            SimdIsa::Avx2 if std::arch::is_x86_feature_detected!("avx2") => {
                return Some(Self(x86::run256))
            }
            SimdIsa::Avx512 if std::arch::is_x86_feature_detected!("avx512f") => {
                return Some(Self(x86::run512))
            }
            _ => {}
        }
        let _ = isa;
        None
    }

    pub fn apply(&self, x: &[f32], panels: &[u16], y: &mut [f32]) {
        assert!(!x.is_empty() && !y.is_empty() && y.len().is_multiple_of(TIED_PANEL));
        assert_eq!(x.len().checked_mul(y.len()), Some(panels.len()));
        // SAFETY: feature-checked constructor, complete panels, exclusive output.
        unsafe { (self.0)(x, panels, y) }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::TIED_PANEL;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512f")]
    pub(super) fn stream512(x: &[f32], panels: &[u16], y: &mut [f32]) {
        for (dst, panel) in y
            .as_chunks_mut::<TIED_PANEL>()
            .0
            .iter_mut()
            .zip(panels.chunks_exact(x.len() * TIED_PANEL))
        {
            let mut sum = [_mm512_setzero_ps(); TIED_PANEL / 16];
            let weights = panel.as_chunks::<TIED_PANEL>().0;
            for (k, (&a, row)) in x.iter().zip(weights).enumerate() {
                if let Some(next) = weights.get(k + PREFETCH_ROWS) {
                    // Stream all four cache lines in the same panel. The
                    // last 32 channels never look into another worker's slice.
                    for line in next.as_chunks::<32>().0 {
                        _mm_prefetch::<_MM_HINT_T0>(line.as_ptr().cast());
                    }
                }
                let a = _mm512_set1_ps(a);
                // Each dword contains two BF16 values. Place their bits
                // directly in the upper halves of two F32 lanes.
                for (i, pair) in sum.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    // SAFETY: each complete 128-column row holds four vectors
                    // of 32 adjacent BF16 values.
                    let packed = unsafe { _mm512_loadu_si512(row.as_ptr().add(32 * i).cast()) };
                    let even = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(packed));
                    let odd =
                        _mm512_castsi512_ps(_mm512_and_si512(packed, _mm512_set1_epi32(-65536)));
                    pair[0] = _mm512_add_ps(pair[0], _mm512_mul_ps(a, even));
                    pair[1] = _mm512_add_ps(pair[1], _mm512_mul_ps(a, odd));
                }
            }
            // Each reduction kept the original K order. Interleave adjacent
            // vocabulary columns only once, after the complete dot products.
            let first = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
            let last = _mm512_add_epi32(first, _mm512_set1_epi32(8));
            for (d, &[even, odd]) in dst
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .zip(sum.as_chunks::<2>().0)
            {
                // SAFETY: the two stores fill one 32-column output group.
                unsafe {
                    _mm512_storeu_ps(d.as_mut_ptr(), _mm512_permutex2var_ps(even, first, odd));
                    _mm512_storeu_ps(
                        d.as_mut_ptr().add(16),
                        _mm512_permutex2var_ps(even, last, odd),
                    );
                }
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) fn run512(x: &[f32], panels: &[u16], y: &mut [f32]) {
        // Select per worker, after splitting the vocabulary. Keep the
        // consecutive-column kernel for smaller projections.
        if panels.len() >= 32 * 1024 * 1024 {
            return stream512(x, panels, y);
        }
        for (dst, panel) in y
            .as_chunks_mut::<TIED_PANEL>()
            .0
            .iter_mut()
            .zip(panels.chunks_exact(x.len() * TIED_PANEL))
        {
            let mut sum = [_mm512_setzero_ps(); TIED_PANEL / 16];
            for (&a, row) in x.iter().zip(panel.as_chunks::<TIED_PANEL>().0) {
                let a = _mm512_set1_ps(a);
                for (i, s) in sum.iter_mut().enumerate() {
                    // SAFETY: 16 BF16 elements within this complete 128-column row.
                    let v = unsafe { _mm256_loadu_si256(row.as_ptr().add(16 * i).cast()) };
                    let b = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(v)));
                    *s = _mm512_add_ps(*s, _mm512_mul_ps(a, b));
                }
            }
            for (d, v) in dst.as_chunks_mut::<16>().0.iter_mut().zip(sum) {
                // SAFETY: destination is one complete 16-lane vector.
                unsafe { _mm512_storeu_ps(d.as_mut_ptr(), v) };
            }
        }
    }

    // Look ahead one 8 KiB block. AVX2 visits each half separately.
    pub(super) const PREFETCH_ROWS: usize = 32;

    #[target_feature(enable = "avx2")]
    pub(super) fn run256(x: &[f32], panels: &[u16], y: &mut [f32]) {
        // Streaming heads read two cache lines per half-row. Avoid
        // software prefetches on small worker slices or shallow panels.
        if panels.len() >= 32 * 1024 * 1024 && x.len() >= 128 {
            stream256::<PREFETCH_ROWS>(x, panels, y);
        } else {
            stream256::<0>(x, panels, y);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn stream256<const AHEAD: usize>(x: &[f32], panels: &[u16], y: &mut [f32]) {
        for (dst, panel) in y
            .as_chunks_mut::<TIED_PANEL>()
            .0
            .iter_mut()
            .zip(panels.chunks_exact(x.len() * TIED_PANEL))
        {
            // Keep both 64-column halves of a 32-channel block in L1.
            // Store and resume partial sums without changing the K order.
            const BLOCK: usize = 32;
            dst.fill(0.);
            let weights = panel.as_chunks::<TIED_PANEL>().0;
            for (block, (xs, rows)) in x.chunks(BLOCK).zip(weights.chunks(BLOCK)).enumerate() {
                for (half, dst) in dst.as_chunks_mut::<64>().0.iter_mut().enumerate() {
                    let mut sum = [_mm256_setzero_ps(); 8];
                    for (s, old) in sum.iter_mut().zip(dst.as_chunks::<8>().0) {
                        // SAFETY: old holds exactly one initialized vector.
                        *s = unsafe { _mm256_loadu_ps(old.as_ptr()) };
                    }
                    for (k, (&a, row)) in xs.iter().zip(rows).enumerate() {
                        if AHEAD != 0 {
                            if let Some(next) = weights.get(block * BLOCK + k + AHEAD) {
                                // SAFETY: the selected future row is inside this panel.
                                // Each half contains two complete 32-word spans.
                                unsafe {
                                    let ptr = next.as_ptr().add(half * 64);
                                    _mm_prefetch::<_MM_HINT_T0>(ptr.cast());
                                    _mm_prefetch::<_MM_HINT_T0>(ptr.add(32).cast());
                                }
                            }
                        }
                        let a = _mm256_set1_ps(a);
                        for (i, s) in sum.iter_mut().enumerate() {
                            // SAFETY: each half has exactly eight 8-lane vectors.
                            let v = unsafe {
                                _mm_loadu_si128(row.as_ptr().add(64 * half + 8 * i).cast())
                            };
                            let b = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(
                                _mm256_cvtepu16_epi32(v),
                            ));
                            *s = _mm256_add_ps(*s, _mm256_mul_ps(a, b));
                        }
                    }
                    for (d, v) in dst.as_chunks_mut::<8>().0.iter_mut().zip(sum) {
                        // SAFETY: destination is one complete 8-lane vector.
                        unsafe { _mm256_storeu_ps(d.as_mut_ptr(), v) };
                    }
                }
            }
        }
    }
}
#[test]
fn tied_head_resumes_ordered_sums_on_block_edges_and_multiple_panels() {
    for isa in [SimdIsa::Avx2, SimdIsa::Avx512] {
        let Some(kernel) = TiedHead::for_isa(isa) else {
            continue;
        };
        check_head(kernel, isa);
        #[cfg(target_arch = "x86_64")]
        // The constructor verified the ISA. Exercise large-worker kernels
        // on small allocations, including a partial final prefetch block.
        match isa {
            SimdIsa::Avx512 => check_head(TiedHead(x86::stream512), isa),
            SimdIsa::Avx2 => check_head(TiedHead(x86::stream256::<{ x86::PREFETCH_ROWS }>), isa),
            _ => unreachable!(),
        }
    }
}

#[cfg(test)]
fn check_head(kernel: TiedHead, isa: SimdIsa) {
    for k in [1, 31, 32, 33, 63, 64, 65, 97, 127, 128, 129, 1024] {
        let x: Vec<_> = (0..k)
            .map(|i| ((i * 47 % 109) as f32 - 54.) / 51.)
            .collect();
        let n = 3 * TIED_PANEL;
        let packed: Vec<_> = (0..=n * k)
            .map(|i| {
                let v = ((i * 113 % 151) as f32 - 72.) / 121.;
                (v.to_bits() >> 16) as u16
            })
            .collect();
        // A one-element offset exercises unaligned panel reads.
        let packed = &packed[1..];
        let mut out = vec![f32::NAN; n];
        kernel.apply(&x, packed, &mut out);
        for (index, value) in out.into_iter().enumerate() {
            let mut expected = 0.;
            let base = index / TIED_PANEL * k * TIED_PANEL + index % TIED_PANEL;
            for (d, &v) in x.iter().enumerate() {
                let bits = packed[base + d * TIED_PANEL];
                expected += v * f32::from_bits(u32::from(bits) << 16);
            }
            assert_eq!(
                value.to_bits(),
                expected.to_bits(),
                "{isa:?} k={k} output={index}"
            );
        }
    }
}
