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
    pub(super) fn run512(x: &[f32], panels: &[u16], y: &mut [f32]) {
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

    #[target_feature(enable = "avx2")]
    pub(super) fn run256(x: &[f32], panels: &[u16], y: &mut [f32]) {
        for (dst, panel) in y
            .as_chunks_mut::<TIED_PANEL>()
            .0
            .iter_mut()
            .zip(panels.chunks_exact(x.len() * TIED_PANEL))
        {
            // Eight independent chains leave enough registers for conversions.
            for (half, dst) in dst.as_chunks_mut::<64>().0.iter_mut().enumerate() {
                let mut sum = [_mm256_setzero_ps(); 8];
                for (&a, row) in x.iter().zip(panel.as_chunks::<TIED_PANEL>().0) {
                    let a = _mm256_set1_ps(a);
                    for (i, s) in sum.iter_mut().enumerate() {
                        // SAFETY: each half has exactly eight 8-lane vectors.
                        let v =
                            unsafe { _mm_loadu_si128(row.as_ptr().add(64 * half + 8 * i).cast()) };
                        let b =
                            _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(v)));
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
