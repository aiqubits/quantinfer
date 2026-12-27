//! Opt-in GGML output-row Q4 × signed dynamic Q8 dot products.
//! Native QIF groups weights on a different axis and cannot use this path.
use super::SimdIsa;
use quantinfer_core::PackedQ4_0Block;

#[derive(Clone, Debug)]
pub struct ActivationQ8 {
    pub(crate) bytes: [i8; 32],
    pub(crate) correction: i32,
    pub(crate) scale: f32,
}

impl ActivationQ8 {
    pub fn quantize(row: &[f32; 32]) -> Option<Self> {
        if !row.iter().all(|x| x.is_finite()) {
            return None;
        }
        let peak = row.iter().map(|x| x.abs()).fold(0., f32::max);
        let scale = peak / 127.;
        if peak != 0. && scale == 0. {
            return None;
        }
        let bytes = if peak == 0. {
            [0; 32]
        } else {
            row.map(|x| (x / scale).round().clamp(-127., 127.) as i8)
        };
        let correction = 8 * bytes.iter().map(|&x| i32::from(x)).sum::<i32>();
        Some(Self {
            bytes,
            correction,
            scale,
        })
    }
}

type Dot = unsafe fn(&[ActivationQ8], &[PackedQ4_0Block]) -> f32;

#[derive(Clone, Copy, Debug)]
pub struct VnniDot(Dot);
impl VnniDot {
    pub fn for_isa(isa: SimdIsa) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            if isa == SimdIsa::Avx512
                && std::arch::is_x86_feature_detected!("avx512vnni")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx512f")
            {
                return Some(Self(x86::avx512));
            }
            if matches!(isa, SimdIsa::Avx2 | SimdIsa::Avx512)
                && std::arch::is_x86_feature_detected!("avxvnni")
            {
                return Some(Self(x86::avx));
            }
        }
        let _ = isa;
        None
    }
    pub fn apply(self, a: &[ActivationQ8], b: &[PackedQ4_0Block]) -> f32 {
        assert_eq!(a.len(), b.len());
        // SAFETY: runtime dispatch checked all target features. Fixed-size
        // fields provide 32 signed activation and 16 packed weight bytes.
        unsafe { (self.0)(a, b) }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    macro_rules! dot {
        ($name:ident,$isa:literal,$dp:ident) => {
            #[target_feature(enable=$isa)]
            pub(super) fn $name(a: &[ActivationQ8], b: &[PackedQ4_0Block]) -> f32 {
                let mut sum = 0.;
                for (x, w) in a.iter().zip(b) {
                    // SAFETY: both reads cover the entire fixed-size field.
                    let (codes, act) = unsafe {
                        (
                            _mm_loadu_si128(w.values.as_ptr().cast()),
                            _mm256_loadu_si256(x.bytes.as_ptr().cast()),
                        )
                    };
                    let mask = _mm_set1_epi8(15);
                    let lo = _mm_and_si128(codes, mask);
                    let hi = _mm_and_si128(_mm_srli_epi16::<4>(codes), mask);
                    let products = $dp(_mm256_setzero_si256(), _mm256_set_m128i(hi, lo), act);
                    let halves = _mm_add_epi32(
                        _mm256_castsi256_si128(products),
                        _mm256_extracti128_si256::<1>(products),
                    );
                    let pairs = _mm_add_epi32(halves, _mm_srli_si128::<8>(halves));
                    let dot = _mm_cvtsi128_si32(_mm_add_epi32(pairs, _mm_srli_si128::<4>(pairs)));
                    sum += (dot - x.correction) as f32 * (x.scale * w.scale);
                }
                sum
            }
        };
    }
    dot!(
        avx512,
        "avx2,avx512f,avx512vl,avx512vnni",
        _mm256_dpbusd_epi32
    );
    dot!(avx, "avx2,avxvnni", _mm256_dpbusd_avx_epi32);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vnni_matches_integer_reference_and_handles_extremes() {
        assert!(ActivationQ8::quantize(&[f32::NAN; 32]).is_none());
        assert!(ActivationQ8::quantize(&[f32::INFINITY; 32]).is_none());
        let mut q = vec![];
        let mut w = vec![];
        for i in 0..128 {
            let vals = std::array::from_fn(|j| {
                if i == 0 {
                    0.
                } else {
                    ((i * 37 + j * 53) % 251) as f32 / 7. - 17.
                }
            });
            q.push(ActivationQ8::quantize(&vals).unwrap());
            w.push(PackedQ4_0Block {
                scale: (i as f32 - 64.) / 197.,
                values: std::array::from_fn(|j| (i * 73 + j * 7) as u8),
            });
        }
        let mut expected = 0.;
        for (x, b) in q.iter().zip(&w) {
            let dot = (0..32)
                .map(|j| (i32::from(b.code(j)) - 8) * i32::from(x.bytes[j]))
                .sum::<i32>();
            expected += dot as f32 * (x.scale * b.scale);
        }
        for isa in [SimdIsa::Avx2, SimdIsa::Avx512] {
            if let Some(kernel) = VnniDot::for_isa(isa) {
                assert_eq!(kernel.apply(&q, &w).to_bits(), expected.to_bits());
                println!("verified {isa:?} VNNI");
            }
        }
    }
}
