//! Ordered F32 accumulation with F32 or resident 16-bit weights. Every
//! register owns independent output columns. Inner products never reassociate.
use super::SimdIsa;
use quantinfer_core::DType;

type Run<T> = unsafe fn(&[f32], &[T], &mut [f32], usize, usize);
#[derive(Clone, Copy, Debug)]
pub struct FloatTile<T>(Run<T>);

impl<T> FloatTile<T> {
    pub fn apply(&self, lhs: &[f32], rhs: &[T], out: &mut [f32], inner: usize, columns: usize) {
        assert!(columns > 0 && columns.is_multiple_of(32) && inner > 0);
        assert_eq!(inner.checked_mul(columns), Some(rhs.len()));
        assert!(lhs.len().is_multiple_of(inner));
        let m = lhs.len() / inner;
        assert!((1..=4).contains(&m));
        assert_eq!(m.checked_mul(columns), Some(out.len()));
        // SAFETY: CPU features checked in the constructors. Both 16- and
        // 32-column loops end exactly at the validated output stride.
        unsafe { (self.0)(lhs, rhs, out, inner, columns) };
    }
}

impl FloatTile<f32> {
    pub fn full(isa: SimdIsa) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        match isa {
            SimdIsa::Avx512 if std::arch::is_x86_feature_detected!("avx512f") => {
                return Some(Self(x86::f32_512))
            }
            SimdIsa::Avx2 if std::arch::is_x86_feature_detected!("avx2") => {
                return Some(Self(x86::f32_256))
            }
            _ => {}
        }
        let _ = isa;
        None
    }
}

impl FloatTile<u16> {
    pub fn compact(isa: SimdIsa, dtype: DType) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if isa == SimdIsa::Avx512 && std::arch::is_x86_feature_detected!("avx512f") {
            return match dtype {
                DType::BF16 => Some(Self(x86::bf16_512)),
                DType::F16 => Some(Self(x86::f16_512)),
                _ => None,
            };
        } else if isa == SimdIsa::Avx2 && std::arch::is_x86_feature_detected!("avx2") {
            return match dtype {
                DType::BF16 => Some(Self(x86::bf16_256)),
                DType::F16 if std::arch::is_x86_feature_detected!("f16c") => {
                    Some(Self(x86::f16_256))
                }
                _ => None,
            };
        }
        let _ = (isa, dtype);
        None
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    // SAFETY for weight loaders: called only by the shape-checked 4-row
    // tile loops. Pointers address a complete vector in one weight row.
    #[target_feature(enable = "avx2")]
    unsafe fn bf256(p: *const u16) -> __m256 {
        let h = unsafe { _mm_loadu_si128(p.cast()) };
        _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(h)))
    }
    #[target_feature(enable = "avx2,f16c")]
    unsafe fn half256(p: *const u16) -> __m256 {
        _mm256_cvtph_ps(unsafe { _mm_loadu_si128(p.cast()) })
    }
    #[target_feature(enable = "avx512f")]
    unsafe fn bf512(p: *const u16) -> __m512 {
        let h = unsafe { _mm256_loadu_si256(p.cast()) };
        _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(h)))
    }
    #[target_feature(enable = "avx512f")]
    unsafe fn half512(p: *const u16) -> __m512 {
        _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(p.cast()) })
    }

    macro_rules! tile {
        ($name:ident,$isa:literal,$t:ty,$lanes:literal,$read:ident,$load:ident,$set:ident,$mul:ident,$add:ident,$store:ident) => {
            #[target_feature(enable=$isa)]
            pub(super) fn $name(x: &[f32], w: &[$t], y: &mut [f32], k: usize, n: usize) {
                #[target_feature(enable=$isa)]
                fn rows<const M: usize>(x: &[f32], w: &[$t], y: &mut [f32], k: usize, n: usize) {
                    for base in (0..k).step_by(64) {
                        let stop = (base + 64).min(k);
                        for col in (0..n).step_by(2 * $lanes) {
                            let mut sums = [[$set(0.); 2]; M];
                            if base != 0 {
                                for (r, s) in sums.iter_mut().enumerate() {
                                    // SAFETY: complete output block from the preceding K tile.
                                    unsafe {
                                        let p = y.as_ptr().add(r * n + col);
                                        s[0] = $load(p);
                                        s[1] = $load(p.add($lanes));
                                    }
                                }
                            }
                            for i in base..stop {
                                // SAFETY: i < k and col + 2*lanes <= n.
                                let (a, b) = unsafe {
                                    let p = w.as_ptr().add(i * n + col);
                                    ($read(p), $read(p.add($lanes)))
                                };
                                for (r, s) in sums.iter_mut().enumerate() {
                                    let v = $set(x[r * k + i]);
                                    s[0] = $add(s[0], $mul(v, a));
                                    s[1] = $add(s[1], $mul(v, b));
                                }
                            }
                            for (r, s) in sums.iter().enumerate() {
                                // SAFETY: output is exclusive and holds M full rows.
                                unsafe {
                                    let p = y.as_mut_ptr().add(r * n + col);
                                    $store(p, s[0]);
                                    $store(p.add($lanes), s[1]);
                                }
                            }
                        }
                    }
                }
                match x.len() / k {
                    4 => rows::<4>(x, w, y, k, n),
                    3 => rows::<3>(x, w, y, k, n),
                    2 => rows::<2>(x, w, y, k, n),
                    1 => rows::<1>(x, w, y, k, n),
                    _ => unreachable!(),
                }
            }
        };
    }
    tile!(
        f32_256,
        "avx2",
        f32,
        8,
        _mm256_loadu_ps,
        _mm256_loadu_ps,
        _mm256_set1_ps,
        _mm256_mul_ps,
        _mm256_add_ps,
        _mm256_storeu_ps
    );
    tile!(
        bf16_256,
        "avx2",
        u16,
        8,
        bf256,
        _mm256_loadu_ps,
        _mm256_set1_ps,
        _mm256_mul_ps,
        _mm256_add_ps,
        _mm256_storeu_ps
    );
    tile!(
        f16_256,
        "avx2,f16c",
        u16,
        8,
        half256,
        _mm256_loadu_ps,
        _mm256_set1_ps,
        _mm256_mul_ps,
        _mm256_add_ps,
        _mm256_storeu_ps
    );
    tile!(
        f32_512,
        "avx512f",
        f32,
        16,
        _mm512_loadu_ps,
        _mm512_loadu_ps,
        _mm512_set1_ps,
        _mm512_mul_ps,
        _mm512_add_ps,
        _mm512_storeu_ps
    );
    tile!(
        bf16_512,
        "avx512f",
        u16,
        16,
        bf512,
        _mm512_loadu_ps,
        _mm512_set1_ps,
        _mm512_mul_ps,
        _mm512_add_ps,
        _mm512_storeu_ps
    );
    tile!(
        f16_512,
        "avx512f",
        u16,
        16,
        half512,
        _mm512_loadu_ps,
        _mm512_set1_ps,
        _mm512_mul_ps,
        _mm512_add_ps,
        _mm512_storeu_ps
    );
}
