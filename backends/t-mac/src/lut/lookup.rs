#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LutIsa {
    Scalar,
    Avx2,
    Neon,
}

#[derive(Clone, Copy)]
pub(super) struct Selector {
    pub isa: LutIsa,
    apply: unsafe fn(&[f32; 16], u16) -> f32,
}

fn scalar(table: &[f32; 16], word: u16) -> f32 {
    table[(word & 15) as usize]
        + 2.0 * table[((word >> 4) & 15) as usize]
        + 4.0 * table[((word >> 8) & 15) as usize]
        - 8.0 * table[(word >> 12) as usize]
}

impl Selector {
    pub fn scalar() -> Self {
        Self {
            isa: LutIsa::Scalar,
            apply: scalar,
        }
    }
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            return Self {
                isa: LutIsa::Avx2,
                apply: avx2,
            };
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if std::arch::is_aarch64_feature_detected!("neon") {
            return Self {
                isa: LutIsa::Neon,
                apply: neon,
            };
        }
        Self::scalar()
    }
    pub fn dot(self, table: &[f32; 16], word: u16) -> f32 {
        // SAFETY: constructors bind only an ISA detected on this host. Every
        // four-bit table index is 0..15, within the 16-element borrowed table.
        unsafe { (self.apply)(table, word) }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2(table: &[f32; 16], word: u16) -> f32 {
    use std::arch::x86_64::*;
    // SAFETY: the caller checked AVX2. Four masked indices select valid f32
    // elements; gather scale 4 converts element indices to byte offsets.
    unsafe {
        let indices = _mm_set_epi32(
            (word >> 12) as i32,
            ((word >> 8) & 15) as i32,
            ((word >> 4) & 15) as i32,
            (word & 15) as i32,
        );
        let values = _mm_i32gather_ps::<4>(table.as_ptr(), indices);
        let values = _mm_mul_ps(values, _mm_set_ps(-8.0, 4.0, 2.0, 1.0));
        let sum = _mm_add_ps(values, _mm_movehl_ps(values, values));
        _mm_cvtss_f32(_mm_add_ss(sum, _mm_shuffle_ps::<0x55>(sum, sum)))
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
unsafe fn neon(table: &[f32; 16], word: u16) -> f32 {
    use std::arch::aarch64::*;
    let mut indices = [0u8; 16];
    for lane in 0..4 {
        for byte in 0..4 {
            indices[lane * 4 + byte] = (((word >> (lane * 4)) & 15) * 4 + byte as u16) as u8;
        }
    }
    let coefficients = [1.0f32, 2.0, 4.0, -8.0];
    // SAFETY: all four loads together read exactly the 64-byte table. TBL
    // indices are 0..63 and reconstruct four valid f32 lanes on little-endian
    // AArch64. The caller checked NEON; stack arrays provide full load ranges.
    unsafe {
        let bytes = table.as_ptr().cast::<u8>();
        let tables = uint8x16x4_t(
            vld1q_u8(bytes),
            vld1q_u8(bytes.add(16)),
            vld1q_u8(bytes.add(32)),
            vld1q_u8(bytes.add(48)),
        );
        let values = vreinterpretq_f32_u8(vqtbl4q_u8(tables, vld1q_u8(indices.as_ptr())));
        vaddvq_f32(vmulq_f32(values, vld1q_f32(coefficients.as_ptr())))
    }
}

impl Selector {
    pub(super) fn project_eight(
        self,
        tables: &[[f32; 16]],
        rhs: &super::Lut4Weights,
        out: &mut [f32],
    ) -> usize {
        #[cfg(target_arch = "x86_64")]
        if self.isa == LutIsa::Avx2 && out.len() >= 8 && std::arch::is_x86_feature_detected!("avx2")
        {
            let complete = out.len() / 8 * 8;
            // SAFETY: AVX2 checked above. The
            // kernel consumes only complete groups from the validated snapshot.
            unsafe {
                eight(tables, &rhs.planes, &rhs.scales, &mut out[..complete]);
            }
            return complete;
        }
        let _ = (self, tables, rhs, out);
        0
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn eight(tables: &[[f32; 16]], planes: &[u16], scales: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    // For each index the low three bits select within a half. The fourth
    // bit selects the upper half. Higher bit planes need no extra mask.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn get(low: __m256, high: __m256, index: __m256i) -> __m256 {
        _mm256_blendv_ps(
            _mm256_permutevar8x32_ps(low, index),
            _mm256_permutevar8x32_ps(high, index),
            _mm256_castsi256_ps(_mm256_slli_epi32::<28>(index)),
        )
    }
    let groups = tables.as_chunks::<8>().0;
    let mut words = planes.as_chunks::<8>().0.iter();
    let mut factors = scales.as_chunks::<8>().0.iter();
    for dst in out.as_chunks_mut::<8>().0 {
        let mut sum = _mm256_setzero_ps();
        for group in groups {
            let mut unscaled = _mm256_setzero_ps();
            for table in group {
                let codes = words.next().unwrap();
                // SAFETY: codes holds eight u16s and table holds sixteen f32s.
                let (w, lo, hi) = unsafe {
                    (
                        _mm256_cvtepu16_epi32(_mm_loadu_si128(codes.as_ptr().cast())),
                        _mm256_loadu_ps(table.as_ptr()),
                        _mm256_loadu_ps(table.as_ptr().add(8)),
                    )
                };
                let a = get(lo, hi, w);
                let b = get(lo, hi, _mm256_srli_epi32::<4>(w));
                let c = get(lo, hi, _mm256_srli_epi32::<8>(w));
                let d = get(lo, hi, _mm256_srli_epi32::<12>(w));
                // Match the original AVX2 selector's (0+2) + (1+3)
                // reduction, including the sign of the last coefficient.
                let ac = _mm256_add_ps(a, _mm256_mul_ps(_mm256_set1_ps(4.), c));
                let bd = _mm256_add_ps(
                    _mm256_mul_ps(_mm256_set1_ps(2.), b),
                    _mm256_mul_ps(_mm256_set1_ps(-8.), d),
                );
                unscaled = _mm256_add_ps(unscaled, _mm256_add_ps(ac, bd));
            }
            // SAFETY: one complete tile of eight scales.
            let scale = unsafe { _mm256_loadu_ps(factors.next().unwrap().as_ptr()) };
            sum = _mm256_add_ps(sum, _mm256_mul_ps(unscaled, scale));
        }
        // SAFETY: the output is one exclusive eight-column tile.
        unsafe {
            _mm256_storeu_ps(dst.as_mut_ptr(), sum);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn grouped_lookup_matches_prior_avx2_order_for_every_plane_word() {
        let selector = Selector::detect();
        if selector.isa != LutIsa::Avx2 {
            return;
        }
        let mut tables = [[0.; 16]; 8];
        tables[0] = std::array::from_fn(|i| (i as f32 - 5.25) / 3.7);
        let n = 65536;
        let mut rhs = crate::Lut4Weights {
            k: 32,
            n,
            planes: vec![0; 8 * n],
            scales: vec![1.; n],
        };
        for i in 0..n {
            rhs.planes[(i / 8) * 64 + i % 8] = i as u16;
        }
        let mut out = vec![f32::NAN; n];
        assert_eq!(selector.project_eight(&tables, &rhs, &mut out), n);
        for (i, actual) in out.into_iter().enumerate() {
            let expected = 0. + selector.dot(&tables[0], i as u16);
            assert_eq!(actual.to_bits(), expected.to_bits(), "word {i}");
        }
    }

    #[test]
    fn every_bit_plane_index_matches_the_scalar_selector() {
        let selector = Selector::detect();
        let table = std::array::from_fn(|index| index as f32 * 0.25 - 1.75);
        for word in 0..=u16::MAX {
            assert_eq!(
                selector.dot(&table, word),
                scalar(&table, word),
                "word {word}"
            );
        }
        println!("verified T-MAC LUT4 {:?}", selector.isa);
    }
}
