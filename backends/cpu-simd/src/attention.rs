//! Vectorize independent QK rows, keeping each dot product's scalar sum order.

use crate::SimdIsa;

type DotRows = unsafe fn(&[f32], &[f32], usize, &mut [f32]);

#[derive(Debug, Clone, Copy)]
pub struct AttentionDotRows(DotRows);

impl AttentionDotRows {
    pub fn for_isa(isa: SimdIsa) -> Option<Self> {
        match isa {
            #[cfg(target_arch = "x86_64")]
            SimdIsa::Avx2 if std::arch::is_x86_feature_detected!("avx2") => Some(Self(x86::avx2)),
            #[cfg(target_arch = "x86_64")]
            SimdIsa::Avx512 if std::arch::is_x86_feature_detected!("avx512f") => {
                Some(Self(x86::avx512))
            }
            _ => None,
        }
    }

    /// Write one unscaled dot product for each requested key row. Rows start
    /// `stride` elements apart; only `query.len()` values are read in each row.
    /// Accumulation follows iterator `sum::<f32>()`, including its signed-zero
    /// seed. SIMD lanes represent independent key tokens, never a reduction tree.
    pub fn apply(self, query: &[f32], keys: &[f32], stride: usize, output: &mut [f32]) {
        if output.is_empty() {
            return;
        }
        assert!(
            stride >= query.len(),
            "attention key stride is shorter than a head"
        );
        let required = (output.len() - 1)
            .checked_mul(stride)
            .and_then(|offset| offset.checked_add(query.len()))
            .expect("attention key row range overflows usize");
        assert!(keys.len() >= required, "attention key rows are truncated");
        // SAFETY: Constructor checks the ISA. The checked range above includes
        // every selected row and dimension, even for a partial final KV stride.
        // Each SIMD store writes exactly one fixed-size output chunk.
        unsafe { (self.0)(query, keys, stride, output) }
    }
}

#[cfg(target_arch = "x86_64")]
fn tail(query: &[f32], keys: &[f32], stride: usize, start: usize, output: &mut [f32]) {
    for (index, value) in output.iter_mut().enumerate() {
        let row = (start + index) * stride;
        *value = query
            .iter()
            .zip(&keys[row..row + query.len()])
            .map(|(left, right)| left * right)
            .sum();
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn avx2(query: &[f32], keys: &[f32], stride: usize, output: &mut [f32]) {
        let (chunks, remainder) = output.as_chunks_mut::<8>();
        let first_tail = chunks.len() * 8;
        for (block, destination) in chunks.iter_mut().enumerate() {
            let row = block * 8;
            let mut sum = _mm256_set1_ps(-0.0);
            for (dimension, &left) in query.iter().enumerate() {
                // SAFETY: apply() checked the complete strided key prefix.
                // row+7 is within output and dimension is within each head.
                let values = unsafe {
                    let key = keys.as_ptr().add(row * stride + dimension);
                    _mm256_set_ps(
                        *key.add(7 * stride),
                        *key.add(6 * stride),
                        *key.add(5 * stride),
                        *key.add(4 * stride),
                        *key.add(3 * stride),
                        *key.add(2 * stride),
                        *key.add(stride),
                        *key,
                    )
                };
                sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_set1_ps(left), values));
            }
            // SAFETY: destination is exactly eight floats; unaligned stores are supported.
            unsafe { _mm256_storeu_ps(destination.as_mut_ptr(), sum) };
        }
        super::tail(query, keys, stride, first_tail, remainder);
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn avx512(query: &[f32], keys: &[f32], stride: usize, output: &mut [f32]) {
        let (chunks, remainder) = output.as_chunks_mut::<16>();
        let first_tail = chunks.len() * 16;
        for (block, destination) in chunks.iter_mut().enumerate() {
            let row = block * 16;
            let mut sum = _mm512_set1_ps(-0.0);
            for (dimension, &left) in query.iter().enumerate() {
                // SAFETY: apply() checked all sixteen selected rows and dimensions.
                let values = unsafe {
                    let key = keys.as_ptr().add(row * stride + dimension);
                    _mm512_set_ps(
                        *key.add(15 * stride),
                        *key.add(14 * stride),
                        *key.add(13 * stride),
                        *key.add(12 * stride),
                        *key.add(11 * stride),
                        *key.add(10 * stride),
                        *key.add(9 * stride),
                        *key.add(8 * stride),
                        *key.add(7 * stride),
                        *key.add(6 * stride),
                        *key.add(5 * stride),
                        *key.add(4 * stride),
                        *key.add(3 * stride),
                        *key.add(2 * stride),
                        *key.add(stride),
                        *key,
                    )
                };
                sum = _mm512_add_ps(sum, _mm512_mul_ps(_mm512_set1_ps(left), values));
            }
            // SAFETY: destination is exactly sixteen floats.
            unsafe { _mm512_storeu_ps(destination.as_mut_ptr(), sum) };
        }
        super::tail(query, keys, stride, first_tail, remainder);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_rows_match_independent_scalar_bits_for_strides_tails_and_cancellation() {
        for isa in [SimdIsa::Avx2, SimdIsa::Avx512] {
            let Some(kernel) = AttentionDotRows::for_isa(isa) else {
                continue;
            };
            for rows in [0_usize, 1, 3, 7, 8, 9, 15, 16, 17, 31, 257, 2048] {
                for width in [0_usize, 1, 3, 7, 8, 15, 16, 17, 128, 257] {
                    for heads in [1, 2, 8] {
                        let stride = width * heads;
                        let count = if rows == 0 {
                            0
                        } else {
                            (rows - 1) * stride + width
                        };
                        // The extra prefix deliberately misaligns the borrowed keys.
                        let data: Vec<_> = (0..count + 1)
                            .map(|i| ((i * 17 + 11) % 71) as f32 / 13.0 - 2.0)
                            .collect();
                        let keys = &data[1..];
                        let query: Vec<_> = (0..width)
                            .map(|i| ((i * 31 + 7) % 53) as f32 / 7.0 - 3.0)
                            .collect();
                        let expected: Vec<_> = (0..rows)
                            .map(|row| {
                                query
                                    .iter()
                                    .zip(&keys[row * stride..row * stride + width])
                                    .map(|(a, b)| a * b)
                                    .sum::<f32>()
                                    .to_bits()
                            })
                            .collect();
                        let mut actual = vec![f32::NAN; rows];
                        kernel.apply(&query, keys, stride, &mut actual);
                        assert_eq!(
                            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            expected,
                            "{isa:?}: rows={rows}, width={width}, stride={stride}"
                        );
                    }
                }
            }
            for query in [
                vec![-0.0; 17],
                vec![1.0; 17],
                vec![1e20, 1.0, -1e20, 1.0],
                vec![f32::MIN_POSITIVE, -f32::MIN_POSITIVE, f32::from_bits(1)],
            ] {
                let keys = vec![1.0; 19 * query.len()];
                let want = query.iter().copied().sum::<f32>().to_bits();
                let mut output = [f32::NAN; 19];
                kernel.apply(&query, &keys, query.len(), &mut output);
                assert!(
                    output.iter().all(|v| v.to_bits() == want),
                    "{isa:?}: cancellation/signed-zero"
                );
            }
            println!("verified ordered attention {isa:?}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn kernel() -> AttentionDotRows {
        // These validation-only tests never invoke the function pointer.
        unsafe fn unexpected(_: &[f32], _: &[f32], _: usize, _: &mut [f32]) {
            panic!("unexpected unchecked kernel call");
        }
        AttentionDotRows(unexpected)
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    #[should_panic(expected = "attention key stride is shorter than a head")]
    fn rejects_short_stride_before_entering_unsafe_kernel() {
        kernel().apply(&[1.0; 3], &[1.0; 6], 2, &mut [0.0; 2]);
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    #[should_panic(expected = "attention key rows are truncated")]
    fn rejects_truncated_final_row_before_entering_unsafe_kernel() {
        kernel().apply(&[1.0; 3], &[1.0; 6], 4, &mut [0.0; 2]);
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    #[should_panic(expected = "attention key row range overflows usize")]
    fn rejects_range_overflow_before_entering_unsafe_kernel() {
        kernel().apply(&[1.0], &[], usize::MAX, &mut [0.0; 3]);
    }
}
