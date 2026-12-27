//! Reduce block quantization noise from key outliers in normalized Qwen3 heads.

use quantinfer_core::Tensor;

use crate::{Result, RuntimeError};

const PAIRS: usize = 64;
pub(super) const HEAD_DIM: usize = PAIRS * 2;

pub(super) struct Balance([f32; PAIRS]);

impl Balance {
    pub(super) fn new(q_norm: &Tensor, k_norm: &Tensor) -> Result<Self> {
        let q = q_norm.as_f32()?;
        let k = k_norm.as_f32()?;
        if q.len() != HEAD_DIM || k.len() != HEAD_DIM || !q.iter().chain(k).all(|x| x.is_finite()) {
            return Err(RuntimeError::InvalidInput(
                "invalid Q8_0 attention norm weights".into(),
            ));
        }

        // Use one scale for both members of each rotary pair. The geometric
        // mean equalizes typical Q and K amplitudes independently of position.
        let rms = |weights: &[f32], i: usize| {
            let (a, b) = (weights[i], weights[i + PAIRS]);
            ((a * a + b * b) * 0.5).sqrt().max(0.01)
        };
        let mut scales: [f32; PAIRS] = std::array::from_fn(|i| (rms(q, i) / rms(k, i)).sqrt());
        if scales.iter().any(|s| !s.is_finite() || *s == 0.0) {
            return Err(RuntimeError::InvalidInput(
                "invalid Q8_0 attention scale".into(),
            ));
        }
        // Bound the change for near-zero weights without allowing a few
        // outliers to move the center of the whole head.
        let mut sorted = scales;
        sorted.sort_unstable_by(f32::total_cmp);
        let median = (sorted[PAIRS / 2 - 1] + sorted[PAIRS / 2]) * 0.5;
        for s in &mut scales {
            *s = (*s / median).clamp(0.125, 8.0);
        }
        Ok(Self(scales))
    }

    pub(super) fn apply(&self, query: &mut Tensor, key: &mut Tensor) -> Result<()> {
        // (Q / s) dot (K * s) preserves the unquantized scores. Apply
        // before appending so old and new keys use the same coordinates.
        for row in query.as_f32_mut()?.as_chunks_mut::<PAIRS>().0 {
            for (x, &s) in row.iter_mut().zip(&self.0) {
                *x /= s;
            }
        }
        for row in key.as_f32_mut()?.as_chunks_mut::<PAIRS>().0 {
            for (x, &s) in row.iter_mut().zip(&self.0) {
                *x *= s;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::{DecodeBatchItem, DenseAttention};
    use crate::{KvCache, KvStorage};
    use quantinfer_backend_cpu::CpuScalar;

    fn norms() -> (Tensor, Tensor) {
        let mut q = vec![1.; HEAD_DIM];
        let mut k = q.clone();
        q[0] = 0.;
        q[PAIRS] = 0.;
        k[0] = -64.;
        k[1] = 0.;
        k[PAIRS + 1] = 0.;
        k[PAIRS + 2] = -7.;
        (
            Tensor::from_f32(vec![HEAD_DIM], q).unwrap(),
            Tensor::from_f32(vec![HEAD_DIM], k).unwrap(),
        )
    }

    #[test]
    fn bounded_rotary_pair_scales_preserve_scores_for_every_head() {
        let (mut q, k) = norms();
        let balance = Balance::new(&q, &k).unwrap();
        assert_eq!(balance.0[0], 0.125);
        assert_eq!(balance.0[1], 8.);
        assert_eq!(balance.0[2], (1.0f32 / 5.0).sqrt());
        assert_eq!(balance.0[3], 1.);
        let mut queries = Tensor::from_f32(vec![2, 4, HEAD_DIM], vec![2.; 8 * HEAD_DIM]).unwrap();
        let mut keys = Tensor::from_f32(vec![2, 2, HEAD_DIM], vec![3.; 4 * HEAD_DIM]).unwrap();
        balance.apply(&mut queries, &mut keys).unwrap();
        for head in queries.as_f32().unwrap().as_chunks::<HEAD_DIM>().0 {
            assert_eq!(head[0], 16.);
            assert_eq!(&head[..PAIRS], &head[PAIRS..]);
            for key in keys.as_f32().unwrap().as_chunks::<HEAD_DIM>().0 {
                assert_eq!(key[0], 0.375);
                assert!(head.iter().zip(key).all(|(x, y)| (x * y - 6.).abs() < 1e-6));
            }
        }
        q.as_f32_mut().unwrap()[3] = f32::NAN;
        assert!(Balance::new(&q, &k).is_err());
    }

    #[test]
    fn only_normalized_q8_requests_use_balanced_keys_across_batch_and_decode() {
        let attention = DenseAttention {
            query_heads: 2,
            key_value_heads: 1,
            head_dim: HEAD_DIM,
            rope_theta: 10000.,
            prepared_rope: None,
        };
        let (q, k) = norms();
        let run = |items: &mut [DecodeBatchItem<'_>], normalized: bool| {
            let n = items.iter().map(|x| x.tokens.len()).sum::<usize>();
            let input = |heads| {
                Tensor::from_f32(vec![n, heads, HEAD_DIM], vec![1.; n * heads * HEAD_DIM]).unwrap()
            };
            attention
                .apply(
                    &CpuScalar::new(),
                    (input(2), input(1)),
                    normalized.then_some((&q, &k, 1e-6)),
                    &input(1),
                    0,
                    items,
                )
                .unwrap()
        };
        let mut f32_cache = KvCache::new(1, 5, 1, HEAD_DIM).unwrap();
        let mut half = f32_cache.clone();
        half.set_storage(KvStorage::F16).unwrap();
        let mut q8 = f32_cache.clone();
        q8.set_storage(KvStorage::Q8_0).unwrap();
        let mut single = q8.clone();
        let mut plain = single.clone();
        let full = run(
            &mut [DecodeBatchItem {
                tokens: &[0, 1, 2],
                cache: &mut single,
            }],
            true,
        );
        let batch = run(
            &mut [
                DecodeBatchItem {
                    tokens: &[1],
                    cache: &mut f32_cache,
                },
                DecodeBatchItem {
                    tokens: &[0, 1],
                    cache: &mut q8,
                },
                DecodeBatchItem {
                    tokens: &[1],
                    cache: &mut half,
                },
            ],
            true,
        );
        let last = run(
            &mut [DecodeBatchItem {
                tokens: &[2],
                cache: &mut q8,
            }],
            true,
        );
        run(
            &mut [DecodeBatchItem {
                tokens: &[0],
                cache: &mut plain,
            }],
            false,
        );
        let first = |cache: &KvCache| cache.keys(0).unwrap().as_f32().unwrap()[0];
        assert!((first(&f32_cache) + 64.).abs() < 0.001);
        assert_eq!(first(&half), -64.);
        assert!((first(&q8) + 8.).abs() < 0.001);
        assert_eq!(first(&plain), 1.);
        assert_eq!(q8.keys(0).unwrap(), single.keys(0).unwrap());
        assert_eq!(q8.values(0).unwrap(), single.values(0).unwrap());
        let width = 2 * HEAD_DIM;
        assert_eq!(
            &batch.as_f32().unwrap()[width..3 * width],
            &full.as_f32().unwrap()[..2 * width]
        );
        assert_eq!(last.as_f32().unwrap(), &full.as_f32().unwrap()[2 * width..]);
    }
}
