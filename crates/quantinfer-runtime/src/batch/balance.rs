//! Reduce block quantization noise from key outliers in normalized Qwen3 heads.

use quantinfer_core::Tensor;

use crate::{Result, RuntimeError};

const PAIRS: usize = 64;
pub(super) const HEAD_DIM: usize = PAIRS * 2;

pub(super) struct Balance([f32; PAIRS]);

// A normalized order-four Hadamard transform across the four Q8_0 blocks.
// Each outlier contributes to four different scales. Applying the same
// orthogonal map to both Q and K preserves every unquantized dot product.
fn mix_blocks(head: &mut [f32; HEAD_DIM]) {
    let [a, b, c, d] = head.as_chunks_mut::<32>().0 else {
        unreachable!()
    };
    for i in 0..32 {
        let (p, q) = (a[i] + b[i], a[i] - b[i]);
        let (r, s) = (c[i] + d[i], c[i] - d[i]);
        a[i] = (p + r) * 0.5;
        b[i] = (q + s) * 0.5;
        c[i] = (p - r) * 0.5;
        d[i] = (q - s) * 0.5;
    }
}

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
        self.apply_rows(query.as_f32_mut()?, key.as_f32_mut()?)
    }

    pub(super) fn apply_rows(&self, q: &mut [f32], k: &mut [f32]) -> Result<()> {
        if !q.len().is_multiple_of(HEAD_DIM) || !k.len().is_multiple_of(HEAD_DIM) {
            return Err(RuntimeError::InvalidInput(
                "incomplete Q8_0 attention head".into(),
            ));
        }
        for head in q.as_chunks_mut::<HEAD_DIM>().0 {
            for row in head.as_chunks_mut::<PAIRS>().0 {
                for (x, &s) in row.iter_mut().zip(&self.0) {
                    *x /= s;
                }
            }
            mix_blocks(head);
        }
        for head in k.as_chunks_mut::<HEAD_DIM>().0 {
            for row in head.as_chunks_mut::<PAIRS>().0 {
                for (x, &s) in row.iter_mut().zip(&self.0) {
                    *x *= s;
                }
            }
            mix_blocks(head);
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
        let input = |n, step| {
            (0..n * HEAD_DIM)
                .map(|i| ((i * step % 137) as f32 - 68.) / 27.)
                .collect::<Vec<_>>()
        };
        let q_input = input(8, 17);
        let k_input = input(4, 33);
        let mut queries = Tensor::from_f32(vec![2, 4, HEAD_DIM], q_input.clone()).unwrap();
        let mut keys = Tensor::from_f32(vec![2, 2, HEAD_DIM], k_input.clone()).unwrap();
        balance.apply(&mut queries, &mut keys).unwrap();
        let dot = |q: &[f32], k: &[f32]| {
            q.iter()
                .zip(k)
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum::<f64>()
        };
        for (head, old_q) in queries
            .as_f32()
            .unwrap()
            .as_chunks::<HEAD_DIM>()
            .0
            .iter()
            .zip(q_input.as_chunks::<HEAD_DIM>().0)
        {
            for (key, old_k) in keys
                .as_f32()
                .unwrap()
                .as_chunks::<HEAD_DIM>()
                .0
                .iter()
                .zip(k_input.as_chunks::<HEAD_DIM>().0)
            {
                assert!((dot(head, key) - dot(old_q, old_k)).abs() < 0.0001);
            }
        }
        let mut partial = Tensor::from_f32(vec![64], vec![1.; 64]).unwrap();
        let saved = queries.clone();
        assert!(balance.apply(&mut queries, &mut partial).is_err());
        assert_eq!(queries, saved);
        q.as_f32_mut().unwrap()[3] = f32::NAN;
        assert!(Balance::new(&q, &k).is_err());
    }

    #[test]
    fn each_input_lane_spreads_across_four_blocks_and_round_trips() {
        for i in 0..HEAD_DIM {
            let mut basis = [0.; HEAD_DIM];
            basis[i] = 1.;
            let mut mixed = basis;
            mix_blocks(&mut mixed);
            for (j, &value) in mixed.iter().enumerate() {
                assert_eq!(value.abs(), if i % 32 == j % 32 { 0.5 } else { 0. });
            }
            mix_blocks(&mut mixed);
            assert_eq!(mixed, basis);
        }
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
        // Balance the first rotary pair by 1/8, then mix channels
        // 0, 32, 64 and 96 before rounding to the block scale.
        let mixed = (-64. / 8. + 1. + 1. / 8. + 1.) * 0.5;
        assert!((first(&q8) - mixed).abs() < 0.04);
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
