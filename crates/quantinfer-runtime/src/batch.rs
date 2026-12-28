use quantinfer_core::Tensor;
use quantinfer_kernel::KernelBackend;

use crate::attention::{gqa_attention, rope_tables};
use crate::operators::timed;
use crate::{KvCache, KvStorage, Result, RuntimeError};

mod balance;

/// A sequence's input tokens and its private attention state for one batch step.
pub struct DecodeBatchItem<'a> {
    pub tokens: &'a [usize],
    pub cache: &'a mut KvCache,
}

pub(crate) struct DenseAttention {
    pub query_heads: usize,
    pub key_value_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    // One instance is owned by one forward pass. Only a validated full-model
    // batch can share positions across layers. A calibration block uses its
    // own layer's sequence length instead.
    pub(crate) prepared_rope: Option<(Vec<f32>, Vec<f32>)>,
}

impl DenseAttention {
    pub(crate) fn prepare(mut self, batch: &[DecodeBatchItem<'_>], rows: usize) -> Result<Self> {
        self.prepared_rope = Some(timed("rope_tables", || self.tables(0, batch, rows))?);
        Ok(self)
    }

    fn tables(
        &self,
        layer: usize,
        batch: &[DecodeBatchItem<'_>],
        rows: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let tables = |request: &DecodeBatchItem<'_>| {
            let start = request.cache.sequence_length(layer)?;
            rope_tables(self.rope_theta, self.head_dim, start, request.tokens.len())
        };
        Ok(if let [request] = batch {
            tables(request)?
        } else {
            let entries = rows.checked_mul(self.head_dim / 2).ok_or_else(|| {
                RuntimeError::InvalidInput("batched RoPE table size overflows usize".to_owned())
            })?;
            let mut cos = Vec::with_capacity(entries);
            let mut sin = Vec::with_capacity(entries);
            for request in batch.iter() {
                let (request_cos, request_sin) = tables(request)?;
                cos.extend(request_cos);
                sin.extend(request_sin);
            }
            (cos, sin)
        })
    }

    pub fn apply(
        &self,
        backend: &impl KernelBackend,
        (query, key): (Tensor, Tensor),
        norm: Option<(&Tensor, &Tensor, f32)>,
        value: &Tensor,
        layer: usize,
        batch: &mut [DecodeBatchItem<'_>],
    ) -> Result<Tensor> {
        let local;
        let (cos, sin) = if let Some(prepared) = &self.prepared_rope {
            prepared
        } else {
            local = self.tables(layer, batch, query.shape().dims()[0])?;
            &local
        };
        let (mut query, mut key) = timed("qk_norm_rope", || -> quantinfer_kernel::Result<_> {
            Ok(match norm {
                Some((q, k, eps)) => (
                    backend.rms_norm_rope(query, q, eps, cos, sin)?,
                    backend.rms_norm_rope(key, k, eps, cos, sin)?,
                ),
                None => (
                    backend.apply_rope(&query, cos, sin)?,
                    backend.apply_rope(&key, cos, sin)?,
                ),
            })
        })?;
        let balance = match norm {
            Some((q, k, _))
                if self.head_dim == balance::HEAD_DIM
                    && batch
                        .iter()
                        .any(|item| item.cache.storage() == KvStorage::Q8_0) =>
            {
                Some(timed("qk_balance", || balance::Balance::new(q, k))?)
            }
            _ => None,
        };
        let attend = |query: &mut Tensor, key: &mut Tensor, value: &Tensor, cache: &mut KvCache| {
            if cache.storage() == KvStorage::Q8_0 {
                if let Some(scales) = &balance {
                    timed("qk_balance", || scales.apply(query, key))?;
                }
            }
            let start = cache.sequence_length(layer)?;
            timed("kv_append", || cache.append(layer, key, value))?;
            timed("gqa", || {
                gqa_attention(
                    query,
                    cache,
                    layer,
                    self.query_heads,
                    self.key_value_heads,
                    self.head_dim,
                    start,
                    backend,
                )
            })
        };
        if let [request] = batch {
            return attend(&mut query, &mut key, value, request.cache);
        }

        // RoPE has already been applied to the concatenated rows. Give each
        // request disjoint slices, retaining its own position and KV format.
        let rows = query.shape().dims()[0];
        let kv_shape = [rows, self.key_value_heads, self.head_dim];
        if query.shape().dims() != [rows, self.query_heads, self.head_dim]
            || key.shape().dims() != kv_shape
            || value.shape().dims() != kv_shape
            || batch
                .iter()
                .try_fold(0usize, |n, r| n.checked_add(r.tokens.len()))
                != Some(rows)
        {
            return Err(RuntimeError::InvalidInput(
                "invalid batched attention rows".into(),
            ));
        }
        let mut output = vec![0.; query.as_f32()?.len()];
        let mut offset = 0;
        for request in batch {
            let count = request.tokens.len();
            let end = offset + count;
            // Total rows and tensor shapes were checked above. Both ranges
            // are bounded by the corresponding tensor element counts.
            let q =
                offset * self.query_heads * self.head_dim..end * self.query_heads * self.head_dim;
            let kv = offset * self.key_value_heads * self.head_dim
                ..end * self.key_value_heads * self.head_dim;
            if request.cache.storage() == KvStorage::Q8_0 {
                if let Some(scales) = &balance {
                    timed("qk_balance", || {
                        scales.apply_rows(
                            &mut query.as_f32_mut()?[q.clone()],
                            &mut key.as_f32_mut()?[kv.clone()],
                        )
                    })?;
                }
            }
            let start = request.cache.sequence_length(layer)?;
            timed("kv_append", || {
                request.cache.append_rows(
                    layer,
                    [count, self.key_value_heads, self.head_dim],
                    &key.as_f32()?[kv.clone()],
                    &value.as_f32()?[kv],
                )
            })?;
            timed("gqa", || {
                crate::attention::gqa_attention_into(
                    &query.as_f32()?[q.clone()],
                    [count, self.query_heads, self.head_dim],
                    request.cache,
                    layer,
                    self.key_value_heads,
                    start,
                    backend,
                    &mut output[q],
                )
            })?;
            offset = end;
        }
        Ok(Tensor::from_f32(query.shape().clone(), output)?)
    }
}

pub(crate) struct DenseBatchLimits {
    pub vocab_size: usize,
    pub max_positions: usize,
    pub layers: usize,
    pub key_value_heads: usize,
    pub head_dim: usize,
}

impl DenseBatchLimits {
    fn check(&self, request: &DecodeBatchItem<'_>) -> Result<usize> {
        let cache = &request.cache;
        if request.tokens.is_empty() || request.tokens.iter().any(|&id| id >= self.vocab_size) {
            return Err(RuntimeError::InvalidInput(
                "invalid batch input tokens".to_owned(),
            ));
        }
        if cache.layers.len() != self.layers
            || cache.num_key_value_heads != self.key_value_heads
            || cache.head_dim != self.head_dim
        {
            return Err(RuntimeError::InvalidInput(
                "batch KV layout differs from model".to_owned(),
            ));
        }
        let start = cache.sequence_length(0)?;
        if cache
            .layers
            .iter()
            .any(|layer| layer.sequence_length != start)
        {
            return Err(RuntimeError::InvalidInput(
                "batch KV layers have different lengths".to_owned(),
            ));
        }
        if request.tokens.len()
            > self
                .max_positions
                .min(cache.max_sequence_length)
                .saturating_sub(start)
        {
            return Err(RuntimeError::InvalidInput(
                "batch input exceeds sequence capacity".to_owned(),
            ));
        }
        Ok(start)
    }

    pub fn run(
        &self,
        requests: &mut [DecodeBatchItem<'_>],
        forward: impl FnOnce(&[usize], &mut [DecodeBatchItem<'_>]) -> Result<Tensor>,
    ) -> Vec<Result<Tensor>> {
        let mut accepted = Vec::with_capacity(requests.len());
        let mut starts = Vec::with_capacity(requests.len());
        let mut tokens = Vec::new();
        let mut rejected = Vec::with_capacity(requests.len());
        for request in requests {
            match self.check(request) {
                Ok(start) => {
                    tokens.extend_from_slice(request.tokens);
                    accepted.push(DecodeBatchItem {
                        tokens: request.tokens,
                        cache: request.cache,
                    });
                    starts.push(start);
                    rejected.push(None);
                }
                Err(error) => rejected.push(Some(error)),
            }
        }
        if accepted.is_empty() {
            return rejected.into_iter().flatten().map(Err).collect();
        }
        let batch_size = accepted.len();
        let outputs = forward(&tokens, &mut accepted).and_then(|logits| {
            if logits.shape().dims() != [batch_size, self.vocab_size] {
                return Err(RuntimeError::InvalidInput(
                    "invalid batched logits shape".to_owned(),
                ));
            }
            if batch_size == 1 {
                logits.as_f32()?;
                return Ok(vec![logits.into_shape(self.vocab_size)?]);
            }
            logits
                .as_f32()?
                .chunks_exact(self.vocab_size)
                .map(|row| {
                    Tensor::from_f32(vec![self.vocab_size], row.to_vec()).map_err(Into::into)
                })
                .collect::<Result<Vec<_>>>()
        });
        match outputs {
            Ok(outputs) => {
                let mut logits = outputs.into_iter();
                rejected
                    .into_iter()
                    .map(|error| match error {
                        Some(error) => Err(error),
                        None => Ok(logits.next().expect("one row for each accepted request")),
                    })
                    .collect()
            }
            Err(error) => {
                // A failure in a shared operator must leave each request's KV state retryable.
                for (request, start) in accepted.into_iter().zip(starts) {
                    let Some(elements) = start
                        .checked_mul(self.key_value_heads)
                        .and_then(|size| size.checked_mul(self.head_dim))
                    else {
                        continue;
                    };
                    for layer in &mut request.cache.layers {
                        layer.keys.truncate(elements);
                        layer.values.truncate(elements);
                        layer.sequence_length = start;
                    }
                }
                rejected
                    .into_iter()
                    .map(|rejection| Err(rejection.unwrap_or_else(|| error.clone())))
                    .collect()
            }
        }
    }
}

pub(crate) fn last_hidden_rows(hidden: &Tensor, batch: &[DecodeBatchItem<'_>]) -> Result<Tensor> {
    let &[rows, width] = hidden.shape().dims() else {
        return Err(RuntimeError::InvalidInput(
            "invalid batched hidden shape".to_owned(),
        ));
    };
    if rows
        != batch
            .iter()
            .try_fold(0usize, |total, request| {
                total.checked_add(request.tokens.len())
            })
            .ok_or_else(|| {
                RuntimeError::InvalidInput("batched token count overflows usize".to_owned())
            })?
    {
        return Err(RuntimeError::InvalidInput(
            "batched hidden rows are missing".to_owned(),
        ));
    }
    let output = last_batch_rows(hidden.as_f32()?, width, batch)?;
    Ok(Tensor::from_f32(vec![batch.len(), width], output)?)
}

/// Gather one row per request from a concatenated hidden state or RoPE table.
pub(crate) fn last_batch_rows(
    values: &[f32],
    width: usize,
    batch: &[DecodeBatchItem<'_>],
) -> Result<Vec<f32>> {
    let output_capacity = batch.len().checked_mul(width).ok_or_else(|| {
        RuntimeError::InvalidInput("batched logits size overflows usize".to_owned())
    })?;
    let mut output = Vec::with_capacity(output_capacity);
    let mut end = 0usize;
    for request in batch {
        end = end
            .checked_add(request.tokens.len().checked_mul(width).ok_or_else(|| {
                RuntimeError::InvalidInput("batched hidden row size overflows usize".to_owned())
            })?)
            .ok_or_else(|| {
                RuntimeError::InvalidInput("batched hidden offset overflows usize".to_owned())
            })?;
        let start = end
            .checked_sub(width)
            .ok_or_else(|| RuntimeError::InvalidInput("batched hidden row is empty".to_owned()))?;
        output.extend_from_slice(values.get(start..end).ok_or_else(|| {
            RuntimeError::InvalidInput("batched hidden rows are missing".to_owned())
        })?);
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn borrowed_rows_match_individual_requests_across_offsets_storage_and_page_boundaries() {
        use quantinfer_backend_cpu::{CpuIsa, CpuRuntimeConfig, CpuScalar};
        let fixture = |start: usize, count: usize, heads: usize, seed: usize| {
            let width = heads * 128;
            Tensor::from_f32(
                vec![count, heads, 128],
                (start * width..(start + count) * width)
                    .map(|i| ((i * 37 + seed) % 257) as f32 / 113. - 1.)
                    .collect(),
            )
            .unwrap()
        };
        let norm =
            Tensor::from_f32(vec![128], (0..128).map(|i| 0.5 + i as f32 / 128.).collect()).unwrap();
        let check = |x: &Tensor, y: &Tensor| {
            assert_eq!(x.shape(), y.shape());
            assert!(x
                .as_f32()
                .unwrap()
                .iter()
                .zip(y.as_f32().unwrap())
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
        };
        for isa in [CpuIsa::Scalar, CpuIsa::Avx2, CpuIsa::Avx512] {
            if isa.effective() != isa {
                continue;
            }
            let cpu = CpuScalar::with_config(CpuRuntimeConfig {
                isa,
                threads: 2,
                workspace_reuse: true,
            });
            let op = DenseAttention {
                query_heads: 16,
                key_value_heads: 8,
                head_dim: 128,
                rope_theta: 10000.,
                prepared_rope: None,
            };
            let mut batched: Vec<_> = (0..4)
                .map(|i| {
                    let mut c = KvCache::new(1, 48, 8, 128).unwrap();
                    match i {
                        1 => c.set_storage(KvStorage::Q8_0).unwrap(),
                        2 => c.set_page_tokens(4).unwrap(),
                        3 => c.set_storage(KvStorage::F16).unwrap(),
                        _ => (),
                    }
                    c.append(0, &fixture(0, 5 + i, 8, i), &fixture(0, 5 + i, 8, 13 + i))
                        .unwrap();
                    c
                })
                .collect();
            let mut separate = batched.clone();
            for sizes in [[1, 9, 15, 3], [1; 4]] {
                let run = |batch: &mut [DecodeBatchItem<'_>], offset, n| {
                    op.apply(
                        &cpu,
                        (fixture(offset, n, 16, 1), fixture(offset, n, 8, 137)),
                        Some((&norm, &norm, 1e-6)),
                        &fixture(offset, n, 8, 51),
                        0,
                        batch,
                    )
                    .unwrap()
                };
                let ids = [0; 15];
                let mut batch = batched
                    .iter_mut()
                    .zip(sizes)
                    .map(|(cache, n)| DecodeBatchItem {
                        tokens: &ids[..n],
                        cache,
                    })
                    .collect::<Vec<_>>();
                let output = run(&mut batch, 0, sizes.iter().sum());
                let mut offset = 0;
                let mut expected = Vec::new();
                for (i, n) in sizes.into_iter().enumerate() {
                    let mut item = [DecodeBatchItem {
                        cache: &mut separate[i],
                        tokens: &ids[..n],
                    }];
                    expected.extend_from_slice(run(&mut item, offset, n).as_f32().unwrap());
                    check(&batched[i].keys(0).unwrap(), &separate[i].keys(0).unwrap());
                    check(
                        &batched[i].values(0).unwrap(),
                        &separate[i].values(0).unwrap(),
                    );
                    offset += n;
                }
                check(
                    &output,
                    &Tensor::from_f32(vec![offset, 16, 128], expected).unwrap(),
                );
            }
        }
    }

    #[test]
    fn shared_rotations_respect_each_prefix_and_calibration_layer() {
        let mut a = KvCache::new(2, 8, 1, 4).unwrap();
        let mut b = a.clone();
        let kv = Tensor::from_f32(vec![2, 1, 4], vec![1.; 8]).unwrap();
        for index in 0..2 {
            a.append(index, &kv, &kv).unwrap();
        }
        let batch = [
            DecodeBatchItem {
                tokens: &[1, 2],
                cache: &mut a,
            },
            DecodeBatchItem {
                tokens: &[3],
                cache: &mut b,
            },
        ];
        let op = DenseAttention {
            query_heads: 2,
            key_value_heads: 1,
            head_dim: 4,
            rope_theta: 10000.,
            prepared_rope: None,
        }
        .prepare(&batch, 3)
        .unwrap();
        let reference = op.tables(1, &batch, 3).unwrap();
        assert_eq!(op.prepared_rope.as_ref().unwrap(), &reference);
        let (cos, sin) = rope_tables(10000., 4, 2, 2).unwrap();
        assert_eq!(&reference.0[..4], cos);
        assert_eq!(&reference.1[..4], sin);
        assert_eq!(&reference.0[4..], &[1., 1.]);
        batch[0].cache.append(0, &kv, &kv).unwrap();
        assert_eq!(op.tables(1, &batch, 3).unwrap(), reference);
        assert_ne!(op.tables(0, &batch, 3).unwrap(), reference);
    }

    #[test]
    fn paged_rollback_clears_failed_suffixes_and_supports_retry() {
        use crate::cache::KvValues;
        let mut parent = KvCache::new(2, 10, 1, 2).unwrap();
        parent.set_page_tokens(4).unwrap();
        let row =
            |tokens, value| Tensor::from_f32(vec![tokens, 1, 2], vec![value; tokens * 2]).unwrap();
        let first = row(3, 1.);
        for layer in 0..2 {
            parent.append(layer, &first, &first).unwrap();
        }
        let mut child = parent.clone();
        let limits = DenseBatchLimits {
            vocab_size: 2,
            max_positions: 10,
            layers: 2,
            key_value_heads: 1,
            head_dim: 2,
        };
        let failed = row(3, 123.);
        let error = limits.run(
            &mut [DecodeBatchItem {
                tokens: &[1, 1, 1],
                cache: &mut child,
            }],
            |_, items| {
                items[0].cache.append(0, &failed, &failed)?;
                Err(RuntimeError::InvalidInput(
                    "operator failed after first layer".into(),
                ))
            },
        );
        assert!(error[0].is_err());
        for layer in &child.layers {
            assert_eq!(layer.sequence_length, 3);
            for values in [&layer.keys, &layer.values] {
                let KvValues::Paged(pages) = values else {
                    unreachable!()
                };
                assert_eq!(pages.blocks().len(), 1);
                assert_eq!(pages.blocks()[0][..6], [1.; 6]);
                assert_eq!(pages.blocks()[0][6..], [0.; 2]);
            }
        }
        let retry = row(1, 2.);
        let result = limits.run(
            &mut [DecodeBatchItem {
                tokens: &[0],
                cache: &mut child,
            }],
            |_, items| {
                for layer in 0..2 {
                    items[0].cache.append(layer, &retry, &retry)?;
                }
                Ok(Tensor::from_f32(vec![1, 2], vec![0., 1.])?)
            },
        );
        assert!(result[0].is_ok());
        for i in 0..2 {
            assert_eq!(parent.keys(i).unwrap(), first);
            assert_eq!(parent.values(i).unwrap(), first);
            assert_eq!(
                child.values(i).unwrap().as_f32().unwrap(),
                &[1., 1., 1., 1., 1., 1., 2., 2.]
            );
        }
    }

    #[test]
    fn rolls_back_every_cache_after_a_shared_operator_error() {
        let mut left = KvCache::new(2, 4, 1, 2).unwrap();
        let mut right = left.clone();
        let kv = Tensor::from_f32(vec![1, 1, 2], vec![1.0, 2.0]).unwrap();
        for layer in 0..2 {
            left.append(layer, &kv, &kv).unwrap();
        }
        let mut requests = [
            DecodeBatchItem {
                tokens: &[0],
                cache: &mut left,
            },
            DecodeBatchItem {
                tokens: &[1],
                cache: &mut right,
            },
        ];
        let limits = DenseBatchLimits {
            vocab_size: 2,
            max_positions: 4,
            layers: 2,
            key_value_heads: 1,
            head_dim: 2,
        };
        let result = limits.run(&mut requests, |_, requests| {
            requests[0].cache.append(0, &kv, &kv)?;
            requests[1].cache.append(0, &kv, &kv)?;
            Err(RuntimeError::InvalidInput(
                "fixture operator failed".to_owned(),
            ))
        });
        assert_eq!(result.len(), 2);
        assert!(result.iter().all(|result| result.is_err()));
        for layer in 0..2 {
            assert_eq!(left.sequence_length(layer).unwrap(), 1);
            assert_eq!(left.key_values(layer).unwrap(), &[1.0, 2.0]);
            assert_eq!(right.sequence_length(layer).unwrap(), 0);
            assert!(right.key_values(layer).unwrap().is_empty());
        }
    }
}
