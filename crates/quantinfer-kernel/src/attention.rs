//! Validated causal grouped-query attention over decoded F32 KV values.

use quantinfer_core::Tensor;

use crate::{KernelError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CausalAttentionParams {
    pub query_heads: usize,
    pub key_value_heads: usize,
    pub head_dim: usize,
    pub key_tokens: usize,
    pub start_position: usize,
}

/// Borrowed, validated inputs. KV ownership, F16 decoding and cache growth stay
/// with the runtime; a backend receives only the populated F32 prefix.
#[derive(Debug, Clone, Copy)]
pub struct CausalAttention<'a> {
    query: &'a [f32],
    keys: &'a [f32],
    values: &'a [f32],
    query_tokens: usize,
    params: CausalAttentionParams,
}

impl<'a> CausalAttention<'a> {
    pub fn new(
        query: &'a Tensor,
        keys: &'a [f32],
        values: &'a [f32],
        params: CausalAttentionParams,
    ) -> Result<Self> {
        let dims = query.shape().dims();
        let p = params;
        if dims.len() != 3
            || dims[1] != p.query_heads
            || dims[2] != p.head_dim
            || p.query_heads == 0
            || p.key_value_heads == 0
            || p.head_dim == 0
            || p.key_tokens == 0
            || !p.query_heads.is_multiple_of(p.key_value_heads)
            || p.key_tokens
                .checked_mul(p.key_value_heads)
                .and_then(|size| size.checked_mul(p.head_dim))
                != Some(keys.len())
            || values.len() != keys.len()
        {
            return Err(KernelError::InvalidInput(
                "invalid causal GQA tensor shapes".into(),
            ));
        }
        let end = p.start_position.checked_add(dims[0]).ok_or_else(|| {
            KernelError::InvalidInput("attention position range overflows usize".into())
        })?;
        if p.key_tokens < end {
            return Err(KernelError::InvalidInput(
                "KV cache does not contain all causal attention keys".into(),
            ));
        }
        Ok(Self {
            query: query.as_f32()?,
            keys,
            values,
            query_tokens: dims[0],
            params,
        })
    }

    pub fn params(&self) -> CausalAttentionParams {
        self.params
    }

    pub fn query_tokens(&self) -> usize {
        self.query_tokens
    }

    pub fn query_values(&self) -> &'a [f32] {
        self.query
    }

    pub fn key_values(&self) -> &'a [f32] {
        self.keys
    }

    pub fn value_values(&self) -> &'a [f32] {
        self.values
    }

    /// Reference evaluation keeps the original per-output reduction order.
    pub fn compute(self, scores: &mut Vec<f32>) -> Result<Tensor> {
        self.compute_with(
            scores,
            |query, keys, stride, output| {
                for (key, score) in keys.chunks(stride).zip(output) {
                    *score = query
                        .iter()
                        .zip(&key[..query.len()])
                        .map(|(left, right)| left * right)
                        .sum::<f32>();
                }
            },
            |output, weight, values| {
                for (out, &value) in output.iter_mut().zip(values) {
                    *out += weight * value;
                }
            },
        )
    }

    /// Customize independent QK rows and contiguous AV updates. `score_rows`
    /// writes one unscaled dot product per output, in key-token order. Its key
    /// rows have `stride` elements between starts and at least `query.len()`
    /// elements in every selected row. `accumulate` receives equally sized
    /// output/value slices. The caller owns any numerical changes to these ops.
    /// Causality, GQA head selection, softmax and workspace bounds stay shared.
    pub fn compute_with(
        self,
        scores: &mut Vec<f32>,
        mut score_rows: impl FnMut(&[f32], &[f32], usize, &mut [f32]),
        mut accumulate: impl FnMut(&mut [f32], f32, &[f32]),
    ) -> Result<Tensor> {
        let p = self.params;
        let group_size = p.query_heads / p.key_value_heads;
        let stride = p.key_value_heads * p.head_dim;
        let scale = (p.head_dim as f32).sqrt().recip();
        let mut output = vec![0.0; self.query.len()];
        scores.clear();
        if scores.capacity() < p.key_tokens {
            scores.reserve_exact(p.key_tokens);
        }
        for token in 0..self.query_tokens {
            let last_key = p.start_position + token;
            for head in 0..p.query_heads {
                let kv_head = head / group_size;
                let query_start = (token * p.query_heads + head) * p.head_dim;
                let query = &self.query[query_start..query_start + p.head_dim];
                scores.resize(last_key + 1, 0.0);
                let head_start = kv_head * p.head_dim;
                let key_end = last_key * stride + head_start + p.head_dim;
                score_rows(query, &self.keys[head_start..key_end], stride, scores);
                for score in scores.iter_mut() {
                    *score *= scale;
                }
                let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let denominator = scores
                    .iter_mut()
                    .map(|score| {
                        *score = (*score - maximum).exp();
                        *score
                    })
                    .sum::<f32>();
                let destination = &mut output[query_start..query_start + p.head_dim];
                for (key_token, score) in scores.iter().copied().enumerate() {
                    let start = key_token * stride + kv_head * p.head_dim;
                    accumulate(
                        destination,
                        score / denominator,
                        &self.values[start..start + p.head_dim],
                    );
                }
            }
        }
        Ok(Tensor::from_f32(
            vec![self.query_tokens, p.query_heads, p.head_dim],
            output,
        )?)
    }
}

#[cfg(test)]
mod tests;
