//! Decoder model contracts and semantic tensor lookups.

use quantinfer_core::Tensor;
use quantinfer_model::{ModelSpec, TensorRole};

use crate::generation::last_logits;
use crate::storage::dense_storage_name;
use crate::{DecodeBatchItem, KvCache, LlamaModel, Qwen3Model, Result, RuntimeError};

/// Forward pass for a causal decoder with request-local KV state.
pub trait DecoderModel {
    fn forward(&self, token_ids: &[usize], cache: &mut KvCache) -> Result<Tensor>;

    /// Advance every input token, returning only the last position as [1, vocab].
    /// Dense implementations skip the LM-head projection for earlier positions.
    fn forward_last(&self, token_ids: &[usize], cache: &mut KvCache) -> Result<Tensor> {
        last_row(&self.forward(token_ids, cache)?)
    }

    /// Bound activation memory by advancing a prompt in causal chunks.
    /// Returns [1, vocab] for the final input position. On a decoder error the
    /// caller must discard the cache, as with `forward`.
    fn prefill_last(
        &self,
        token_ids: &[usize],
        cache: &mut KvCache,
        chunk_size: usize,
    ) -> Result<Tensor> {
        validate_prefill(token_ids, cache, chunk_size)?;
        let mut chunks = token_ids.chunks(chunk_size);
        let mut logits = self.forward_last(chunks.next().expect("nonempty prompt"), cache)?;
        for tokens in chunks {
            logits = self.forward_last(tokens, cache)?;
        }
        Ok(logits)
    }

    /// Return one last-position logits vector per input sequence in request order.
    fn forward_batch(&self, batch: &mut [DecodeBatchItem<'_>]) -> Vec<Result<Tensor>> {
        batch
            .iter_mut()
            .map(|request| last_logits(&self.forward_last(request.tokens, request.cache)?))
            .collect()
    }
}

impl<B: quantinfer_kernel::KernelBackend> DecoderModel for Qwen3Model<B> {
    fn forward(&self, token_ids: &[usize], cache: &mut KvCache) -> Result<Tensor> {
        Qwen3Model::forward(self, token_ids, cache)
    }

    fn forward_last(&self, token_ids: &[usize], cache: &mut KvCache) -> Result<Tensor> {
        Qwen3Model::forward_last(self, token_ids, cache)
    }

    fn prefill_last(
        &self,
        token_ids: &[usize],
        cache: &mut KvCache,
        chunk_size: usize,
    ) -> Result<Tensor> {
        Qwen3Model::prefill_last(self, token_ids, cache, chunk_size)
    }

    fn forward_batch(&self, batch: &mut [DecodeBatchItem<'_>]) -> Vec<Result<Tensor>> {
        Qwen3Model::forward_batch(self, batch)
    }
}

impl<B: quantinfer_kernel::KernelBackend> DecoderModel for LlamaModel<B> {
    fn forward(&self, token_ids: &[usize], cache: &mut KvCache) -> Result<Tensor> {
        LlamaModel::forward(self, token_ids, cache)
    }

    fn forward_last(&self, token_ids: &[usize], cache: &mut KvCache) -> Result<Tensor> {
        LlamaModel::forward_last(self, token_ids, cache)
    }

    fn prefill_last(
        &self,
        token_ids: &[usize],
        cache: &mut KvCache,
        chunk_size: usize,
    ) -> Result<Tensor> {
        LlamaModel::prefill_last(self, token_ids, cache, chunk_size)
    }

    fn forward_batch(&self, batch: &mut [DecodeBatchItem<'_>]) -> Vec<Result<Tensor>> {
        LlamaModel::forward_batch(self, batch)
    }
}

pub(crate) fn validate_prefill(
    token_ids: &[usize],
    cache: &KvCache,
    chunk_size: usize,
) -> Result<()> {
    if chunk_size == 0 || token_ids.is_empty() {
        return Err(RuntimeError::InvalidInput(
            "prefill requires input tokens and a positive chunk size".into(),
        ));
    }
    let start = cache.validate_layout(
        cache.layers.len(),
        cache.num_key_value_heads,
        cache.head_dim,
    )?;
    if token_ids.len() > cache.max_sequence_length.saturating_sub(start) {
        return Err(RuntimeError::InvalidInput(
            "prefill exceeds KV capacity".into(),
        ));
    }
    Ok(())
}

/// Copy one row before a projection, rather than projecting a complete sequence.
pub(crate) fn last_row(tensor: &Tensor) -> Result<Tensor> {
    let &[rows, width] = tensor.shape().dims() else {
        return Err(RuntimeError::InvalidInput(
            "expected a rank-2 sequence".into(),
        ));
    };
    if rows == 0 || width == 0 {
        return Err(RuntimeError::InvalidInput(
            "sequence must have a last row".into(),
        ));
    }
    Ok(Tensor::from_f32(
        vec![1, width],
        tensor.as_f32()?[(rows - 1) * width..].to_vec(),
    )?)
}

pub(crate) fn tensor_source(
    spec: &ModelSpec,
    role: TensorRole,
    layer: Option<usize>,
) -> Result<String> {
    spec.tensor(role, layer)
        .map(|_| dense_storage_name(role, layer))
        .ok_or_else(|| {
            RuntimeError::InvalidInput(format!(
                "{} model spec is missing tensor role {role:?} for layer {layer:?}",
                spec.architecture,
            ))
        })
}

pub(crate) fn lm_head_source(spec: &ModelSpec) -> Result<String> {
    if spec.embedding.tied_lm_head {
        Ok(dense_storage_name(TensorRole::LmHead, None))
    } else {
        tensor_source(spec, TensorRole::LmHead, None)
    }
}
