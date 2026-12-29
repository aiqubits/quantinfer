use quantinfer_core::{DType, Shape, Tensor};
use quantinfer_kernel::KernelBackend;
use quantinfer_model::{Qwen3Config, TensorRole};

use crate::batch::{last_batch_rows, last_hidden_rows, DenseAttention, DenseBatchLimits};
use crate::calibration::{ProjectionObserver, ProjectionTrace};
use crate::linear::{add, LinearWeight};
use crate::operators::timed;
use crate::{
    DecodeBatchItem, KvCache, KvStorage, LoraAdapter, LoraProjection, Result, RuntimeError,
};

enum HiddenOutput<'a> {
    All,
    Last,
    Cache,
    Observe(&'a mut dyn ProjectionObserver),
}

struct LayerInput<'a> {
    hidden: &'a Tensor,
    select_last: bool,
}

pub struct Qwen3LayerWeights {
    pub input_layernorm: Tensor,
    pub q_proj: LinearWeight,
    pub q_norm: Tensor,
    pub k_proj: LinearWeight,
    pub k_norm: Tensor,
    pub v_proj: LinearWeight,
    pub o_proj: LinearWeight,
    pub post_attention_layernorm: Tensor,
    pub gate_proj: LinearWeight,
    pub up_proj: LinearWeight,
    pub down_proj: LinearWeight,
}

impl Qwen3LayerWeights {
    pub fn validate(&self, config: &Qwen3Config) -> Result<()> {
        let hidden = config.hidden_size;
        let intermediate = config.intermediate_size;
        let query = config.query_projection_size();
        let key_value = config.key_value_projection_size();
        let expected = [
            (
                "input_layernorm",
                self.input_layernorm.shape().dims(),
                &[hidden][..],
            ),
            ("q_proj", self.q_proj.shape().dims(), &[hidden, query][..]),
            (
                "q_norm",
                self.q_norm.shape().dims(),
                &[config.effective_head_dim()][..],
            ),
            (
                "k_proj",
                self.k_proj.shape().dims(),
                &[hidden, key_value][..],
            ),
            (
                "k_norm",
                self.k_norm.shape().dims(),
                &[config.effective_head_dim()][..],
            ),
            (
                "v_proj",
                self.v_proj.shape().dims(),
                &[hidden, key_value][..],
            ),
            ("o_proj", self.o_proj.shape().dims(), &[query, hidden][..]),
            (
                "post_attention_layernorm",
                self.post_attention_layernorm.shape().dims(),
                &[hidden][..],
            ),
            (
                "gate_proj",
                self.gate_proj.shape().dims(),
                &[hidden, intermediate][..],
            ),
            (
                "up_proj",
                self.up_proj.shape().dims(),
                &[hidden, intermediate][..],
            ),
            (
                "down_proj",
                self.down_proj.shape().dims(),
                &[intermediate, hidden][..],
            ),
        ];
        for (name, actual, expected) in expected {
            if actual != expected {
                return Err(RuntimeError::InvalidInput(format!(
                    "Qwen3 {name} has shape {actual:?}, expected {expected:?}"
                )));
            }
            if !matches!(
                name,
                "q_proj" | "k_proj" | "v_proj" | "o_proj" | "gate_proj" | "up_proj" | "down_proj"
            ) && self.weight_dtype(name)? != DType::F32
            {
                return Err(RuntimeError::InvalidInput(format!(
                    "Qwen3 {name} must use F32 for the reference runtime"
                )));
            }
        }
        Ok(())
    }

    fn weight_dtype(&self, name: &str) -> Result<DType> {
        match name {
            "input_layernorm" => Ok(self.input_layernorm.dtype()),
            "q_proj" => Ok(self.q_proj.dtype()),
            "q_norm" => Ok(self.q_norm.dtype()),
            "k_proj" => Ok(self.k_proj.dtype()),
            "k_norm" => Ok(self.k_norm.dtype()),
            "v_proj" => Ok(self.v_proj.dtype()),
            "o_proj" => Ok(self.o_proj.dtype()),
            "post_attention_layernorm" => Ok(self.post_attention_layernorm.dtype()),
            "gate_proj" => Ok(self.gate_proj.dtype()),
            "up_proj" => Ok(self.up_proj.dtype()),
            "down_proj" => Ok(self.down_proj.dtype()),
            _ => Err(RuntimeError::InvalidInput(format!(
                "unknown Qwen3 weight {name}"
            ))),
        }
    }

    fn same_panel_type(&self, weights: &[&LinearWeight]) -> bool {
        let dtype = self.o_proj.dtype();
        weights.iter().all(|w| {
            matches!(
                w,
                LinearWeight::PanelsF32 { .. }
                    | LinearWeight::PanelsQ4_0(_)
                    | LinearWeight::PanelsQ4_K(_)
                    | LinearWeight::PanelsQ5_K(_)
                    | LinearWeight::PanelsQ6_K(_)
            ) && w.dtype() == dtype
        })
    }

    fn can_select_rows<B: KernelBackend>(&self, backend: &B) -> bool {
        let dtype = self.o_proj.dtype();
        if !self.same_panel_type(&[
            &self.o_proj,
            &self.gate_proj,
            &self.up_proj,
            &self.down_proj,
        ]) {
            return false;
        }
        match dtype {
            DType::F32 => backend.supports_f32_panel_row_selection(),
            DType::Q4_0 => backend.supports_q4_panel_row_selection(),
            _ => backend.supports_k_panel_row_selection(dtype),
        }
    }

    /// The last layer cannot influence an earlier layer's cache. Without
    /// requested logits its only observable outputs are the new K and V rows.
    fn append_final_kv(
        &self,
        backend: &impl KernelBackend,
        config: &Qwen3Config,
        hidden: &Tensor,
        tables: &(Vec<f32>, Vec<f32>),
        layer: usize,
        batch: &mut [DecodeBatchItem<'_>],
    ) -> Result<Tensor> {
        let input = timed("input_rms", || {
            backend.rms_norm(hidden, &self.input_layernorm, config.rms_norm_eps)
        })?;
        let [key, value] = LinearWeight::project_group(
            backend,
            &input,
            [&self.k_proj, &self.v_proj],
            "kv_proj",
            ["k_proj", "v_proj"],
        )?;
        let shape = Shape::from(vec![
            hidden.shape().dims()[0],
            config.num_key_value_heads,
            config.effective_head_dim(),
        ]);
        let key = key.into_shape(shape.clone())?;
        let value = value.into_shape(shape)?;
        let key = timed("k_norm_rope", || {
            backend.rms_norm_rope(key, &self.k_norm, config.rms_norm_eps, &tables.0, &tables.1)
        })?;
        timed("kv_append", || {
            if let [request] = batch {
                return request.cache.append(layer, &key, &value);
            }
            let heads = config.num_key_value_heads;
            let dim = config.effective_head_dim();
            if key.shape() != value.shape() {
                return Err(RuntimeError::InvalidInput(
                    "invalid batched key shape after RoPE".into(),
                ));
            }
            let (keys, values) = (key.as_f32()?, value.as_f32()?);
            let mut offset = 0;
            for request in batch {
                let count = request.tokens.len();
                // DenseBatchLimits validated the concatenated row count.
                let end = offset + count * heads * dim;
                request.cache.append_rows(
                    layer,
                    [count, heads, dim],
                    &keys[offset..end],
                    &values[offset..end],
                )?;
                offset = end;
            }
            Ok(())
        })?;
        Ok(input)
    }

    // K/V includes the entire prompt. Only each request's final query
    // contributes to its logits, at the absolute end of its own cache.
    fn attend_last(
        &self,
        backend: &impl KernelBackend,
        config: &Qwen3Config,
        normalized: &Tensor,
        tables: &(Vec<f32>, Vec<f32>),
        layer: usize,
        batch: &mut [DecodeBatchItem<'_>],
    ) -> Result<Tensor> {
        let dim = config.effective_head_dim();
        let rows = last_hidden_rows(normalized, batch)?;
        let q = timed("q_proj", || self.q_proj.matmul(backend, &rows))?.into_shape(Shape::from(
            vec![batch.len(), config.num_attention_heads, dim],
        ))?;
        let selected;
        let (cos, sin) = if batch.len() == 1 {
            let offset = tables.0.len() - dim / 2;
            (&tables.0[offset..], &tables.1[offset..])
        } else {
            selected = (
                last_batch_rows(&tables.0, dim / 2, batch)?,
                last_batch_rows(&tables.1, dim / 2, batch)?,
            );
            (selected.0.as_slice(), selected.1.as_slice())
        };
        let q = timed("q_norm_rope", || {
            backend.rms_norm_rope(q, &self.q_norm, config.rms_norm_eps, cos, sin)
        })?;
        if q.shape().dims() != [batch.len(), config.num_attention_heads, dim] {
            return Err(RuntimeError::InvalidInput(
                "invalid selected query shape after RoPE".into(),
            ));
        }
        let width = config.query_projection_size();
        let queries = q.as_f32()?;
        let mut output = vec![0.; queries.len()];
        for ((request, query), dst) in batch
            .iter_mut()
            .zip(queries.chunks_exact(width))
            .zip(output.chunks_exact_mut(width))
        {
            let position = request.cache.sequence_length(layer)? - 1;
            timed("gqa", || {
                crate::attention::gqa_attention_into(
                    query,
                    [1, config.num_attention_heads, dim],
                    request.cache,
                    layer,
                    config.num_key_value_heads,
                    position,
                    backend,
                    dst,
                )
            })?;
        }
        Ok(Tensor::from_f32(vec![batch.len(), width], output)?)
    }

    fn forward<B: KernelBackend>(
        &self,
        backend: &B,
        config: &Qwen3Config,
        input: LayerInput<'_>,
        mut trace: ProjectionTrace<'_, '_>,
        attention: &DenseAttention,
        batch: &mut [DecodeBatchItem<'_>],
    ) -> Result<Tensor> {
        let attended = match (&attention.prepared_rope, &mut *batch) {
            (Some(tables), requests)
                if input.select_last
                    && (
                        attention.query_heads,
                        attention.key_value_heads,
                        attention.head_dim,
                    ) == (16, 8, 128)
                    && backend.supports_last_query_prefill(self.o_proj.dtype())
                    && self.same_panel_type(&[&self.q_proj, &self.k_proj, &self.v_proj])
                    && requests.iter().all(|request| {
                        matches!(
                            request.cache.layers[trace.layer].keys,
                            crate::cache::KvValues::F32(_)
                        )
                    }) =>
            {
                let normalized = self.append_final_kv(
                    backend,
                    config,
                    input.hidden,
                    tables,
                    trace.layer,
                    requests,
                )?;
                self.attend_last(backend, config, &normalized, tables, trace.layer, requests)?
            }
            _ => {
                let normalized = timed("input_rms", || {
                    backend.rms_norm(input.hidden, &self.input_layernorm, config.rms_norm_eps)
                })?;
                let all =
                    self.attend(backend, config, &normalized, &mut trace, attention, batch)?;
                if input.select_last {
                    last_hidden_rows(&all, batch)?
                } else {
                    all
                }
            }
        };
        let residual_rows;
        let hidden = if input.select_last {
            residual_rows = last_hidden_rows(input.hidden, batch)?;
            &residual_rows
        } else {
            input.hidden
        };
        let projected = self.project_attention(backend, &attended, &mut trace)?;
        let (residual, normalized) = timed("residual_rms", || {
            backend.add_rms_norm(
                hidden,
                projected,
                &self.post_attention_layernorm,
                config.rms_norm_eps,
            )
        })?;
        let feed_forward = self.feed_forward_block(backend, &normalized, &mut trace)?;
        timed("residual", || add(residual, &feed_forward))
    }

    fn attend<B: KernelBackend>(
        &self,
        backend: &B,
        config: &Qwen3Config,
        normalized: &Tensor,
        trace: &mut ProjectionTrace<'_, '_>,
        attention: &DenseAttention,
        batch: &mut [DecodeBatchItem<'_>],
    ) -> Result<Tensor> {
        let sequence_length = normalized.shape().dims()[0];
        trace.record(
            &[
                TensorRole::QueryProjection,
                TensorRole::KeyProjection,
                TensorRole::ValueProjection,
            ],
            normalized,
        )?;
        let [query, key, value] = LinearWeight::project_group(
            backend,
            normalized,
            [&self.q_proj, &self.k_proj, &self.v_proj],
            "qkv_proj",
            ["q_proj", "k_proj", "v_proj"],
        )?;
        let query = query.into_shape(Shape::from(vec![
            sequence_length,
            config.num_attention_heads,
            config.effective_head_dim(),
        ]))?;
        let key = key.into_shape(Shape::from(vec![
            sequence_length,
            config.num_key_value_heads,
            config.effective_head_dim(),
        ]))?;
        let value = value.into_shape(Shape::from(vec![
            sequence_length,
            config.num_key_value_heads,
            config.effective_head_dim(),
        ]))?;
        Ok(attention
            .apply(
                backend,
                (query, key),
                Some((&self.q_norm, &self.k_norm, config.rms_norm_eps)),
                &value,
                trace.layer,
                batch,
            )?
            .into_shape(Shape::from(vec![
                sequence_length,
                config.query_projection_size(),
            ]))?)
    }

    fn project_attention<B: KernelBackend>(
        &self,
        backend: &B,
        attended: &Tensor,
        trace: &mut ProjectionTrace<'_, '_>,
    ) -> Result<Tensor> {
        trace.record(&[TensorRole::OutputProjection], attended)?;
        timed("o_proj", || self.o_proj.matmul(backend, attended))
    }

    fn feed_forward_block<B: KernelBackend>(
        &self,
        backend: &B,
        normalized: &Tensor,
        trace: &mut ProjectionTrace<'_, '_>,
    ) -> Result<Tensor> {
        trace.record(
            &[TensorRole::GateProjection, TensorRole::UpProjection],
            normalized,
        )?;
        let [gate, up] = LinearWeight::project_group(
            backend,
            normalized,
            [&self.gate_proj, &self.up_proj],
            "gate_up_proj",
            ["gate_proj", "up_proj"],
        )?;
        let feed_forward = timed("silu_mul", || backend.silu_mul_owned(gate, &up))?;
        trace.record(&[TensorRole::DownProjection], &feed_forward)?;
        timed("down_proj", || {
            self.down_proj.matmul(backend, &feed_forward)
        })
    }
}

pub struct Qwen3Model<B> {
    pub config: Qwen3Config,
    backend: B,
    pub embedding: Tensor,
    pub layers: Vec<Qwen3LayerWeights>,
    pub final_norm: Tensor,
    pub lm_head: Tensor,
    lora_head: Option<LoraProjection>,
}

impl<B: KernelBackend> Qwen3Model<B> {
    pub fn new(
        config: Qwen3Config,
        backend: B,
        embedding: Tensor,
        layers: Vec<Qwen3LayerWeights>,
        final_norm: Tensor,
        lm_head: Tensor,
    ) -> Result<Self> {
        config.validate().map_err(RuntimeError::InvalidInput)?;
        expect_shape(
            &embedding,
            &[config.vocab_size, config.hidden_size],
            "embedding",
        )?;
        expect_shape(&final_norm, &[config.hidden_size], "final_norm")?;
        expect_shape(
            &lm_head,
            &[config.hidden_size, config.vocab_size],
            "lm_head",
        )?;
        if layers.len() != config.num_hidden_layers {
            return Err(RuntimeError::InvalidInput(format!(
                "Qwen3 has {} layers but received {} weight sets",
                config.num_hidden_layers,
                layers.len()
            )));
        }
        for layer in &layers {
            layer.validate(&config)?;
        }
        Ok(Self {
            config,
            backend,
            embedding,
            layers,
            final_norm,
            lm_head,
            lora_head: None,
        })
    }

    /// Attach low-rank weights before populating a KV cache for the adapted model.
    pub fn attach_lora(&mut self, adapter: LoraAdapter) -> Result<()> {
        let mut projections = self
            .layers
            .iter_mut()
            .map(|layer| {
                [
                    &mut layer.q_proj,
                    &mut layer.k_proj,
                    &mut layer.v_proj,
                    &mut layer.o_proj,
                    &mut layer.gate_proj,
                    &mut layer.up_proj,
                    &mut layer.down_proj,
                ]
            })
            .collect::<Vec<_>>();
        adapter.install(&mut projections, &self.lm_head, &mut self.lora_head)
    }

    pub fn forward(&self, token_ids: &[usize], cache: &mut KvCache) -> Result<Tensor> {
        let hidden = self.forward_sequence(token_ids, cache, HiddenOutput::All)?;
        self.project_logits(&hidden)
    }

    /// Advance the full sequence while projecting only its last hidden row.
    pub fn forward_last(&self, token_ids: &[usize], cache: &mut KvCache) -> Result<Tensor> {
        let hidden = self.forward_sequence(token_ids, cache, HiddenOutput::Last)?;
        self.project_logits(&hidden)
    }

    pub(super) fn prefill_cache(&self, tokens: &[usize], cache: &mut KvCache) -> Result<()> {
        self.forward_sequence(tokens, cache, HiddenOutput::Cache)
            .map(drop)
    }

    /// Advance causal chunks, projecting vocabulary logits only for the final chunk.
    pub fn prefill_last(
        &self,
        token_ids: &[usize],
        cache: &mut KvCache,
        chunk_size: usize,
    ) -> Result<Tensor> {
        crate::model::validate_prefill(token_ids, cache, chunk_size)?;
        let start = cache.validate_layout(
            self.layers.len(),
            self.config.num_key_value_heads,
            self.config.effective_head_dim(),
        )?;
        if token_ids.len() > self.config.max_position_embeddings.saturating_sub(start) {
            return Err(RuntimeError::InvalidInput(
                "prefill exceeds model context capacity".into(),
            ));
        }
        // At sixteen or more full chunks, geometric growth can move each
        // K/V allocation at least four times. Include the small decode tail
        // only when it adds at most 1/32 of the prompt. Keep partial caches,
        // invalid tokens and larger context budgets on the lazy path.
        if start == 0
            && token_ids.len() / chunk_size >= 16
            && cache.max_sequence_length - token_ids.len() <= token_ids.len() / 32
            && token_ids.iter().all(|&id| id < self.config.vocab_size)
        {
            cache.reserve_dense_prefill();
        }
        let mut chunks = token_ids.chunks(chunk_size).peekable();
        while let Some(tokens) = chunks.next() {
            if chunks.peek().is_none() {
                return self.forward_last(tokens, cache);
            }
            self.prefill_cache(tokens, cache)?;
        }
        unreachable!("validated nonempty prefill")
    }

    /// Observe layer projection inputs while advancing the supplied KV cache.
    pub fn observe_projections(
        &self,
        token_ids: &[usize],
        cache: &mut KvCache,
        observer: &mut dyn ProjectionObserver,
    ) -> Result<()> {
        self.forward_sequence(token_ids, cache, HiddenOutput::Observe(observer))
            .map(drop)
    }

    fn forward_sequence(
        &self,
        token_ids: &[usize],
        cache: &mut KvCache,
        output: HiddenOutput<'_>,
    ) -> Result<Tensor> {
        if token_ids.is_empty() {
            return Err(RuntimeError::InvalidInput(
                "Qwen3 forward requires at least one token".to_owned(),
            ));
        }
        let current_length = cache.validate_layout(
            self.config.num_hidden_layers,
            self.config.num_key_value_heads,
            self.config.effective_head_dim(),
        )?;
        let requested_length = current_length.checked_add(token_ids.len()).ok_or_else(|| {
            RuntimeError::InvalidInput("Qwen3 sequence length overflows usize".to_owned())
        })?;
        if requested_length > self.config.max_position_embeddings {
            return Err(RuntimeError::InvalidInput(
                "input exceeds Qwen3 max_position_embeddings".to_owned(),
            ));
        }
        let mut request = [DecodeBatchItem {
            tokens: token_ids,
            cache,
        }];
        self.forward_hidden(token_ids, &mut request, output)
    }

    pub fn forward_batch(&self, batch: &mut [DecodeBatchItem<'_>]) -> Vec<Result<Tensor>> {
        let limits = DenseBatchLimits {
            vocab_size: self.config.vocab_size,
            max_positions: self.config.max_position_embeddings,
            layers: self.layers.len(),
            key_value_heads: self.config.num_key_value_heads,
            head_dim: self.config.effective_head_dim(),
        };
        limits.run(batch, |tokens, requests| {
            let hidden = self.forward_hidden(tokens, requests, HiddenOutput::Last)?;
            self.project_logits(&hidden)
        })
    }

    fn forward_hidden(
        &self,
        token_ids: &[usize],
        batch: &mut [DecodeBatchItem<'_>],
        output: HiddenOutput<'_>,
    ) -> Result<Tensor> {
        let attention = self.block_attention().prepare(batch, token_ids.len())?;
        let last = matches!(output, HiddenOutput::Last);
        let select = (last || matches!(output, HiddenOutput::Cache))
            && token_ids.len() > batch.len()
            && self
                .layers
                .last()
                .is_some_and(|layer| layer.can_select_rows(&self.backend));
        // Keep mixed/adapted projections, compact cache balancing, observers
        // and multi-request batches on their existing attention paths.
        let kv_only = select
            && matches!(output, HiddenOutput::Cache)
            && matches!(batch, [item] if item.cache.storage() == KvStorage::F32)
            && self.layers.last().is_some_and(|layer| {
                layer.same_panel_type(&[&layer.q_proj, &layer.k_proj, &layer.v_proj])
                    && self.backend.supports_kv_only_prefill(layer.o_proj.dtype())
            });
        let mut observer = match output {
            HiddenOutput::Observe(observer) => Some(observer),
            _ => None,
        };
        self.backend.with_forward_backend(|backend| {
            let mut hidden = backend.embedding(&self.embedding, token_ids)?;
            for (index, layer) in self.layers.iter().enumerate() {
                if kv_only && index + 1 == self.layers.len() {
                    if let Some(tables) = &attention.prepared_rope {
                        layer.append_final_kv(
                            backend,
                            &self.config,
                            &hidden,
                            tables,
                            index,
                            batch,
                        )?;
                        // HiddenOutput::Cache discards the hidden state.
                        break;
                    }
                }
                hidden = layer.forward(
                    backend,
                    &self.config,
                    LayerInput {
                        hidden: &hidden,
                        select_last: select && index + 1 == self.layers.len(),
                    },
                    ProjectionTrace {
                        layer: index,
                        observer: &mut observer,
                    },
                    &attention,
                    batch,
                )?;
            }
            if last && !select {
                last_hidden_rows(&hidden, batch)
            } else {
                Ok(hidden)
            }
        })
    }

    fn project_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        let hidden = timed("final_rms", || {
            self.backend
                .rms_norm(hidden, &self.final_norm, self.config.rms_norm_eps)
        })?;
        let logits = timed("lm_head", || self.backend.matmul(&hidden, &self.lm_head))?;
        match &self.lora_head {
            Some(adapter) => adapter.add_to(&self.backend, &hidden, logits),
            None => Ok(logits),
        }
    }
}

fn expect_shape(tensor: &Tensor, expected: &[usize], name: &str) -> Result<()> {
    if tensor.shape().dims() != expected {
        return Err(RuntimeError::InvalidInput(format!(
            "Qwen3 {name} has shape {:?}, expected {expected:?}",
            tensor.shape().dims()
        )));
    }
    if tensor.dtype() != quantinfer_core::DType::F32 {
        return Err(RuntimeError::InvalidInput(format!(
            "Qwen3 {name} must use F32 for the reference runtime"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests;

mod loader;

mod blocks;
