//! GGUF loading and metadata decoding for Llama.

use quantinfer_format::{GgmlType, GgufReader, GgufValue};
use quantinfer_model::{LlamaAdapter, LlamaConfig, ModelSpec, TensorRole};

use crate::ggml::{load_ggml_as_float, load_ggml_matrix};
use crate::linear::{
    load_linear_for_backend, load_native_float, transpose_matrix, try_shared_lm_head,
};
use crate::storage::dense_storage_name;
use crate::{Result, RuntimeError};

use super::{expect_shape, LlamaLayerWeights, LlamaModel};

impl<B: quantinfer_kernel::KernelBackend> LlamaModel<B> {
    pub fn spec_from_gguf(reader: &GgufReader) -> Result<ModelSpec> {
        LlamaAdapter::new(
            config_from_gguf(reader, uses_ggml_layout(reader)?)?,
            "llama",
        )
        .map(|adapter| adapter.spec().clone())
        .map_err(RuntimeError::InvalidInput)
    }

    pub fn from_gguf(backend: B, reader: &GgufReader) -> Result<Self> {
        let crate::model::DenseWeights {
            config,
            embedding,
            layers,
            final_norm,
            lm_head,
        } = Self::read_weights(&backend, reader)?;
        let layers = layers.collect::<Result<Vec<_>>>()?;
        Self::new(config, backend, embedding, layers, final_norm, lm_head)
    }

    /// Execute token zero, discarding each layer after it runs.
    pub fn probe_gguf(backend: &B, reader: &GgufReader) -> Result<quantinfer_core::Tensor> {
        let weights = Self::read_weights(backend, reader)?;
        let config = &weights.config;
        let attention = crate::batch::DenseAttention {
            query_heads: config.num_attention_heads,
            key_value_heads: config.num_key_value_heads(),
            head_dim: config.effective_head_dim(),
            prepared_rope: None,
            rope_theta: config.rope_theta,
        };
        let epsilon = config.rms_norm_eps;
        weights.probe(
            backend,
            attention,
            epsilon,
            &Self::spec_from_gguf(reader)?,
            |layer, config, hidden, trace, attention, batch| {
                layer.validate(config)?;
                layer.forward(backend, config, hidden, trace, attention, batch)
            },
        )
    }

    fn read_weights<'a>(
        backend: &'a B,
        reader: &'a GgufReader,
    ) -> Result<
        crate::model::DenseWeights<
            LlamaConfig,
            impl Iterator<Item = Result<LlamaLayerWeights>> + 'a,
        >,
    > {
        if let Some(manifest) = reader.embedded_manifest() {
            reader.validate_manifest(manifest)?;
            crate::validate_manifest_for_backend(manifest, backend)?;
        }
        let ggml_layout = uses_ggml_layout(reader)?;
        let adapter = LlamaAdapter::new(config_from_gguf(reader, ggml_layout)?, "llama")
            .map_err(RuntimeError::InvalidInput)?;
        let config = adapter.config().clone();
        let spec = adapter.spec().clone();
        let embedding_name = crate::tensor_source(&spec, TensorRole::TokenEmbedding, None)?;
        let mut embedding = if ggml_layout {
            load_ggml_as_float(reader, &embedding_name)?
        } else {
            load_native_float(reader, &embedding_name)?
        };
        if ggml_layout {
            expect_shape(
                &embedding,
                &[config.hidden_size, config.vocab_size],
                "GGML embedding",
            )?;
            embedding = embedding.into_shape(spec.embedding.shape.clone())?;
        }
        let final_norm_name = crate::tensor_source(&spec, TensorRole::FinalNormalization, None)?;
        let final_norm = reader.tensor_f32(&final_norm_name)?;
        let head_name = crate::lm_head_source(&spec)?;
        let shared = if (spec.embedding.tied_lm_head || ggml_layout)
            && backend.supports_shared_transposed_f32()
        {
            try_shared_lm_head(
                reader,
                &head_name,
                &mut embedding,
                spec.embedding.tied_lm_head,
            )?
        } else {
            None
        };
        let lm_head = if let Some(head) = shared {
            if backend.supports_tied_bf16() {
                embedding.try_tied_bf16().unwrap_or(head)
            } else {
                head
            }
        } else {
            match reader.tensor_info(&head_name) {
                Ok(_) if ggml_layout => load_ggml_matrix(reader, &head_name, None)?,
                Ok(info)
                    if matches!(info.dtype, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) =>
                {
                    load_native_float(reader, &head_name)?
                }
                Ok(_) => {
                    return Err(RuntimeError::InvalidInput(format!(
                        "Llama LM head {head_name} must be floating point"
                    )))
                }
                Err(_) if spec.embedding.tied_lm_head => transpose_matrix(&embedding)?,
                Err(error) => return Err(error.into()),
            }
        };
        let model_config = config.clone();
        let layers = (0..spec.layers.len()).map(move |index| {
            let layer = &spec.layers[index];
            let name = |role| crate::tensor_source(&spec, role, Some(layer.index));
            let float = |role| Ok::<_, RuntimeError>(reader.tensor_f32(&name(role)?)?);
            let linear = |role| {
                let name = name(role)?;
                let heads = match role {
                    TensorRole::QueryProjection => Some(config.num_attention_heads),
                    TensorRole::KeyProjection => Some(config.num_key_value_heads()),
                    _ => None,
                };
                load_linear_for_backend(
                    reader,
                    &name,
                    backend,
                    if ggml_layout { heads } else { None },
                )
            };
            Ok(LlamaLayerWeights {
                input_layernorm: float(TensorRole::InputNormalization)?,
                q_proj: linear(TensorRole::QueryProjection)?,
                k_proj: linear(TensorRole::KeyProjection)?,
                v_proj: linear(TensorRole::ValueProjection)?,
                o_proj: linear(TensorRole::OutputProjection)?,
                post_attention_layernorm: float(TensorRole::PostAttentionNormalization)?,
                gate_proj: linear(TensorRole::GateProjection)?,
                up_proj: linear(TensorRole::UpProjection)?,
                down_proj: linear(TensorRole::DownProjection)?,
            })
        });
        Ok(crate::model::DenseWeights {
            config: model_config,
            embedding,
            layers,
            final_norm,
            lm_head,
        })
    }
}

pub fn uses_ggml_layout(reader: &GgufReader) -> Result<bool> {
    Ok(reader.uses_ggml_output_rows()?)
}

fn config_from_gguf(reader: &GgufReader, ggml_layout: bool) -> Result<LlamaConfig> {
    if let Some(manifest) = reader.embedded_manifest() {
        crate::validate_manifest_for_runtime(manifest)?;
    }
    let embedding_name = dense_storage_name(TensorRole::TokenEmbedding, None);
    let embedding = reader.tensor_info(&embedding_name)?;
    let (hidden_axis, vocab_axis) = if ggml_layout { (0, 1) } else { (1, 0) };
    let vocab_size = metadata_usize(reader, "llama.vocab_size")?
        .unwrap_or_else(|| embedding.shape.get(vocab_axis).copied().unwrap_or_default());
    let hidden_size = metadata_usize(reader, "llama.embedding_length")?.unwrap_or_else(|| {
        embedding
            .shape
            .get(hidden_axis)
            .copied()
            .unwrap_or_default()
    });
    let num_hidden_layers = required_metadata_usize(reader, "llama.block_count")?;
    let num_attention_heads = required_metadata_usize(reader, "llama.attention.head_count")?;
    let num_key_value_heads = metadata_usize(reader, "llama.attention.head_count_kv")?;
    let intermediate_size = metadata_usize(reader, "llama.feed_forward_length")?.or_else(|| {
        reader
            .tensor_info(&dense_storage_name(TensorRole::GateProjection, Some(0)))
            .ok()
            .and_then(|info| info.shape.get(1).copied())
    });
    let intermediate_size = intermediate_size.ok_or_else(|| {
        RuntimeError::InvalidInput("GGUF is missing llama.feed_forward_length".to_owned())
    })?;
    let max_position_embeddings = metadata_usize(reader, "llama.context_length")?.unwrap_or(2048);
    let mut head_dim = metadata_usize(reader, "llama.attention.head_dim")?;
    if ggml_layout && head_dim.is_none() {
        head_dim = metadata_usize(reader, "llama.attention.key_length")?;
    }
    let rms_norm_eps =
        metadata_f32(reader, "llama.attention.layer_norm_rms_epsilon")?.unwrap_or(1e-5);
    let rope_theta = metadata_f32(reader, "llama.rope.freq_base")?.unwrap_or(10_000.0);
    let lm_head_name = dense_storage_name(TensorRole::LmHead, None);
    let tie_word_embeddings = metadata_bool(reader, "llama.tie_word_embeddings")?
        .unwrap_or_else(|| ggml_layout && reader.tensor_info(&lm_head_name).is_err());
    let config = LlamaConfig {
        vocab_size,
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        rms_norm_eps,
        rope_theta,
        max_position_embeddings,
        tie_word_embeddings,
        architectures: Vec::new(),
    };
    config.validate().map_err(RuntimeError::InvalidInput)?;
    // Storage dimension order does not change the model's attention semantics.
    for key in ["llama.rope.dimension_count", "llama.attention.value_length"] {
        if metadata_usize(reader, key)?.is_some_and(|value| value != config.effective_head_dim()) {
            return Err(RuntimeError::InvalidInput(format!(
                "unsupported model metadata {key}"
            )));
        }
    }
    if reader
        .metadata_value("llama.rope.scaling.type")?
        .is_some_and(|value| !matches!(value, GgufValue::String(kind) if kind == "none"))
    {
        return Err(RuntimeError::InvalidInput(
            "custom RoPE scaling is unsupported".to_owned(),
        ));
    }
    if metadata_usize(reader, "llama.attention.sliding_window")?.is_some_and(|size| size != 0) {
        return Err(RuntimeError::InvalidInput(
            "Llama sliding-window attention is unsupported".to_owned(),
        ));
    }
    Ok(config)
}

fn required_metadata_usize(reader: &GgufReader, key: &str) -> Result<usize> {
    metadata_usize(reader, key)?.ok_or_else(|| {
        RuntimeError::InvalidInput(format!("GGUF is missing required metadata {key}"))
    })
}

fn metadata_usize(reader: &GgufReader, key: &str) -> Result<Option<usize>> {
    let Some(value) = reader.metadata_value(key)? else {
        return Ok(None);
    };
    let value = match value {
        GgufValue::U32(value) => *value as usize,
        GgufValue::U64(value) => usize::try_from(*value).map_err(|_| {
            RuntimeError::InvalidInput(format!("GGUF metadata {key} overflows usize"))
        })?,
        GgufValue::I32(value) if *value >= 0 => *value as usize,
        GgufValue::I64(value) if *value >= 0 => usize::try_from(*value).map_err(|_| {
            RuntimeError::InvalidInput(format!("GGUF metadata {key} overflows usize"))
        })?,
        _ => {
            return Err(RuntimeError::InvalidInput(format!(
                "GGUF metadata {key} must be an unsigned integer"
            )))
        }
    };
    Ok(Some(value))
}

fn metadata_f32(reader: &GgufReader, key: &str) -> Result<Option<f32>> {
    let Some(value) = reader.metadata_value(key)? else {
        return Ok(None);
    };
    match value {
        GgufValue::F32(value) => Ok(Some(*value)),
        GgufValue::F64(value) => Ok(Some(*value as f32)),
        GgufValue::U32(value) => Ok(Some(*value as f32)),
        GgufValue::U64(value) => Ok(Some(*value as f32)),
        _ => Err(RuntimeError::InvalidInput(format!(
            "GGUF metadata {key} must be a number"
        ))),
    }
}

fn metadata_bool(reader: &GgufReader, key: &str) -> Result<Option<bool>> {
    let Some(value) = reader.metadata_value(key)? else {
        return Ok(None);
    };
    match value {
        GgufValue::Bool(value) => Ok(Some(*value)),
        _ => Err(RuntimeError::InvalidInput(format!(
            "GGUF metadata {key} must be a boolean"
        ))),
    }
}
