//! Shared CPU model and artifact loading.

use std::fs;
use std::path::{Path, PathBuf};

use quantinfer_core::Tensor;
use quantinfer_format::{GgufReader, GgufValue, ModelManifest, ModelPackage};
use quantinfer_kernel::KernelBackend;
use quantinfer_model::ModelSpec;
use quantinfer_runtime::{
    DecodeBatchItem, DecoderModel, InferenceProfile, KvCache, LlamaModel, LoraAdapter,
    ProjectionObserver, Qwen3Model, Result, RuntimeError,
};
use quantinfer_tokenizer::GgufBpeTokenizer;

use super::{resolve_backend, resolve_profiled_backend, CpuScalar};

pub enum DenseModel<B> {
    Qwen3(Qwen3Model<B>),
    Llama(LlamaModel<B>),
}

pub type CpuModel = DenseModel<CpuScalar>;

impl DenseModel<CpuScalar> {
    pub fn spec_from_gguf(
        reader: &GgufReader,
        manifest: Option<&ModelManifest>,
    ) -> Result<ModelSpec> {
        match model_architecture(reader, manifest)? {
            "qwen3" => Qwen3Model::<CpuScalar>::spec_from_gguf(reader),
            "llama" => LlamaModel::<CpuScalar>::spec_from_gguf(reader),
            other => Err(RuntimeError::InvalidInput(format!(
                "unsupported GGUF architecture {other}"
            ))),
        }
    }

    pub fn from_gguf(
        reader: &GgufReader,
        manifest: Option<&ModelManifest>,
        profile: Option<&InferenceProfile>,
    ) -> Result<Self> {
        let architecture = model_architecture(reader, manifest)?;
        let manifest = manifest.or(reader.embedded_manifest());
        let backend = if let Some(profile) = profile {
            let manifest = manifest.ok_or_else(|| {
                RuntimeError::InvalidInput("inference profiles require a model manifest".to_owned())
            })?;
            resolve_profiled_backend(reader, manifest, profile)
        } else {
            resolve_backend(reader, manifest)
        }
        .map_err(|error| {
            RuntimeError::InvalidInput(format!("cannot resolve CPU execution provider: {error}"))
        })?;
        Self::load(backend, reader, architecture)
    }
}

impl<B: KernelBackend> DenseModel<B> {
    pub fn with_backend(
        backend: B,
        reader: &GgufReader,
        manifest: Option<&ModelManifest>,
    ) -> Result<Self> {
        if let Some(manifest) = manifest.or(reader.embedded_manifest()) {
            quantinfer_runtime::validate_manifest_for_backend(manifest, &backend)?;
        }
        let architecture = model_architecture(reader, manifest)?;
        Self::load(backend, reader, architecture)
    }

    fn load(backend: B, reader: &GgufReader, architecture: &str) -> Result<Self> {
        match architecture {
            "qwen3" => Qwen3Model::from_gguf(backend, reader)
                .map(Self::Qwen3)
                .map_err(|error| {
                    RuntimeError::InvalidInput(format!("cannot load Qwen3 model: {error}"))
                }),
            "llama" => LlamaModel::from_gguf(backend, reader)
                .map(Self::Llama)
                .map_err(|error| {
                    RuntimeError::InvalidInput(format!("cannot load Llama model: {error}"))
                }),
            other => Err(RuntimeError::InvalidInput(format!(
                "unsupported GGUF architecture {other}"
            ))),
        }
    }

    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Qwen3(model) => model.config.vocab_size,
            Self::Llama(model) => model.config.vocab_size,
        }
    }

    pub fn max_position_embeddings(&self) -> usize {
        match self {
            Self::Qwen3(model) => model.config.max_position_embeddings,
            Self::Llama(model) => model.config.max_position_embeddings,
        }
    }

    pub fn observe_projections(
        &self,
        token_ids: &[usize],
        cache: &mut KvCache,
        observer: &mut dyn ProjectionObserver,
    ) -> Result<()> {
        match self {
            Self::Qwen3(model) => model.observe_projections(token_ids, cache, observer),
            Self::Llama(model) => model.observe_projections(token_ids, cache, observer),
        }
    }

    pub fn attach_lora(&mut self, adapter: LoraAdapter) -> Result<()> {
        match self {
            Self::Qwen3(model) => model.attach_lora(adapter),
            Self::Llama(model) => model.attach_lora(adapter),
        }
    }

    /// Evaluate the actual attention component from normalized activations.
    pub fn forward_attention_block(
        &self,
        layer: usize,
        input: &Tensor,
        cache: &mut KvCache,
        observer: Option<&mut dyn ProjectionObserver>,
    ) -> Result<Tensor> {
        match self {
            Self::Qwen3(model) => model.forward_attention_block(layer, input, cache, observer),
            Self::Llama(model) => model.forward_attention_block(layer, input, cache, observer),
        }
    }

    /// Evaluate the actual SwiGLU component from normalized activations.
    pub fn forward_feed_forward_block(
        &self,
        layer: usize,
        input: &Tensor,
        observer: Option<&mut dyn ProjectionObserver>,
    ) -> Result<Tensor> {
        match self {
            Self::Qwen3(model) => model.forward_feed_forward_block(layer, input, observer),
            Self::Llama(model) => model.forward_feed_forward_block(layer, input, observer),
        }
    }

    pub fn new_cache(&self, context_length: usize) -> Result<KvCache> {
        if context_length > self.max_position_embeddings() {
            return Err(RuntimeError::InvalidInput(
                "requested context exceeds model capacity".to_owned(),
            ));
        }
        let (layers, heads, head_dim) = match self {
            Self::Qwen3(model) => (
                model.config.num_hidden_layers,
                model.config.num_key_value_heads,
                model.config.effective_head_dim(),
            ),
            Self::Llama(model) => (
                model.config.num_hidden_layers,
                model.config.num_key_value_heads(),
                model.config.effective_head_dim(),
            ),
        };
        KvCache::new(layers, context_length, heads, head_dim)
    }
}

impl<B: KernelBackend> DecoderModel for DenseModel<B> {
    fn forward(&self, token_ids: &[usize], cache: &mut KvCache) -> Result<Tensor> {
        match self {
            Self::Qwen3(model) => model.forward(token_ids, cache),
            Self::Llama(model) => model.forward(token_ids, cache),
        }
    }

    fn forward_last(&self, token_ids: &[usize], cache: &mut KvCache) -> Result<Tensor> {
        match self {
            Self::Qwen3(model) => model.forward_last(token_ids, cache),
            Self::Llama(model) => model.forward_last(token_ids, cache),
        }
    }

    fn prefill_cache(&self, token_ids: &[usize], cache: &mut KvCache) -> Result<()> {
        match self {
            Self::Qwen3(model) => model.prefill_cache(token_ids, cache),
            Self::Llama(model) => model.prefill_cache(token_ids, cache),
        }
    }

    fn prefill_last(
        &self,
        token_ids: &[usize],
        cache: &mut KvCache,
        chunk_size: usize,
    ) -> Result<Tensor> {
        match self {
            Self::Qwen3(model) => model.prefill_last(token_ids, cache, chunk_size),
            Self::Llama(model) => model.prefill_last(token_ids, cache, chunk_size),
        }
    }

    fn forward_batch(&self, batch: &mut [DecodeBatchItem<'_>]) -> Vec<Result<Tensor>> {
        match self {
            Self::Qwen3(model) => model.forward_batch(batch),
            Self::Llama(model) => model.forward_batch(batch),
        }
    }
}

pub fn model_architecture<'a>(
    reader: &'a GgufReader,
    manifest: Option<&'a ModelManifest>,
) -> Result<&'a str> {
    if let Some(manifest) = manifest {
        quantinfer_runtime::validate_manifest_for_runtime(manifest).map_err(|error| {
            RuntimeError::InvalidInput(format!("invalid model manifest: {error}"))
        })?;
    }
    let archive_architecture = match reader.metadata_value("general.architecture")? {
        Some(GgufValue::String(value)) => Some(value.as_str()),
        Some(_) => {
            return Err(RuntimeError::InvalidInput(
                "GGUF general.architecture must be a string".to_owned(),
            ))
        }
        None => reader
            .embedded_manifest()
            .map(|manifest| manifest.architecture.as_str()),
    };
    match manifest {
        Some(manifest) => {
            if archive_architecture
                .is_some_and(|architecture| architecture != manifest.architecture)
            {
                return Err(RuntimeError::InvalidInput(format!(
                    "model package architecture {} disagrees with the tensor file",
                    manifest.architecture
                )));
            }
            Ok(&manifest.architecture)
        }
        None => archive_architecture.ok_or_else(|| {
            RuntimeError::InvalidInput(
                "model architecture is missing; provide a manifest or GGUF general.architecture"
                    .to_owned(),
            )
        }),
    }
}

pub enum ModelSource {
    Package(Box<ModelPackage>),
    QifPackage(PathBuf),
    Gguf(PathBuf),
}

impl ModelSource {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if path.is_dir() {
            if path.join("qif.json").exists() {
                if path.join("manifest.json").exists() {
                    return Err(RuntimeError::InvalidInput(
                        "ambiguous model directory contains both qif.json and manifest.json".into(),
                    ));
                }
                return Ok(Self::QifPackage(path.to_path_buf()));
            }
            ModelPackage::open(path)
                .map(|package| Self::Package(Box::new(package)))
                .map_err(|error| {
                    RuntimeError::InvalidInput(format!(
                        "cannot open model package {}: {error}",
                        path.display()
                    ))
                })
        } else {
            Ok(Self::Gguf(path.to_path_buf()))
        }
    }

    pub fn package(&self) -> Option<&ModelPackage> {
        match self {
            Self::Package(package) => Some(package),
            Self::Gguf(_) | Self::QifPackage(_) => None,
        }
    }

    pub fn open_reader(&self, budget: Option<usize>) -> Result<GgufReader> {
        match self {
            Self::Package(package) => {
                let mut declared_models = package
                    .manifest
                    .checksums
                    .keys()
                    .filter(|name| name.ends_with(".gguf") || name.ends_with(".qif"))
                    .map(String::as_str)
                    .collect::<Vec<_>>();
                if declared_models.len() > 1 {
                    return Err(RuntimeError::InvalidInput(
                        "model package declares multiple GGUF/QIF artifacts; select one explicitly"
                            .to_owned(),
                    ));
                }
                let model_name = declared_models
                    .pop()
                    .or_else(|| {
                        package
                            .root()
                            .join("model.gguf")
                            .exists()
                            .then_some("model.gguf")
                    })
                    .ok_or_else(|| {
                        RuntimeError::InvalidInput(
                            "model package manifest does not identify a GGUF or QIF file"
                                .to_owned(),
                        )
                    })?;
                let model_path = package
                    .artifact_path(model_name)
                    .map_err(|error| RuntimeError::InvalidInput(error.to_string()))?;
                check_file_budget(&model_path, budget)?;
                let bytes = package.read_verified(model_name).map_err(|error| {
                    RuntimeError::InvalidInput(format!(
                        "cannot verify model package tensor file: {error}"
                    ))
                })?;
                GgufReader::open_artifact_with_memory_budget(bytes, budget).map_err(|error| {
                    RuntimeError::InvalidInput(format!("cannot parse packaged model: {error}"))
                })
            }
            Self::Gguf(path) | Self::QifPackage(path) => {
                GgufReader::open_path_with_memory_budget(path, budget).map_err(|error| {
                    RuntimeError::InvalidInput(format!("cannot parse model: {error}"))
                })
            }
        }
    }
}

fn check_file_budget(path: &Path, budget: Option<usize>) -> Result<()> {
    if let Some(budget) = budget {
        let file_size = fs::metadata(path)
            .map_err(|error| {
                RuntimeError::InvalidInput(format!("cannot stat {}: {error}", path.display()))
            })?
            .len();
        if file_size > budget as u64 {
            return Err(RuntimeError::InvalidInput(format!(
                "memory budget check failed: model file is {file_size} bytes, budget is {budget}"
            )));
        }
    }
    Ok(())
}

/// Resolve the complete stop set without allocating the BPE tables.
pub fn load_eos_token_ids(reader: &GgufReader) -> Result<Vec<usize>> {
    let primary = metadata_usize(reader, "tokenizer.ggml.eos_token_id")?;
    let mut ids: Vec<_> = primary.into_iter().collect();
    if let Some(data) = reader.metadata_value("quantinfer.generation.eos_token_ids")? {
        let GgufValue::Array(values) = data else {
            return Err(RuntimeError::InvalidInput("invalid EOS list".into()));
        };
        for entry in values {
            let GgufValue::U32(value) = entry else {
                return Err(RuntimeError::InvalidInput("invalid EOS ID".into()));
            };
            if !ids.contains(&(*value as usize)) {
                ids.push(*value as usize);
            }
        }
    } else if primary == Some(151645)
        && metadata_string_optional(reader, "general.architecture")?.as_deref() == Some("qwen3")
        && matches!(reader.metadata_value("tokenizer.ggml.tokens")?, Some(GgufValue::Array(tokens)) if matches!(tokens.get(151643), Some(GgufValue::String(v)) if v=="<|endoftext|>")
        && matches!(tokens.get(151645), Some(GgufValue::String(v)) if v=="<|im_end|>"))
    {
        // Older Qwen3 artifacts only carried the tokenizer's primary EOS.
        ids.push(151643);
    }
    Ok(ids)
}

pub fn load_gguf_tokenizer(reader: &GgufReader) -> Result<GgufBpeTokenizer> {
    let tokens = metadata_string_array(reader, "tokenizer.ggml.tokens")?;
    let merges = metadata_string_array_or_empty(reader, "tokenizer.ggml.merges")?;
    let mut pre_tokenizer = metadata_string_optional(reader, "tokenizer.ggml.pre")?;
    if pre_tokenizer.is_none()
        && metadata_string_optional(reader, "general.architecture")?.as_deref() == Some("qwen3")
    {
        pre_tokenizer = Some("qwen2".into());
    }
    let bos_token_id = metadata_usize(reader, "tokenizer.ggml.bos_token_id")?;
    let eos_token_id = metadata_usize(reader, "tokenizer.ggml.eos_token_id")?;
    let tokenizer = GgufBpeTokenizer::new_with_pre(
        tokens,
        &merges,
        bos_token_id,
        eos_token_id,
        pre_tokenizer.as_deref(),
    )
    .map_err(|error| RuntimeError::InvalidInput(format!("cannot build GGUF tokenizer: {error}")))?;
    let Some(types) = reader.metadata_value("tokenizer.ggml.token_type")? else {
        return Ok(tokenizer);
    };
    let GgufValue::Array(types) = types else {
        return Err(RuntimeError::InvalidInput(
            "expected token type array".into(),
        ));
    };
    let kinds = types
        .iter()
        .map(|v| match v {
            GgufValue::I32(n) => Ok(*n),
            GgufValue::U32(n) if *n <= i32::MAX as u32 => Ok(*n as i32),
            _ => Err(RuntimeError::InvalidInput("invalid token type".into())),
        })
        .collect::<Result<Vec<_>>>()?;
    tokenizer
        .with_token_types(&kinds)
        .map_err(|e| RuntimeError::InvalidInput(e.to_string()))
}

fn metadata_string_array(reader: &GgufReader, key: &str) -> Result<Vec<String>> {
    let value = reader.metadata_value(key)?.ok_or_else(|| {
        RuntimeError::InvalidInput(format!("GGUF is missing tokenizer metadata {key}"))
    })?;
    let invalid =
        || RuntimeError::InvalidInput(format!("GGUF metadata {key} must be an array of strings"));
    match value {
        GgufValue::Array(values) => values
            .iter()
            .map(|value| match value {
                GgufValue::String(value) => Ok(value.clone()),
                _ => Err(invalid()),
            })
            .collect(),
        _ => Err(invalid()),
    }
}

fn metadata_string_array_or_empty(reader: &GgufReader, key: &str) -> Result<Vec<String>> {
    if reader.metadata_value(key)?.is_some() {
        metadata_string_array(reader, key)
    } else {
        Ok(Vec::new())
    }
}

fn metadata_string_optional(reader: &GgufReader, key: &str) -> Result<Option<String>> {
    let Some(value) = reader.metadata_value(key)? else {
        return Ok(None);
    };
    match value {
        GgufValue::String(value) => Ok(Some(value.clone())),
        _ => Err(RuntimeError::InvalidInput(format!(
            "GGUF metadata {key} must be a string"
        ))),
    }
}

fn metadata_usize(reader: &GgufReader, key: &str) -> Result<Option<usize>> {
    let Some(value) = reader.metadata_value(key)? else {
        return Ok(None);
    };
    let overflow = |_| RuntimeError::InvalidInput(format!("GGUF metadata {key} overflows usize"));
    match value {
        GgufValue::U32(value) => Ok(Some(*value as usize)),
        GgufValue::U64(value) => usize::try_from(*value).map(Some).map_err(overflow),
        GgufValue::I32(value) if *value >= 0 => Ok(Some(*value as usize)),
        GgufValue::I64(value) if *value >= 0 => usize::try_from(*value).map(Some).map_err(overflow),
        _ => Err(RuntimeError::InvalidInput(format!(
            "GGUF metadata {key} must be an unsigned integer"
        ))),
    }
}

/// Check the CPU execution contract independently from container integrity.
pub fn verify_dense_model(path: &Path) -> Result<()> {
    let source = ModelSource::open(path)?;
    let reader = source.open_reader(None)?;
    let manifest = source
        .package()
        .map(|p| &p.manifest)
        .or(reader.embedded_manifest());
    let spec = CpuModel::spec_from_gguf(&reader, manifest)?;
    let backend = resolve_backend(&reader, manifest).map_err(|error| {
        RuntimeError::InvalidInput(format!("cannot resolve CPU execution provider: {error}"))
    })?;
    if load_eos_token_ids(&reader)?
        .iter()
        .any(|id| *id >= spec.vocabulary.size)
    {
        return Err(RuntimeError::InvalidInput(
            "model EOS ID exceeds vocabulary".into(),
        ));
    }
    if reader.metadata_value("tokenizer.ggml.tokens")?.is_some() {
        use quantinfer_tokenizer::Tokenizer;
        let tokenizer = load_gguf_tokenizer(&reader)?;
        if tokenizer.vocab_size() > spec.vocabulary.size {
            return Err(RuntimeError::InvalidInput(
                "tokenizer exceeds model vocabulary".into(),
            ));
        }
    }
    super::load_chat_template(&reader)?;
    let logits = match model_architecture(&reader, manifest)? {
        "llama" => LlamaModel::probe_gguf(&backend, &reader)?,
        "qwen3" => Qwen3Model::probe_gguf(&backend, &reader)?,
        other => {
            return Err(RuntimeError::InvalidInput(format!(
                "unsupported architecture {other}"
            )))
        }
    };
    if logits.shape().dims() != [1, spec.vocabulary.size]
        || !logits.as_f32()?.iter().all(|v| v.is_finite())
    {
        return Err(RuntimeError::InvalidInput(
            "invalid model probe logits".into(),
        ));
    }
    Ok(())
}
