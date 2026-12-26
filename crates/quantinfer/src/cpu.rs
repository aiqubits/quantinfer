use std::mem::size_of;

pub use quantinfer_backend_cpu::{CpuIsa, CpuKernelInfo, CpuRuntimeConfig, CpuScalar};
use quantinfer_core::{
    DType, PackedQ4_0Block, Q4KBlock, Q5KBlock, Q6KBlock, Q8_0Block, QuantizationScheme,
    OUTPUT_ROWS_LAYOUT, Q4_0_BLOCK_SIZE, Q4_K_BLOCK_SIZE, Q8_0_BLOCK_SIZE,
};
use quantinfer_format::{GgmlType, GgufReader, ModelManifest};
use quantinfer_model::{ModelSpec, TensorRole};
use quantinfer_runtime::{
    ExecutionRequest, ExecutionResolver, InferenceProfile, KvStorage, MemoryPlan, Operation,
    Result, RuntimeError,
};

mod chat;
mod model;

pub use chat::load_chat_template;
pub use model::{
    load_eos_token_ids, load_gguf_tokenizer, model_architecture, verify_dense_model, CpuModel,
    DenseModel, ModelSource,
};

/// Select a CPU kernel that supports the weight types recorded in a GGUF.
pub fn resolve_backend(reader: &GgufReader, manifest: Option<&ModelManifest>) -> Result<CpuScalar> {
    resolve_backend_impl(reader, manifest, None)
}

pub fn resolve_profiled_backend(
    reader: &GgufReader,
    manifest: &ModelManifest,
    profile: &InferenceProfile,
) -> Result<CpuScalar> {
    resolve_backend_impl(reader, Some(manifest), Some(profile))
}

fn resolve_backend_impl(
    reader: &GgufReader,
    manifest: Option<&ModelManifest>,
    profile: Option<&InferenceProfile>,
) -> Result<CpuScalar> {
    let manifest = manifest.or(reader.embedded_manifest());
    let resolver = ExecutionResolver::with_default_cpu();
    let mut request = ExecutionRequest::cpu(DType::F32, QuantizationScheme::None);
    let _architecture = model_architecture(reader, manifest)?;
    let ggml_layout = reader.uses_ggml_output_rows()?;
    request.tensor_layout = "row_major".to_owned();
    request.operation = Some(Operation::Matmul);
    if let Some(manifest) = manifest {
        reader.validate_manifest(manifest)?;
        request.head_dimension = manifest.kernel_requirements.head_dimension;
        request.maximum_sequence_length = manifest.kernel_requirements.maximum_sequence_length;
        request.alignment = manifest.kernel_requirements.alignment;
    }
    let mut plan = resolver.resolve(&request)?;
    if let Some(manifest) = manifest {
        for operation in quantinfer_runtime::required_manifest_operations(manifest)? {
            if operation == Operation::QuantizedMatmul {
                if !reader.tensors().iter().any(|tensor| {
                    !matches!(tensor.dtype, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
                }) {
                    return Err(RuntimeError::InvalidInput(
                        "required quantized_matmul has no quantized tensor dtype to resolve"
                            .to_owned(),
                    ));
                }
                // Concrete quantized dtypes are resolved in the tensor loop below.
                continue;
            }
            let required = resolver.resolve(&ExecutionRequest {
                operation: Some(operation),
                ..request.clone()
            })?;
            if required.provider_name != plan.provider_name {
                return Err(RuntimeError::InvalidInput(
                    "required operation needs an incompatible provider".to_owned(),
                ));
            }
        }
    }
    let mixed = manifest.is_some_and(|manifest| manifest.quantization == QuantizationScheme::Mixed);
    let mut mixed_plans = if mixed {
        vec![plan.clone()]
    } else {
        Vec::new()
    };
    let mut projection_schemes = usize::from(
        mixed
            && reader.tensors().iter().any(|tensor| {
                tensor.name.starts_with("blk.")
                    && tensor.shape.len() == 2
                    && matches!(tensor.dtype, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
            }),
    );

    let mut checked = Vec::new();
    for tensor in reader.tensors() {
        if ggml_layout && ggml_float_weight(&tensor.name) {
            continue;
        }
        let output_rows =
            tensor.shape.len() == 2 && reader.matrix_uses_output_rows(&tensor.name)?;
        if checked.contains(&(tensor.dtype, output_rows)) {
            continue;
        }
        let first_dtype = !checked.iter().any(|(dtype, _)| *dtype == tensor.dtype);
        checked.push((tensor.dtype, output_rows));
        let (dtype, scheme, block_size) = match tensor.dtype {
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => continue,
            GgmlType::Q8_0 => (DType::Q8_0, QuantizationScheme::Q8_0, Q8_0_BLOCK_SIZE),
            GgmlType::Q4_0 => (DType::Q4_0, QuantizationScheme::Q4_0, Q4_0_BLOCK_SIZE),
            GgmlType::Q4_K => (DType::Q4_K, QuantizationScheme::Q4_K, Q4_K_BLOCK_SIZE),
            GgmlType::Q5_K => (DType::Q5_K, QuantizationScheme::Q5_K, Q4_K_BLOCK_SIZE),
            GgmlType::Q6_K => (DType::Q6_K, QuantizationScheme::Q6_K, Q4_K_BLOCK_SIZE),
        };
        request.dtype = dtype;
        request.quantization = scheme;
        request.operation = Some(Operation::QuantizedMatmul);
        request.alignment = Some(block_size);
        request.tensor_layout = if output_rows {
            OUTPUT_ROWS_LAYOUT
        } else {
            "row_major"
        }
        .to_owned();
        let quantized_plan = resolver.resolve(&request)?;
        if quantized_plan.provider_name != plan.provider_name {
            return Err(RuntimeError::InvalidInput(
                "model tensors require incompatible CPU providers".to_owned(),
            ));
        }
        if mixed {
            mixed_plans.push(quantized_plan);
            projection_schemes += usize::from(first_dtype);
        } else if manifest.is_some_and(|manifest| {
            manifest.quantization == scheme
                || (profile.is_some() && manifest.quantization == QuantizationScheme::None)
        }) {
            plan = quantized_plan;
        }
    }

    if let Some(manifest) = manifest {
        if mixed && projection_schemes < 2 {
            return Err(RuntimeError::InvalidInput(
                "mixed precision package requires multiple projection tensor schemes".to_owned(),
            ));
        }
        if !manifest.execution_variants.is_empty()
            && !manifest.execution_variants.iter().any(|variant| {
                variant.runtime_provider == plan.provider_name
                    && variant.kernel_provider == plan.kernel_provider_name
                    && variant.quantization == manifest.quantization
            })
        {
            return Err(RuntimeError::InvalidInput(format!(
                "model package {} has no compatible CPU execution variant",
                manifest.model_id
            )));
        }
        if let Some(profile) = profile {
            if mixed {
                profile.bind_mixed(manifest, &mixed_plans)?;
            } else {
                profile.bind(manifest, &plan)?;
            }
        }
    }
    if let Some(manifest) = manifest {
        quantinfer_runtime::validate_manifest_for_backend_id(
            manifest,
            Some(quantinfer_kernel::BackendId::Cpu),
        )?;
    }
    match plan.provider_name.as_str() {
        "cpu-scalar" => Ok(CpuScalar::with_config(CpuRuntimeConfig {
            threads: profile.map_or(1, |profile| profile.thread_count),
            ..CpuRuntimeConfig::default()
        })),
        provider => Err(RuntimeError::InvalidInput(format!(
            "CPU kernel factory is unavailable for provider {provider}"
        ))),
    }
}

fn ggml_float_weight(name: &str) -> bool {
    matches!(name, "token_embd.weight" | "output.weight")
}

/// Estimate the storage used by the CPU representation after GGUF decoding.
pub fn estimated_weight_bytes(reader: &GgufReader, spec: &ModelSpec) -> Result<usize> {
    let invalid = || RuntimeError::InvalidInput("CPU weight size overflows usize".to_owned());
    let mut bytes = 0usize;
    let ggml_layout = reader.uses_ggml_output_rows()?;
    for tensor in reader.tensors() {
        let elements = tensor
            .shape
            .iter()
            .try_fold(1usize, |product, dimension| product.checked_mul(*dimension))
            .ok_or_else(invalid)?;
        let (block_size, native_bytes) = match tensor.dtype {
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => (1, size_of::<f32>()),
            GgmlType::Q8_0 => (Q8_0_BLOCK_SIZE, size_of::<Q8_0Block>()),
            GgmlType::Q4_0 => (Q4_0_BLOCK_SIZE, size_of::<PackedQ4_0Block>()),
            GgmlType::Q4_K => (Q4_K_BLOCK_SIZE, size_of::<Q4KBlock>()),
            GgmlType::Q5_K => (Q4_K_BLOCK_SIZE, size_of::<Q5KBlock>()),
            GgmlType::Q6_K => (Q4_K_BLOCK_SIZE, size_of::<Q6KBlock>()),
        };
        let tensor_bytes = if ggml_layout && ggml_float_weight(&tensor.name) {
            elements.checked_mul(size_of::<f32>())
        } else {
            (elements / block_size).checked_mul(native_bytes)
        }
        .ok_or_else(invalid)?;
        bytes = bytes.checked_add(tensor_bytes).ok_or_else(invalid)?;
    }
    if spec.embedding.tied_lm_head && reader.tensor_info("output.weight").is_err() {
        let embedding = spec
            .tensor(TensorRole::TokenEmbedding, None)
            .ok_or_else(|| RuntimeError::InvalidInput("model has no embedding".to_owned()))?;
        let head_bytes = embedding
            .logical_shape
            .dims()
            .iter()
            .try_fold(size_of::<f32>(), |bytes, dimension| {
                bytes.checked_mul(*dimension)
            })
            .ok_or_else(invalid)?;
        bytes = bytes.checked_add(head_bytes).ok_or_else(invalid)?;
    }
    Ok(bytes)
}

/// Check estimated CPU weight loading and inference buffers against the budget.
pub fn validate_memory_budget(
    reader: &GgufReader,
    spec: &ModelSpec,
    context: usize,
    prefill_tokens: usize,
    budget: usize,
) -> Result<()> {
    validate_memory_budget_impl(reader, spec, context, prefill_tokens, budget, None)
}

/// Check last-position generation, with activation buffers sized for one prompt chunk.
pub fn validate_generation_memory_budget(
    reader: &GgufReader,
    spec: &ModelSpec,
    context: usize,
    prefill_tokens: usize,
    budget: usize,
) -> Result<()> {
    validate_memory_budget_impl(
        reader,
        spec,
        context,
        prefill_tokens,
        budget,
        Some(KvStorage::F32),
    )
}

/// Check a generation plan with explicit physical KV storage and decode scratch.
pub fn validate_generation_memory_budget_with_kv_storage(
    reader: &GgufReader,
    spec: &ModelSpec,
    context: usize,
    prefill_tokens: usize,
    budget: usize,
    storage: KvStorage,
) -> Result<()> {
    validate_memory_budget_impl(reader, spec, context, prefill_tokens, budget, Some(storage))
}

fn validate_memory_budget_impl(
    reader: &GgufReader,
    spec: &ModelSpec,
    context: usize,
    prefill_tokens: usize,
    budget: usize,
    generation_storage: Option<KvStorage>,
) -> Result<()> {
    let weights = estimated_weight_bytes(reader, spec)?;
    let ggml = reader.uses_ggml_output_rows()?;
    let overflow =
        || RuntimeError::InvalidInput("model loading memory size overflows usize".to_owned());
    let mut layout_workspace = 0;
    for tensor in reader
        .tensors()
        .iter()
        .filter(|tensor| tensor.shape.len() == 2)
    {
        let floating = matches!(tensor.dtype, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16);
        let needs_workspace = if ggml {
            // Some GGML weights coexist with a decoded or reordered copy.
            tensor.name != "token_embd.weight" || !floating
        } else {
            floating && reader.matrix_uses_output_rows(&tensor.name)?
        };
        if needs_workspace {
            let bytes = tensor.shape[0]
                .checked_mul(tensor.shape[1])
                .and_then(|elements| elements.checked_mul(size_of::<f32>()))
                .ok_or_else(overflow)?;
            layout_workspace = layout_workspace.max(bytes);
        }
    }
    let loading_bytes = reader
        .loading_memory_bytes()?
        .checked_add(weights)
        .and_then(|bytes| bytes.checked_add(layout_workspace))
        .ok_or_else(overflow)?;
    if loading_bytes > budget {
        return Err(RuntimeError::InvalidInput(format!(
            "the model loading estimate is {loading_bytes} bytes, budget is {budget}"
        )));
    }
    let plan = if let Some(storage) = generation_storage {
        MemoryPlan::for_dense_generation_with_kv_storage(
            spec,
            weights,
            context,
            prefill_tokens,
            storage,
        )?
    } else {
        MemoryPlan::for_dense_prefill(spec, weights, context, prefill_tokens)?
    };
    plan.ensure_budget(budget)
}

#[cfg(test)]
mod tests {
    use quantinfer_format::{
        ExecutionVariant, GgufReader, GgufWriter, ModelManifest, TensorManifest,
    };

    use super::*;

    #[test]
    fn selects_cpu_for_legacy_packages_and_checks_declared_variants() {
        let reader = GgufReader::open(GgufWriter::new().finish().unwrap()).unwrap();
        let mut manifest = ModelManifest::new("fixture", "qwen3");
        assert!(resolve_backend(&reader, Some(&manifest)).is_ok());
        manifest.execution_variants.push(ExecutionVariant {
            name: "accelerator".to_owned(),
            quantization: QuantizationScheme::None,
            dtype: "f32-accumulation".to_owned(),
            runtime_provider: "cuda".to_owned(),
            kernel_provider: "cuda".to_owned(),
        });
        assert!(resolve_backend(&reader, Some(&manifest)).is_err());
        assert!(resolve_backend(&reader, None).is_err());
    }

    #[test]
    fn binds_profile_to_the_manifest_variant_and_loaded_weight_scheme() {
        let mut writer = GgufWriter::new();
        let weights = quantinfer_core::QuantizedTensor::from_blocks(
            vec![32, 1],
            vec![Q8_0Block {
                scale: 0.5,
                values: [1; 32],
            }],
        )
        .unwrap();
        writer.add_q8_0_tensor("blk.0.attn_q.weight", &weights);
        let reader = GgufReader::open(writer.finish().unwrap()).unwrap();
        let mut manifest = ModelManifest::new("fixture", "qwen3");
        manifest.quantization = QuantizationScheme::Q8_0;
        manifest.tensors.push(TensorManifest {
            name: "blk.0.attn_q.weight".to_owned(),
            descriptor: quantinfer_core::TensorStorageDescriptor::quantized(
                DType::Q8_0,
                QuantizationScheme::Q8_0,
                quantinfer_core::Shape::from(vec![32, 1]),
                Q8_0_BLOCK_SIZE,
            )
            .unwrap(),
            checksum_sha256: None,
        });
        manifest.execution_variants.push(ExecutionVariant {
            name: "q8-cpu".to_owned(),
            quantization: QuantizationScheme::Q8_0,
            dtype: "f32-accumulation".to_owned(),
            runtime_provider: "cpu-scalar".to_owned(),
            kernel_provider: "cpu-scalar".to_owned(),
        });
        let empty_reader = GgufReader::open(GgufWriter::new().finish().unwrap()).unwrap();
        assert!(resolve_backend(&empty_reader, Some(&manifest)).is_err());
        let mut profile = InferenceProfile {
            model_variant: "q8-cpu".to_owned(),
            quantization_variant: "q8_0".to_owned(),
            runtime_provider: "cpu-scalar".to_owned(),
            kernel_provider: "cpu-scalar".to_owned(),
            context_length: 64,
            thread_count: 2,
            memory_budget_bytes: Some(1 << 20),
            quality_threshold: None,
            performance_baseline_tokens_per_second: None,
        };
        let backend = resolve_profiled_backend(&reader, &manifest, &profile).unwrap();
        assert_eq!(backend.config().threads, 2);
        profile.model_variant = "other".to_owned();
        assert!(resolve_profiled_backend(&reader, &manifest, &profile).is_err());
        profile.model_variant = "q8-cpu".to_owned();
        profile.quantization_variant = "f32".to_owned();
        manifest.quantization = QuantizationScheme::None;
        manifest.execution_variants[0].quantization = QuantizationScheme::None;
        assert!(resolve_profiled_backend(&reader, &manifest, &profile).is_err());
    }

    #[test]
    fn rejects_invalid_manifest_before_resolving_cpu_capabilities() {
        let reader = GgufReader::open(GgufWriter::new().finish().unwrap()).unwrap();
        let mut manifest = ModelManifest::new("fixture", "qwen3");
        manifest.quantization = QuantizationScheme::Q4_0;
        assert!(resolve_backend(&reader, Some(&manifest)).is_err());
    }

    #[test]
    fn cpu_resolver_rejects_unsupported_mandatory_manifest_requirements() {
        let mut writer = GgufWriter::new();
        writer
            .add_f32_tensor("weight", vec![2], &[0.0, 1.0])
            .unwrap();
        let reader = GgufReader::open(writer.finish().unwrap()).unwrap();
        let mut manifest = ModelManifest::new("requirements", "llama");
        manifest.kernel_requirements.operations = [
            "matmul",
            "attention",
            "rms_norm",
            "activation",
            "rope",
            "embedding",
        ]
        .map(str::to_owned)
        .to_vec();
        resolve_backend(&reader, Some(&manifest)).unwrap();
        for field in 0..4 {
            let mut invalid = manifest.clone();
            match field {
                0 => invalid.compatibility.minimum_quantinfer_version = Some("999.0.0".into()),
                1 => invalid
                    .compatibility
                    .required_features
                    .push("future-feature".into()),
                2 => invalid
                    .kernel_requirements
                    .operations
                    .push("future-operation".into()),
                _ => invalid
                    .kernel_requirements
                    .operations
                    .push("quantized_matmul".into()),
            }
            assert!(
                resolve_backend(&reader, Some(&invalid)).is_err(),
                "field {field}"
            );
        }
    }

    #[test]
    fn rejects_manifest_tensor_shape_mismatch() {
        let mut writer = GgufWriter::new();
        let weights = quantinfer_core::QuantizedTensor::from_blocks(
            vec![32, 1],
            vec![Q8_0Block {
                scale: 0.5,
                values: [1; 32],
            }],
        )
        .unwrap();
        writer.add_q8_0_tensor("blk.0.attn_q.weight", &weights);
        let reader = GgufReader::open(writer.finish().unwrap()).unwrap();
        let mut manifest = ModelManifest::new("fixture", "qwen3");
        manifest.quantization = QuantizationScheme::Q8_0;
        manifest.tensors.push(TensorManifest {
            name: "blk.0.attn_q.weight".to_owned(),
            descriptor: quantinfer_core::TensorStorageDescriptor::quantized(
                DType::Q8_0,
                QuantizationScheme::Q8_0,
                quantinfer_core::Shape::from(vec![1, 32]),
                Q8_0_BLOCK_SIZE,
            )
            .unwrap(),
            checksum_sha256: None,
        });
        assert!(resolve_backend(&reader, Some(&manifest)).is_err());
    }
}
