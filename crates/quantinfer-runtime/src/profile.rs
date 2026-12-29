use quantinfer_core::QuantizationScheme;
use quantinfer_format::{ExecutionVariant, ModelManifest};
use quantinfer_model::ModelSpec;
use serde::{Deserialize, Serialize};

use crate::{ExecutionPlan, Result, RuntimeError};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryPlan {
    pub weight_bytes: usize,
    pub activation_bytes: usize,
    pub temporary_workspace_bytes: usize,
    pub kv_cache_bytes: usize,
    pub output_logits_bytes: usize,
    pub maximum_context_length: usize,
}

impl MemoryPlan {
    /// Include physical KV storage and the one-layer F32 fallback workspace.
    pub fn for_dense_generation_with_kv_storage(
        model: &ModelSpec,
        weight_bytes: usize,
        maximum_context_length: usize,
        prefill_tokens: usize,
        storage: crate::KvStorage,
    ) -> Result<Self> {
        let mut plan = Self::for_dense_chunks(
            model,
            weight_bytes,
            maximum_context_length,
            prefill_tokens,
            Some(storage),
        )?;
        if storage != crate::KvStorage::F32 {
            let decode_workspace = plan.kv_cache_bytes / model.layers.len();
            plan.kv_cache_bytes = storage.storage_bytes(plan.kv_cache_bytes / size_of::<f32>())?;
            plan.temporary_workspace_bytes = plan
                .temporary_workspace_bytes
                .checked_add(decode_workspace)
                .ok_or_else(|| {
                    RuntimeError::InvalidInput("KV decode workspace overflows usize".into())
                })?;
        }
        Ok(plan)
    }

    /// Plan last-position generation with at most `prefill_tokens` per chunk.
    pub fn for_dense_generation(
        model: &ModelSpec,
        weight_bytes: usize,
        maximum_context_length: usize,
        prefill_tokens: usize,
    ) -> Result<Self> {
        Self::for_dense_generation_with_kv_storage(
            model,
            weight_bytes,
            maximum_context_length,
            prefill_tokens,
            crate::KvStorage::F32,
        )
    }

    pub fn for_dense_prefill(
        model: &ModelSpec,
        weight_bytes: usize,
        maximum_context_length: usize,
        prefill_tokens: usize,
    ) -> Result<Self> {
        Self::for_dense_chunks(
            model,
            weight_bytes,
            maximum_context_length,
            prefill_tokens,
            None,
        )
    }

    fn for_dense_chunks(
        model: &ModelSpec,
        weight_bytes: usize,
        maximum_context_length: usize,
        prefill_tokens: usize,
        generation: Option<crate::KvStorage>,
    ) -> Result<Self> {
        if prefill_tokens == 0 || prefill_tokens > maximum_context_length {
            return Err(RuntimeError::InvalidInput(
                "prefill tokens must fit the memory plan context".to_owned(),
            ));
        }
        let attention = &model
            .layers
            .first()
            .ok_or_else(|| RuntimeError::InvalidInput("model has no layers".to_owned()))?
            .attention;
        if let Some(storage) = generation {
            storage.storage_bytes(attention.head_dim)?;
        }
        let mut plan = Self::for_model(
            weight_bytes,
            model.hidden_size,
            model.vocabulary.size,
            model.layers.len(),
            attention.num_key_value_heads,
            attention.head_dim,
            maximum_context_length,
        )?;
        let allocation = |width: usize, buffers: usize| {
            prefill_tokens
                .checked_mul(width)
                .and_then(|count| count.checked_mul(buffers))
                .and_then(|count| count.checked_mul(std::mem::size_of::<f32>()))
                .ok_or_else(|| {
                    RuntimeError::InvalidInput("prefill memory size overflows usize".to_owned())
                })
        };
        plan.activation_bytes = allocation(model.hidden_size, 4)?;
        let projection_width = attention
            .num_heads
            .checked_mul(attention.head_dim)
            .ok_or_else(|| {
                RuntimeError::InvalidInput("attention width overflows usize".to_owned())
            })?;
        // Generation retains the previous last-position logits while the next
        // forward allocates its result. Prefill returns one row per input token.
        plan.output_logits_bytes = if generation.is_some() {
            model
                .vocabulary
                .size
                .checked_mul(2 * size_of::<f32>())
                .ok_or_else(|| {
                    RuntimeError::InvalidInput("generation logits size overflows usize".into())
                })?
        } else {
            allocation(model.vocabulary.size, 1)?
        };
        let mut compute =
            allocation(model.intermediate_size, 4)?.max(allocation(projection_width, 8)?);
        // The shared cosine and sine arrays span head_dim floats per
        // token and stay live throughout the stack, including the MLP.
        compute = compute
            .checked_add(allocation(attention.head_dim, 1)?)
            .ok_or_else(|| RuntimeError::InvalidInput("RoPE workspace overflows usize".into()))?;
        if generation.is_some() {
            // The sampler sorts a single (token, probability) buffer in place.
            // Selection and projection do not overlap. Reserve the larger workspace.
            let sampling = model
                .vocabulary
                .size
                .checked_mul(size_of::<(usize, f64)>())
                .ok_or_else(|| {
                    RuntimeError::InvalidInput("sampler workspace overflows usize".into())
                })?;
            compute = compute.max(sampling);
        }

        // Retained scores coexist with both projection and sampling. Shape the
        // bound independently of the ISA, because a budget can precede dispatch.
        let gqa = (
            attention.num_heads,
            attention.num_key_value_heads,
            attention.head_dim,
        ) == (16, 8, 128);
        let compact = generation.is_some_and(|s| s != crate::KvStorage::F32);
        let tiled = gqa && prefill_tokens >= 4 && (maximum_context_length > 2048 || compact);
        // Larger queries can use separate, disjoint score slices for two
        // workers. The scorer and cache retain no token-by-token square.
        let retained = if gqa && prefill_tokens >= 32 && (compact || maximum_context_length >= 128)
        {
            // F32 can use 16 lanes per worker once the prefix reaches 128.
            // Compact KV also uses 16 lanes on shorter serial prefixes.
            // A final chunk can align even when the requested size does not.
            if maximum_context_length >= 128 {
                32
            } else {
                16
            }
        } else if gqa && prefill_tokens >= 16 {
            if maximum_context_length >= 128 {
                16
            } else {
                8
            }
        } else if tiled {
            8
        } else {
            1
        };
        // Above 4K, two grouped tasks can hold eight score rows each.
        // The independent fallback can hold two rows for each of eight
        // KV heads. Both fit the same bound regardless of worker count.
        let decode = if gqa && maximum_context_length > 4096 {
            16
        } else {
            0
        };
        // A wide F32 tile needs two lanes per query. The two disjoint
        // workers share at most 128 lanes and 4 MiB of grouped scores.
        // Allow for a shorter, aligned final chunk and for scores retained
        // from earlier chunks even after the per-worker tile count tapers.
        let batched = if gqa && !compact && prefill_tokens >= 32 && maximum_context_length >= 128 {
            let lanes = 16 * (prefill_tokens / 8).min(8);
            maximum_context_length.saturating_mul(lanes).min(8192 * 128)
        } else {
            0
        };
        plan.temporary_workspace_bytes = maximum_context_length
            .checked_mul(retained)
            .map(|n| n.max(batched))
            .and_then(|n| n.checked_add(maximum_context_length.checked_mul(decode)?))
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .and_then(|scores| compute.checked_add(scores))
            .ok_or_else(|| {
                RuntimeError::InvalidInput("workspace size overflows usize".to_owned())
            })?;
        Ok(plan)
    }

    pub fn for_model(
        weight_bytes: usize,
        hidden_size: usize,
        vocab_size: usize,
        num_layers: usize,
        num_key_value_heads: usize,
        head_dim: usize,
        maximum_context_length: usize,
    ) -> Result<Self> {
        if hidden_size == 0
            || vocab_size == 0
            || num_layers == 0
            || num_key_value_heads == 0
            || head_dim == 0
            || maximum_context_length == 0
        {
            return Err(RuntimeError::InvalidInput(
                "memory plan dimensions must be greater than zero".to_owned(),
            ));
        }
        let kv_cache_bytes = num_layers
            .checked_mul(maximum_context_length)
            .and_then(|bytes| bytes.checked_mul(num_key_value_heads))
            .and_then(|bytes| bytes.checked_mul(head_dim))
            .and_then(|bytes| bytes.checked_mul(2))
            .and_then(|bytes| bytes.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| {
                RuntimeError::InvalidInput("KV cache memory size overflows usize".to_owned())
            })?;
        let activation_bytes = maximum_context_length
            .checked_mul(hidden_size)
            .and_then(|bytes| bytes.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| {
                RuntimeError::InvalidInput("activation memory size overflows usize".to_owned())
            })?;
        let output_logits_bytes = vocab_size
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| {
                RuntimeError::InvalidInput("logits memory size overflows usize".to_owned())
            })?;
        Ok(Self {
            weight_bytes,
            activation_bytes,
            temporary_workspace_bytes: activation_bytes,
            kv_cache_bytes,
            output_logits_bytes,
            maximum_context_length,
        })
    }

    pub fn total_bytes(&self) -> Result<usize> {
        [
            self.weight_bytes,
            self.activation_bytes,
            self.temporary_workspace_bytes,
            self.kv_cache_bytes,
            self.output_logits_bytes,
        ]
        .into_iter()
        .try_fold(0usize, |total, bytes| {
            total.checked_add(bytes).ok_or_else(|| {
                RuntimeError::InvalidInput("memory plan total size overflows usize".to_owned())
            })
        })
    }

    pub fn ensure_budget(&self, budget_bytes: usize) -> Result<()> {
        let total = self.total_bytes()?;
        if total > budget_bytes {
            return Err(RuntimeError::InvalidInput(format!(
                "memory plan requires {total} bytes, budget is {budget_bytes}"
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InferenceProfile {
    pub model_variant: String,
    pub quantization_variant: String,
    pub runtime_provider: String,
    pub kernel_provider: String,
    pub context_length: usize,
    pub thread_count: usize,
    pub memory_budget_bytes: Option<usize>,
    pub quality_threshold: Option<f32>,
    pub performance_baseline_tokens_per_second: Option<f64>,
}

impl InferenceProfile {
    pub fn validate(&self) -> Result<()> {
        if self.model_variant.is_empty()
            || self.quantization_variant.is_empty()
            || self.runtime_provider.is_empty()
            || self.kernel_provider.is_empty()
            || self.context_length == 0
            || self.thread_count == 0
        {
            return Err(RuntimeError::InvalidInput(
                "inference profile identity and resource fields must be valid".to_owned(),
            ));
        }
        if self
            .quality_threshold
            .is_some_and(|value| !value.is_finite() || value < 0.0)
        {
            return Err(RuntimeError::InvalidInput(
                "quality threshold must be finite and non-negative".to_owned(),
            ));
        }
        if self
            .performance_baseline_tokens_per_second
            .is_some_and(|value| !value.is_finite() || value < 0.0)
        {
            return Err(RuntimeError::InvalidInput(
                "performance baseline must be finite and non-negative".to_owned(),
            ));
        }
        Ok(())
    }

    /// Match a package variant to the runtime and kernel capabilities selected for it.
    pub fn bind<'a>(
        &self,
        manifest: &'a ModelManifest,
        plan: &ExecutionPlan,
    ) -> Result<&'a ExecutionVariant> {
        self.validate()?;
        self.check_plan(plan)?;
        self.bind_variant(manifest, plan.capability.quantization)
    }

    /// Check the declared package variant without loading model weights.
    pub fn declared_variant<'a>(
        &self,
        manifest: &'a ModelManifest,
    ) -> Result<&'a ExecutionVariant> {
        self.validate()?;
        self.bind_variant(manifest, manifest.quantization)
    }

    /// Bind one model variant to every kernel plan selected for its tensor schemes.
    pub fn bind_mixed<'a>(
        &self,
        manifest: &'a ModelManifest,
        plans: &[ExecutionPlan],
    ) -> Result<&'a ExecutionVariant> {
        self.validate()?;
        if !plans.first().is_some_and(|first| {
            plans
                .iter()
                .any(|plan| plan.capability.quantization != first.capability.quantization)
        }) {
            return Err(RuntimeError::InvalidInput(
                "mixed precision requires kernel plans for multiple tensor schemes".to_owned(),
            ));
        }
        for plan in plans {
            self.check_plan(plan)?;
        }
        self.bind_variant(manifest, QuantizationScheme::Mixed)
    }

    fn check_plan(&self, plan: &ExecutionPlan) -> Result<()> {
        if self.runtime_provider != plan.provider_name
            || self.kernel_provider != plan.kernel_provider_name
        {
            return Err(RuntimeError::InvalidInput(format!(
                "inference profile requires runtime {} and kernel {}, resolved {} and {}",
                self.runtime_provider,
                self.kernel_provider,
                plan.provider_name,
                plan.kernel_provider_name
            )));
        }
        if let Some(maximum) = plan.capability.maximum_sequence_length {
            if self.context_length > maximum {
                return Err(RuntimeError::InvalidInput(format!(
                    "inference profile context {} exceeds the kernel capacity {maximum}",
                    self.context_length
                )));
            }
        }
        Ok(())
    }

    fn bind_variant<'a>(
        &self,
        manifest: &'a ModelManifest,
        quantization: QuantizationScheme,
    ) -> Result<&'a ExecutionVariant> {
        let quantization_name = quantization.name();
        if self.quantization_variant != quantization_name || quantization != manifest.quantization {
            return Err(RuntimeError::InvalidInput(format!(
                "inference profile quantization {} does not match the resolved {quantization_name} model",
                self.quantization_variant
            )));
        }
        manifest
            .execution_variants
            .iter()
            .find(|variant| {
                variant.name == self.model_variant
                    && variant.quantization == quantization
                    && variant.runtime_provider == self.runtime_provider
                    && variant.kernel_provider == self.kernel_provider
            })
            .ok_or_else(|| {
                RuntimeError::InvalidInput(format!(
                    "model package {} has no matching execution variant {}",
                    manifest.model_id, self.model_variant
                ))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::{InferenceProfile, MemoryPlan};

    #[test]
    fn computes_kv_cache_and_checks_budget() {
        let plan = MemoryPlan::for_model(1024, 8, 64, 2, 1, 4, 16).unwrap();
        assert_eq!(plan.kv_cache_bytes, 1024);
        assert!(plan.ensure_budget(plan.total_bytes().unwrap()).is_ok());
        assert!(plan.ensure_budget(plan.total_bytes().unwrap() - 1).is_err());
    }

    #[test]
    fn plans_logits_for_every_prefill_token() {
        let model = quantinfer_model::LlamaConfig::from_json(
            r#"{
                "vocab_size": 64,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "max_position_embeddings": 128
            }"#,
        )
        .unwrap()
        .to_model_spec("fixture")
        .unwrap();
        let plan = MemoryPlan::for_dense_prefill(&model, 4096, 16, 5).unwrap();
        assert_eq!(plan.weight_bytes, 4096);
        assert_eq!(plan.output_logits_bytes, 5 * 64 * 4);
        assert_eq!(plan.kv_cache_bytes, 2 * 16 * 2 * 4 * 2 * 4);
        assert_eq!(
            plan.temporary_workspace_bytes,
            5 * 32 * 4 * 4 + 5 * 4 * 4 + 16 * 4
        );
        assert!(MemoryPlan::for_dense_prefill(&model, 4096, 16, 17).is_err());
        assert!(MemoryPlan::for_dense_generation_with_kv_storage(
            &model,
            4096,
            16,
            5,
            crate::KvStorage::Q8_0
        )
        .is_err());
        let generation = MemoryPlan::for_dense_generation(&model, 4096, 16, 5).unwrap();
        assert_eq!(generation.output_logits_bytes, 2 * 64 * 4);
        assert_eq!(generation.activation_bytes, plan.activation_bytes);
        assert_eq!(generation.kv_cache_bytes, plan.kv_cache_bytes);
        assert_eq!(
            generation.total_bytes().unwrap() + 3 * 64 * 4,
            plan.total_bytes().unwrap()
        );
        assert!(MemoryPlan::for_dense_generation(&model, 4096, 16, 0).is_err());
        let old_single_row_budget = generation.total_bytes().unwrap() - 64 * 4;
        assert!(generation.ensure_budget(old_single_row_budget).is_err());
        let mut oversized = model.clone();
        oversized.vocabulary.size = usize::MAX / 4;
        assert!(MemoryPlan::for_dense_generation(&oversized, 0, 16, 1).is_err());
        let half = MemoryPlan::for_dense_generation_with_kv_storage(
            &model,
            4096,
            16,
            5,
            crate::KvStorage::F16,
        )
        .unwrap();
        assert_eq!(half.kv_cache_bytes * 2, generation.kv_cache_bytes);
        assert_eq!(
            half.temporary_workspace_bytes,
            generation.temporary_workspace_bytes + 16 * 2 * 4 * 2 * 4
        );
        assert_eq!(half.output_logits_bytes, generation.output_logits_bytes);
    }

    #[test]
    fn gqa_scores_include_retained_tiles_and_concurrent_decode_heap() {
        let model = quantinfer_model::LlamaConfig::from_json(
            r#"{
                "vocab_size": 64, "hidden_size": 2048, "intermediate_size": 4096,
                "num_hidden_layers": 2, "num_attention_heads": 16,
                "num_key_value_heads": 8, "max_position_embeddings": 32768
            }"#,
        )
        .unwrap()
        .to_model_spec("gqa")
        .unwrap();
        for (context, rows, lanes) in [
            (2048, 4, 1),
            (2049, 4, 8),
            (4096, 4, 8),
            (4097, 4, 24),
            (127, 16, 8),
            (128, 16, 16),
            (127, 32, 8),
            (128, 31, 16),
            (128, 32, 32),
            (128, 33, 32),
            (512, 40, 32),
            (512, 63, 32),
            (8192, 32, 48),
            (16384, 32, 48),
            (511, 64, 32),
            (512, 64, 32),
            (2048, 128, 32),
            (8192, 128, 48),
            (16384, 128, 48),
            (32768, 128, 48),
            (65536, 128, 48),
            (32768, 32, 48),
            // Single-token decode across stack, grouped heap and pair boundaries.
            (4096, 1, 1),
            (4097, 1, 17),
            (32768, 1, 17),
            (32769, 1, 17),
        ] {
            let plan = MemoryPlan::for_dense_generation(&model, 0, context, rows).unwrap();
            let compute = rows * (2048 * 8 + 128) * 4;
            let decode = if context > 4096 { 16 } else { 0 };
            let retained = match (context, rows) {
                (128, 32 | 33) | (8192 | 16384, 32) => 64,
                (512, 40) => 80,
                (512, 63) => 112,
                (511 | 512, 64) | (2048 | 8192, 128) => 128,
                (16384, 128) => 64,
                _ => lanes - decode,
            };
            assert_eq!(
                plan.temporary_workspace_bytes,
                compute + context * (retained + decode) * 4
            );
            assert!(plan.ensure_budget(plan.total_bytes().unwrap() - 1).is_err());
            let half = MemoryPlan::for_dense_generation_with_kv_storage(
                &model,
                0,
                context,
                rows,
                crate::KvStorage::F16,
            )
            .unwrap();
            let q8 = MemoryPlan::for_dense_generation_with_kv_storage(
                &model,
                0,
                context,
                rows,
                crate::KvStorage::Q8_0,
            )
            .unwrap();
            assert_eq!(q8.kv_cache_bytes * 32, plan.kv_cache_bytes * 9);
            assert_eq!(q8.temporary_workspace_bytes, half.temporary_workspace_bytes);
            assert!(q8.ensure_budget(q8.total_bytes().unwrap() - 1).is_err());
            let fallback = plan.kv_cache_bytes / model.layers.len();
            let half_lanes = if rows >= 32 {
                (if context < 128 { 16 } else { 32 }) + decode
            } else if context <= 2048 && rows < 16 {
                8
            } else {
                lanes
            };
            assert_eq!(
                half.temporary_workspace_bytes,
                compute + context * half_lanes * 4 + fallback
            );
        }
        // A sampler larger than the projection still needs the retained scores.
        let mut big_vocab = model;
        big_vocab.vocabulary.size = 150_000;
        let plan = MemoryPlan::for_dense_generation(&big_vocab, 0, 4096, 4).unwrap();
        assert_eq!(
            plan.temporary_workspace_bytes,
            150_000 * size_of::<(usize, f64)>() + 4096 * 8 * 4
        );
    }

    #[test]
    fn validates_inference_profile() {
        let profile = InferenceProfile {
            model_variant: "fixture".to_owned(),
            quantization_variant: "q8_0".to_owned(),
            runtime_provider: "cpu-scalar".to_owned(),
            kernel_provider: "cpu-scalar".to_owned(),
            context_length: 128,
            thread_count: 1,
            memory_budget_bytes: Some(1 << 20),
            quality_threshold: Some(0.99),
            performance_baseline_tokens_per_second: Some(10.0),
        };
        profile.validate().unwrap();
    }
}
