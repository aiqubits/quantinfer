//! Shared dense attention helpers.

use quantinfer_core::Tensor;
use quantinfer_kernel::{GqaPrefill, KernelBackend};

use crate::{KvCache, Result, RuntimeError};

pub(crate) fn rope_tables(
    theta: f32,
    head_dim: usize,
    start: usize,
    length: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if head_dim == 0 || !head_dim.is_multiple_of(2) || !theta.is_finite() || theta <= 0.0 {
        return Err(RuntimeError::InvalidInput(
            "invalid RoPE dimensions or frequency base".to_owned(),
        ));
    }
    let pair_count = head_dim / 2;
    let entries = length
        .checked_mul(pair_count)
        .ok_or_else(|| RuntimeError::InvalidInput("RoPE table size overflows usize".to_owned()))?;
    let end = start.checked_add(length).ok_or_else(|| {
        RuntimeError::InvalidInput("RoPE position range overflows usize".to_owned())
    })?;
    let mut cos = vec![0.0; entries];
    let mut sin = vec![0.0; entries];
    if length == 0 {
        return Ok((cos, sin));
    }
    for pair in 0..pair_count {
        let exponent = (2.0 * pair as f32) / head_dim as f32;
        let frequency = theta.powf(-exponent);
        for position in start..end {
            let angle = position as f32 * frequency;
            let index = (position - start) * pair_count + pair;
            cos[index] = angle.cos();
            sin[index] = angle.sin();
        }
    }
    Ok((cos, sin))
}

enum Rows<'a> {
    Dense(&'a [f32]),
    Paged(&'a crate::cache::pages::Pages),
}
impl Rows<'_> {
    fn head(&self, start: usize, width: usize) -> &[f32] {
        match self {
            Self::Dense(x) => &x[start..start + width],
            Self::Paged(p) => p.head(start, width),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gqa_attention(
    query: &Tensor,
    cache: &mut KvCache,
    layer_index: usize,
    query_heads: usize,
    key_value_heads: usize,
    head_dim: usize,
    start_position: usize,
    backend: &impl KernelBackend,
) -> Result<Tensor> {
    let dims = query.shape().dims();
    if dims.len() != 3 || dims[1..] != [query_heads, head_dim] {
        return Err(RuntimeError::InvalidInput(
            "invalid attention query shape".into(),
        ));
    }
    let values = query.as_f32()?;
    let mut output = vec![0.; values.len()];
    gqa_attention_into(
        values,
        [dims[0], query_heads, head_dim],
        cache,
        layer_index,
        key_value_heads,
        start_position,
        backend,
        &mut output,
    )?;
    Ok(Tensor::from_f32(query.shape().clone(), output)?)
}

/// Attend one request into its zero-initialized part of the layer output.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gqa_attention_into(
    query_values: &[f32],
    [query_tokens, query_heads, head_dim]: [usize; 3],
    cache: &mut KvCache,
    layer_index: usize,
    key_value_heads: usize,
    start_position: usize,
    backend: &impl KernelBackend,
    output: &mut [f32],
) -> Result<()> {
    let layer = cache
        .layers
        .get(layer_index)
        .ok_or_else(|| RuntimeError::InvalidInput("KV layer index is out of bounds".to_owned()))?;
    let key_tokens = layer.sequence_length;
    if cache.head_dim != head_dim
        || cache.num_key_value_heads != key_value_heads
        || key_tokens == 0
        || key_value_heads == 0
        || key_tokens
            .checked_mul(key_value_heads)
            .and_then(|size| size.checked_mul(head_dim))
            != Some(layer.keys.len())
        || layer.values.len() != layer.keys.len()
        || !query_heads.is_multiple_of(key_value_heads)
    {
        return Err(RuntimeError::InvalidInput(
            "invalid Qwen3 GQA tensor shapes".to_owned(),
        ));
    }
    let query_end = start_position.checked_add(query_tokens).ok_or_else(|| {
        RuntimeError::InvalidInput("attention position range overflows usize".to_owned())
    })?;
    if key_tokens < query_end {
        return Err(RuntimeError::InvalidInput(
            "KV cache does not contain all causal attention keys".to_owned(),
        ));
    }
    let group_size = query_heads / key_value_heads;
    let scale = (head_dim as f32).sqrt().recip();
    let output_elements = query_tokens
        .checked_mul(query_heads)
        .and_then(|size| size.checked_mul(head_dim))
        .ok_or_else(|| {
            RuntimeError::InvalidInput("attention output size overflows usize".to_owned())
        })?;
    if output.len() != output_elements || query_values.len() != output_elements {
        return Err(RuntimeError::InvalidInput(
            "invalid attention row lengths".into(),
        ));
    }
    let mut local_scores = Vec::new();
    let scores = if backend.reuse_workspace() {
        &mut cache.attention_scores
    } else {
        &mut local_scores
    };
    use crate::cache::KvValues;
    let compact = match (&layer.keys, &layer.values) {
        (KvValues::F16(keys), KvValues::F16(values)) => backend.gqa_f16(
            GqaPrefill {
                queries: query_values,
                keys,
                values,
                query_heads,
                key_value_heads,
                head_dim,
                start_position,
            },
            output,
            scores,
        )?,
        (KvValues::Q8_0(keys), KvValues::Q8_0(values)) => backend.gqa_q8_0(
            GqaPrefill {
                queries: query_values,
                keys,
                values,
                query_heads,
                key_value_heads,
                head_dim,
                start_position,
            },
            output,
            scores,
        )?,
        _ => false,
    };
    if compact {
        scores.clear();
        if query_tokens == 1 {
            // The native decoder owns its pair-local scratch. Release
            // the much larger prefill buffer once, on the first layer.
            *scores = Vec::new();
        }
        return Ok(());
    }
    let (key_values, value_values, completed) =
        if let (crate::cache::KvValues::Paged(k), crate::cache::KvValues::Paged(v)) =
            (&layer.keys, &layer.values)
        {
            let input = quantinfer_kernel::PagedGqa {
                queries: query_values,
                keys: k.blocks(),
                values: v.blocks(),
                query_heads,
                key_value_heads,
                head_dim,
                start_position,
            };
            if backend.gqa_paged(input, output, scores)? {
                scores.clear();
                return Ok(());
            }
            (Rows::Paged(k), Rows::Paged(v), 0)
        } else {
            let maximum_values =
                cache.max_sequence_length * cache.num_key_value_heads * cache.head_dim;
            let key_values = layer
                .keys
                .decode_into(&mut cache.decoded_keys, maximum_values)?;
            let value_values = layer
                .values
                .decode_into(&mut cache.decoded_values, maximum_values)?;
            let input = GqaPrefill {
                queries: query_values,
                keys: key_values,
                values: value_values,
                query_heads,
                key_value_heads,
                head_dim,
                start_position,
            };
            let n = match query_tokens {
                0 => 0,
                1 => usize::from(backend.gqa_decode(input, output)?),
                _ => backend.gqa_prefill_with_scratch(input, output, scores)?,
            };
            (Rows::Dense(key_values), Rows::Dense(value_values), n)
        };
    if completed > query_tokens {
        return Err(RuntimeError::InvalidInput(
            "GQA backend returned too many query rows".into(),
        ));
    }
    scores.clear();
    if completed == query_tokens {
        // A completed dense decode uses no cache scores. Never allocate the
        // scalar fallback buffer when no suffix remains to be evaluated.
        if query_tokens == 1 {
            *scores = Vec::new();
        }
        return Ok(());
    }
    if scores.capacity() < key_tokens {
        let target = key_tokens
            .max(scores.capacity().saturating_mul(2))
            .min(cache.max_sequence_length);
        scores.reserve_exact(target);
    }
    for token in completed..query_tokens {
        let last_key = start_position + token;
        for query_head in 0..query_heads {
            let kv_head = query_head / group_size;
            let query_start = (token * query_heads + query_head) * head_dim;
            scores.clear();
            for key_token in 0..=last_key {
                let key_start = (key_token * key_value_heads + kv_head) * head_dim;
                let score = query_values[query_start..query_start + head_dim]
                    .iter()
                    .zip(key_values.head(key_start, head_dim))
                    .map(|(left, right)| left * right)
                    .sum::<f32>()
                    * scale;
                scores.push(score);
            }
            let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let denominator = scores
                .iter_mut()
                .map(|score| {
                    *score = (*score - maximum).exp();
                    *score
                })
                .sum::<f32>();
            let output_start = query_start;
            for (key_token, score) in scores.iter().copied().enumerate() {
                let weight = score / denominator;
                let value_start = (key_token * key_value_heads + kv_head) * head_dim;
                let value = value_values.head(value_start, head_dim);
                for dimension in 0..head_dim {
                    output[output_start + dimension] += weight * value[dimension];
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod prefill_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use quantinfer_backend_cpu::{CpuRuntimeConfig, CpuScalar};

    fn scalar(workspace_reuse: bool) -> CpuScalar {
        CpuScalar::with_config(CpuRuntimeConfig {
            workspace_reuse,
            ..CpuScalar::new().config()
        })
    }

    #[test]
    fn f16_attention_matches_explicitly_rounded_f32_and_reuses_bounded_decode_workspace() {
        let mut half = KvCache::new(1, 13, 1, 2).unwrap();
        half.set_storage(crate::KvStorage::F16).unwrap();
        let mut float = KvCache::new(1, 13, 1, 2).unwrap();
        half.append(
            0,
            &Tensor::from_f32(vec![2, 1, 2], vec![1.0008, 0.0, 0.0, 1.0008]).unwrap(),
            &Tensor::from_f32(vec![2, 1, 2], vec![1.0008, 2.0008, -1.0008, 3.0008]).unwrap(),
        )
        .unwrap();
        float
            .append(
                0,
                &Tensor::from_f32(vec![2, 1, 2], vec![1.0009766, 0.0, 0.0, 1.0009766]).unwrap(),
                &Tensor::from_f32(vec![2, 1, 2], vec![1.0009766, 2.0, -1.0009766, 3.0]).unwrap(),
            )
            .unwrap();
        let query = Tensor::from_f32(vec![1, 2, 2], vec![0.25, 1.0, 1.0, 0.5]).unwrap();
        for reuse in [false, true] {
            for _ in 0..2 {
                assert_eq!(
                    gqa_attention(&query, &mut half, 0, 2, 1, 2, 1, &scalar(reuse)).unwrap(),
                    gqa_attention(&query, &mut float, 0, 2, 1, 2, 1, &scalar(reuse)).unwrap()
                );
                assert!(half.workspace_allocated_bytes() <= 13 * (2 * 4 * 2 + 4));
            }
        }
        assert_eq!(half.memory_bytes() * 2, float.memory_bytes());
        assert_eq!(half.keys(0).unwrap(), float.keys(0).unwrap());
    }

    #[test]
    fn rope_matches_original_position_major_calculation_bit_for_bit() {
        for theta in [0.5_f32, 10000.0, 1000000.0] {
            for head_dim in [2, 8, 128] {
                for start in [0, 17, 2048] {
                    for length in [0, 1, 19] {
                        let (cos, sin) = rope_tables(theta, head_dim, start, length).unwrap();
                        let mut original = (Vec::new(), Vec::new());
                        for position in start..start + length {
                            for pair in 0..head_dim / 2 {
                                let angle = position as f32
                                    * theta.powf(-(2.0 * pair as f32) / head_dim as f32);
                                original.0.push(angle.cos().to_bits());
                                original.1.push(angle.sin().to_bits());
                            }
                        }
                        assert_eq!(
                            cos.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            original.0
                        );
                        assert_eq!(
                            sin.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            original.1
                        );
                    }
                }
            }
        }
        for theta in [0.0_f32, -1.0, f32::NAN, f32::INFINITY] {
            assert!(rope_tables(theta, 128, 0, 1).is_err());
        }
        assert!(rope_tables(10000.0, 3, 0, 1).is_err());
        assert!(rope_tables(10000.0, 128, usize::MAX, 1).is_err());
    }

    #[test]
    fn gqa_matches_original_two_exp_softmax_with_causal_masks_and_workspace_reuse() {
        let (tokens, query_heads, kv_heads, head_dim) = (17, 4, 2, 8);
        for factor in [0.001_f32, 1.0, 100.0] {
            let values = |count: usize, seed: usize| -> Vec<f32> {
                (0..count)
                    .map(|i| ((i * 17 + seed) % 53) as f32 / 7.0 - 3.0)
                    .collect()
            };
            let keys = values(tokens * kv_heads * head_dim, 3);
            let values = values(tokens * kv_heads * head_dim, 19);
            let query = Tensor::from_f32(
                vec![3, query_heads, head_dim],
                (0..3 * query_heads * head_dim)
                    .map(|i| ((i * 31 % 71) as f32 / 11.0 - 2.5) * factor)
                    .collect(),
            )
            .unwrap();
            let query_values = query.as_f32().unwrap();
            let mut expected = vec![0.0_f32; 3 * query_heads * head_dim];
            let scale = (head_dim as f32).sqrt().recip();
            // Independent materialized per-head causal scores, using the old
            // denominator/numerator exp calls and original accumulation order.
            for token in 0..3 {
                for head in 0..query_heads {
                    let offset = (token * query_heads + head) * head_dim;
                    let kv_head = head / (query_heads / kv_heads);
                    let scores: Vec<_> = (0..=14 + token)
                        .map(|key| {
                            let key_offset = (key * kv_heads + kv_head) * head_dim;
                            query_values[offset..offset + head_dim]
                                .iter()
                                .zip(&keys[key_offset..key_offset + head_dim])
                                .map(|(a, b)| a * b)
                                .sum::<f32>()
                                * scale
                        })
                        .collect();
                    let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let denominator: f32 =
                        scores.iter().map(|score| (*score - maximum).exp()).sum();
                    for (key, score) in scores.into_iter().enumerate() {
                        let weight = (score - maximum).exp() / denominator;
                        for dimension in 0..head_dim {
                            expected[offset + dimension] +=
                                weight * values[(key * kv_heads + kv_head) * head_dim + dimension];
                        }
                    }
                }
            }
            for reuse in [false, true] {
                let mut cache = KvCache::new(1, tokens, kv_heads, head_dim).unwrap();
                cache.layers[0].keys = crate::cache::KvValues::F32(keys.clone());
                cache.layers[0].values = crate::cache::KvValues::F32(values.clone());
                cache.layers[0].sequence_length = tokens;
                for _ in 0..2 {
                    let actual = gqa_attention(
                        &query,
                        &mut cache,
                        0,
                        query_heads,
                        kv_heads,
                        head_dim,
                        14,
                        &scalar(reuse),
                    )
                    .unwrap();
                    assert_eq!(actual.as_f32().unwrap(), expected);
                    assert_eq!(cache.layers[0].keys.as_f32().unwrap(), keys);
                    assert_eq!(cache.layers[0].values.as_f32().unwrap(), values);
                }
                assert!(cache.workspace_allocated_bytes() <= tokens * 4);
            }
        }
    }

    #[test]
    #[ignore = "measured helper benchmark, separate from deterministic correctness gates"]
    fn rope_table_paired_measurements() {
        use std::{hint::black_box, time::Instant};
        let original = || {
            let (mut cos, mut sin) = (Vec::with_capacity(2048 * 64), Vec::with_capacity(2048 * 64));
            for position in 0..2048 {
                for pair in 0..64 {
                    let angle = position as f32 * 1000000.0_f32.powf(-(2.0 * pair as f32) / 128.0);
                    cos.push(angle.cos());
                    sin.push(angle.sin());
                }
            }
            (cos, sin)
        };
        let current = || rope_tables(1000000.0, 128, 0, 2048).unwrap();
        assert_eq!(current(), original());
        black_box(current());
        black_box(original());
        let mut samples = Vec::new();
        for pair in 0..3 {
            let mut times = [0.0; 2];
            for kind in if pair % 2 == 0 { [0, 1] } else { [1, 0] } {
                let started = Instant::now();
                for _ in 0..20 {
                    black_box(if kind == 0 { original() } else { current() });
                }
                times[kind] = started.elapsed().as_secs_f64() * 1000.0;
            }
            samples.push(serde_json::json!({"reference_ms":times[0],"current_ms":times[1]}));
        }
        let report = serde_json::json!({"head_dim":128,"tokens":2048,"iterations":20,"samples":samples,
            "cache_state":"warmup; no exclusive-host or system-cache guarantee","bit_exact":true});
        println!("rope_table_benchmark={report}");
        if let Some(path) = std::env::var_os("QUANTINFER_ROPE_BENCH_REPORT") {
            std::fs::write(path, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
        }
    }
}
