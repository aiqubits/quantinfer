//! Token selection and streaming generation.

use quantinfer_core::Tensor;

use crate::{DecoderModel, KvCache, Qwen3Model, Result, RuntimeError, StreamControl, TokenSink};

#[derive(Debug, Clone, PartialEq)]
pub struct GenerationConfig {
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub eos_token_id: Option<usize>,
    pub additional_eos_token_ids: Vec<usize>,
    pub seed: u64,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            temperature: 0.0,
            top_k: None,
            top_p: None,
            eos_token_id: None,
            additional_eos_token_ids: Vec::new(),
            seed: 0,
        }
    }
}

impl GenerationConfig {
    pub fn with_eos_ids(mut self, ids: &[usize]) -> Self {
        self.eos_token_id = ids.first().copied();
        self.additional_eos_token_ids = ids.iter().skip(1).copied().collect();
        self
    }

    pub fn is_eos(&self, token: usize) -> bool {
        self.eos_token_id == Some(token) || self.additional_eos_token_ids.contains(&token)
    }

    pub fn validate(&self) -> Result<()> {
        if self.max_new_tokens == 0 {
            return Err(RuntimeError::InvalidInput(
                "max_new_tokens must be greater than zero".to_owned(),
            ));
        }
        if self.temperature < 0.0 || !self.temperature.is_finite() {
            return Err(RuntimeError::InvalidInput(
                "temperature must be finite and non-negative".to_owned(),
            ));
        }
        if self.top_k == Some(0) {
            return Err(RuntimeError::InvalidInput(
                "top_k must be greater than zero when provided".to_owned(),
            ));
        }
        if let Some(top_p) = self.top_p {
            if !(0.0..=1.0).contains(&top_p) || !top_p.is_finite() || top_p == 0.0 {
                return Err(RuntimeError::InvalidInput(
                    "top_p must be finite and in the range (0, 1]".to_owned(),
                ));
            }
        }
        Ok(())
    }
}

pub fn argmax(logits: &Tensor) -> Result<usize> {
    let values = logits.as_f32()?;
    if values.is_empty() {
        return Err(RuntimeError::InvalidInput(
            "logits cannot be empty".to_owned(),
        ));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(RuntimeError::InvalidInput(
            "logits must contain only finite values".to_owned(),
        ));
    }
    let mut best_index = 0;
    for (index, value) in values.iter().copied().enumerate().skip(1) {
        if value > values[best_index] {
            best_index = index;
        }
    }
    Ok(best_index)
}

pub fn select_token(logits: &Tensor, config: &GenerationConfig) -> Result<usize> {
    select_token_at(logits, config, 0)
}

// Token ID breaks every tie, including at the partition boundary. Sorting
// this exact prefix preserves the order of the f64 sums for seeded sampling.
fn rank_candidates(candidates: &mut Vec<(usize, f64)>, top_k: Option<usize>) {
    let compare = |left: &(usize, f64), right: &(usize, f64)| {
        right.1.total_cmp(&left.1).then(left.0.cmp(&right.0))
    };
    if let Some(k) = top_k.filter(|&k| k < candidates.len()) {
        candidates.select_nth_unstable_by(k, compare);
        candidates.truncate(k);
    }
    candidates.sort_unstable_by(compare);
}

/// Counter-based sampling. Only this request's emitted count advances its stream.
pub fn select_token_at(logits: &Tensor, config: &GenerationConfig, step: usize) -> Result<usize> {
    select_excluding_at(logits, config, step, &[])
}

/// Session suppression lists are sorted and deduplicated once per request.
pub(crate) fn select_excluding_at(
    logits: &Tensor,
    config: &GenerationConfig,
    step: usize,
    suppressed: &[usize],
) -> Result<usize> {
    config.validate()?;
    if config.temperature == 0.0 && suppressed.is_empty() {
        return argmax(logits);
    }
    let values = logits.as_f32()?;
    if values.is_empty() {
        return Err(RuntimeError::InvalidInput(
            "logits cannot be empty".to_owned(),
        ));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(RuntimeError::InvalidInput(
            "logits must contain only finite values".to_owned(),
        ));
    }
    if suppressed.last().is_some_and(|&id| id >= values.len()) || suppressed.len() >= values.len() {
        return Err(RuntimeError::InvalidInput(
            "invalid suppression list or no tokens left".into(),
        ));
    }
    let mut excluded = suppressed.iter().copied().peekable();
    if config.temperature == 0. {
        let mut best = f32::NEG_INFINITY;
        let mut token = 0;
        for (id, &value) in values.iter().enumerate() {
            if excluded.next_if_eq(&id).is_none() && value > best {
                token = id;
                best = value;
            }
        }
        return Ok(token);
    }
    // Keep the sampling calculation in f64. A positive f32 temperature can be
    // subnormal, and dividing an ordinary f32 logit by it would otherwise
    // produce infinities even though both inputs passed validation.
    let temperature = f64::from(config.temperature);
    let mut candidates: Vec<(usize, f64)> = values
        .iter()
        .copied()
        .enumerate()
        .map(|(index, value)| (index, f64::from(value) / temperature))
        .collect();
    if !suppressed.is_empty() {
        candidates.retain(|(id, _)| excluded.next_if_eq(id).is_none());
    }
    rank_candidates(&mut candidates, config.top_k);
    let maximum = candidates[0].1;
    for (_, weight) in &mut candidates {
        *weight = (*weight - maximum).exp();
    }
    let mut total: f64 = candidates.iter().map(|c| c.1).sum();
    if let Some(top_p) = config.top_p {
        let mut cumulative = 0.;
        for (i, (_, weight)) in candidates.iter().enumerate() {
            cumulative += weight;
            if cumulative >= total * f64::from(top_p) {
                total = cumulative;
                candidates.truncate(i + 1);
                break;
            }
        }
    }
    let target = deterministic_unit(config.seed, step) * total;
    let mut cumulative = 0.;
    for &(index, weight) in &candidates {
        cumulative += weight;
        if target < cumulative {
            return Ok(index);
        }
    }
    candidates
        .last()
        .map(|(index, _)| *index)
        .ok_or_else(|| RuntimeError::InvalidInput("sampling candidate set is empty".to_owned()))
}

pub fn generate_qwen3_stream<B, S>(
    model: &Qwen3Model<B>,
    prompt_tokens: &[usize],
    cache: &mut KvCache,
    config: &GenerationConfig,
    sink: &mut S,
) -> Result<Vec<usize>>
where
    B: quantinfer_kernel::KernelBackend,
    S: TokenSink,
{
    generate_stream(model, prompt_tokens, cache, config, sink)
}

/// Emit selected token IDs from either supported decoder, using the supplied KV cache.
///
/// On success the cache includes the prompt and all but the last emitted token.
/// Feed that token once when continuing, whether generation stopped at a length
/// limit, an EOS token, or a request from the sink.
pub fn generate_stream<M, S>(
    model: &M,
    prompt_tokens: &[usize],
    cache: &mut KvCache,
    config: &GenerationConfig,
    sink: &mut S,
) -> Result<Vec<usize>>
where
    M: DecoderModel + ?Sized,
    S: TokenSink + ?Sized,
{
    generate_stream_with_prefill(
        model,
        prompt_tokens,
        cache,
        config,
        prompt_tokens.len(),
        sink,
    )
}

/// Streaming generation with a bounded number of prompt tokens per forward pass.
/// The final token remains unconsumed, as in [`generate_stream`].
pub fn generate_stream_with_prefill<M, S>(
    model: &M,
    prompt_tokens: &[usize],
    cache: &mut KvCache,
    config: &GenerationConfig,
    prefill_chunk_size: usize,
    sink: &mut S,
) -> Result<Vec<usize>>
where
    M: DecoderModel + ?Sized,
    S: TokenSink + ?Sized,
{
    config.validate()?;
    if prompt_tokens.is_empty() {
        return Err(RuntimeError::InvalidInput(
            "streaming generation requires a non-empty prompt".to_owned(),
        ));
    }
    let mut logits = model.prefill_last(prompt_tokens, cache, prefill_chunk_size)?;
    let mut generated = Vec::with_capacity(config.max_new_tokens);
    for step in 0..config.max_new_tokens {
        let next = select_token_at(&last_logits(&logits)?, config, step)?;
        generated.push(next);
        let control = sink.on_token(next)?;
        if config.is_eos(next)
            || control == StreamControl::Stop
            || generated.len() == config.max_new_tokens
        {
            break;
        }
        logits = model.forward_last(&[next], cache)?;
    }
    Ok(generated)
}

pub(crate) fn last_logits(logits: &Tensor) -> Result<Tensor> {
    let dims = logits.shape().dims();
    if dims.len() != 2 || dims[0] == 0 || dims[1] == 0 {
        return Err(RuntimeError::InvalidInput(
            "model logits must have shape [tokens, vocab]".to_owned(),
        ));
    }
    let values = logits.as_f32()?;
    let vocab_size = dims[1];
    let start = (dims[0] - 1) * vocab_size;
    Ok(Tensor::from_f32(
        vec![vocab_size],
        values[start..].to_vec(),
    )?)
}

fn deterministic_unit(seed: u64, step: usize) -> f64 {
    // SplitMix64, indexed directly so batch order cannot affect the sequence.
    let mut z = seed.wrapping_add(
        (step as u64)
            .wrapping_add(1)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15),
    );
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
}

#[cfg(test)]
mod ranking {
    use super::*;
    fn scores(n: usize) -> Vec<(usize, f64)> {
        (0..n)
            .map(|i| {
                (
                    i,
                    match i % 7 {
                        0 => -0.0,
                        1 => 0.0,
                        _ => ((i * 9127) % 89) as f64 - 44.,
                    },
                )
            })
            .collect()
    }
    #[test]
    fn partial_rank_matches_full_sort_with_duplicate_logits() {
        let original = scores(257);
        let mut expected = original.clone();
        expected.sort_by(|a, b| b.1.total_cmp(&a.1));
        for k in 1..=original.len() + 1 {
            let mut actual = original.clone();
            rank_candidates(&mut actual, Some(k));
            assert_eq!(actual, &expected[..k.min(expected.len())]);
        }
    }
    #[test]
    #[ignore = "manual release test for Qwen vocabulary"]
    fn top_k_probe() {
        let original = scores(151936);
        let mut timings = [[0.; 9]; 2];
        let [old, new] = &mut timings;
        for (i, (a, b)) in old.iter_mut().zip(new).enumerate() {
            let pair = [a, b];
            for j in [i % 2, 1 - i % 2] {
                let mut data = original.clone();
                let start = std::time::Instant::now();
                rank_candidates(&mut data, (j == 1).then_some(40));
                *pair[j] = start.elapsed().as_secs_f64() * 1000.;
                std::hint::black_box(data);
            }
        }
        for samples in &mut timings {
            samples.sort_by(f64::total_cmp)
        }
        eprintln!(
            "151936 logits full sort {:.4} ms, top 40 {:.4} ms",
            timings[0][4], timings[1][4]
        );
    }
}
