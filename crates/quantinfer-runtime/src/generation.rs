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

fn finite_logits(values: &[f32]) -> bool {
    let (blocks, tail) = values.as_chunks::<16>();
    blocks
        .iter()
        .all(|block| block.iter().fold(true, |ok, x| ok & x.is_finite()))
        && tail.iter().all(|x| x.is_finite())
}

// Session suppression IDs are sorted and unique. Visit contiguous runs in
// token order without allocating a mask the size of the vocabulary.
fn eligible<'a>(
    values: &'a [f32],
    suppressed: &'a [usize],
) -> impl Iterator<Item = (usize, &'a [f32])> {
    suppressed
        .iter()
        .copied()
        .chain(std::iter::once(values.len()))
        .scan(0, move |next, end| {
            let start = *next;
            *next = end + 1;
            Some((start, &values[start..end]))
        })
}

fn greedy(values: &[f32], suppressed: &[usize]) -> usize {
    let (mut best, mut token) = (f32::NEG_INFINITY, 0);
    for (start, slice) in eligible(values, suppressed) {
        let (blocks, tail) = slice.as_chunks::<16>();
        if !blocks.is_empty() {
            let mut peaks = [f32::NEG_INFINITY; 16];
            let mut ids = [0usize; 16];
            for (block, x) in blocks.iter().enumerate() {
                for lane in 0..16 {
                    if x[lane] > peaks[lane] {
                        peaks[lane] = x[lane];
                        ids[lane] = block;
                    }
                }
            }
            // The first equal value wins even for opposite signs of zero.
            for lane in 0..16 {
                let id = start + ids[lane] * 16 + lane;
                if peaks[lane] > best || (peaks[lane] == best && id < token) {
                    best = peaks[lane];
                    token = id;
                }
            }
        }
        for (i, &x) in tail.iter().enumerate() {
            if x > best {
                best = x;
                token = start + blocks.len() * 16 + i;
            }
        }
    }
    token
}

fn compare(left: &(usize, f64), right: &(usize, f64)) -> std::cmp::Ordering {
    right.1.total_cmp(&left.1).then(left.0.cmp(&right.0))
}

// Dividing finite f32 logits by a positive f32 temperature in f64
// preserves their strict order, including signed zeros. Keep the original
// f64 scaling for every survivor before computing any probabilities.
fn ranked_logits(
    values: &[f32],
    suppressed: &[usize],
    temperature: f64,
    top_k: Option<usize>,
) -> Vec<(usize, f64)> {
    let len = values.len() - suppressed.len();
    let k = top_k.unwrap_or(len).min(len);
    if k > 512 || k > len / 8 {
        let mut out: Vec<_> = values
            .iter()
            .enumerate()
            .map(|(id, &x)| (id, f64::from(x) / temperature))
            .collect();
        if !suppressed.is_empty() {
            let mut excluded = suppressed.iter().copied().peekable();
            out.retain(|(id, _)| excluded.next_if_eq(id).is_none());
        }
        rank_candidates(&mut out, top_k);
        return out;
    }
    // IDs arrive in ascending order, so a tie at the cutoff always loses.
    let mut out = Vec::with_capacity(k * 2);
    let mut cutoff = f32::NEG_INFINITY;
    for (start, slice) in eligible(values, suppressed) {
        for (i, &x) in slice.iter().enumerate() {
            if x.total_cmp(&cutoff).is_gt() {
                out.push((start + i, f64::from(x)));
                if out.len() == 2 * k {
                    let (_, threshold, _) = out.select_nth_unstable_by(k - 1, compare);
                    cutoff = threshold.1 as f32;
                    out.truncate(k);
                }
            }
        }
    }
    rank_candidates(&mut out, top_k);
    for (_, x) in &mut out {
        *x /= temperature;
    }
    out
}

fn checked_logits(logits: &Tensor) -> Result<&[f32]> {
    let values = logits.as_f32()?;
    if values.is_empty() {
        return Err(RuntimeError::InvalidInput(
            "logits cannot be empty".to_owned(),
        ));
    }
    if !finite_logits(values) {
        return Err(RuntimeError::InvalidInput(
            "logits must contain only finite values".to_owned(),
        ));
    }
    Ok(values)
}

pub fn argmax(logits: &Tensor) -> Result<usize> {
    let values = checked_logits(logits)?;
    Ok(greedy(values, &[]))
}

pub fn select_token(logits: &Tensor, config: &GenerationConfig) -> Result<usize> {
    select_token_at(logits, config, 0)
}

// Token ID breaks every tie, including at the partition boundary. Sorting
// this exact prefix preserves the order of the f64 sums for seeded sampling.
fn rank_candidates(candidates: &mut Vec<(usize, f64)>, top_k: Option<usize>) {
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
    let values = checked_logits(logits)?;
    if suppressed.last().is_some_and(|&id| id >= values.len()) || suppressed.len() >= values.len() {
        return Err(RuntimeError::InvalidInput(
            "invalid suppression list or no tokens left".into(),
        ));
    }
    if config.temperature == 0. {
        return Ok(greedy(values, suppressed));
    }
    // Keep the sampling calculation in f64. A positive f32 temperature can be
    // subnormal, and dividing an ordinary f32 logit by it would otherwise
    // produce infinities even though both inputs passed validation.
    let temperature = f64::from(config.temperature);
    let mut candidates = ranked_logits(values, suppressed, temperature, config.top_k);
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
    fn streamed_candidates_match_full_ranking_and_bound_workspace() {
        // Adjacent finite extremes, both zeros and repeated scores put ties
        // on either side of a partition. Check the original f64 bits too.
        let mut raw: Vec<_> = (0..4861)
            .map(|i| match i % 109 {
                0 => f32::MAX,
                1 => f32::from_bits(f32::MAX.to_bits() - 1),
                2 => -f32::MAX,
                3 => f32::from_bits(1),
                4 => -f32::from_bits(1),
                5 => -0.,
                6 => 0.,
                _ => ((i * 649) % 283) as f32 - 137.,
            })
            .collect();
        let skip = [0, 1, 17, 18, 529, 4860];
        for order in 0..4 {
            match order {
                1 => raw.sort_by(f32::total_cmp),
                2 => raw.reverse(),
                3 => {
                    for (i, x) in raw.iter_mut().enumerate() {
                        *x = if i % 3 == 0 { 0. } else { -0. };
                    }
                }
                _ => {}
            }
            for excluded in [&[][..], &skip[..]] {
                for t in [f32::from_bits(1), 0.87, f32::MAX] {
                    let temperature = f64::from(t);
                    let mut reference: Vec<_> = raw
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| !excluded.contains(i))
                        .map(|(i, x)| (i, f64::from(*x) / temperature))
                        .collect();
                    reference.sort_by(|a, b| b.1.total_cmp(&a.1));
                    for k in [1, 2, 17, 40, 128, 511, 512, 513, 4096, usize::MAX] {
                        let out = ranked_logits(&raw, excluded, temperature, Some(k));
                        assert_eq!(out.len(), k.min(reference.len()));
                        if k <= 512 {
                            assert!(out.capacity() <= 2 * k);
                        }
                        for (got, want) in out.iter().zip(&reference) {
                            assert_eq!((got.0, got.1.to_bits()), (want.0, want.1.to_bits()));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn greedy_keeps_first_max_across_lanes_tails_and_suppressed_runs() {
        for n in 1..=133 {
            let x: Vec<_> = (0..n).map(|i| ((i * 67) % 11) as f32 - 5.).collect();
            let logits = Tensor::from_f32(vec![n], x.clone()).unwrap();
            for step in [2, 3, 16, 31, 137] {
                let skip: Vec<_> = (0..n).filter(|&i| i % step == 1).collect();
                let want = (0..n)
                    .filter(|i| !skip.contains(i))
                    .reduce(|a, b| if x[b] > x[a] { b } else { a })
                    .unwrap();
                assert_eq!(
                    select_excluding_at(&logits, &GenerationConfig::default(), 0, &skip).unwrap(),
                    want
                );
            }
        }
        let mut x = vec![-1.; 65];
        x[15] = -0.;
        x[16] = 0.;
        x[64] = 0.;
        assert_eq!(greedy(&x, &[]), 15);
        assert_eq!(greedy(&x, &[15, 16]), 64);
        for i in [0, 2, 15, 16, 31, 48, 63, 64] {
            for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut data = x.clone();
                data[i] = invalid;
                let y = Tensor::from_f32(vec![65], data).unwrap();
                assert!(argmax(&y).is_err());
                assert!(select_excluding_at(&y, &GenerationConfig::default(), 0, &[i]).is_err());
            }
        }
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
