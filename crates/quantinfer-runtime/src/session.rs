//! Request-local state for incremental token generation.

use std::sync::Arc;

use quantinfer_core::Tensor;

use crate::{
    last_logits, DecodeBatchItem, DecoderModel, GenerationConfig, KvCache, Result, RuntimeError,
};

impl<M: DecoderModel + ?Sized> DecoderModel for &M {
    fn forward(&self, token_ids: &[usize], cache: &mut KvCache) -> Result<quantinfer_core::Tensor> {
        (**self).forward(token_ids, cache)
    }

    fn forward_last(&self, token_ids: &[usize], cache: &mut KvCache) -> Result<Tensor> {
        (**self).forward_last(token_ids, cache)
    }

    fn prefill_cache(&self, token_ids: &[usize], cache: &mut KvCache) -> Result<()> {
        (**self).prefill_cache(token_ids, cache)
    }

    fn prefill_last(
        &self,
        token_ids: &[usize],
        cache: &mut KvCache,
        chunk_size: usize,
    ) -> Result<Tensor> {
        (**self).prefill_last(token_ids, cache, chunk_size)
    }

    fn forward_batch(
        &self,
        batch: &mut [DecodeBatchItem<'_>],
    ) -> Vec<Result<quantinfer_core::Tensor>> {
        (**self).forward_batch(batch)
    }
}

impl<M: DecoderModel + ?Sized> DecoderModel for Arc<M> {
    fn forward(&self, token_ids: &[usize], cache: &mut KvCache) -> Result<quantinfer_core::Tensor> {
        (**self).forward(token_ids, cache)
    }

    fn forward_last(&self, token_ids: &[usize], cache: &mut KvCache) -> Result<Tensor> {
        (**self).forward_last(token_ids, cache)
    }

    fn prefill_cache(&self, token_ids: &[usize], cache: &mut KvCache) -> Result<()> {
        (**self).prefill_cache(token_ids, cache)
    }

    fn prefill_last(
        &self,
        token_ids: &[usize],
        cache: &mut KvCache,
        chunk_size: usize,
    ) -> Result<Tensor> {
        (**self).prefill_last(token_ids, cache, chunk_size)
    }

    fn forward_batch(
        &self,
        batch: &mut [DecodeBatchItem<'_>],
    ) -> Vec<Result<quantinfer_core::Tensor>> {
        (**self).forward_batch(batch)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeStopReason {
    Eos,
    MaxTokens,
    Cancelled,
    TimedOut,
    Failed,
}

enum DecodeInput {
    Prompt(Vec<usize>, usize),
    Token(usize),
    Finished(DecodeStopReason),
}

impl DecodeInput {
    fn tokens(&self) -> Option<&[usize]> {
        match self {
            Self::Prompt(tokens, start) => Some(&tokens[*start..]),
            Self::Token(token) => Some(std::slice::from_ref(token)),
            Self::Finished(_) => None,
        }
    }
}

/// Advances one request by one token. KV state is owned by the session.
pub struct DecodeSession<M> {
    model: M,
    cache: KvCache,
    config: GenerationConfig,
    suppressed: Vec<usize>,
    next_input: DecodeInput,
    emitted: usize,
}

impl<M: DecoderModel> DecodeSession<M> {
    pub fn new(
        model: M,
        cache: KvCache,
        prompt_tokens: Vec<usize>,
        config: GenerationConfig,
    ) -> Result<Self> {
        config.validate()?;
        if prompt_tokens.is_empty() {
            return Err(RuntimeError::InvalidInput(
                "decode session requires a prompt".to_owned(),
            ));
        }
        if cache.layers.iter().any(|layer| layer.sequence_length != 0) {
            return Err(RuntimeError::InvalidInput(
                "decode session requires an empty KV cache".to_owned(),
            ));
        }
        if prompt_tokens
            .len()
            .checked_add(config.max_new_tokens)
            .is_none_or(|length| length > cache.max_sequence_length)
        {
            return Err(RuntimeError::InvalidInput(
                "prompt and generation exceed the KV cache capacity".to_owned(),
            ));
        }
        Ok(Self {
            model,
            cache,
            config,
            suppressed: Vec::new(),
            next_input: DecodeInput::Prompt(prompt_tokens, 0),
            emitted: 0,
        })
    }

    /// Exclude these IDs before greedy selection or top-k/top-p sampling.
    /// This does not change the EOS termination policy of other IDs.
    pub fn with_suppressed_tokens(mut self, mut ids: Vec<usize>) -> Self {
        ids.sort_unstable();
        ids.dedup();
        self.suppressed = ids;
        self
    }

    pub fn cache(&self) -> &KvCache {
        &self.cache
    }

    pub(crate) fn model(&self) -> &M {
        &self.model
    }

    pub(crate) fn is_decoding(&self) -> bool {
        matches!(self.next_input, DecodeInput::Token(_))
    }

    pub(crate) fn pending_tokens(&self) -> usize {
        self.next_input.tokens().map_or(0, <[usize]>::len)
    }

    /// Process one non-final causal prompt chunk. The scheduler gives other
    /// requests a turn and checks cancellation before the next chunk.
    pub(crate) fn prefill_chunk(&mut self, limit: usize) -> Result<()> {
        let DecodeInput::Prompt(prompt, start) = &mut self.next_input else {
            return Err(RuntimeError::InvalidInput(
                "expected an active prompt".into(),
            ));
        };
        let end = *start + limit;
        self.model
            .prefill_cache(&prompt[*start..end], &mut self.cache)?;
        *start = end;
        Ok(())
    }

    pub fn stop_reason(&self) -> Option<DecodeStopReason> {
        match self.next_input {
            DecodeInput::Finished(reason) => Some(reason),
            DecodeInput::Prompt(..) | DecodeInput::Token(_) => None,
        }
    }

    pub fn cancel(&mut self) -> bool {
        if self.stop_reason().is_some() {
            return false;
        }
        self.next_input = DecodeInput::Finished(DecodeStopReason::Cancelled);
        true
    }

    /// Prefill on the first call and decode the previous token on subsequent calls.
    pub fn step(&mut self) -> Result<Option<usize>> {
        if self.stop_reason().is_some() {
            return Ok(None);
        }
        // Any error ends the session because the decoder may have advanced some cache layers.
        let input = std::mem::replace(
            &mut self.next_input,
            DecodeInput::Finished(DecodeStopReason::Failed),
        );
        let logits = match input {
            DecodeInput::Prompt(prompt, start) => {
                self.model.forward_last(&prompt[start..], &mut self.cache)?
            }
            DecodeInput::Token(token) => self.model.forward_last(&[token], &mut self.cache)?,
            DecodeInput::Finished(_) => unreachable!("the session was active"),
        };
        self.accept_logits(&last_logits(&logits)?).map(Some)
    }

    fn accept_logits(&mut self, logits: &Tensor) -> Result<usize> {
        let token = crate::generation::select_excluding_at(
            logits,
            &self.config,
            self.emitted,
            &self.suppressed,
        )?;
        self.emitted += 1;
        self.next_input = if self.config.is_eos(token) {
            DecodeInput::Finished(DecodeStopReason::Eos)
        } else if self.emitted == self.config.max_new_tokens {
            DecodeInput::Finished(DecodeStopReason::MaxTokens)
        } else {
            DecodeInput::Token(token)
        };
        Ok(token)
    }
}

impl<M: DecoderModel> DecodeSession<Arc<M>> {
    /// The scheduler groups active sessions sharing one model allocation.
    pub(crate) fn step_batch(sessions: &mut [&mut Self]) -> Vec<Result<usize>> {
        let model = sessions[0].model.clone();
        let mut items: Vec<_> = sessions
            .iter_mut()
            .map(|session| DecodeBatchItem {
                tokens: session
                    .next_input
                    .tokens()
                    .expect("batch sessions are active"),
                cache: &mut session.cache,
            })
            .collect();
        let mut outputs = model.forward_batch(&mut items);
        if outputs.len() != sessions.len() {
            outputs = vec![
                Err(RuntimeError::InvalidInput(
                    "decoder returned an invalid batch result count".to_owned()
                ));
                sessions.len()
            ];
        }
        sessions
            .iter_mut()
            .zip(outputs)
            .map(|(session, logits)| {
                session.next_input = DecodeInput::Finished(DecodeStopReason::Failed);
                session.accept_logits(&logits?)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use quantinfer_core::Tensor;

    use super::*;

    struct Increment;

    impl DecoderModel for Increment {
        fn forward(&self, tokens: &[usize], cache: &mut KvCache) -> Result<Tensor> {
            let kv = Tensor::from_f32(vec![tokens.len(), 1, 2], vec![0.0; tokens.len() * 2])?;
            cache.append(0, &kv, &kv)?;
            let token = *tokens.last().unwrap();
            if token >= 8 {
                return Err(RuntimeError::InvalidInput(
                    "fixture token out of range".to_owned(),
                ));
            }
            let mut logits = vec![0.0; 8];
            logits[(token + 1) % 8] = 1.0;
            Ok(Tensor::from_f32(vec![1, 8], logits)?)
        }
    }

    fn session(prompt: Vec<usize>, eos: Option<usize>) -> DecodeSession<Arc<Increment>> {
        DecodeSession::new(
            Arc::new(Increment),
            KvCache::new(1, 8, 1, 2).unwrap(),
            prompt,
            GenerationConfig {
                max_new_tokens: 3,
                eos_token_id: eos,
                ..GenerationConfig::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn suppression_is_request_local_and_precedes_sampling() {
        let logits = Tensor::from_f32(vec![1, 5], vec![1., 4., 9., 4., 8.]).unwrap();
        for temperature in [0., 0.8] {
            let mut a = session(vec![1], Some(1)).with_suppressed_tokens(vec![4, 2, 2]);
            a.config.temperature = temperature;
            a.config.top_k = Some(1);
            a.config.top_p = Some(0.5);
            assert_eq!(a.accept_logits(&logits).unwrap(), 1);
            assert!(matches!(
                a.next_input,
                DecodeInput::Finished(DecodeStopReason::Eos)
            ));
            let mut b = session(vec![1], None);
            assert_eq!(b.accept_logits(&logits).unwrap(), 2);
        }
        for ids in [vec![5], (0..5).collect()] {
            assert!(session(vec![1], None)
                .with_suppressed_tokens(ids)
                .accept_logits(&logits)
                .is_err());
        }
        let invalid = Tensor::from_f32(vec![2], vec![1., f32::NAN]).unwrap();
        assert!(session(vec![1], None)
            .with_suppressed_tokens(vec![1])
            .accept_logits(&invalid)
            .is_err());
    }

    #[test]
    fn advances_isolated_requests_and_stops_on_eos_or_cancellation() {
        let mut first = session(vec![1, 2], Some(4));
        let mut second = session(vec![5], None);
        assert_eq!(first.step().unwrap(), Some(3));
        assert_eq!(second.step().unwrap(), Some(6));
        assert_eq!(first.step().unwrap(), Some(4));
        assert_eq!(first.stop_reason(), Some(DecodeStopReason::Eos));
        assert_eq!(first.cache().sequence_length(0).unwrap(), 3);
        assert_eq!(second.cache().sequence_length(0).unwrap(), 1);
        assert!(second.cancel());
        assert_eq!(second.stop_reason(), Some(DecodeStopReason::Cancelled));
        assert_eq!(second.step().unwrap(), None);
        assert_eq!(first.step().unwrap(), None);
    }

    #[test]
    fn does_not_retry_after_a_decoder_partially_writes_the_cache() {
        let mut failed = session(vec![99], None);
        assert!(failed.step().is_err());
        assert_eq!(failed.cache().sequence_length(0).unwrap(), 1);
        assert_eq!(failed.stop_reason(), Some(DecodeStopReason::Failed));
        assert_eq!(failed.step().unwrap(), None);
    }
}
