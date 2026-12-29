//! Request admission and round-robin decode scheduling.

use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::{DecodeSession, DecodeStopReason, DecoderModel, Result, RuntimeError};

#[derive(Debug, Clone, PartialEq)]
pub enum DecodeEvent {
    Token {
        request_id: u64,
        token_id: usize,
        stop_reason: Option<DecodeStopReason>,
    },
    Stopped {
        request_id: u64,
        reason: DecodeStopReason,
    },
    Failed {
        request_id: u64,
        error: RuntimeError,
    },
}

struct QueuedDecode<M> {
    id: u64,
    session: DecodeSession<M>,
    deadline: Option<Instant>,
}

impl<M> QueuedDecode<M> {
    fn timed_out(&self) -> bool {
        self.deadline
            .is_some_and(|deadline| Instant::now() >= deadline)
    }

    fn timeout_event(&self) -> DecodeEvent {
        DecodeEvent::Stopped {
            request_id: self.id,
            reason: DecodeStopReason::TimedOut,
        }
    }
}

impl<M: DecoderModel> QueuedDecode<M> {
    fn step(&mut self) -> DecodeEvent {
        if self.timed_out() {
            return self.timeout_event();
        }
        let step = self.session.step();
        self.event_after_step(step)
    }

    fn event_after_step(&self, step: Result<Option<usize>>) -> DecodeEvent {
        if self.timed_out() {
            return self.timeout_event();
        }
        let request_id = self.id;
        match step {
            Ok(Some(token_id)) => DecodeEvent::Token {
                request_id,
                token_id,
                stop_reason: self.session.stop_reason(),
            },
            Ok(None) => DecodeEvent::Stopped {
                request_id,
                reason: self.session.stop_reason().expect("session finished"),
            },
            Err(error) => DecodeEvent::Failed { request_id, error },
        }
    }
}

/// Reserves KV capacity at admission and advances one runnable request per poll.
pub struct DecodeScheduler<M> {
    ready: VecDeque<QueuedDecode<M>>,
    next_id: u64,
    maximum_requests: usize,
    maximum_kv_bytes: usize,
    reserved_kv_bytes: usize,
}

impl<M: DecoderModel> DecodeScheduler<M> {
    pub fn new(maximum_requests: usize, maximum_kv_bytes: usize) -> Result<Self> {
        if maximum_requests == 0 || maximum_kv_bytes == 0 {
            return Err(RuntimeError::InvalidInput(
                "scheduler quotas must be positive".to_owned(),
            ));
        }
        Ok(Self {
            ready: VecDeque::new(),
            next_id: 1,
            maximum_requests,
            maximum_kv_bytes,
            reserved_kv_bytes: 0,
        })
    }

    pub fn pending_requests(&self) -> usize {
        self.ready.len()
    }

    pub fn reserved_kv_bytes(&self) -> usize {
        self.reserved_kv_bytes
    }

    pub fn submit(&mut self, session: DecodeSession<M>, timeout: Option<Duration>) -> Result<u64> {
        if session.stop_reason().is_some() {
            return Err(RuntimeError::InvalidInput(
                "cannot queue a stopped request".to_owned(),
            ));
        }
        if self.ready.len() >= self.maximum_requests {
            return Err(RuntimeError::InvalidInput(
                "scheduler request quota exceeded".to_owned(),
            ));
        }
        let reserved = self
            .reserved_kv_bytes
            .checked_add(session.cache().capacity_bytes())
            .filter(|bytes| *bytes <= self.maximum_kv_bytes)
            .ok_or_else(|| RuntimeError::InvalidInput("scheduler KV quota exceeded".to_owned()))?;
        let deadline = timeout
            .map(|duration| {
                Instant::now().checked_add(duration).ok_or_else(|| {
                    RuntimeError::InvalidInput("scheduler deadline overflows the clock".to_owned())
                })
            })
            .transpose()?;
        let id = self.next_id;
        self.next_id = id.checked_add(1).ok_or_else(|| {
            RuntimeError::InvalidInput("scheduler request IDs are exhausted".to_owned())
        })?;
        self.ready.push_back(QueuedDecode {
            id,
            session,
            deadline,
        });
        self.reserved_kv_bytes = reserved;
        Ok(id)
    }

    pub fn cancel(&mut self, request_id: u64) -> Option<DecodeEvent> {
        let index = self
            .ready
            .iter()
            .position(|request| request.id == request_id)?;
        let request = self.ready.remove(index)?;
        self.reserved_kv_bytes -= request.session.cache().capacity_bytes();
        Some(DecodeEvent::Stopped {
            request_id,
            reason: DecodeStopReason::Cancelled,
        })
    }

    /// Check the timeout before and after the decoder's indivisible forward pass.
    pub fn poll_next(&mut self) -> Option<DecodeEvent> {
        let mut request = self.ready.pop_front()?;
        let event = request.step();
        Some(self.finish_poll(request, event))
    }

    fn finish_poll(&mut self, request: QueuedDecode<M>, event: DecodeEvent) -> DecodeEvent {
        if matches!(
            event,
            DecodeEvent::Token {
                stop_reason: None,
                ..
            }
        ) {
            self.ready.push_back(request);
        } else {
            self.reserved_kv_bytes -= request.session.cache().capacity_bytes();
        }
        event
    }
}

impl<M: DecoderModel> DecodeScheduler<Arc<M>> {
    // A full prompt chunk excludes every decode token from that poll. If
    // the next prompt would do the same, give the oldest existing stream
    // one turn first. No decode poll can itself grant another turn, so
    // the displaced prompt remains next even under continuous decoding.
    fn interleave_stream(&mut self, max_sequences: NonZeroUsize, max_tokens: NonZeroUsize) {
        if max_sequences.get() == 1 || self.ready.len() < 2 {
            return;
        }
        let next = &self.ready[0];
        if next.timed_out()
            || next.session.is_decoding()
            || next.session.pending_tokens() < max_tokens.get()
        {
            return;
        }
        if let Some(index) = self
            .ready
            .iter()
            .position(|r| r.session.is_decoding() && !r.timed_out())
        {
            // Preserve the relative order of all remaining requests.
            let stream = self.ready.remove(index).expect("selected active stream");
            self.ready.push_front(stream);
        }
    }

    /// Bounded service poll. An empty event list may mean prefill made
    /// progress. The caller must keep polling while requests are pending.
    pub fn poll_chunked(
        &mut self,
        max_sequences: NonZeroUsize,
        max_tokens: NonZeroUsize,
    ) -> Vec<DecodeEvent> {
        if let Some(mut request) = self.ready.pop_front_if(|r| {
            !r.timed_out()
                && !r.session.is_decoding()
                && r.session.pending_tokens() >= max_tokens.get()
        }) {
            if request.session.pending_tokens() == max_tokens.get() {
                // The final chunk produces a token. Choose a waiting stream
                // before requeueing this request so it cannot promote itself.
                let event = request.step();
                if matches!(event, DecodeEvent::Token { .. }) {
                    self.interleave_stream(max_sequences, max_tokens);
                }
                return vec![self.finish_poll(request, event)];
            }
            let result = request.session.prefill_chunk(max_tokens.get());
            let event = if request.timed_out() {
                request.timeout_event()
            } else if let Err(error) = result {
                DecodeEvent::Failed {
                    request_id: request.id,
                    error,
                }
            } else {
                self.interleave_stream(max_sequences, max_tokens);
                self.ready.push_back(request);
                return Vec::new();
            };
            return vec![self.finish_poll(request, event)];
        }
        self.poll_batch(max_sequences, max_tokens)
    }

    /// Batch ready requests for the oldest request's model. A prompt larger than
    /// the batch token budget receives an exclusive step.
    pub fn poll_batch(
        &mut self,
        max_sequences: NonZeroUsize,
        max_tokens: NonZeroUsize,
    ) -> Vec<DecodeEvent> {
        let Some(first) = self.ready.front() else {
            return Vec::new();
        };
        let mut remaining = max_tokens
            .get()
            .saturating_sub(first.session.pending_tokens());
        if first.timed_out() || max_sequences.get() == 1 || remaining == 0 {
            return self.poll_next().into_iter().collect();
        }
        let mut batch = vec![self.ready.pop_front().expect("non-empty queue")];
        let mut index = 0;
        while batch.len() < max_sequences.get() && remaining > 0 && index < self.ready.len() {
            let request = &self.ready[index];
            let tokens = request.session.pending_tokens();
            if tokens <= remaining
                && !request.timed_out()
                && Arc::ptr_eq(request.session.model(), batch[0].session.model())
            {
                remaining -= tokens;
                batch.push(self.ready.remove(index).expect("selected ready request"));
            } else {
                index += 1;
            }
        }
        if batch.len() == 1 {
            let mut request = batch.pop().expect("one ready request");
            let event = request.step();
            return vec![self.finish_poll(request, event)];
        }
        let mut sessions: Vec<_> = batch
            .iter_mut()
            .map(|request| &mut request.session)
            .collect();
        let outputs = DecodeSession::step_batch(&mut sessions);
        batch
            .into_iter()
            .zip(outputs)
            .map(|(request, step)| {
                let event = request.event_after_step(step.map(Some));
                self.finish_poll(request, event)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use quantinfer_core::Tensor;

    use crate::{GenerationConfig, KvCache};

    use super::*;

    struct Fixed;

    impl DecoderModel for Fixed {
        fn forward(&self, _tokens: &[usize], _cache: &mut KvCache) -> Result<Tensor> {
            Ok(Tensor::from_f32(vec![1, 2], vec![0.0, 1.0])?)
        }
    }

    fn session(context: usize) -> DecodeSession<Fixed> {
        DecodeSession::new(
            Fixed,
            KvCache::new(1, context, 1, 1).unwrap(),
            vec![0],
            GenerationConfig {
                max_new_tokens: 2,
                ..GenerationConfig::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn schedules_requests_in_order_and_releases_their_quota() {
        let mut scheduler = DecodeScheduler::new(2, 64).unwrap();
        let first = scheduler.submit(session(4), None).unwrap();
        let second = scheduler.submit(session(4), None).unwrap();
        assert_eq!(scheduler.reserved_kv_bytes(), 64);
        assert!(scheduler.submit(session(4), None).is_err());
        for (request_id, stop_reason) in [
            (first, None),
            (second, None),
            (first, Some(DecodeStopReason::MaxTokens)),
        ] {
            assert_eq!(
                scheduler.poll_next(),
                Some(DecodeEvent::Token {
                    request_id,
                    token_id: 1,
                    stop_reason
                })
            );
        }
        assert_eq!(scheduler.reserved_kv_bytes(), 32);
        assert_eq!(
            scheduler.cancel(second),
            Some(DecodeEvent::Stopped {
                request_id: second,
                reason: DecodeStopReason::Cancelled,
            })
        );
        assert_eq!(scheduler.reserved_kv_bytes(), 0);
        assert_eq!(scheduler.poll_next(), None);
    }

    #[test]
    fn enforces_kv_quota_and_expires_requests_before_decoding() {
        let mut scheduler = DecodeScheduler::new(2, 32).unwrap();
        let request_id = scheduler.submit(session(4), Some(Duration::ZERO)).unwrap();
        assert!(scheduler.submit(session(4), None).is_err());
        assert_eq!(
            scheduler.poll_next(),
            Some(DecodeEvent::Stopped {
                request_id,
                reason: DecodeStopReason::TimedOut,
            })
        );
        assert_eq!(scheduler.pending_requests(), 0);
        assert_eq!(scheduler.reserved_kv_bytes(), 0);
    }

    #[test]
    fn batches_one_model_within_budget_and_admits_new_requests_between_steps() {
        #[derive(Default)]
        struct Counting(std::sync::Mutex<Vec<Vec<usize>>>);
        impl DecoderModel for Counting {
            fn forward(&self, _: &[usize], _: &mut KvCache) -> Result<Tensor> {
                Ok(Tensor::from_f32(vec![1, 2], vec![0.0, 1.0])?)
            }

            fn forward_batch(
                &self,
                batch: &mut [crate::DecodeBatchItem<'_>],
            ) -> Vec<Result<Tensor>> {
                self.0
                    .lock()
                    .unwrap()
                    .push(batch.iter().map(|item| item.tokens.len()).collect());
                batch
                    .iter()
                    .map(|_| Ok(Tensor::from_f32(vec![2], vec![0.0, 1.0])?))
                    .collect()
            }
        }
        let session = |model: &Arc<Counting>, prompt_len| {
            DecodeSession::new(
                model.clone(),
                KvCache::new(1, 8, 1, 1).unwrap(),
                vec![0; prompt_len],
                GenerationConfig {
                    max_new_tokens: 2,
                    ..GenerationConfig::default()
                },
            )
            .unwrap()
        };
        let model = Arc::new(Counting::default());
        let other = Arc::new(Counting::default());
        let mut scheduler = DecodeScheduler::new(5, 320).unwrap();
        let first = scheduler.submit(session(&model, 2), None).unwrap();
        let different = scheduler.submit(session(&other, 1), None).unwrap();
        let peer = scheduler.submit(session(&model, 1), None).unwrap();
        let oversized = scheduler.submit(session(&model, 4), None).unwrap();
        let ids = |events: Vec<DecodeEvent>| {
            events
                .into_iter()
                .map(|event| match event {
                    DecodeEvent::Token {
                        request_id,
                        token_id: 1,
                        ..
                    } => request_id,
                    other => panic!("unexpected event {other:?}"),
                })
                .collect::<Vec<_>>()
        };
        let width = NonZeroUsize::new(3).unwrap();
        assert_eq!(ids(scheduler.poll_batch(width, width)), [first, peer]);
        assert_eq!(ids(scheduler.poll_batch(width, width)), [different]);
        assert_eq!(ids(scheduler.poll_batch(width, width)), [oversized]);
        assert!(scheduler.cancel(first).is_some());
        let newcomer = scheduler.submit(session(&model, 2), None).unwrap();
        assert_eq!(ids(scheduler.poll_batch(width, width)), [peer, oversized]);
        assert_eq!(ids(scheduler.poll_batch(width, width)), [different]);
        assert_eq!(ids(scheduler.poll_batch(width, width)), [newcomer]);
        assert_eq!(*model.0.lock().unwrap(), [vec![2, 1], vec![1, 1]]);
        assert!(other.0.lock().unwrap().is_empty());
        assert_eq!(scheduler.reserved_kv_bytes(), 64);
    }
}

#[cfg(test)]
mod chunk_tests {
    use super::*;
    use crate::{GenerationConfig, KvCache};
    use quantinfer_core::Tensor;
    struct Causal;
    impl DecoderModel for Causal {
        fn forward(&self, tokens: &[usize], cache: &mut KvCache) -> Result<Tensor> {
            assert!(tokens.len() <= 2);
            let kv = Tensor::from_f32(vec![tokens.len(), 1, 1], vec![0.; tokens.len()])?;
            cache.append(0, &kv, &kv)?;
            Ok(Tensor::from_f32(
                vec![1, 2],
                if cache.sequence_length(0)? == 5 {
                    vec![0., 1.]
                } else {
                    vec![1., 0.]
                },
            )?)
        }
    }
    fn session(m: &Arc<Causal>, prompt: usize, count: usize) -> DecodeSession<Arc<Causal>> {
        DecodeSession::new(
            m.clone(),
            KvCache::new(1, 8, 1, 1).unwrap(),
            vec![0; prompt],
            GenerationConfig {
                max_new_tokens: count,
                ..Default::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn occupied_prompt_chunks_allow_one_decode_turn_without_starving_prompts() {
        let model = Arc::new(Causal);
        let mut scheduler = DecodeScheduler::new(4, 256).unwrap();
        let width = NonZeroUsize::new(2).unwrap();
        let a = scheduler.submit(session(&model, 2, 5), None).unwrap();
        let b = scheduler.submit(session(&model, 4, 1), None).unwrap();
        let c = scheduler.submit(session(&model, 4, 1), None).unwrap();
        let d = scheduler.submit(session(&model, 4, 1), None).unwrap();
        // Three non-final chunks and the first full final chunk all yield.
        // Only A is decoding before B finishes. No prompt loses its turn.
        for expected in [
            Some(a),
            None,
            Some(a),
            None,
            Some(a),
            None,
            Some(a),
            Some(b),
            Some(a),
            Some(c),
            Some(d),
        ] {
            let events = scheduler.poll_chunked(width, width);
            match expected {
                Some(id) => assert!(matches!(events.as_slice(),
                    [DecodeEvent::Token { request_id, .. }] if *request_id == id)),
                None => assert!(events.is_empty()),
            }
        }
        assert_eq!(scheduler.pending_requests(), 0);
        assert_eq!(scheduler.reserved_kv_bytes(), 0);
    }

    #[test]
    fn prompt_remainders_do_not_jump_the_queue_and_promoted_streams_can_cancel() {
        let model = Arc::new(Causal);
        let mut scheduler = DecodeScheduler::new(4, 256).unwrap();
        let width = NonZeroUsize::new(2).unwrap();
        let a = scheduler.submit(session(&model, 2, 4), None).unwrap();
        let b = scheduler.submit(session(&model, 3, 1), None).unwrap();
        let c = scheduler.submit(session(&model, 2, 1), None).unwrap();
        let d = scheduler.submit(session(&model, 2, 1), None).unwrap();
        assert!(matches!(scheduler.poll_chunked(width, width).as_slice(),
            [DecodeEvent::Token { request_id, .. }] if *request_id == a));
        assert!(scheduler.poll_chunked(width, width).is_empty());
        assert_eq!(scheduler.ready.front().unwrap().id, a);
        assert!(scheduler.cancel(a).is_some());
        // B's remaining single prompt token is still prefill.
        assert!(matches!(scheduler.poll_chunked(width, width).as_slice(),
            [DecodeEvent::Token { request_id, .. }] if *request_id == c));
        assert_eq!(scheduler.ready.front().unwrap().id, d);
        assert!(scheduler.cancel(d).is_some());
        assert!(matches!(scheduler.poll_chunked(width, width).as_slice(),
            [DecodeEvent::Token { request_id, .. }] if *request_id == b));
        assert_eq!(scheduler.reserved_kv_bytes(), 0);
    }

    #[test]
    fn long_prefill_yields_to_short_requests_and_releases_on_cancel() {
        let m = Arc::new(Causal);
        let session = |n| session(&m, n, 1);
        let mut scheduler = DecodeScheduler::new(2, 128).unwrap();
        let width = NonZeroUsize::new(2).unwrap();
        let long = scheduler.submit(session(5), None).unwrap();
        let short = scheduler.submit(session(1), None).unwrap();
        assert!(scheduler.poll_chunked(width, width).is_empty());
        assert!(
            matches!(scheduler.poll_chunked(width,width)[0],DecodeEvent::Token{request_id,token_id:0,..} if request_id==short)
        );
        assert!(scheduler.poll_chunked(width, width).is_empty());
        assert!(
            matches!(scheduler.poll_chunked(width,width)[0],DecodeEvent::Token{request_id,token_id:1,..} if request_id==long)
        );
        let cancel = scheduler.submit(session(6), None).unwrap();
        assert!(scheduler.poll_chunked(width, width).is_empty());
        assert!(scheduler.cancel(cancel).is_some());
        assert_eq!(scheduler.reserved_kv_bytes(), 0);
    }
}
