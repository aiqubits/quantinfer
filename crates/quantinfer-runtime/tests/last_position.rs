//! Last-position inference must preserve causal state and avoid full LM-head work.
use std::sync::{Arc, Mutex};

use quantinfer_backend_cpu::CpuScalar;
use quantinfer_core::{
    PackedQ4_0Block, PackedQuantizedTensor4, Q4OutputPanels, QuantizedTensor, QuantizedTensor4,
    QuantizedTensorQ4K, QuantizedTensorQ5K, QuantizedTensorQ6K, Tensor,
};
use quantinfer_kernel::{KernelBackend, Result as KernelResult};
use quantinfer_model::{LlamaConfig, Qwen3Config};
use quantinfer_runtime::{
    generate_stream, generate_stream_with_prefill, DecodeBatchItem, DecodeEvent, DecodeScheduler,
    DecodeSession, DecoderModel, GenerationConfig, KvCache, LinearWeight, LlamaLayerWeights,
    LlamaModel, Qwen3LayerWeights, Qwen3Model, StreamControl,
};

const VOCAB: usize = 19;
type ProjectionRows = Arc<Mutex<Vec<usize>>>;

struct RecordingCpu(ProjectionRows);

macro_rules! delegate {
    ($name:ident, $($arg:ident: $ty:ty),*) => {
        fn $name(&self, $($arg: $ty),*) -> KernelResult<Tensor> {
            CpuScalar::new().$name($($arg),*)
        }
    };
}

impl KernelBackend for RecordingCpu {
    fn matmul(&self, lhs: &Tensor, rhs: &Tensor) -> KernelResult<Tensor> {
        if rhs.shape().dims()[1] == VOCAB {
            self.0.lock().unwrap().push(lhs.shape().dims()[0]);
        }
        CpuScalar::new().matmul(lhs, rhs)
    }
    fn supports_kv_only_prefill(&self, dtype: quantinfer_core::DType) -> bool {
        dtype == quantinfer_core::DType::Q4_0
    }

    fn supports_q4_panel_row_selection(&self) -> bool {
        true
    }

    fn matmul_q4_panels(&self, lhs: &Tensor, rhs: &Q4OutputPanels) -> KernelResult<Tensor> {
        self.0.lock().unwrap().push(lhs.shape().dims()[0]);
        CpuScalar::new().matmul_q4_0_packed_output_rows(lhs, &rhs.output_rows()?)
    }

    delegate!(matmul_q8_0, lhs: &Tensor, rhs: &QuantizedTensor);
    delegate!(matmul_q4_0, lhs: &Tensor, rhs: &QuantizedTensor4);
    delegate!(matmul_q4_k, lhs: &Tensor, rhs: &QuantizedTensorQ4K);
    delegate!(matmul_q5_k, lhs: &Tensor, rhs: &QuantizedTensorQ5K);
    delegate!(matmul_q6_k, lhs: &Tensor, rhs: &QuantizedTensorQ6K);
    delegate!(rms_norm, input: &Tensor, weight: &Tensor, epsilon: f32);
    delegate!(rms_norm_heads, input: &Tensor, weight: &Tensor, epsilon: f32);
    delegate!(softmax, input: &Tensor);
    delegate!(silu_mul, gate: &Tensor, up: &Tensor);
    delegate!(apply_rope, input: &Tensor, cos: &[f32], sin: &[f32]);
    delegate!(embedding, table: &Tensor, token_ids: &[usize]);
}

fn tensor(shape: Vec<usize>, seed: usize) -> Tensor {
    let count = shape.iter().product();
    Tensor::from_f32(
        shape,
        (0..count)
            .map(|i| ((i * 73 + seed * 19) % 101) as f32 / 151.0 - 0.3)
            .collect(),
    )
    .unwrap()
}

const MODEL_CONFIG: &str = r#"{"vocab_size":19,"hidden_size":8,"intermediate_size":16,
        "num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,
        "head_dim":4,"max_position_embeddings":32,"tie_word_embeddings":true}"#;

fn model() -> (Qwen3Model<RecordingCpu>, ProjectionRows) {
    let config = Qwen3Config::from_json(MODEL_CONFIG).unwrap();
    let norm = |width| Tensor::from_f32(vec![width], vec![1.0; width]).unwrap();
    let linear = |input, output, seed| LinearWeight::F32(tensor(vec![input, output], seed));
    let layers = (0..2)
        .map(|i| Qwen3LayerWeights {
            input_layernorm: norm(8),
            q_proj: linear(8, 8, i + 1),
            q_norm: norm(4),
            k_proj: linear(8, 4, i + 2),
            k_norm: norm(4),
            v_proj: linear(8, 4, i + 3),
            o_proj: linear(8, 8, i + 4),
            post_attention_layernorm: norm(8),
            gate_proj: linear(8, 16, i + 5),
            up_proj: linear(8, 16, i + 6),
            down_proj: linear(16, 8, i + 7),
        })
        .collect();
    let rows = Arc::new(Mutex::new(Vec::new()));
    let model = Qwen3Model::new(
        config,
        RecordingCpu(rows.clone()),
        tensor(vec![VOCAB, 8], 11),
        layers,
        norm(8),
        tensor(vec![8, VOCAB], 12),
    )
    .unwrap();
    (model, rows)
}

fn cache() -> KvCache {
    KvCache::new(2, 32, 1, 4).unwrap()
}

fn same_cache(left: &KvCache, right: &KvCache) {
    for layer in 0..2 {
        assert_eq!(
            left.sequence_length(layer).unwrap(),
            right.sequence_length(layer).unwrap()
        );
        assert_eq!(
            left.key_values(layer).unwrap(),
            right.key_values(layer).unwrap()
        );
        assert_eq!(
            left.value_values(layer).unwrap(),
            right.value_values(layer).unwrap()
        );
    }
}

#[test]
fn last_position_projects_one_row_and_preserves_prefill_decode_and_kv() {
    let (model, rows) = model();
    let mut full = cache();
    let mut last = cache();
    for tokens in [&[1, 7, 3, 9, 2][..], &[8], &[4, 2]] {
        let expected = model.forward(tokens, &mut full).unwrap();
        rows.lock().unwrap().clear();
        let actual = model.forward_last(tokens, &mut last).unwrap();
        assert_eq!(actual.shape().dims(), &[1, VOCAB]);
        assert_eq!(
            actual.as_f32().unwrap(),
            &expected.as_f32().unwrap()[(tokens.len() - 1) * VOCAB..]
        );
        assert_eq!(*rows.lock().unwrap(), [1]);
        same_cache(&full, &last);
    }
    assert!(model.forward_last(&[], &mut last).is_err());
}

#[test]
fn near_capacity_chunked_prefill_keeps_room_for_dense_continuation() {
    let (mut model, _) = model();
    model.config.max_position_embeddings = 128;
    let prompt: Vec<_> = (0..64).map(|i| i % VOCAB).collect();
    let mut expected = KvCache::new(2, 66, 1, 4).unwrap();
    let logits = model.forward_last(&prompt, &mut expected).unwrap();

    let mut cache = KvCache::new(2, 66, 1, 4).unwrap();
    let actual = model.prefill_last(&prompt, &mut cache, 4).unwrap();
    assert_eq!(actual, logits);
    same_cache(&cache, &expected);
    let reserved = cache.allocated_bytes();
    assert_eq!(reserved, cache.capacity_bytes());
    assert_eq!(cache.memory_bytes() * 66, reserved * 64);
    for id in [3, 8] {
        assert_eq!(
            model.forward_last(&[id], &mut cache).unwrap(),
            model.forward_last(&[id], &mut expected).unwrap()
        );
        same_cache(&cache, &expected);
        assert_eq!(cache.allocated_bytes(), reserved);
    }
    cache.clear();
    assert_eq!(model.prefill_last(&prompt, &mut cache, 4).unwrap(), logits);
    assert_eq!(cache.allocated_bytes(), reserved);

    for (context, chunk) in [(67, 4), (128, 4), (66, 8)] {
        let mut lazy = KvCache::new(2, context, 1, 4).unwrap();
        assert_eq!(
            model.prefill_last(&prompt, &mut lazy, chunk).unwrap(),
            logits
        );
        assert_eq!(lazy.allocated_bytes(), lazy.memory_bytes());
    }
    let mut invalid = KvCache::new(2, 66, 1, 4).unwrap();
    assert!(model.prefill_last(&[VOCAB; 64], &mut invalid, 4).is_err());
    assert_eq!(invalid.allocated_bytes(), 0);
}

#[test]
fn causal_chunks_preserve_logits_kv_and_continuation_at_nonzero_positions() {
    let (model, rows) = model();
    let prompt = [1, 7, 3, 9, 2, 8, 4];
    let mut initial = cache();
    model.forward_last(&[6, 5], &mut initial).unwrap();
    let mut full = initial.clone();
    let expected = model.forward(&prompt, &mut full).unwrap();
    for chunk_size in [1, 2, 3, 7, 32] {
        let mut chunked = initial.clone();
        rows.lock().unwrap().clear();
        let actual = model
            .prefill_last(&prompt, &mut chunked, chunk_size)
            .unwrap();
        assert_eq!(
            actual.as_f32().unwrap(),
            &expected.as_f32().unwrap()[6 * VOCAB..]
        );
        assert_eq!(
            *rows.lock().unwrap(),
            [1],
            "chunked prefill projects the head once"
        );
        same_cache(&full, &chunked);
        assert_eq!(
            model.forward_last(&[10], &mut full.clone()).unwrap(),
            model.forward_last(&[10], &mut chunked).unwrap()
        );
    }
    for (tokens, chunk_size) in [(&prompt[..], 0), (&[][..], 2), (&[1; 32][..], 1)] {
        let mut state = initial.clone();
        assert!(model.prefill_last(tokens, &mut state, chunk_size).is_err());
        same_cache(&state, &initial);
    }
    let config = GenerationConfig {
        max_new_tokens: 3,
        ..GenerationConfig::default()
    };
    let mut ordinary = cache();
    let expected = generate_stream(&model, &prompt, &mut ordinary, &config, &mut |_| {
        Ok(StreamControl::Continue)
    })
    .unwrap();
    let mut chunked = cache();
    let actual =
        generate_stream_with_prefill(&model, &prompt, &mut chunked, &config, 2, &mut |_| {
            Ok(StreamControl::Continue)
        })
        .unwrap();
    assert_eq!(actual, expected);
    same_cache(&ordinary, &chunked);
}

#[test]
fn streaming_and_session_wrappers_use_the_optimized_projection() {
    let (model, rows) = model();
    let model = Arc::new(model);
    let config = GenerationConfig {
        max_new_tokens: 3,
        ..GenerationConfig::default()
    };
    let mut streamed_cache = cache();
    let tokens = generate_stream(
        &model,
        &[1, 7, 3],
        &mut streamed_cache,
        &config,
        &mut |_| Ok(StreamControl::Continue),
    )
    .unwrap();
    assert!(rows.lock().unwrap().iter().all(|&count| count == 1));
    rows.lock().unwrap().clear();
    let mut session = DecodeSession::new(&model, cache(), vec![1, 7, 3], config).unwrap();
    let mut generated = Vec::new();
    while let Some(token) = session.step().unwrap() {
        generated.push(token);
    }
    assert_eq!(tokens, generated);
    assert!(rows.lock().unwrap().iter().all(|&count| count == 1));
    // A stop leaves the last emitted token unconsumed on both APIs.
    same_cache(session.cache(), &streamed_cache);
    assert_eq!(session.cache().sequence_length(0).unwrap(), 5);
}

#[test]
fn streaming_stop_modes_leave_the_same_cache_for_continuation() {
    let (model, _) = model();
    let prompt = [1, 7, 3];
    let mut prefilled = cache();
    let logits = model.forward_last(&prompt, &mut prefilled).unwrap();
    let token = quantinfer_runtime::argmax(&logits).unwrap();
    let mut continued = prefilled.clone();
    let next = model.forward_last(&[token], &mut continued).unwrap();
    for (limit, stops, control) in [
        (1, vec![], StreamControl::Continue),
        (3, vec![(token + 1) % VOCAB, token], StreamControl::Continue),
        (3, vec![], StreamControl::Stop),
    ] {
        let config = GenerationConfig {
            max_new_tokens: limit,
            ..GenerationConfig::default()
        }
        .with_eos_ids(&stops);
        let mut partial = cache();
        let result =
            generate_stream(&model, &prompt, &mut partial, &config, &mut |_| Ok(control)).unwrap();
        assert_eq!(result, [token]);
        same_cache(&partial, &prefilled);
        assert_eq!(model.forward_last(&result, &mut partial).unwrap(), next);
        same_cache(&partial, &continued);
    }
}

#[test]
fn chunked_prefill_checks_model_context_before_advancing_any_layer() {
    let (mut model, rows) = model();
    model.config.max_position_embeddings = 3;
    let mut state = cache();
    let original = state.clone();
    assert!(model.prefill_last(&[1, 2, 3, 4], &mut state, 1).is_err());
    same_cache(&state, &original);
    assert!(rows.lock().unwrap().is_empty());
}

#[test]
fn cache_only_prefill_preserves_kv_and_final_logits_across_chunk_boundaries() {
    let (model, rows) = model();
    check_cache_only(&model, &rows);
}

#[test]
fn llama_cache_only_prefill_also_skips_the_vocabulary() {
    let (weights, rows) = model();
    let layers = weights
        .layers
        .into_iter()
        .map(|layer| LlamaLayerWeights {
            input_layernorm: layer.input_layernorm,
            q_proj: layer.q_proj,
            k_proj: layer.k_proj,
            v_proj: layer.v_proj,
            o_proj: layer.o_proj,
            post_attention_layernorm: layer.post_attention_layernorm,
            gate_proj: layer.gate_proj,
            up_proj: layer.up_proj,
            down_proj: layer.down_proj,
        })
        .collect();
    let llama = LlamaModel::new(
        LlamaConfig::from_json(MODEL_CONFIG).unwrap(),
        RecordingCpu(rows.clone()),
        weights.embedding,
        layers,
        weights.final_norm,
        weights.lm_head,
    )
    .unwrap();
    check_cache_only(&llama, &rows);
}

fn check_cache_only(model: &impl DecoderModel, rows: &ProjectionRows) {
    let prompt = [1, 7, 3, 9, 2, 6];
    for split in [1, 2, 3, 5] {
        let mut expected = cache();
        let mut actual = cache();
        model.forward_last(&prompt[..split], &mut expected).unwrap();
        rows.lock().unwrap().clear();
        // Use the reference wrapper as well as the concrete model.
        DecoderModel::prefill_cache(&model, &prompt[..split], &mut actual).unwrap();
        assert!(rows.lock().unwrap().is_empty());
        same_cache(&expected, &actual);
        let logits = model.forward_last(&prompt[split..], &mut expected).unwrap();
        let got = model.forward_last(&prompt[split..], &mut actual).unwrap();
        assert_eq!(got.as_f32().unwrap(), logits.as_f32().unwrap());
        same_cache(&expected, &actual);
    }
    assert!(model.prefill_cache(&[], &mut cache()).is_err());
    assert!(model.prefill_cache(&[VOCAB], &mut cache()).is_err());
}

#[test]
fn interleaved_full_prompts_preserve_each_qwen_stream_and_bound_decode_gaps() {
    let (model, _) = model();
    let model = Arc::new(model);
    let budget = std::num::NonZeroUsize::new(4).unwrap();
    let mut scheduler = DecodeScheduler::new(4, 4 * cache().capacity_bytes()).unwrap();
    let mut streams = Vec::new();
    for seed in 0..4 {
        let make = || {
            DecodeSession::new(
                model.clone(),
                cache(),
                (seed..seed + 8).collect(),
                GenerationConfig {
                    max_new_tokens: 8,
                    ..Default::default()
                },
            )
            .unwrap()
        };
        let mut reference = make();
        let mut expected = Vec::new();
        while let Some(token) = reference.step().unwrap() {
            expected.push(token);
        }
        let id = scheduler.submit(make(), None).unwrap();
        streams.push((id, expected, Vec::new(), None));
        if seed == 0 {
            // The other requests arrive while the first prompt is split.
            assert!(scheduler.poll_chunked(budget, budget).is_empty());
        }
    }

    let mut batched = false;
    for poll in 0usize..40 {
        let events = scheduler.poll_chunked(budget, budget);
        batched |= events.len() > 1;
        for event in events {
            let DecodeEvent::Token {
                request_id,
                token_id,
                ..
            } = event
            else {
                panic!("unexpected stream event {event:?}");
            };
            let (_, _, actual, last) = streams.iter_mut().find(|s| s.0 == request_id).unwrap();
            if let Some(previous) = last.replace(poll) {
                assert!(poll - previous <= 2, "stream {request_id} stalled");
            }
            actual.push(token_id);
        }
        if scheduler.pending_requests() == 0 {
            break;
        }
    }
    assert!(batched);
    assert_eq!(scheduler.pending_requests(), 0);
    assert_eq!(scheduler.reserved_kv_bytes(), 0);
    for (id, expected, actual, _) in streams {
        assert_eq!(actual, expected, "stream {id}");
    }
}

#[test]
fn scheduled_prompt_chunks_skip_the_head_until_the_first_sample() {
    let (model, rows) = model();
    let model = Arc::new(model);
    for size in [4, 5, 6] {
        let config = GenerationConfig {
            max_new_tokens: 2,
            ..Default::default()
        };
        let session = DecodeSession::new(model.clone(), cache(), vec![1; size], config).unwrap();
        let mut scheduler = DecodeScheduler::new(1, 1 << 20).unwrap();
        scheduler.submit(session, None).unwrap();
        let budget = std::num::NonZeroUsize::new(2).unwrap();
        rows.lock().unwrap().clear();
        for _ in 0..(size - 1) / 2 {
            assert!(scheduler.poll_chunked(budget, budget).is_empty());
            assert!(rows.lock().unwrap().is_empty());
        }
        for step in 1..=2 {
            assert!(matches!(
                scheduler.poll_chunked(budget, budget).as_slice(),
                [DecodeEvent::Token { .. }]
            ));
            assert_eq!(*rows.lock().unwrap(), vec![1; step]);
        }
        assert_eq!(scheduler.reserved_kv_bytes(), 0);
    }
}

fn panel_model() -> (Qwen3Model<RecordingCpu>, ProjectionRows) {
    let mut config = Qwen3Config::from_json(MODEL_CONFIG).unwrap();
    config.hidden_size = 32;
    config.intermediate_size = 64;
    config.head_dim = Some(16);
    let panel = |input: usize, output: usize, seed: usize| {
        let weights = PackedQuantizedTensor4::from_blocks(
            vec![input, output],
            (0..input * output / 32)
                .map(|i| PackedQ4_0Block {
                    values: std::array::from_fn(|j| (i * 17 + j * 39 + seed) as u8),
                    scale: ((i % 13) as f32 - 6.) / 317.,
                })
                .collect(),
        )
        .unwrap();
        LinearWeight::PanelsQ4_0(Q4OutputPanels::pack(&weights).unwrap())
    };
    let norm = |width| Tensor::from_f32(vec![width], vec![1.0; width]).unwrap();
    let layers = (0..2)
        .map(|i| Qwen3LayerWeights {
            input_layernorm: norm(32),
            q_proj: panel(32, 32, i + 1),
            q_norm: norm(16),
            k_proj: panel(32, 16, i + 2),
            k_norm: norm(16),
            v_proj: panel(32, 16, i + 3),
            o_proj: panel(32, 32, i + 4),
            post_attention_layernorm: norm(32),
            gate_proj: panel(32, 64, i + 5),
            up_proj: panel(32, 64, i + 6),
            down_proj: panel(64, 32, i + 7),
        })
        .collect();
    let rows = ProjectionRows::default();
    let model = Qwen3Model::new(
        config,
        RecordingCpu(rows.clone()),
        tensor(vec![VOCAB, 32], 11),
        layers,
        norm(32),
        tensor(vec![32, VOCAB], 12),
    )
    .unwrap();
    (model, rows)
}

#[test]
fn q4_last_layer_gathers_after_kv_for_chunks_and_ragged_batches() {
    let (model, rows) = panel_model();
    let empty = || KvCache::new(2, 32, 1, 16).unwrap();
    let (mut full, mut chunked) = (empty(), empty());
    let prompt = [1, 4, 8, 2, 3, 7, 5];
    let reference = model.forward(&prompt, &mut full).unwrap();
    assert_eq!(std::mem::take(&mut *rows.lock().unwrap()), [7; 15]);
    let logits = model.prefill_last(&prompt, &mut chunked, 4).unwrap();
    // The first chunk needs only layer zero and final KV. The second
    // needs layer zero, final QKV, four selected projections and logits.
    assert_eq!(
        std::mem::take(&mut *rows.lock().unwrap()),
        [&[4; 9][..], &[3; 10], &[1; 5]].concat()
    );
    assert_eq!(
        logits.as_f32().unwrap(),
        &reference.as_f32().unwrap()[6 * VOCAB..]
    );
    same_cache(&full, &chunked);

    let (mut other, mut other_full) = (empty(), empty());
    let next = model.forward(&[6], &mut full).unwrap();
    let prompt_logits = model.forward(&prompt[..3], &mut other_full).unwrap();
    rows.lock().unwrap().clear();
    let outputs = model.forward_batch(&mut [
        DecodeBatchItem {
            tokens: &[6],
            cache: &mut chunked,
        },
        DecodeBatchItem {
            tokens: &prompt[..3],
            cache: &mut other,
        },
    ]);
    assert_eq!(*rows.lock().unwrap(), [&[4; 10][..], &[2; 5]].concat());
    assert_eq!(
        outputs[0].as_ref().unwrap().as_f32().unwrap(),
        next.as_f32().unwrap()
    );
    assert_eq!(
        outputs[1].as_ref().unwrap().as_f32().unwrap(),
        &prompt_logits.as_f32().unwrap()[2 * VOCAB..]
    );
    same_cache(&full, &chunked);
    same_cache(&other_full, &other);
}

#[test]
fn q4_intermediate_chunks_preserve_offsets_and_fall_back_for_compact_kv_and_lora() {
    use quantinfer_runtime::{KvStorage, LoraProjection};
    let (mut model, rows) = panel_model();
    let empty = || KvCache::new(2, 32, 1, 16).unwrap();
    let (mut full, mut partial) = (empty(), empty());
    for tokens in [&[2, 1, 7][..], &[9, 6], &[8], &[5, 3, 1, 4]] {
        model.forward(tokens, &mut full).unwrap();
        rows.lock().unwrap().clear();
        model.prefill_cache(tokens, &mut partial).unwrap();
        let expected = if tokens.len() == 1 { 14 } else { 9 };
        assert_eq!(*rows.lock().unwrap(), vec![tokens.len(); expected]);
        same_cache(&full, &partial);
    }
    assert_eq!(
        model
            .forward_last(&[4], &mut full)
            .unwrap()
            .as_f32()
            .unwrap(),
        model
            .forward_last(&[4], &mut partial)
            .unwrap()
            .as_f32()
            .unwrap()
    );

    let check_full_attention = |model: &Qwen3Model<RecordingCpu>, storage| {
        let mut cache = empty();
        cache.set_storage(storage).unwrap();
        rows.lock().unwrap().clear();
        model.prefill_cache(&[5, 6, 7], &mut cache).unwrap();
        assert_eq!(*rows.lock().unwrap(), [&[3; 10][..], &[1; 4]].concat());
    };
    check_full_attention(&model, KvStorage::F16);
    model.layers[1].k_proj = LinearWeight::Lora {
        base: Box::new(model.layers[1].k_proj.clone()),
        projection: LoraProjection::new(tensor(vec![32, 1], 2), tensor(vec![1, 16], 3), 0.5)
            .unwrap(),
    };
    check_full_attention(&model, KvStorage::F32);
}

#[test]
fn q4_selection_preserves_calibration_and_mixed_projections() {
    let (mut model, rows) = panel_model();
    let empty = || KvCache::new(2, 32, 1, 16).unwrap();
    let mut observed = 0;
    model
        .observe_projections(
            &[1, 3, 5],
            &mut empty(),
            &mut |_, roles: &[quantinfer_model::TensorRole], input: &Tensor| {
                assert_eq!(input.shape().dims()[0], 3);
                observed += roles.len();
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(observed, 14);
    assert_eq!(std::mem::take(&mut *rows.lock().unwrap()), [3; 14]);
    model.layers[1].down_proj = LinearWeight::F32(tensor(vec![64, 32], 67));
    model.forward_last(&[1, 3, 5], &mut empty()).unwrap();
    assert_eq!(*rows.lock().unwrap(), [&[3; 13][..], &[1]].concat());
}
