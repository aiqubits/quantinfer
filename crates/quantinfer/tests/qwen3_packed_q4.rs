#![cfg(feature = "cpu")]
//! Pinned full-model parity of resident packed codes against the logical-code path.
use quantinfer::{
    core::{
        QuantizedTensor, QuantizedTensor4, QuantizedTensorQ4K, QuantizedTensorQ5K,
        QuantizedTensorQ6K, Tensor,
    },
    cpu::{CpuModel, CpuRuntimeConfig, CpuScalar, DenseModel, ModelSource},
    format::{sha256_hex, sha256_reader},
    kernel::{KernelBackend, Result as KernelResult},
    runtime::{select_token, DecoderModel, GenerationConfig, LinearWeight},
};
use serde_json::{json, Value};
use std::{env, fs};

struct LogicalCpu(CpuScalar);
macro_rules! delegate {
    ($method:ident, $($arg:ident: $ty:ty),*) => {
        fn $method(&self, $($arg: $ty),*) -> KernelResult<Tensor> { self.0.$method($($arg),*) }
    };
}
impl KernelBackend for LogicalCpu {
    fn backend_id(&self) -> Option<quantinfer::kernel::BackendId> {
        self.0.backend_id()
    }
    fn reuse_workspace(&self) -> bool {
        self.0.reuse_workspace()
    }
    // Deliberately retain the default supports_packed_q4_0() == false.
    delegate!(matmul, lhs: &Tensor, rhs: &Tensor);
    delegate!(matmul_q8_0, lhs: &Tensor, rhs: &QuantizedTensor);
    delegate!(matmul_q4_0, lhs: &Tensor, rhs: &QuantizedTensor4);
    delegate!(matmul_q4_0_output_rows, lhs: &Tensor, rhs: &QuantizedTensor4);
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

struct Snapshot {
    logits: Vec<f32>,
    tokens: Vec<usize>,
    kv: Vec<(String, String)>,
}
fn run<B: KernelBackend>(model: &DenseModel<B>, prompt: &[usize]) -> Snapshot {
    let mut cache = model.new_cache(64).unwrap();
    let mut logits = model.prefill_last(prompt, &mut cache, 7).unwrap();
    let mut all = logits.as_f32().unwrap().to_vec();
    let mut tokens = Vec::new();
    for _ in 0..4 {
        let token = select_token(&logits, &GenerationConfig::default()).unwrap();
        tokens.push(token);
        logits = model.forward_last(&[token], &mut cache).unwrap();
        all.extend_from_slice(logits.as_f32().unwrap());
    }
    let hash = |v: &[f32]| sha256_hex(&v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let kv = (0..28)
        .map(|i| {
            (
                hash(cache.key_values(i).unwrap()),
                hash(cache.value_values(i).unwrap()),
            )
        })
        .collect();
    Snapshot {
        logits: all,
        tokens,
        kv,
    }
}

fn projection_bytes<B>(model: &DenseModel<B>, packed: bool) -> usize {
    let DenseModel::Qwen3(model) = model else {
        panic!("Qwen3 required")
    };
    assert_eq!(model.layers.len(), 28);
    let mut count = 0;
    let mut bytes = 0;
    for layer in &model.layers {
        for weight in [
            &layer.q_proj,
            &layer.k_proj,
            &layer.v_proj,
            &layer.o_proj,
            &layer.gate_proj,
            &layer.up_proj,
            &layer.down_proj,
        ] {
            count += 1;
            bytes += match weight {
                LinearWeight::PanelsQ4_0(p) if packed => p.allocated_bytes(),
                LinearWeight::PackedQ4_0(t) | LinearWeight::PackedQ4_0OutputRows(t) if packed => {
                    t.allocated_bytes()
                }
                LinearWeight::Q4_0(t) | LinearWeight::Q4_0OutputRows(t) if !packed => {
                    std::mem::size_of_val(t.blocks())
                }
                _ => panic!("unexpected Q4 projection representation"),
            };
        }
    }
    assert_eq!(count, 196);
    bytes
}

#[test]
#[ignore = "requires pinned Qwen3-0.6B Q4_0 artifact and official reference prompts"]
fn resident_packed_q4_preserves_every_projection_and_causal_state() {
    let path = env::var_os("QUANTINFER_QWEN3_PACKED_Q4_MODEL").expect("set Q4_0 model");
    let reference: Value = serde_json::from_slice(
        &fs::read(env::var_os("QUANTINFER_QWEN3_SEQUENCE_REFERENCE").unwrap()).unwrap(),
    )
    .unwrap();
    let pinned: Value =
        serde_json::from_str(include_str!("../../../model-zoo/manifests/qwen3-0.6b.json")).unwrap();
    assert_eq!(reference["source_revision"], pinned["source_revision"]);
    let reader = ModelSource::open(&path).unwrap().open_reader(None).unwrap();
    let prompts: Vec<Vec<usize>> = reference["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| matches!(c["name"].as_str(), Some("english" | "thinking")))
        .map(|c| serde_json::from_value(c["prompt_tokens"].clone()).unwrap())
        .collect();
    assert_eq!(prompts.len(), 2);
    let backend = CpuScalar::with_config(CpuRuntimeConfig::default());
    let logical = DenseModel::with_backend(LogicalCpu(backend), &reader, None).unwrap();
    let logical_bytes = projection_bytes(&logical, false);
    let expected: Vec<_> = prompts.iter().map(|prompt| run(&logical, prompt)).collect();
    drop(logical);
    let packed = CpuModel::with_backend(backend, &reader, None).unwrap();
    let packed_bytes = projection_bytes(&packed, true);
    let CpuModel::Qwen3(shared_model) = &packed else {
        unreachable!()
    };
    let (shared_head_bytes, tied_bf16_bytes) = if backend.supports_tied_bf16() {
        let panels = shared_model
            .lm_head
            .tied_bf16_panels(true)
            .expect("pinned BF16 values must use tied panels");
        let table = shared_model.embedding.tied_bf16_panels(false).unwrap();
        assert_eq!(panels.as_ptr(), table.as_ptr());
        assert_eq!(panels.len(), 151936 * 1024);
        (
            panels.len() * size_of::<f32>(),
            std::mem::size_of_val(panels),
        )
    } else {
        let shared_head = shared_model
            .lm_head
            .shared_transpose_source_f32()
            .expect("pinned tied head should share embedding storage");
        assert_eq!(
            shared_head.as_ptr(),
            shared_model.embedding.as_f32().unwrap().as_ptr()
        );
        (std::mem::size_of_val(shared_head), 0)
    };
    assert_eq!(logical_bytes / 36 * 20, packed_bytes);
    for (prompt, expected) in prompts.iter().zip(&expected) {
        let actual = run(&packed, prompt);
        assert_eq!(actual.tokens, expected.tokens);
        assert_eq!(actual.logits.len(), expected.logits.len());
        assert!(
            actual
                .logits
                .iter()
                .zip(&expected.logits)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "packed logits differ"
        );
        assert_eq!(actual.kv, expected.kv);
    }
    assert_eq!(reader.cached_tensor_bytes(), 0);
    let report = json!({"source_revision":reference["source_revision"],"artifact_sha256":sha256_reader(&mut fs::File::open(path).unwrap()).unwrap(),
        "shared_lm_head_bytes":shared_head_bytes,"tied_bf16_bytes":tied_bf16_bytes,"projections":196,"logical_projection_bytes":logical_bytes,"packed_projection_bytes":packed_bytes,"saved_projection_bytes":logical_bytes-packed_bytes,
        "prompts":2,"decode_steps":4,"logits_bit_exact":true,"kv_bit_exact":true,"isa":format!("{:?}",backend.config().isa.effective())});
    if let Some(output) = env::var_os("QUANTINFER_QWEN3_PACKED_Q4_REPORT") {
        fs::write(output, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    }
    println!("qwen3_packed_q4_ok {report}");
}
