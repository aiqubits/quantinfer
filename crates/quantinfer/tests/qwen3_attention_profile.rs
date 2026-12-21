#![cfg(feature = "cpu")]

//! Opt-in real-model phase observations, with an explicit reference/CPU selector.
//! All other operations use the exact same CpuScalar configuration and weights.

use quantinfer::{
    core::{
        PackedQuantizedTensor4, QuantizedTensor, QuantizedTensor4, QuantizedTensorQ4K,
        QuantizedTensorQ5K, QuantizedTensorQ6K, Tensor,
    },
    cpu::{DenseModel, ModelSource},
    format::{sha256_hex, sha256_reader},
    kernel::{BackendId, CausalAttention, KernelBackend, Result},
    runtime::{select_token, DecoderModel, GenerationConfig, KvStorage},
};
use quantinfer_backend_cpu::{CpuIsa, CpuRuntimeConfig, CpuScalar};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    env, fs,
    path::Path,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::Instant,
};

#[derive(Default)]
struct Operation {
    calls: u64,
    nanoseconds: u64,
}

#[derive(Clone)]
struct MeasuredBackend {
    isa: CpuIsa,
    threads: Arc<AtomicUsize>,
    reference: Arc<AtomicBool>,
    operations: Arc<Mutex<BTreeMap<&'static str, Operation>>>,
}

impl MeasuredBackend {
    fn cpu(&self) -> CpuScalar {
        CpuScalar::with_config(CpuRuntimeConfig {
            isa: self.isa,
            threads: self.threads.load(Ordering::Relaxed),
            workspace_reuse: true,
        })
    }

    fn measure<T>(&self, name: &'static str, call: impl FnOnce() -> T) -> T {
        let started = Instant::now();
        let result = call();
        let elapsed = u64::try_from(started.elapsed().as_nanos()).unwrap();
        let mut rows = self.operations.lock().unwrap();
        let op = rows.entry(name).or_default();
        op.calls += 1;
        op.nanoseconds += elapsed;
        result
    }

    fn drain(&self) -> Value {
        let rows = std::mem::take(&mut *self.operations.lock().unwrap());
        let value: BTreeMap<_, _> = rows
            .into_iter()
            .map(|(name, op)| {
                (
                    name,
                    json!({"calls":op.calls,"wall_ms":op.nanoseconds as f64 / 1e6}),
                )
            })
            .collect();
        json!(value)
    }
}

impl KernelBackend for MeasuredBackend {
    fn causal_attention(
        &self,
        input: CausalAttention<'_>,
        scores: &mut Vec<f32>,
    ) -> Result<Tensor> {
        self.measure("causal_attention", || {
            if self.reference.load(Ordering::Relaxed) {
                input.compute(scores)
            } else {
                self.cpu().causal_attention(input, scores)
            }
        })
    }
    fn backend_id(&self) -> Option<BackendId> {
        self.cpu().backend_id()
    }
    fn reuse_workspace(&self) -> bool {
        self.cpu().reuse_workspace()
    }
    fn matmul(&self, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
        self.measure("matmul", || self.cpu().matmul(lhs, rhs))
    }
    fn matmul_q8_0(&self, lhs: &Tensor, rhs: &QuantizedTensor) -> Result<Tensor> {
        self.measure("matmul_q8_0", || self.cpu().matmul_q8_0(lhs, rhs))
    }
    fn matmul_q4_0(&self, lhs: &Tensor, rhs: &QuantizedTensor4) -> Result<Tensor> {
        self.measure("matmul_q4_0", || self.cpu().matmul_q4_0(lhs, rhs))
    }
    fn supports_packed_q4_0(&self) -> bool {
        self.cpu().supports_packed_q4_0()
    }
    fn supports_shared_transposed_f32(&self) -> bool {
        self.cpu().supports_shared_transposed_f32()
    }
    fn matmul_q4_0_packed(&self, lhs: &Tensor, rhs: &PackedQuantizedTensor4) -> Result<Tensor> {
        self.measure("matmul_q4_0_packed", || {
            self.cpu().matmul_q4_0_packed(lhs, rhs)
        })
    }
    fn matmul_q4_0_packed_output_rows(
        &self,
        lhs: &Tensor,
        rhs: &PackedQuantizedTensor4,
    ) -> Result<Tensor> {
        self.measure("matmul_q4_0_packed_output_rows", || {
            self.cpu().matmul_q4_0_packed_output_rows(lhs, rhs)
        })
    }
    fn matmul_q8_0_output_rows(&self, _lhs: &Tensor, _rhs: &QuantizedTensor) -> Result<Tensor> {
        self.measure("matmul_q8_0_output_rows", || {
            self.cpu().matmul_q8_0_output_rows(_lhs, _rhs)
        })
    }
    fn matmul_q4_0_output_rows(&self, _lhs: &Tensor, _rhs: &QuantizedTensor4) -> Result<Tensor> {
        self.measure("matmul_q4_0_output_rows", || {
            self.cpu().matmul_q4_0_output_rows(_lhs, _rhs)
        })
    }
    fn matmul_q4_k(&self, lhs: &Tensor, rhs: &QuantizedTensorQ4K) -> Result<Tensor> {
        self.measure("matmul_q4_k", || self.cpu().matmul_q4_k(lhs, rhs))
    }
    fn matmul_q5_k(&self, lhs: &Tensor, rhs: &QuantizedTensorQ5K) -> Result<Tensor> {
        self.measure("matmul_q5_k", || self.cpu().matmul_q5_k(lhs, rhs))
    }
    fn matmul_q6_k(&self, lhs: &Tensor, rhs: &QuantizedTensorQ6K) -> Result<Tensor> {
        self.measure("matmul_q6_k", || self.cpu().matmul_q6_k(lhs, rhs))
    }
    fn matmul_q4_k_output_rows(&self, _lhs: &Tensor, _rhs: &QuantizedTensorQ4K) -> Result<Tensor> {
        self.measure("matmul_q4_k_output_rows", || {
            self.cpu().matmul_q4_k_output_rows(_lhs, _rhs)
        })
    }
    fn matmul_q5_k_output_rows(&self, _lhs: &Tensor, _rhs: &QuantizedTensorQ5K) -> Result<Tensor> {
        self.measure("matmul_q5_k_output_rows", || {
            self.cpu().matmul_q5_k_output_rows(_lhs, _rhs)
        })
    }
    fn matmul_q6_k_output_rows(&self, _lhs: &Tensor, _rhs: &QuantizedTensorQ6K) -> Result<Tensor> {
        self.measure("matmul_q6_k_output_rows", || {
            self.cpu().matmul_q6_k_output_rows(_lhs, _rhs)
        })
    }
    fn rms_norm(&self, input: &Tensor, weight: &Tensor, epsilon: f32) -> Result<Tensor> {
        self.measure("rms_norm", || self.cpu().rms_norm(input, weight, epsilon))
    }
    fn rms_norm_heads(&self, input: &Tensor, weight: &Tensor, epsilon: f32) -> Result<Tensor> {
        self.measure("rms_norm_heads", || {
            self.cpu().rms_norm_heads(input, weight, epsilon)
        })
    }
    fn softmax(&self, input: &Tensor) -> Result<Tensor> {
        self.measure("softmax", || self.cpu().softmax(input))
    }
    fn silu_mul(&self, gate: &Tensor, up: &Tensor) -> Result<Tensor> {
        self.measure("silu_mul", || self.cpu().silu_mul(gate, up))
    }
    fn apply_rope(&self, input: &Tensor, cos: &[f32], sin: &[f32]) -> Result<Tensor> {
        self.measure("apply_rope", || self.cpu().apply_rope(input, cos, sin))
    }
    fn embedding(&self, table: &Tensor, token_ids: &[usize]) -> Result<Tensor> {
        self.measure("embedding", || self.cpu().embedding(table, token_ids))
    }
}

struct Observation {
    report: Value,
    logits: String,
    kv: Vec<(usize, String, String)>,
    tokens: Vec<usize>,
}

fn hash_tensor(tensor: &Tensor) -> String {
    sha256_hex(
        &tensor
            .as_f32()
            .unwrap()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )
}

fn observe(
    model: &DenseModel<MeasuredBackend>,
    backend: &MeasuredBackend,
    prompt: &[usize],
    storage: KvStorage,
    chunk: usize,
    steps: usize,
) -> Observation {
    let mut cache = model.new_cache(prompt.len() + steps).unwrap();
    cache.set_storage(storage).unwrap();
    backend.drain();
    let start = Instant::now();
    let mut logits = model.prefill_last(prompt, &mut cache, chunk).unwrap();
    let prefill_ms = start.elapsed().as_secs_f64() * 1000.0;
    let prefill_operations = backend.drain();
    let mut all_logits = logits.as_f32().unwrap().to_vec();
    let mut tokens = Vec::new();
    let start = Instant::now();
    for _ in 0..steps {
        let token = select_token(&logits, &GenerationConfig::default()).unwrap();
        tokens.push(token);
        logits = model.forward_last(&[token], &mut cache).unwrap();
        all_logits.extend_from_slice(logits.as_f32().unwrap());
    }
    let decode_ms = start.elapsed().as_secs_f64() * 1000.0;
    let decode_operations = backend.drain();
    assert!(all_logits.iter().all(|v| v.is_finite()));
    let hash = sha256_hex(
        &all_logits
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let layers = match model {
        DenseModel::Qwen3(m) => m.layers.len(),
        _ => panic!("Qwen3 required"),
    };
    assert_eq!(
        prefill_operations["causal_attention"]["calls"],
        layers * prompt.len().div_ceil(chunk)
    );
    assert_eq!(
        decode_operations["causal_attention"]["calls"],
        layers * steps
    );
    let kv: Vec<_> = (0..layers)
        .map(|layer| {
            (
                cache.sequence_length(layer).unwrap(),
                hash_tensor(&cache.keys(layer).unwrap()),
                hash_tensor(&cache.values(layer).unwrap()),
            )
        })
        .collect();
    let report = json!({"prefill_ms":prefill_ms,"decode_ms":decode_ms,"decode_steps":steps,
        "prefill_operations":prefill_operations,"decode_operations":decode_operations,
        "logits_sha256":hash,"generated_tokens":tokens,"full_decoded_kv_sha256":kv,
        "kv_allocated_bytes":cache.allocated_bytes(),"workspace_allocated_bytes":cache.workspace_allocated_bytes()});
    Observation {
        report,
        logits: hash,
        kv,
        tokens,
    }
}

#[test]
#[ignore = "requires frozen native Q8 Qwen3-0.6B and pinned 2048-token reference; measurements are separate from original acceptance"]
fn qwen3_attention_phase_observations_and_bit_parity() {
    assert_eq!(env::consts::ARCH, "x86_64");
    assert_eq!(env::consts::OS, "linux");
    let model_path = env::var_os("QUANTINFER_QWEN3_ATTENTION_MODEL").expect("frozen Q8 artifact");
    let reference_path =
        env::var_os("QUANTINFER_QWEN3_SEQUENCE_REFERENCE").expect("pinned 2K reference");
    let output =
        env::var_os("QUANTINFER_QWEN3_ATTENTION_REPORT_DIR").expect("new report directory");
    let output = Path::new(&output);
    fs::create_dir(output).expect("report directory must not already exist");
    let protocol_text = include_str!("../../../tests/fixtures/qwen3-attention/protocol.json");
    let protocol: Value = serde_json::from_str(protocol_text).unwrap();
    let reference: Value = serde_json::from_slice(&fs::read(&reference_path).unwrap()).unwrap();
    assert_eq!(reference["source_revision"], protocol["source_revision"]);
    let hash_file = |path: &Path| sha256_reader(&mut fs::File::open(path).unwrap()).unwrap();
    let artifact_hash = hash_file(Path::new(&model_path));
    assert_eq!(artifact_hash, protocol["artifact_sha256"]);
    let reference_only = match env::var("QUANTINFER_QWEN3_ATTENTION_SELECTION").as_deref() {
        Ok("reference-only") => true,
        Err(env::VarError::NotPresent) | Ok("paired") => false,
        _ => panic!("selection must be reference-only or paired"),
    };
    let backend = MeasuredBackend {
        isa: CpuIsa::detect(),
        threads: Arc::new(AtomicUsize::new(1)),
        reference: Arc::new(AtomicBool::new(true)),
        operations: Arc::default(),
    };
    let reader = ModelSource::open(&model_path)
        .unwrap()
        .open_reader(None)
        .unwrap();
    reader.verify_qif().unwrap();
    let model = DenseModel::with_backend(backend.clone(), &reader, None).unwrap();
    drop(reader);
    let steps = protocol["decode_steps"].as_u64().unwrap() as usize;
    let chunk = protocol["prefill_chunk_size"].as_u64().unwrap() as usize;
    let mut reports = Vec::new();
    for case in protocol["cases"].as_array().unwrap() {
        let source = reference["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["name"] == case["prompt"])
            .unwrap();
        let mut prompt: Vec<usize> =
            serde_json::from_value(source["prompt_tokens"].clone()).unwrap();
        let count = case["tokens"].as_u64().unwrap() as usize;
        assert!(prompt.len() >= count);
        prompt.truncate(count);
        let threads = case["threads"].as_u64().unwrap() as usize;
        backend.threads.store(threads, Ordering::Relaxed);
        assert_eq!(backend.cpu().effective_threads(), threads);
        let storage = match case["kv_storage"].as_str().unwrap() {
            "f32" => KvStorage::F32,
            "f16" => KvStorage::F16,
            _ => unreachable!(),
        };
        let mut expected: Option<Observation> = None;
        for (pair, order) in protocol["order"].as_array().unwrap().iter().enumerate() {
            for mode in order.as_array().unwrap() {
                let mode = mode.as_str().unwrap();
                if reference_only && mode == "cpu" {
                    continue;
                }
                backend
                    .reference
                    .store(mode == "reference", Ordering::Relaxed);
                let actual = observe(&model, &backend, &prompt, storage, chunk, steps);
                let parity = expected.as_ref().is_none_or(|e| {
                    e.logits == actual.logits && e.kv == actual.kv && e.tokens == actual.tokens
                });
                let raw = json!({"case":case,"pair":pair,"mode":mode,"warmup":pair==0,"bit_parity":parity,"observation":actual.report});
                let filename = format!("{}-{mode}-{pair}.json", case["name"].as_str().unwrap());
                fs::write(
                    output.join(&filename),
                    serde_json::to_vec_pretty(&raw).unwrap(),
                )
                .unwrap();
                reports.push(json!({"file":filename,"sha256":hash_file(&output.join(&filename)),"case":case["name"],"pair":pair,"mode":mode,"bit_parity":parity}));
                assert!(
                    parity,
                    "{} {mode}/{pair}: logits/tokens/KV differ",
                    case["name"]
                );
                if expected.is_none() {
                    expected = Some(actual);
                }
            }
        }
    }
    let summary = json!({"passed":true,"source_commit":env::var("GITHUB_SHA").ok(),"source_revision":protocol["source_revision"],
        "protocol":protocol,"protocol_sha256":sha256_hex(protocol_text.as_bytes()),"test_source_sha256":sha256_hex(include_bytes!("qwen3_attention_profile.rs")),
        "artifact_sha256":artifact_hash,"reference_sha256":hash_file(Path::new(&reference_path)),"test_executable_sha256":hash_file(&env::current_exe().unwrap()),
        "selection":if reference_only {"reference-only"} else {"paired"},"requested_isa":format!("{:?}",backend.isa),"effective_isa":format!("{:?}",backend.isa.effective()),
        "host_cpuinfo":fs::read_to_string("/proc/cpuinfo").unwrap().lines().find(|s|s.starts_with("model name")).unwrap_or("unknown"),
        "affinity":fs::read_to_string("/proc/self/status").unwrap().lines().find(|s|s.starts_with("Cpus_allowed_list:")).unwrap_or("unknown"),
        "cache_state":"uncontrolled","exclusive_host":false,"reports":reports,
        "scope":"Inclusive per-operation wall spans; QK/softmax/AV only inside causal_attention, excluding KV decode/RoPE/projections. Whole forward includes instrumentation overhead. No original acceptance gates replaced and no per-kernel cycle attribution."});
    fs::write(
        output.join("summary.json"),
        serde_json::to_vec_pretty(&summary).unwrap(),
    )
    .unwrap();
    println!(
        "qwen3_attention_profile={} reports={}",
        output.display(),
        reports.len()
    );
}
