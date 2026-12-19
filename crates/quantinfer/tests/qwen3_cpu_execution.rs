#![cfg(feature = "cpu")]

//! Real-model dispatch parity and measured CPU workloads (opt-in, no timing assertions).
use quantinfer::{
    cpu::{CpuModel, ModelSource},
    format::{sha256_hex, sha256_reader, GgmlType},
    runtime::{select_token, DecoderModel, GenerationConfig},
};
use quantinfer_backend_cpu::{CpuIsa, CpuRuntimeConfig, CpuScalar};
use serde_json::{json, Value};
use std::{env, fs, time::Instant};

struct Run {
    logits: Vec<f32>,
    tokens: Vec<usize>,
    kv: Vec<(usize, String, String)>,
    kv_values: Option<Vec<f32>>,
    prefill_ms: f64,
    decode_ms: f64,
}

fn run(model: &CpuModel, prompt: &[usize], chunk: usize, steps: usize, capture_kv: bool) -> Run {
    let mut cache = model.new_cache(prompt.len() + steps).unwrap();
    let start = Instant::now();
    let mut logits = model.prefill_last(prompt, &mut cache, chunk).unwrap();
    let prefill_ms = start.elapsed().as_secs_f64() * 1000.0;
    let mut all = logits.as_f32().unwrap().to_vec();
    let mut tokens = Vec::new();
    let start = Instant::now();
    for _ in 0..steps {
        let next = select_token(&logits, &GenerationConfig::default()).unwrap();
        tokens.push(next);
        logits = model.forward_last(&[next], &mut cache).unwrap();
        all.extend_from_slice(logits.as_f32().unwrap());
    }
    let decode_ms = start.elapsed().as_secs_f64() * 1000.0;
    let layers = match model {
        CpuModel::Qwen3(model) => model.layers.len(),
        _ => panic!("Qwen3 required"),
    };
    let digest = |values: &[f32]| {
        sha256_hex(
            &values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
    };
    let kv = (0..layers)
        .map(|layer| {
            (
                cache.sequence_length(layer).unwrap(),
                digest(cache.key_values(layer).unwrap()),
                digest(cache.value_values(layer).unwrap()),
            )
        })
        .collect();
    Run {
        logits: all,
        tokens,
        kv,
        kv_values: capture_kv.then(|| {
            (0..layers)
                .flat_map(|layer| {
                    cache
                        .key_values(layer)
                        .unwrap()
                        .iter()
                        .chain(cache.value_values(layer).unwrap())
                        .copied()
                })
                .collect()
        }),
        prefill_ms,
        decode_ms,
    }
}

#[test]
#[ignore = "requires pinned real Qwen3-0.6B artifact and sequence-reference prompts"]
fn qwen3_native_cpu_dispatch_preserves_logits_tokens_and_kv() {
    let path = env::var_os("QUANTINFER_QWEN3_CPU_MODEL").expect("set real model");
    let reference: Value = serde_json::from_slice(
        &fs::read(env::var_os("QUANTINFER_QWEN3_SEQUENCE_REFERENCE").expect("set reference"))
            .unwrap(),
    )
    .unwrap();
    let pinned: Value =
        serde_json::from_str(include_str!("../../../model-zoo/manifests/qwen3-0.6b.json")).unwrap();
    assert_eq!(reference["source_revision"], pinned["source_revision"]);
    let reader = ModelSource::open(&path).unwrap().open_reader(None).unwrap();
    assert_eq!(
        CpuModel::spec_from_gguf(&reader, None)
            .unwrap()
            .architecture,
        "qwen3"
    );
    let output_rows = reader
        .tensors()
        .iter()
        .filter(|t| t.shape.len() == 2)
        .any(|t| reader.matrix_uses_output_rows(&t.name).unwrap());
    let cases: Vec<_> = reference["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|case| matches!(case["name"].as_str(), Some("english" | "long_prefill")))
        .map(|case| {
            let mut prompt =
                serde_json::from_value::<Vec<usize>>(case["prompt_tokens"].clone()).unwrap();
            prompt.truncate(256);
            (case["name"].as_str().unwrap().to_owned(), prompt)
        })
        .collect();
    assert_eq!(cases.len(), 2);
    let scalar = CpuModel::with_backend(CpuScalar::new(), &reader, None).unwrap();
    let baseline: Vec<_> = cases
        .iter()
        .map(|(_, prompt)| run(&scalar, prompt, 32, 4, output_rows))
        .collect();
    drop(scalar);
    let samples_count = env::var("QUANTINFER_QWEN3_CPU_SAMPLES")
        .map(|v| v.parse::<usize>().expect("sample count"))
        .unwrap_or(3);
    assert!((1..=9).contains(&samples_count));
    let mut reports = Vec::new();
    for isa in [CpuIsa::Scalar, CpuIsa::Avx2, CpuIsa::Avx512] {
        if isa.effective() != isa {
            continue;
        }
        for threads in [1, 4] {
            let backend = CpuScalar::with_config(CpuRuntimeConfig {
                isa,
                threads,
                workspace_reuse: true,
            });
            let kernels: Vec<_> = reader
                .tensors()
                .iter()
                .filter(|t| t.name.starts_with("blk.") && t.shape.len() == 2)
                .map(|t| {
                    let dtype = match t.dtype {
                        GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => {
                            quantinfer::core::DType::F32
                        }
                        GgmlType::Q8_0 => quantinfer::core::DType::Q8_0,
                        GgmlType::Q4_0 => quantinfer::core::DType::Q4_0,
                        GgmlType::Q4_K => quantinfer::core::DType::Q4_K,
                        GgmlType::Q5_K => quantinfer::core::DType::Q5_K,
                        GgmlType::Q6_K => quantinfer::core::DType::Q6_K,
                    };
                    let kernel = backend
                        .kernel_info(dtype, reader.matrix_uses_output_rows(&t.name).unwrap());
                    format!("{:?}:{}", kernel.isa, kernel.name)
                })
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect();
            let model = CpuModel::with_backend(backend, &reader, None).unwrap();
            for ((name, prompt), expected) in cases.iter().zip(&baseline) {
                // Repeated measurements; raw samples are retained rather than
                // asserting unstable timing on a shared development machine.
                let mut samples = Vec::new();
                let mut maximum = 0.0_f32;
                let mut maximum_kv = 0.0_f32;
                for _ in 0..samples_count {
                    let actual = run(&model, prompt, 32, 4, output_rows);
                    assert_eq!(actual.tokens, expected.tokens, "{isa:?}/{threads}/{name}");
                    assert_eq!(actual.logits.len(), expected.logits.len());
                    for (&a, &b) in actual.logits.iter().zip(&expected.logits) {
                        assert!(a.is_finite() && b.is_finite());
                        maximum = maximum.max((a - b).abs());
                    }
                    if !output_rows {
                        assert_eq!(maximum, 0.0, "native reduction order");
                        assert_eq!(actual.kv, expected.kv, "native KV parity");
                    } else {
                        assert!(maximum <= 0.001, "output-row SIMD max error: {maximum}");
                        let expected_kv = expected.kv_values.as_ref().unwrap();
                        let actual_kv = actual.kv_values.as_ref().unwrap();
                        assert_eq!(actual_kv.len(), expected_kv.len());
                        for (&a, &b) in actual_kv.iter().zip(expected_kv) {
                            assert!(a.is_finite() && b.is_finite());
                            maximum_kv = maximum_kv.max((a - b).abs());
                        }
                        assert!(
                            maximum_kv <= 0.001,
                            "output-row SIMD KV max error: {maximum_kv}"
                        );
                    }
                    samples.push(json!({"prefill_ms":actual.prefill_ms,"decode_ms":actual.decode_ms,"decode_tokens_per_sec":4000.0/actual.decode_ms}));
                }
                println!("qwen3_cpu_ok isa={isa:?} threads={threads} case={name} max_error={maximum} max_kv_error={maximum_kv} samples={samples:?}");
                reports.push(json!({"isa":format!("{isa:?}"),"requested_threads":threads,"effective_threads":backend.effective_threads(),"kernels":kernels,"case":name,"prompt_tokens":prompt.len(),"prefill_chunk_size":32,"decode_steps":4,"max_logit_error":maximum,"max_kv_error":maximum_kv,"samples":samples}));
            }
        }
    }
    if let Some(output) = env::var_os("QUANTINFER_QWEN3_CPU_REPORT") {
        let digest = sha256_reader(&mut fs::File::open(path).unwrap()).unwrap();
        fs::write(output, serde_json::to_vec_pretty(&json!({"source_commit":env::var("GITHUB_SHA").ok(),"passed":true,"source_revision":reference["source_revision"],"artifact_sha256":digest,"output_rows":output_rows,"cache_state":"uncontrolled","workloads":reports})).unwrap()).unwrap();
    }
}
