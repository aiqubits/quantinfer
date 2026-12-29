#![cfg(feature = "cpu")]
//! Frozen Qwen3 compact KV quality, chunking and physical allocation acceptance.
use quantinfer::{
    cpu::{resolve_backend, CpuModel, ModelSource},
    format::{sha256_hex, sha256_reader, GgmlType},
    runtime::{select_token, DecoderModel, GenerationConfig, KvStorage},
};
use serde_json::{json, Value};
use std::{env, fs, path::PathBuf};

#[derive(Debug, PartialEq)]
struct Snapshot {
    logits: Vec<Vec<f32>>,
    argmax: Vec<usize>,
    kv: Vec<(usize, String, String)>,
    used: usize,
    allocated: usize,
    capacity: usize,
    workspace: usize,
}

fn run(model: &CpuModel, case: &Value, storage: KvStorage, chunk: usize) -> Snapshot {
    let prompt: Vec<usize> = serde_json::from_value(case["prompt_tokens"].clone()).unwrap();
    let steps = case["steps"].as_array().unwrap();
    let mut cache = model.new_cache(prompt.len() + steps.len()).unwrap();
    cache.set_storage(storage).unwrap();
    let mut current = model.prefill_last(&prompt, &mut cache, chunk).unwrap();
    let (mut logits, mut argmax) = (Vec::new(), Vec::new());
    for (index, step) in steps.iter().enumerate() {
        if index > 0 {
            let input: Vec<usize> = serde_json::from_value(step["input_tokens"].clone()).unwrap();
            current = model.forward_last(&input, &mut cache).unwrap();
        }
        assert!(current.as_f32().unwrap().iter().all(|v| v.is_finite()));
        argmax.push(select_token(&current, &GenerationConfig::default()).unwrap());
        logits.push(current.as_f32().unwrap().to_vec());
    }
    let hash = |values: &[f32]| {
        sha256_hex(
            &values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
    };
    let kv = (0..28)
        .map(|layer| {
            (
                cache.sequence_length(layer).unwrap(),
                hash(cache.keys(layer).unwrap().as_f32().unwrap()),
                hash(cache.values(layer).unwrap().as_f32().unwrap()),
            )
        })
        .collect();
    Snapshot {
        logits,
        argmax,
        kv,
        used: cache.memory_bytes(),
        allocated: cache.allocated_bytes(),
        capacity: cache.capacity_bytes(),
        workspace: cache.workspace_allocated_bytes(),
    }
}

fn max_error(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
        .fold(0.0, f64::max)
}

fn kl(a: &[f32], b: &[f32]) -> f64 {
    let log_z = |values: &[f32]| {
        let m = values.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        m + values
            .iter()
            .map(|&v| (f64::from(v) - m).exp())
            .sum::<f64>()
            .ln()
    };
    let (za, zb) = (log_z(a), log_z(b));
    a.iter()
        .zip(b)
        .map(|(&a, &b)| {
            let log_p = f64::from(a) - za;
            log_p.exp() * (log_p - (f64::from(b) - zb))
        })
        .sum()
}

fn top10(values: &[f32]) -> Vec<usize> {
    let mut ids: Vec<_> = (0..values.len()).collect();
    ids.sort_unstable_by(|&a, &b| values[b].total_cmp(&values[a]).then(a.cmp(&b)));
    ids.truncate(10);
    ids
}

#[test]
#[ignore = "requires pinned F32 QIF and the independent 2K sequence reference"]
fn qwen3_compact_kv_storage_quality_chunking_and_allocation() {
    assert_eq!(
        std::env::consts::ARCH,
        "x86_64",
        "this profile requires x86_64 CPU"
    );
    let path = PathBuf::from(env::var_os("QUANTINFER_QWEN3_KV_MODEL").unwrap());
    let reference_path = PathBuf::from(env::var_os("QUANTINFER_QWEN3_KV_REFERENCE").unwrap());
    let output = PathBuf::from(env::var_os("QUANTINFER_QWEN3_KV_REPORT").unwrap());
    assert!(!output.exists(), "retain earlier evidence");
    let reference: Value = serde_json::from_slice(&fs::read(&reference_path).unwrap()).unwrap();
    let dtype = env::var("QUANTINFER_QWEN3_KV_STORAGE").unwrap_or_else(|_| "f16".into());
    let (storage, protocol_json, numerator, denominator) = match dtype.as_str() {
        "f16" => (
            KvStorage::F16,
            include_str!("../../../tests/fixtures/qwen3-kv/protocol.json"),
            1,
            2,
        ),
        "q8_0" => (
            KvStorage::Q8_0,
            include_str!("../../../tests/fixtures/qwen3-kv/q8_0.json"),
            9,
            32,
        ),
        _ => panic!("unknown compact KV protocol {dtype}"),
    };
    let protocol: Value = serde_json::from_str(protocol_json).unwrap();
    assert_eq!(protocol["kv_storage"], json!(["f32", dtype]));
    assert_eq!(
        protocol["memory"][format!("{dtype}_kv_capacity_fraction")],
        numerator as f64 / denominator as f64
    );
    assert_eq!(reference["source_revision"], protocol["source_revision"]);
    assert_eq!(reference["reference"]["dtype"], "float32");
    assert_eq!(reference["reference"]["attention"], "eager");
    assert_eq!(reference["reference"]["transformers"], "4.57.6");
    let cases = reference["cases"].as_array().unwrap();
    assert_eq!(
        cases
            .iter()
            .map(|c| c["name"].clone())
            .collect::<Vec<_>>()
            .as_slice(),
        protocol["cases"].as_array().unwrap().as_slice()
    );
    let source = ModelSource::open(&path).unwrap();
    let reader = source.open_reader(None).unwrap();
    reader.verify_qif().unwrap();
    assert_eq!(
        CpuModel::spec_from_gguf(&reader, None)
            .unwrap()
            .architecture,
        "qwen3"
    );
    assert_eq!(reader.tensors().len(), 311);
    assert!(reader.tensors().iter().all(|t| t.dtype == GgmlType::F32));
    let backend = resolve_backend(&reader, None).unwrap();
    let backend = match env::var("QUANTINFER_QWEN3_KV_ISA")
        .as_deref()
        .unwrap_or("auto")
    {
        "auto" => backend,
        requested @ ("avx2" | "avx512") => {
            use quantinfer::cpu::{CpuIsa, CpuRuntimeConfig, CpuScalar};
            let isa = if requested == "avx2" {
                CpuIsa::Avx2
            } else {
                CpuIsa::Avx512
            };
            assert!(matches!(
                backend.config().isa.effective(),
                CpuIsa::Avx2 | CpuIsa::Avx512
            ));
            assert_eq!(isa.effective(), isa, "requested KV ISA unavailable");
            CpuScalar::with_config(CpuRuntimeConfig {
                isa,
                ..backend.config()
            })
        }
        other => panic!("unknown KV ISA {other}"),
    };
    let model = CpuModel::with_backend(backend, &reader, None).unwrap();
    drop(reader);
    let mut report = json!({"source_commit":env::var("GITHUB_SHA").ok(),"passed":false,"protocol":protocol,
        "artifact_sha256":sha256_reader(&mut fs::File::open(path).unwrap()).unwrap(),
        "reference_sha256":sha256_reader(&mut fs::File::open(reference_path).unwrap()).unwrap(),
        "test_executable_sha256":sha256_reader(&mut fs::File::open(env::current_exe().unwrap()).unwrap()).unwrap(),
        "test_source_sha256":sha256_hex(include_bytes!("qwen3_kv_storage.rs")),
        "effective_isa":format!("{:?}",backend.config().isa.effective()),
        "requested_isa":format!("{:?}",backend.config().isa),"effective_threads":backend.effective_threads(),
        "f32_output_row_isa":format!("{:?}",backend.kernel_info(quantinfer::core::DType::F32,true).isa),"records":[]});
    fs::write(&output, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    let mut all_passed = true;
    for case in cases {
        let prompt_len = case["prompt_tokens"].as_array().unwrap().len();
        if case["name"] == "long_prefill" {
            assert_eq!(
                prompt_len as u64,
                protocol["long_prompt_tokens"].as_u64().unwrap()
            );
        }
        let float = run(&model, case, KvStorage::F32, prompt_len);
        let candidate = run(&model, case, storage, prompt_len);
        let chunked = run(
            &model,
            case,
            storage,
            protocol["prefill_chunk_tokens"].as_u64().unwrap() as usize,
        );
        // Allocation growth can depend on chunk boundaries. All logical state
        // must be bit-exact; each allocation remains bounded separately below.
        assert_eq!(candidate.logits, chunked.logits);
        assert_eq!(candidate.argmax, chunked.argmax);
        assert_eq!(candidate.kv, chunked.kv);
        let (mut independent, mut difference, mut divergence) = (0.0_f64, 0.0_f64, 0.0_f64);
        let mut overlap = 10;
        let mut per_position = Vec::new();
        let steps = case["steps"].as_array().unwrap();
        assert_eq!(float.logits.len(), steps.len());
        for (i, ((a, b), step)) in float
            .logits
            .iter()
            .zip(&candidate.logits)
            .zip(steps)
            .enumerate()
        {
            let expected: Vec<f32> = serde_json::from_value(step["logits"].clone()).unwrap();
            independent = independent.max(max_error(a, &expected));
            assert_eq!(float.argmax[i] as u64, step["next_token"].as_u64().unwrap());
            let logit_error = max_error(a, b);
            difference = difference.max(logit_error);
            let value = kl(a, b);
            assert!(value.is_finite() && value >= -1.0e-10);
            divergence = divergence.max(value);
            let b_top = top10(b);
            let common = top10(a).iter().filter(|i| b_top.contains(i)).count();
            overlap = overlap.min(common);
            per_position.push(json!({
                "step": i, "max_logit_error": logit_error,
                "probability_kl": value, "top10_overlap": common
            }));
        }
        assert_eq!(candidate.used * denominator, float.used * numerator);
        assert_eq!(candidate.capacity * denominator, float.capacity * numerator);
        for snapshot in [&candidate, &chunked] {
            assert!(snapshot.allocated <= snapshot.capacity);
            assert!(snapshot.workspace <= float.capacity / 28 + (prompt_len + steps.len()) * 4);
        }
        let fraction = (candidate.allocated + candidate.workspace) as f64
            / (float.allocated + float.workspace) as f64;
        let passed = independent
            <= protocol["quality"]["maximum_f32_independent_logit_error"]
                .as_f64()
                .unwrap()
            && difference
                <= protocol["quality"][format!("maximum_{dtype}_vs_f32_logit_error")]
                    .as_f64()
                    .unwrap()
            && divergence
                <= protocol["quality"][format!("maximum_f32_to_{dtype}_probability_kl")]
                    .as_f64()
                    .unwrap()
            && overlap
                >= protocol["quality"]["minimum_top10_overlap"]
                    .as_u64()
                    .unwrap() as usize
            && fraction
                <= protocol["memory"][format!("maximum_{dtype}_kv_and_workspace_fraction_of_f32")]
                    .as_f64()
                    .unwrap()
            && (case["name"] != "english" || candidate.argmax == float.argmax);
        report["records"].as_array_mut().unwrap().push(json!({"case":case["name"],"prompt_tokens":prompt_len,
            "positions":steps.len(),"per_position":per_position,"independent_f32_error":independent,(format!("{dtype}_vs_f32_error")):difference,
            "probability_kl":divergence,"minimum_top10_overlap":overlap,"f32_teacher_forced_argmax":float.argmax,
            (format!("{dtype}_teacher_forced_argmax")):candidate.argmax,(format!("{dtype}_chunk_parity")):true,(format!("full_{dtype}_kv_sha256")):candidate.kv,
            "f32_kv_allocated_bytes":float.allocated,(format!("{dtype}_kv_allocated_bytes")):candidate.allocated,
            (format!("{dtype}_workspace_allocated_bytes")):candidate.workspace,"kv_and_workspace_fraction":fraction,"passed":passed}));
        fs::write(&output, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
        all_passed &= passed;
        println!(
            "qwen3_{dtype}_kv case={} passed={passed} error={difference} kl={divergence} memory_fraction={fraction}",
            case["name"]
        );
    }
    assert!(
        all_passed,
        "{dtype} KV profile failed, see {}",
        output.display()
    );
    report["passed"] = json!(true);
    fs::write(output, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
}
