#![cfg(feature = "cpu")]

#[path = "support/heap.rs"]
mod heap;

use quantinfer::{
    cpu::{CpuModel, ModelSource},
    format::{sha256_hex, sha256_reader, GgmlType},
    runtime::{select_token, DecoderModel, GenerationConfig, MemoryPlan},
};
use quantinfer_backend_cpu::{CpuIsa, CpuRuntimeConfig, CpuScalar};
use serde_json::{json, Value};
use std::{env, fs, path::Path};

#[global_allocator]
static ALLOCATOR: heap::CountedSystem = heap::CountedSystem;

fn file_hash(path: impl AsRef<Path>) -> String {
    sha256_reader(&mut fs::File::open(path).unwrap()).unwrap()
}

#[test]
fn allocation_probe_observes_allocation_growth_and_release() {
    let baseline = heap::begin();
    let mut buffer = Vec::with_capacity(8 * 1024 * 1024);
    buffer.resize(8 * 1024 * 1024, 1_u8);
    std::hint::black_box(&buffer);
    assert!(heap::peak() >= baseline + buffer.capacity());
    buffer.reserve_exact(8 * 1024 * 1024);
    assert!(heap::peak() >= baseline + buffer.capacity());
    drop(buffer);
    assert!(heap::live().abs_diff(baseline) <= 65536);
}

#[test]
#[ignore = "requires pinned Qwen3 F32 QIF and independent 2048-token reference; run this test alone"]
fn qwen3_requested_heap_fits_generation_plan() {
    assert_eq!(env::consts::ARCH, "x86_64");
    assert_eq!(env::consts::OS, "linux");
    let path = env::var_os("QUANTINFER_QWEN3_SEQUENCE_MODEL").expect("F32 QIF");
    let reference_path = env::var_os("QUANTINFER_QWEN3_SEQUENCE_REFERENCE").expect("2K reference");
    let report_path = env::var_os("QUANTINFER_QWEN3_MEMORY_REPORT").expect("report path");
    let protocol_text = include_str!("../../../tests/fixtures/qwen3-memory/protocol.json");
    let protocol: Value = serde_json::from_str(protocol_text).unwrap();
    let reference: Value = serde_json::from_slice(&fs::read(&reference_path).unwrap()).unwrap();
    let pinned: Value =
        serde_json::from_str(include_str!("../../../model-zoo/manifests/qwen3-0.6b.json")).unwrap();
    assert_eq!(reference["source_revision"], pinned["source_revision"]);
    assert_eq!(reference["reference"]["transformers"], "4.57.6");
    assert_eq!(reference["reference"]["dtype"], "float32");
    assert_eq!(reference["reference"]["attention"], "eager");
    assert_eq!(reference["reference"]["use_cache"], true);
    assert_eq!(file_hash(&path), protocol["artifact_sha256"]);
    let reader = ModelSource::open(&path).unwrap().open_reader(None).unwrap();
    reader.verify_qif().unwrap();
    assert_eq!(reader.tensors().len(), 311);
    assert!(reader.tensors().iter().all(|t| t.dtype == GgmlType::F32));
    assert!(reader
        .tensors()
        .iter()
        .filter(|t| t.shape.len() == 2)
        .all(|t| !reader.matrix_uses_output_rows(&t.name).unwrap()));
    let spec = CpuModel::spec_from_gguf(&reader, None).unwrap();
    assert_eq!(spec.architecture, "qwen3");
    let avx2_only = env::var("QUANTINFER_QWEN3_AVX2_ONLY").as_deref() == Ok("true");
    let mut config = CpuRuntimeConfig::default();
    if avx2_only {
        config.isa = CpuIsa::Avx2;
        assert_eq!(config.isa.effective(), CpuIsa::Avx2, "AVX2 unavailable");
    }
    let isa = config.isa.effective();
    assert_eq!(config.threads, 1);
    assert!(config.workspace_reuse);
    let model = CpuModel::with_backend(CpuScalar::with_config(config), &reader, None).unwrap();
    drop(reader);
    let allowance = protocol["metadata_allowance_bytes"].as_u64().unwrap() as usize;
    let mut records = Vec::new();
    let mut failures = Vec::new();
    let mut long_state = None;
    for workload in protocol["cases"].as_array().unwrap() {
        let case = reference["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == workload["name"])
            .unwrap();
        let prompt: Vec<usize> = serde_json::from_value(case["prompt_tokens"].clone()).unwrap();
        assert_eq!(
            prompt.len(),
            workload["prompt_tokens"].as_u64().unwrap() as usize
        );
        let steps = case["steps"].as_array().unwrap();
        assert!(!steps.is_empty());
        let inputs: Vec<Vec<usize>> = steps
            .iter()
            .skip(1)
            .map(|s| serde_json::from_value(s["input_tokens"].clone()).unwrap())
            .collect();
        let context = prompt.len() + inputs.iter().map(Vec::len).sum::<usize>();
        let chunk = workload["chunk_tokens"].as_u64().unwrap() as usize;
        let plan = MemoryPlan::for_dense_generation(&spec, 0, context, chunk).unwrap();
        let planned = plan.total_bytes().unwrap();
        let mut cache = model.new_cache(context).unwrap();
        assert_eq!(cache.capacity_bytes(), plan.kv_cache_bytes);
        let mut first_state = None;
        for repetition in 0..protocol["repetitions"].as_u64().unwrap() {
            cache.clear();
            let retained_before = cache.allocated_bytes() + cache.workspace_allocated_bytes();
            let mut maximum = 0.0_f64;
            let before = (CpuScalar::gqa_prefill_rows(), CpuScalar::gqa_wide_rows());
            let baseline = heap::begin();
            let mut logits = model.prefill_last(&prompt, &mut cache, chunk).unwrap();
            // Count only the prompt. The reference may also supply multi-token
            // continuations that exercise a different kernel.
            let ordered = CpuScalar::gqa_prefill_rows().wrapping_sub(before.0);
            let wide = CpuScalar::gqa_wide_rows().wrapping_sub(before.1);
            for (i, step) in steps.iter().enumerate() {
                if i > 0 {
                    logits = model.forward_last(&inputs[i - 1], &mut cache).unwrap();
                }
                let expected = step["logits"].as_array().unwrap();
                let values = logits.as_f32().unwrap();
                assert_eq!(values.len(), expected.len());
                for (&a, b) in values.iter().zip(expected) {
                    let b = b.as_f64().unwrap();
                    assert!(a.is_finite() && b.is_finite());
                    maximum = maximum.max((f64::from(a) - b).abs());
                }
                assert_eq!(
                    select_token(&logits, &GenerationConfig::default()).unwrap(),
                    step["next_token"].as_u64().unwrap() as usize
                );
            }
            drop(logits);
            let peak = heap::peak().checked_sub(baseline).unwrap() + retained_before;
            let retained = heap::live().checked_sub(baseline).unwrap() + retained_before;
            let payload = cache.allocated_bytes() + cache.workspace_allocated_bytes();
            let state: Vec<_> = (0..spec.layers.len())
                .map(|layer| {
                    assert_eq!(cache.sequence_length(layer).unwrap(), context);
                    let hash = |x: &[f32]| {
                        sha256_hex(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
                    };
                    (
                        hash(cache.key_values(layer).unwrap()),
                        hash(cache.value_values(layer).unwrap()),
                    )
                })
                .collect();
            if let Some(first) = &first_state {
                assert_eq!(&state, first);
            } else {
                if workload["name"] == "long_prefill" {
                    if let Some(expected) = &long_state {
                        if expected != &state {
                            failures.push(format!(
                                "KV state differs across chunk sizes for {workload}"
                            ));
                        }
                    } else {
                        assert_eq!(chunk, 32);
                        long_state = Some(state.clone());
                    }
                }
                first_state = Some(state);
            }
            if matches!(isa, CpuIsa::Avx2 | CpuIsa::Avx512) {
                // Single-row suffixes are excluded from complete tile counts.
                // Tiny chunks borrow output space only beyond 256 tokens.
                let expected = match chunk {
                    1 | 7 => 0,
                    26 => 24,
                    32 | 64 | 128 => prompt.len(),
                    _ => panic!("unregistered GQA audit chunk {chunk}"),
                } as u64
                    * spec.layers.len() as u64;
                // The first 32- or 64-row chunks still use narrow tiles.
                // Only count wide chunks whose visible prefix has reached 128.
                let expected_wide = if isa == CpuIsa::Avx512 && matches!(chunk, 32 | 64 | 128) {
                    let narrow_prefix = (127 / chunk * chunk).min(prompt.len());
                    (prompt.len() - narrow_prefix) as u64 * spec.layers.len() as u64
                } else {
                    0
                };
                if (ordered, wide) != (expected, expected_wide) {
                    failures.push(format!("{workload} repeat{repetition}: ordered/wide rows {ordered}/{wide}, expected {expected}/{expected_wide}"));
                }
            }
            if peak > planned + allowance {
                failures.push(format!(
                    "{workload} repeat{repetition}: peak{peak} > plan{planned}+{allowance}"
                ));
            }
            if retained.abs_diff(payload) > allowance {
                failures.push(format!("{workload} repeat{repetition}: retained{retained} differs from payload{payload}"));
            }
            if maximum
                > protocol["maximum_independent_logit_error"]
                    .as_f64()
                    .unwrap()
            {
                failures.push(format!("independent logits error {maximum}"));
            }
            println!("qwen3_heap_audited case={} chunk={chunk} repetition={repetition} peak={peak} plan={planned} retained={retained}", workload["name"]);
            records.push(json!({"workload":workload,"repetition":repetition,
                "ordered_gqa_rows":ordered,"wide_gqa_rows":wide,"layer_kv_sha256":first_state,
                "context_tokens":context,"plan":plan,"non_weight_plan_bytes":planned,
                "peak_requested_bytes":peak,"retained_requested_bytes":retained,
                "kv_allocated_bytes":cache.allocated_bytes(),"workspace_allocated_bytes":cache.workspace_allocated_bytes(),
                "retained_before_bytes":retained_before,"maximum_independent_logit_error":maximum}));
        }
    }
    let report = json!({"source_commit":env::var("GITHUB_SHA").unwrap_or_else(|_| "local".into()),
        "passed":failures.is_empty(),"protocol":protocol,"protocol_sha256":sha256_hex(protocol_text.as_bytes()),
        "artifact_sha256":file_hash(path),"reference_sha256":file_hash(reference_path),
        "test_executable_sha256":file_hash(env::current_exe().unwrap()),
        "test_source_sha256":sha256_hex(include_bytes!("qwen3_memory_audit.rs")),
        "allocator_source_sha256":sha256_hex(include_bytes!("support/heap.rs")),
        "source_revision":pinned["source_revision"],"requested_isa":format!("{:?}",config.isa),
        "avx2_only":avx2_only,"effective_isa":format!("{isa:?}"),"effective_threads":config.threads,
        "records":records,"failures":failures});
    fs::write(report_path, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    assert!(failures.is_empty(), "{failures:?}");
}
