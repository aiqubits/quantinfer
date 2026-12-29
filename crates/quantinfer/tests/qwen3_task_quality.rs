#![cfg(feature = "cpu")]
//! Public-cohort likelihood scoring against independent Transformers F32.
use quantinfer::{
    cpu::{resolve_backend, CpuModel, ModelSource},
    format::{sha256_hex, sha256_reader, GgmlType},
    runtime::{DecoderModel, KvCache, KvStorage},
};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    path::{Path, PathBuf},
};

fn nll(logits: &[f32], target: usize) -> f64 {
    assert!(target < logits.len() && logits.iter().all(|v| v.is_finite()));
    let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    maximum
        + logits
            .iter()
            .map(|&v| (f64::from(v) - maximum).exp())
            .sum::<f64>()
            .ln()
        - f64::from(logits[target])
}

fn tokens(value: &Value) -> Vec<usize> {
    serde_json::from_value(value.clone()).unwrap()
}
fn numbers(value: &Value) -> Vec<f64> {
    serde_json::from_value(value.clone()).unwrap()
}
fn hash_file(path: &Path) -> String {
    sha256_reader(&mut fs::File::open(path).unwrap()).unwrap()
}
fn cache_length(cache: &KvCache, expected: usize, storage: KvStorage) {
    assert_eq!(cache.storage(), storage);
    let bytes = match storage {
        KvStorage::F32 => 1024 * 4,
        KvStorage::Q8_0 => 32 * 36,
        KvStorage::F16 => 1024 * 2,
    };
    assert_eq!(cache.memory_bytes(), 28 * expected * 2 * bytes);
    assert!(cache.allocated_bytes() <= cache.capacity_bytes());
    for layer in 0..28 {
        assert_eq!(cache.sequence_length(layer).unwrap(), expected);
    }
}

// PIQA contexts may all fit in one chunk. Exercise the cache-only layer
// separately on consecutive public tokens, outside the scored counters.
fn check_intermediate_chunk(
    model: &CpuModel,
    backend: &quantinfer::cpu::CpuScalar,
    variant: &str,
    reference: &Value,
) -> Value {
    use quantinfer::{core::DType, cpu::CpuScalar, kernel::KernelBackend};
    let (dtype, counter): (_, fn() -> u64) = match variant {
        "q4_ggml" => (DType::Q4_0, || CpuScalar::ggml_panel_calls().0),
        "q4_k_ggml" => (DType::Q4_K, CpuScalar::q4_k_panel_rows),
        "q5_k_ggml" => (DType::Q5_K, CpuScalar::q5_panel_rows),
        "q6_k_ggml" => (DType::Q6_K, CpuScalar::q6_panel_rows),
        "f32_ggml" => (DType::F32, CpuScalar::f32_panel_calls),
        _ => return Value::Null,
    };
    if !backend.supports_kv_only_prefill(dtype) {
        return Value::Null;
    }

    let windows = &reference["perplexity_windows"];
    let mut prompt = tokens(&windows[0]);
    let next = tokens(&windows[1]);
    assert_eq!(prompt.pop(), Some(next[0]));
    prompt.extend_from_slice(&next[..8]);
    assert_eq!(prompt.len(), 136);
    let width = model.vocab_size();
    let mut full = model.new_cache(137).unwrap();
    let mut selected = model.new_cache(137).unwrap();

    let paired = dtype == DType::Q4_K
        && backend.config().isa.effective() == quantinfer::cpu::CpuIsa::Avx2
        && backend.effective_threads() <= 2;
    let quad = matches!(dtype, DType::Q4_K | DType::Q5_K)
        && backend.config().isa.effective() == quantinfer::cpu::CpuIsa::Avx512
        && backend.effective_threads() <= 2;
    let counts_rows = matches!(dtype, DType::Q4_K | DType::Q5_K | DType::Q6_K);
    let split = counts_rows && backend.effective_threads() == 2;
    let splits = CpuScalar::k_column_splits;
    let initial_splits = splits();
    let short = CpuScalar::short_q4_panel_calls;
    let short_prompt = dtype == DType::Q4_0 && backend.effective_threads() == 2;
    let initial_short = short();
    let quads = CpuScalar::quad_affine_gemv_calls;
    let initial_quads = quads();
    let pairs = CpuScalar::paired_q4_k_gemv_calls;
    let initial_pairs = pairs();
    let start = counter();
    drop(model.forward(&prompt[..128], &mut full).unwrap());
    let expected = model.forward(&prompt[128..], &mut full).unwrap();
    let middle = counter();
    let middle_splits = splits();
    let middle_short = short();
    let coverage = |(a, b): (u64, u64), (c, d)| (a.wrapping_sub(c), b.wrapping_sub(d));
    assert_eq!(
        coverage(middle_short, initial_short),
        if short_prompt { (140, 56) } else { (0, 0) }
    );
    assert_eq!(
        middle_splits.wrapping_sub(initial_splits),
        if split { 196 } else { 0 }
    );
    let queries = CpuScalar::gqa_decode_rows();
    assert_eq!(pairs(), initial_pairs);
    assert_eq!(quads(), initial_quads);
    let actual = model.prefill_last(&prompt, &mut selected, 128).unwrap();
    let complete = middle.wrapping_sub(start);
    let optimized = counter().wrapping_sub(middle);
    let selected_queries = CpuScalar::gqa_decode_rows().wrapping_sub(queries);
    let single_query = backend.effective_threads() <= 2;
    assert_eq!(selected_queries, u64::from(single_query));
    let after_quads = quads();
    let prefill_quads = after_quads.wrapping_sub(initial_quads);
    assert_eq!(prefill_quads, if quad { 5 } else { 0 });
    let after_prefill = pairs();
    let prefill_pairs = after_prefill.wrapping_sub(initial_pairs);
    assert_eq!(prefill_pairs, if paired { 5 } else { 0 });
    let after_splits = splits();
    let after_short = short();
    let (by_weight, by_column) = coverage(after_short, middle_short);
    assert_eq!(
        (by_weight, by_column),
        if short_prompt { (137, 54) } else { (0, 0) }
    );
    let prefill_splits = after_splits.wrapping_sub(middle_splits);
    assert_eq!(prefill_splits, if split { 191 } else { 0 });
    let counts = if counts_rows {
        // Above two workers the final eight-row chunk keeps all Q rows.
        (136 * 196, 136 * 191 + 5 + if single_query { 0 } else { 7 })
    } else {
        (2 * 196, 191 + 196)
    };
    assert_eq!((complete, optimized), counts, "intermediate chunk coverage");
    let logits = identical_f32(
        &expected.as_f32().unwrap()[7 * width..],
        actual.as_f32().unwrap(),
    );
    let prefill_kv = check_matching_cache(&full, &selected, 136);
    let expected = model.forward(&next[8..9], &mut full).unwrap();
    let decode_pairs = pairs().wrapping_sub(after_prefill);
    assert_eq!(decode_pairs, if paired { 196 } else { 0 });
    let decode_quads = quads().wrapping_sub(after_quads);
    assert_eq!(decode_quads, if quad { 196 } else { 0 });
    let decode_splits = splits().wrapping_sub(after_splits);
    assert_eq!(short(), after_short);
    assert_eq!(decode_splits, 0);
    let before_quad_selected = quads();
    let before_selected = pairs();
    let actual = model.forward_last(&next[8..9], &mut selected).unwrap();
    assert_eq!(pairs().wrapping_sub(before_selected), decode_pairs);
    assert_eq!(quads().wrapping_sub(before_quad_selected), decode_quads);
    assert_eq!(splits(), after_splits);
    assert_eq!(short(), after_short);
    let continuation = identical_f32(expected.as_f32().unwrap(), actual.as_f32().unwrap());
    let decode_kv = check_matching_cache(&full, &selected, 137);
    json!({"prompt_tokens":136,"chunk_tokens":128,"vocabulary":width,"selected_queries":selected_queries,
           "counter": if counts_rows {"panel_rows"} else {"panel_calls"},
           "q4_short_by_weight":by_weight, "q4_short_by_column":by_column,
           "k_column_splits_prefill":prefill_splits, "k_column_splits_decode":decode_splits,
           "quad_affine_gemv_prefill":prefill_quads, "quad_affine_gemv_decode":decode_quads,
           "paired_q4_k_gemv_prefill":prefill_pairs, "paired_q4_k_gemv_decode":decode_pairs,
           "full":complete,"optimized":optimized,"logits_sha256":logits,
           "continuation_sha256":continuation,"prefill_kv":prefill_kv,"decode_kv":decode_kv})
}

fn identical_f32(reference: &[f32], actual: &[f32]) -> String {
    assert_eq!(reference.len(), actual.len());
    for (i, (&a, &b)) in reference.iter().zip(actual).enumerate() {
        assert!(
            a.is_finite() && a.to_bits() == b.to_bits(),
            "state mismatch at {i}: {a} vs {b}"
        );
    }
    sha256_hex(
        &actual
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    )
}

fn check_matching_cache(full: &KvCache, selected: &KvCache, length: usize) -> Vec<Value> {
    cache_length(full, length, KvStorage::F32);
    cache_length(selected, length, KvStorage::F32);
    (0..28)
        .map(|layer| {
            let keys = identical_f32(
                full.key_values(layer).unwrap(),
                selected.key_values(layer).unwrap(),
            );
            let values = identical_f32(
                full.value_values(layer).unwrap(),
                selected.value_values(layer).unwrap(),
            );
            json!({"layer":layer,"keys_sha256":keys,"values_sha256":values})
        })
        .collect()
}

#[test]
fn state_comparison_rejects_nonfinite_and_distinct_float_bits() {
    assert_eq!(
        identical_f32(&[1.0], &[1.0]),
        sha256_hex(&1f32.to_le_bytes())
    );
    for (a, b) in [
        (0.0, -0.0),
        (1.0, 1.0 + f32::EPSILON),
        (f32::NAN, f32::NAN),
        (f32::INFINITY, f32::INFINITY),
    ] {
        assert!(std::panic::catch_unwind(|| identical_f32(&[a], &[b])).is_err());
    }
}

#[derive(Debug, PartialEq)]
struct Scores {
    perplexity: Vec<Vec<f64>>,
    tasks: Vec<Vec<Vec<f64>>>,
}

fn score(model: &CpuModel, reference: &Value, storage: KvStorage) -> Scores {
    let vocabulary = model.vocab_size();
    assert_eq!(vocabulary, 151936);
    let window_count = reference["perplexity_windows"].as_array().unwrap().len();
    let task_count = reference["tasks"].as_array().unwrap().len();
    let mut perplexity = Vec::new();
    for (index, window) in reference["perplexity_windows"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let window = tokens(window);
        assert_eq!(window.len(), 129);
        let mut cache = model.new_cache(512).unwrap();
        cache.set_storage(storage).unwrap();
        let logits = model.forward(&window[..128], &mut cache).unwrap();
        cache_length(&cache, 128, storage);
        let logits = logits.as_f32().unwrap();
        assert_eq!(logits.len(), 128 * vocabulary);
        perplexity.push(
            logits
                .chunks_exact(vocabulary)
                .zip(&window[1..])
                .map(|(row, &target)| nll(row, target))
                .collect(),
        );
        println!("public_perplexity_window={}/{window_count}", index + 1);
    }
    let mut tasks = Vec::new();
    for task in reference["tasks"].as_array().unwrap() {
        let context = tokens(&task["context_tokens"]);
        let mut cache = model.new_cache(512).unwrap();
        cache.set_storage(storage).unwrap();
        let first = model.prefill_last(&context, &mut cache, 128).unwrap();
        cache_length(&cache, context.len(), storage);
        let mut choices = Vec::new();
        for choice in task["choices"].as_array().unwrap() {
            let choice = tokens(choice);
            assert!(!choice.is_empty() && context.len() + choice.len() <= 512);
            let mut losses = vec![nll(first.as_f32().unwrap(), choice[0])];
            if choice.len() > 1 {
                let mut branch = cache.clone();
                let logits = model
                    .forward(&choice[..choice.len() - 1], &mut branch)
                    .unwrap();
                cache_length(&branch, context.len() + choice.len() - 1, storage);
                losses.extend(
                    logits
                        .as_f32()
                        .unwrap()
                        .chunks_exact(vocabulary)
                        .zip(&choice[1..])
                        .map(|(row, &target)| nll(row, target)),
                );
            }
            assert_eq!(losses.len(), choice.len());
            choices.push(losses);
        }
        assert_eq!(choices.len(), 2);
        tasks.push(choices);
        println!("public_piqa_question={}/{task_count}", tasks.len());
    }
    Scores { perplexity, tasks }
}

fn paired_dtype(variant: &str) -> Option<GgmlType> {
    match variant {
        "f16_ggml" | "f16_fma" => Some(GgmlType::F16),
        "bf16_ggml" | "bf16_fma" | "bf16_dot" => Some(GgmlType::BF16),
        "f32_ggml" | "f32_fma" => Some(GgmlType::F32),
        "q4_vnni" | "q4_0_integer" | "q4_ggml" | "q4_q8_kv" => Some(GgmlType::Q4_0),
        "q4_k_integer" | "q4_k_ggml" => Some(GgmlType::Q4_K),
        "q5_k_integer" | "q5_k_ggml" => Some(GgmlType::Q5_K),
        "q6_k_integer" | "q6_k_ggml" => Some(GgmlType::Q6_K),
        "q8_0_integer" | "q8_0_ggml" => Some(GgmlType::Q8_0),
        _ => None,
    }
}

fn inventory(path: &Path, reference: &Value, variant: &str) -> BTreeMap<String, Value> {
    let source = ModelSource::open(path).unwrap();
    let reader = source.open_reader(None).unwrap();
    let paired = paired_dtype(variant);
    if paired.is_none() {
        reader.verify_qif().unwrap();
    }
    let spec = CpuModel::spec_from_gguf(&reader, None).unwrap();
    assert_eq!(spec.architecture, "qwen3");
    assert_eq!(spec.layers.len(), 28);
    let expected = reference["source_nonprojection_sha256"]
        .as_object()
        .unwrap();
    assert_eq!(expected.len(), 115);
    let mut projection_count = 0;
    let mut kinds = BTreeSet::new();
    let mut inventory = BTreeMap::new();
    for tensor in reader.tensors() {
        let hash = sha256_hex(reader.tensor_data(&tensor.name).unwrap().as_ref());
        // GGML stores the tied output in [vocab, hidden] byte order. The
        // independent native reference transposes only output.weight.
        let expected_name = if paired.is_some() && tensor.name == "output.weight" {
            "token_embd.weight"
        } else {
            &tensor.name
        };
        if let Some(expected) = expected.get(expected_name) {
            assert_eq!(tensor.dtype, GgmlType::F32);
            assert_eq!(
                hash,
                expected.as_str().unwrap(),
                "untouched {}",
                tensor.name
            );
        } else {
            assert!(tensor.name.starts_with("blk.") && tensor.shape.len() == 2);
            projection_count += 1;
            kinds.insert(format!("{:?}", tensor.dtype));
            if let Some(expected) = paired {
                assert_eq!(tensor.dtype, expected);
                assert!(reader.matrix_uses_output_rows(&tensor.name).unwrap());
            } else if variant != "mixed" {
                assert_eq!(format!("{:?}", tensor.dtype).to_lowercase(), variant);
            }
        }
        inventory.insert(tensor.name.clone(),json!({"shape":tensor.shape,"dtype":format!("{:?}",tensor.dtype),
            "output_rows":tensor.shape.len()==2 && reader.matrix_uses_output_rows(&tensor.name).unwrap(),"bytes":tensor.size,"sha256":hash}));
    }
    assert_eq!(projection_count, 196);
    assert_eq!(inventory.len(), 311);
    if variant == "mixed" {
        assert!(
            kinds.len() >= 2,
            "a mixed model must actually select multiple precisions"
        );
    }
    inventory
}

fn expected_scores(reference: &Value) -> Scores {
    Scores {
        perplexity: reference["perplexity_nll"]
            .as_array()
            .unwrap()
            .iter()
            .map(numbers)
            .collect(),
        tasks: reference["tasks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| {
                t["reference_nll"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(numbers)
                    .collect()
            })
            .collect(),
    }
}

fn protocol_bytes(cohort: &str) -> &'static [u8] {
    match cohort {
        "standard" => include_bytes!("../../../tests/fixtures/qwen3-quality/protocol.json"),
        "extended" => {
            include_bytes!("../../../tests/fixtures/qwen3-quality/protocol-extended.json")
        }
        _ => panic!("unknown quality cohort {cohort}"),
    }
}

fn check_cohort(reference: &Value, cohort: &str) -> Value {
    let bytes = protocol_bytes(cohort);
    let protocol: Value = serde_json::from_slice(bytes).unwrap();
    assert_eq!(reference["protocol"], protocol);
    assert_eq!(reference["protocol_sha256"], sha256_hex(bytes));
    let selection = &protocol["selection"];
    let windows = reference["perplexity_windows"].as_array().unwrap();
    assert_eq!(
        selection["predicted_perplexity_tokens"],
        windows.len() * 128
    );
    assert_eq!(
        selection["piqa_samples"],
        reference["tasks"].as_array().unwrap().len()
    );
    assert!(windows.iter().all(|w| w.as_array().unwrap().len() == 129));
    assert!(windows.windows(2).all(|pair| pair[0][128] == pair[1][0]));
    protocol
}

fn metrics(scores: &Scores, reference: &Value) -> Value {
    let count = scores.perplexity.iter().map(Vec::len).sum::<usize>();
    assert_eq!(
        reference["protocol"]["selection"]["predicted_perplexity_tokens"],
        count
    );
    let mean = scores.perplexity.iter().flatten().sum::<f64>() / count as f64;
    assert!(mean.is_finite() && mean >= 0.0);
    let mut predictions = Vec::new();
    let (mut correct, mut normalized_correct) = (0, 0);
    for (index, choices) in scores.tasks.iter().enumerate() {
        let total: Vec<_> = choices.iter().map(|c| c.iter().sum::<f64>()).collect();
        let normalized: Vec<_> = total
            .iter()
            .zip(choices)
            .map(|(s, c)| s / c.len() as f64)
            .collect();
        assert!(total.iter().all(|v| v.is_finite()));
        let prediction = usize::from(total[1] < total[0]);
        let normalized_prediction = usize::from(normalized[1] < normalized[0]);
        let label = reference["tasks"][index]["label"].as_u64().unwrap() as usize;
        correct += usize::from(prediction == label);
        normalized_correct += usize::from(normalized_prediction == label);
        predictions.push(json!({"index":index,"label":label,"prediction":prediction,"token_normalized_prediction":normalized_prediction,
            "nll":total,"token_normalized_nll":normalized,"choice_lengths":choices.iter().map(Vec::len).collect::<Vec<_>>()}));
    }
    assert_eq!(
        reference["protocol"]["selection"]["piqa_samples"],
        predictions.len()
    );
    json!({"predicted_perplexity_tokens":count,"mean_nll":mean,"perplexity":mean.exp(),"correct":correct,
        "token_normalized_correct":normalized_correct,"questions":predictions})
}

// A perplexity window predicts 128 tokens. The context is chunked by
// prefill_last, and each continuation scores its first target directly
// from the cached context logits, then performs at most one forward.
fn scored_batches(reference: &Value) -> Vec<usize> {
    let mut rows = vec![128; reference["perplexity_windows"].as_array().unwrap().len()];
    for task in reference["tasks"].as_array().unwrap() {
        rows.extend(
            task["context_tokens"]
                .as_array()
                .unwrap()
                .chunks(128)
                .map(<[Value]>::len),
        );
        for choice in task["choices"].as_array().unwrap() {
            let n = choice.as_array().unwrap().len() - 1;
            if n > 0 {
                rows.push(n);
            }
        }
    }
    rows
}

// Only a task context calls prefill_last. Earlier 128-row chunks skip
// final Q, O and MLP. The last chunk uses one row for O/MLP and, at
// one or two workers, one row for Q.
// Perplexity and continuation forwards consume every logit.
fn context_cache_chunks(reference: &Value) -> u64 {
    reference["tasks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|task| {
            task["context_tokens"]
                .as_array()
                .unwrap()
                .len()
                .saturating_sub(1)
                / 128
        })
        .sum::<usize>() as u64
}

fn strict_k_projection_rows(reference: &Value, batches: &[usize], workers: usize) -> u64 {
    let extra = reference["tasks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|task| {
            task["context_tokens"]
                .as_array()
                .unwrap()
                .len()
                .saturating_sub(1)
        })
        .sum::<usize>();
    let skipped_queries = if workers <= 2 {
        extra as u64
    } else {
        context_cache_chunks(reference) * 128
    };
    (batches.iter().sum::<usize>() * 196 - extra * 4) as u64 - skipped_queries
}

// Count real rows in actual forwards, excluding panel padding and decode.
fn expected_k_panel_rows(batches: &[usize], workers: usize) -> u64 {
    let rows: usize = batches
        .iter()
        .copied()
        .filter(|&n| match n {
            24..=32 => workers <= 2,
            64 | 96 | 128 => workers <= n / 32,
            _ => false,
        })
        .sum();
    rows as u64 * 28 * 7
}

#[test]
fn integer_panel_coverage_respects_batch_boundaries_and_worker_count() {
    let batches = [1, 23, 24, 26, 31, 32, 33, 64, 80, 96, 128, 129];
    for (workers, rows) in [(1, 401), (2, 401), (3, 224), (4, 128), (5, 0)] {
        assert_eq!(expected_k_panel_rows(&batches, workers), rows * 196);
    }
}

#[test]
fn scored_batch_counts_keep_short_tails_and_skip_empty_continuations() {
    let reference = json!({"perplexity_windows":[[],[]],"tasks":[
        {"context_tokens":vec![0;259],"choices":[[1],[2,3,4]]},
        {"context_tokens":vec![0;128],"choices":[vec![0;9],vec![0;8]]}
    ]});
    assert_eq!(
        scored_batches(&reference),
        [128, 128, 128, 128, 3, 2, 128, 8, 7]
    );
    // Full forwards retain all seven projections at all 28 layers.
    // Only the last token of each context needs final Q/O/MLP at <=2 workers.
    let batches = scored_batches(&reference);
    assert_eq!(context_cache_chunks(&reference), 2);
    for workers in [1, 2] {
        assert_eq!(
            strict_k_projection_rows(&reference, &batches, workers),
            (256 + 2 + 8 + 7) * 196 + (259 + 128) * 191 + 2 * 5
        );
    }
    // More workers still skip Q in the two intermediate chunks.
    assert_eq!(
        strict_k_projection_rows(&reference, &batches, 3),
        660 * 196 - (258 + 127) * 4 - 256
    );
}

#[test]
#[ignore = "requires pinned Qwen3 artifact and public-data independent reference"]
fn qwen3_public_tasks_perplexity_and_mixed_container_parity() {
    let executable_sha256 = hash_file(&env::current_exe().unwrap());
    let path = PathBuf::from(env::var_os("QUANTINFER_QWEN3_TASK_MODEL").unwrap());
    let reference_path = PathBuf::from(env::var_os("QUANTINFER_QWEN3_TASK_REFERENCE").unwrap());
    let report_path = PathBuf::from(env::var_os("QUANTINFER_QWEN3_TASK_REPORT").unwrap());
    assert!(
        !report_path.exists(),
        "retain previous reports, choose a new output"
    );
    let variant = env::var("QUANTINFER_QWEN3_TASK_VARIANT").unwrap();
    assert!(
        paired_dtype(&variant).is_some()
            || ["f32", "q8_0", "q4_0", "q4_k", "q5_k", "q6_k", "mixed"].contains(&variant.as_str())
    );
    let reference: Value = serde_json::from_slice(&fs::read(&reference_path).unwrap()).unwrap();
    let cohort = env::var("QUANTINFER_QWEN3_TASK_COHORT").unwrap_or_else(|_| "standard".into());
    let protocol = check_cohort(&reference, &cohort);
    assert_eq!(reference["status"], "reference_complete");
    if let Ok(commit) = env::var("GITHUB_SHA") {
        assert_eq!(reference["source_commit"], commit);
    }
    assert_eq!(
        reference["model_manifest_sha256"],
        sha256_hex(include_bytes!(
            "../../../model-zoo/manifests/qwen3-0.6b.json"
        ))
    );
    assert_eq!(
        reference["source_revision"],
        "c1899de289a04d12100db370d81485cdf75e47ca"
    );
    for (index, task) in reference["tasks"].as_array().unwrap().iter().enumerate() {
        assert_eq!(task["index"], index);
    }
    let expected = expected_scores(&reference);
    let baseline = metrics(&expected, &reference);
    let source_inventory = inventory(&path, &reference, &variant);
    let source = ModelSource::open(&path).unwrap();
    let reader = source.open_reader(None).unwrap();
    let backend = resolve_backend(&reader, None).unwrap();
    let avx2_only = env::var("QUANTINFER_QWEN3_AVX2_ONLY").as_deref() == Ok("true");
    let backend = if avx2_only {
        use quantinfer::cpu::{CpuIsa, CpuRuntimeConfig, CpuScalar};
        let config = backend.config();
        assert!(matches!(
            config.isa.effective(),
            CpuIsa::Avx2 | CpuIsa::Avx512
        ));
        assert_eq!(CpuIsa::Avx2.effective(), CpuIsa::Avx2, "AVX2 unavailable");
        CpuScalar::with_config(CpuRuntimeConfig {
            isa: CpuIsa::Avx2,
            ..config
        })
    } else {
        backend
    };
    let fused = matches!(variant.as_str(), "f32_fma" | "f16_fma" | "bf16_fma");
    let native = variant == "bf16_dot";
    let compact = matches!(paired_dtype(&variant), Some(GgmlType::F16 | GgmlType::BF16));
    let backend = if native {
        backend
            .with_bf16_prefill()
            .expect("native AVX-512 BF16 required")
    } else if fused {
        backend
            .with_fused_prefill()
            .expect("fused prefill requires AVX-512F or AVX2 with FMA")
    } else if variant == "q4_0_integer" {
        backend
            .with_avx2_q8_activations()
            .expect("AVX2 required for Q4_0 integer panels")
    } else if variant.ends_with("_integer") {
        backend
            .with_integer_activations()
            .expect("AVX2 required for integer output rows")
    } else if variant == "q4_vnni" {
        backend
            .with_q8_activations()
            .expect("VNNI is required for the opt-in Q4 × Q8 quality comparison")
    } else {
        backend
    };
    let online = (fused || native || variant == "q4_vnni" || variant.ends_with("_integer"))
        && env::var("QUANTINFER_QWEN3_ONLINE_ATTENTION").as_deref() == Ok("true");
    let backend = if online {
        backend
            .with_online_attention()
            .expect("online prefill requires AVX-512F or AVX2 with FMA")
    } else {
        backend
    };
    let model = CpuModel::with_backend(backend, &reader, None).unwrap();
    drop(reader);
    let storage = if variant == "q4_q8_kv" {
        KvStorage::Q8_0
    } else {
        KvStorage::F32
    };
    let intermediate_chunk = check_intermediate_chunk(&model, &backend, &variant, &reference);
    let before = quantinfer::cpu::CpuScalar::gqa_online_rows();
    let before_compact = quantinfer::cpu::CpuScalar::compact_projection_calls();
    let before_native = quantinfer::cpu::CpuScalar::bf16_prefill_calls();
    let before_fused = quantinfer::cpu::CpuScalar::fused_projection_calls();
    let before_f32 = quantinfer::cpu::CpuScalar::f32_panel_calls();
    let (before_strict, before_vnni) = quantinfer::cpu::CpuScalar::ggml_panel_calls();
    let before_avx2 = quantinfer::cpu::CpuScalar::avx2_q4_panel_calls();
    let before_amx = quantinfer::cpu::CpuScalar::amx_panels();
    let before_q4_k = quantinfer::cpu::CpuScalar::q4_k_panel_rows();
    let before_q5 = quantinfer::cpu::CpuScalar::q5_panel_rows();
    let before_q6 = quantinfer::cpu::CpuScalar::q6_panel_rows();
    let before_k_panels = quantinfer::cpu::CpuScalar::k_panel_rows();
    let before_k = quantinfer::cpu::CpuScalar::k_input_batches();
    let before_integer = quantinfer::cpu::CpuScalar::integer_projection_calls();
    let scores = score(&model, &reference, storage);
    let batches = scored_batches(&reference);
    let integer = quantinfer::cpu::CpuScalar::integer_projection_calls();
    let integer_calls: [u64; 4] =
        std::array::from_fn(|i| integer[i].wrapping_sub(before_integer[i]));
    let k_batches = quantinfer::cpu::CpuScalar::k_input_batches().wrapping_sub(before_k);
    let expected_calls = [
        "q4_k_integer",
        "q5_k_integer",
        "q6_k_integer",
        "q8_0_integer",
    ]
    .map(|name| {
        if variant == name {
            batches.len() as u64 * 28 * 7
        } else {
            0
        }
    });
    assert_eq!(
        integer_calls, expected_calls,
        "unexpected integer projection coverage"
    );
    let expected_k = if expected_calls[..3].iter().any(|&n| n > 0) {
        batches.len() as u64 * 28 * 4
    } else {
        0
    };
    assert_eq!(k_batches, expected_k, "unexpected K activation batches");
    let k_panel_rows = quantinfer::cpu::CpuScalar::k_panel_rows().wrapping_sub(before_k_panels);
    let expected_panels = if expected_k > 0 {
        expected_k_panel_rows(&batches, backend.effective_threads())
    } else {
        0
    };
    assert_eq!(
        k_panel_rows, expected_panels,
        "unexpected integer K panel coverage"
    );
    let q4_k_panel_rows = quantinfer::cpu::CpuScalar::q4_k_panel_rows().wrapping_sub(before_q4_k);
    let q5_panel_rows = quantinfer::cpu::CpuScalar::q5_panel_rows().wrapping_sub(before_q5);
    let q6_panel_rows = quantinfer::cpu::CpuScalar::q6_panel_rows().wrapping_sub(before_q6);
    use quantinfer::kernel::KernelBackend;
    for (name, actual, supported) in [
        ("q4_k_ggml", q4_k_panel_rows, backend.supports_q4_k_panels()),
        ("q5_k_ggml", q5_panel_rows, backend.supports_q5_k_panels()),
        ("q6_k_ggml", q6_panel_rows, backend.supports_q6_k_panels()),
    ] {
        let expected = if variant == name && supported {
            strict_k_projection_rows(&reference, &batches, backend.effective_threads())
        } else {
            0
        };
        assert_eq!(actual, expected, "unexpected strict {name} panel coverage");
    }
    let (strict, vnni) = quantinfer::cpu::CpuScalar::ggml_panel_calls();
    let strict_calls = strict.wrapping_sub(before_strict);
    let vnni_calls = vnni.wrapping_sub(before_vnni);
    let avx2_calls = quantinfer::cpu::CpuScalar::avx2_q4_panel_calls().wrapping_sub(before_avx2);
    let amx_panels = quantinfer::cpu::CpuScalar::amx_panels().wrapping_sub(before_amx);
    // Quality is scored without AMX. Native AMX is verified separately against VNNI.
    assert_eq!(amx_panels, 0);
    let projection_calls = batches.len() as u64 * 28 * 7;
    let cache_chunks = context_cache_chunks(&reference);
    assert_eq!(
        avx2_calls,
        if variant == "q4_0_integer" {
            projection_calls
        } else {
            0
        }
    );
    assert_eq!(
        vnni_calls,
        if variant == "q4_vnni" {
            projection_calls
        } else {
            0
        }
    );
    if matches!(
        variant.as_str(),
        "q4_ggml" | "q4_q8_kv" | "q4_0_integer" | "q4_vnni"
    ) && matches!(
        backend.config().isa.effective(),
        quantinfer::cpu::CpuIsa::Avx2 | quantinfer::cpu::CpuIsa::Avx512
    ) {
        assert_eq!(
            strict_calls + avx2_calls + vnni_calls,
            if variant == "q4_ggml" {
                projection_calls - 5 * cache_chunks
            } else {
                projection_calls
            },
            "incomplete Q4_0 panel coverage"
        );
    }
    let fused_calls =
        quantinfer::cpu::CpuScalar::fused_projection_calls().wrapping_sub(before_fused);
    let eligible = batches.iter().filter(|&&n| n >= 8).count() as u64 * 28 * 7;
    let compact_calls =
        quantinfer::cpu::CpuScalar::compact_projection_calls().wrapping_sub(before_compact);
    let native_calls = quantinfer::cpu::CpuScalar::bf16_prefill_calls().wrapping_sub(before_native);
    let expected_compact = if compact {
        batches.len() as u64 * 28 * 7
    } else {
        0
    };
    assert_eq!(
        compact_calls, expected_compact,
        "incomplete compact projections"
    );
    assert_eq!(
        native_calls,
        if native { eligible } else { 0 },
        "unexpected BF16 dot coverage"
    );
    let f32_panel_calls = quantinfer::cpu::CpuScalar::f32_panel_calls().wrapping_sub(before_f32);
    let f32_panels = matches!(variant.as_str(), "f32_ggml" | "f32_fma")
        && backend.supports_f32_panels(&[1024, 1024]);
    assert_eq!(
        f32_panel_calls,
        if !f32_panels {
            0
        } else if backend.supports_kv_only_prefill(quantinfer::core::DType::F32) {
            projection_calls - 5 * cache_chunks
        } else {
            projection_calls
        },
        "unexpected resident F32 projection coverage"
    );
    let expected_fused = if fused { eligible } else { 0 };
    assert_eq!(
        fused_calls, expected_fused,
        "unexpected fused projection count"
    );
    let online_rows = quantinfer::cpu::CpuScalar::gqa_online_rows().wrapping_sub(before);
    let expected_rows = if online {
        batches.iter().map(|&n| n / 8 * 8).sum::<usize>() * 28
    } else {
        0
    };
    assert_eq!(
        online_rows, expected_rows as u64,
        "unexpected online attention coverage"
    );
    drop(model);
    let actual = metrics(&scores, &reference);
    assert_eq!(
        scores.perplexity.iter().map(Vec::len).collect::<Vec<_>>(),
        expected.perplexity.iter().map(Vec::len).collect::<Vec<_>>()
    );
    assert_eq!(
        scores
            .tasks
            .iter()
            .map(|choices| choices.iter().map(Vec::len).collect::<Vec<_>>())
            .collect::<Vec<_>>(),
        expected
            .tasks
            .iter()
            .map(|choices| choices.iter().map(Vec::len).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    );
    let total = scores.tasks.len();
    println!(
        "variant={variant} cohort={cohort} raw={}/{total} normalized={}/{total} perplexity={}",
        actual["correct"], actual["token_normalized_correct"], actual["perplexity"]
    );
    let mut failures = Vec::new();
    let ratio =
        (actual["mean_nll"].as_f64().unwrap() - baseline["mean_nll"].as_f64().unwrap()).exp();
    if !ratio.is_finite()
        || ratio
            > protocol["gates"]["maximum_perplexity_ratio"]
                .as_f64()
                .unwrap()
    {
        failures.push("perplexity regression");
    }
    for (metric, limit) in [
        ("correct", "maximum_raw_accuracy_lost_questions"),
        (
            "token_normalized_correct",
            "maximum_token_normalized_accuracy_lost_questions",
        ),
    ] {
        if baseline[metric].as_i64().unwrap() - actual[metric].as_i64().unwrap()
            > protocol["gates"][limit].as_i64().unwrap()
        {
            failures.push(metric);
        }
    }
    let mut maximum = 0.0_f64;
    for (a, b) in scores
        .perplexity
        .iter()
        .flatten()
        .chain(scores.tasks.iter().flatten().flatten())
        .zip(
            expected
                .perplexity
                .iter()
                .flatten()
                .chain(expected.tasks.iter().flatten().flatten()),
        )
    {
        maximum = maximum.max((a - b).abs());
    }
    if matches!(variant.as_str(), "f32" | "f32_ggml" | "f32_fma")
        && maximum
            > protocol["gates"]["maximum_f32_token_nll_error"]
                .as_f64()
                .unwrap()
    {
        failures.push("independent F32 token likelihood");
    }
    let mut report = json!({"schema_version":1,"source_commit":env::var("GITHUB_SHA").ok(),"test_executable_sha256":executable_sha256,"status":"failed","quality_status":if failures.is_empty(){"passed"}else{"failed"},"artifact_verification_complete":false,"variant":variant,"kv_storage":storage,
        "protocol":protocol,"cohort":cohort,"protocol_sha256":reference["protocol_sha256"],"reference_sha256":hash_file(&reference_path),"test_source_sha256":sha256_hex(include_bytes!("qwen3_task_quality.rs")),
        "artifact_sha256":hash_file(&path),"inventory":source_inventory,"baseline":baseline,"actual":actual,
        "perplexity_ratio":ratio,"maximum_independent_token_nll_error":maximum,"failures":failures,
        "integer_projection_calls":integer_calls,"k_input_batches":k_batches,"k_panel_rows":k_panel_rows,
        "compact_projection_calls":compact_calls,"native_bf16_calls":native_calls,
        "eligible_prefill_projections":eligible, "context_cache_chunks":cache_chunks,
        "fused_float_calls":fused_calls,"strict_q4_panel_calls":strict_calls,
        "avx2_q4_panel_calls":avx2_calls,"vnni_q4_panel_calls":vnni_calls,"amx_panels":amx_panels,
        "online_attention":online,"online_query_rows":online_rows,
        "requested_isa":format!("{:?}",backend.config().isa),"effective_isa":format!("{:?}",backend.config().isa.effective()),"effective_threads":backend.effective_threads(),
        "perplexity_token_nll":scores.perplexity,"task_token_nll":scores.tasks,"package_parity":null});
    report["intermediate_chunk"] = intermediate_chunk;
    report["q4_k_panel_rows"] = q4_k_panel_rows.into();
    report["q5_panel_rows"] = q5_panel_rows.into();
    report["q6_panel_rows"] = q6_panel_rows.into();
    report["f32_panel_calls"] = f32_panel_calls.into();
    fs::write(&report_path, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    if variant == "mixed" {
        let selection: Value = serde_json::from_slice(
            &fs::read(env::var_os("QUANTINFER_QWEN3_MIXED_REPORT").unwrap()).unwrap(),
        )
        .unwrap();
        let budget = report["protocol"]["mixed_precision"]["maximum_encoded_weight_bytes"]
            .as_u64()
            .unwrap();
        let encoded = source_inventory
            .values()
            .map(|v| v["bytes"].as_u64().unwrap())
            .sum::<u64>();
        assert!(encoded <= budget);
        assert_eq!(selection["selected_encoded_weight_bytes"], encoded);
        assert_eq!(selection["variant"], "mixed");
        let package = PathBuf::from(env::var_os("QUANTINFER_QWEN3_TASK_PACKAGE").unwrap());
        assert_eq!(inventory(&package, &reference, &variant), source_inventory);
        let source = ModelSource::open(&package).unwrap();
        let reader = source.open_reader(None).unwrap();
        let model = CpuModel::from_gguf(&reader, None, None).unwrap();
        drop(reader);
        assert_eq!(
            score(&model, &reference, storage),
            scores,
            "all mixed package token likelihoods"
        );
        report["package_parity"] = json!(true);
        report["mixed_selection"] = selection;
    }
    report["artifact_verification_complete"] = json!(true);
    report["status"] = json!(if failures.is_empty() {
        "passed"
    } else {
        "failed"
    });
    fs::write(&report_path, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    assert!(
        failures.is_empty(),
        "quality failures: {failures:?}; see {}",
        report_path.display()
    );
}

#[test]
fn likelihood_uses_stable_full_vocabulary_normalization() {
    let expected = (1.0_f64 + (-1.0_f64).exp()).ln();
    assert!((nll(&[1000.0, 999.0, -1000.0], 0) - expected).abs() < 1e-12);
    assert!((nll(&[0.0, -1.0, -2000.0], 0) - expected).abs() < 1e-12);
    assert!((nll(&[0.0, 0.0], 1) - 2.0_f64.ln()).abs() < 1e-12);
}

#[test]
fn extended_cohort_changes_only_the_sample_selection() {
    let standard: Value = serde_json::from_slice(protocol_bytes("standard")).unwrap();
    let extended: Value = serde_json::from_slice(protocol_bytes("extended")).unwrap();
    for key in ["gates", "datasets", "mixed_precision", "model_manifest"] {
        assert_eq!(standard[key], extended[key]);
    }
    for (name, protocol, count, tasks) in [
        ("standard", standard, 1024, 32),
        ("extended", extended, 8192, 256),
    ] {
        let reference = json!({"protocol":protocol,"protocol_sha256":sha256_hex(protocol_bytes(name)),
            "tasks":vec![0;tasks],"perplexity_windows":vec![vec![0;129];count/128]});
        assert_eq!(check_cohort(&reference, name), protocol);
        assert_eq!(
            protocol["selection"]["wikitext_test_first_tokens"],
            count + 1
        );
        assert_eq!(
            protocol["selection"]["calibration_validation_first_tokens"],
            512
        );
    }
}

#[test]
#[should_panic]
fn extended_cohort_refuses_a_smaller_reference() {
    let protocol: Value = serde_json::from_slice(protocol_bytes("extended")).unwrap();
    let reference = json!({"protocol":protocol,"protocol_sha256":sha256_hex(protocol_bytes("extended")),
        "tasks":vec![0;32],"perplexity_windows":vec![vec![0;129];64]});
    check_cohort(&reference, "extended");
}
