#![cfg(any(feature = "gptq", feature = "awq", feature = "autoround"))]
//! Real-model acceptance; run explicitly with the pinned Qwen3 preparation.
use quantinfer::{
    cpu::{CpuModel, ModelSource},
    runtime::{select_token, DecoderModel, GenerationConfig},
};
use quantinfer_format::{qif, sha256_hex, sha256_reader, GgmlType};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    env, fs,
    path::Path,
    process::{Command, Stdio},
    time::Instant,
};

fn hash_file(path: &Path) -> String {
    sha256_reader(&mut fs::File::open(path).unwrap()).unwrap()
}

fn tokens(path: &Path) -> Vec<Vec<usize>> {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|line| {
            serde_json::from_str::<Value>(line).unwrap()["tokens"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect()
        })
        .collect()
}

fn snapshot(model: &CpuModel, prompt: &[usize]) -> Value {
    let mut cache = model.new_cache(96).unwrap();
    let mut logits = model.prefill_last(prompt, &mut cache, 7).unwrap();
    let mut generated = Vec::new();
    let mut logit_hashes = Vec::new();
    for _ in 0..4 {
        logit_hashes.push(sha256_hex(
            &logits
                .as_f32()
                .unwrap()
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        ));
        let token = select_token(&logits, &GenerationConfig::default()).unwrap();
        generated.push(token);
        logits = model.forward_last(&[token], &mut cache).unwrap();
    }
    let hash = |values: &[f32]| {
        sha256_hex(
            &values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
    };
    let kv: Vec<_> = (0..28)
        .map(|layer| {
            assert_eq!(cache.sequence_length(layer).unwrap(), prompt.len() + 4);
            json!([
                hash(cache.key_values(layer).unwrap()),
                hash(cache.value_values(layer).unwrap())
            ])
        })
        .collect();
    json!({"generated":generated,"logits":logit_hashes,"kv":kv})
}

fn whole_model(algorithm: &str) {
    let root =
        env::var_os("QUANTINFER_QWEN3_CALIBRATED_DIR").expect("prepared inputs/report directory");
    let root = Path::new(&root);
    let input =
        env::var_os("QUANTINFER_QWEN3_CALIBRATED_SOURCE").expect("verified floating QIF source");
    let input = Path::new(&input);
    let reference = env::var_os("QUANTINFER_QWEN3_REFERENCE").expect("independent F32 reference");
    let reference: Value = serde_json::from_slice(&fs::read(reference).unwrap()).unwrap();
    let preparation: Value =
        serde_json::from_slice(&fs::read(root.join("preparation.json")).unwrap()).unwrap();
    let source_hash = hash_file(input);
    assert_eq!(source_hash, preparation["source_artifact_sha256"]);
    assert_eq!(
        preparation["source_revision"],
        "c1899de289a04d12100db370d81485cdf75e47ca"
    );
    let calibration_key = if algorithm == "awq" {
        "awq_calibration"
    } else {
        "calibration"
    };
    let dataset = root.join(format!("{calibration_key}-tokens.jsonl"));
    let holdout = root.join("holdout-tokens.jsonl");
    assert_eq!(
        hash_file(&dataset),
        preparation[calibration_key]["tokens_sha256"]
    );
    assert_eq!(hash_file(&holdout), preparation["holdout"]["tokens_sha256"]);
    let prompts = tokens(&holdout);
    let source = ModelSource::open(input).unwrap().open_reader(None).unwrap();
    source.verify_qif().unwrap();
    let model = CpuModel::from_gguf(&source, None, None).unwrap();
    let CpuModel::Qwen3(qwen) = &model else {
        panic!("Qwen3 required")
    };
    assert_eq!(qwen.layers.len(), 28);
    let reference_tokens: Vec<_> = reference["prompt_tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_u64().unwrap() as usize)
        .collect();
    let logits = model
        .forward_last(&reference_tokens, &mut model.new_cache(96).unwrap())
        .unwrap();
    let expected = reference["logits"].as_array().unwrap();
    assert!(logits.as_f32().unwrap().iter().all(|v| v.is_finite()));
    assert_eq!(logits.as_f32().unwrap().len(), expected.len());
    let error = logits
        .as_f32()
        .unwrap()
        .iter()
        .zip(expected)
        .map(|(&a, b)| (f64::from(a) - b.as_f64().unwrap()).abs())
        .fold(0.0, f64::max);
    assert!(error <= 0.001, "floating source error {error}");
    drop(model);
    let source_hashes: BTreeMap<_, _> = source
        .tensors()
        .iter()
        .map(|t| {
            (
                t.name.clone(),
                sha256_hex(source.tensor_data(&t.name).unwrap().as_ref()),
            )
        })
        .collect();
    drop(source);
    let output = root.join(format!("{algorithm}-model.qif"));
    let quality = root.join(format!("{algorithm}-quality.json"));
    let mut command = Command::new(env!("CARGO_BIN_EXE_quantinfer-convert"));
    command
        .arg(algorithm)
        .arg("--input")
        .arg(input)
        .arg("--dataset")
        .arg(&dataset)
        .arg("--validation-dataset")
        .arg(&holdout)
        .arg("--output")
        .arg(&output)
        .arg("--report")
        .arg(&quality)
        .args([
            "--bits",
            "4",
            "--group-size",
            "32",
            "--max-sequence-length",
            "96",
            "--maximum-statistics-bytes",
            "268435456",
            "--maximum-workspace-bytes",
            "536870912",
            "--maximum-kl",
            "0.5",
            "--minimum-top10-overlap",
            "6",
        ]);
    if algorithm == "autoround" {
        command.args(["--iterations", "32", "--threads", "4"]);
    }
    if algorithm == "awq" {
        // Refine the calibration-only scale grid; all original 20 ratios are
        // present in the 40-point grid. Holdout thresholds remain unchanged.
        command.args(["--grid-points", "40", "--refine-group-scales"]);
    }
    let log_path = root.join(format!("{algorithm}-workflow.log"));
    let log = fs::File::create(&log_path).unwrap();
    command
        .stdout(Stdio::from(log.try_clone().unwrap()))
        .stderr(Stdio::from(log));
    let start = Instant::now();
    let status = command.status().unwrap();
    let seconds = start.elapsed().as_secs_f64();
    assert!(
        status.success(),
        "{}",
        fs::read_to_string(&log_path).unwrap()
    );
    let quality: Value = serde_json::from_slice(&fs::read(quality).unwrap()).unwrap();
    assert_eq!(quality["quality_status"], "passed");
    assert_eq!(quality["quantized_projections"], 196);
    assert_eq!(quality["layers"], 28);
    if algorithm == "awq" {
        assert_eq!(quality["grid_points"], 40);
        assert_eq!(quality["refine_group_scales"], true);
        assert_eq!(quality["scale_searches"].as_array().unwrap().len(), 28 * 4);
        for row in quality["scale_searches"].as_array().unwrap() {
            let expected = match row["roles"][0].as_str().unwrap() {
                "QueryProjection" => json!(["OutputProjection"]),
                "GateProjection" => json!(["DownProjection"]),
                "DownProjection" => json!(["GateProjection", "UpProjection"]),
                "OutputProjection" => {
                    json!(["QueryProjection", "KeyProjection", "ValueProjection"])
                }
                _ => json!([]),
            };
            assert_eq!(row["quantized_companion_roles"], expected);
            if row["roles"][0] == "DownProjection" {
                assert_eq!(row["objective"], "quantized_feed_forward");
            }
            if row["roles"][0] == "OutputProjection" {
                assert_eq!(row["objective"], "quantized_grouped_query_attention");
                assert_eq!(row["head_dim"], 128);
                assert_eq!(row["query_heads_per_kv_head"], 2);
            }
        }
        let clipping = quality["clipping_searches"].as_array().unwrap();
        assert_eq!(clipping.len(), 28 * 5);
        for row in clipping {
            let before = row["block_loss_before"].as_f64().unwrap();
            let candidate = row["block_loss_candidate"].as_f64().unwrap();
            assert!(before.is_finite() && candidate.is_finite());
            assert_eq!(row["block_clipping_accepted"], candidate <= before);
            assert_eq!(
                row["clipping_applied"],
                row["projection_clipping_accepted"] == true && candidate <= before
            );
        }
    }
    assert_eq!(quality["eos_token_id"], 151645);
    assert_eq!(
        quality["calibration_prompts"],
        if algorithm == "awq" { 21 } else { 13 }
    );
    assert_eq!(
        quality["calibration_token_rows"],
        preparation[calibration_key]["rows"]
    );
    assert_eq!(quality["holdouts"].as_array().unwrap().len(), 6);
    assert_eq!(quality["artifact_parity"], true);
    assert_eq!(quality["payload_verified"], true);
    assert_eq!(quality["calibration_dataset_sha256"], hash_file(&dataset));
    assert_eq!(quality["validation_dataset_sha256"], hash_file(&holdout));
    for row in quality["holdouts"].as_array().unwrap() {
        assert!(row["kl"].as_f64().unwrap() <= 0.5);
        assert!(row["top10_overlap"].as_u64().unwrap() >= 6);
        for key in ["source_generated", "quantized_generated"] {
            let ids = row[key].as_array().unwrap();
            assert!(!ids.is_empty() && ids.len() <= 8);
            if let Some(position) = ids.iter().position(|id| id == 151645) {
                assert_eq!(
                    position + 1,
                    ids.len(),
                    "generation continued past artifact EOS"
                );
            }
        }
    }
    if algorithm == "autoround" {
        assert_eq!(quality["iterations"], 32);
        for projection in quality["projections"].as_array().unwrap() {
            assert!(projection["improved_outputs"].as_u64().unwrap() > 0);
            assert!(
                projection["best_mse"].as_f64().unwrap()
                    <= projection["initial_mse"].as_f64().unwrap()
            );
        }
    }
    let reader = ModelSource::open(&output)
        .unwrap()
        .open_reader(None)
        .unwrap();
    reader.verify_qif().unwrap();
    let mut hashes = BTreeMap::new();
    for tensor in reader.tensors() {
        let hash = sha256_hex(reader.tensor_data(&tensor.name).unwrap().as_ref());
        if quantinfer_format::is_linear_projection_storage_name(&tensor.name) {
            assert_eq!(tensor.dtype, GgmlType::Q4_0);
            let record = quality["projections"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| r["tensor"] == tensor.name)
                .unwrap();
            assert_eq!(record["payload_sha256"], hash);
        } else if algorithm == "awq"
            && tensor.name.starts_with("blk.")
            && (tensor.name.ends_with(".attn_norm.weight")
                || tensor.name.ends_with(".ffn_norm.weight"))
        {
            let record = quality["normalizations"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| r["tensor"] == tensor.name)
                .unwrap();
            assert_eq!(record["payload_sha256"], hash);
        } else {
            assert_eq!(hash, source_hashes[&tensor.name]);
        }
        hashes.insert(tensor.name.clone(), hash);
    }
    assert_eq!(hashes.len(), source_hashes.len());
    let model = CpuModel::from_gguf(&reader, None, None).unwrap();
    let selected = [&prompts[0], &prompts[2]];
    let single: Vec<_> = selected.iter().map(|p| snapshot(&model, p)).collect();
    drop(model);
    let package = root.join(format!("{algorithm}-package"));
    qif::write_qif_package_with_codec(
        reader.embedded_manifest().unwrap().clone(),
        reader.qif_metadata().unwrap(),
        |n| reader.tensor_bytes(n),
        &package,
        Some(16 * 1024 * 1024),
        qif::Codec::Zstd,
    )
    .unwrap();
    drop(reader);
    let reader = ModelSource::open(&package)
        .unwrap()
        .open_reader(None)
        .unwrap();
    reader.verify_qif().unwrap();
    for tensor in reader.tensors() {
        assert_eq!(
            sha256_hex(reader.tensor_data(&tensor.name).unwrap().as_ref()),
            hashes[&tensor.name]
        );
    }
    let model = CpuModel::from_gguf(&reader, None, None).unwrap();
    let packaged: Vec<_> = selected.iter().map(|p| snapshot(&model, p)).collect();
    assert_eq!(single, packaged);
    drop(model);
    drop(reader);
    for budget in ["--maximum-statistics-bytes", "--maximum-workspace-bytes"] {
        let rejected = root.join(format!("{algorithm}-rejected-{}", &budget[2..]));
        let result = Command::new(env!("CARGO_BIN_EXE_quantinfer-convert"))
            .arg(algorithm)
            .arg("--input")
            .arg(input)
            .arg("--dataset")
            .arg(&dataset)
            .arg("--output")
            .arg(&rejected)
            .args(["--max-sequence-length", "96", budget, "1"])
            .output()
            .unwrap();
        assert!(!result.status.success());
        assert!(!rejected.exists());
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(
            stderr.contains("budget") || stderr.contains("workspace"),
            "{stderr}"
        );
    }
    assert_eq!(hash_file(input), source_hash);
    let report = json!({"algorithm":algorithm,"source_sha256":source_hash,"independent_f32_error":error,
        "seconds":seconds,"preparation":preparation,"quality":quality,"tensor_sha256":hashes,
        "single":single,"package":packaged,"budget_rejections":2,"passed":true});
    fs::write(
        root.join(format!("{algorithm}-whole-model-acceptance.json")),
        serde_json::to_vec_pretty(&report).unwrap(),
    )
    .unwrap();
    println!(
        "qwen3_{algorithm}_acceptance={}",
        json!({"seconds":seconds,"projections":196,"holdouts":report["quality"]["holdouts"],"passed":true})
    );
}

#[cfg(feature = "gptq")]
#[test]
#[ignore = "requires prepared pinned Qwen3-0.6B inputs"]
fn qwen3_gptq_whole_model() {
    whole_model("gptq");
}

#[cfg(feature = "awq")]
#[test]
#[ignore = "requires prepared pinned Qwen3-0.6B inputs"]
fn qwen3_awq_whole_model() {
    whole_model("awq");
}

#[cfg(feature = "autoround")]
#[test]
#[ignore = "requires prepared pinned Qwen3-0.6B inputs"]
fn qwen3_autoround_whole_model() {
    whole_model("autoround");
}
