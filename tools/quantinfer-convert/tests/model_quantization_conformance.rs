#![cfg(any(feature = "gptq", feature = "awq", feature = "autoround"))]

use quantinfer::{
    cpu::{load_gguf_tokenizer, CpuModel, ModelSource},
    runtime::{generate_stream, DecoderModel, GenerationConfig, StreamControl},
    tokenizer::Tokenizer,
};
use quantinfer_format::{qif, sha256_hex, GgmlType};
use serde_json::{json, Value};
use std::{collections::BTreeMap, fs, path::PathBuf, process::Command, time::Instant};

// Pinned SmolLM2 F32 GGUF with token types, tokenizer digest and stop IDs.
const SOURCE_SHA: &str = "d2724edfd86403e99780b86c02c6851ee46ddd40a0bf4522f950a8fc125efe76";
// Independent Hugging Face tokenizers 0.22.1, add_special_tokens=False.
const CALIBRATION_IDS: &str = "db2c4f27164f462a21e5d7282a3161f091668e9fd1b220e00c3546742a05d1be";
const GPTQ_IDS: &str = "e866cf8a0dabc78dfe022b98d5b3beea68647b40118f2afb72f8dbb52474f67a";
const VALIDATION_IDS: &str = "164516bbed633429fa69e9f06c2017fe617807ce8bb731105998a2140d424a7c";
const CALIBRATION: &str = include_str!("../../../tests/fixtures/gptq/calibration.jsonl");
const SUPPLEMENT: &str = include_str!("../../../tests/fixtures/gptq/smollm2-supplement.jsonl");
const VALIDATION: &str = include_str!("../../../tests/fixtures/gptq/validation.jsonl");

#[test]
fn fixed_calibration_prompts_are_distinct_from_validation() {
    let mut seen = std::collections::BTreeSet::new();
    for (data, count) in [(CALIBRATION, 13), (SUPPLEMENT, 24), (VALIDATION, 4)] {
        assert_eq!(data.lines().count(), count);
        for line in data.lines() {
            let prompt: String = serde_json::from_str(line).unwrap();
            assert!(!prompt.trim().is_empty() && seen.insert(prompt));
        }
    }
    assert_eq!(
        sha256_hex(format!("{CALIBRATION}{SUPPLEMENT}").as_bytes()),
        "d95041f7409d155eb98e17492db6082b7a9c0369024eeac1564795d2a3e12284"
    );
}

fn run(model: &CpuModel, tokens: &[usize]) -> Value {
    let mut cache = model.new_cache(64).unwrap();
    let logits = model.forward(tokens, &mut cache).unwrap();
    let raw: Vec<u8> = logits
        .as_f32()
        .unwrap()
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let generated = generate_stream(
        model,
        tokens,
        &mut model.new_cache(64).unwrap(),
        &GenerationConfig {
            max_new_tokens: 8,
            eos_token_id: Some(0),
            ..Default::default()
        },
        &mut |_| Ok(StreamControl::Continue),
    )
    .unwrap();
    // Verify the actual generating cache too, rather than the separate prefill.
    let mut generated_cache = model.new_cache(64).unwrap();
    let repeated = generate_stream(
        model,
        tokens,
        &mut generated_cache,
        &GenerationConfig {
            max_new_tokens: 8,
            eos_token_id: Some(0),
            ..Default::default()
        },
        &mut |_| Ok(StreamControl::Continue),
    )
    .unwrap();
    assert_eq!(generated, repeated);
    let expected = tokens.len() + generated.len() - 1;
    for layer in 0..30 {
        assert_eq!(generated_cache.sequence_length(layer).unwrap(), expected);
    }
    json!({"full_logits_sha256":sha256_hex(&raw),"generated":generated,"kv_length":expected})
}

fn whole_model(algorithm: &str) {
    let env_prefix = format!("QUANTINFER_{}_WORKFLOW", algorithm.to_ascii_uppercase());
    let input =
        PathBuf::from(std::env::var_os(format!("{env_prefix}_SOURCE")).expect("verified source"));
    let report_path =
        PathBuf::from(std::env::var_os(format!("{env_prefix}_REPORT")).expect("report output"));
    let golden: Value =
        serde_json::from_str(include_str!("../../../tests/golden/smollm2-135m-f32.json")).unwrap();
    let tokens: Vec<usize> = golden["prompt_tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let source_hashes = {
        let bytes = fs::read(&input).unwrap();
        assert_eq!(sha256_hex(&bytes), SOURCE_SHA);
        let reader = quantinfer_format::GgufReader::open(bytes).unwrap();
        assert_eq!(
            load_gguf_tokenizer(&reader)
                .unwrap()
                .encode("code.\n\nvalues  42!\n中文")
                .unwrap(),
            [4635, 30, 198, 198, 6347, 256, 36, 34, 17, 198, 28589, 29184]
        );
        let model = CpuModel::from_gguf(&reader, None, None).unwrap();
        let logits = model
            .forward(&tokens, &mut model.new_cache(64).unwrap())
            .unwrap();
        let last = &logits.as_f32().unwrap()[(tokens.len() - 1) * model.vocab_size()..];
        for sample in golden["logits"].as_array().unwrap() {
            assert!(
                (f64::from(last[sample[0].as_u64().unwrap() as usize])
                    - sample[1].as_f64().unwrap())
                .abs()
                    < 0.001
            );
        }
        reader
            .tensors()
            .iter()
            .map(|t| {
                (
                    t.name.clone(),
                    sha256_hex(reader.tensor_bytes(&t.name).unwrap()),
                )
            })
            .collect::<BTreeMap<_, _>>()
    };
    let root = tempfile::tempdir().unwrap();
    let dataset = root.path().join("calibration.jsonl");
    let validation = root.path().join("validation.jsonl");
    // Keep AWQ and AutoRound on their original corpus. The GPTQ profile
    // supplements the same 13 prompts before observing any projections.
    let (calibration, prompts, rows, ids) = if algorithm == "gptq" {
        (format!("{CALIBRATION}{SUPPLEMENT}"), 37, 787, GPTQ_IDS)
    } else {
        (CALIBRATION.to_owned(), 13, 159, CALIBRATION_IDS)
    };
    fs::write(&dataset, &calibration).unwrap();
    fs::write(&validation, VALIDATION).unwrap();
    let output = root.path().join("model.qif");
    let quality = root.path().join("quality.json");
    let start = Instant::now();
    let mut command = Command::new(env!("CARGO_BIN_EXE_quantinfer-convert"));
    command.arg(algorithm);
    if algorithm == "autoround" {
        command.args(["--iterations", "32", "--threads", "4"]);
    }
    let process = command
        .arg("--input")
        .arg(&input)
        .arg("--dataset")
        .arg(&dataset)
        .arg("--validation-dataset")
        .arg(&validation)
        .arg("--output")
        .arg(&output)
        .arg("--report")
        .arg(&quality)
        .args([
            "--max-sequence-length",
            "64",
            "--maximum-kl",
            "0.5",
            "--minimum-top10-overlap",
            "6",
        ])
        .output()
        .unwrap();
    let seconds = start.elapsed().as_secs_f64();
    fs::write(
        report_path.with_extension("workflow.log"),
        [process.stdout.as_slice(), process.stderr.as_slice()].concat(),
    )
    .unwrap();
    // The converter writes per-prompt measurements even when a quality gate
    // rejects publication. Keep them outside the temporary model directory.
    if !process.status.success() && quality.is_file() {
        fs::copy(&quality, report_path.with_extension("rejected.json")).unwrap();
    }
    assert!(
        process.status.success(),
        "{}",
        String::from_utf8_lossy(&process.stderr)
    );
    let quality: Value = serde_json::from_slice(&fs::read(&quality).unwrap()).unwrap();
    assert_eq!(quality["quality_status"], "passed");
    assert_eq!(quality["quantized_projections"], 210);
    assert_eq!(quality["calibration_prompts"], prompts);
    assert_eq!(quality["calibration_token_rows"], rows);
    assert_eq!(quality["calibration_tokens_sha256"], ids);
    assert_eq!(quality["validation_tokens_sha256"], VALIDATION_IDS);
    assert_eq!(
        quality["calibration_dataset_sha256"],
        sha256_hex(calibration.as_bytes())
    );
    assert_eq!(
        quality["validation_dataset_sha256"],
        sha256_hex(VALIDATION.as_bytes())
    );
    assert_eq!(quality["holdouts"].as_array().unwrap().len(), 4);
    for sample in quality["holdouts"].as_array().unwrap() {
        assert!(sample["kl"].as_f64().unwrap() <= 0.5);
        assert!(sample["top10_overlap"].as_u64().unwrap() >= 6);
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
                .find(|v| v["tensor"] == tensor.name)
                .unwrap();
            assert_eq!(record["payload_sha256"], hash);
            if algorithm != "awq" {
                assert_eq!(record["calibration_rows"], rows);
            }
            if algorithm == "autoround" {
                assert!(
                    record["best_mse"].as_f64().unwrap() <= record["initial_mse"].as_f64().unwrap()
                );
            }
        } else if algorithm == "awq" && is_folded_norm(&tensor.name) {
            assert_eq!(tensor.dtype, GgmlType::F32);
            let record = quality["normalizations"]
                .as_array()
                .unwrap()
                .iter()
                .find(|v| v["tensor"] == tensor.name)
                .unwrap();
            assert_eq!(record["payload_sha256"], hash);
        } else {
            assert_eq!(hash, source_hashes[&tensor.name]);
        }
        hashes.insert(tensor.name.clone(), hash);
    }
    assert_eq!(hashes.len(), source_hashes.len());
    if algorithm == "autoround" {
        assert_eq!(quality["iterations"], 32);
        assert!(quality["projections"]
            .as_array()
            .unwrap()
            .iter()
            .all(|row| row["improved_outputs"].as_u64().unwrap() > 0));
    }
    if algorithm == "awq" {
        assert_eq!(quality["normalizations"].as_array().unwrap().len(), 60);
        assert_eq!(quality["scale_searches"].as_array().unwrap().len(), 120);
        let clipping = quality["clipping_searches"].as_array().unwrap();
        assert_eq!(clipping.len(), 150);
        for record in clipping {
            assert_eq!(record["rows"], 159);
            assert!(
                record["group_loss_after"].as_f64().unwrap()
                    <= record["group_loss_before"].as_f64().unwrap()
            );
        }
        assert!(quality["scale_searches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|record| record["ratio"].as_f64().unwrap() > 0.0));
        assert!(quality["normalizations"]
            .as_array()
            .unwrap()
            .iter()
            .any(|record| {
                let name = record["tensor"].as_str().unwrap();
                hashes[name] != source_hashes[name]
            }));
    }
    let model = CpuModel::from_gguf(&reader, None, None).unwrap();
    let single = run(&model, &tokens);
    drop(model);
    let package = root.path().join("package");
    qif::write_qif_package_with_codec(
        reader.embedded_manifest().unwrap().clone(),
        reader.qif_metadata().unwrap(),
        |n| reader.tensor_bytes(n),
        &package,
        Some(16 * 1024 * 1024),
        qif::Codec::Zstd,
    )
    .unwrap();
    let packaged = ModelSource::open(&package)
        .unwrap()
        .open_reader(None)
        .unwrap();
    packaged.verify_qif().unwrap();
    for tensor in packaged.tensors() {
        assert_eq!(
            sha256_hex(packaged.tensor_data(&tensor.name).unwrap().as_ref()),
            hashes[&tensor.name]
        );
    }
    let model = CpuModel::from_gguf(&packaged, None, None).unwrap();
    let actual = run(&model, &tokens);
    assert_eq!(actual, single);
    assert_eq!(
        quantinfer_format::sha256_reader(&mut fs::File::open(&input).unwrap()).unwrap(),
        SOURCE_SHA
    );
    let report = json!({"source_sha256":SOURCE_SHA,"whole_model_seconds":seconds,"quality":quality,"tensor_raw_sha256":hashes,
        "single":single,"package":actual,"package_index_sha256":sha256_hex(&fs::read(package.join("index.qifi")).unwrap()),"passed":true});
    fs::write(&report_path, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    println!(
        "{algorithm}_whole_model_quality={}",
        json!({"seconds":seconds,"holdouts":report["quality"]["holdouts"],"quantized_projections":210,"profiles_equal":true})
    );
}

fn is_folded_norm(name: &str) -> bool {
    name.starts_with("blk.")
        && (name.ends_with(".attn_norm.weight") || name.ends_with(".ffn_norm.weight"))
}

#[cfg(feature = "gptq")]
#[test]
#[ignore = "requires the pinned SmolLM2 F32 GGUF and all 210 GPTQ projections"]
fn whole_model_gptq_meets_quality_and_lossless_publication_gates() {
    whole_model("gptq");
}

#[cfg(feature = "awq")]
#[test]
#[ignore = "requires the pinned SmolLM2 F32 GGUF and all 210 AWQ projections"]
fn whole_model_awq_meets_quality_and_lossless_publication_gates() {
    whole_model("awq");
}

#[cfg(feature = "autoround")]
#[test]
#[ignore = "requires the pinned SmolLM2 F32 GGUF and all 210 AutoRound projections"]
fn whole_model_autoround_meets_quality_and_lossless_publication_gates() {
    whole_model("autoround");
}
