#![cfg(feature = "cpu")]

//! Pinned Qwen3 default publication, official prompting and native runtime parity.
use quantinfer::{
    cpu::{load_chat_template, load_gguf_tokenizer, CpuModel, ModelSource},
    format::{sha256_reader, GgufReader},
    runtime::{select_token, DecoderModel, GenerationConfig},
    tokenizer::{ChatMessage, ChatTemplate, ChatTemplateOptions, Tokenizer},
};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

fn convert(converter: &Path, source: &Path, output: &Path, variant: &str, options: &[&str]) {
    let result = Command::new(converter)
        .arg("--config")
        .arg(source.join("config.json"))
        .arg("--weights")
        .arg(source.join("model.safetensors"))
        .arg("--tokenizer")
        .arg(source.join("tokenizer.json"))
        .arg("--tokenizer-config")
        .arg(source.join("tokenizer_config.json"))
        .args(["--quantize", variant, "--output"])
        .arg(output)
        .args(options)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}

fn inventory(reader: &GgufReader) -> BTreeMap<String, (Vec<usize>, String)> {
    reader
        .tensors()
        .iter()
        .map(|tensor| {
            let data = reader.tensor_data(&tensor.name).unwrap();
            (
                tensor.name.clone(),
                (tensor.shape.clone(), quantinfer::format::sha256_hex(&data)),
            )
        })
        .collect()
}

#[derive(Debug, PartialEq)]
struct Snapshot {
    logits: Vec<Vec<f32>>,
    generated: Vec<usize>,
    kv: Vec<(usize, Vec<f32>, Vec<f32>)>,
}

fn snapshot(reader: &GgufReader, prompt: &[usize], chunk_size: usize, eos: usize) -> Snapshot {
    let model = CpuModel::from_gguf(reader, None, None).unwrap();
    let mut cache = model.new_cache(128).unwrap();
    let mut current = model.prefill_last(prompt, &mut cache, chunk_size).unwrap();
    let mut logits = Vec::new();
    let mut generated = Vec::new();
    for step in 0..4 {
        logits.push(current.as_f32().unwrap().to_vec());
        let next = select_token(&current, &GenerationConfig::default()).unwrap();
        generated.push(next);
        if next == eos || step == 3 {
            break;
        }
        current = model.forward_last(&[next], &mut cache).unwrap();
    }
    let layers = match &model {
        CpuModel::Qwen3(model) => model.layers.len(),
        _ => panic!("expected the pinned Qwen3 architecture"),
    };
    let kv = (0..layers)
        .map(|i| {
            (
                cache.sequence_length(i).unwrap(),
                cache.key_values(i).unwrap().to_vec(),
                cache.value_values(i).unwrap().to_vec(),
            )
        })
        .collect();
    Snapshot {
        logits,
        generated,
        kv,
    }
}

#[test]
#[ignore = "requires pinned Qwen3 source, converter and an independent Transformers reference"]
fn default_qwen3_qif_publication_preserves_all_weights_prompt_logits_generation_and_kv() {
    let source = PathBuf::from(
        env::var_os("QUANTINFER_QWEN3_SOURCE").expect("set verified checkpoint directory"),
    );
    let converter =
        PathBuf::from(env::var_os("QUANTINFER_QWEN3_CONVERTER").expect("set release converter"));
    let official: Value = serde_json::from_slice(
        &fs::read(env::var_os("QUANTINFER_QWEN3_REFERENCE").expect("set independent reference"))
            .unwrap(),
    )
    .unwrap();
    let manifest: Value =
        serde_json::from_str(include_str!("../../../model-zoo/manifests/qwen3-0.6b.json")).unwrap();
    for record in manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .chain(std::iter::once(&manifest["weights"]))
    {
        let path = source.join(record["path"].as_str().unwrap());
        assert_eq!(
            sha256_reader(&mut fs::File::open(path).unwrap()).unwrap(),
            record["sha256"].as_str().unwrap()
        );
    }
    let prompt: Vec<usize> = official["prompt_tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let eos = official["eos_token_id"].as_u64().unwrap() as usize;
    let variants = env::var("QUANTINFER_QWEN3_QIF_VARIANTS")
        .unwrap_or_else(|_| "f32,q8_0,q4_0,q4_k,q5_k,q6_k".into());
    let root = tempfile::tempdir().unwrap();
    let mut reports = Vec::new();
    for variant in variants.split(',') {
        assert!(["f32", "q8_0", "q4_0", "q4_k", "q5_k", "q6_k"].contains(&variant));
        let baseline = root.path().join(format!("{variant}.gguf"));
        convert(
            &converter,
            &source,
            &baseline,
            variant,
            &["--output-format", "gguf"],
        );
        let reader = GgufReader::open_path(&baseline).unwrap();
        let expected_inventory = inventory(&reader);
        let expected = snapshot(&reader, &prompt, prompt.len(), eos);
        if variant == "f32" {
            let official_logits: Vec<f32> =
                serde_json::from_value(official["logits"].clone()).unwrap();
            assert_eq!(official_logits.len(), expected.logits[0].len());
            let max_error = official_logits
                .iter()
                .zip(&expected.logits[0])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(
                max_error <= 0.001,
                "independent reference error {max_error}"
            );
            let tokens: Vec<usize> =
                serde_json::from_value(official["generated_tokens"].clone()).unwrap();
            assert_eq!(expected.generated, tokens);
        }
        drop(reader);
        for profile in ["single", "package"] {
            for codec in ["none", "zstd", "lz4"] {
                let artifact = root.path().join(format!("{variant}-{profile}-{codec}"));
                let mut options = vec!["--qif-profile", profile, "--qif-codec", codec];
                if profile == "package" {
                    options.extend(["--max-shard-bytes", "67108864"]);
                }
                // Exercise the default SafeTensors publisher directly for every combination.
                convert(&converter, &source, &artifact, variant, &options);
                let reader = ModelSource::open(&artifact)
                    .unwrap()
                    .open_reader(None)
                    .unwrap();
                reader.verify_qif().unwrap();
                assert_eq!(inventory(&reader), expected_inventory);
                let template = load_chat_template(&reader)
                    .unwrap()
                    .expect("embedded official template");
                let text = template
                    .render_messages(
                        &[ChatMessage::new(
                            "user",
                            official["prompt"].as_str().unwrap(),
                        )],
                        ChatTemplateOptions::default(),
                    )
                    .unwrap();
                let tokenizer = load_gguf_tokenizer(&reader).unwrap();
                assert_eq!(tokenizer.encode(&text).unwrap(), prompt);
                let actual = snapshot(&reader, &prompt, 7, eos);
                assert_eq!(actual, expected, "{variant}/{profile}/{codec}");
                assert_eq!(reader.cached_tensor_bytes(), 0);
                reports.push(json!({"variant":variant,"profile":profile,"codec":codec,
                    "tensor_count":expected_inventory.len(),"generated":actual.generated,"prefill_chunk_size":7}));
                println!("qwen3_native_qif_ok variant={variant} profile={profile} codec={codec}");
                drop(reader);
                if artifact.is_dir() {
                    fs::remove_dir_all(&artifact).unwrap();
                } else {
                    fs::remove_file(&artifact).unwrap();
                }
            }
        }
        fs::remove_file(baseline).unwrap();
    }
    if let Some(path) = env::var_os("QUANTINFER_QWEN3_QIF_REPORT") {
        fs::write(path, serde_json::to_vec_pretty(&json!({"source_commit":env::var("GITHUB_SHA").ok(),"passed":true,"model_id":manifest["model_id"],"source_revision":manifest["source_revision"],"records":reports})).unwrap()).unwrap();
    }
}
