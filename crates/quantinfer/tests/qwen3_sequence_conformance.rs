#![cfg(feature = "cpu")]

//! Independent multi-prompt F32 logits, cached decode and causal chunk parity.
use quantinfer::{
    cpu::{load_chat_template, load_gguf_tokenizer, CpuModel, ModelSource},
    format::{sha256_hex, sha256_reader, GgufValue},
    runtime::{select_token, DecoderModel, GenerationConfig},
    tokenizer::{ChatTemplateOptions, ThinkingMode, Tokenizer, TOKENIZER_CONFIG_SHA256_KEY},
};
use serde_json::{json, Value};
use std::{env, fs, path::PathBuf};

type State = (Vec<f32>, Vec<(usize, String, String)>, f32);

fn evaluate(model: &CpuModel, case: &Value, chunk: usize) -> State {
    let prompt: Vec<usize> = serde_json::from_value(case["prompt_tokens"].clone()).unwrap();
    let steps = case["steps"].as_array().unwrap();
    let mut cache = model.new_cache(prompt.len() + steps.len()).unwrap();
    let mut logits = model.prefill_last(&prompt, &mut cache, chunk).unwrap();
    let mut all = Vec::new();
    let mut maximum = 0.0_f32;
    for (index, step) in steps.iter().enumerate() {
        if index > 0 {
            let input: Vec<usize> = serde_json::from_value(step["input_tokens"].clone()).unwrap();
            logits = model.forward_last(&input, &mut cache).unwrap();
        }
        let expected: Vec<f32> = serde_json::from_value(step["logits"].clone()).unwrap();
        let actual = logits.as_f32().unwrap();
        assert_eq!(actual.len(), expected.len());
        for (&a, b) in actual.iter().zip(expected) {
            assert!(a.is_finite() && b.is_finite());
            maximum = maximum.max((a - b).abs());
        }
        assert!(
            maximum <= 0.001,
            "{} chunk={chunk} step={index}: max error {maximum}",
            case["name"]
        );
        assert_eq!(
            select_token(&logits, &GenerationConfig::default()).unwrap() as u64,
            step["next_token"].as_u64().unwrap(),
            "{} step {index}",
            case["name"]
        );
        all.extend_from_slice(actual);
    }
    let layers = match model {
        CpuModel::Qwen3(m) => m.layers.len(),
        _ => panic!("expected Qwen3"),
    };
    let hash = |values: &[f32]| {
        sha256_hex(
            &values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
    };
    let state = (0..layers)
        .map(|i| {
            (
                cache.sequence_length(i).unwrap(),
                hash(cache.key_values(i).unwrap()),
                hash(cache.value_values(i).unwrap()),
            )
        })
        .collect();
    (all, state, maximum)
}

#[test]
#[ignore = "requires pinned Qwen3 F32 QIF and independent multi-prompt Transformers reference"]
fn qwen3_sequence_logits_and_chunked_kv_match_independent_reference() {
    let path = PathBuf::from(env::var_os("QUANTINFER_QWEN3_SEQUENCE_MODEL").expect("set F32 QIF"));
    let reference: Value = serde_json::from_slice(
        &fs::read(
            env::var_os("QUANTINFER_QWEN3_SEQUENCE_REFERENCE").expect("set sequence reference"),
        )
        .unwrap(),
    )
    .unwrap();
    let manifest: Value =
        serde_json::from_str(include_str!("../../../model-zoo/manifests/qwen3-0.6b.json")).unwrap();
    assert_eq!(reference["source_revision"], manifest["source_revision"]);
    assert_eq!(reference["reference"]["transformers"], "4.57.6");
    assert_eq!(reference["reference"]["dtype"], "float32");
    assert_eq!(reference["reference"]["attention"], "eager");
    assert_eq!(reference["reference"]["use_cache"], true);
    let reader = ModelSource::open(&path).unwrap().open_reader(None).unwrap();
    reader.verify_qif().unwrap();
    assert_eq!(
        reader.metadata_value(TOKENIZER_CONFIG_SHA256_KEY).unwrap(),
        Some(&GgufValue::String(
            reference["tokenizer_config_sha256"]
                .as_str()
                .unwrap()
                .into()
        ))
    );
    assert!(reader
        .tensors()
        .iter()
        .all(|t| t.dtype == quantinfer::format::GgmlType::F32));
    let tokenizer = load_gguf_tokenizer(&reader).unwrap();
    let template = load_chat_template(&reader).unwrap().unwrap();
    let model = CpuModel::from_gguf(&reader, None, None).unwrap();
    let cases = reference["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 4);
    let mut reports = Vec::new();
    for case in cases {
        let prompt: Vec<usize> = serde_json::from_value(case["prompt_tokens"].clone()).unwrap();
        let rendered = if let Some(messages) = case["messages"].as_array() {
            template
                .render_structured(
                    messages,
                    &[],
                    ChatTemplateOptions {
                        thinking: if case["enable_thinking"] == true {
                            ThinkingMode::Enabled
                        } else {
                            ThinkingMode::Disabled
                        },
                        ..ChatTemplateOptions::default()
                    },
                )
                .unwrap()
        } else {
            case["text"].as_str().unwrap().into()
        };
        let encoded = tokenizer.encode(&rendered).unwrap();
        assert_eq!(&encoded[..prompt.len()], prompt);
        if case["messages"].is_array() {
            assert_eq!(encoded, prompt);
        }
        let full = evaluate(&model, case, prompt.len());
        let chunks = if prompt.len() > 128 {
            vec![32]
        } else {
            vec![1, 7]
        };
        for chunk in chunks {
            let actual = evaluate(&model, case, chunk);
            assert_eq!(actual.0, full.0, "{}: chunk logits", case["name"]);
            assert_eq!(actual.1, full.1, "{}: chunk KV", case["name"]);
        }
        reports.push(json!({"case":case["name"],"prompt_tokens":prompt.len(),"positions":case["steps"].as_array().unwrap().len(),"max_logit_error":full.2,"kv":full.1}));
        println!(
            "qwen3_sequence_ok case={} prompt_tokens={} max_logit_error={}",
            case["name"],
            prompt.len(),
            full.2
        );
    }
    if let Some(path_out) = env::var_os("QUANTINFER_QWEN3_SEQUENCE_REPORT") {
        let digest = sha256_reader(&mut fs::File::open(path).unwrap()).unwrap();
        fs::write(path_out, serde_json::to_vec_pretty(&json!({"source_commit":env::var("GITHUB_SHA").ok(),"passed":true,"source_revision":reference["source_revision"],"artifact_sha256":digest,"cases":reports})).unwrap()).unwrap();
    }
}
