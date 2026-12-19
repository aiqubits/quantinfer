#![cfg(feature = "cpu")]

use quantinfer::{
    cpu::load_chat_template,
    format::{sha256_hex, GgufReader, GgufValue, GgufWriter},
};
use quantinfer_tokenizer::{
    ChatMessage, ChatTemplate, ChatTemplateOptions, TOKENIZER_CONFIG_METADATA_KEY,
    TOKENIZER_CONFIG_SHA256_KEY,
};

fn reader(entries: &[(&str, GgufValue)]) -> GgufReader {
    let mut writer = GgufWriter::new();
    for (key, value) in entries {
        writer.insert_metadata(*key, value.clone());
    }
    GgufReader::open(writer.finish().unwrap()).unwrap()
}

#[test]
fn model_bound_configuration_is_digest_checked_and_renders_structured_messages() {
    let config = r#"{"eos_token":"END","chat_template":"{% for m in messages %}{{ m.role }}:{{ m.content }};{% endfor %}{{ eos_token }}"}"#;
    let metadata = [
        (
            TOKENIZER_CONFIG_METADATA_KEY,
            GgufValue::String(config.into()),
        ),
        (
            TOKENIZER_CONFIG_SHA256_KEY,
            GgufValue::String(sha256_hex(config.as_bytes())),
        ),
    ];
    let template = load_chat_template(&reader(&metadata)).unwrap().unwrap();
    assert_eq!(
        template
            .render_messages(
                &[
                    ChatMessage::new("system", "be precise"),
                    ChatMessage::new("user", "你好"),
                ],
                ChatTemplateOptions::default()
            )
            .unwrap(),
        "system:be precise;user:你好;END"
    );
    for bad in [
        vec![metadata[0].clone()],
        vec![metadata[1].clone()],
        vec![
            metadata[0].clone(),
            (
                TOKENIZER_CONFIG_SHA256_KEY,
                GgufValue::String("0".repeat(64)),
            ),
        ],
        vec![
            (TOKENIZER_CONFIG_METADATA_KEY, GgufValue::Bool(true)),
            metadata[1].clone(),
        ],
    ] {
        assert!(load_chat_template(&reader(&bad)).is_err());
    }
}

#[test]
fn compatible_template_uses_artifact_special_tokens_and_rejects_bad_metadata() {
    assert!(load_chat_template(&reader(&[])).unwrap().is_none());
    let metadata = [
        (
            "tokenizer.chat_template",
            GgufValue::String("{{ bos_token }}{{ messages[0].content }}{{ eos_token }}".into()),
        ),
        (
            "tokenizer.ggml.tokens",
            GgufValue::Array(vec![
                GgufValue::String("B".into()),
                GgufValue::String("E".into()),
            ]),
        ),
        ("tokenizer.ggml.bos_token_id", GgufValue::U32(0)),
        ("tokenizer.ggml.eos_token_id", GgufValue::U32(1)),
    ];
    let template = load_chat_template(&reader(&metadata)).unwrap().unwrap();
    assert_eq!(
        template
            .render_messages(
                &[ChatMessage::new("user", "hi")],
                ChatTemplateOptions::default()
            )
            .unwrap(),
        "BhiE"
    );
    assert!(
        load_chat_template(&reader(&[("tokenizer.chat_template", GgufValue::U32(1))])).is_err()
    );
    let mut bad = metadata.to_vec();
    bad[3].1 = GgufValue::U32(2);
    assert!(load_chat_template(&reader(&bad)).is_err());
}
