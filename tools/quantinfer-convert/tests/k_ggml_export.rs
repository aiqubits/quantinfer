//! GGML K export keeps source output rows, including non-square projections.
use quantinfer_format::{GgufReader, GgufValue};
use quantinfer_quant::{
    NativeQ4KProvider, NativeQ5KProvider, NativeQ6KProvider, QuantizationProvider, QuantizedData,
};
use std::{fs, process::Command};

#[test]
fn k_exports_describe_and_preserve_ggml_output_rows() {
    let root = tempfile::tempdir().unwrap();
    let config = root.path().join("config.json");
    fs::write(&config,r#"{"model_type":"qwen3","vocab_size":4,"hidden_size":256,"intermediate_size":512,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"max_position_embeddings":32,"tie_word_embeddings":true}"#).unwrap();
    let tokenizer = root.path().join("tokenizer.json");
    fs::write(
        &tokenizer,
        r#"{"model":{"vocab":{"a":0,"b":1,"c":2,"d":3},"merges":[]}}"#,
    )
    .unwrap();
    let tensors = [
        ("model.embed_tokens.weight", vec![4, 256]),
        ("model.norm.weight", vec![256]),
        ("model.layers.0.input_layernorm.weight", vec![256]),
        ("model.layers.0.self_attn.q_proj.weight", vec![256, 256]),
        ("model.layers.0.self_attn.k_proj.weight", vec![128, 256]),
        ("model.layers.0.self_attn.v_proj.weight", vec![128, 256]),
        ("model.layers.0.self_attn.o_proj.weight", vec![256, 256]),
        ("model.layers.0.self_attn.q_norm.weight", vec![64]),
        ("model.layers.0.self_attn.k_norm.weight", vec![64]),
        ("model.layers.0.post_attention_layernorm.weight", vec![256]),
        ("model.layers.0.mlp.gate_proj.weight", vec![512, 256]),
        ("model.layers.0.mlp.up_proj.weight", vec![512, 256]),
        ("model.layers.0.mlp.down_proj.weight", vec![256, 512]),
    ];
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    let value =
        |seed: usize, i: usize| ((i * 17 + i / 7 + seed * 19) % 97) as f32 * 0.00073 - 0.035;
    for (seed, (name, shape)) in tensors.iter().enumerate() {
        let start = payload.len();
        for i in 0..shape.iter().product::<usize>() {
            payload.extend_from_slice(&value(seed, i).to_le_bytes());
        }
        header.insert(
            (*name).into(),
            serde_json::json!({"dtype":"F32","shape":shape,"data_offsets":[start,payload.len()]}),
        );
    }
    let header = serde_json::to_vec(&header).unwrap();
    let weights = root.path().join("weights.safetensors");
    fs::write(
        &weights,
        [
            (header.len() as u64).to_le_bytes().as_slice(),
            &header,
            &payload,
        ]
        .concat(),
    )
    .unwrap();
    let imatrix = root.path().join("imatrix.json");
    let mut channels = serde_json::Map::new();
    for name in [
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_output",
        "ffn_gate",
        "ffn_up",
        "ffn_down",
    ] {
        let k = if name == "ffn_down" { 512 } else { 256 };
        channels.insert(
            format!("blk.0.{name}.weight"),
            serde_json::json!((0..k)
                .map(|i| if i % 7 == 0 { 10. } else { 1. })
                .collect::<Vec<_>>()),
        );
    }
    fs::write(&imatrix, serde_json::to_vec(&channels).unwrap()).unwrap();
    for (dtype, file_type, provider, calibrate) in [
        (
            "q4_k",
            14,
            &NativeQ4KProvider as &dyn QuantizationProvider,
            false,
        ),
        ("q5_k", 16, &NativeQ5KProvider, false),
        ("q4_k", 14, &NativeQ4KProvider, true),
        ("q5_k", 16, &NativeQ5KProvider, true),
        ("q6_k", 18, &NativeQ6KProvider, false),
    ] {
        let output = root.path().join(format!("{dtype}-{calibrate}.gguf"));
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_quantinfer-convert"));
        if calibrate {
            cmd.arg("--imatrix").arg(&imatrix);
        }
        let result = cmd
            .arg("--config")
            .arg(&config)
            .arg("--weights")
            .arg(&weights)
            .arg("--tokenizer")
            .arg(&tokenizer)
            .arg("--output")
            .arg(&output)
            .args([
                "--output-format",
                "gguf",
                "--gguf-layout",
                "ggml",
                "--tokenizer-pre",
                "qwen2",
                "--quantize",
                dtype,
            ])
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let reader = GgufReader::open(fs::read(output).unwrap()).unwrap();
        assert_eq!(
            reader.metadata_value("general.file_type").unwrap(),
            Some(&GgufValue::U32(file_type))
        );
        assert!(reader.uses_ggml_output_rows().unwrap());
        assert_eq!(
            reader
                .metadata_value("quantinfer.quantization.imatrix_sha256")
                .unwrap()
                .is_some(),
            calibrate
        );
        for (name, seed, k, n) in [
            ("blk.0.ffn_gate.weight", 10, 256, 512),
            ("blk.0.ffn_down.weight", 12, 512, 256),
        ] {
            let data = match dtype {
                "q4_k" => QuantizedData::Q4_K(reader.tensor_q4_k(name).unwrap()),
                "q5_k" => QuantizedData::Q5_K(reader.tensor_q5_k(name).unwrap()),
                _ => QuantizedData::Q6_K(reader.tensor_q6_k(name).unwrap()),
            };
            assert_eq!(data.shape().dims(), [k, n]);
            if calibrate {
                let weights = (0..k)
                    .map(|i| if i % 7 == 0 { 10. } else { 1. })
                    .collect::<Vec<_>>();
                let encoder =
                    quantinfer_quant::ImatrixKProvider::new(provider.scheme(), &weights).unwrap();
                let tensor = quantinfer_core::Tensor::from_f32(
                    vec![k, n],
                    (0..k * n).map(|i| value(seed, i)).collect(),
                )
                .unwrap();
                assert_eq!(data, encoder.quantize(&tensor).unwrap());
                assert_ne!(data, provider.quantize(&tensor).unwrap());
            }
            let decoded = provider.dequantize(&data).unwrap();
            // HF rows are [output,input]; GGML keeps those payload rows even
            // though its descriptor dimension vector is [input,output].
            for (i, &actual) in decoded.as_f32().unwrap().iter().enumerate() {
                assert!(
                    (actual - value(seed, i)).abs() < 0.01,
                    "{dtype} {name} at {i}"
                );
            }
        }
    }
}
