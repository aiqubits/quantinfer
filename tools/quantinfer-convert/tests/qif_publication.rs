use quantinfer_format::{GgufReader, GgufValue, GgufWriter, PackedTensorReader};
use std::{fs, process::Command};

#[test]
fn safetensors_preserves_tensor_values_and_legacy_gguf_output() {
    let root = tempfile::tempdir().unwrap();
    let config = root.path().join("config.json");
    fs::write(&config, r#"{"model_type":"llama","vocab_size":4,"hidden_size":4,"intermediate_size":8,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"max_position_embeddings":16,"tie_word_embeddings":true}"#).unwrap();
    let weights = root.path().join("weights.safetensors");
    let tokenizer = root.path().join("tokenizer.json");
    fs::write(
        &tokenizer,
        r#"{"model":{"vocab":{"a":0,"b":1,"c":2,"d":3},"merges":[]}}"#,
    )
    .unwrap();
    let tokenizer_config = root.path().join("tokenizer_config.json");
    let chat_config = r#"{"chat_template":"{% for m in messages %}{{ m.content }}{% endfor %}"}"#;
    fs::write(&tokenizer_config, chat_config).unwrap();
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, shape) in [
        ("model.embed_tokens.weight", vec![4, 4]),
        ("model.norm.weight", vec![4]),
        ("model.layers.0.input_layernorm.weight", vec![4]),
        ("model.layers.0.self_attn.q_proj.weight", vec![4, 4]),
        ("model.layers.0.self_attn.k_proj.weight", vec![2, 4]),
        ("model.layers.0.self_attn.v_proj.weight", vec![2, 4]),
        ("model.layers.0.self_attn.o_proj.weight", vec![4, 4]),
        ("model.layers.0.post_attention_layernorm.weight", vec![4]),
        ("model.layers.0.mlp.gate_proj.weight", vec![8, 4]),
        ("model.layers.0.mlp.up_proj.weight", vec![8, 4]),
        ("model.layers.0.mlp.down_proj.weight", vec![4, 8]),
    ] {
        let start = payload.len();
        for index in 0..shape.iter().product::<usize>() {
            payload.extend_from_slice(&((index + 1) as f32 * 0.01).to_le_bytes());
        }
        header.insert(
            name.into(),
            serde_json::json!({"dtype":"F32","shape":shape,"data_offsets":[start,payload.len()]}),
        );
    }
    let header = serde_json::to_vec(&header).unwrap();
    let file = [
        (header.len() as u64).to_le_bytes().as_slice(),
        &header,
        &payload,
    ]
    .concat();
    fs::write(&weights, file).unwrap();
    let command = |output: &std::path::Path| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_quantinfer-convert"));
        command
            .arg("--config")
            .arg(&config)
            .arg("--weights")
            .arg(&weights)
            .arg("--tokenizer")
            .arg(&tokenizer)
            .arg("--tokenizer-config")
            .arg(&tokenizer_config)
            .arg("--output")
            .arg(output);
        command
    };
    let baseline = root.path().join("baseline.gguf");
    let output = command(&baseline)
        .args(["--output-format", "gguf"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let baseline_bytes = fs::read(baseline).unwrap();
    let legacy = root.path().join("legacy.GGUF");
    assert!(command(&legacy).status().unwrap().success());
    assert_eq!(fs::read(legacy).unwrap(), baseline_bytes);

    let legacy_with_manifest = root.path().join("legacy.bin");
    let manifest = root.path().join("manifest.json");
    assert!(command(&legacy_with_manifest)
        .arg("--manifest")
        .arg(&manifest)
        .status()
        .unwrap()
        .success());
    assert_eq!(fs::read(legacy_with_manifest).unwrap(), baseline_bytes);
    assert!(manifest.is_file());

    for (name, options) in [
        ("default.qif", &[][..]),
        ("explicit-qif.gguf", &["--output-format", "qif"][..]),
        ("select-qif.gguf", &["--qif-codec", "lz4"][..]),
    ] {
        let path = root.path().join(name);
        assert!(command(&path).args(options).status().unwrap().success());
        PackedTensorReader::open_path(path)
            .unwrap()
            .verify_qif()
            .unwrap();
    }
    let baseline = GgufReader::open(baseline_bytes).unwrap();
    for profile in ["single", "package"] {
        for codec in ["none", "zstd", "lz4"] {
            let path = root.path().join(format!("{profile}-{codec}"));
            let output = command(&path)
                .args(["--qif-profile", profile, "--qif-codec", codec])
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let reader = PackedTensorReader::open_path(path).unwrap();
            reader.verify_qif().unwrap();
            assert_eq!(
                reader
                    .metadata_value(quantinfer_tokenizer::TOKENIZER_CONFIG_METADATA_KEY)
                    .unwrap(),
                Some(&GgufValue::String(chat_config.into()))
            );
            assert_eq!(
                reader
                    .metadata_value(quantinfer_tokenizer::TOKENIZER_CONFIG_SHA256_KEY)
                    .unwrap(),
                Some(&GgufValue::String(quantinfer_format::sha256_hex(
                    chat_config.as_bytes()
                )))
            );
            assert_eq!(reader.tensors().len(), baseline.tensors().len());
            for tensor in baseline.tensors() {
                assert_eq!(
                    reader.tensor_data(&tensor.name).unwrap().as_ref(),
                    baseline.tensor_bytes(&tensor.name).unwrap()
                );
            }
        }
    }
}

#[test]
fn publishes_both_qif_profiles_all_codecs_without_requantization_or_overwrite() {
    let root = std::env::temp_dir().join(format!("qif-publication-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let input = root.join("input.gguf");
    let mut writer = GgufWriter::new();
    writer.insert_metadata("general.architecture", GgufValue::String("fixture".into()));
    writer
        .add_f32_tensor("weight", vec![2], &[1.0, 2.0])
        .unwrap();
    fs::write(&input, writer.finish().unwrap()).unwrap();
    let original = GgufReader::open(fs::read(&input).unwrap()).unwrap();
    for profile in ["single", "package"] {
        for codec in ["none", "zstd", "lz4"] {
            let output = root.join(format!("{profile}-{codec}"));
            let command = || {
                let mut cmd = Command::new(env!("CARGO_BIN_EXE_quantinfer-convert"));
                cmd.arg("from-gguf")
                    .arg("--input")
                    .arg(&input)
                    .arg("--output")
                    .arg(&output)
                    .args(["--qif-profile", profile, "--qif-codec", codec]);
                if profile == "package" {
                    cmd.args(["--max-shard-bytes", "4096"]);
                }
                cmd
            };
            let result = command().output().unwrap();
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
            let published = PackedTensorReader::open_path(&output).unwrap();
            assert_eq!(published.cached_tensor_bytes(), 0);
            published.verify_qif().unwrap();
            assert_eq!(
                published.tensor_data("weight").unwrap().as_ref(),
                original.tensor_bytes("weight").unwrap()
            );
            assert!(!command().output().unwrap().status.success());
            PackedTensorReader::open_path(&output)
                .unwrap()
                .verify_qif()
                .unwrap();
        }
    }
    for options in [
        vec!["--qif-codec", "unknown"],
        vec!["--qif-profile", "unknown"],
        vec!["--max-shard-bytes", "4096"],
        vec!["--qif-profile", "package", "--max-shard-bytes", "0"],
    ] {
        let output = root.join("invalid");
        assert!(!Command::new(env!("CARGO_BIN_EXE_quantinfer-convert"))
            .arg("from-gguf")
            .arg("--input")
            .arg(&input)
            .arg("--output")
            .arg(&output)
            .args(options)
            .output()
            .unwrap()
            .status
            .success());
        assert!(!output.exists());
    }
    fs::remove_dir_all(root).unwrap();
}
