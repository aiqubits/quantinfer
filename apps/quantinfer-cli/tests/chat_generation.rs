use quantinfer_core::DType;
use quantinfer_format::{sha256_hex, GgufValue, GgufWriter};
use quantinfer_tokenizer::{TOKENIZER_CONFIG_METADATA_KEY, TOKENIZER_CONFIG_SHA256_KEY};
use std::{fs, process::Command};

fn fixture(path: &std::path::Path, with_template: bool) {
    fixture_with_attention(path, with_template, 16, 2, 4, false);
}

fn fixture_with_attention(
    path: &std::path::Path,
    with_template: bool,
    context: u32,
    heads: u32,
    dim: u32,
    bf16: bool,
) {
    write_fixture(
        path,
        with_template,
        context,
        heads,
        dim,
        if bf16 { DType::BF16 } else { DType::F32 },
        None,
    );
}

fn write_fixture(
    path: &std::path::Path,
    with_template: bool,
    context: u32,
    heads: u32,
    dim: u32,
    dtype: DType,
    ggml_hidden: Option<usize>,
) {
    let hidden = ggml_hidden.unwrap_or(if dtype == DType::BF16 { 64 } else { 8 });
    let ffn = 2 * hidden;
    let mut writer = GgufWriter::new();
    writer.insert_metadata("general.architecture", GgufValue::String("qwen3".into()));
    for (key, value) in [
        ("vocab_size", 4),
        ("context_length", context),
        ("embedding_length", hidden as u32),
        ("feed_forward_length", ffn as u32),
        ("block_count", 1),
        ("attention.head_count", heads),
        ("attention.head_count_kv", heads / 2),
        ("attention.head_dim", dim),
    ] {
        writer.insert_metadata(format!("qwen3.{key}"), GgufValue::U32(value));
    }
    let embedding = if ggml_hidden.is_some() {
        writer.insert_metadata("qwen3.attention.key_length", GgufValue::U32(dim));
        vec![hidden, 4]
    } else {
        writer.insert_metadata("qwen3.tie_word_embeddings", GgufValue::Bool(true));
        vec![4, hidden]
    };
    writer.insert_metadata(
        "tokenizer.ggml.tokens",
        GgufValue::Array(
            ["a", "b", "c", "d"]
                .into_iter()
                .map(|s| GgufValue::String(s.into()))
                .collect(),
        ),
    );
    if with_template {
        let config = r#"{"chat_template":"b{{ messages[0].content }}{% if tools %}d{% endif %}"}"#;
        writer.insert_metadata(
            TOKENIZER_CONFIG_METADATA_KEY,
            GgufValue::String(config.into()),
        );
        writer.insert_metadata(
            TOKENIZER_CONFIG_SHA256_KEY,
            GgufValue::String(sha256_hex(config.as_bytes())),
        );
    }
    let query_width = (heads * dim) as usize;
    for (name, shape) in [
        ("token_embd.weight", embedding),
        ("output_norm.weight", vec![hidden]),
        ("blk.0.attn_norm.weight", vec![hidden]),
        ("blk.0.attn_q_norm.weight", vec![dim as usize]),
        ("blk.0.attn_k_norm.weight", vec![dim as usize]),
        ("blk.0.ffn_norm.weight", vec![hidden]),
        ("blk.0.attn_q.weight", vec![hidden, query_width]),
        ("blk.0.attn_k.weight", vec![hidden, query_width / 2]),
        ("blk.0.attn_v.weight", vec![hidden, query_width / 2]),
        ("blk.0.attn_output.weight", vec![query_width, hidden]),
        ("blk.0.ffn_gate.weight", vec![hidden, ffn]),
        ("blk.0.ffn_up.weight", vec![hidden, ffn]),
        ("blk.0.ffn_down.weight", vec![ffn, hidden]),
    ] {
        let count: usize = shape.iter().product();
        let values: Vec<f32> = (0..count)
            .map(|i| {
                if shape.len() == 1 {
                    1.0
                } else {
                    (i % 17) as f32 * 0.01 - 0.08
                }
            })
            .collect();
        let projection = name.starts_with("blk.") && shape.len() == 2;
        if matches!(dtype, DType::Q4_0 | DType::Q4_K | DType::Q5_K | DType::Q6_K) && projection {
            let tensor = quantinfer_core::Tensor::from_f32(shape, values).unwrap();
            match dtype {
                DType::Q4_0 => writer
                    .add_q4_0_tensor(name, &quantinfer::quant::quantize_q4_0(&tensor).unwrap()),
                DType::Q4_K => writer
                    .add_q4_k_tensor(name, &quantinfer::quant::quantize_q4_k(&tensor).unwrap()),
                DType::Q5_K => writer
                    .add_q5_k_tensor(name, &quantinfer::quant::quantize_q5_k(&tensor).unwrap()),
                DType::Q6_K => writer
                    .add_q6_k_tensor(name, &quantinfer::quant::quantize_q6_k(&tensor).unwrap()),
                _ => unreachable!(),
            }
        } else if dtype == DType::BF16 && projection {
            writer.add_bf16_tensor(name, shape, &values).unwrap();
        } else {
            writer.add_f32_tensor(name, shape, &values).unwrap();
        }
    }
    fs::write(path, writer.finish().unwrap()).unwrap();
}

#[cfg(all(target_arch = "x86_64", feature = "cpu-simd"))]
#[test]
fn native_bf16_cli_checks_hardware_and_counts_only_full_prefill() {
    let root = tempfile::tempdir().unwrap();
    let model = root.path().join("projections.gguf");
    fixture_with_attention(&model, false, 64, 4, 32, true);
    let supported = std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512bf16");
    for (i, (chunk, args)) in [
        ("12", vec![]),
        ("12", vec!["--bf16-prefill"]),
        ("7", vec!["--bf16-prefill"]),
        ("12", vec!["--bf16-prefill", "--fused-prefill"]),
        ("12", vec!["--fused-prefill"]),
    ]
    .into_iter()
    .enumerate()
    {
        if i == 4
            && !std::arch::is_x86_feature_detected!("avx512f")
            && !(std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma"))
        {
            continue;
        }
        let report = root.path().join(format!("report-{i}.json"));
        let output = Command::new(env!("CARGO_BIN_EXE_quantinfer-cli"))
            .args(["generate", "--input"])
            .arg(&model)
            .args([
                "--backend",
                "cpu",
                "--prefill-chunk-size",
                chunk,
                "--threads",
                "2",
                "--max-new-tokens",
                "1",
                "--tokens",
            ])
            .arg(["1"; 26].join(","))
            .args(args)
            .arg("--profile-report")
            .arg(&report)
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&output.stderr);
        if matches!(i, 2 | 3) || (i == 1 && !supported) {
            assert!(!output.status.success() && !report.exists());
            assert!(
                err.contains(if i == 1 {
                    "BF16 prefill requires cpu-simd"
                } else {
                    "--bf16-prefill requires CPU"
                }),
                "{err}"
            );
            continue;
        }
        assert!(output.status.success(), "{err}");
        let profile: serde_json::Value =
            serde_json::from_slice(&fs::read(report).unwrap()).unwrap();
        let cpu = &profile["metrics"]["cpu_execution"];
        // 12 + 12 + 2 prompt tokens, seven projections per chunk. Neither
        // the two-row tail nor the following decode is a BF16 dot tile.
        assert_eq!(
            cpu.get("prefill_bf16_dot_calls").and_then(|x| x.as_u64()),
            (i == 1).then_some(14)
        );
        assert_eq!(
            cpu.get("prefill_fused_float_calls")
                .and_then(|x| x.as_u64()),
            (i == 4).then_some(14)
        );
    }
}

#[cfg(all(target_arch = "x86_64", feature = "cpu-simd"))]
#[test]
fn compact_online_profile_requires_both_projection_and_attention_hits() {
    if !std::arch::is_x86_feature_detected!("avx2")
        || !(std::arch::is_x86_feature_detected!("avx512f")
            || std::arch::is_x86_feature_detected!("fma"))
    {
        return;
    }
    let root = tempfile::tempdir().unwrap();
    let model = root.path().join("compact.gguf");
    fixture_with_attention(&model, false, 64, 16, 128, true);
    for (option, counter) in [
        ("--fused-prefill", "prefill_fused_float_calls"),
        ("--bf16-prefill", "prefill_bf16_dot_calls"),
    ] {
        let report = root.path().join(format!("{counter}.json"));
        let output = Command::new(env!("CARGO_BIN_EXE_quantinfer-cli"))
            .args(["generate", "--input"])
            .arg(&model)
            .args(["--backend", "cpu", option, "--online-attention", "--tokens"])
            .arg(["1"; 26].join(","))
            .args([
                "--max-new-tokens",
                "1",
                "--prefill-chunk-size",
                "12",
                "--profile-report",
            ])
            .arg(&report)
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&output.stderr);
        if option == "--bf16-prefill"
            && !(std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512bf16"))
        {
            assert!(!output.status.success() && !report.exists());
            assert!(err.contains("BF16 prefill requires cpu-simd"), "{err}");
            continue;
        }
        assert!(output.status.success(), "{err}");
        let profile: serde_json::Value =
            serde_json::from_slice(&fs::read(&report).unwrap()).unwrap();
        let cpu = &profile["metrics"]["cpu_execution"];
        assert_eq!(cpu[counter], 14);
        assert_eq!(cpu["gqa_online"]["query_rows"], 16);
        assert_eq!(cpu["gqa_decode"]["calls"], 1);
    }
}

#[test]
fn explicit_cpu_isa_validates_availability_and_profiles_the_selected_backend() {
    let root = tempfile::tempdir().unwrap();
    let model = root.path().join("isa.gguf");
    fixture(&model, false);
    for (isa, reason) in [("bad", "expects"), ("neon", "unavailable")] {
        if isa == "neon" && cfg!(target_arch = "aarch64") {
            continue;
        }
        let out = run(
            &model,
            &["--backend", "cpu", "--cpu-isa", isa, "--tokens", "1"],
        );
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && err.contains("--cpu-isa") && err.contains(reason),
            "{err}"
        );
    }
    let report = root.path().join("scalar.json");
    let out = run(
        &model,
        &[
            "--backend",
            "cpu",
            "--threads",
            "1",
            "--cpu-isa",
            "scalar",
            "--tokens",
            "1",
            "--profile-report",
            report.to_str().unwrap(),
        ],
    );
    assert_eq!(tokens(&out, "generated_tokens=").len(), 1);
    let profile: serde_json::Value = serde_json::from_slice(&fs::read(report).unwrap()).unwrap();
    let cpu = &profile["metrics"]["cpu_execution"];
    assert_eq!(cpu["requested_isa"], "Scalar");
    assert_eq!(cpu["effective_isa"], "Scalar");
    assert_eq!(cpu["requested_threads"], 1);
}

#[cfg(all(target_arch = "x86_64", feature = "cpu-simd"))]
#[test]
fn avx2_cpu_isa_applies_before_online_attention_selection() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    let root = tempfile::tempdir().unwrap();
    let model = root.path().join("avx2.gguf");
    let report = root.path().join("profile.json");
    fixture_with_attention(&model, false, 64, 16, 128, false);
    let out = Command::new(env!("CARGO_BIN_EXE_quantinfer-cli"))
        .args(["generate", "--input"])
        .arg(&model)
        .args([
            "--backend",
            "cpu",
            "--cpu-isa",
            "avx2",
            "--online-attention",
            "--tokens",
        ])
        .arg(["1"; 26].join(","))
        .args(["--max-new-tokens", "1", "--profile-report"])
        .arg(&report)
        .output()
        .unwrap();
    assert_eq!(tokens(&out, "generated_tokens=").len(), 1);
    let profile: serde_json::Value = serde_json::from_slice(&fs::read(report).unwrap()).unwrap();
    let cpu = &profile["metrics"]["cpu_execution"];
    assert_eq!(cpu["requested_isa"], "Avx2");
    assert_eq!(cpu["effective_isa"], "Avx2");
    assert_eq!(
        cpu["gqa_online"],
        serde_json::json!({"kernel":"gqa_online_4x2","isa":"Avx2","query_rows":24})
    );
    assert_eq!(cpu["gqa_decode"]["isa"], "Avx2");
}

#[cfg(all(target_arch = "x86_64", feature = "cpu-simd"))]
#[test]
fn gqa_profile_counts_actual_tiles_and_separates_decode() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    let root = tempfile::tempdir().unwrap();
    let model = root.path().join("attention.gguf");
    fixture_with_attention(&model, false, 400, 16, 128, false);
    // Each process does one decode step as well. It must not change the count.
    // A short F32 tail borrows its output suffix. Compact storage always
    // uses separate score tiles and can therefore process all eight rows.
    for (dtype, count, tiled) in [
        ("f32", 26, 24),
        ("f32", 31, 28),
        ("f32", 32, 32),
        ("f32", 127, 124),
        ("f16", 26, 24),
        ("q8_0", 26, 24),
        ("f32", 256, 256),
        ("f32", 264, 260),
        ("f32", 288, 288),
        ("f32", 289, 288),
        ("f32", 376, 376),
        ("f32", 384, 384),
        ("f16", 264, 264),
        ("f16", 288, 288),
        ("f16", 289, 288),
        ("q8_0", 264, 264),
        ("q8_0", 288, 288),
        ("q8_0", 289, 288),
    ] {
        let report = root.path().join(format!("profile-{dtype}-{count}.json"));
        let output = Command::new(env!("CARGO_BIN_EXE_quantinfer-cli"))
            .args(["generate", "--input"])
            .arg(&model)
            .args([
                "--backend",
                "cpu",
                "--kv-cache-dtype",
                dtype,
                "--prefill-chunk-size",
                "128",
                "--max-new-tokens",
                "1",
                "--trace-cpu-operators",
                "--tokens",
            ])
            .arg(vec!["1"; count].join(","))
            .arg("--profile-report")
            .arg(&report)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            stderr.contains("experimental Q8_0 KV changes logits"),
            dtype == "q8_0"
        );
        assert_eq!(tokens(&output, "generated_tokens=").len(), 1);
        let profile: serde_json::Value =
            serde_json::from_slice(&fs::read(&report).unwrap()).unwrap();
        let cpu = &profile["metrics"]["cpu_execution"];
        assert_eq!(
            cpu["gqa_decode"],
            serde_json::json!({"kernel":"gqa_1x2","isa":cpu["effective_isa"],"query_rows":1,"calls":1})
        );
        let times = &cpu["operator_timings"];
        assert_eq!(times["decode"]["gqa"]["calls"], 1);
        assert_eq!(times["prefill"]["q_proj"]["calls"], count.div_ceil(128));
        assert_eq!(times["decode"]["lm_head"]["calls"], 1);
        assert!(times["decode"]["gate_proj"]["elapsed_ns"].is_number());
        let m = &profile["metrics"];
        assert_eq!(m["kv_cache_dtype"], dtype);
        let token_bytes = match dtype {
            "q8_0" => 2 * 32 * 36,
            "f16" => 2 * 1024 * 2,
            _ => 2 * 1024 * 4,
        };
        assert_eq!(m["kv_cache_bytes"], (count + 1) * token_bytes);
        assert_eq!(m["workspace_allocated_bytes"], 0);
        let wide = if cpu["effective_isa"] == "Avx512" {
            // Aligned 32- and 120-row continuations use the wide tile.
            // An extra row makes the 33-row suffix narrow again.
            match count {
                26 if dtype != "f32" => 0,
                26 | 31 => 24,
                32 => 32,
                127 => 120,
                256 | 264 | 289 => 256,
                288 | 376 | 384 => count,
                _ => unreachable!(),
            }
        } else {
            0
        };
        if wide == 0 {
            assert!(cpu.get("gqa_prefill_wide").is_none());
        } else {
            assert_eq!(
                cpu["gqa_prefill_wide"],
                serde_json::json!({
                    "kernel":"gqa_8x2","isa":"Avx512","query_rows":wide
                })
            );
        }
        let rows = tiled - wide;
        if rows == 0 {
            assert!(cpu.get("gqa_prefill").is_none());
        } else {
            assert_eq!(
                cpu["gqa_prefill"],
                serde_json::json!({
                    "kernel": "gqa_4x2", "isa": "Avx2", "query_rows": rows
                })
            );
        }
    }
}

#[test]
fn calibration_accepts_exact_tokens_and_rejects_invalid_or_ambiguous_rows() {
    let root = tempfile::tempdir().unwrap();
    let model = root.path().join("model.gguf");
    fixture(&model, true);
    let dataset = root.path().join("dataset.jsonl");
    let invoke = |output: &std::path::Path| {
        Command::new(env!("CARGO_BIN_EXE_quantinfer-cli"))
            .arg("collect-imatrix")
            .arg("--input")
            .arg(&model)
            .arg("--dataset")
            .arg(&dataset)
            .arg("--output")
            .arg(output)
            .args(["--max-sequence-length", "16"])
            .output()
            .unwrap()
    };
    fs::write(&dataset, "{\"text\":\"ab\"}\n").unwrap();
    let text = root.path().join("text.json");
    let result = invoke(&text);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    fs::write(&dataset, "{\"tokens\":[0,1]}\n").unwrap();
    let token = root.path().join("tokens.json");
    let result = invoke(&token);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(fs::read(text).unwrap(), fs::read(token).unwrap());
    for row in [
        r#"{"tokens":[4]}"#,
        r#"{"tokens":[-1]}"#,
        r#"{"tokens":[0.5]}"#,
        r#"{"tokens":[]}"#,
        r#"{"tokens":[0],"text":"a"}"#,
    ] {
        // A valid first row cannot cause a partial imatrix to be published.
        fs::write(&dataset, format!("{{\"tokens\":[0]}}\n{row}\n")).unwrap();
        let rejected = root.path().join("rejected.json");
        let result = invoke(&rejected);
        assert!(!result.status.success(), "accepted {row}");
        assert!(!rejected.exists());
    }
}

fn run(path: &std::path::Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_quantinfer-cli"))
        .arg("generate")
        .arg("--input")
        .arg(path)
        .args([
            "--max-new-tokens",
            "1",
            "--max-sequence-length",
            "8",
            "--prefill-chunk-size",
            "1",
        ])
        .args(args)
        .output()
        .unwrap()
}

fn tokens(output: &std::process::Output, key: &str) -> Vec<usize> {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str(
        text.lines()
            .find_map(|line| line.strip_prefix(key))
            .unwrap(),
    )
    .unwrap()
}

#[test]
fn phase_resource_trace_is_opt_in_and_preserves_generation_identity() {
    let root = tempfile::tempdir().unwrap();
    let model = root.path().join("model.gguf");
    fixture(&model, true);
    let plain = root.path().join("plain.json");
    let traced = root.path().join("traced.json");
    let baseline = run(
        &model,
        &[
            "--tokens",
            "1,2",
            "--profile-report",
            plain.to_str().unwrap(),
        ],
    );
    let observed = run(
        &model,
        &[
            "--tokens",
            "1,2",
            "--profile-report",
            traced.to_str().unwrap(),
            "--trace-phase-resources",
        ],
    );
    assert_eq!(
        tokens(&baseline, "generated_tokens="),
        tokens(&observed, "generated_tokens=")
    );
    let a: serde_json::Value = serde_json::from_slice(&fs::read(plain).unwrap()).unwrap();
    let b: serde_json::Value = serde_json::from_slice(&fs::read(&traced).unwrap()).unwrap();
    assert!(a.get("diagnostics").is_none());
    for key in [
        "artifact_sha256",
        "artifact_digest_scope",
        "cli_sha256",
        "cache_state",
    ] {
        assert_eq!(a[key], b[key]);
    }
    assert_eq!(
        a["metrics"].as_object().unwrap().keys().collect::<Vec<_>>(),
        b["metrics"].as_object().unwrap().keys().collect::<Vec<_>>()
    );
    assert_eq!(a["metrics"]["cpu_execution"], b["metrics"]["cpu_execution"]);
    let resource = &b["diagnostics"]["phase_resources"];
    let phases = resource["phases"].as_array().unwrap();
    assert_eq!(
        phases
            .iter()
            .map(|p| p["phase"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["model_read", "model_setup", "prefill", "decode_loop"]
    );
    if cfg!(target_os = "linux") {
        assert!(
            resource["clock_ticks_per_second"]["value"]
                .as_u64()
                .unwrap()
                > 0
        );
        for phase in phases {
            assert_eq!(phase["delta"]["status"], "observed");
            assert!(phase["delta"]["cpu_seconds"].as_f64().unwrap() >= 0.0);
        }
    }
    let before = fs::read(&traced).unwrap();
    assert!(!run(
        &model,
        &[
            "--tokens",
            "1",
            "--profile-report",
            traced.to_str().unwrap(),
            "--trace-phase-resources"
        ]
    )
    .status
    .success());
    assert_eq!(fs::read(traced).unwrap(), before);
    let invalid = run(&model, &["--tokens", "1", "--trace-phase-resources"]);
    assert!(!invalid.status.success());
    assert!(String::from_utf8_lossy(&invalid.stderr)
        .contains("requires --backend cpu and --profile-report"));
}

#[test]
fn f16_kv_reports_physical_capacity_and_its_separate_decode_workspace() {
    let root = tempfile::tempdir().unwrap();
    let model = root.path().join("model.gguf");
    fixture(&model, true);
    let mut reports = Vec::new();
    for dtype in ["f32", "f16"] {
        let path = root.path().join(format!("{dtype}.json"));
        let result = run(
            &model,
            &[
                "--tokens",
                "1,2",
                "--kv-cache-dtype",
                dtype,
                "--profile-report",
                path.to_str().unwrap(),
            ],
        );
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        assert_eq!(report["metrics"]["kv_cache_dtype"], dtype);
        reports.push(report);
    }
    for field in [
        "kv_cache_capacity_bytes",
        "kv_cache_bytes",
        "kv_cache_allocated_bytes",
    ] {
        assert_eq!(
            reports[1]["metrics"][field].as_u64().unwrap() * 2,
            reports[0]["metrics"][field].as_u64().unwrap()
        );
    }
    assert!(
        reports[1]["metrics"]["workspace_allocated_bytes"]
            .as_u64()
            .unwrap()
            >= reports[0]["metrics"]["workspace_allocated_bytes"]
                .as_u64()
                .unwrap()
                + 2 * 2 * 4 * 4
    );
    let misaligned = run(&model, &["--tokens", "1", "--kv-cache-dtype", "q8_0"]);
    assert!(!misaligned.status.success());
    assert!(String::from_utf8_lossy(&misaligned.stderr).contains("head dimension divisible by 32"));
    let invalid = run(&model, &["--tokens", "1", "--kv-cache-dtype", "q8"]);
    assert!(!invalid.status.success());
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("must be f32, f16 or q8_0"));
}

#[test]
fn cli_uses_model_bound_templates_for_prompt_and_structured_messages() {
    let root = tempfile::tempdir().unwrap();
    let model = root.path().join("model.gguf");
    fixture(&model, true);
    let messages = root.path().join("messages.json");
    let tools = root.path().join("tools.json");
    fs::write(&messages, r#"[{"role":"user","content":"c"}]"#).unwrap();
    fs::write(
        &tools,
        r#"[{"type":"function","function":{"name":"test"}}]"#,
    )
    .unwrap();
    let expected = run(&model, &["--tokens", "1,2"]);
    let report = root.path().join("profile.json");
    let profiled = run(
        &model,
        &[
            "--tokens",
            "1,2",
            "--threads",
            "4",
            "--profile-report",
            report.to_str().unwrap(),
        ],
    );
    assert_eq!(
        tokens(&profiled, "generated_tokens="),
        tokens(&expected, "generated_tokens=")
    );
    let report: serde_json::Value = serde_json::from_slice(&fs::read(report).unwrap()).unwrap();
    let execution = &report["metrics"]["cpu_execution"];
    assert_eq!(execution["requested_threads"], 4);
    assert!(execution["effective_threads"]
        .as_u64()
        .is_some_and(|n| (1..=4).contains(&n)));
    assert_eq!(execution["matmul_dispatch"].as_array().unwrap().len(), 2);
    assert_eq!(report["metrics"]["shared_lm_head_bytes"], 128);
    assert!(execution["matmul_dispatch"]
        .as_array()
        .unwrap()
        .iter()
        .any(|d| d["layout"] == "output_rows" && d["kernel"] == "f32_output_dot"));
    for args in [
        vec!["--tokens", "1", "--threads", "0"],
        vec![
            "--tokens",
            "1",
            "--threads",
            "2",
            "--inference-profile",
            "x",
        ],
    ] {
        assert!(!run(&model, &args).status.success());
    }
    for actual in [
        run(&model, &["--prompt", "c", "--chat"]),
        run(&model, &["--messages", messages.to_str().unwrap()]),
    ] {
        assert_eq!(tokens(&actual, "prompt_tokens="), [1, 2]);
        assert_eq!(
            tokens(&actual, "generated_tokens="),
            tokens(&expected, "generated_tokens=")
        );
    }
    let actual = run(
        &model,
        &[
            "--messages",
            messages.to_str().unwrap(),
            "--tools",
            tools.to_str().unwrap(),
        ],
    );
    assert_eq!(tokens(&actual, "prompt_tokens="), [1, 2, 3]);
    let without = root.path().join("without.gguf");
    fixture(&without, false);
    assert!(!run(&without, &["--messages", messages.to_str().unwrap()])
        .status
        .success());
    assert!(!run(
        &model,
        &["--prompt", "c", "--tools", tools.to_str().unwrap()]
    )
    .status
    .success());
    assert!(!run(
        &model,
        &["--messages", messages.to_str().unwrap(), "--tokens", "1"]
    )
    .status
    .success());
}

#[cfg(all(target_arch = "x86_64", feature = "cpu-simd"))]
#[test]
fn x86_f32_ggml_profile_counts_panel_prefill_and_decode_on_both_worker_counts() {
    if !std::arch::is_x86_feature_detected!("avx2") || !std::arch::is_x86_feature_detected!("fma") {
        return;
    }
    for (isa, kernel) in [("avx2", "f32_panel_6x16"), ("avx512", "f32_panel_13x32")] {
        if isa == "avx512" && !std::arch::is_x86_feature_detected!("avx512f") {
            continue;
        }
        let root = tempfile::tempdir().unwrap();
        let model = root.path().join("stripe.gguf");
        write_fixture(&model, false, 64, 16, 128, DType::F32, Some(1024));
        for fused in [false, true] {
            let mut expected = None;
            for workers in ["1", "2"] {
                let report = root.path().join(format!("fma-{fused}-{workers}.json"));
                let mut cmd = Command::new(env!("CARGO_BIN_EXE_quantinfer-cli"));
                cmd.args(["generate", "--input"]).arg(&model).args([
                    "--backend",
                    "cpu",
                    "--cpu-isa",
                    isa,
                    "--threads",
                    workers,
                ]);
                if fused {
                    cmd.args(["--fused-prefill", "--online-attention"]);
                } else {
                    cmd.args(["--prefill-chunk-size", "16"]);
                }
                let output = cmd
                    .arg("--tokens")
                    .arg(["1"; 26].join(","))
                    .args(["--max-new-tokens", "2", "--profile-report"])
                    .arg(&report)
                    .output()
                    .unwrap();
                assert!(
                    output.status.success(),
                    "{}",
                    String::from_utf8_lossy(&output.stderr)
                );
                let generated = tokens(&output, "generated_tokens=");
                assert_eq!(generated.len(), 2);
                assert_eq!(
                    expected.get_or_insert_with(|| generated.clone()),
                    &generated
                );
                let profile: serde_json::Value =
                    serde_json::from_slice(&fs::read(&report).unwrap()).unwrap();
                let cpu = &profile["metrics"]["cpu_execution"];
                if fused {
                    assert_eq!(cpu["prefill_float_tile_calls"], 7);
                    assert_eq!(cpu["prefill_fused_float_calls"], 7);
                    assert!(cpu.get("prefill_row_gemv_calls").is_none());
                } else {
                    // Two full K/V pairs, then Q, O and the three MLP projections.
                    assert_eq!(cpu["prefill_float_tile_calls"], 4);
                    assert_eq!(cpu["prefill_row_gemv_calls"], 5);
                    assert!(cpu.get("prefill_fused_float_calls").is_none());
                }
                assert!(cpu["matmul_dispatch"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|e| e["kernel"] == kernel && e["layout"] == "output_panels_16"));
                assert_eq!(cpu["decode_row_gemv_calls"], 14);
                for (key, count) in [
                    ("prefill_f32_panel_calls", if fused { 7 } else { 9 }),
                    ("decode_f32_panel_calls", 14),
                ] {
                    assert_eq!(cpu[key], count);
                }
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", feature = "cpu-simd"))]
#[test]
fn x86_q6_ggml_profile_counts_selected_rows_including_the_last_chunk() {
    if !std::arch::is_x86_feature_detected!("avx2") || !std::arch::is_x86_feature_detected!("fma") {
        return;
    }
    let root = tempfile::tempdir().unwrap();
    let model = root.path().join("q6.gguf");
    write_fixture(&model, false, 160, 4, 128, DType::Q6_K, Some(256));
    let mut expected = None;
    // A full 129-row request exceeds a single worker's pairing limit.
    // Two workers split it into 65 and 64 eligible rows. With a 128-row
    // chunk the last token always uses the single-row kernel instead.
    for (isa, workers, chunk, paired) in [
        ("scalar", "1", "128", 0),
        ("avx2", "1", "128", 0),
        ("avx2", "2", "128", 0),
        ("avx512", "1", "128", 128),
        ("avx512", "2", "128", 128),
        ("avx512", "1", "129", 0),
        ("avx512", "2", "129", 129),
    ] {
        if isa == "avx512" && !std::arch::is_x86_feature_detected!("avx512f") {
            continue;
        }
        let expected_kernel = if isa == "avx512" {
            "q6_k_panel_tokens_16"
        } else {
            "q6_k_panel_6x16"
        };
        let report = root.path().join(format!("{isa}-{workers}-{chunk}.json"));
        let output = Command::new(env!("CARGO_BIN_EXE_quantinfer-cli"))
            .args(["generate", "--input"])
            .arg(&model)
            .args([
                "--backend",
                "cpu",
                "--cpu-isa",
                isa,
                "--threads",
                workers,
                "--prefill-chunk-size",
                chunk,
                "--tokens",
            ])
            .arg(["1"; 129].join(","))
            .args(["--max-new-tokens", "2", "--profile-report"])
            .arg(&report)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let generated = tokens(&output, "generated_tokens=");
        assert_eq!(generated.len(), 2);
        assert_eq!(
            expected.get_or_insert_with(|| generated.clone()),
            &generated
        );
        let profile: serde_json::Value =
            serde_json::from_slice(&fs::read(&report).unwrap()).unwrap();
        let cpu = &profile["metrics"]["cpu_execution"];
        assert_eq!(
            cpu["matmul_dispatch"]
                .as_array()
                .unwrap()
                .iter()
                .any(|e| e["kernel"] == expected_kernel && e["layout"] == "output_panels_16"),
            isa != "scalar"
        );
        if paired > 0 {
            // An intermediate chunk writes only K and V in this one-layer model.
            assert_eq!(
                cpu["paired_k_rows_prefill"],
                paired * if chunk == "128" { 2 } else { 3 }
            );
        } else {
            assert!(cpu.get("paired_k_rows_prefill").is_none());
        }
        assert!(cpu.get("paired_k_rows_decode").is_none());
        let dual = isa != "scalar" && cpu["effective_threads"] == 2;
        if dual {
            // Only the last chunk needs gate/up. A one-token tail also groups QKV.
            assert_eq!(
                cpu["prefill_k_panel_row_groups"],
                if chunk == "128" { 2 } else { 1 }
            );
        } else {
            assert!(cpu.get("prefill_k_panel_row_groups").is_none());
        }
        if dual {
            assert_eq!(cpu["decode_k_panel_row_groups"], 4);
        } else {
            assert!(cpu.get("decode_k_panel_row_groups").is_none());
        }
        let rows = if chunk == "128" {
            128 * 2 + 7
        } else {
            129 * 3 + 4
        };
        for (phase, count) in [("prefill", rows), ("decode", 2 * 7)] {
            let key = format!("q6_panel_rows_{phase}");
            if isa != "scalar" {
                assert_eq!(cpu[&key], count);
            } else {
                assert!(cpu.get(&key).is_none());
            }
            assert!(cpu.get(format!("ordered_k_tile_rows_{phase}")).is_none());
        }
    }
}

#[cfg(all(target_arch = "x86_64", feature = "cpu-simd"))]
#[test]
fn avx2_affine_profile_records_only_completed_column_tiles() {
    if !std::arch::is_x86_feature_detected!("avx2")
        || !std::arch::is_x86_feature_detected!("fma")
        || !std::arch::is_x86_feature_detected!("f16c")
    {
        return;
    }
    let root = tempfile::tempdir().unwrap();
    for (dtype, key) in [
        (DType::Q4_K, "q4_k_panel_rows_prefill"),
        (DType::Q5_K, "q5_panel_rows_prefill"),
    ] {
        let model = root.path().join(format!("{dtype:?}.gguf"));
        write_fixture(&model, false, 160, 4, 128, dtype, Some(256));
        for (rows, q4, q5) in [(15, 8, 8), (26, 26, 26), (32, 32, 0), (33, 33, 17)] {
            let report = root.path().join(format!("{dtype:?}-{rows}.json"));
            let output = Command::new(env!("CARGO_BIN_EXE_quantinfer-cli"))
                .args(["generate", "--input"])
                .arg(&model)
                .args([
                    "--backend",
                    "cpu",
                    "--cpu-isa",
                    "avx2",
                    "--threads",
                    "2",
                    "--tokens",
                ])
                .arg(vec!["1"; rows].join(","))
                .args(["--max-new-tokens", "2", "--profile-report"])
                .arg(&report)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let profile: serde_json::Value =
                serde_json::from_slice(&fs::read(&report).unwrap()).unwrap();
            let cpu = &profile["metrics"]["cpu_execution"];
            assert_eq!(cpu[key], rows * 3 + 4);
            assert_eq!(cpu["prefill_k_panel_row_groups"], 1);
            assert_eq!(cpu["decode_k_panel_row_groups"], 4);
            let hit = if dtype == DType::Q4_K { q4 } else { q5 };
            assert_eq!(
                cpu["avx2_affine_rows_prefill"].as_u64().unwrap_or_default(),
                hit * 3
            );
            assert!(cpu.get("avx2_affine_rows_decode").is_none());
            assert!(cpu.get("paired_k_rows_prefill").is_none());
        }
    }
}

#[cfg(all(target_arch = "x86_64", feature = "cpu-simd"))]
fn check_ragged_queries(model: &quantinfer::cpu::CpuModel, prompt: &[usize], dtype: DType) {
    // Different absolute positions and chunk lengths, including
    // a simultaneous decode. Compare with all-query forwards.
    use quantinfer::cpu::CpuScalar;
    use quantinfer::runtime::{DecodeBatchItem, DecoderModel, KvCache, KvStorage};
    fn equal_bits(x: &[f32], y: &[f32]) {
        assert_eq!(x.len(), y.len());
        for (index, (a, b)) in x.iter().zip(y).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "element {index}");
        }
    }
    // Keep a one-row decode and a full dense prompt in the same batch
    // as a request starting inside a shared, partially filled page.
    for (compact, paged) in [(false, false), (false, true), (true, false)] {
        if compact && dtype != DType::Q4_0 {
            continue;
        }
        let mut caches: Vec<_> = [2, 5, 0]
            .into_iter()
            .enumerate()
            .map(|(i, prefix)| {
                let mut cache = model.new_cache(32).unwrap();
                if compact && i == 1 {
                    cache.set_storage(KvStorage::F16).unwrap();
                } else if paged && i == 1 {
                    cache.set_page_tokens(4).unwrap();
                }
                if prefix > 0 {
                    model.forward(&prompt[..prefix], &mut cache).unwrap();
                }
                cache
            })
            .collect();
        let mut controls = caches.clone();
        let chunks = [&prompt[..1], &prompt[2..11], prompt];
        let mut batch: Vec<_> = chunks
            .iter()
            .zip(&mut caches)
            .map(|(tokens, cache)| DecodeBatchItem { tokens, cache })
            .collect();
        let before = CpuScalar::gqa_decode_rows();
        let before_paged = CpuScalar::gqa_paged_rows();
        let selected = model.forward_batch(&mut batch);
        assert_eq!(selected.len(), chunks.len());
        assert_eq!(
            CpuScalar::gqa_decode_rows() - before,
            if compact { 1 } else { 3 - u64::from(paged) }
        );
        assert_eq!(CpuScalar::gqa_paged_rows() - before_paged, u64::from(paged));
        for (i, result) in selected.into_iter().enumerate() {
            let reference = model.forward(chunks[i], &mut controls[i]).unwrap();
            equal_bits(
                result.unwrap().as_f32().unwrap(),
                &reference.as_f32().unwrap()[(chunks[i].len() - 1) * 4..],
            );
            for step in 0..=1 {
                if step == 1 {
                    let x = model.forward_last(&[3], &mut caches[i]).unwrap();
                    let y = model.forward_last(&[3], &mut controls[i]).unwrap();
                    equal_bits(x.as_f32().unwrap(), y.as_f32().unwrap());
                }
                for get in [KvCache::keys, KvCache::values] {
                    let x = get(&caches[i], 0).unwrap();
                    let y = get(&controls[i], 0).unwrap();
                    equal_bits(x.as_f32().unwrap(), y.as_f32().unwrap());
                }
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", feature = "cpu-simd"))]
#[test]
fn strict_panel_last_rows_match_full_forward_across_prompt_chunks() {
    use quantinfer::cpu::{CpuIsa, CpuModel, CpuRuntimeConfig, CpuScalar, ModelSource};
    use quantinfer::kernel::KernelBackend;
    use quantinfer::runtime::DecoderModel;
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("panels.gguf");
    let prompt = [0, 1, 2, 3, 1, 2, 1, 0, 3, 1, 0, 3, 2, 3, 1, 0, 2, 1, 3];
    for dtype in [
        DType::Q4_0,
        DType::Q4_K,
        DType::Q5_K,
        DType::Q6_K,
        DType::F32,
    ] {
        write_fixture(&path, false, 64, 16, 128, dtype, Some(1024));
        let file = ModelSource::open(&path).unwrap();
        let reader = file.open_reader(None).unwrap();
        for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
            for threads in [1, 2] {
                let cpu = CpuScalar::with_config(CpuRuntimeConfig {
                    isa,
                    threads,
                    workspace_reuse: true,
                });
                if isa.effective() != isa || !cpu.supports_kv_only_prefill(dtype) {
                    continue;
                }
                let model = CpuModel::with_backend(cpu, &reader, None).unwrap();
                let mut full = model.new_cache(32).unwrap();
                let split =
                    threads == 2 && matches!(dtype, DType::Q4_K | DType::Q5_K | DType::Q6_K);
                let splits = CpuScalar::k_column_splits;
                let start = splits();
                let reference = model.forward(&prompt, &mut full).unwrap();
                assert_eq!(splits() - start, if split { 7 } else { 0 });
                let expected = &reference.as_f32().unwrap()[(prompt.len() - 1) * 4..];
                assert!(expected.iter().any(|x| *x != 0.0));
                let paired = dtype == DType::Q4_K && isa == CpuIsa::Avx2;
                let quad = matches!(dtype, DType::Q4_K | DType::Q5_K) && isa == CpuIsa::Avx512;
                let before_quad = CpuScalar::quad_affine_gemv_calls();
                let before = CpuScalar::paired_q4_k_gemv_calls();
                let a = model.forward_last(&[2], &mut full).unwrap();
                assert_eq!(
                    CpuScalar::paired_q4_k_gemv_calls() - before,
                    if paired { 7 } else { 0 }
                );
                assert_eq!(
                    CpuScalar::quad_affine_gemv_calls() - before_quad,
                    if quad { 7 } else { 0 }
                );
                assert_eq!(splits() - start, if split { 7 } else { 0 });
                // Only K and V process every token. The 16+3 case keeps row partitioning.
                for (chunk, split_calls) in [(9, 4), (11, 4), (16, 0), (19, 2)] {
                    let start = splits();
                    let before_quad = CpuScalar::quad_affine_gemv_calls();
                    let before = CpuScalar::paired_q4_k_gemv_calls();
                    let mut last = model.new_cache(32).unwrap();
                    let before_queries = CpuScalar::gqa_decode_rows();
                    let logits = model.prefill_last(&prompt, &mut last, chunk).unwrap();
                    assert_eq!(
                        CpuScalar::gqa_decode_rows() - before_queries,
                        1,
                        "{dtype:?} {isa:?} {threads} {chunk}"
                    );
                    let calls = if prompt.len() % chunk == 1 { 7 } else { 5 };
                    assert_eq!(
                        CpuScalar::paired_q4_k_gemv_calls() - before,
                        if paired { calls } else { 0 }
                    );
                    assert_eq!(
                        CpuScalar::quad_affine_gemv_calls() - before_quad,
                        if quad { calls } else { 0 }
                    );
                    assert!(
                        expected
                            .iter()
                            .zip(logits.as_f32().unwrap())
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{dtype:?} {isa:?} {threads} {chunk}"
                    );
                    assert_eq!(splits() - start, if split { split_calls } else { 0 });
                    let b = model.forward_last(&[2], &mut last).unwrap();
                    assert_eq!(splits() - start, if split { split_calls } else { 0 });
                    assert_eq!(a, b);
                    assert_eq!(full.key_values(0).unwrap(), last.key_values(0).unwrap());
                    assert_eq!(full.value_values(0).unwrap(), last.value_values(0).unwrap());
                }
                check_ragged_queries(&model, &prompt, dtype);
                if dtype == DType::Q4_0 {
                    use quantinfer::runtime::KvStorage;
                    for storage in [KvStorage::F16, KvStorage::Q8_0, KvStorage::F32] {
                        let mut cache = model.new_cache(32).unwrap();
                        if storage == KvStorage::F32 {
                            cache.set_page_tokens(4).unwrap();
                        } else {
                            cache.set_storage(storage).unwrap();
                        }
                        let mut full = cache.clone();
                        let reference = model.forward(&prompt, &mut full).unwrap();
                        let before = (CpuScalar::gqa_decode_rows(), CpuScalar::gqa_paged_rows());
                        let last = model.forward_last(&prompt, &mut cache).unwrap();
                        assert_eq!(CpuScalar::gqa_decode_rows(), before.0);
                        if storage == KvStorage::F32 {
                            assert_eq!(CpuScalar::gqa_paged_rows() - before.1, 1);
                        }
                        assert_eq!(
                            last.as_f32().unwrap(),
                            &reference.as_f32().unwrap()[(prompt.len() - 1) * 4..]
                        );
                        assert_eq!(cache.keys(0).unwrap(), full.keys(0).unwrap());
                        assert_eq!(cache.values(0).unwrap(), full.values(0).unwrap());
                    }
                }
            }
        }
    }
}
