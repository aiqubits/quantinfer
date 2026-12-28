#![cfg(feature = "tmac")]
//! A real GGUF loader and forward pass through the optional native provider.
use quantinfer::tmac::TmacBackend;
use quantinfer_core::{Q4_0Block, QuantizedTensor4};
use quantinfer_format::{GgufReader, GgufValue, GgufWriter};
use quantinfer_runtime::{KvCache, LinearWeight, Qwen3Model};

fn fixture(native: bool) -> Vec<u8> {
    let mut w = GgufWriter::new();
    w.insert_metadata("general.architecture", GgufValue::String("qwen3".into()));
    for (key, value) in [
        ("vocab_size", 128),
        ("context_length", 64),
        ("embedding_length", 64),
        ("feed_forward_length", 128),
        ("block_count", 1),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("attention.key_length", 32),
    ] {
        w.insert_metadata(format!("qwen3.{key}"), GgufValue::U32(value));
    }
    let data: Vec<_> = (0..64 * 128)
        .map(|i| ((i % 57) as f32 - 23.) / 64.)
        .collect();
    if native {
        w.insert_metadata("qwen3.tie_word_embeddings", GgufValue::Bool(false));
    }
    w.add_f32_tensor(
        "token_embd.weight",
        if native { vec![128, 64] } else { vec![64, 128] },
        &data,
    )
    .unwrap();
    w.add_f32_tensor("output.weight", vec![64, 128], &data)
        .unwrap();
    for (name, n) in [
        ("output_norm", 64),
        ("blk.0.attn_norm", 64),
        ("blk.0.ffn_norm", 64),
        ("blk.0.attn_q_norm", 32),
        ("blk.0.attn_k_norm", 32),
    ] {
        w.add_f32_tensor(format!("{name}.weight"), vec![n], &vec![1.; n])
            .unwrap();
    }
    for (name, k, n) in [
        ("attn_q", 64, 64),
        ("attn_k", 64, 32),
        ("attn_v", 64, 32),
        ("attn_output", 64, 64),
        ("ffn_gate", 64, 128),
        ("ffn_up", 64, 128),
        ("ffn_down", 128, 64),
    ] {
        let weight = QuantizedTensor4::from_blocks(
            vec![k, n],
            (0..k * n / 32)
                .map(|i| Q4_0Block {
                    values: std::array::from_fn(|j| ((i * 17 + j * 7 + j / 4) % 16) as u8),
                    scale: ((i % 15) as f32 - 7.) / 512.,
                })
                .collect(),
        )
        .unwrap();
        w.add_q4_0_tensor(format!("blk.0.{name}.weight"), &weight);
    }
    w.finish().unwrap()
}

#[test]
fn repeated_prefill_and_decode_match_per_call_preparation() {
    let reader = GgufReader::open(fixture(false)).unwrap();
    assert!(reader.uses_ggml_output_rows().unwrap());
    let mut model = Qwen3Model::from_gguf(TmacBackend::open().unwrap(), &reader).unwrap();
    drop(reader);
    let run = |model: &Qwen3Model<_>| {
        let mut cache = KvCache::new(1, 64, 1, 32).unwrap();
        let prompt = model.forward(&[2, 11, 8, 4, 3], &mut cache).unwrap();
        let next = model.forward(&[17], &mut cache).unwrap();
        (prompt, next)
    };
    let expected = run(&model);
    assert_eq!(expected, run(&model));
    let layer = &mut model.layers[0];
    let mut bytes = 0;
    for projection in [
        &mut layer.q_proj,
        &mut layer.k_proj,
        &mut layer.v_proj,
        &mut layer.o_proj,
        &mut layer.gate_proj,
        &mut layer.up_proj,
        &mut layer.down_proj,
    ] {
        let LinearWeight::Lut4OutputRows(prepared) = projection else {
            panic!("expected prepared projection")
        };
        bytes += prepared.packed_bytes();
        *projection = LinearWeight::Q4_0OutputRows(prepared.output_rows().unwrap());
    }
    assert_eq!(bytes, (2 * 64 * 64 + 2 * 64 * 32 + 3 * 64 * 128) / 32 * 20);
    assert_eq!(expected, run(&model));
}

#[test]
fn tmac_profile_counts_partial_prefill_and_every_profiled_kv_write() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model.gguf");
    let profile = dir.path().join("profile.json");
    std::fs::write(&model, fixture(false)).unwrap();
    let result = std::process::Command::new(env!("CARGO_BIN_EXE_quantinfer-cli"))
        .args(["generate", "--backend", "t-mac", "--input"])
        .arg(&model)
        .args([
            "--tokens",
            "2,11,8,4,3",
            "--temperature",
            "0",
            "--prefill-chunk-size",
            "3",
            "--max-new-tokens",
            "4",
            "--ignore-eos",
            "--profile-report",
        ])
        .arg(&profile)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(profile).unwrap()).unwrap();
    assert!(report["metrics"]["cpu_execution"].is_null());
    let lut = &report["metrics"]["tmac_execution"];
    for (phase, calls, tokens) in [("prefill", 14, 5u64), ("decode", 28, 4)] {
        assert_eq!(lut[phase]["projections"], calls);
        assert_eq!(lut[phase]["rows"], tokens * 7);
        let outputs = &lut[phase]["output_elements"];
        let expected = tokens * (64 + 32 + 32 + 64 + 128 + 128 + 64);
        let key = match quantinfer::tmac::NativeLut4Kernel::new().prepared_width() {
            16 => "avx512x16",
            8 => "avx2x8",
            _ if quantinfer::tmac::NativeLut4Kernel::new().isa()
                == quantinfer::tmac::LutIsa::Neon =>
            {
                "neon"
            }
            _ => "scalar",
        };
        assert_eq!(outputs[key], expected);
        assert_eq!(
            outputs
                .as_object()
                .unwrap()
                .values()
                .map(|x| x.as_u64().unwrap())
                .sum::<u64>(),
            expected
        );
    }
}

#[test]
fn native_axis_uses_packed_cpu_without_claiming_lookup_projections() {
    let reader = GgufReader::open(fixture(true)).unwrap();
    assert!(!reader
        .matrix_uses_output_rows("blk.0.attn_q.weight")
        .unwrap());
    let model = Qwen3Model::from_gguf(TmacBackend::open().unwrap(), &reader).unwrap();
    assert!(matches!(
        model.layers[0].q_proj,
        LinearWeight::PackedQ4_0(_)
    ));
    let cpu = Qwen3Model::from_gguf(quantinfer::cpu::CpuScalar::new(), &reader).unwrap();
    let mut a = KvCache::new(1, 64, 1, 32).unwrap();
    let mut b = KvCache::new(1, 64, 1, 32).unwrap();
    for ids in [&[2, 11, 8, 4, 3][..], &[17][..]] {
        let before = quantinfer::tmac::Lut4Counts::current();
        let got = model.forward(ids, &mut a).unwrap();
        let delta = quantinfer::tmac::Lut4Counts::current().since(before);
        assert_eq!(
            delta,
            quantinfer::tmac::Lut4Counts {
                native_q4_cpu: 7,
                ..Default::default()
            }
        );
        assert_eq!(got, cpu.forward(ids, &mut b).unwrap());
    }
}
