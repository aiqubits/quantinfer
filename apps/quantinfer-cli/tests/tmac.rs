#![cfg(feature = "tmac")]
//! A real GGUF loader and forward pass through the optional native provider.
use quantinfer::tmac::TmacBackend;
use quantinfer_core::{Q4_0Block, QuantizedTensor4};
use quantinfer_format::{GgufReader, GgufValue, GgufWriter};
use quantinfer_runtime::{KvCache, LinearWeight, Qwen3Model};

fn fixture() -> GgufReader {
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
    for name in ["token_embd.weight", "output.weight"] {
        w.add_f32_tensor(name, vec![64, 128], &data).unwrap();
    }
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
    GgufReader::open(w.finish().unwrap()).unwrap()
}

#[test]
fn repeated_prefill_and_decode_match_per_call_preparation() {
    let reader = fixture();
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
