#![cfg(feature = "cpu-simd")]
//! Opt-in, full-logit parity with a pinned public adapter. The portable
//! reference uses the same factors plus a zero ninth channel.
use quantinfer::{
    cpu::{resolve_backend, CpuModel, CpuScalar, ModelSource},
    format::{sha256_hex, sha256_reader},
    runtime::DecoderModel,
};
use serde_json::{json, Value};
use std::{
    env, fs,
    path::{Path, PathBuf},
};

const CONFIG: &str = "adapter_config.json";
const WEIGHTS: &str = "adapter_model.safetensors";

fn portable_copy(source: &Path, destination: &Path) {
    let config = fs::read(source.join(CONFIG)).unwrap();
    let weights = fs::read(source.join(WEIGHTS)).unwrap();
    assert_eq!(
        sha256_hex(&config),
        "c6fbcc477ee5e7e37ffa10129d7bebfc0e7f16b37152f61915b9e3ed8af3ee61"
    );
    assert_eq!(
        sha256_hex(&weights),
        "05246882d23ac9824d92c773ebe7776a2e466c9f28d2cddf9c201f440004123a"
    );
    let mut config: Value = serde_json::from_slice(&config).unwrap();
    assert_eq!(config["r"], 8);
    assert_eq!(config["lora_alpha"], 32);
    // Preserve alpha/rank=4 exactly. Rank nine takes the general path.
    config["r"] = json!(9);
    config["lora_alpha"] = json!(36);
    fs::write(
        destination.join(CONFIG),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
    let length = u64::from_le_bytes(weights[..8].try_into().unwrap()) as usize;
    let mut header: Value = serde_json::from_slice(&weights[8..8 + length]).unwrap();
    let body = &weights[8 + length..];
    let mut data = Vec::new();
    let mut count = 0;
    for (name, entry) in header.as_object_mut().unwrap() {
        if name == "__metadata__" {
            continue;
        }
        count += 1;
        assert_eq!(entry["dtype"], "F32");
        let [start, end]: [usize; 2] =
            serde_json::from_value(entry["data_offsets"].clone()).unwrap();
        let bytes = &body[start..end];
        let [rows, cols]: [usize; 2] = serde_json::from_value(entry["shape"].clone()).unwrap();
        assert_eq!(bytes.len(), rows * cols * 4);
        let offset = data.len();
        if name.ends_with(".lora_A.weight") {
            assert_eq!(rows, 8);
            data.extend_from_slice(bytes);
            data.resize(data.len() + cols * 4, 0);
            entry["shape"] = json!([9, cols]);
        } else {
            assert!(name.ends_with(".lora_B.weight"));
            assert_eq!(cols, 8);
            for row in bytes.as_chunks::<32>().0 {
                data.extend_from_slice(row);
                data.extend_from_slice(&0f32.to_le_bytes());
            }
            entry["shape"] = json!([rows, 9]);
        }
        entry["data_offsets"] = json!([offset, data.len()]);
    }
    assert_eq!(count, 112);
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(data);
    fs::write(destination.join(WEIGHTS), bytes).unwrap();
}

fn evaluate(model: &CpuModel, prompt: &[usize], optimized: bool) -> Vec<u32> {
    let before = CpuScalar::lora_rows();
    let strict = CpuScalar::ggml_panel_calls().0;
    let mut cache = model.new_cache(prompt.len() + 4).unwrap();
    let first = model.prefill_last(prompt, &mut cache, 128).unwrap();
    let mut logits = Vec::new();
    let mut collect = |x: &[f32]| {
        assert_eq!(x.len(), 151936);
        assert!(x.iter().all(|v| v.is_finite()));
        logits.extend(x.iter().map(|v| v.to_bits()));
    };
    collect(first.as_f32().unwrap());
    for token in [785, 14796, 27455] {
        let next = model.forward_last(&[token], &mut cache).unwrap();
        collect(next.as_f32().unwrap());
    }
    let panels = CpuScalar::ggml_panel_calls().0.wrapping_sub(strict);
    assert_eq!(panels, (prompt.len().div_ceil(128) + 3) as u64 * 28 * 7);
    let rows = CpuScalar::lora_rows().wrapping_sub(before);
    assert_eq!(
        rows,
        if optimized {
            (prompt.len() + 3) as u64 * 28 * 2
        } else {
            0
        }
    );
    println!(
        "prompt={} strict_calls={panels} fused_lora_rows={rows}",
        prompt.len()
    );
    logits
}

#[test]
#[ignore = "requires Qwen3-0.6B Q4_0 GGUF and pinned phh/Qwen3-0.6B-TLDR-Lora"]
fn public_qwen3_lora_matches_portable_projection() {
    let model_path = PathBuf::from(env::var_os("QUANTINFER_QWEN3_LORA_MODEL").unwrap());
    let adapter = PathBuf::from(env::var_os("QUANTINFER_QWEN3_LORA").unwrap());
    let tmp = tempfile::tempdir().unwrap();
    portable_copy(&adapter, tmp.path());
    let sha = sha256_reader(&mut fs::File::open(&model_path).unwrap()).unwrap();
    println!("GGUF sha256={sha}");
    let source = ModelSource::open(&model_path).unwrap();
    let reader = source.open_reader(None).unwrap();
    let spec = CpuModel::spec_from_gguf(&reader, None).unwrap();
    assert_eq!(spec.architecture, "qwen3");
    assert_eq!(spec.layers.len(), 28);
    let cpu = resolve_backend(&reader, None).unwrap().with_threads(2);
    let prompts = [
        vec![
            151644, 872, 198, 3838, 374, 220, 17, 488, 220, 17, 30, 17841, 448, 1172, 279, 1372,
            13, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271,
        ],
        [785, 14796, 27455, 3267, 279, 11340, 14126, 624].repeat(32),
    ];
    let mut expected = Vec::new();
    for (directory, optimized) in [(tmp.path(), false), (adapter.as_path(), true)] {
        let mut model = CpuModel::with_backend(cpu, &reader, None).unwrap();
        let base = (!optimized).then(|| evaluate(&model, &prompts[0], false));
        model
            .attach_lora(quantinfer_adapter_lora::load_peft(directory, &spec).unwrap())
            .unwrap();
        for (i, prompt) in prompts.iter().enumerate() {
            let values = evaluate(&model, prompt, optimized);
            if optimized {
                let reference: &Vec<u32> = &expected[i];
                assert_eq!(values.len(), reference.len());
                assert_eq!(
                    values.iter().zip(reference).position(|(x, y)| x != y),
                    None,
                    "first differing logit for {} tokens",
                    prompt.len()
                );
            } else {
                if i == 0 {
                    assert!(values != *base.as_ref().unwrap(), "adapter made no change");
                }
                expected.push(values);
            }
        }
    }
}
