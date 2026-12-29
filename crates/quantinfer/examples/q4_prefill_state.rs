//! Replay the measured Q4 prompts outside timing. Build this identical probe
//! against each revision and compare all returned logits and retained K/V bits.
#[cfg(feature = "cpu")]
fn main() {
    use quantinfer::{
        cpu::{CpuIsa, CpuModel, CpuRuntimeConfig, CpuScalar, ModelSource},
        format::{sha256_hex, sha256_reader},
        runtime::{select_token, DecoderModel, GenerationConfig},
    };
    use serde_json::{json, Value};
    use std::{env, fs};

    let mut args = env::args_os().skip(1);
    let model_path = args.next().expect("Q4 model");
    let summary: Value =
        serde_json::from_slice(&fs::read(args.next().expect("workload summary")).unwrap()).unwrap();
    let destination = args.next().expect("output JSON");
    let hash = sha256_reader(&mut fs::File::open(&model_path).unwrap()).unwrap();
    let artifact = &summary["artifacts"][0];
    assert!(matches!(
        artifact["label"].as_str(),
        Some("q4_0-single-none" | "q4_0-gguf-none")
    ));
    assert_eq!(artifact["files"][0]["sha256"], hash);
    let reader = ModelSource::open(&model_path)
        .unwrap()
        .open_reader(None)
        .unwrap();
    let mut config = CpuRuntimeConfig::default();
    let selected = |key: &str| match summary.get(key) {
        None => false,
        Some(Value::Bool(value)) => *value,
        _ => panic!("invalid {key} flag"),
    };
    let forced = match (selected("avx2_only"), selected("avx512_only")) {
        (true, true) => panic!("conflicting CPU ISA flags"),
        (true, false) => Some(CpuIsa::Avx2),
        (false, true) => Some(CpuIsa::Avx512),
        (false, false) => None,
    };
    if let Some(isa) = forced {
        config.isa = isa;
        assert_eq!(config.isa.effective(), isa);
    }
    let backend = CpuScalar::with_config(config).with_threads(2);
    assert_eq!(backend.effective_threads(), 2);
    let model = CpuModel::with_backend(backend, &reader, None).unwrap();
    let CpuModel::Qwen3(qwen) = &model else {
        panic!("expected Qwen3")
    };
    assert_eq!(qwen.layers.len(), 28);
    let digest = |v: &[f32]| {
        assert!(!v.is_empty() && v.iter().all(|x| x.is_finite()));
        sha256_hex(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
    };
    let mut cases = vec![];
    for entry in artifact["cases"].as_array().unwrap() {
        if entry["case"]["threads"] != 2 {
            continue;
        }
        let prompt: Vec<usize> = serde_json::from_value(entry["case"]["tokens"].clone()).unwrap();
        let mut cache = model.new_cache(prompt.len() + 16).unwrap();
        let mut logits = model.prefill_last(&prompt, &mut cache, 128).unwrap();
        let mut scores = vec![digest(logits.as_f32().unwrap())];
        let mut generated = vec![];
        // Match the frozen CLI profile's final non-EOS KV update.
        for _ in 0..8 {
            let id = select_token(&logits, &GenerationConfig::default()).unwrap();
            generated.push(id);
            logits = model.forward_last(&[id], &mut cache).unwrap();
            scores.push(digest(logits.as_f32().unwrap()));
        }
        assert_eq!(entry["tokens"], json!(generated));
        let kv: Vec<_> = (0..28)
            .map(|layer| {
                let n = cache.sequence_length(layer).unwrap();
                assert_eq!(n, prompt.len() + generated.len());
                let keys = cache.key_values(layer).unwrap();
                let values = cache.value_values(layer).unwrap();
                assert_eq!((keys.len(), values.len()), (n * 1024, n * 1024));
                [digest(keys), digest(values)]
            })
            .collect();
        cases
            .push(json!({"length": prompt.len(), "tokens": generated, "logits": scores, "kv": kv}));
    }
    assert_eq!(cases.len(), 3);
    let result = json!({"artifact_sha256": hash, "isa": format!("{:?}", backend.config().isa.effective()),
        "threads": backend.effective_threads(), "cases": cases});
    fs::write(destination, serde_json::to_vec_pretty(&result).unwrap()).unwrap();
}

#[cfg(not(feature = "cpu"))]
fn main() {
    panic!("the Q4 prefill state probe requires the cpu feature");
}
