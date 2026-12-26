use super::{argmax, select_token, GenerationConfig, KvCache};
use quantinfer_core::Tensor;

#[test]
fn appends_and_reads_kv_cache() {
    let mut cache = KvCache::new(2, 8, 2, 4).unwrap();
    let key = Tensor::from_f32(vec![1, 2, 4], vec![1.0; 8]).unwrap();
    let value = Tensor::from_f32(vec![1, 2, 4], vec![2.0; 8]).unwrap();
    cache.append(0, &key, &value).unwrap();
    assert_eq!(cache.sequence_length(0).unwrap(), 1);
    assert_eq!(cache.capacity_bytes(), 2 * 8 * 2 * 4 * 2 * 4);
    assert!(cache.memory_bytes() < cache.capacity_bytes());
    assert_eq!(cache.key_values(0).unwrap(), &[1.0; 8]);
    assert_eq!(cache.value_values(0).unwrap(), &[2.0; 8]);
    assert_eq!(cache.keys(0).unwrap().as_f32().unwrap(), &[1.0; 8]);
    assert_eq!(cache.values(0).unwrap().as_f32().unwrap(), &[2.0; 8]);
}

#[test]
fn selects_deterministic_highest_logit() {
    let logits = Tensor::from_f32(vec![4], vec![0.1, 0.9, 0.2, 0.8]).unwrap();
    assert_eq!(argmax(&logits).unwrap(), 1);
    assert_eq!(
        select_token(&logits, &GenerationConfig::default()).unwrap(),
        1
    );
}

#[test]
fn rejects_non_finite_logits() {
    let logits = Tensor::from_f32(vec![2], vec![f32::NAN, 1.0]).unwrap();
    assert!(argmax(&logits).is_err());
    assert!(select_token(&logits, &GenerationConfig::default()).is_err());
}

#[test]
fn handles_subnormal_temperature_without_non_finite_sampling() {
    let logits = Tensor::from_f32(vec![2], vec![1.0, 0.0]).unwrap();
    let config = GenerationConfig {
        temperature: f32::from_bits(1),
        seed: 7,
        ..GenerationConfig::default()
    };
    assert_eq!(select_token(&logits, &config).unwrap(), 0);
}

#[test]
fn sampler_advances_per_request_and_honors_multiple_stops() {
    let config = GenerationConfig {
        temperature: 1.0,
        seed: 42,
        ..Default::default()
    }
    .with_eos_ids(&[2, 3]);
    let logits = Tensor::from_f32(vec![4], vec![0.; 4]).unwrap();
    let sample = |i| super::select_token_at(&logits, &config, i).unwrap();
    let sequence: Vec<_> = (0..32).map(sample).collect();
    assert!(sequence.iter().any(|id| *id != sequence[0]));
    for i in (0..32).rev() {
        assert_eq!(sequence[i], sample(i));
    }
    assert!(config.is_eos(2) && config.is_eos(3) && !config.is_eos(1));
}
