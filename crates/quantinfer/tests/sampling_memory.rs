//! Isolate allocation tracking in a single-test process.
#![cfg(feature = "cpu")]
#[path = "support/heap.rs"]
mod heap;
use quantinfer::{
    core::Tensor,
    model::Qwen3Config,
    runtime::{select_token_at, GenerationConfig, KvCache, MemoryPlan},
};

#[global_allocator]
static ALLOCATOR: heap::CountedSystem = heap::CountedSystem;

#[test]
fn non_greedy_sampling_fits_a_single_token_plan_with_live_kv() {
    let config = Qwen3Config::from_json(
        r#"{"vocab_size":151936,"hidden_size":1024,
        "intermediate_size":3072,"num_hidden_layers":28,"num_attention_heads":16,
        "num_key_value_heads":8,"head_dim":128,"max_position_embeddings":40960}"#,
    )
    .unwrap();
    let spec = config.to_model_spec("fixture").unwrap();
    let plan = MemoryPlan::for_dense_generation(&spec, 0, 32, 1).unwrap();
    let sampler = GenerationConfig {
        temperature: 0.7,
        ..Default::default()
    };
    let item = Tensor::from_f32(vec![1, 8, 128], vec![0.; 1024]).unwrap();
    let start = heap::begin();
    let mut cache = KvCache::new(28, 32, 8, 128).unwrap();
    for _ in 0..31 {
        for layer in 0..28 {
            cache.append(layer, &item, &item).unwrap();
        }
    }
    let logits = Tensor::from_f32(vec![1, config.vocab_size], vec![0.; config.vocab_size]).unwrap();
    let selected = select_token_at(&logits, &sampler, 30).unwrap();
    std::hint::black_box((&cache, selected));
    assert!(heap::live() >= start + cache.allocated_bytes());
    let peak = heap::peak() - start;
    let budget = plan.total_bytes().unwrap();
    println!("non-weight peak={peak} plan={budget}");
    assert!(peak <= budget);
}
