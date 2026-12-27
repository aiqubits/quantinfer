use super::*;

fn oracle(query: &Tensor, keys: &[f32], values: &[f32], p: CausalAttentionParams) -> Vec<f32> {
    let q = query.as_f32().unwrap();
    let mut result = vec![0.0; q.len()];
    for token in 0..query.shape().dims()[0] {
        for head in 0..p.query_heads {
            let offset = (token * p.query_heads + head) * p.head_dim;
            let kv_head = head / (p.query_heads / p.key_value_heads);
            let scores: Vec<f32> = (0..=p.start_position + token)
                .map(|key| {
                    let start = (key * p.key_value_heads + kv_head) * p.head_dim;
                    q[offset..offset + p.head_dim]
                        .iter()
                        .zip(&keys[start..start + p.head_dim])
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        * (p.head_dim as f32).sqrt().recip()
                })
                .collect();
            let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let denominator: f32 = scores.iter().map(|v| (*v - maximum).exp()).sum();
            for (key, score) in scores.iter().enumerate() {
                let weight = (*score - maximum).exp() / denominator;
                for dim in 0..p.head_dim {
                    result[offset + dim] +=
                        weight * values[(key * p.key_value_heads + kv_head) * p.head_dim + dim];
                }
            }
        }
    }
    result
}

#[test]
fn reference_preserves_original_causal_gqa_bits_and_workspace() {
    for (tokens, keys_count, query_heads, key_value_heads, head_dim, start_position) in [
        (1, 1, 1, 1, 1, 0),
        (3, 9, 6, 2, 7, 5),
        (2, 19, 4, 1, 17, 3),
        (4, 13, 8, 4, 33, 7),
        (2, 257, 16, 8, 128, 255),
        (1, 2048, 16, 8, 128, 2047),
    ] {
        let p = CausalAttentionParams {
            query_heads,
            key_value_heads,
            head_dim,
            key_tokens: keys_count,
            start_position,
        };
        for factor in [0.001, 1.0, 100.0] {
            let data = |count, seed| {
                (0..count)
                    .map(|i| ((i * 17 + seed) % 71) as f32 / 13.0 - 2.0)
                    .collect::<Vec<_>>()
            };
            let query = Tensor::from_f32(
                vec![tokens, query_heads, head_dim],
                data(tokens * query_heads * head_dim, 5)
                    .into_iter()
                    .map(|v| v * factor)
                    .collect(),
            )
            .unwrap();
            let keys = data(keys_count * key_value_heads * head_dim, 11);
            let values = data(keys.len(), 19);
            let expected: Vec<_> = oracle(&query, &keys, &values, p)
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let mut scratch = Vec::with_capacity(keys_count);
            let pointer = scratch.as_ptr();
            for _ in 0..2 {
                scratch.resize(keys_count, f32::NAN);
                let actual = CausalAttention::new(&query, &keys, &values, p)
                    .unwrap()
                    .compute(&mut scratch)
                    .unwrap();
                assert_eq!(
                    actual
                        .as_f32()
                        .unwrap()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    expected
                );
                assert_eq!(scratch.as_ptr(), pointer);
                assert_eq!(scratch.capacity(), keys_count);
            }
        }
    }
}

#[test]
fn callbacks_only_receive_causal_rows_and_equal_av_slices() {
    let p = CausalAttentionParams {
        query_heads: 4,
        key_value_heads: 2,
        head_dim: 3,
        key_tokens: 9,
        start_position: 2,
    };
    let q = Tensor::from_f32(vec![2, 4, 3], vec![0.5; 24]).unwrap();
    let mut keys = vec![0.25; 54];
    let mut values = vec![2.0; 54];
    keys[4 * 6..].fill(f32::NAN);
    values[4 * 6..].fill(f32::NAN);
    let mut score_calls = 0;
    let mut av_calls = 0;
    let result = CausalAttention::new(&q, &keys, &values, p)
        .unwrap()
        .compute_with(
            &mut Vec::new(),
            |query, keys, stride, output| {
                let expected_keys = 3 + score_calls / 4;
                assert_eq!(output.len(), expected_keys);
                assert_eq!(stride, 6);
                assert_eq!(keys.len(), (expected_keys - 1) * stride + query.len());
                assert!(keys.iter().all(|v| v.is_finite()));
                output.fill(0.375);
                score_calls += 1;
            },
            |output, weight, values| {
                assert_eq!(output.len(), values.len());
                assert_eq!(output.len(), 3);
                for (out, &value) in output.iter_mut().zip(values) {
                    *out += weight * value;
                }
                av_calls += 1;
            },
        )
        .unwrap();
    assert_eq!(score_calls, 8);
    assert_eq!(av_calls, 4 * (3 + 4));
    assert_eq!(result.as_f32().unwrap(), vec![2.0; 24]);
}

#[test]
fn rejects_bad_shapes_gqa_lengths_causality_and_overflow() {
    let query = Tensor::from_f32(vec![2, 4, 3], vec![1.0; 24]).unwrap();
    let base = CausalAttentionParams {
        query_heads: 4,
        key_value_heads: 2,
        head_dim: 3,
        key_tokens: 5,
        start_position: 2,
    };
    for bad in [
        CausalAttentionParams {
            query_heads: 0,
            ..base
        },
        CausalAttentionParams {
            query_heads: 3,
            ..base
        },
        CausalAttentionParams {
            key_value_heads: 0,
            ..base
        },
        CausalAttentionParams {
            key_value_heads: 3,
            ..base
        },
        CausalAttentionParams {
            head_dim: 0,
            ..base
        },
        CausalAttentionParams {
            head_dim: 4,
            ..base
        },
        CausalAttentionParams {
            key_tokens: 0,
            ..base
        },
        CausalAttentionParams {
            key_tokens: usize::MAX,
            ..base
        },
        CausalAttentionParams {
            start_position: 4,
            ..base
        },
        CausalAttentionParams {
            start_position: usize::MAX,
            ..base
        },
    ] {
        assert!(
            CausalAttention::new(&query, &[0.0; 30], &[0.0; 30], bad).is_err(),
            "{bad:?}"
        );
    }
    assert!(CausalAttention::new(&query, &[0.0; 29], &[0.0; 30], base).is_err());
    assert!(CausalAttention::new(&query, &[0.0; 30], &[0.0; 29], base).is_err());
    let rank_two = Tensor::from_f32(vec![4, 3], vec![0.0; 12]).unwrap();
    assert!(CausalAttention::new(&rank_two, &[0.0; 30], &[0.0; 30], base).is_err());
}
