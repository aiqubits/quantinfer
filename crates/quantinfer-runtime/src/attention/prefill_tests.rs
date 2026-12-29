//! Compare whole causal chunks, including single-row suffixes, on identical decoded KV.
use super::*;
use crate::KvStorage;
use quantinfer_backend_cpu::{CpuIsa, CpuRuntimeConfig, CpuScalar};

fn backend(isa: CpuIsa, workspace_reuse: bool) -> CpuScalar {
    CpuScalar::with_config(CpuRuntimeConfig {
        isa,
        threads: 1,
        workspace_reuse,
    })
}

fn tensor(tokens: usize, heads: usize, seed: u32) -> Tensor {
    dense_tensor(tokens, heads, 128, seed)
}

fn dense_tensor(rows: usize, heads: usize, d: usize, mut seed: u32) -> Tensor {
    let data = (0..rows * heads * d)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as i32 as f32 / (1u32 << 30) as f32
        })
        .collect();
    Tensor::from_f32(vec![rows, heads, d], data).unwrap()
}

fn cache(tokens: usize, storage: KvStorage) -> KvCache {
    let mut cache = KvCache::new(1, tokens, 8, 128).unwrap();
    cache.set_storage(storage).unwrap();
    cache
        .append(0, &tensor(tokens, 8, 32), &tensor(tokens, 8, 87))
        .unwrap();
    cache
}

fn run(query: &Tensor, cache: &mut KvCache, start: usize, cpu: &CpuScalar) -> Tensor {
    gqa_attention(query, cache, 0, 16, 8, 128, start, cpu).unwrap()
}

fn equal_bits(expected: &Tensor, actual: &Tensor) {
    assert_eq!(expected.shape(), actual.shape());
    for (i, (x, y)) in expected
        .as_f32()
        .unwrap()
        .iter()
        .zip(actual.as_f32().unwrap())
        .enumerate()
    {
        assert_eq!(x.to_bits(), y.to_bits(), "attention element {i}");
    }
}

#[test]
fn gqa_prefill_matches_scalar_bits_with_offsets_suffixes_and_half_storage() {
    for (start, count, reuse, storage, optimized) in [
        (0, 15, true, KvStorage::F32, 0),
        (128, 8, true, KvStorage::F32, 0),
        (248, 8, false, KvStorage::F32, 0),
        (256, 8, true, KvStorage::F32, 4),
        (1022, 3, true, KvStorage::F32, 0),
        (248, 9, true, KvStorage::F32, 4),
        (257, 13, false, KvStorage::F16, 12),
        (257, 17, true, KvStorage::F16, 16),
        (257, 13, false, KvStorage::Q8_0, 12),
        (257, 17, true, KvStorage::Q8_0, 16),
        (3180, 9, true, KvStorage::Q8_0, 8),
        (511, 4, true, KvStorage::F32, 0),
        (511, 1, true, KvStorage::F32, 0),
    ] {
        let query = tensor(count, 16, 76);
        // The cache deliberately contains keys beyond the final query.
        let mut kv = cache(start + count + 3, storage);
        let expected = run(&query, &mut kv, start, &backend(CpuIsa::Scalar, reuse));
        let workspace = kv.workspace_allocated_bytes();
        for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
            let before = CpuScalar::gqa_prefill_rows();
            let actual = run(&query, &mut kv, start, &backend(isa, reuse));
            let available = isa.effective() == isa && CpuIsa::Avx2.effective() == CpuIsa::Avx2;
            assert_eq!(
                CpuScalar::gqa_prefill_rows().wrapping_sub(before),
                if available { optimized } else { 0 }
            );
            equal_bits(&expected, &actual);
            if count == 1 && available {
                assert_eq!(kv.workspace_allocated_bytes(), 0);
            } else if storage == KvStorage::F32 || !reuse {
                assert_eq!(kv.workspace_allocated_bytes(), workspace);
            } else {
                assert!(kv.workspace_allocated_bytes() <= workspace + 8 * (start + count) * 4);
            }
            assert_eq!(kv.sequence_length(0).unwrap(), start + count + 3);
        }
    }
}

#[test]
fn short_f32_prefill_matches_scalar_without_allocating_score_workspace() {
    if CpuIsa::Avx2.effective() != CpuIsa::Avx2 {
        return;
    }
    for count in 2..16 {
        let q = tensor(count, 16, 13 + count as u32);
        for start in [0, 15 - count] {
            let mut kv = cache(start + count + 1, KvStorage::F32);
            let expected = run(&q, &mut kv.clone(), start, &backend(CpuIsa::Scalar, true));
            for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
                if isa.effective() != isa {
                    continue;
                }
                let actual = run(&q, &mut kv, start, &backend(isa, true));
                equal_bits(&expected, &actual);
                assert_eq!(kv.workspace_allocated_bytes(), 0);
            }
        }
    }
}

#[test]
fn long_ordered_suffix_reuses_scores_and_matches_scalar_bits() {
    if CpuIsa::Avx2.effective() != CpuIsa::Avx2 {
        return;
    }
    let mut kv = cache(4104, KvStorage::F32);
    kv.attention_scores.reserve_exact(8 * 4104);
    let workspace = kv.workspace_allocated_bytes();
    for count in [2, 5, 7] {
        let q = tensor(count, 16, 101 + count as u32);
        let expected = run(&q, &mut kv, 4096, &backend(CpuIsa::Scalar, true));
        for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
            if isa.effective() != isa {
                continue;
            }
            for threads in [1, 2] {
                let cpu = CpuScalar::with_config(CpuRuntimeConfig {
                    isa,
                    threads,
                    workspace_reuse: true,
                });
                let actual = run(&q, &mut kv, 4096, &cpu);
                equal_bits(&expected, &actual);
                assert_eq!(kv.workspace_allocated_bytes(), workspace);
            }
        }
    }
}

#[test]
fn gqa_prefill_rejects_missing_or_overflowing_causal_ranges() {
    let mut kv = cache(260, KvStorage::F32);
    let query = tensor(8, 16, 13);
    for position in [253, usize::MAX] {
        assert!(gqa_attention(
            &query,
            &mut kv,
            0,
            16,
            8,
            128,
            position,
            &CpuScalar::default()
        )
        .is_err());
    }
}

/// One layer, all sixteen 128-token chunks, no weights, projection or I/O.
#[test]
#[ignore = "release-only paired attention measurements, not an end-to-end TTFT result"]
fn gqa_prefill_paired_measurements() {
    use std::{hint::black_box, time::Instant};
    let isa = CpuIsa::detect();
    assert!(matches!(isa, CpuIsa::Avx2 | CpuIsa::Avx512));
    let cpus = [CpuScalar::new(), backend(isa, true)];
    let queries: Vec<_> = (0..16).map(|i| tensor(128, 16, 37 + i)).collect();
    let mut kv = cache(2048, KvStorage::F32);
    let mut execute = |cpu: &CpuScalar| {
        queries
            .iter()
            .enumerate()
            .map(|(i, query)| run(query, &mut kv, i * 128, cpu))
            .collect::<Vec<_>>()
    };
    let before = CpuScalar::gqa_prefill_rows();
    let expected = execute(&cpus[0]);
    assert_eq!(CpuScalar::gqa_prefill_rows(), before);
    for (x, y) in expected.iter().zip(execute(&cpus[1])) {
        equal_bits(x, &y);
    }
    // Reserved score tiles cover all sixteen chunks, including short prefixes.
    assert_eq!(CpuScalar::gqa_prefill_rows().wrapping_sub(before), 2048);
    let mut samples = [[0.0; 3]; 2];
    for (pair, order) in [[1, 0], [0, 1], [1, 0]].into_iter().enumerate() {
        for kind in order {
            let rows = CpuScalar::gqa_prefill_rows();
            let start = Instant::now();
            let result = black_box(execute(&cpus[kind]));
            samples[kind][pair] = start.elapsed().as_secs_f64();
            assert_eq!(
                CpuScalar::gqa_prefill_rows().wrapping_sub(rows),
                [0, 2048][kind]
            );
            for (x, y) in expected.iter().zip(result) {
                equal_bits(x, &y);
            }
        }
    }
    println!(
        "GQA one layer 2048/chunk128 seconds scalar={:?} {isa:?}={:?}",
        samples[0], samples[1]
    );
    for set in &mut samples {
        set.sort_by(f64::total_cmp);
    }
    println!(
        "GQA candidate/scalar median={:.4}",
        samples[1][1] / samples[0][1]
    );
}

#[test]
fn gqa_decode_ordered_pairs_and_causal_tails() {
    let q = tensor(1, 16, 193);
    for n in [1, 7, 8, 9, 26, 255, 256, 257, 2048, 4095, 4096, 4097] {
        for storage in [KvStorage::F32, KvStorage::F16, KvStorage::Q8_0] {
            let mut kv = cache(n + 3, storage);
            let expected = run(&q, &mut kv, n - 1, &CpuScalar::new());
            for isa in [CpuIsa::Scalar, CpuIsa::Avx2, CpuIsa::Avx512] {
                for threads in [1, 2] {
                    let before = CpuScalar::gqa_decode_rows();
                    let actual = run(
                        &q,
                        &mut kv,
                        n - 1,
                        &backend(isa, threads == 1).with_threads(threads),
                    );
                    let enabled = isa != CpuIsa::Scalar
                        && isa.effective() == isa
                        && CpuIsa::Avx2.effective() == CpuIsa::Avx2;
                    assert_eq!(
                        CpuScalar::gqa_decode_rows().wrapping_sub(before),
                        u64::from(enabled)
                    );
                    equal_bits(&expected, &actual);
                }
            }
        }
    }
}

#[test]
#[ignore = "release-only one layer, excludes projections and sampling"]
fn gqa_decode_paired_measurements() {
    use std::{hint::black_box, time::Instant};
    let q = tensor(1, 16, 193);
    for n in [26, 256, 2048] {
        let mut kv = cache(n, KvStorage::F32);
        let expected = run(&q, &mut kv, n - 1, &CpuScalar::new());
        let mut cpus = vec![CpuScalar::new()];
        for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
            if isa.effective() == isa {
                cpus.extend([backend(isa, true), backend(isa, true).with_threads(2)]);
            }
        }
        let mut samples = vec![Vec::new(); cpus.len()];
        for round in 0..6 {
            for offset in 0..cpus.len() {
                let index = if round % 2 == 0 {
                    offset
                } else {
                    cpus.len() - 1 - offset
                };
                let start = Instant::now();
                let output = black_box(run(&q, &mut kv, n - 1, &cpus[index]));
                let elapsed = start.elapsed().as_secs_f64() * 1e6;
                equal_bits(&expected, &output);
                if round != 0 {
                    samples[index].push(elapsed);
                }
            }
        }
        for (cpu, mut times) in cpus.iter().zip(samples) {
            times.sort_by(f64::total_cmp);
            println!(
                "decode n={n} {:?} threads={} median_us={:.2}",
                cpu.config().isa,
                cpu.effective_threads(),
                times[2]
            );
        }
    }
}

#[test]
fn direct_half_gqa_avoids_layer_expansion_for_prefill_and_decode() {
    if CpuIsa::Avx2.effective() != CpuIsa::Avx2 {
        return;
    }
    let mut reference = cache(2057, KvStorage::F16);
    for threads in [1, 2] {
        let cpu = backend(CpuIsa::detect(), true).with_threads(threads);
        let mut compact = cache(2057, KvStorage::F16);
        for (start, count) in [(0, 2), (0, 32), (252, 9), (2016, 32), (2048, 7), (2055, 1)] {
            let input = tensor(count, 16, 102);
            let expected = run(&input, &mut reference, start, &CpuScalar::new());
            let actual = run(&input, &mut compact, start, &cpu);
            equal_bits(&expected, &actual);
            assert_eq!(compact.decoded_keys.capacity(), 0);
            assert_eq!(compact.decoded_values.capacity(), 0);
            let width = if cpu.config().isa == CpuIsa::Avx512 {
                16
            } else {
                8
            };
            assert!(
                compact.workspace_allocated_bytes() <= 2057 * width * cpu.effective_threads() * 4
            );
        }
    }
}

#[test]
fn long_chunks_use_independent_scores_and_preserve_causal_order() {
    if CpuIsa::Avx2.effective() != CpuIsa::Avx2 {
        return;
    }
    let cpu = backend(CpuIsa::detect(), true);
    let q = tensor(9, 16, 101);
    let mut kv = cache(2060, KvStorage::F32);
    let expected = run(&q, &mut kv, 2048, &CpuScalar::new());
    let before = CpuScalar::gqa_prefill_rows();
    let actual = run(&q, &mut kv, 2048, &cpu);
    equal_bits(&expected, &actual);
    assert_eq!(CpuScalar::gqa_prefill_rows().wrapping_sub(before), 8);
    assert!(kv.workspace_allocated_bytes() <= 2060 * 8 * 4);
}

#[test]
#[ignore = "release only, up to 128 MiB of synthetic KV"]
fn long_context_dispatch_4k_to_32k() {
    assert_eq!(CpuIsa::Avx2.effective(), CpuIsa::Avx2);
    let kv = vec![0.; 32768 * 1024];
    let q = vec![1.; 128 * 2048];
    for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
        if isa.effective() != isa {
            continue;
        }
        let cpu = backend(isa, true);
        for end in [4096, 8192, 16384, 32768] {
            for rows in [32, 128] {
                let mut scores = Vec::new();
                let input = GqaPrefill {
                    queries: &q[..rows * 2048],
                    keys: &kv,
                    values: &kv,
                    query_heads: 16,
                    key_value_heads: 8,
                    head_dim: 128,
                    start_position: end - rows,
                };
                let mut output = vec![0.; rows * 2048];
                let done = cpu
                    .gqa_prefill_with_scratch(input, &mut output, &mut scores)
                    .unwrap();
                assert_eq!(done, rows);
                assert!(output.iter().all(|&x| x == 0.));
                let lanes = match (rows, isa) {
                    (32 | 128, CpuIsa::Avx512) => 16 * (32768 / end).min(4),
                    (128, _) => 8 * (65536 / end).min(8),
                    _ => 8,
                };
                assert_eq!(scores.len(), end * lanes);
                assert!(scores.len() * 4 <= 2 * 1024 * 1024);
                println!(
                    "{isa:?} end={end} completed={done}/{rows} score_bytes={}",
                    scores.len() * 4
                );
            }
        }
    }
}

#[test]
fn paged_kv_preserves_prefix_on_clone_truncate_and_page_crossings() {
    let cpu = backend(CpuIsa::detect(), true);
    let mut dense = cache(19, KvStorage::F32);
    for size in [1, 4, 7, 32] {
        let mut paged = KvCache::new(1, 19, 8, 128).unwrap();
        assert!(paged.set_page_tokens(0).is_err());
        paged.set_page_tokens(size).unwrap();
        let k = tensor(19, 8, 32);
        let v = tensor(19, 8, 87);
        let part = |x: &Tensor, start: usize, end: usize| {
            Tensor::from_f32(
                vec![end - start, 8, 128],
                x.as_f32().unwrap()[start * 1024..end * 1024].to_vec(),
            )
            .unwrap()
        };
        paged.append(0, &part(&k, 0, 5), &part(&v, 0, 5)).unwrap();
        assert!(paged.set_page_tokens(size).is_err());
        let branch = paged.clone();
        paged.append(0, &part(&k, 5, 19), &part(&v, 5, 19)).unwrap();
        assert_eq!(branch.keys(0).unwrap(), part(&k, 0, 5));
        assert_eq!(paged.allocated_bytes(), paged.capacity_bytes());
        assert_eq!(paged.keys(0).unwrap(), dense.keys(0).unwrap());
        for (offset, n) in [(2, 13), (18, 1)] {
            let q = tensor(n, 16, 284);
            equal_bits(
                &run(&q, &mut dense, offset, &cpu),
                &run(&q, &mut paged, offset, &cpu),
            );
        }
        assert!(paged.key_values(0).is_err());
        paged.layers[0].keys.truncate(3 * 1024);
        paged.layers[0].values.truncate(3 * 1024);
        paged.layers[0].sequence_length = 3;
        paged.append(0, &part(&k, 3, 8), &part(&v, 3, 8)).unwrap();
        assert_eq!(paged.values(0).unwrap(), part(&v, 0, 8));
        paged.clear();
        assert_eq!(paged.allocated_bytes(), 0);
        paged.set_storage(KvStorage::F16).unwrap();
        assert!(paged.set_page_tokens(size).is_err());
    }
}

#[test]
fn ordered_gqa_counts_complete_rows_for_memory_audit_chunks() {
    for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
        if isa.effective() != isa {
            continue;
        }
        let cpu = backend(isa, true);
        for (rows, expected) in [(1, 0), (7, 0), (26, 24), (32, 32), (64, 64), (128, 128)] {
            let mut kv = cache(rows, KvStorage::F32);
            let q = tensor(rows, 16, 67);
            let before = (CpuScalar::gqa_prefill_rows(), CpuScalar::gqa_wide_rows());
            let result = run(&q, &mut kv, 0, &cpu);
            let wide = if isa == CpuIsa::Avx512 { expected } else { 0 };
            assert_eq!(CpuScalar::gqa_prefill_rows() - before.0, expected);
            assert_eq!(CpuScalar::gqa_wide_rows() - before.1, wide);
            equal_bits(&result, &run(&q, &mut kv, 0, &CpuScalar::new()));
        }
    }
}

#[test]
fn ordered_avx2_batches_match_scalar_across_workspace_thresholds() {
    if CpuIsa::Avx2.effective() != CpuIsa::Avx2 {
        return;
    }
    for (start, n, stack) in [
        (127, 32, false),
        (128, 31, false),
        (128, 32, true),
        (128, 128, true),
        (256, 128, true),
        (448, 63, true),
        (447, 64, true),
        (449, 63, false),
        (448, 64, false),
        (485, 67, false),
        (1013, 128, false),
    ] {
        let q = tensor(n, 16, 91);
        let mut reference = cache(start + n, KvStorage::F32);
        let expected = run(&q, &mut reference, start, &CpuScalar::new());
        for threads in [1, 2] {
            let cpu = backend(CpuIsa::Avx2, true).with_threads(threads);
            let mut kv = cache(start + n, KvStorage::F32);
            let actual = run(&q, &mut kv, start, &cpu);
            equal_bits(&expected, &actual);
            if stack {
                assert_eq!(kv.workspace_allocated_bytes(), 0);
                continue;
            }
            let batched = n >= 64 && start + n >= 512;
            let lanes = if batched { 64 } else { 8 };
            let bytes = kv.workspace_allocated_bytes();
            assert!(bytes >= (start + n) * lanes * 4);
            assert!(bytes <= (start + n) * lanes * threads * 4);
        }
    }
}

#[test]
fn ordered_wide_batch_threshold_and_split_match_single_tile_bits() {
    if CpuIsa::Avx512.effective() != CpuIsa::Avx512 || CpuIsa::Avx2.effective() != CpuIsa::Avx2 {
        return;
    }
    for (end, rows) in [
        (128, 32),
        (129, 40),
        (256, 64),
        (511, 96),
        (896, 128),
        (1023, 128),
        (1024, 128),
        (1123, 128),
    ] {
        let q = tensor(rows, 16, 101);
        let expected = run(
            &q,
            &mut cache(end, KvStorage::F32),
            end - rows,
            &backend(CpuIsa::Avx2, true),
        );
        for threads in [1, 2] {
            let mut kv = cache(end, KvStorage::F32);
            let before = CpuScalar::gqa_wide_rows();
            let cpu = backend(CpuIsa::Avx512, true).with_threads(threads);
            let actual = run(&q, &mut kv, end - rows, &cpu);
            assert_eq!(CpuScalar::gqa_wide_rows().wrapping_sub(before), rows as u64);
            equal_bits(&expected, &actual);
            let bytes = kv.workspace_allocated_bytes();
            let lanes = (2 * rows).min(64 * threads);
            assert!(bytes <= end * lanes * 4);
            if cpu.effective_threads() == 1 {
                assert_eq!(bytes, end * 64 * 4);
            } else if rows == 32 && end == 128 {
                // Each worker handles 16 queries. Only the first 112
                // keys are visible to the earlier partition.
                assert_eq!(bytes, (112 + 128) * 32 * 4);
            } else {
                assert!(bytes >= (end - rows + 8) * 64 * 4);
            }
        }
    }
}

#[test]
fn ordered_wide_prefix_keeps_narrow_tail_bits_and_scratch_bound() {
    if CpuIsa::Avx512.effective() != CpuIsa::Avx512 || CpuIsa::Avx2.effective() != CpuIsa::Avx2 {
        return;
    }
    for (end, rows, wide) in [
        (128, 33, 32),
        (129, 34, 32),
        (165, 35, 32),
        (192, 36, 32),
        (200, 37, 32),
        (254, 38, 32),
        (256, 39, 32),
        (257, 39, 0),
        (511, 63, 0),
        (511, 65, 64),
        (512, 68, 64),
        (1023, 119, 112),
        (2048, 127, 120),
        (2049, 127, 0),
        (2048, 129, 0),
    ] {
        let query = tensor(rows, 16, 101);
        // Leave three future rows in the cache. Both the four-row tile
        // and the individual queries must stop at their own position.
        for threads in [1, 2] {
            let mut narrow = cache(end + 3, KvStorage::F32);
            let expected = run(
                &query,
                &mut narrow,
                end - rows,
                &backend(CpuIsa::Avx2, true).with_threads(threads),
            );
            let mut kv = cache(end + 3, KvStorage::F32);
            let cpu = backend(CpuIsa::Avx512, true).with_threads(threads);
            let before = (CpuScalar::gqa_prefill_rows(), CpuScalar::gqa_wide_rows());
            let actual = run(&query, &mut kv, end - rows, &cpu);
            equal_bits(&expected, &actual);
            assert_eq!(
                CpuScalar::gqa_prefill_rows() - before.0,
                (rows / 4 * 4) as u64
            );
            assert_eq!(CpuScalar::gqa_wide_rows() - before.1, wide);
            assert!(kv.workspace_allocated_bytes() <= narrow.workspace_allocated_bytes());
            if wide > 0 && end < 512 {
                assert_eq!(kv.workspace_allocated_bytes(), 0);
            }
        }
    }
}

#[test]
fn parallel_prefill_preserves_causal_rows_tails_and_storage_bounds() {
    if CpuIsa::Avx2.effective() != CpuIsa::Avx2 {
        return;
    }
    let cpu = CpuScalar::with_config(CpuRuntimeConfig {
        threads: 2,
        ..Default::default()
    });
    for storage in [KvStorage::F32, KvStorage::F16] {
        for (start, n) in [
            (0, 26),
            (0, 128),
            (0, 16),
            (1, 17),
            (8, 21),
            (4, 28),
            (4, 29),
            (0, 36),
            (1, 39),
            (0, 127),
            (115, 19),
            (2040, 17),
            (95, 31),
            (95, 32),
            (96, 32),
            (99, 33),
            (128, 37),
            (129, 40),
            (448, 64),
            (960, 64),
            (973, 120),
        ] {
            let q = tensor(n, 16, 101);
            let mut kv = cache(start + n + 3, storage);
            let before = CpuScalar::gqa_wide_rows();
            let actual = run(&q, &mut kv, start, &cpu);
            let wide = cpu.config().isa == CpuIsa::Avx512
                && ((n >= 32 && n % 8 == 0)
                    || (storage == KvStorage::F32
                        && (start + n < 128 || (n >= 32 && start + n <= 256))));
            assert_eq!(
                CpuScalar::gqa_wide_rows() - before,
                if wide { (n / 8 * 8) as u64 } else { 0 }
            );
            let lanes = if storage == KvStorage::F32 && wide {
                (2 * n).min(128)
            } else if storage == KvStorage::F32 && n >= 64 && start + n >= 512 {
                128
            } else if wide {
                32
            } else {
                16
            };
            assert!(kv.workspace_allocated_bytes() <= (start + n) * lanes * 4);
            let expected = run(&q, &mut kv, start, &CpuScalar::new());
            equal_bits(&expected, &actual);
        }
    }
}

#[test]
#[ignore = "paired one and two worker causal query tiles"]
fn gqa_thread_probe() {
    let single = backend(CpuIsa::detect(), true);
    let multi = CpuScalar::with_config(CpuRuntimeConfig {
        threads: 2,
        ..single.config()
    });
    assert_eq!(multi.effective_threads(), 2);
    compare_tiled_prefill(single, multi);
}

#[test]
#[ignore = "measure AVX2 and AVX-512 on the same two cores"]
fn gqa_dual_width_probe() {
    assert_eq!(CpuIsa::Avx512.effective(), CpuIsa::Avx512);
    let avx2 = backend(CpuIsa::Avx2, true).with_threads(2);
    let avx512 = backend(CpuIsa::Avx512, true).with_threads(2);
    assert_eq!(avx2.effective_threads(), 2);
    compare_tiled_prefill(avx2, avx512);
}

#[test]
#[ignore = "paired AVX2 and mixed AVX-512 causal prefill with uneven final chunks"]
fn gqa_mixed_width_probe() {
    assert_eq!(CpuIsa::Avx512.effective(), CpuIsa::Avx512);
    for threads in [1, 2] {
        compare_gqa_shapes::<11>(
            backend(CpuIsa::Avx2, true).with_threads(threads),
            backend(CpuIsa::Avx512, true).with_threads(threads),
            &[
                (128, 37),
                (128, 126),
                (384, 127),
                (448, 67),
                (896, 119),
                (1920, 127),
            ],
        );
    }
}

fn compare_tiled_prefill(first: CpuScalar, second: CpuScalar) {
    // Exercise both sides of the long-context grouping thresholds.
    compare_gqa_shapes::<5>(
        first,
        second,
        &[(0, 128), (128, 128), (384, 128), (896, 128), (1920, 128)],
    );
}

#[test]
#[ignore = "compare short ordered F32 prefill on AVX2 and AVX-512"]
fn gqa_short_width_probe() {
    assert_eq!(CpuIsa::Avx512.effective(), CpuIsa::Avx512);
    compare_gqa_shapes::<31>(
        backend(CpuIsa::Avx2, true),
        backend(CpuIsa::Avx512, true),
        &[
            (0, 16),
            (0, 24),
            (0, 26),
            (0, 28),
            (0, 31),
            (0, 32),
            (0, 64),
            (0, 127),
            (7, 25),
            (17, 23),
            (64, 63),
            (111, 16),
        ],
    );
}

fn compare_gqa_shapes<const PAIRS: usize>(
    first: CpuScalar,
    second: CpuScalar,
    shapes: &[(usize, usize)],
) {
    eprintln!("comparing {:?} to {:?}", first.config(), second.config());
    for &(start, rows) in shapes {
        let mut kv = cache(start + rows, KvStorage::F32);
        let query = tensor(rows, 16, 67);
        let mut times = [[0.; PAIRS]; 2];
        let mut ratios = [0.; PAIRS];
        let [a, b] = &mut times;
        let expected = run(&query, &mut kv, start, &first);
        equal_bits(&expected, &run(&query, &mut kv, start, &second));
        for (i, (x, y)) in a.iter_mut().zip(b).enumerate() {
            let pair = [x, y];
            for j in [i % 2, 1 - i % 2] {
                let cpu = [&first, &second][j];
                let before = (CpuScalar::gqa_prefill_rows(), CpuScalar::gqa_wide_rows());
                let begin = std::time::Instant::now();
                let result = run(&query, &mut kv, start, cpu);
                *pair[j] = begin.elapsed().as_secs_f64() * 1000.;
                let wide = cpu.config().isa.effective() == CpuIsa::Avx512;
                assert_eq!(
                    CpuScalar::gqa_prefill_rows() - before.0,
                    (rows / 4 * 4) as u64
                );
                assert_eq!(
                    CpuScalar::gqa_wide_rows() - before.1,
                    if wide { (rows / 8 * 8) as u64 } else { 0 }
                );
                equal_bits(&expected, &result);
            }
            ratios[i] = *pair[1] / *pair[0];
        }
        for t in &mut times {
            t.sort_by(f64::total_cmp)
        }
        ratios.sort_by(f64::total_cmp);
        eprintln!(
            "GQA start={start} rows={rows} first={:.4} second={:.4} ms paired_ratio={:.4}",
            times[0][PAIRS / 2],
            times[1][PAIRS / 2],
            ratios[PAIRS / 2]
        );
    }
}

fn paged_cache(tokens: usize, page: usize) -> KvCache {
    let mut kv = KvCache::new(1, tokens + 3, 8, 128).unwrap();
    kv.set_page_tokens(page).unwrap();
    kv.append(0, &tensor(tokens, 8, 32), &tensor(tokens, 8, 87))
        .unwrap();
    kv
}

#[test]
fn paged_attention_shares_one_softmax_and_hides_uncommitted_rows() {
    for (page, start, rows) in [
        (1, 0, 3),
        (7, 8, 6),
        (8, 7, 2),
        (16, 16, 1),
        (16, 29, 7),
        // One visible page, all tail sizes, and the first page crossing.
        (16, 0, 16),
        (32, 8, 17),
        (32, 4, 26),
        (32, 0, 31),
        (32, 8, 24),
        (32, 9, 24),
        (64, 0, 33),
        (64, 0, 48),
        (64, 32, 32),
        (128, 1, 64),
        // A fresh prompt, a partially shared page, and both sides of
        // the two-worker switch from visible lengths to head pairs.
        (16, 0, 26),
        (32, 8, 55),
        (16, 30, 31),
        (16, 31, 31),
        (32, 0, 128),
        // Indexed tiles, a split into two eight-row jobs, and the
        // one-span wide reduction across non-aligned value pages.
        (1, 0, 17),
        (7, 79, 16),
        (7, 80, 16),
        (7, 81, 17),
        (17, 128, 128),
        (7, 240, 17),
        (13, 319, 33),
        (16, 445, 67),
        (16, 446, 67),
        (32, 510, 5),
        (128, 512, 1),
        (16, 4096, 1),
    ] {
        let tokens = start + rows;
        let q = tensor(rows, 16, 183);
        let mut dense = cache(tokens, KvStorage::F32);
        let expected = run(&q, &mut dense, start, &CpuScalar::new());
        let mut kv = paged_cache(tokens, page);
        let mut fork = kv.clone();
        let future = Tensor::from_f32(vec![2, 8, 128], vec![f32::NAN; 2048]).unwrap();
        fork.append(0, &future, &future).unwrap();
        for isa in [CpuIsa::Scalar, CpuIsa::Avx2, CpuIsa::Avx512] {
            for threads in [1, 2] {
                let cpu = backend(isa, true).with_threads(threads);
                let enabled = isa != CpuIsa::Scalar
                    && isa.effective() == isa
                    && CpuIsa::Avx2.effective() == CpuIsa::Avx2;
                let before = CpuScalar::gqa_paged_rows();
                equal_bits(&expected, &run(&q, &mut fork, start, &cpu));
                equal_bits(&expected, &run(&q, &mut kv, start, &cpu));
                assert_eq!(
                    CpuScalar::gqa_paged_rows().wrapping_sub(before),
                    if enabled { 2 * rows as u64 } else { 0 }
                );
                // Two scratch arrays for each of at most two workers. No decoded KV copies.
                assert!(kv.workspace_allocated_bytes() <= 4 * tokens * size_of::<f32>());
            }
        }
        assert_eq!(kv.memory_bytes(), tokens * 2 * 1024 * 4);
        assert_eq!(fork.memory_bytes(), (tokens + 2) * 2 * 1024 * 4);
    }
}

#[test]
fn paged_full_tiles_leave_no_retained_scores() {
    for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
        if isa.effective() != isa || CpuIsa::Avx2.effective() != CpuIsa::Avx2 {
            continue;
        }
        let cpu = backend(isa, true).with_threads(2);
        for (start, rows, page) in [
            (0, 16, 16),
            (4, 28, 32),
            (8, 56, 64),
            (0, 16, 1),
            (0, 64, 16),
            (80, 16, 7),
            (128, 128, 32),
            (256, 32, 7),
            (384, 128, 16),
        ] {
            let mut kv = paged_cache(start + rows, page);
            let before = CpuScalar::gqa_paged_rows();
            let q = tensor(rows, 16, 183);
            let actual = run(&q, &mut kv, start, &cpu);
            assert_eq!(CpuScalar::gqa_paged_rows() - before, rows as u64);
            assert_eq!(kv.workspace_allocated_bytes(), 0);
            let mut dense = cache(start + rows, KvStorage::F32);
            equal_bits(&run(&q, &mut dense, start, &CpuScalar::new()), &actual);
        }
    }
}

#[test]
fn paged_long_prefill_overwrites_borrowed_score_rows() {
    if CpuIsa::Avx2.effective() != CpuIsa::Avx2 {
        return;
    }
    // Cross the row threshold, leave partial tiles and exercise the
    // largest borrowed suffix on both sides of the 2048-key boundary.
    for (start, rows, page) in [
        (450, 63, 7),
        (449, 64, 7),
        (963, 67, 16),
        (1984, 64, 32),
        (1985, 64, 32),
    ] {
        let end = start + rows;
        let q = tensor(rows, 16, 451);
        let expected = run(
            &q,
            &mut cache(end, KvStorage::F32),
            start,
            &backend(CpuIsa::Avx2, true),
        );
        let mut kv = paged_cache(end, page);
        let future = Tensor::from_f32(vec![1, 8, 128], vec![f32::NAN; 1024]).unwrap();
        kv.append(0, &future, &future).unwrap();
        for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
            if isa.effective() != isa {
                continue;
            }
            for threads in [1, 2] {
                let mut fork = kv.clone();
                let cpu = backend(isa, true).with_threads(threads);
                let before = CpuScalar::gqa_paged_rows();
                let actual = run(&q, &mut fork, start, &cpu);
                assert_eq!(
                    CpuScalar::gqa_paged_rows().wrapping_sub(before),
                    rows as u64
                );
                equal_bits(&expected, &actual);
                assert!(fork.workspace_allocated_bytes() <= 4 * end * size_of::<f32>());
            }
        }
    }
}

#[test]
#[ignore = "direct paged prefill and decode on synthetic Qwen3 heads"]
fn paged_gqa_probe() {
    let isa = CpuIsa::detect();
    if !matches!(isa, CpuIsa::Avx2 | CpuIsa::Avx512) {
        return;
    }
    for (start, rows) in [(0, 128), (2047, 1), (1920, 128)] {
        let mut kv = paged_cache(start + rows, 16);
        let q = tensor(rows, 16, 1677);
        let paths = [
            backend(CpuIsa::Scalar, true),
            backend(isa, true).with_threads(2),
        ];
        let reference = run(&q, &mut kv, start, &paths[0]);
        let mut times = [[0.; 5]; 2];
        for i in 0..6 {
            for j in [i % 2, 1 - i % 2] {
                let now = std::time::Instant::now();
                let out = run(&q, &mut kv, start, &paths[j]);
                let elapsed = now.elapsed().as_secs_f64() * 1e3;
                equal_bits(&reference, &out);
                if i > 0 {
                    times[j][i - 1] = elapsed;
                }
            }
        }
        for t in &mut times {
            t.sort_by(f64::total_cmp);
        }
        eprintln!(
            "paged {isa:?} start={start} rows={rows} scalar={:.3} simd2={:.3} ms",
            times[0][2], times[1][2]
        );
    }
}

#[test]
fn native_decode_releases_dense_prefill_scratch_without_reallocating() {
    for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
        if isa.effective() != isa || CpuIsa::Avx2.effective() != CpuIsa::Avx2 {
            continue;
        }
        for storage in [KvStorage::F32, KvStorage::F16, KvStorage::Q8_0] {
            let cpu = backend(isa, true).with_threads(2);
            let mut kv = cache(259, storage);
            let query = tensor(128, 16, 424);
            // AVX2 F32 uses stack scores for the second chunk. Prime the
            // first chunk's heap workspace to still test its release.
            let stack = isa == CpuIsa::Avx2 && storage == KvStorage::F32;
            if stack {
                run(&query, &mut kv, 0, &cpu);
            }
            let out = run(&query, &mut kv, 128, &cpu);
            let scratch = kv.workspace_allocated_bytes();
            // The first partition ends on the closest complete tile
            // to the causal midpoint of the chunk that used the heap.
            let (lanes, first_end, end) = match (isa, storage) {
                (CpuIsa::Avx2, KvStorage::F32) => (8, 92, 128),
                (CpuIsa::Avx512, KvStorage::F32) => (64, 200, 256),
                (CpuIsa::Avx512, _) => (16, 200, 256),
                _ => (8, 204, 256),
            };
            let extra = if cpu.effective_threads() == 2 {
                first_end
            } else {
                0
            };
            assert_eq!(scratch, (end + extra) * lanes * size_of::<f32>());
            // Same shape is reused across transformer layers, then the
            // transition to native single-token attention drops the buffer.
            equal_bits(&out, &run(&query, &mut kv, 128, &cpu));
            assert_eq!(kv.workspace_allocated_bytes(), scratch);
            for step in 256..259 {
                let query = tensor(1, 16, step as u32);
                let actual = run(&query, &mut kv, step, &cpu);
                assert_eq!(kv.workspace_allocated_bytes(), 0);
                let mut control = cache(259, storage);
                equal_bits(&run(&query, &mut control, step, &CpuScalar::new()), &actual);
            }
        }
    }
}

#[test]
fn q8_kv_matches_explicit_decoded_prefix_for_tiles_tails_and_decode() {
    let mut quantized = cache(271, KvStorage::Q8_0);
    let mut control = KvCache::new(1, 271, 8, 128).unwrap();
    control
        .append(
            0,
            &quantized.keys(0).unwrap(),
            &quantized.values(0).unwrap(),
        )
        .unwrap();
    for (start, count) in [
        (0, 1),
        (6, 1),
        (7, 1),
        (8, 1),
        (254, 1),
        (255, 1),
        (256, 1),
        (254, 3),
        (17, 3),
        (143, 26),
        (121, 32),
        (118, 40),
        (108, 41),
        (131, 128),
    ] {
        let query = tensor(count, 16, start as u32 + 100);
        let reference = run(&query, &mut control, start, &backend(CpuIsa::Scalar, true));
        for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
            let before = CpuScalar::gqa_wide_rows();
            let out = run(
                &query,
                &mut quantized,
                start,
                &backend(isa, true).with_threads(2),
            );
            equal_bits(&reference, &out);
            if isa.effective() == isa && CpuIsa::Avx2.effective() == CpuIsa::Avx2 {
                assert!(quantized.decoded_keys.is_empty() && quantized.decoded_values.is_empty());
                let wide = isa == CpuIsa::Avx512 && matches!(count, 32 | 40 | 128);
                assert_eq!(
                    CpuScalar::gqa_wide_rows() - before,
                    if wide { count as u64 } else { 0 }
                );
                let lanes = if wide { 32 } else { 16 };
                assert!(quantized.workspace_allocated_bytes() <= (start + count) * lanes * 4);
            }
            quantized = cache(271, KvStorage::Q8_0);
        }
    }
}

#[test]
#[ignore = "release-only compact versus already expanded KV, excluding append"]
fn q8_direct_gqa_probe() {
    use std::{hint::black_box, time::Instant};
    let mut compact = cache(8192, KvStorage::Q8_0);
    let mut expanded = KvCache::new(1, 8192, 8, 128).unwrap();
    expanded
        .append(0, &compact.keys(0).unwrap(), &compact.values(0).unwrap())
        .unwrap();
    assert_eq!(compact.memory_bytes() * 32, expanded.memory_bytes() * 9);
    assert_eq!(CpuIsa::Avx2.effective(), CpuIsa::Avx2);
    for threads in [1, 2] {
        let cpu = backend(CpuIsa::detect(), true).with_threads(threads);
        for (end, rows) in [(2048, 32), (2048, 1), (8192, 1)] {
            let q = tensor(rows, 16, 71);
            let reference = run(&q, &mut expanded, end - rows, &CpuScalar::new());
            let mut measurements = [vec![], vec![]];
            for round in 0..6 {
                for i in [round % 2, 1 - round % 2] {
                    let kv = if i == 0 { &mut expanded } else { &mut compact };
                    let start = Instant::now();
                    let out = black_box(run(&q, kv, end - rows, &cpu));
                    let elapsed = start.elapsed().as_secs_f64() * 1e6;
                    equal_bits(&reference, &out);
                    if round > 0 {
                        measurements[i].push(elapsed);
                    }
                }
            }
            assert_eq!(
                compact.decoded_keys.capacity() + compact.decoded_values.capacity(),
                0
            );
            for samples in &mut measurements {
                samples.sort_by(f64::total_cmp);
            }
            println!("q8_direct threads={threads} end={end} rows={rows} expanded_us={:.2} compact_us={:.2}",
                     measurements[0][2], measurements[1][2]);
        }
    }
}

#[test]
fn compact_clones_rebuild_workspace_instead_of_copying_decoded_history() {
    let cpu = backend(CpuIsa::Scalar, true);
    for storage in [KvStorage::F16, KvStorage::Q8_0] {
        let mut original = cache(33, storage);
        let q = tensor(1, 16, 91);
        let expected = run(&q, &mut original, 32, &cpu);
        let retained = original.workspace_allocated_bytes();
        assert!(retained >= 2 * 33 * 1024 * 4);
        let mut branch = original.clone();
        assert_eq!(branch.workspace_allocated_bytes(), 0);
        assert_eq!(branch.memory_bytes(), original.memory_bytes());
        original.clear();
        equal_bits(&expected, &run(&q, &mut branch, 32, &cpu));
        assert_eq!(original.workspace_allocated_bytes(), retained);
    }
}

#[test]
fn concurrent_paged_prefixes_detach_only_the_written_tail() {
    use crate::cache::KvValues;
    use std::sync::Arc;
    fn pages(v: &KvValues) -> &[Arc<Vec<f32>>] {
        let KvValues::Paged(p) = v else {
            unreachable!()
        };
        p.blocks()
    }
    for page in [1, 16, 32, 64] {
        for prefix in [page, 2 * page - 1] {
            let max = prefix + 5;
            let mut parent = KvCache::new(1, max, 8, 128).unwrap();
            parent.set_page_tokens(page).unwrap();
            let k = tensor(prefix, 8, 32);
            let v = tensor(prefix, 8, 87);
            parent.append(0, &k, &v).unwrap();
            std::thread::scope(|scope| {
                for id in 0..8 {
                    let parent = &parent;
                    let mut child = parent.clone();
                    let (k, v) = (&k, &v);
                    scope.spawn(move || {
                        let state = |c: &KvCache| c.sequence_length(0).unwrap();
                        let suffix = 1 + id as usize % 5;
                        let sk = tensor(suffix, 8, 101 + id);
                        let sv = tensor(suffix, 8, 501 + id);
                        let query = tensor(1, 16, 123 + id);
                        let mut dense = KvCache::new(1, max, 8, 128).unwrap();
                        dense.append(0, k, v).unwrap();
                        dense.append(0, &sk, &sv).unwrap();
                        child.append(0, &sk, &sv).unwrap();
                        assert_eq!(state(&child), prefix + suffix);
                        assert!(child.allocated_bytes() <= child.capacity_bytes());
                        let (a, b) = (&parent.layers[0], &child.layers[0]);
                        for (x, y) in [(&a.keys, &b.keys), (&a.values, &b.values)] {
                            for (i, (x, y)) in pages(x).iter().zip(pages(y)).enumerate() {
                                assert_eq!(Arc::ptr_eq(x, y), i < prefix / page);
                            }
                        }
                        let pos = prefix + suffix - 1;
                        let expected = run(&query, &mut dense, pos, &backend(CpuIsa::Scalar, true));
                        let actual = run(&query, &mut child, pos, &backend(CpuIsa::detect(), true));
                        equal_bits(&expected, &actual);
                        assert_eq!(child.keys(0).unwrap(), dense.keys(0).unwrap());
                        assert_eq!(child.values(0).unwrap(), dense.values(0).unwrap());
                        child.clear();
                        assert_eq!(child.allocated_bytes(), 0);
                    });
                }
            });
            assert_eq!(parent.keys(0).unwrap(), k);
            assert_eq!(parent.values(0).unwrap(), v);
            for v in [&parent.layers[0].keys, &parent.layers[0].values] {
                assert!(pages(v).iter().all(|page| Arc::strong_count(page) == 1));
            }
        }
    }
}

#[test]
fn dense_attention_matches_scalar_across_head_layouts_storage_and_offsets() {
    for (heads, kv_heads, d, rows, start) in [
        (8, 8, 64, 1, 6),
        (8, 8, 64, 1, 7),
        (9, 3, 64, 7, 3),
        (8, 1, 128, 4, 7),
        (32, 8, 128, 1, 70),
        (16, 4, 64, 9, 21),
        (3, 1, 256, 13, 15),
        (4, 2, 96, 6, 129),
    ] {
        let q = dense_tensor(rows, heads, d, 27);
        let len = rows + start + 3;
        for storage in [KvStorage::F32, KvStorage::F16, KvStorage::Q8_0] {
            let mut kv = KvCache::new(1, len, kv_heads, d).unwrap();
            kv.set_storage(storage).unwrap();
            kv.append(
                0,
                &dense_tensor(len, kv_heads, d, 54),
                &dense_tensor(len, kv_heads, d, 19),
            )
            .unwrap();
            let run = |kv: &mut KvCache, isa| {
                gqa_attention(&q, kv, 0, heads, kv_heads, d, start, &backend(isa, true)).unwrap()
            };
            let before = CpuScalar::gqa_dense_rows();
            let expected = run(&mut kv, CpuIsa::Scalar);
            assert_eq!(before, CpuScalar::gqa_dense_rows());
            for isa in [CpuIsa::Avx2, CpuIsa::Avx512, CpuIsa::Neon] {
                let before = CpuScalar::gqa_dense_rows();
                equal_bits(&expected, &run(&mut kv, isa));
                let hit = matches!(isa.effective(), CpuIsa::Avx2 | CpuIsa::Avx512)
                    && CpuIsa::Avx2.effective() == CpuIsa::Avx2
                    && d != 96
                    && start + rows >= 8;
                assert_eq!(
                    CpuScalar::gqa_dense_rows().wrapping_sub(before),
                    if hit { rows as u64 } else { 0 }
                );
                assert!(kv.attention_scores.capacity() <= 4 * len);
                assert_eq!(kv.sequence_length(0).unwrap(), len);
            }
        }
    }
}

#[test]
fn dense_attention_masks_nonfinite_future_keys_and_values_inside_tiles() {
    let mut kv = KvCache::new(1, 10, 1, 64).unwrap();
    let finite = Tensor::from_f32(vec![7, 1, 64], vec![1.; 7 * 64]).unwrap();
    let nan = Tensor::from_f32(vec![3, 1, 64], vec![f32::NAN; 3 * 64]).unwrap();
    kv.append(0, &finite, &finite).unwrap();
    kv.append(0, &nan, &nan).unwrap();
    let q = dense_tensor(4, 1, 64, 82);
    let result = gqa_attention(
        &q,
        &mut kv,
        0,
        1,
        1,
        64,
        4,
        &backend(CpuIsa::detect(), false),
    )
    .unwrap();
    let (visible, last) = result.as_f32().unwrap().split_at(3 * 64);
    assert!(visible.iter().all(|x| (*x - 1.).abs() < 1e-6));
    assert!(last.iter().all(|x| x.is_nan()));
    assert_eq!(kv.attention_scores.capacity(), 0);
}

#[test]
#[ignore = "release-only one-layer paired dense attention probe"]
fn dense_attention_probe() {
    use std::{hint::black_box, time::Instant};
    assert_eq!(CpuIsa::Avx2.effective(), CpuIsa::Avx2);
    for (heads, kv_heads, d) in [(8, 8, 64), (9, 3, 64), (32, 8, 128), (8, 1, 256)] {
        for (rows, end) in [(1, 1024), (26, 26), (128, 256)] {
            let q = dense_tensor(rows, heads, d, 61);
            let mut kv = KvCache::new(1, end, kv_heads, d).unwrap();
            kv.append(
                0,
                &dense_tensor(end, kv_heads, d, 17),
                &dense_tensor(end, kv_heads, d, 35),
            )
            .unwrap();
            let mut run = |isa| {
                gqa_attention(
                    &q,
                    &mut kv,
                    0,
                    heads,
                    kv_heads,
                    d,
                    end - rows,
                    &backend(isa, true),
                )
                .unwrap()
            };
            let cpus = [CpuIsa::Scalar, CpuIsa::Avx2];
            let expected = run(cpus[0]);
            equal_bits(&expected, &run(cpus[1]));
            let mut times = [Vec::with_capacity(9), Vec::with_capacity(9)];
            for pair in 0..9 {
                for side in [pair % 2, 1 - pair % 2] {
                    let t = Instant::now();
                    let result = black_box(run(cpus[side]));
                    times[side].push(t.elapsed().as_secs_f64() * 1e3);
                    equal_bits(&expected, &result);
                }
            }
            for t in &mut times {
                t.sort_by(f64::total_cmp);
            }
            println!(
                "{heads}/{kv_heads}/{d} {rows}/{end} scalar={:.4} avx2={:.4} ratio={:.3}",
                times[0][4],
                times[1][4],
                times[1][4] / times[0][4]
            );
        }
    }
}

#[test]
fn online_prefill_keeps_tail_strict_and_needs_no_score_workspace_for_complete_tiles() {
    assert!(backend(CpuIsa::Scalar, true)
        .with_online_attention()
        .is_err());
    for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
        let cpu = backend(isa, true);
        #[cfg(target_arch = "x86_64")]
        let supported = isa.effective() == isa
            && (isa == CpuIsa::Avx512 || std::arch::is_x86_feature_detected!("fma"));
        #[cfg(not(target_arch = "x86_64"))]
        let supported = false;
        if supported {
            check_online_tiles(cpu);
        } else {
            assert!(cpu.with_online_attention().is_err());
        }
    }
}

fn check_online_tiles(cpu: CpuScalar) {
    let online = cpu.with_online_attention().unwrap();
    for (start, n) in [(0, 8), (0, 26), (117, 19), (1920, 128)] {
        let q = tensor(n, 16, 134);
        let mut kv = cache(start + n + 1, KvStorage::F32);
        let before = CpuScalar::gqa_online_rows();
        let strict = CpuScalar::gqa_prefill_rows();
        let single = run(&q, &mut kv, start, &online);
        let dual = run(&q, &mut kv, start, &online.with_threads(2));
        equal_bits(&single, &dual);
        if n % 8 == 0 {
            assert_eq!(kv.workspace_allocated_bytes(), 0);
        }
        let done = n / 8 * 8;
        assert_eq!(CpuScalar::gqa_prefill_rows(), strict);
        assert_eq!(
            CpuScalar::gqa_online_rows().wrapping_sub(before),
            2 * done as u64
        );
        let expected = run(&q, &mut kv, start, &cpu);
        assert_eq!(
            CpuScalar::gqa_online_rows().wrapping_sub(before),
            2 * done as u64
        );
        for (i, (a, b)) in expected
            .as_f32()
            .unwrap()
            .iter()
            .zip(single.as_f32().unwrap())
            .enumerate()
        {
            if i < done * 2048 {
                assert!((a - b).abs() < 2e-5, "{a} vs {b}");
            } else {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }
    for storage in [KvStorage::F16, KvStorage::Q8_0] {
        let mut kv = cache(128, storage);
        let q = tensor(16, 16, 134);
        let before = CpuScalar::gqa_online_rows();
        equal_bits(
            &run(&q, &mut kv, 112, &cpu),
            &run(&q, &mut kv, 112, &online),
        );
        assert_eq!(CpuScalar::gqa_online_rows(), before);
    }
}

#[test]
#[ignore = "AVX-512F, random F32 KV through 32K, no online heap score buffer"]
fn long_online_prefill_4k_to_32k() {
    let cpu = backend(CpuIsa::Avx512, true).with_threads(2);
    let online = cpu.with_online_attention().unwrap();
    // Exercise the grouped kernel on both workers.
    const ROWS: usize = 128;
    let q = tensor(ROWS, 16, 23);
    let k = tensor(32768, 8, 46);
    let v = tensor(32768, 8, 136);
    for end in [4096, 8192, 16384, 32768] {
        let input = || GqaPrefill {
            queries: q.as_f32().unwrap(),
            keys: k.as_f32().unwrap(),
            values: v.as_f32().unwrap(),
            query_heads: 16,
            key_value_heads: 8,
            head_dim: 128,
            start_position: end - ROWS,
        };
        let mut output = vec![0.; ROWS * 2048];
        let mut reference = output.clone();
        let mut scores = Vec::new();
        let before = CpuScalar::gqa_online_rows();
        assert_eq!(
            online
                .gqa_prefill_with_scratch(input(), &mut output, &mut scores)
                .unwrap(),
            ROWS
        );
        assert_eq!(
            CpuScalar::gqa_online_rows().wrapping_sub(before),
            ROWS as u64
        );
        assert_eq!(scores.capacity(), 0);
        assert_eq!(
            cpu.gqa_prefill_with_scratch(input(), &mut reference, &mut scores)
                .unwrap(),
            ROWS
        );
        let mut max = 0f32;
        for (&a, &b) in output.iter().zip(&reference) {
            let err = (a - b).abs();
            assert!(err < 2e-5);
            max = max.max(err);
        }
        eprintln!(
            "end={end} max_abs={max:e} ordered_score_bytes={} online_score_bytes=0",
            scores.len() * 4
        );
    }
}
