use super::{CpuIsa, CpuRuntimeConfig, CpuScalar};
use quantinfer_core::{
    Q4KBlock, Q4_0Block, Q5KBlock, Q6KBlock, Q8_0Block, QuantizedTensor, QuantizedTensor4,
    QuantizedTensorQ4K, QuantizedTensorQ5K, QuantizedTensorQ6K, Tensor,
};
use quantinfer_kernel::KernelBackend;

#[cfg(feature = "simd")]
#[test]
fn grouped_gqa_counts_only_visible_f32_decode_rows() {
    use quantinfer_kernel::GqaPrefill;
    let mut kv = vec![0.25; 1025 * 1024];
    kv[1024 * 1024..].fill(f32::NAN);
    for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
        if isa.effective() != isa || CpuIsa::Avx2.effective() != CpuIsa::Avx2 {
            continue;
        }
        for threads in [1, 2] {
            let cpu = CpuScalar::with_config(CpuRuntimeConfig {
                isa,
                threads,
                workspace_reuse: true,
            });
            let input = GqaPrefill {
                queries: &[0.; 2048],
                keys: &kv,
                values: &kv,
                query_heads: 16,
                key_value_heads: 8,
                head_dim: 128,
                start_position: 1023,
            };
            let before = CpuScalar::gqa_grouped_decode_rows();
            let mut dst = [f32::NAN; 2048];
            assert!(cpu
                .gqa_decode(
                    GqaPrefill {
                        start_position: 1022,
                        ..input
                    },
                    &mut dst
                )
                .unwrap());
            assert_eq!(CpuScalar::gqa_grouped_decode_rows(), before);
            assert!(cpu.gqa_decode(input, &mut dst).unwrap());
            assert_eq!(CpuScalar::gqa_grouped_decode_rows() - before, 1);
            assert_eq!(dst, [0.25; 2048]);
            assert!(cpu
                .gqa_decode(
                    GqaPrefill {
                        start_position: 1025,
                        ..input
                    },
                    &mut dst
                )
                .is_err());
            assert_eq!(CpuScalar::gqa_grouped_decode_rows() - before, 1);
        }
    }
}

/// Opt-in measurement of the actual K output-row kernels. Save every output bit
/// when comparing revisions; timings alone cannot establish a safe optimization.
#[test]
#[ignore = "manual release-mode K output-row measurement"]
fn k_output_rows_kernel_probe() {
    use std::io::Write;
    use std::time::Instant;
    let (inner, outputs) = (1024, 1024);
    let (q4, q5, q6) = k_weight_fixture(inner, outputs);
    let mut bits = std::fs::File::create(
        std::env::var("QUANTINFER_K_PROBE_OUTPUT").expect("set output bit archive path"),
    )
    .unwrap();
    let isa = match std::env::var("QUANTINFER_K_PROBE_ISA").as_deref() {
        Ok("avx512") => CpuIsa::Avx512,
        Ok("scalar") => CpuIsa::Scalar,
        Ok("avx2") | Err(_) => CpuIsa::Avx2,
        Ok(name) => panic!("unexpected ISA {name}"),
    };
    assert_eq!(isa.effective(), isa);
    let layout =
        std::env::var("QUANTINFER_K_PROBE_LAYOUT").unwrap_or_else(|_| "output_rows".to_string());
    assert!(matches!(layout.as_str(), "native" | "output_rows"));
    let decode = std::env::var("QUANTINFER_K_PROBE_DECODE").as_deref() == Ok("1");
    let samples = if decode { 31 } else { 3 };
    for rows in [1, 26, 256] {
        if decode && rows != 1 {
            continue;
        }
        let lhs = Tensor::from_f32(
            vec![rows, inner],
            (0..rows * inner)
                .map(|i| (i % 31) as f32 / 17.0 - 0.9)
                .collect(),
        )
        .unwrap();
        for threads in [1, 2] {
            let backend = CpuScalar::with_config(CpuRuntimeConfig {
                isa,
                threads,
                workspace_reuse: true,
            });
            for kind in 0..3 {
                let run = || match (layout.as_str(), kind) {
                    ("native", 0) => backend.matmul_q4_k(&lhs, &q4).unwrap(),
                    ("native", 1) => backend.matmul_q5_k(&lhs, &q5).unwrap(),
                    ("native", _) => backend.matmul_q6_k(&lhs, &q6).unwrap(),
                    (_, 0) => backend.matmul_q4_k_output_rows(&lhs, &q4).unwrap(),
                    (_, 1) => backend.matmul_q5_k_output_rows(&lhs, &q5).unwrap(),
                    _ => backend.matmul_q6_k_output_rows(&lhs, &q6).unwrap(),
                };
                let expected = run();
                for &value in expected.as_f32().unwrap() {
                    bits.write_all(&value.to_bits().to_le_bytes()).unwrap();
                }
                for sample in 0..samples {
                    let start = Instant::now();
                    let actual = std::hint::black_box(run());
                    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
                    assert_eq!(actual, expected);
                    println!(
                        "{{\"kind\":\"q{}_k\",\"layout\":\"{layout}\",\"rows\":{rows},\"inner\":{inner},\"outputs\":{outputs},\"threads\":{threads},\"effective_threads\":{},\"effective_isa\":\"{:?}\",\"sample\":{sample},\"elapsed_ms\":{elapsed_ms}}}",
                        kind + 4,
                        backend.effective_threads(),
                        backend.config().isa.effective(),
                    );
                }
            }
        }
    }
}

#[cfg(feature = "simd")]
#[test]
fn native_k_single_row_keeps_order_across_partial_worker_tiles() {
    let inner = 257;
    let x = Tensor::from_f32(
        vec![1, inner],
        (0..inner)
            .map(|i| ((i * 41 % 89) as f32 - 44.) / 23.)
            .collect(),
    )
    .unwrap();
    for n in [256, 3 * 256, 9 * 256] {
        let (q4, q5, q6) = k_weight_fixture(inner, n);
        let project = |cpu: CpuScalar| {
            [
                cpu.matmul_q4_k(&x, &q4).unwrap(),
                cpu.matmul_q5_k(&x, &q5).unwrap(),
                cpu.matmul_q6_k(&x, &q6).unwrap(),
            ]
        };
        let expected = project(CpuScalar::new());
        for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
            for threads in [1, 2, 4] {
                let cpu = CpuScalar::with_config(CpuRuntimeConfig {
                    isa,
                    threads,
                    workspace_reuse: true,
                });
                for (a, b) in project(cpu).iter().zip(&expected) {
                    assert_eq!(a.shape(), b.shape());
                    assert!(
                        a.as_f32()
                            .unwrap()
                            .iter()
                            .zip(b.as_f32().unwrap())
                            .all(|(u, v)| u.to_bits() == v.to_bits()),
                        "isa={isa:?} threads={threads} n={n}"
                    );
                }
            }
        }
    }
}

#[test]
fn k_prefill_reuses_decoding_without_changing_order_or_worker_tails() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let (inner, outputs) = (768, 5);
    let weights: Vec<_> = (0..outputs * inner)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 13.0)
        .collect();
    for rows in [1, 2, 3, 4, 5, 7, 9, 17] {
        let input: Vec<_> = (0..rows * inner)
            .map(|i| ((i * 19 % 71) as f32 - 35.0) / 17.0)
            .collect();
        let mut expected = vec![0.0_f32; rows * outputs];
        for row in 0..rows {
            for output in 0..outputs {
                for k in 0..inner {
                    expected[row * outputs + output] +=
                        input[row * inner + k] * weights[output * inner + k];
                }
            }
        }
        let lhs = Tensor::from_f32(vec![rows, inner], input).unwrap();
        let shape = quantinfer_core::Shape::new(vec![inner, outputs]).unwrap();
        for threads in [1, 2, 4, 16] {
            for isa in [CpuIsa::Scalar, CpuIsa::Avx2, CpuIsa::Avx512] {
                let calls = AtomicUsize::new(0);
                let backend = CpuScalar::with_config(CpuRuntimeConfig {
                    isa,
                    threads,
                    workspace_reuse: true,
                });
                let actual = backend
                    .matmul_output_rows_k(
                        &lhs,
                        &shape,
                        weights.as_chunks::<256>().0,
                        256,
                        #[cfg(feature = "simd")]
                        None,
                        |b, decoded| {
                            calls.fetch_add(1, Ordering::Relaxed);
                            decoded.copy_from_slice(&weights[b * 256..(b + 1) * 256]);
                        },
                    )
                    .unwrap();
                let bits = |values: &[f32]| values.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(actual.as_f32().unwrap()), bits(&expected));
                assert_eq!(
                    calls.load(Ordering::Relaxed),
                    (if rows < 4 { rows } else { rows.div_ceil(4) }) * outputs * inner / 256,
                    "rows={rows}, threads={threads}, isa={isa:?}"
                );
            }
        }
    }
}

#[cfg(feature = "simd")]
#[test]
fn ordered_k_decode_matches_scalar_for_full_groups_and_tails() {
    for (k, n) in [(256, 16), (512, 32), (768, 40), (1024, 48), (1024, 64)] {
        let (a, b, c) = k_weight_fixture(k, n);
        let x = Tensor::from_f32(
            vec![1, k],
            (0..k)
                .map(|i| ((i * 37 + 5) % 113) as f32 / 31. - 2.)
                .collect(),
        )
        .unwrap();
        let project = |cpu: &CpuScalar| {
            [
                cpu.matmul_q4_k_output_rows(&x, &a).unwrap(),
                cpu.matmul_q5_k_output_rows(&x, &b).unwrap(),
                cpu.matmul_q6_k_output_rows(&x, &c).unwrap(),
            ]
        };
        let expected = project(&CpuScalar::new());
        for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
            if isa.effective() != isa {
                continue;
            }
            for threads in [1, 2, 4] {
                let cpu = CpuScalar::with_config(CpuRuntimeConfig {
                    isa,
                    threads,
                    workspace_reuse: true,
                });
                for (actual, want) in project(&cpu).iter().zip(&expected) {
                    assert_eq!(actual.shape(), want.shape());
                    let bits = |t: &Tensor| {
                        t.as_f32()
                            .unwrap()
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>()
                    };
                    assert_eq!(
                        bits(actual),
                        bits(want),
                        "{k}x{n} {isa:?} {threads} threads"
                    );
                }
            }
        }
    }
}

#[cfg(feature = "simd")]
#[test]
fn ordered_k_tiles_reuse_one_decode_per_group_and_match_scalar() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let (k, n) = (768, 24);
    let shape = quantinfer_core::Shape::new(vec![k, n]).unwrap();
    let (a, b, c) = k_weight_fixture(k, n);
    let scalar = CpuScalar::new();
    let project = |cpu: &CpuScalar, input: &Tensor| {
        [
            cpu.matmul_q4_k_output_rows(input, &a).unwrap(),
            cpu.matmul_q5_k_output_rows(input, &b).unwrap(),
            cpu.matmul_q6_k_output_rows(input, &c).unwrap(),
        ]
    };
    for m in [
        1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 23, 24, 25, 26, 31, 32, 33, 40, 48, 49, 56, 57, 64, 67,
        128,
    ] {
        let x = Tensor::from_f32(
            vec![m, k],
            (0..m * k)
                .map(|i| ((i * 73 + 11) % 101) as f32 / 43. - 1.)
                .collect(),
        )
        .unwrap();
        let expected = project(&scalar, &x);
        for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
            if isa.effective() != isa {
                continue;
            }
            for threads in [1, 2, 4] {
                let cpu = CpuScalar::with_config(CpuRuntimeConfig {
                    isa,
                    threads,
                    workspace_reuse: true,
                });
                let before = CpuScalar::ordered_k_tile_rows();
                for (got, want) in project(&cpu, &x).iter().zip(&expected) {
                    assert_eq!(got.shape(), want.shape());
                    assert!(
                        got.as_f32()
                            .unwrap()
                            .iter()
                            .zip(want.as_f32().unwrap())
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{m} rows, {isa:?}, {threads} threads"
                    );
                }
                let chunk = m.div_ceil(4).div_ceil(cpu.effective_threads()) * 4;
                let tiled: usize = (0..m)
                    .step_by(chunk)
                    .map(|start| (m - start).min(chunk))
                    .filter(|&count| count >= 8)
                    .sum();
                assert_eq!(
                    CpuScalar::ordered_k_tile_rows().wrapping_sub(before),
                    (3 * tiled) as u64,
                    "{m} rows, {isa:?}, {threads} threads"
                );
                if threads == 1 && m >= 8 {
                    let calls = AtomicUsize::new(0);
                    cpu.matmul_output_rows_k(&x, &shape, a.blocks(), 256, None, |block, out| {
                        calls.fetch_add(1, Ordering::Relaxed);
                        super::k_blocks::q4(&a.blocks()[block], out);
                    })
                    .unwrap();
                    assert_eq!(calls.load(Ordering::Relaxed), m.div_ceil(32) * n * k / 256);
                }
            }
        }
    }
}

#[test]
fn shared_transpose_matmul_preserves_reductions_without_materializing_the_head() {
    for (inner, columns) in [(17, 37), (256, 1033), (256, 1040), (1024, 1032)] {
        let values: Vec<_> = (0..inner * columns)
            .map(|i| (i % 43) as f32 / 19.0 - 1.1)
            .collect();
        let mut table = Tensor::from_f32(vec![columns, inner], values.clone()).unwrap();
        let transpose = table.shared_transpose_f32().unwrap();
        let mut reordered = vec![0.0; values.len()];
        for r in 0..inner {
            for c in 0..columns {
                reordered[r * columns + c] = values[c * inner + r];
            }
        }
        let reference = Tensor::from_f32(vec![inner, columns], reordered).unwrap();
        for rows in [1, 5] {
            let lhs = Tensor::from_f32(
                vec![rows, inner],
                (0..rows * inner)
                    .map(|i| (i % 29) as f32 / 17.0 - 0.7)
                    .collect(),
            )
            .unwrap();
            let expected = CpuScalar::new().matmul(&lhs, &reference).unwrap();
            for isa in [CpuIsa::Scalar, CpuIsa::Avx2, CpuIsa::Avx512] {
                let backend = CpuScalar::with_config(CpuRuntimeConfig {
                    isa,
                    threads: 4,
                    workspace_reuse: true,
                });
                let before = CpuScalar::gemv_calls().1;
                let actual = backend.matmul(&lhs, &transpose).unwrap();
                assert_eq!(actual, expected);
                assert!(actual
                    .as_f32()
                    .unwrap()
                    .iter()
                    .zip(expected.as_f32().unwrap())
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
                let hit = rows == 1
                    && columns % 8 == 0
                    && isa != CpuIsa::Scalar
                    && isa.effective() == isa
                    && CpuIsa::Avx2.effective() == CpuIsa::Avx2;
                assert_eq!(
                    CpuScalar::gemv_calls().1.wrapping_sub(before),
                    u64::from(hit)
                );
                assert!(transpose.shared_transpose_source_f32().is_some());
            }
        }
    }
}

#[test]
fn decode_partitions_outputs_and_reuses_the_worker_pool() {
    use std::collections::HashSet;
    use std::sync::{Arc, Mutex};
    let backend = CpuScalar::with_config(CpuRuntimeConfig {
        threads: 4,
        ..CpuScalar::new().config()
    });
    let first = backend.worker_pool().unwrap();
    assert!(Arc::ptr_eq(&first, &backend.worker_pool().unwrap()));
    let workers: HashSet<_> = first
        .broadcast(|_| std::thread::current().id())
        .into_iter()
        .collect();
    assert_eq!(workers.len(), backend.effective_threads());
    let observed = Mutex::new(HashSet::new());
    let inner = 2048;
    let columns = 2051;
    let output = backend
        .matmul_rows_accumulate(
            &vec![0.25; inner],
            1,
            inner,
            columns,
            |output, index, left, start| {
                if index == 0 {
                    observed.lock().unwrap().insert((
                        start,
                        output.len(),
                        std::thread::current().id(),
                    ));
                }
                for value in output {
                    *value += left;
                }
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(output, vec![512.0; columns]);
    let mut observed: Vec<_> = observed.into_inner().unwrap().into_iter().collect();
    observed.sort_by_key(|(start, _, _)| *start);
    let mut covered = 0;
    for (start, length, _) in &observed {
        assert_eq!(*start, covered);
        assert!(*length <= 256);
        covered += length;
    }
    assert_eq!(covered, columns);
    assert!(observed.len() > 1);
    // Rayon may let one worker finish short tasks before others wake up.
    // Assert pool dispatch and independent partitions, not scheduling timing.
    if backend.effective_threads() > 1 {
        assert!(observed
            .iter()
            .all(|(_, _, worker)| workers.contains(worker)));
    } else {
        assert!(observed
            .iter()
            .all(|(_, _, worker)| *worker == std::thread::current().id()));
    }
}

#[test]
fn tiled_f32_prefill_and_decode_match_independent_reductions() {
    for rows in [1, 7] {
        let (inner, columns) = (35, 1033);
        let lhs: Vec<_> = (0..rows * inner)
            .map(|i| (i % 37) as f32 / 19.0 - 0.7)
            .collect();
        let rhs: Vec<_> = (0..inner * columns)
            .map(|i| (i % 61) as f32 / 23.0 - 1.1)
            .collect();
        let mut expected = vec![0.0; rows * columns];
        for row in 0..rows {
            for column in 0..columns {
                for k in 0..inner {
                    expected[row * columns + column] +=
                        lhs[row * inner + k] * rhs[k * columns + column];
                }
            }
        }
        let lhs = Tensor::from_f32(vec![rows, inner], lhs).unwrap();
        let rhs = Tensor::from_f32(vec![inner, columns], rhs).unwrap();
        for isa in [CpuIsa::Scalar, CpuIsa::Avx2, CpuIsa::Avx512] {
            let backend = CpuScalar::with_config(CpuRuntimeConfig {
                isa,
                threads: 4,
                workspace_reuse: true,
            });
            assert_eq!(
                backend.matmul(&lhs, &rhs).unwrap().as_f32().unwrap(),
                expected
            );
        }
    }
}

#[test]
fn bounded_k_block_decoding_and_both_matrix_layouts_match_element_oracles() {
    let scalar = CpuScalar::new();
    let shape = vec![512, 37];
    let blocks = 512 * 37 / 256;
    let q4 = QuantizedTensorQ4K::from_blocks(
        shape.clone(),
        (0..blocks)
            .map(|b| Q4KBlock {
                scale: 0.003 + b as f32 * 0.0001,
                min_scale: -0.002,
                scales: std::array::from_fn(|i| (b * 19 + i * 31) as u8),
                values: std::array::from_fn(|i| (b * 7 + i * 37) as u8),
            })
            .collect(),
    )
    .unwrap();
    let q5 = QuantizedTensorQ5K::from_blocks(
        shape.clone(),
        (0..blocks)
            .map(|b| Q5KBlock {
                scale: -0.0017,
                min_scale: 0.0021,
                scales: std::array::from_fn(|i| (b * 7 + i * 43) as u8),
                high_bits: std::array::from_fn(|i| (b * 17 + i * 23) as u8),
                values: std::array::from_fn(|i| (b * 13 + i * 19) as u8),
            })
            .collect(),
    )
    .unwrap();
    let q6 = QuantizedTensorQ6K::from_blocks(
        shape,
        (0..blocks)
            .map(|b| Q6KBlock {
                scale: 0.0011,
                scales: std::array::from_fn(|i| (b * 11 + i * 17) as i8),
                high_bits: std::array::from_fn(|i| (b * 7 + i * 31) as u8),
                low_bits: std::array::from_fn(|i| (b * 23 + i * 19) as u8),
            })
            .collect(),
    )
    .unwrap();
    for b in 0..blocks {
        let mut decoded = [[0.0; 256]; 3];
        super::k_blocks::q4(&q4.blocks()[b], &mut decoded[0]);
        super::k_blocks::q5(&q5.blocks()[b], &mut decoded[1]);
        super::k_blocks::q6(&q6.blocks()[b], &mut decoded[2]);
        #[cfg(feature = "simd")]
        for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
            use quantinfer_backend_cpu_simd::KDecoder;
            let backend = CpuScalar::with_config(CpuRuntimeConfig {
                isa,
                threads: 1,
                workspace_reuse: true,
            });
            let Some(target) = backend.float_isa() else {
                continue;
            };
            if isa.effective() != isa || CpuIsa::Avx2.effective() != CpuIsa::Avx2 {
                continue;
            }
            let mut values = [[f32::NAN; 256]; 3];
            KDecoder::q4(target)
                .unwrap()
                .decode(&q4.blocks()[b], &mut values[0]);
            KDecoder::q5(target)
                .unwrap()
                .decode(&q5.blocks()[b], &mut values[1]);
            KDecoder::q6(target)
                .unwrap()
                .decode(&q6.blocks()[b], &mut values[2]);
            for (row, reference) in values.iter().zip(&decoded) {
                assert_eq!(
                    row.map(f32::to_bits),
                    reference.map(f32::to_bits),
                    "{isa:?} block={b}"
                );
            }
        }
        for (i, &value) in decoded[0].iter().enumerate() {
            assert_eq!(
                value,
                scalar.quantized_value_q4_k(&q4, b * 256 + i).unwrap()
            );
            assert_eq!(
                decoded[1][i],
                scalar.quantized_value_q5_k(&q5, b * 256 + i).unwrap()
            );
            assert_eq!(
                decoded[2][i],
                scalar.quantized_value_q6_k(&q6, b * 256 + i).unwrap()
            );
        }
    }
    for rows in [1, 7] {
        let lhs = Tensor::from_f32(
            vec![rows, 512],
            (0..rows * 512)
                .map(|i| (i % 31) as f32 / 17.0 - 0.9)
                .collect(),
        )
        .unwrap();
        for output_rows in [false, true] {
            let value = |kind: usize, i| {
                match kind {
                    0 => scalar.quantized_value_q4_k(&q4, i),
                    1 => scalar.quantized_value_q5_k(&q5, i),
                    _ => scalar.quantized_value_q6_k(&q6, i),
                }
                .unwrap()
            };
            let mut expected = [
                vec![0.0; rows * 37],
                vec![0.0; rows * 37],
                vec![0.0; rows * 37],
            ];
            for (kind, output) in expected.iter_mut().enumerate() {
                for row in 0..rows {
                    for column in 0..37 {
                        for k in 0..512 {
                            output[row * 37 + column] += lhs.as_f32().unwrap()[row * 512 + k]
                                * value(
                                    kind,
                                    if output_rows {
                                        column * 512 + k
                                    } else {
                                        k * 37 + column
                                    },
                                );
                        }
                    }
                }
            }
            for isa in [CpuIsa::Scalar, CpuIsa::Avx2, CpuIsa::Avx512] {
                let backend = CpuScalar::with_config(CpuRuntimeConfig {
                    isa,
                    threads: 4,
                    workspace_reuse: true,
                });
                let actual = if output_rows {
                    [
                        backend.matmul_q4_k_output_rows(&lhs, &q4).unwrap(),
                        backend.matmul_q5_k_output_rows(&lhs, &q5).unwrap(),
                        backend.matmul_q6_k_output_rows(&lhs, &q6).unwrap(),
                    ]
                } else {
                    [
                        backend.matmul_q4_k(&lhs, &q4).unwrap(),
                        backend.matmul_q5_k(&lhs, &q5).unwrap(),
                        backend.matmul_q6_k(&lhs, &q6).unwrap(),
                    ]
                };
                for (a, e) in actual.iter().zip(&expected) {
                    let simd_output = output_rows && {
                        #[cfg(feature = "simd")]
                        {
                            isa.decoded_k_dot().is_some()
                        }
                        #[cfg(not(feature = "simd"))]
                        {
                            false
                        }
                    };
                    if simd_output {
                        assert_eq!(
                            backend.kernel_info(quantinfer_core::DType::Q4_K, true).name,
                            "decoded_k_output_dot"
                        );
                    }
                    assert_eq!(a.as_f32().unwrap(), e, "{isa:?}, output_rows={output_rows}");
                }
            }
        }
    }
}

#[test]
fn tiled_native_quantized_matmul_preserves_layouts_and_channel_tails() {
    // 288 columns crosses a tile boundary. 37 columns makes most RHS rows
    // unaligned to the 32-code blocks and exercises partial-block updates.
    for columns in [37, 288] {
        for rows in [1, 7] {
            let inner = 256;
            let lhs = Tensor::from_f32(
                vec![rows, inner],
                (0..rows * inner)
                    .map(|i| (i % 43) as f32 / 17.0 - 1.1)
                    .collect(),
            )
            .unwrap();
            let q8 = QuantizedTensor::from_blocks(
                vec![inner, columns],
                (0..inner * columns / 32)
                    .map(|b| Q8_0Block {
                        scale: 0.03 + (b % 7) as f32 / 100.0,
                        values: std::array::from_fn(|i| ((i + b) % 255) as i16 as i8),
                    })
                    .collect(),
            )
            .unwrap();
            let q4 = QuantizedTensor4::from_blocks(
                vec![inner, columns],
                (0..inner * columns / 32)
                    .map(|b| Q4_0Block {
                        scale: -0.13 + (b % 5) as f32 / 70.0,
                        values: std::array::from_fn(|i| ((i + b) % 16) as u8),
                    })
                    .collect(),
            )
            .unwrap();
            let packed = quantinfer_core::PackedQuantizedTensor4::from_blocks(
                q4.shape().clone(),
                q4.blocks()
                    .iter()
                    .map(|block| quantinfer_core::PackedQ4_0Block {
                        scale: block.scale,
                        values: std::array::from_fn(|i| {
                            block.values[i] | (block.values[i + 16] << 4)
                        }),
                    })
                    .collect(),
            )
            .unwrap();
            assert_eq!(packed.allocated_bytes(), packed.blocks().len() * 20);
            let reference = CpuScalar::new();
            let expected = [
                reference.matmul_q8_0(&lhs, &q8).unwrap(),
                reference.matmul_q4_0(&lhs, &q4).unwrap(),
            ];
            for isa in [CpuIsa::Scalar, CpuIsa::Avx2, CpuIsa::Avx512, CpuIsa::Neon] {
                let backend = CpuScalar::with_config(CpuRuntimeConfig {
                    isa,
                    threads: 4,
                    workspace_reuse: true,
                });
                let actual = [
                    backend.matmul_q8_0(&lhs, &q8).unwrap(),
                    backend.matmul_q4_0(&lhs, &q4).unwrap(),
                ];
                for (actual, expected) in actual.iter().zip(&expected) {
                    assert_eq!(
                        actual.as_f32().unwrap(),
                        expected.as_f32().unwrap(),
                        "{isa:?} {rows}x{columns}"
                    );
                }
                assert_eq!(
                    backend
                        .matmul_q4_0_packed(&lhs, &packed)
                        .unwrap()
                        .as_f32()
                        .unwrap(),
                    expected[1].as_f32().unwrap()
                );
                let unpacked_rows = backend.matmul_q4_0_output_rows(&lhs, &q4).unwrap();
                assert_eq!(
                    backend
                        .matmul_q4_0_packed_output_rows(&lhs, &packed)
                        .unwrap(),
                    unpacked_rows
                );
            }
        }
    }
}

#[test]
fn x86_output_row_quantized_blocks_are_bit_exact_across_storage_and_isa() {
    let (rows, inner, columns) = (7, 96, 73);
    let input = Tensor::from_f32(
        vec![rows, inner],
        (0..rows * inner)
            .map(|i| ((i * 29 % 137) as f32 - 68.) / 19.)
            .collect(),
    )
    .unwrap();
    let scales = [0.03125_f32, -0.25, 1., 0.0009765625];
    let q4 = QuantizedTensor4::from_blocks(
        vec![inner, columns],
        (0..columns * 3)
            .map(|i| Q4_0Block {
                scale: scales[i % 4],
                values: std::array::from_fn(|j| ((i * 7 + j * 11) % 16) as u8),
            })
            .collect(),
    )
    .unwrap();
    let q8 = QuantizedTensor::from_blocks(
        vec![inner, columns],
        (0..columns * 3)
            .map(|i| Q8_0Block {
                scale: scales[i % 4],
                values: std::array::from_fn(|j| ((i * 17 + j * 23) % 256) as u8 as i8),
            })
            .collect(),
    )
    .unwrap();
    let packed = quantinfer_core::PackedQuantizedTensor4::from_blocks(
        q4.shape().clone(),
        q4.blocks()
            .iter()
            .map(|b| quantinfer_core::PackedQ4_0Block {
                scale: b.scale,
                values: std::array::from_fn(|i| b.values[i] | (b.values[i + 16] << 4)),
            })
            .collect(),
    )
    .unwrap();
    let scalar = CpuScalar::new();
    let expected4 = scalar.matmul_q4_0_output_rows(&input, &q4).unwrap();
    let expected8 = scalar.matmul_q8_0_output_rows(&input, &q8).unwrap();
    for isa in [CpuIsa::Scalar, CpuIsa::Avx2, CpuIsa::Avx512] {
        for threads in [1, 4] {
            let backend = CpuScalar::with_config(CpuRuntimeConfig {
                isa,
                threads,
                workspace_reuse: true,
            });
            if backend.kernel_info(quantinfer_core::DType::Q4_0, true).isa != isa {
                continue;
            }
            for (actual, expected) in [
                (
                    backend.matmul_q4_0_output_rows(&input, &q4).unwrap(),
                    &expected4,
                ),
                (
                    backend
                        .matmul_q4_0_packed_output_rows(&input, &packed)
                        .unwrap(),
                    &expected4,
                ),
                (
                    backend.matmul_q8_0_output_rows(&input, &q8).unwrap(),
                    &expected8,
                ),
            ] {
                let bits = |t: &Tensor| {
                    t.as_f32()
                        .unwrap()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                };
                assert_eq!(bits(&actual), bits(expected), "{isa:?} threads{threads}");
            }
        }
    }
}

#[test]
fn computes_matrix_product() {
    let backend = CpuScalar::new();
    let lhs = Tensor::from_f32(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let rhs = Tensor::from_f32(vec![3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let result = backend.matmul(&lhs, &rhs).unwrap();
    assert_eq!(result.as_f32().unwrap(), &[22.0, 28.0, 49.0, 64.0]);
}

#[test]
fn computes_q8_matrix_product() {
    let backend = CpuScalar::new();
    let lhs = Tensor::from_f32(vec![1, 32], vec![1.0; 32]).unwrap();
    let mut values = [0_i8; 32];
    values.fill(1);
    let rhs =
        QuantizedTensor::from_blocks(vec![32, 1], vec![Q8_0Block { scale: 2.0, values }]).unwrap();
    let result = backend.matmul_q8_0(&lhs, &rhs).unwrap();
    assert_eq!(result.as_f32().unwrap(), &[64.0]);
}

#[test]
fn native_q8_blocks_match_independent_elementwise_reduction_bit_for_bit() {
    // Include block boundaries that cross RHS rows, unaligned channel tiles,
    // narrow/tail outputs, row groups, and parallel decode-sized matrices.
    for (rows, inner, columns) in [
        (1, 32, 1),
        (3, 32, 17),
        (1, 64, 31),
        (5, 64, 33),
        (1, 96, 63),
        (7, 32, 65),
        (1, 4, 256),
        (8, 128, 64),
        (17, 67, 64),
        (3, 64, 257),
        (1, 1024, 1024),
    ] {
        let left: Vec<_> = (0..rows * inner)
            .map(|i| ((i * 29 % 137) as f32 - 68.0) / 19.0)
            .collect();
        let lhs = Tensor::from_f32(vec![rows, inner], left.clone()).unwrap();
        let rhs = QuantizedTensor::from_blocks(
            vec![inner, columns],
            (0..inner * columns / 32)
                .map(|b| Q8_0Block {
                    scale: [0.0, 0.037, -0.13, 1.25, 1e-10][b % 5],
                    values: std::array::from_fn(|i| ((i * 17 + b * 3) % 256) as i16 as i8),
                })
                .collect(),
        )
        .unwrap();
        let mut expected = vec![0.0_f32; rows * columns];
        for row in 0..rows {
            for column in 0..columns {
                for k in 0..inner {
                    let index = k * columns + column;
                    let block = &rhs.blocks()[index / 32];
                    let weight = block.scale * f32::from(block.values[index % 32]);
                    expected[row * columns + column] += left[row * inner + k] * weight;
                }
            }
        }
        for isa in [CpuIsa::Scalar, CpuIsa::Avx2, CpuIsa::Avx512] {
            for threads in [1, 2, 4] {
                let backend = CpuScalar::with_config(CpuRuntimeConfig {
                    isa,
                    threads,
                    workspace_reuse: true,
                });
                let actual = backend.matmul_q8_0(&lhs, &rhs).unwrap();
                assert_eq!(actual.shape().dims(), &[rows, columns]);
                for (i, (&actual, &expected)) in
                    actual.as_f32().unwrap().iter().zip(&expected).enumerate()
                {
                    assert_eq!(
                        actual.to_bits(),
                        expected.to_bits(),
                        "{rows}x{inner}x{columns}, {isa:?}, threads={threads}, output={i}"
                    );
                }
            }
        }
    }
}

#[test]
fn computes_q4_matrix_product() {
    let backend = CpuScalar::new();
    let lhs = Tensor::from_f32(vec![1, 32], vec![1.0; 32]).unwrap();
    let rhs = QuantizedTensor4::from_blocks(
        vec![32, 1],
        vec![Q4_0Block {
            scale: 1.0,
            values: [8_u8; 32],
        }],
    )
    .unwrap();
    let result = backend.matmul_q4_0(&lhs, &rhs).unwrap();
    assert_eq!(result.as_f32().unwrap(), &[0.0]);
}

#[test]
fn computes_q4_k_matrix_product() {
    let backend = CpuScalar::new();
    let lhs = Tensor::from_f32(vec![1, 256], vec![1.0; 256]).unwrap();
    let rhs = QuantizedTensorQ4K::from_blocks(
        vec![256, 1],
        vec![Q4KBlock {
            scale: 0.1,
            min_scale: 0.0,
            scales: [63; 12],
            values: [0x99; 128],
        }],
    )
    .unwrap();
    let result = backend.matmul_q4_k(&lhs, &rhs).unwrap();
    assert!(result.as_f32().unwrap()[0] > 200.0);
}

#[test]
fn computes_k_quantized_output_rows() {
    let backend = CpuScalar::new();
    let lhs = Tensor::from_f32(vec![1, 256], vec![1.0; 256]).unwrap();
    let q4 = QuantizedTensorQ4K::from_blocks(
        vec![256, 1],
        vec![Q4KBlock {
            scale: 0.1,
            min_scale: 0.0,
            scales: [63; 12],
            values: [0x11; 128],
        }],
    )
    .unwrap();
    let q5 = QuantizedTensorQ5K::from_blocks(
        vec![256, 1],
        vec![Q5KBlock {
            scale: 0.1,
            min_scale: 0.0,
            scales: [63; 12],
            high_bits: [0; 32],
            values: [0x11; 128],
        }],
    )
    .unwrap();
    let q6 = QuantizedTensorQ6K::from_blocks(
        vec![256, 1],
        vec![Q6KBlock {
            scale: 0.1,
            scales: [1; 16],
            low_bits: [0x11; 128],
            high_bits: [0; 64],
        }],
    )
    .unwrap();
    for (actual, expected) in [
        (
            backend.matmul_q4_k_output_rows(&lhs, &q4).unwrap(),
            backend.matmul_q4_k(&lhs, &q4).unwrap(),
        ),
        (
            backend.matmul_q5_k_output_rows(&lhs, &q5).unwrap(),
            backend.matmul_q5_k(&lhs, &q5).unwrap(),
        ),
        (
            backend.matmul_q6_k_output_rows(&lhs, &q6).unwrap(),
            backend.matmul_q6_k(&lhs, &q6).unwrap(),
        ),
    ] {
        assert_eq!(actual.as_f32().unwrap(), expected.as_f32().unwrap());
    }
}

#[test]
fn computes_q5_k_matrix_product() {
    let backend = CpuScalar::new();
    let lhs = Tensor::from_f32(vec![1, 256], vec![1.0; 256]).unwrap();
    let rhs = QuantizedTensorQ5K::from_blocks(
        vec![256, 1],
        vec![Q5KBlock {
            scale: 0.1,
            min_scale: 0.0,
            scales: [63; 12],
            high_bits: [0; 32],
            values: [0x99; 128],
        }],
    )
    .unwrap();
    let result = backend.matmul_q5_k(&lhs, &rhs).unwrap();
    assert!(result.as_f32().unwrap()[0] > 200.0);
}

#[test]
fn applies_half_split_rope_rotation() {
    let backend = CpuScalar::new();
    let input = Tensor::from_f32(vec![1, 1, 4], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let output = backend
        .apply_rope(&input, &[0.0, 1.0], &[1.0, 0.0])
        .unwrap();
    assert_eq!(output.as_f32().unwrap(), &[-3.0, 2.0, 1.0, 4.0]);
}

#[test]
fn exposes_safe_cpu_isa_and_thread_configuration() {
    let backend = CpuScalar::with_config(CpuRuntimeConfig {
        isa: CpuIsa::Scalar,
        threads: 4,
        workspace_reuse: true,
    });
    assert_eq!(backend.config().threads, 4);
    assert!(backend.config().workspace_reuse);
}

#[test]
fn threaded_f32_matmul_matches_scalar_reference() {
    let lhs = Tensor::from_f32(
        vec![8, 4],
        (0..32).map(|index| index as f32 / 10.0).collect(),
    )
    .unwrap();
    let rhs = Tensor::from_f32(
        vec![4, 3],
        (0..12).map(|index| index as f32 / 7.0).collect(),
    )
    .unwrap();
    let scalar = CpuScalar::new().matmul(&lhs, &rhs).unwrap();
    let threaded = CpuScalar::with_config(CpuRuntimeConfig {
        isa: CpuIsa::Scalar,
        threads: 4,
        workspace_reuse: true,
    })
    .matmul(&lhs, &rhs)
    .unwrap();
    assert_eq!(threaded.as_f32().unwrap(), scalar.as_f32().unwrap());
}

#[test]
fn f32_scalar_row_major_keeps_rounding_order_across_tiles_and_worker_tails() {
    // Repeating [large, 1, -large, 1] rounds to 1, rather than the result of a
    // reassociated or F64 reduction. Powers of two keep scaling exact.
    let large = 1_073_741_824.0_f32;
    for inner in [1, 3, 4, 5, 31, 32, 33, 127, 128, 129, 1023, 1024, 1025] {
        for rows in [1, 3, 5] {
            let left = Tensor::from_f32(
                vec![rows, inner],
                (0..rows * inner)
                    .map(|i| {
                        [large, 1.0, -large, 1.0][i % inner % 4] * (1 << (i / inner % 3)) as f32
                    })
                    .collect(),
            )
            .unwrap();
            for columns in [1, 3, 31, 32, 33, 255, 256, 257] {
                let coefficient = |column: usize| {
                    let value = (1 << (column % 3)) as f32;
                    if column.is_multiple_of(2) {
                        value
                    } else {
                        -value
                    }
                };
                let right = Tensor::from_f32(
                    vec![inner, columns],
                    (0..inner * columns)
                        .map(|i| coefficient(i % columns))
                        .collect(),
                )
                .unwrap();
                for threads in [1, 4] {
                    let backend = CpuScalar::with_config(CpuRuntimeConfig {
                        isa: CpuIsa::Scalar,
                        threads,
                        workspace_reuse: true,
                    });
                    let actual = backend.matmul(&left, &right).unwrap();
                    for (i, value) in actual.as_f32().unwrap().iter().enumerate() {
                        let base = match inner % 4 {
                            0 => 1.0,
                            1 | 2 => large,
                            _ => 0.0,
                        };
                        let expected = if base == 0.0 {
                            0.0_f32 // Exact cancellation yields +0 for either coefficient sign.
                        } else {
                            base * (1 << (i / columns % 3)) as f32 * coefficient(i % columns)
                        };
                        assert_eq!(value.to_bits(), expected.to_bits(),
                                   "rows={rows} inner={inner} columns={columns} threads={threads} output={i}");
                    }
                }
            }
        }
    }
}

/// Diagnose the scalar row-major path with actual kernel outputs and retained
/// bits. This probe is separate from real-model acceptance and its fixed gates.
#[test]
#[ignore = "manual release-mode scalar F32 row-major measurement"]
fn f32_row_major_kernel_probe() {
    use std::io::Write;
    use std::time::Instant;
    let mut bits = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(
            std::env::var("QUANTINFER_F32_PROBE_OUTPUT").expect("set new output bit archive path"),
        )
        .unwrap();
    let backend = CpuScalar::new();
    for (rows, inner, columns) in [
        (1, 1024, 1024),
        (1, 1024, 2048),
        (1, 1024, 3072),
        (1, 3072, 1024),
        (5, 17, 33),
        (26, 1024, 3072),
    ] {
        let lhs = Tensor::from_f32(
            vec![rows, inner],
            (0..rows * inner)
                .map(|i| (i * 13 % 67) as f32 / 31.0 - 1.0)
                .collect(),
        )
        .unwrap();
        let rhs = Tensor::from_f32(
            vec![inner, columns],
            (0..inner * columns)
                .map(|i| (i * 17 % 101) as f32 / 47.0 - 1.0)
                .collect(),
        )
        .unwrap();
        let run = || backend.matmul(&lhs, &rhs).unwrap();
        let expected = run();
        let expected_bits: Vec<_> = expected
            .as_f32()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        for value in &expected_bits {
            bits.write_all(&value.to_le_bytes()).unwrap();
        }
        for sample in 0..3 {
            let start = Instant::now();
            let actual = std::hint::black_box(run());
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            let actual_bits: Vec<_> = actual
                .as_f32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(actual_bits, expected_bits);
            println!("{{\"kind\":\"f32_row_major\",\"rows\":{rows},\"inner\":{inner},\"outputs\":{columns},\"threads\":1,\"sample\":{sample},\"elapsed_ms\":{elapsed_ms}}}");
        }
    }
}

#[test]
#[cfg(feature = "simd")]
fn f32_matmul_dispatch_matches_scalar_with_threads_and_tail_columns() {
    let lhs = Tensor::from_f32(
        vec![5, 7],
        (0..35).map(|index| index as f32 / 9.0 - 2.0).collect(),
    )
    .unwrap();
    let rhs = Tensor::from_f32(
        vec![7, 37],
        (0..259).map(|index| index as f32 / 13.0 - 8.0).collect(),
    )
    .unwrap();
    let scalar = CpuScalar::new().matmul(&lhs, &rhs).unwrap();
    for isa in [CpuIsa::Avx2, CpuIsa::Avx512, CpuIsa::Neon] {
        let actual = CpuScalar::with_config(CpuRuntimeConfig {
            isa,
            threads: 3,
            ..CpuRuntimeConfig::default()
        })
        .matmul(&lhs, &rhs)
        .unwrap();
        assert_eq!(
            actual.as_f32().unwrap(),
            scalar.as_f32().unwrap(),
            "{isa:?}"
        );
    }
}

#[test]
#[cfg(feature = "simd")]
fn quantized_output_rows_dispatch_matches_scalar_reference() {
    let lhs = Tensor::from_f32(
        vec![3, 32],
        (0..96).map(|index| index as f32 / 17.0 - 2.0).collect(),
    )
    .unwrap();
    let q8_blocks = (0..3)
        .map(|column| quantinfer_core::Q8_0Block {
            scale: 0.13 + column as f32 * 0.07,
            values: std::array::from_fn(|index| (index as i8 % 15) - 7),
        })
        .collect();
    let q8 = QuantizedTensor::from_blocks(vec![32, 3], q8_blocks).unwrap();
    let q4_blocks = (0..3)
        .map(|column| Q4_0Block {
            scale: 0.21 + column as f32 * 0.03,
            values: std::array::from_fn(|index| (index % 16) as u8),
        })
        .collect();
    let q4 = QuantizedTensor4::from_blocks(vec![32, 3], q4_blocks).unwrap();
    let scalar = CpuScalar::new();
    let expected_q8 = scalar.matmul_q8_0_output_rows(&lhs, &q8).unwrap();
    let expected_q4 = scalar.matmul_q4_0_output_rows(&lhs, &q4).unwrap();
    for isa in [CpuIsa::Avx2, CpuIsa::Avx512, CpuIsa::Neon] {
        let backend = CpuScalar::with_config(CpuRuntimeConfig {
            isa,
            ..CpuRuntimeConfig::default()
        });
        if backend.config().isa != isa {
            continue;
        }
        let actual_q8 = backend.matmul_q8_0_output_rows(&lhs, &q8).unwrap();
        let actual_q4 = backend.matmul_q4_0_output_rows(&lhs, &q4).unwrap();
        for (actual, expected) in [
            (actual_q8.as_f32().unwrap(), expected_q8.as_f32().unwrap()),
            (actual_q4.as_f32().unwrap(), expected_q4.as_f32().unwrap()),
        ] {
            assert_eq!(actual.len(), expected.len());
            for (&actual, &expected) in actual.iter().zip(expected) {
                assert!(
                    (actual - expected).abs() < 1e-4,
                    "{isa:?}: {actual} != {expected}"
                );
            }
        }
    }
}

#[test]
fn threaded_q8_matmul_matches_scalar_reference() {
    let lhs = Tensor::from_f32(vec![8, 32], vec![1.0; 8 * 32]).unwrap();
    let mut values = [0_i8; 32];
    values.fill(1);
    let rhs = QuantizedTensor::from_blocks(
        vec![32, 1],
        vec![quantinfer_core::Q8_0Block { scale: 0.5, values }],
    )
    .unwrap();
    let scalar = CpuScalar::new().matmul_q8_0(&lhs, &rhs).unwrap();
    let threaded = CpuScalar::with_config(CpuRuntimeConfig {
        isa: CpuIsa::Scalar,
        threads: 4,
        workspace_reuse: true,
    })
    .matmul_q8_0(&lhs, &rhs)
    .unwrap();
    assert_eq!(threaded.as_f32().unwrap(), scalar.as_f32().unwrap());
}

#[test]
fn native_packed_q4_tiles_match_every_scalar_bit_and_report_only_full_tiles() {
    use quantinfer_core::{PackedQ4_0Block, PackedQuantizedTensor4};

    for (inner, columns) in [(32, 33), (65, 32), (128, 96), (32, 1024)] {
        let blocks = (0..inner * columns / 32)
            .map(|i| PackedQ4_0Block {
                scale: [0.0, -0.0, 0.0625, -0.103, 1.0 / 65536.0, -12.0][i % 6],
                values: std::array::from_fn(|j| ((i * 17 + j * 29) & 255) as u8),
            })
            .collect();
        let weight = PackedQuantizedTensor4::from_blocks(vec![inner, columns], blocks).unwrap();
        for rows in [1, 2, 3, 4, 5, 6, 7, 8, 17, 26, 128] {
            let input = Tensor::from_f32(
                vec![rows, inner],
                (0..rows * inner)
                    .map(|i| match i % 17 {
                        0 => -0.0,
                        1 => 1.0,
                        2 => 2.0_f32.powi(-25),
                        3 => -1.0,
                        _ => ((i * 53 % 173) as f32 - 86.) / 19.,
                    })
                    .collect(),
            )
            .unwrap();
            let expected = CpuScalar::new()
                .matmul_q4_0_packed(&input, &weight)
                .unwrap();
            for isa in [CpuIsa::Scalar, CpuIsa::Avx2, CpuIsa::Avx512, CpuIsa::Neon] {
                for threads in [1, 2, 4] {
                    let backend = CpuScalar::with_config(CpuRuntimeConfig {
                        isa,
                        threads,
                        workspace_reuse: true,
                    });
                    let gemvs = CpuScalar::gemv_calls().0;
                    let before = CpuScalar::packed_q4_tile_count();
                    let actual = backend.matmul_q4_0_packed(&input, &weight).unwrap();
                    let count = CpuScalar::packed_q4_tile_count().wrapping_sub(before);
                    let tiled = matches!(isa.effective(), CpuIsa::Avx2 | CpuIsa::Avx512)
                        && columns % 32 == 0;
                    assert_eq!(
                        CpuScalar::gemv_calls().0.wrapping_sub(gemvs),
                        u64::from(tiled && rows == 1)
                    );
                    assert_eq!(
                        count,
                        if tiled {
                            (rows / 4 * (columns / 32)) as u64
                        } else {
                            0
                        }
                    );
                    assert!(
                        actual
                            .as_f32()
                            .unwrap()
                            .iter()
                            .map(|x| x.to_bits())
                            .eq(expected.as_f32().unwrap().iter().map(|x| x.to_bits())),
                        "{isa:?} t{threads} {rows}x{inner}x{columns}"
                    );
                }
            }
        }
    }
}

#[test]
fn gqa_dispatch_only_counts_completed_supported_tokens() {
    use quantinfer_kernel::GqaPrefill;
    let queries = vec![1.0; 11 * 2048];
    let kv = vec![1.0; 265 * 1024];
    let input = GqaPrefill {
        queries: &queries,
        keys: &kv,
        values: &kv,
        query_heads: 16,
        key_value_heads: 8,
        head_dim: 128,
        start_position: 254,
    };
    for isa in [CpuIsa::Scalar, CpuIsa::Neon, CpuIsa::Avx2, CpuIsa::Avx512] {
        let cpu = CpuScalar::with_config(CpuRuntimeConfig {
            isa,
            ..CpuRuntimeConfig::default()
        });
        let mut output = vec![0.0; queries.len()];
        let before = CpuScalar::gqa_prefill_rows();
        let other = GqaPrefill {
            query_heads: 32,
            key_value_heads: 16,
            head_dim: 64,
            ..input
        };
        assert_eq!(cpu.gqa_prefill_prefix(other, &mut output).unwrap(), 0);
        assert_eq!(CpuScalar::gqa_prefill_rows(), before);
        let expected = if matches!(isa.effective(), CpuIsa::Avx2 | CpuIsa::Avx512)
            && CpuIsa::Avx2.effective() == CpuIsa::Avx2
        {
            8
        } else {
            0
        };
        assert_eq!(
            cpu.gqa_prefill_prefix(input, &mut output).unwrap(),
            expected
        );
        assert_eq!(
            CpuScalar::gqa_prefill_rows().wrapping_sub(before),
            expected as u64
        );
        assert!(output[..expected * 2048]
            .iter()
            .all(|x| *x > 0.99 && *x < 1.01));
        assert!(output[expected * 2048..].iter().all(|x| x.to_bits() == 0));
    }
}

#[cfg(feature = "simd")]
#[test]
#[ignore = "paired x86 projection microbenchmark with full tied head"]
fn decode_projection_probe() {
    use quantinfer_core::{PackedQ4_0Block, PackedQuantizedTensor4};
    use std::{hint::black_box, time::Instant};
    fn measure(name: &str, reference: impl Fn() -> Tensor, candidate: impl Fn() -> Tensor) {
        let expected = reference();
        let mut times = [[0.; 5]; 2];
        for i in 0..6 {
            for j in [i % 2, 1 - i % 2] {
                let now = Instant::now();
                let output = black_box(if j == 0 { reference() } else { candidate() });
                let elapsed = now.elapsed().as_secs_f64() * 1e6;
                assert!(expected
                    .as_f32()
                    .unwrap()
                    .iter()
                    .zip(output.as_f32().unwrap())
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
                if i > 0 {
                    times[j][i - 1] = elapsed;
                }
            }
        }
        for x in &mut times {
            x.sort_by(f64::total_cmp);
        }
        println!(
            "{name}: reference_us={:.2} candidate_us={:.2} ratio={:.3}",
            times[0][2],
            times[1][2],
            times[1][2] / times[0][2]
        );
    }

    let inner = 1024;
    let lhs = Tensor::from_f32(
        vec![1, inner],
        (0..inner).map(|i| (i % 29) as f32 / 17. - 0.7).collect(),
    )
    .unwrap();
    let weights = PackedQuantizedTensor4::from_blocks(
        vec![inner, 3072],
        (0..inner * 96)
            .map(|i| PackedQ4_0Block {
                scale: (i % 11) as f32 * 0.0032,
                values: std::array::from_fn(|j| (i * 13 + j * 21) as u8),
            })
            .collect(),
    )
    .unwrap();
    let mut table = Tensor::from_f32(
        vec![151936, inner],
        (0..151936 * inner)
            .map(|i| (i % 43) as f32 / 19. - 1.1)
            .collect(),
    )
    .unwrap();
    let transpose = table.shared_transpose_f32().unwrap();
    for threads in [1, 2] {
        let isa = CpuIsa::detect();
        let cpu = CpuScalar::with_config(CpuRuntimeConfig {
            isa,
            threads,
            workspace_reuse: true,
        });
        let add = isa.quantized_add().unwrap();
        let reference = || {
            let y = cpu
                .matmul_rows_blocks(
                    lhs.as_f32().unwrap(),
                    1,
                    inner,
                    3072,
                    |dst, i, x| {
                        let b = &weights.blocks()[i];
                        add.q4(dst, x, b.scale, &b.unpack_values())
                    },
                    |_| unreachable!(),
                )
                .unwrap();
            Tensor::from_f32(vec![1, 3072], y).unwrap()
        };
        measure(
            &format!("gate/up 1024x3072 {isa:?} t{threads}"),
            reference,
            || cpu.matmul_q4_0_packed(&lhs, &weights).unwrap(),
        );
        measure(
            &format!("head 1024x151936 {isa:?} t{threads}"),
            || {
                CpuScalar::new()
                    .with_threads(threads)
                    .matmul(&lhs, &transpose)
                    .unwrap()
            },
            || cpu.matmul(&lhs, &transpose).unwrap(),
        );
    }
}

#[test]
fn fused_residual_and_head_rotation_reuse_storage_and_match_ordered_ops() {
    let cpu = CpuScalar::new();
    let tensor = |n: usize, seed: usize| {
        Tensor::from_f32(
            vec![3, 2, n],
            (0..6 * n)
                .map(|i| (((i * 41 + seed) % 131) as f32 - 65.) / 19.)
                .collect(),
        )
        .unwrap()
    };
    let bits = |t: &Tensor| {
        t.as_f32()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    };
    for width in [2, 8, 128, 1024] {
        let x = tensor(width, 23);
        let y = tensor(width, 13);
        let w = Tensor::from_f32(
            vec![width],
            (0..width).map(|i| (i % 17) as f32 / 5. - 1.).collect(),
        )
        .unwrap();
        let eps = 1e-6;
        let sum = Tensor::from_f32(
            x.shape().clone(),
            x.as_f32()
                .unwrap()
                .iter()
                .zip(y.as_f32().unwrap())
                .map(|(x, y)| x + y)
                .collect(),
        )
        .unwrap();
        let ptr = y.as_f32().unwrap().as_ptr();
        let (residual, norm) = cpu.add_rms_norm(&x, y, &w, eps).unwrap();
        assert_eq!(ptr, residual.as_f32().unwrap().as_ptr());
        assert_eq!(bits(&sum), bits(&residual));
        assert_eq!(bits(&norm), bits(&cpu.rms_norm(&sum, &w, eps).unwrap()));
        for count in [width / 2, 3 * width / 2] {
            let cos: Vec<_> = (0..count).map(|n| (n as f32).cos()).collect();
            let sin: Vec<_> = (0..count).map(|n| (n as f32).sin()).collect();
            let original = cpu
                .apply_rope(&cpu.rms_norm_heads(&x, &w, eps).unwrap(), &cos, &sin)
                .unwrap();
            let owned = x.clone();
            let ptr = owned.as_f32().unwrap().as_ptr();
            let fused = cpu.rms_norm_rope(owned, &w, eps, &cos, &sin).unwrap();
            assert_eq!(ptr, fused.as_f32().unwrap().as_ptr());
            assert_eq!(bits(&original), bits(&fused));
        }
        assert!(cpu.rms_norm_rope(x.clone(), &w, eps, &[1.], &[]).is_err());
        assert!(cpu.add_rms_norm(&x, w.clone(), &w, eps).is_err());
    }
}

#[cfg(feature = "simd")]
#[test]
fn ordered_rms_rows_preserve_residuals_and_scalar_tails() {
    let scalar = CpuScalar::new();
    let fast = CpuScalar::with_config(CpuRuntimeConfig {
        isa: CpuIsa::Avx2,
        ..Default::default()
    });
    let bits = |t: &Tensor| {
        t.as_f32()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    };
    for width in [64, 128, 129, 136, 1024, 1032, 3072] {
        let w = Tensor::from_f32(
            vec![width],
            (0..width).map(|i| (i as f32 - 27.) / 17.).collect(),
        )
        .unwrap();
        for rows in [1, 7, 8, 15, 16, 17, 23, 24, 26, 31, 32, 39, 40, 128] {
            let tensor = |stride| {
                Tensor::from_f32(
                    vec![rows, width],
                    (0..rows * width)
                        .map(|i| {
                            if i < width {
                                -0.
                            } else if i % 19 == 0 {
                                32768.
                            } else {
                                ((i * stride % 251usize) as f32 - 127.) / 131.
                            }
                        })
                        .collect(),
                )
                .unwrap()
            };
            let input = tensor(13usize);
            let proj = tensor(17usize);
            let reference = scalar.rms_norm(&input, &w, 1e-6).unwrap();
            assert_eq!(
                bits(&reference),
                bits(&fast.rms_norm(&input, &w, 1e-6).unwrap())
            );
            let (sum, reference) = scalar.add_rms_norm(&input, proj.clone(), &w, 1e-6).unwrap();
            let ptr = proj.as_f32().unwrap().as_ptr();
            let (residual, actual) = fast.add_rms_norm(&input, proj, &w, 1e-6).unwrap();
            assert_eq!(residual.as_f32().unwrap().as_ptr(), ptr);
            assert_eq!(bits(&residual), bits(&sum));
            assert_eq!(bits(&reference), bits(&actual));
        }
    }
}

#[cfg(feature = "simd")]
#[test]
fn normalized_rope_matches_scalar_for_multiple_table_and_head_shapes() {
    let scalar = CpuScalar::new();
    for width in [64, 96, 128, 256] {
        let w = Tensor::from_f32(
            vec![width],
            (0..width).map(|i| (i as f32 - 27.) / 17.).collect(),
        )
        .unwrap();
        for heads in [4, 8, 16, 24] {
            let input = Tensor::from_f32(
                vec![3, heads, width],
                (0..3 * heads * width)
                    .map(|i| {
                        if i < width {
                            -0.
                        } else {
                            ((i * 13 % 251) as f32 - 127.) / 131.
                        }
                    })
                    .collect(),
            )
            .unwrap();
            for count in [width / 2, 3 * width / 2] {
                let c = (0..count).map(|i| (i as f32).cos()).collect::<Vec<_>>();
                let s = (0..count).map(|i| (i as f32).sin()).collect::<Vec<_>>();
                let reference = scalar
                    .rms_norm_rope(input.clone(), &w, 1e-6, &c, &s)
                    .unwrap();
                for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
                    let fast = CpuScalar::with_config(CpuRuntimeConfig {
                        isa,
                        ..Default::default()
                    });
                    let owned = input.clone();
                    let ptr = owned.as_f32().unwrap().as_ptr();
                    let actual = fast.rms_norm_rope(owned, &w, 1e-6, &c, &s).unwrap();
                    assert_eq!(ptr, actual.as_f32().unwrap().as_ptr());
                    for (x, y) in actual
                        .as_f32()
                        .unwrap()
                        .iter()
                        .zip(reference.as_f32().unwrap())
                    {
                        assert_eq!(
                            x.to_bits(),
                            y.to_bits(),
                            "isa={isa:?} width={width} heads={heads} table={count}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn native_k_panels_decode_once_per_input_and_row_tile() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    for (inner, columns) in [(37, 512), (64, 256), (79, 512)] {
        for rows in [2, 7, 8, 9, 15, 16, 17, 26, 33] {
            let input: Vec<_> = (0..inner * rows)
                .map(|i| ((i * 17 % 51) as f32 - 25.) / 19.)
                .collect();
            let weight = |i: usize| ((i * 19 % 137) as f32 - 60.) / 17.;
            let mut reference = vec![0.; rows * columns];
            for (i, row) in reference.chunks_mut(columns).enumerate() {
                for k in 0..inner {
                    for (j, dst) in row.iter_mut().enumerate() {
                        *dst += input[i * inner + k] * weight(k * columns + j);
                    }
                }
            }
            for isa in [CpuIsa::Scalar, CpuIsa::Avx2, CpuIsa::Avx512] {
                for threads in [1, 2] {
                    let cpu = CpuScalar::with_config(CpuRuntimeConfig {
                        isa,
                        threads,
                        workspace_reuse: true,
                    });
                    let calls = AtomicUsize::new(0);
                    let y = cpu
                        .matmul_rows_k(&input, rows, inner, columns, |block, dst| {
                            calls.fetch_add(1, Ordering::Relaxed);
                            *dst = std::array::from_fn(|i| weight(block * 256 + i));
                        })
                        .unwrap();
                    let per_worker = rows.div_ceil(cpu.effective_threads());
                    let tile = per_worker.min(8);
                    #[cfg(feature = "simd")]
                    let tile = if inner >= 64 && per_worker >= 8 && cpu.float_isa().is_some() {
                        per_worker.min(16)
                    } else {
                        tile
                    };
                    assert_eq!(
                        calls.load(Ordering::Relaxed),
                        rows.div_ceil(tile) * inner * (columns / 256)
                    );
                    assert!(reference
                        .iter()
                        .zip(y)
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                }
            }
        }
    }
}

#[test]
fn dynamic_q8_is_explicit_and_only_affects_packed_output_rows() {
    use quantinfer_core::{PackedQ4_0Block, PackedQuantizedTensor4};
    assert!(CpuScalar::new().with_q8_activations().is_err());
    let cpu = CpuScalar::with_config(CpuRuntimeConfig::default());
    let Ok(vnni) = cpu.with_q8_activations() else {
        #[cfg(all(feature = "amx", target_os = "linux", target_arch = "x86_64"))]
        println!("AMX projection skipped because VNNI is unavailable");
        return;
    };
    #[cfg(all(feature = "amx", target_os = "linux", target_arch = "x86_64"))]
    let amx = quantinfer_backend_cpu_simd::amx_int8_available();
    #[cfg(all(feature = "amx", target_os = "linux", target_arch = "x86_64"))]
    assert!(vnni.supports_q4_panels());
    for rows in [17, 32] {
        let (inner, cols) = (64, 64);
        let input = Tensor::from_f32(
            vec![rows, inner],
            (0..rows * inner)
                .map(|i| ((i * 31 % 73) as f32 - 36.) / 17.)
                .collect(),
        )
        .unwrap();
        let weights = PackedQuantizedTensor4::from_blocks(
            vec![inner, cols],
            (0..cols * inner / 32)
                .map(|b| PackedQ4_0Block {
                    scale: (b % 13) as f32 * 0.002 - 0.01,
                    values: std::array::from_fn(|j| (b * 37 + j * 23) as u8),
                })
                .collect(),
        )
        .unwrap();
        assert_eq!(
            cpu.matmul_q4_0_packed(&input, &weights).unwrap(),
            vnni.matmul_q4_0_packed(&input, &weights).unwrap()
        );
        let exact = cpu
            .matmul_q4_0_packed_output_rows(&input, &weights)
            .unwrap();
        #[cfg(all(feature = "amx", target_os = "linux", target_arch = "x86_64"))]
        let before = CpuScalar::amx_panels();
        let approx = vnni
            .with_threads(1)
            .matmul_q4_0_packed_output_rows(&input, &weights)
            .unwrap();
        #[cfg(all(feature = "amx", target_os = "linux", target_arch = "x86_64"))]
        {
            let expected_tiles = if amx && rows == 32 { 2 } else { 0 };
            assert_eq!(CpuScalar::amx_panels().wrapping_sub(before), expected_tiles);
        }
        assert_ne!(exact, approx);
        let threaded = vnni.with_threads(2);
        #[cfg(all(feature = "amx", target_os = "linux", target_arch = "x86_64"))]
        let start_panels = CpuScalar::amx_panels();
        let parallel = threaded
            .matmul_q4_0_packed_output_rows(&input, &weights)
            .unwrap();
        assert_eq!(parallel, approx);
        #[cfg(all(feature = "amx", target_os = "linux", target_arch = "x86_64"))]
        {
            let panels = CpuScalar::amx_panels().wrapping_sub(start_panels);
            if rows == 32 {
                // If any worker is denied tile state the entire projection
                // must fall back to VNNI, with no partial AMX count.
                assert!(panels == 0 || (amx && panels == 2));
                println!(
                    "AMX projection threads={} single_panels={} pool_panels={panels}",
                    threaded.effective_threads(),
                    start_panels.wrapping_sub(before)
                );
            } else {
                assert_eq!(panels, 0);
            }
        }
        for (row, x) in input.as_f32().unwrap().chunks_exact(inner).enumerate() {
            for col in 0..cols {
                let mut expected = 0.;
                let mut bound = 0.;
                for (i, block) in x.as_chunks::<32>().0.iter().enumerate() {
                    let scale = block.iter().map(|v| v.abs()).fold(0., f32::max) / 127.;
                    let w = &weights.blocks()[col * 2 + i];
                    let mut dot = 0;
                    for (j, v) in block.iter().enumerate() {
                        let code = i32::from(w.code(j)) - 8;
                        dot += (v / scale).round() as i32 * code;
                        bound += 0.5 * scale * (w.scale * code as f32).abs();
                    }
                    expected += dot as f32 * (scale * w.scale);
                }
                let k = row * cols + col;
                let value = approx.as_f32().unwrap()[k];
                assert_eq!(expected.to_bits(), value.to_bits());
                assert!((exact.as_f32().unwrap()[k] - value).abs() <= bound + 1e-5);
            }
        }
    }
}

#[cfg(feature = "simd")]
mod output_panels {
    use super::*;
    use quantinfer_core::{PackedQ4_0Block, PackedQuantizedTensor4, Q4OutputPanels};
    fn fixture(m: usize, k: usize, n: usize) -> (Tensor, PackedQuantizedTensor4, Q4OutputPanels) {
        let x = Tensor::from_f32(
            vec![m, k],
            (0..m * k)
                .map(|i| ((i * 77 % 101) as f32 - 51.) / 37.)
                .collect(),
        )
        .unwrap();
        let q = PackedQuantizedTensor4::from_blocks(
            vec![k, n],
            (0..k * n / 32)
                .map(|i| PackedQ4_0Block {
                    values: std::array::from_fn(|j| (i * 13 + j * 39) as u8),
                    scale: ((i % 17) as f32 - 8.) / 113.,
                })
                .collect(),
        )
        .unwrap();
        let panels = Q4OutputPanels::pack(&q).unwrap();
        (x, q, panels)
    }
    fn check(cpu: CpuScalar, x: &Tensor, q: &PackedQuantizedTensor4, p: &Q4OutputPanels) {
        let a = cpu.matmul_q4_0_packed_output_rows(x, q).unwrap();
        let b = cpu.matmul_q4_panels(x, p).unwrap();
        assert_eq!(a.shape(), b.shape());
        for (i, (a, b)) in a
            .as_f32()
            .unwrap()
            .iter()
            .zip(b.as_f32().unwrap())
            .enumerate()
        {
            assert_eq!(a.to_bits(), b.to_bits(), "output {i}: {a} vs {b}");
        }
    }
    #[test]
    fn dual_strict_q4_decode_preserves_partial_panel_ranges() {
        for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
            if isa.effective() != isa {
                continue;
            }
            let cpu = CpuScalar::with_config(CpuRuntimeConfig {
                threads: 2,
                isa,
                ..Default::default()
            });
            // Include exact quarters and one, two and three extra panels.
            for (k, n) in [
                (1024, 1008),
                (1024, 1024),
                (1024, 1040),
                (2048, 1056),
                (3072, 1072),
                (1024, 3072),
                (1024, 3088),
            ] {
                let (x, q, p) = fixture(1, k, n);
                check(cpu, &x, &q, &p);
            }
        }
    }

    #[test]
    fn avx2_q4_groups_match_integer_rows_without_using_vnni_or_amx() {
        use quantinfer_core::DType;

        assert!(CpuScalar::new().with_avx2_q8_activations().is_err());
        if CpuIsa::Avx2.effective() != CpuIsa::Avx2 {
            return;
        }
        let (_, _, narrow) = fixture(1, 160, 32);
        let (_, _, wrong) = fixture(1, 96, 64);
        let vnni = CpuScalar::with_config(CpuRuntimeConfig::default()).with_q8_activations();
        for rows in [1, 2, 3, 4, 5, 16, 26, 32, 128] {
            let (x, q, p) = fixture(rows, 160, 64);
            for threads in [1, 2] {
                let strict = CpuScalar::with_config(CpuRuntimeConfig {
                    isa: CpuIsa::Avx2,
                    threads,
                    workspace_reuse: true,
                });
                let cpu = strict.with_avx2_q8_activations().unwrap();
                let info = cpu.kernel_info(DType::Q4_0, true);
                assert_eq!(info.name, "q4_0_q8_avx2");
                assert_eq!(info.isa, CpuIsa::Avx2);
                assert_ne!(strict.kernel_info(DType::Q4_0, true).name, info.name);
                let before = CpuScalar::avx2_q4_panel_calls();
                let other = CpuScalar::ggml_panel_calls();
                let amx = CpuScalar::amx_panels();
                check(cpu, &x, &q, &p);
                let weights = [&p, &narrow, &p];
                let result = cpu.matmul_q4_panel_group(&x, &weights).unwrap();
                assert_eq!(result.len(), weights.len());
                assert!(cpu.matmul_q4_panel_group(&x, &[&p, &wrong]).is_err());
                assert_eq!(CpuScalar::avx2_q4_panel_calls() - before, 4);
                assert_eq!(CpuScalar::ggml_panel_calls(), other);
                assert_eq!(CpuScalar::amx_panels(), amx);
                if let Ok(reference) = &vnni {
                    let expected = reference.matmul_q4_panel_group(&x, &weights).unwrap();
                    for (a, b) in result.iter().zip(expected) {
                        assert_eq!(a.shape(), b.shape());
                        assert!(a
                            .as_f32()
                            .unwrap()
                            .iter()
                            .zip(b.as_f32().unwrap())
                            .all(|(x, y)| x.to_bits() == y.to_bits()));
                    }
                }
            }
        }
    }

    #[cfg(all(feature = "amx", target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn dynamic_q8_group_keeps_decode_panels_and_discards_partial_tiles() {
        let Ok(cpu) = CpuScalar::with_config(CpuRuntimeConfig::default()).with_q8_activations()
        else {
            return;
        };
        let native = quantinfer_backend_cpu_simd::amx_int8_available();
        let kernel = cpu.panel_kernel().unwrap();
        let (_, _, narrow) = fixture(1, 160, 32);
        for rows in [1, 16, 26, 32] {
            let (x, _, wide) = fixture(rows, 160, 64);
            let weights = [&wide, &narrow, &narrow];
            for threads in [1, 2] {
                let cpu = cpu.with_threads(threads);
                let input = cpu.panel_input(&x, &weights, kernel).unwrap();
                if rows % 16 == 0 {
                    let calls = std::sync::atomic::AtomicUsize::new(0);
                    let result = cpu
                        .amx_group(&input, &weights, |_, _, dst| {
                            dst.fill(f32::NAN);
                            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed) != 1
                        })
                        .unwrap();
                    assert!(result.is_none());
                }
                let reference = cpu.project_panels(input, &weights, kernel).unwrap();
                let start = CpuScalar::amx_panels();
                let vnni = CpuScalar::ggml_panel_calls().1;
                let actual = cpu.matmul_q4_panel_group(&x, &weights).unwrap();
                let panels = CpuScalar::amx_panels().wrapping_sub(start);
                let calls = CpuScalar::ggml_panel_calls().1.wrapping_sub(vnni);
                if !native || rows % 16 != 0 {
                    assert_eq!(panels, 0);
                } else if threads == 1 || panels > 0 {
                    assert_eq!(panels, 3 * rows as u64 / 16);
                }
                assert_eq!(calls, if panels == 0 { 3 } else { 0 });
                assert_eq!(actual.len(), 3);
                for (y, z) in actual.iter().zip(&reference) {
                    assert_eq!(y.shape(), z.shape());
                    assert!(y
                        .as_f32()
                        .unwrap()
                        .iter()
                        .zip(z.as_f32().unwrap())
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                }
                if rows == 32 {
                    println!(
                        "AMX group threads={} panels={panels} vnni_calls={calls}",
                        cpu.effective_threads()
                    );
                }
            }
        }
    }

    // Report timings only for a complete native group. A VNNI retry must
    // never be reported as AMX throughput, including on just one worker.
    #[cfg(all(feature = "amx", target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn dynamic_q8_native_qkv_matches_vnni_on_full_prefill_chunk() {
        use quantinfer_backend_cpu_simd::amx_int8_available;
        use std::time::Instant;
        let Ok(cpu) = CpuScalar::with_config(CpuRuntimeConfig::default()).with_q8_activations()
        else {
            return;
        };
        if !amx_int8_available() {
            return;
        }
        let kernel = cpu.panel_kernel().unwrap();
        let (x, _, q) = fixture(128, 1024, 2048);
        let (_, _, k) = fixture(1, 1024, 1024);
        let (_, _, v) = fixture(1, 1024, 1024);
        let weights = [&q, &k, &v];
        for threads in [1, 2] {
            let cpu = cpu.with_threads(threads);
            if cpu.effective_threads() != threads
                || (threads == 2
                    && !cpu
                        .worker_pool()
                        .unwrap()
                        .broadcast(|_| amx_int8_available())
                        .into_iter()
                        .all(|ok| ok))
            {
                println!("AMX QKV threads={threads} skipped because worker support is incomplete");
                continue;
            }
            let mut times = [Vec::new(), Vec::new()];
            for round in 0..10 {
                let mut outputs = [vec![], vec![]];
                for index in [round % 2, 1 - round % 2] {
                    let start = CpuScalar::amx_panels();
                    let calls = CpuScalar::ggml_panel_calls();
                    let now = Instant::now();
                    outputs[index] = if index == 0 {
                        let input = cpu.panel_input(&x, &weights, kernel).unwrap();
                        cpu.project_panels(input, &weights, kernel).unwrap()
                    } else {
                        cpu.matmul_q4_panel_group(&x, &weights).unwrap()
                    };
                    let nanos = now.elapsed().as_nanos();
                    assert_eq!(
                        CpuScalar::amx_panels().wrapping_sub(start),
                        24 * index as u64
                    );
                    assert_eq!(CpuScalar::ggml_panel_calls(), calls);
                    assert_eq!(outputs[index].len(), weights.len());
                    if round != 0 {
                        times[index].push(nanos);
                    }
                }
                for (a, b) in outputs[0].iter().zip(&outputs[1]) {
                    assert_eq!(a.shape(), b.shape());
                    assert!(a
                        .as_f32()
                        .unwrap()
                        .iter()
                        .zip(b.as_f32().unwrap())
                        .all(|(u, v)| u.is_finite() && u.to_bits() == v.to_bits()));
                }
            }
            println!(
                "AMX QKV threads={threads} panels=24 pairs=9 vnni_ns={:?} amx_ns={:?}",
                times[0], times[1]
            );
        }
    }

    #[test]
    fn exact_for_rows_tails_and_fallback() {
        for (m, k, n) in [
            (1, 32, 16),
            (2, 96, 48),
            (3, 1024, 64),
            (4, 96, 16),
            (5, 96, 48),
            (8, 32, 16),
            (16, 96, 48),
            (24, 256, 64),
            (17, 256, 64),
            (15, 3072, 48),
            (16, 3104, 32),
            (23, 4096, 16),
            (33, 512, 32),
            (25, 1024, 16),
            (27, 2048, 32),
            (28, 3072, 16),
            (29, 1024, 32),
            (30, 2048, 16),
            (31, 3072, 32),
            (39, 1024, 32),
            (55, 2048, 16),
            (70, 3072, 32),
            (26, 1024, 64),
            (128, 1024, 64),
            (26, 2048, 48),
            (26, 3072, 48),
            (63, 2048, 48),
            (65, 3072, 48),
            (128, 2048, 64),
            (128, 3072, 64),
            (1, 1024, 1024),
        ] {
            let (x, q, p) = fixture(m, k, n);
            check(CpuScalar::new(), &x, &q, &p);
            for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
                for threads in [1, 2] {
                    let cpu = CpuScalar::with_config(CpuRuntimeConfig {
                        isa,
                        threads,
                        workspace_reuse: true,
                    });
                    if !cpu.supports_q4_panels() {
                        continue;
                    }
                    let before = CpuScalar::ggml_panel_calls();
                    let wide = CpuScalar::strict_wide_q4_panel_calls();
                    check(cpu, &x, &q, &p);
                    assert_eq!(CpuScalar::ggml_panel_calls().0, before.0 + 1);
                    if let Ok(dot) = cpu.with_q8_activations() {
                        check(dot, &x, &q, &p);
                        if dot.supports_q4_panels() {
                            assert_eq!(CpuScalar::ggml_panel_calls().1, before.1 + 1);
                        }
                    }
                    assert_eq!(
                        CpuScalar::strict_wide_q4_panel_calls(),
                        wide + u64::from(isa == CpuIsa::Avx512)
                    );
                }
            }
        }
    }
    #[test]
    fn column_interleave_covers_every_permutation_and_preserves_payload_bits() {
        for m in 1..=32 {
            for n in [2, 6, 512, 1024, 2048, 3072, 4096] {
                let value = |i: usize| match i % 71 {
                    0 => -0.0,
                    1 => f32::from_bits(0x7fc0_0000 | i as u32),
                    2 => f32::NEG_INFINITY,
                    _ => i as f32,
                };
                let (data, count) = CpuScalar::column_halves(m, n, |right, slice| {
                    assert_eq!(slice.len(), m * (n / 2));
                    for (r, row) in slice.chunks_exact_mut(n / 2).enumerate() {
                        for (c, x) in row.iter_mut().enumerate() {
                            *x = value(r * n + usize::from(right) * (n / 2) + c);
                        }
                    }
                    m
                })
                .unwrap()
                .unwrap();
                assert_eq!((count, data.len()), (m, m * n));
                assert!(
                    data.iter()
                        .enumerate()
                        .all(|(i, x)| x.to_bits() == value(i).to_bits()),
                    "{m} {n}"
                );
            }
        }
        for (m, n) in [
            (0, 1024),
            (33, 1024),
            (1, 0),
            (8, 3),
            (32, 4098),
            (usize::MAX, usize::MAX),
        ] {
            assert!(
                CpuScalar::column_halves(m, n, |_, _| -> usize { panic!("invalid shape") })
                    .unwrap()
                    .is_none()
            );
        }
        assert!(CpuScalar::column_halves(8, 1024, |right, _| right).is_err());
    }

    #[test]
    fn strict_q4_short_groups_and_column_halves_match_single_worker_bits() {
        let k = fixture(1, 1024, 1024).2;
        let q = fixture(1, 1024, 2048).2;
        let gate = fixture(1, 1024, 3072).2;
        let o = fixture(1, 2048, 1024).2;
        let down = fixture(1, 3072, 1024).2;
        let counts = CpuScalar::short_q4_panel_calls;
        for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
            let cpu = CpuScalar::with_config(CpuRuntimeConfig {
                threads: 2,
                isa,
                ..Default::default()
            });
            if isa.effective() != isa || cpu.panel_kernel().is_none() {
                continue;
            }
            let single = cpu.with_threads(1);
            for (m, narrow, wide) in [
                (4, false, false),
                (5, false, true),
                (8, true, true),
                (15, true, true),
                (16, true, false),
                (17, false, false),
                (23, false, false),
                (24, true, false),
                (26, true, false),
                (32, true, false),
                (33, false, false),
            ] {
                let active = if isa == CpuIsa::Avx2 { narrow } else { wide };
                for (weights, expected) in [
                    (&[&q, &k, &k][..], (3, 0)),
                    (&[&k, &k], (2, 0)),
                    (&[&gate, &gate], (2, 0)),
                    (&[&o], (0, 1)),
                    (&[&down], (0, 1)),
                    (&[&q, &k], (0, 0)),
                ] {
                    let inner = weights[0].shape().dims()[0];
                    let x = Tensor::from_f32(
                        vec![m, inner],
                        (0..m * inner)
                            .map(|i| ((i * 53 % 131) as f32 - 65.) / 113.)
                            .collect(),
                    )
                    .unwrap();
                    let before = counts();
                    let reference = single.matmul_q4_panel_group(&x, weights).unwrap();
                    assert_eq!(before, counts());
                    let actual = cpu.matmul_q4_panel_group(&x, weights).unwrap();
                    let after = counts();
                    assert_eq!(
                        (after.0 - before.0, after.1 - before.1),
                        if active { expected } else { (0, 0) },
                        "{isa:?} {m}"
                    );
                    assert_eq!(reference.len(), actual.len());
                    for (a, b) in reference.iter().zip(&actual) {
                        assert_eq!(a.shape(), b.shape());
                        assert!(a
                            .as_f32()
                            .unwrap()
                            .iter()
                            .zip(b.as_f32().unwrap())
                            .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()));
                    }
                    if m == 8 {
                        if let Ok(dynamic) = cpu.with_q8_activations() {
                            dynamic.matmul_q4_panel_group(&x, weights).unwrap();
                            assert_eq!(after, counts());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn strict_short_k_splits_count_logical_rows_and_preserve_bits() {
        use quantinfer_core::{Q5KOutputPanels, Shape};
        let mut seed = 4921_u32;
        let raw: Vec<[u8; 176]> = (0..257)
            .map(|_| {
                let mut block = std::array::from_fn(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 24) as u8
                });
                block[1] = 0x25;
                block[3] = 0x22;
                block
            })
            .collect();
        for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
            let cpu = |threads| {
                CpuScalar::with_config(CpuRuntimeConfig {
                    threads,
                    isa,
                    ..Default::default()
                })
            };
            let dual = cpu(2);
            let Some(kernel) = dual.strict_affine_kernel::<32>() else {
                continue;
            };
            if isa.effective() != isa {
                continue;
            }
            for (k, n) in [(1024, 3072), (3072, 1024), (1024, 1040)] {
                let w = Q5KOutputPanels::from_ggml_blocks(&Shape::from(vec![k, n]), |i, b| {
                    &raw[(i * 31 + b) % raw.len()]
                })
                .unwrap();
                for rows in [7, 8, 15, 16, 17, 23, 24, 25, 26, 31, 32, 33] {
                    let x = Tensor::from_f32(
                        vec![rows, k],
                        (0..rows * k)
                            .map(|i| ((i * 7 % 257) as f32 - 125.) / 127.)
                            .collect(),
                    )
                    .unwrap();
                    let mut expected = vec![0.; rows * n];
                    kernel.batch(x.as_f32().unwrap(), w.panels(), &mut expected, k, n);
                    let before = (
                        CpuScalar::float_projection_calls(),
                        CpuScalar::k_column_splits(),
                        CpuScalar::avx2_affine_rows(),
                        CpuScalar::paired_k_rows(),
                    );
                    let out = dual.strict_affine_panels(&x, &w).unwrap();
                    let split = n != 1040 && !matches!(rows, 7 | 16 | 24 | 33);
                    assert_eq!(CpuScalar::k_column_splits() - before.1, u64::from(split));
                    assert_eq!(CpuScalar::float_projection_calls(), before.0);
                    let workers = if split {
                        [rows, 0]
                    } else {
                        [rows.div_ceil(2), rows / 2]
                    };
                    let active = workers
                        .into_iter()
                        .filter(|&m| m >= 8 && (isa != CpuIsa::Avx2 || m != 16))
                        .sum::<usize>() as u64;
                    let counts = (
                        CpuScalar::avx2_affine_rows() - before.2,
                        CpuScalar::paired_k_rows() - before.3,
                    );
                    assert_eq!(
                        counts,
                        if isa == CpuIsa::Avx2 {
                            (active, 0)
                        } else if n % 32 == 0 {
                            (0, active)
                        } else {
                            (0, 0)
                        }
                    );
                    assert!(
                        out.as_f32()
                            .unwrap()
                            .iter()
                            .zip(expected)
                            .all(|(a, b)| b.is_finite() && a.to_bits() == b.to_bits()),
                        "{isa:?} {rows} {k} {n}"
                    );
                }
            }
        }
    }

    #[test]
    fn strict_q4_k_single_and_grouped_projections_preserve_order() {
        use quantinfer_core::{Q4KOutputPanels, Shape};
        use quantinfer_kernel::KPanelGroup;
        let mut state = 29u32;
        let raw: Vec<[u8; 144]> = (0..257)
            .map(|_| {
                let mut block = std::array::from_fn(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    (state >> 24) as u8
                });
                block[1] = 0x25;
                block[3] = 0x22;
                block
            })
            .collect();
        for (isa, threads) in [
            (CpuIsa::Avx2, 1),
            (CpuIsa::Avx2, 2),
            (CpuIsa::Avx512, 1),
            (CpuIsa::Avx512, 2),
        ] {
            let calls = if isa == CpuIsa::Avx512 {
                CpuScalar::quad_affine_gemv_calls
            } else {
                CpuScalar::paired_q4_k_gemv_calls
            };
            let cpu = CpuScalar::with_config(CpuRuntimeConfig {
                threads,
                isa,
                ..Default::default()
            });
            let Some(kernel) = cpu.strict_affine_kernel::<0>() else {
                continue;
            };
            if isa.effective() != isa {
                continue;
            }
            for (k, widths) in [
                (1024, &[2048, 1024, 1024][..]),
                (1024, &[3072, 3072]),
                (2048, &[1024]),
                (3072, &[1024]),
                (1024, &[1024, 1040]),
                (256, &[512, 512]),
            ] {
                let x = Tensor::from_f32(
                    vec![1, k],
                    (0..k).map(|i| (i as f32 - 127.) / 53.).collect(),
                )
                .unwrap();
                let blocks = x.as_f32().unwrap().as_chunks::<256>().0;
                let mut expected = Vec::new();
                let mut weights = Vec::new();
                for (index, &n) in widths.iter().enumerate() {
                    let w = Q4KOutputPanels::from_ggml_blocks(&Shape::from(vec![k, n]), |i, b| {
                        &raw[(i * 31 + b + index * 17) % raw.len()]
                    })
                    .unwrap();
                    let mut values = vec![0.; n];
                    for (dst, p) in values
                        .as_chunks_mut::<16>()
                        .0
                        .iter_mut()
                        .zip(w.panels().chunks_exact(k / 256))
                    {
                        kernel.row(blocks, p, dst);
                    }
                    let before = calls();
                    let got = cpu.matmul_q4_k_panels(&x, &w).unwrap();
                    assert_eq!(calls() - before, u64::from(k != 256 && n != 1040));
                    assert!(got
                        .as_f32()
                        .unwrap()
                        .iter()
                        .zip(&values)
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                    weights.push(w);
                    expected.push(values);
                }
                let refs = weights.iter().collect::<Vec<_>>();
                let before = calls();
                let got = cpu
                    .try_k_panel_row_group(&x, KPanelGroup::Q4(&refs))
                    .unwrap();
                if threads == 1 || widths.len() == 1 {
                    assert!(got.is_none());
                    assert_eq!(calls(), before);
                    continue;
                }
                let got = got.unwrap();
                let paired = k != 256 && !widths.contains(&1040);
                assert_eq!(
                    calls() - before,
                    if paired { widths.len() as u64 } else { 0 }
                );
                assert_eq!(got.len(), expected.len());
                for (t, values) in got.iter().zip(&expected) {
                    assert_eq!(t.as_f32().unwrap().len(), values.len());
                    assert!(t
                        .as_f32()
                        .unwrap()
                        .iter()
                        .zip(values)
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                }
            }
        }
    }

    #[test]
    fn q4_row_selection_is_limited_to_strict_simd_panels() {
        assert!(!CpuScalar::new().supports_q4_panel_row_selection());
        for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
            let cpu = CpuScalar::with_config(CpuRuntimeConfig {
                isa,
                ..CpuRuntimeConfig::default()
            });
            assert_eq!(
                cpu.supports_q4_panel_row_selection(),
                cpu.supports_q4_panels()
            );
            use quantinfer_core::DType;
            assert_eq!(
                cpu.supports_kv_only_prefill(DType::Q4_0),
                cpu.supports_q4_panels()
            );
            assert_eq!(
                cpu.supports_kv_only_prefill(DType::F32),
                cpu.supports_f32_panels(&[1024, 1024])
            );
            if let Ok(fused) = cpu.with_fused_prefill() {
                assert!(!fused.supports_f32_panel_row_selection());
                assert!(!fused.supports_kv_only_prefill(DType::F32));
            }
            if let Ok(online) = cpu.with_online_attention() {
                assert!(!online.supports_kv_only_prefill(DType::Q4_0));
                assert!(!online.supports_f32_panel_row_selection());
            }
            for dynamic in [cpu.with_q8_activations(), cpu.with_avx2_q8_activations()]
                .into_iter()
                .flatten()
            {
                assert!(!dynamic.supports_q4_panel_row_selection());
                assert!(!dynamic.supports_kv_only_prefill(DType::Q4_0));
            }
        }
    }

    #[test]
    fn grouped_projections_preserve_width_order_and_validate_before_dispatch() {
        for m in [1, 3, 9] {
            let (x, _, q) = fixture(m, 256, 128);
            let (_, _, k) = fixture(m, 256, 64);
            let (_, _, v) = fixture(m, 256, 48);
            let (_, _, bad) = fixture(m, 32, 48);
            let cpu = CpuScalar::with_config(CpuRuntimeConfig {
                threads: 2,
                ..Default::default()
            });
            for backend in [Some(cpu), cpu.with_q8_activations().ok()]
                .into_iter()
                .flatten()
            {
                let before = CpuScalar::ggml_panel_calls();
                assert!(backend.matmul_q4_panel_group(&x, &[&q, &bad, &v]).is_err());
                assert_eq!(before, CpuScalar::ggml_panel_calls());
                let grouped = backend.matmul_q4_panel_group(&x, &[&q, &k, &v]).unwrap();
                assert_eq!(grouped.len(), 3);
                for (w, y) in [&q, &k, &v].into_iter().zip(grouped) {
                    let expected = backend
                        .matmul_q4_0_packed_output_rows(&x, &w.output_rows().unwrap())
                        .unwrap();
                    assert_eq!(y, expected);
                }
            }
        }
    }

    #[test]
    #[ignore = "compare strict AVX2 traversal with four-row or depth-independent tiles"]
    fn strict_avx2_panel_probe() {
        strict_tile_probe(
            quantinfer_backend_cpu_simd::SimdIsa::Avx2,
            &[8, 13, 16, 26, 32, 64, 128],
        );
    }

    #[test]
    #[ignore = "compare AVX-512 ordered Q4 panels with the four-row traversal"]
    fn strict_avx512_panel_probe() {
        strict_tile_probe(
            quantinfer_backend_cpu_simd::SimdIsa::Avx512,
            &[5, 6, 7, 8, 26, 128],
        );
    }

    fn strict_tile_probe(isa: quantinfer_backend_cpu_simd::SimdIsa, sizes: &[usize]) {
        use quantinfer_backend_cpu_simd::{PanelKernel, SimdIsa};
        let Some(kernel) = PanelKernel::select(isa, false) else {
            return;
        };
        if isa == SimdIsa::Avx512 && kernel.lanes != 16 {
            return;
        }
        for (k, n) in [(1024, 1024), (1024, 3072), (2048, 1024), (3072, 1024)] {
            for &m in sizes {
                let baseline = if isa == SimdIsa::Avx2 && m > 16 {
                    kernel.tile_rows(m, 1)
                } else {
                    4
                };
                let candidate = kernel.tile_rows_for_depth(m, 1, k);
                if baseline == candidate {
                    continue;
                }
                let (x, _, w) = fixture(m, k, n);
                let x = x.as_f32().unwrap();
                let mut out = [vec![0.; m * n], vec![0.; m * n]];
                let mut ratios = Vec::new();
                for round in 0..20 {
                    let mut pair = [0.; 2];
                    for i in [round % 2, 1 - round % 2] {
                        let start = std::time::Instant::now();
                        let tile = [baseline, candidate][i];
                        for (input, output) in x.chunks(tile * k).zip(out[i].chunks_mut(tile * n)) {
                            kernel.apply(input, &[], w.panels(), output, input.len() / k);
                        }
                        pair[i] = start.elapsed().as_secs_f64();
                    }
                    assert!(out[0]
                        .iter()
                        .zip(&out[1])
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                    if round > 0 {
                        ratios.push(pair[1] / pair[0]);
                    }
                }
                ratios.sort_by(f64::total_cmp);
                eprintln!(
                    "{isa:?} strict m={m} k={k} n={n} tiles={baseline}/{candidate} ratio={:.4}",
                    ratios[9]
                );
            }
        }
    }

    #[test]
    #[ignore = "release paired AVX-512 VNNI four-row versus eight-row microbenchmark"]
    fn vnni_tile_probe() {
        use quantinfer_backend_cpu_simd::{ActivationQ8, PanelKernel, SimdIsa};
        let Some(kernel) = PanelKernel::select(SimdIsa::Avx512, true) else {
            return;
        };
        if kernel.tile_rows(8, 1) != 8 {
            return;
        }
        for (k, n) in [(1024, 1024), (1024, 3072), (2048, 1024), (3072, 1024)] {
            for rows in [8, 26, 29, 30, 31] {
                let (x, _, panels) = fixture(rows, k, n);
                let x = x.as_f32().unwrap();
                let a: Vec<_> = x
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .map(|v| ActivationQ8::quantize(v).unwrap())
                    .collect();
                let run = |tile: usize, out: &mut [f32]| {
                    for (r, dst) in out.chunks_mut(tile * n).enumerate() {
                        let first = r * tile * k;
                        let actual = dst.len() / n;
                        let end = first + actual * k;
                        kernel.apply(
                            &x[first..end],
                            &a[first / 32..end / 32],
                            panels.panels(),
                            dst,
                            actual,
                        );
                    }
                };
                let mut dst = [vec![0.; rows * n], vec![0.; rows * n]];
                let mut times = [[0.; 15]; 2];
                for pair in 0..=15 {
                    for i in [pair % 2, 1 - pair % 2] {
                        let start = std::time::Instant::now();
                        for _ in 0..8 {
                            run(4 + 4 * i, &mut dst[i]);
                            std::hint::black_box(&dst[i]);
                        }
                        if pair > 0 {
                            times[i][pair - 1] = start.elapsed().as_secs_f64() * 1e6 / 8.;
                        }
                    }
                    assert!(dst[0]
                        .iter()
                        .zip(&dst[1])
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                }
                let mut ratios: [f64; 15] = std::array::from_fn(|i| times[1][i] / times[0][i]);
                ratios.sort_by(f64::total_cmp);
                for samples in &mut times {
                    samples.sort_by(f64::total_cmp);
                }
                eprintln!(
                    "vnni rows={rows} k={k} n={n} four={:.2} eight={:.2} us paired={:.3}",
                    times[0][7], times[1][7], ratios[7]
                );
            }
        }
    }

    #[test]
    #[ignore = "measure separate and grouped Qwen QKV projections"]
    fn ggml_group_probe() {
        let cpu = CpuScalar::with_config(CpuRuntimeConfig {
            threads: 2,
            ..Default::default()
        });
        for backend in [Some(cpu), cpu.with_q8_activations().ok()]
            .into_iter()
            .flatten()
        {
            if !backend.supports_q4_panels() {
                continue;
            }
            for m in [1, 128] {
                let (x, _, q) = fixture(m, 1024, 2048);
                let (_, _, k) = fixture(m, 1024, 1024);
                let (_, _, v) = fixture(m, 1024, 1024);
                let run = |grouped: bool| -> Vec<_> {
                    if grouped {
                        backend.matmul_q4_panel_group(&x, &[&q, &k, &v]).unwrap()
                    } else {
                        [&q, &k, &v]
                            .iter()
                            .map(|w| backend.matmul_q4_panels(&x, w).unwrap())
                            .collect()
                    }
                };
                assert_eq!(run(true), run(false));
                let mut times = [[0.; 7]; 2];
                let [a, b] = &mut times;
                for (i, (x, y)) in a.iter_mut().zip(b).enumerate() {
                    let pair = [x, y];
                    for j in [i % 2, 1 - i % 2] {
                        let count = if m == 1 { 16 } else { 1 };
                        let start = std::time::Instant::now();
                        for _ in 0..count {
                            std::hint::black_box(run(j == 1));
                        }
                        *pair[j] = start.elapsed().as_secs_f64() * 1000. / count as f64;
                    }
                }
                for samples in &mut times {
                    samples.sort_by(f64::total_cmp);
                }
                eprintln!(
                    "group vnni={} m={m} separate={:.4} grouped={:.4} ms",
                    backend.q8_dot.is_some(),
                    times[0][3],
                    times[1][3]
                );
            }
        }
    }

    #[test]
    #[ignore = "paired release microbenchmark on the local host"]
    fn ggml_panel_probe() {
        for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
            for threads in [1, 2] {
                let cpu = CpuScalar::with_config(CpuRuntimeConfig {
                    isa,
                    threads,
                    workspace_reuse: true,
                });
                for backend in [
                    Some(cpu),
                    cpu.with_q8_activations().ok(),
                    cpu.with_avx2_q8_activations().ok(),
                ]
                .into_iter()
                .flatten()
                {
                    if !backend.supports_q4_panels() {
                        continue;
                    }
                    for m in [1, 26, 128] {
                        let (x, q, p) = fixture(m, 1024, 1024);
                        check(backend, &x, &q, &p);
                        let mut timings = [[0.; 5]; 2];
                        let [old, new] = &mut timings;
                        for (i, (a, b)) in old.iter_mut().zip(new).enumerate() {
                            let pair = [a, b];
                            for j in [i % 2, 1 - i % 2] {
                                let start = std::time::Instant::now();
                                let repeat = if m == 1 { 16 } else { 1 };
                                for _ in 0..repeat {
                                    std::hint::black_box(
                                        if j == 0 {
                                            backend.matmul_q4_0_packed_output_rows(&x, &q)
                                        } else {
                                            backend.matmul_q4_panels(&x, &p)
                                        }
                                        .unwrap(),
                                    );
                                }
                                *pair[j] = start.elapsed().as_secs_f64() * 1000. / repeat as f64;
                            }
                        }
                        for samples in &mut timings {
                            samples.sort_by(f64::total_cmp)
                        }
                        let [a, b] = timings.map(|s| s[2]);
                        eprintln!("probe {isa:?} kernel={} t={threads} m={m} old={a:.3} new={b:.3} ms speedup={:.3}",backend.kernel_info(quantinfer_core::DType::Q4_0, true).name,a/b);
                    }
                }
            }
        }
    }
}

#[test]
fn softmax_preserves_reduction_and_owned_swiglu_reuses_storage() {
    let cpu = CpuScalar::new();
    let values = vec![0., -0., -100., 100., -2., -0.1, 0., 1., 5., 4.75];
    let gate = Tensor::from_f32(vec![2, 5], values.clone()).unwrap();
    let up = Tensor::from_f32(vec![2, 5], values.iter().rev().copied().collect()).unwrap();
    let actual = cpu.softmax(&gate).unwrap();
    for (row, output) in values
        .as_chunks::<5>()
        .0
        .iter()
        .zip(actual.as_f32().unwrap().as_chunks::<5>().0)
    {
        let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum = row.iter().map(|v| (*v - maximum).exp()).sum::<f32>();
        for (v, o) in row.iter().zip(output) {
            assert_eq!(((*v - maximum).exp() / sum).to_bits(), o.to_bits());
        }
    }
    let expected = cpu.silu_mul(&gate, &up).unwrap();
    let ptr = gate.as_f32().unwrap().as_ptr();
    let actual = cpu.silu_mul_owned(gate, &up).unwrap();
    assert_eq!(ptr, actual.as_f32().unwrap().as_ptr());
    assert_eq!(actual, expected);
    assert!(cpu.silu_mul_owned(actual, &Tensor::scalar(1.)).is_err());
}

#[test]
fn swiglu_matches_elementwise_reference_across_threads_and_tails() {
    let special = [
        -0.,
        0.,
        f32::from_bits(1),
        -1000.,
        1000.,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    for n in [
        1,
        63,
        64,
        65,
        2047,
        2048,
        2051,
        3072,
        262143,
        262144,
        262145,
        26 * 3072,
        128 * 3072 + 5,
    ] {
        let xs: Vec<f32> = (0..n)
            .map(|i| {
                if i % 37 < special.len() {
                    special[i % 37]
                } else {
                    (i % 127) as f32 * 0.18 - 11.
                }
            })
            .collect();
        let ys: Vec<f32> = (0..n).map(|i| (i % 31) as f32 * 0.01 - 0.125).collect();
        let expected: Vec<f32> = xs
            .iter()
            .zip(&ys)
            .map(|(g, u)| g / (1. + (-g).exp()) * u)
            .collect();
        let gate = Tensor::from_f32(vec![n], xs).unwrap();
        let up = Tensor::from_f32(vec![n], ys).unwrap();
        for isa in [CpuIsa::Scalar, CpuIsa::Avx2, CpuIsa::Avx512] {
            if isa.effective() != isa {
                continue;
            }
            for threads in [1, 2, 4] {
                let cpu = CpuScalar::with_config(CpuRuntimeConfig {
                    isa,
                    threads,
                    workspace_reuse: true,
                });
                for result in [
                    cpu.silu_mul(&gate, &up).unwrap(),
                    cpu.silu_mul_owned(gate.clone(), &up).unwrap(),
                ] {
                    for (&a, &b) in result.as_f32().unwrap().iter().zip(&expected) {
                        assert!(a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan());
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "manual ordered SwiGLU timing with paired inputs"]
fn swiglu_probe() {
    use std::time::Instant;
    for rows in [1, 26, 128] {
        let n = rows * 3072;
        let source: Vec<_> = (0..n)
            .map(|i| ((i * 137) % 127) as f32 * 0.15 - 9.)
            .collect();
        let up = Tensor::from_f32(
            vec![n],
            (0..n).map(|i| (i % 31) as f32 * 0.02 - 0.25).collect(),
        )
        .unwrap();
        let reference: Vec<_> = source
            .iter()
            .zip(up.as_f32().unwrap())
            .map(|(g, u)| g / (1. + (-g).exp()) * u)
            .collect();
        for isa in [CpuIsa::Scalar, CpuIsa::Avx2, CpuIsa::Avx512] {
            if isa.effective() != isa {
                continue;
            }
            for threads in [1, 2] {
                let cpu = CpuScalar::with_config(CpuRuntimeConfig {
                    isa,
                    threads,
                    workspace_reuse: true,
                });
                #[cfg(all(
                    feature = "simd",
                    target_arch = "x86_64",
                    target_os = "linux",
                    target_env = "gnu"
                ))]
                let vector = cpu.float_isa().is_some_and(|simd| {
                    quantinfer_backend_cpu_simd::swiglu_in_place_for(
                        simd,
                        &mut source.clone(),
                        up.as_f32().unwrap(),
                    )
                });
                #[cfg(not(all(
                    feature = "simd",
                    target_arch = "x86_64",
                    target_os = "linux",
                    target_env = "gnu"
                )))]
                let vector = false;
                let mut samples = [[0.; 51]; 2];
                for r in 0..52 {
                    for mode in [r % 2, 1 - r % 2] {
                        let mut gate = Tensor::from_f32(vec![n], source.clone()).unwrap();
                        let start = Instant::now();
                        if mode == 0 {
                            for (g, u) in gate
                                .as_f32_mut()
                                .unwrap()
                                .iter_mut()
                                .zip(up.as_f32().unwrap())
                            {
                                *g = *g / (1. + (-*g).exp()) * u;
                            }
                        } else {
                            gate = cpu.silu_mul_owned(gate, &up).unwrap();
                        }
                        if r != 0 {
                            samples[mode][r - 1] = start.elapsed().as_secs_f64() * 1e6;
                        }
                        assert!(gate
                            .as_f32()
                            .unwrap()
                            .iter()
                            .zip(&reference)
                            .all(|(a, b)| a.to_bits() == b.to_bits()));
                    }
                }
                let mut ratios: [f64; 51] = std::array::from_fn(|i| samples[1][i] / samples[0][i]);
                ratios.sort_by(f64::total_cmp);
                for v in &mut samples {
                    v.sort_by(f64::total_cmp);
                }
                eprintln!(
                "rows={rows} threads={threads} isa={isa:?} vector={vector} scalar={:.2} owned={:.2} us paired_ratio={:.4}",
                samples[0][25], samples[1][25], ratios[25]
            );
            }
        }
    }
}

fn k_weight_fixture(
    inner: usize,
    outputs: usize,
) -> (QuantizedTensorQ4K, QuantizedTensorQ5K, QuantizedTensorQ6K) {
    let blocks = inner * outputs / 256;
    let q4 = QuantizedTensorQ4K::from_blocks(
        vec![inner, outputs],
        (0..blocks)
            .map(|b| Q4KBlock {
                scale: 0.003,
                min_scale: -0.002,
                scales: std::array::from_fn(|i| (b * 19 + i * 31) as u8),
                values: std::array::from_fn(|i| (b * 7 + i * 37) as u8),
            })
            .collect(),
    )
    .unwrap();
    let q5 = QuantizedTensorQ5K::from_blocks(
        vec![inner, outputs],
        (0..blocks)
            .map(|b| Q5KBlock {
                scale: -0.0017,
                min_scale: 0.0021,
                scales: std::array::from_fn(|i| (b * 7 + i * 43) as u8),
                high_bits: std::array::from_fn(|i| (b * 17 + i * 23) as u8),
                values: std::array::from_fn(|i| (b * 13 + i * 19) as u8),
            })
            .collect(),
    )
    .unwrap();
    let q6 = QuantizedTensorQ6K::from_blocks(
        vec![inner, outputs],
        (0..blocks)
            .map(|b| Q6KBlock {
                scale: 0.0011,
                scales: std::array::from_fn(|i| (b * 11 + i * 17) as i8),
                high_bits: std::array::from_fn(|i| (b * 7 + i * 31) as u8),
                low_bits: std::array::from_fn(|i| (b * 23 + i * 19) as u8),
            })
            .collect(),
    )
    .unwrap();

    (q4, q5, q6)
}

#[cfg(feature = "simd")]
fn q8_weight_fixture(k: usize, n: usize) -> QuantizedTensor {
    QuantizedTensor::from_blocks(
        vec![k, n],
        (0..k * n / 32)
            .map(|b| Q8_0Block {
                scale: 0.03125,
                values: std::array::from_fn(|i| {
                    if b == 0 {
                        -128
                    } else {
                        (17 * b + i * 73) as i8
                    }
                }),
            })
            .collect(),
    )
    .unwrap()
}

#[test]
fn integer_activations_require_explicit_dispatch() {
    assert!(CpuScalar::new().with_integer_activations().is_err());
}

#[cfg(feature = "simd")]
#[test]
fn integer_dot_matches_independent_block_decode() {
    let cpu = CpuScalar::with_config(CpuRuntimeConfig::default());
    let Ok(dot) = cpu.with_integer_activations() else {
        return;
    };
    let (k, n) = (512, 29);
    let (q4, q5, q6) = k_weight_fixture(k, n);
    let q8 = q8_weight_fixture(k, n);
    let orig = Tensor::from_f32(
        vec![5, k],
        (0..5 * k)
            .map(|i| match i / k {
                0 => 0.,
                1 => 127.,
                2 => -127.,
                _ => ((i * 761) % 301) as f32 / 4. - 38.,
            })
            .collect(),
    )
    .unwrap();
    let mut x = orig.as_f32().unwrap().to_vec();
    let before = CpuScalar::integer_projection_calls();
    for (kind, tensor) in [
        dot.matmul_q4_k_output_rows(&orig, &q4).unwrap(),
        dot.matmul_q5_k_output_rows(&orig, &q5).unwrap(),
        dot.matmul_q6_k_output_rows(&orig, &q6).unwrap(),
        dot.matmul_q8_0_output_rows(&orig, &q8).unwrap(),
    ]
    .into_iter()
    .enumerate()
    {
        x.copy_from_slice(orig.as_f32().unwrap());
        for chunk in x.chunks_mut(if kind == 3 { 32 } else { 256 }) {
            let scale = chunk.iter().map(|v| v.abs()).fold(0., f32::max) / 127.;
            if scale == 0. {
                continue;
            }
            if kind >= 2 {
                for value in chunk {
                    *value = (*value / scale).round().clamp(-127., 127.) * scale;
                }
                continue;
            }
            if kind == 0 {
                // Enumerate the Q4_K ranges independently. Solve the normal
                // equation in f64 with the effective signed codes, without
                // using the encoder's residual update or its lane order.
                let factors: [f32; 16] = std::array::from_fn(|i| {
                    let peak = chunk[16 * i..][..16]
                        .iter()
                        .map(|v| v.abs())
                        .fold(0., f32::max);
                    (1..=16)
                        .find(|&n| peak <= scale * (127 * n) as f32 / 16.)
                        .unwrap_or(16) as f32
                });
                let peak = chunk.iter().map(|v| v.abs()).fold(0., f32::max);
                let candidate = |levels: f32| {
                    let base = peak / levels / 16.;
                    let mut codes = [0.; 256];
                    let (mut xy, mut yy, mut loss, mut offsets) = (0., 0., 0., 0.);
                    for (g, group) in chunk.as_chunks::<32>().0.iter().enumerate() {
                        let mut sum = 0.;
                        for (j, &v) in group.iter().enumerate() {
                            let i = 32 * g + j;
                            let f = factors[i / 16];
                            let step = base * f;
                            let code = (v / step).round().clamp(-127., 127.);
                            let err = f64::from(v) - f64::from(code) * f64::from(step);
                            loss += err * err;
                            sum += err;
                            codes[i] = code * f;
                            let q = f64::from(codes[i]);
                            xy += f64::from(v) * q;
                            yy += q * q;
                        }
                        offsets += sum * sum;
                    }
                    (loss, 32. * loss + offsets, (xy / yy) as f32, codes)
                };
                let a = candidate(127.);
                let b = candidate(126.);
                let (_, _, fitted, codes) = if b.0 < a.0 && b.1 < a.1 { b } else { a };
                for (value, q) in chunk.iter_mut().zip(codes) {
                    *value = fitted * q;
                }
                continue;
            }
            // Compute both reconstructions from scratch and compare their
            // errors in f64, independently of SIMD packing and half sums.
            let mut decoded = [[0.; 256]; 2];
            let mut error = [0f64; 2];
            let mut offset_error = [0f64; 2];
            for (g, group) in chunk.as_chunks::<32>().0.iter().enumerate() {
                let peak = group.iter().map(|v| v.abs()).fold(0., f32::max);
                let factor = (1..=16)
                    .find(|&n| peak <= scale * (127 * n) as f32 / 16.)
                    .unwrap_or(16) as f32;
                for (candidate, base) in [scale / 16., scale / 16. * (127. / 125.)]
                    .into_iter()
                    .enumerate()
                {
                    let step = base * factor;
                    let mut bias = 0.;
                    for (j, &value) in group.iter().enumerate() {
                        let result = (value / step).round().clamp(-127., 127.) * step;
                        decoded[candidate][g * 32 + j] = result;
                        let diff = f64::from(result) - f64::from(value);
                        bias += diff;
                        error[candidate] += diff * diff;
                    }
                    offset_error[candidate] += bias * bias;
                }
            }
            // Q5_K switches grids only if both errors fall.
            let use_trial = error[1] < error[0] && offset_error[1] < offset_error[0];
            chunk.copy_from_slice(&decoded[usize::from(use_trial)]);
        }
        for (i, &actual) in tensor.as_f32().unwrap().iter().enumerate() {
            let start = i % n * k;
            let mut expected = 0.;
            let mut magnitude = 0.;
            for (j, &value) in x[i / n * k..(i / n + 1) * k].iter().enumerate() {
                let idx = start + j;
                let w = match kind {
                    0 => cpu.quantized_value_q4_k(&q4, idx).unwrap(),
                    1 => cpu.quantized_value_q5_k(&q5, idx).unwrap(),
                    2 => cpu.quantized_value_q6_k(&q6, idx).unwrap(),
                    _ => {
                        q8.blocks()[idx / 32].scale
                            * f32::from(q8.blocks()[idx / 32].values[idx % 32])
                    }
                };
                let product = f64::from(w) * f64::from(value);
                expected += product;
                magnitude += product.abs();
            }
            assert!(
                (expected - f64::from(actual)).abs() <= 1e-6 * magnitude + 1e-6,
                "kind {kind} at {i}, expected {expected} got {actual}"
            );
        }
    }
    for value in [f32::INFINITY, f32::NAN, f32::from_bits(1)] {
        let bad = Tensor::from_f32(vec![1, k], vec![value; k]).unwrap();
        assert!(dot.matmul_q4_k_output_rows(&bad, &q4).is_err());
        assert!(dot.matmul_q8_0_output_rows(&bad, &q8).is_err());
    }
    assert_eq!(
        cpu.matmul_q4_k(&orig, &q4).unwrap(),
        dot.matmul_q4_k(&orig, &q4).unwrap()
    );
    assert_eq!(
        CpuScalar::integer_projection_calls(),
        before.map(|n| n.wrapping_add(1))
    );
}

#[cfg(feature = "simd")]
#[test]
#[ignore = "paired strict and lossy integer measurements including input quantization"]
fn integer_product_probe() {
    let cpu = CpuScalar::with_config(CpuRuntimeConfig {
        threads: 2,
        ..Default::default()
    });
    let Ok(dot) = cpu.with_integer_activations() else {
        return;
    };
    let (k, n) = (1024, 1024);
    let (a, b, c) = k_weight_fixture(k, n);
    let d = q8_weight_fixture(k, n);
    for m in [1, 128] {
        let x = Tensor::from_f32(
            vec![m, k],
            (0..m * k)
                .map(|i| ((i * 29 % 91) as f32 - 40.) / 53.)
                .collect(),
        )
        .unwrap();
        for kind in [4, 5, 6, 8] {
            let run = |backend: CpuScalar| {
                match kind {
                    4 => backend.matmul_q4_k_output_rows(&x, &a),
                    5 => backend.matmul_q5_k_output_rows(&x, &b),
                    6 => backend.matmul_q6_k_output_rows(&x, &c),
                    _ => backend.matmul_q8_0_output_rows(&x, &d),
                }
                .unwrap()
            };
            let mut times = [[0.; 5]; 2];
            let [old, new] = &mut times;
            for backend in [cpu, dot] {
                std::hint::black_box(run(backend));
            }
            for (i, (t0, t1)) in old.iter_mut().zip(new).enumerate() {
                let pair = [t0, t1];
                for j in [i % 2, 1 - i % 2] {
                    let count = if m == 1 { 8 } else { 1 };
                    let start = std::time::Instant::now();
                    for _ in 0..count {
                        std::hint::black_box(run([cpu, dot][j]));
                    }
                    *pair[j] = start.elapsed().as_secs_f64() * 1000. / count as f64;
                }
            }
            for row in &mut times {
                row.sort_by(f64::total_cmp)
            }
            eprintln!(
                "int-dot q{kind} m={m} strict={:.4} dynamic={:.4} ms",
                times[0][2], times[1][2]
            );
        }
    }
}

#[cfg(feature = "simd")]
#[test]
fn row_gemv_streams_four_weights_in_order_and_checks_tails() {
    let mut state = 3192u32;
    let mut data = |len: usize| {
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                state as i32 as f32 / 1.3e8
            })
            .collect::<Vec<_>>()
    };
    for (m, k, n, hit) in [
        (1, 63, 1024, false),
        (1, 65, 1024, false),
        (1, 64, 480, false),
        (1, 128, 516, false),
        (2, 128, 512, false),
        (1, 64, 512, true),
        (1, 68, 544, true),
        (1, 1024, 1024, true),
        (1, 128, 4128, true),
        (1, 64, 12384, true),
    ] {
        let x = Tensor::from_f32(vec![m, k], data(m * k)).unwrap();
        let w = Tensor::from_f32(vec![k, n], data(k * n)).unwrap();
        let reference = CpuScalar::new().matmul(&x, &w).unwrap();
        for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
            for threads in [1, 2, 3] {
                let cpu = CpuScalar::with_config(CpuRuntimeConfig {
                    isa,
                    threads,
                    workspace_reuse: true,
                });
                let before = CpuScalar::row_gemv_calls();
                let out = cpu.matmul(&x, &w).unwrap();
                assert_eq!(
                    CpuScalar::row_gemv_calls() - before,
                    u64::from(hit && isa.effective() == isa)
                );
                assert_eq!(out.shape(), reference.shape());
                assert!(
                    out.as_f32()
                        .unwrap()
                        .iter()
                        .zip(reference.as_f32().unwrap())
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "shape={m},{k},{n} isa={isa:?} threads={threads}"
                );
            }
        }
    }
}

#[cfg(feature = "simd")]
#[test]
fn floating_tiles_preserve_k_order_row_tails_and_partial_cache_blocks() {
    use quantinfer_core::DType;
    for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
        let cpu = CpuScalar::with_config(CpuRuntimeConfig {
            isa,
            threads: 2,
            workspace_reuse: true,
        });
        for (m, k, n) in [
            (1, 1, 32),
            (1, 64, 512),
            (1, 65, 512),
            (1, 68, 544),
            (1, 128, 1056),
            (1, 64, 8224),
            (2, 31, 64),
            (3, 63, 32),
            (4, 64, 32),
            (9, 65, 96),
            (10, 129, 32),
            (11, 128, 32),
            (8, 64, 64),
            (15, 65, 64),
            (17, 127, 32),
            (18, 65, 64),
            (23, 129, 64),
            (25, 97, 32),
            (31, 128, 32),
            (16, 64, 64),
            (24, 127, 96),
            (26, 128, 64),
            (28, 129, 64),
            (30, 65, 64),
            (32, 129, 64),
            (33, 129, 64),
            (48, 65, 32),
            (64, 128, 96),
            (65, 129, 32),
            (66, 65, 64),
            (67, 128, 32),
            (71, 65, 64),
            (83, 129, 64),
            (95, 65, 32),
            (12, 256, 256),
        ] {
            let data = |len: usize| {
                (0..len)
                    .map(|i| ((i * 47 % 103) as f32 - 51.) / 39.)
                    .collect::<Vec<_>>()
            };
            let x = Tensor::from_f32(vec![m, k], data(m * k)).unwrap();
            let w = Tensor::from_f32(vec![k, n], data(k * n)).unwrap();
            assert_eq!(
                cpu.matmul(&x, &w).unwrap(),
                CpuScalar::new().matmul(&x, &w).unwrap()
            );
            for ty in [DType::F16, DType::BF16] {
                if !cpu.supports_compact_float(ty, &[k, n]) {
                    continue;
                }
                let bits: Vec<_> = (0..k * n)
                    .map(|i| match i % 7 {
                        0 => 1,
                        1 => 0x8000,
                        2 => 0x8001,
                        _ => (0x3000 + i % 1024) as u16,
                    })
                    .collect();
                let decoded = Tensor::from_f32(
                    vec![k, n],
                    bits.iter()
                        .map(|&b| {
                            if ty == DType::F16 {
                                half::f16::from_bits(b).to_f32()
                            } else {
                                half::bf16::from_bits(b).to_f32()
                            }
                        })
                        .collect(),
                )
                .unwrap();
                let expected = CpuScalar::new().matmul(&x, &decoded).unwrap();
                let before = CpuScalar::row_gemv_calls();
                let calls = CpuScalar::compact_projection_calls();
                let actual = cpu.matmul_compact_float(&x, ty, &[k, n], &bits).unwrap();
                assert_eq!(CpuScalar::compact_projection_calls().wrapping_sub(calls), 1);
                assert_eq!(
                    CpuScalar::row_gemv_calls().wrapping_sub(before),
                    u64::from(m == 1 && k >= 64 && k.is_multiple_of(4) && n >= 512)
                );
                for (a, b) in actual
                    .as_f32()
                    .unwrap()
                    .iter()
                    .zip(expected.as_f32().unwrap())
                {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
                assert!(cpu
                    .matmul_compact_float(&x, ty, &[k, n], &bits[1..])
                    .is_err());
            }
        }
    }
}

#[cfg(feature = "simd")]
#[test]
#[ignore = "compare old scaled-add and ordered register tiles"]
fn float_tile_probe() {
    use quantinfer_core::DType;
    let (k, n) = (1024, 1024);
    let bits: Vec<_> = (0..k * n).map(|i| 0x3800 + (i % 256) as u16).collect();
    let w: Vec<_> = bits
        .iter()
        .map(|&b| half::f16::from_bits(b).to_f32())
        .collect();
    for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
        let cpu = CpuScalar::with_config(CpuRuntimeConfig {
            isa,
            threads: 2,
            workspace_reuse: true,
        });
        let Some(add) = isa.scaled_add() else {
            continue;
        };
        if !cpu.supports_compact_float(DType::F16, &[k, n]) {
            continue;
        }
        for m in [26, 128] {
            let x = Tensor::from_f32(vec![m, k], w[..m * k].to_vec()).unwrap();
            let run = |which| match which {
                0 => {
                    let values = cpu
                        .matmul_rows_accumulate(x.as_f32().unwrap(), m, k, n, |out, row, v, col| {
                            let start = row * n + col;
                            add.apply(out, &w[start..start + out.len()], v);
                            Ok(())
                        })
                        .unwrap();
                    Tensor::from_f32(vec![m, n], values).unwrap()
                }
                1 => Tensor::from_f32(
                    vec![m, n],
                    cpu.matmul_rows(x.as_f32().unwrap(), &w, m, k, n).unwrap(),
                )
                .unwrap(),
                _ => cpu
                    .matmul_compact_float(&x, DType::F16, &[k, n], &bits)
                    .unwrap(),
            };
            let reference = run(0);
            for j in [1, 2] {
                assert_eq!(run(j), reference);
            }
            let mut times = [vec![], vec![], vec![]];
            for i in 0..6 {
                for j in [i % 3, (i + 1) % 3, (i + 2) % 3] {
                    let start = std::time::Instant::now();
                    std::hint::black_box(run(j));
                    times[j].push(start.elapsed().as_secs_f64() * 1000.);
                }
            }
            let medians = times.map(|mut t| {
                t.sort_by(f64::total_cmp);
                (t[2] + t[3]) * 0.5
            });
            eprintln!(
                "float-tile {isa:?} m={m} scaled={:.4} f32={:.4} f16={:.4} ms",
                medians[0], medians[1], medians[2]
            );
        }
    }
}

#[cfg(feature = "simd")]
#[test]
fn lossless_head_preserves_logits_and_gathers_without_expanding_the_vocabulary() {
    for threads in [1, 2, 3] {
        check_lossless_head(threads);
    }
}

#[cfg(feature = "simd")]
fn check_lossless_head(threads: usize) {
    for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
        let cpu = CpuScalar::with_config(CpuRuntimeConfig {
            isa,
            threads,
            workspace_reuse: true,
        });
        if !cpu.supports_tied_bf16() {
            continue;
        }
        for (v, k) in [(128, 1), (256, 63), (384, 129), (512, 1024)] {
            let mut values: Vec<_> = (0..v * k)
                .map(|i| ((i * 71 % 191) as f32 - 100.) / 128.)
                .collect();
            values[1] = -0.;
            values[v * k - 1] = f32::from_bits(0x8001_0000);
            let mut table = Tensor::from_f32(vec![v, k], values).unwrap();
            let reference = table.shared_transpose_f32().unwrap();
            let original = table.clone();
            let head = table.try_tied_bf16().unwrap();
            let ids = [v - 1, 0, 127, v / 2, 127];
            let tokens = cpu.embedding(&table, &ids).unwrap();
            let expected = cpu.embedding(&original, &ids).unwrap();
            assert!(tokens
                .as_f32()
                .unwrap()
                .iter()
                .zip(expected.as_f32().unwrap())
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            assert!(cpu.embedding(&table, &[v]).is_err());
            for rows in [1, 2, 3, 4, 5, 6, 7, 8, 9] {
                let x = Tensor::from_f32(
                    vec![rows, k],
                    (0..rows * k).map(|i| (i % 113) as f32 / 13. - 5.).collect(),
                )
                .unwrap();
                let expected = CpuScalar::new().matmul(&x, &reference).unwrap();
                let before = CpuScalar::tied_head_calls();
                let out = cpu.matmul(&x, &head).unwrap();
                assert_eq!(CpuScalar::tied_head_calls(), before + 1);
                assert!(out
                    .as_f32()
                    .unwrap()
                    .iter()
                    .zip(expected.as_f32().unwrap())
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
            assert!(table.tied_bf16_panels(false).is_some());
            assert!(head.tied_bf16_panels(true).is_some());
        }
    }
}

#[cfg(feature = "simd")]
#[test]
#[ignore = "five paired measurements on full Qwen3-0.6B vocabulary"]
fn tied_head_probe() {
    let (v, k) = (151936, 1024);
    let mut table = Tensor::from_f32(
        vec![v, k],
        (0..v * k)
            .map(|i| ((i * 13 % 251) as f32 - 125.) / 128.)
            .collect(),
    )
    .unwrap();
    let reference = table.shared_transpose_f32().unwrap();
    let now = std::time::Instant::now();
    let head = table.try_tied_bf16().unwrap();
    eprintln!("tied head pack {:.2} ms", now.elapsed().as_secs_f64() * 1e3);
    let x = Tensor::from_f32(
        vec![1, k],
        (0..k).map(|i| (i % 79) as f32 / 53. - 0.5).collect(),
    )
    .unwrap();
    for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
        for threads in [1, 2] {
            let cpu = CpuScalar::with_config(CpuRuntimeConfig {
                isa,
                threads,
                workspace_reuse: true,
            });
            if !cpu.supports_tied_bf16() {
                continue;
            }
            let expected = cpu.matmul(&x, &reference).unwrap();
            let mut times = [[0.; 5]; 2];
            for i in 0..6 {
                for j in [i % 2, 1 - i % 2] {
                    let now = std::time::Instant::now();
                    let out = cpu.matmul(&x, [&reference, &head][j]).unwrap();
                    let elapsed = now.elapsed().as_secs_f64() * 1e3;
                    assert!(out
                        .as_f32()
                        .unwrap()
                        .iter()
                        .zip(expected.as_f32().unwrap())
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                    if i > 0 {
                        times[j][i - 1] = elapsed;
                    }
                }
            }
            for t in &mut times {
                t.sort_by(f64::total_cmp);
            }
            eprintln!(
                "head {isa:?} threads={threads} old={:.3} bf16={:.3} ms",
                times[0][2], times[1][2]
            );
        }
    }
}

#[cfg(feature = "simd")]
#[test]
#[ignore = "paired multirow vocabulary throughput"]
fn tied_batch_probe() {
    check_tied_batch(16384, 16);
}

#[cfg(feature = "simd")]
#[test]
#[ignore = "paired small batches on the full Qwen3-0.6B vocabulary"]
fn tied_service_probe() {
    for rows in 2..=4 {
        check_tied_batch(151936, rows);
    }
}

#[cfg(feature = "simd")]
fn check_tied_batch(v: usize, m: usize) {
    let k = 1024;
    let mut table = Tensor::from_f32(
        vec![v, k],
        (0..v * k).map(|i| ((i % 191) as f32 - 90.) / 64.).collect(),
    )
    .unwrap();
    let head = table.try_tied_bf16().unwrap();
    let panels = head.tied_bf16_panels(true).unwrap();
    let x = Tensor::from_f32(
        vec![m, k],
        (0..m * k).map(|i| (i % 33) as f32 / 13. - 1.).collect(),
    )
    .unwrap();
    for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
        for threads in [1, 2] {
            use rayon::prelude::*;
            let cpu = CpuScalar::with_config(CpuRuntimeConfig {
                isa,
                threads,
                workspace_reuse: true,
            });
            let Some(kernel) = cpu
                .float_isa()
                .and_then(quantinfer_backend_cpu_simd::TiedHead::for_isa)
            else {
                continue;
            };
            let run = |kind| {
                if kind == 1 {
                    return cpu.matmul(&x, &head).unwrap();
                }
                let mut y = vec![0.; m * v];
                let compute = |(r, dst): (usize, &mut [f32])| {
                    kernel.apply(&x.as_f32().unwrap()[r * k..(r + 1) * k], panels, dst)
                };
                if threads == 1 {
                    y.chunks_exact_mut(v).enumerate().for_each(compute);
                } else {
                    CpuScalar::pool_for(threads)
                        .unwrap()
                        .install(|| y.par_chunks_mut(v).enumerate().for_each(compute));
                }
                Tensor::from_f32(vec![m, v], y).unwrap()
            };
            let reference = run(0);
            let mut times = [[0.; 5]; 2];
            for i in 0..6 {
                for j in [i % 2, 1 - i % 2] {
                    let now = std::time::Instant::now();
                    let out = run(j);
                    let elapsed = now.elapsed().as_secs_f64() * 1e3;
                    assert!(out
                        .as_f32()
                        .unwrap()
                        .iter()
                        .zip(reference.as_f32().unwrap())
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                    if i > 0 {
                        times[j][i - 1] = elapsed;
                    }
                }
            }
            for t in &mut times {
                t.sort_by(f64::total_cmp);
            }
            eprintln!(
                "batch {isa:?} T{threads} rows={m} vocab={v} per_row={:.3} grouped={:.3} ms",
                times[0][2], times[1][2]
            );
        }
    }
}

#[cfg(feature = "simd")]
#[test]
fn paged_attention_rejects_misaligned_and_short_tables_before_writing() {
    use std::sync::Arc;
    let cpu = CpuScalar::with_config(CpuRuntimeConfig::default());
    if !matches!(cpu.config().isa.effective(), CpuIsa::Avx2 | CpuIsa::Avx512) {
        return;
    }
    let mut dst = vec![42.; 2048];
    let mut scores = vec![];
    for (n, m, start) in [
        (1023, 1023, 0),
        (1024, 2048, 0),
        (1024, 1024, 1),
        (1024, 1024, usize::MAX),
        (0, 0, 0),
    ] {
        let input = quantinfer_kernel::PagedGqa {
            queries: &[0.; 2048],
            keys: &[Arc::new(vec![0.; n])],
            values: &[Arc::new(vec![0.; m])],
            query_heads: 16,
            key_value_heads: 8,
            head_dim: 128,
            start_position: start,
        };
        assert!(cpu.gqa_paged(input, &mut dst, &mut scores).is_err());
        assert!(dst.iter().all(|&v| v == 42.));
    }
}

#[cfg(feature = "simd")]
mod w8_panels {
    use super::*;
    use quantinfer_core::Q8OutputPanels;

    fn input(m: usize, k: usize) -> Tensor {
        Tensor::from_f32(
            vec![m, k],
            (0..m * k)
                .map(|i| match i / 32 % 7 {
                    1 => 0.,
                    2 => 127.,
                    3 => -127.,
                    _ => ((i * 151 % 307) as f32 - 150.) / 19.,
                })
                .collect(),
        )
        .unwrap()
    }

    fn assert_bits(actual: &Tensor, expected: &Tensor) {
        assert_eq!(actual.shape(), expected.shape());
        for (a, b) in actual
            .as_f32()
            .unwrap()
            .iter()
            .zip(expected.as_f32().unwrap())
        {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    fn backend(isa: CpuIsa, threads: usize) -> CpuScalar {
        CpuScalar::with_config(CpuRuntimeConfig {
            isa,
            threads,
            workspace_reuse: true,
        })
    }

    #[test]
    fn grouped_signed_dot_matches_output_rows_and_checks_dispatch() {
        let strict = CpuScalar::new();
        assert!(!strict.supports_q8_panels());
        let q = q8_weight_fixture(32, 16);
        let p = Q8OutputPanels::pack(&q).unwrap();
        let x = input(1, 32);
        assert_bits(
            &strict.matmul_q8_panels(&x, &p).unwrap(),
            &strict.matmul_q8_0_output_rows(&x, &q).unwrap(),
        );
        let Ok(narrow) = backend(CpuIsa::Avx2, 1).with_integer_activations() else {
            return;
        };
        assert!(narrow.supports_q8_panels());
        assert_bits(
            &narrow.matmul_q8_panels(&x, &p).unwrap(),
            &narrow.matmul_q8_0_output_rows(&x, &q).unwrap(),
        );
        for (isa, threads) in [
            (CpuIsa::Avx2, 1),
            (CpuIsa::Avx2, 2),
            (CpuIsa::Avx512, 1),
            (CpuIsa::Avx512, 2),
        ] {
            let strict = backend(isa, threads);
            assert!(!strict.supports_q8_panels());
            let Ok(cpu) = strict.with_integer_activations() else {
                continue;
            };
            if !cpu.supports_q8_panels() {
                continue;
            }
            for (k, n) in [(32, 16), (96, 48), (1024, 64)] {
                let q = q8_weight_fixture(k, n);
                let alt = QuantizedTensor::from_blocks(
                    vec![k, 16],
                    q.blocks()[..k / 2]
                        .iter()
                        .enumerate()
                        .map(|(i, b)| Q8_0Block {
                            scale: ((i % 13) as f32 - 6.) / 37.,
                            values: b.values,
                        })
                        .collect(),
                )
                .unwrap();
                let p = Q8OutputPanels::pack(&q).unwrap();
                let r = Q8OutputPanels::pack(&alt).unwrap();
                for m in [1, 2, 3, 4, 5, 8, 16, 26, 128] {
                    let x = input(m, k);
                    let a = cpu.matmul_q8_0_output_rows(&x, &q).unwrap();
                    let b = cpu.matmul_q8_0_output_rows(&x, &alt).unwrap();
                    let calls = CpuScalar::q8_panel_calls();
                    let (avx2, vnni) = CpuScalar::q8_panel_counts();
                    let integer = CpuScalar::integer_projection_calls()[3];
                    let results = cpu.matmul_q8_panel_group(&x, &[&p, &r, &p]).unwrap();
                    assert_eq!(results.len(), 3);
                    for (y, reference) in results.iter().zip([&a, &b, &a]) {
                        assert_bits(y, reference);
                    }
                    assert_eq!(CpuScalar::q8_panel_calls(), calls + 3);
                    let (a2, v) = CpuScalar::q8_panel_counts();
                    let delta = (a2 - avx2, v - vnni);
                    assert!(delta == (3, 0) || (isa == CpuIsa::Avx512 && delta == (0, 3)));
                    assert_eq!(CpuScalar::integer_projection_calls()[3], integer + 3);
                }
            }
            let calls = CpuScalar::q8_panel_calls();
            let integer = CpuScalar::integer_projection_calls();
            let bad = Tensor::from_f32(vec![1, 32], vec![f32::NAN; 32]).unwrap();
            assert!(cpu.matmul_q8_panels(&bad, &p).is_err());
            assert!(cpu.matmul_q8_panels(&input(1, 64), &p).is_err());
            assert!(cpu.matmul_q8_panel_group(&x, &[]).unwrap().is_empty());
            assert_eq!(CpuScalar::q8_panel_calls(), calls);
            assert_eq!(CpuScalar::integer_projection_calls(), integer);
        }
    }

    #[test]
    fn avx2_panels_do_not_saturate_on_full_range_weights() {
        let Ok(cpu) = backend(CpuIsa::Avx2, 1).with_integer_activations() else {
            return;
        };
        let weights = QuantizedTensor::from_blocks(
            vec![32, 16],
            (0..16)
                .map(|j| Q8_0Block {
                    scale: 1.,
                    values: [if j % 2 == 0 { -128 } else { 127 }; 32],
                })
                .collect(),
        )
        .unwrap();
        let panels = Q8OutputPanels::pack(&weights).unwrap();
        let values = [-127., 127., 0., -127.];
        let input = Tensor::from_f32(
            vec![4, 32],
            values.into_iter().flat_map(|x| [x; 32]).collect(),
        )
        .unwrap();
        let out = cpu.matmul_q8_panels(&input, &panels).unwrap();
        for (r, row) in out.as_f32().unwrap().as_chunks::<16>().0.iter().enumerate() {
            for (j, &value) in row.iter().enumerate() {
                assert_eq!(
                    value,
                    values[r] * 32. * if j % 2 == 0 { -128. } else { 127. }
                );
            }
        }
    }

    #[test]
    #[ignore = "paired W8A8 output-row and SIMD panel measurements"]
    fn w8_panel_probe() {
        use std::time::Instant;
        let q = q8_weight_fixture(1024, 1024);
        let p = Q8OutputPanels::pack(&q).unwrap();
        for (isa, threads) in [
            (CpuIsa::Avx2, 1),
            (CpuIsa::Avx2, 2),
            (CpuIsa::Avx512, 1),
            (CpuIsa::Avx512, 2),
        ] {
            let Ok(cpu) = backend(isa, threads).with_integer_activations() else {
                continue;
            };
            if !cpu.supports_q8_panels() {
                continue;
            }
            for m in [1, 26, 128] {
                let x = input(m, 1024);
                let run = |i| {
                    if i == 0 {
                        cpu.matmul_q8_0_output_rows(&x, &q).unwrap()
                    } else {
                        cpu.matmul_q8_panels(&x, &p).unwrap()
                    }
                };
                let expected = run(0);
                assert_bits(&run(1), &expected);
                let mut ms = [Vec::with_capacity(7), Vec::with_capacity(7)];
                for sample in 0..7 {
                    for i in [sample % 2, 1 - sample % 2] {
                        let start = Instant::now();
                        let out = run(i);
                        ms[i].push(start.elapsed().as_secs_f64() * 1000.);
                        assert_bits(&out, &expected);
                    }
                }
                ms.iter_mut().for_each(|v| v.sort_by(f64::total_cmp));
                eprintln!(
                    "isa={isa:?} threads={threads} m={m} row_ms={:.5} panel_ms={:.5} ratio={:.4}",
                    ms[0][3],
                    ms[1][3],
                    ms[1][3] / ms[0][3]
                );
            }
        }
    }
}

#[cfg(feature = "simd")]
#[test]
fn integer_tiles_are_bit_exact_with_decode_and_uneven_thread_splits() {
    let k = 1024;
    let n = 37;
    let (q4, q5, q6) = k_weight_fixture(k, n);
    let q8 = q8_weight_fixture(k, n);
    for (isa, threads) in [CpuIsa::Avx2, CpuIsa::Avx512]
        .into_iter()
        .flat_map(|isa| [1, 2, 3].map(|t| (isa, t)))
    {
        let Ok(cpu) = CpuScalar::with_config(CpuRuntimeConfig {
            isa,
            threads,
            workspace_reuse: true,
        })
        .with_integer_activations() else {
            continue;
        };
        use quantinfer_core::DType;
        let wide = cpu.integer_dot.unwrap().k_isa() == quantinfer_backend_cpu_simd::SimdIsa::Avx512;
        let expected = if wide {
            (CpuIsa::Avx512, "k_q8_k_avx512_vnni")
        } else {
            (CpuIsa::Avx2, "k_q8_k_avx2")
        };
        for dtype in [DType::Q4_K, DType::Q5_K, DType::Q6_K] {
            let info = cpu.kernel_info(dtype, true);
            assert_eq!((info.isa, info.name), expected);
        }
        assert_eq!(cpu.kernel_info(DType::Q8_0, true).isa, CpuIsa::Avx2);
        let project = |x: &Tensor| {
            [
                cpu.matmul_q4_k_output_rows(x, &q4).unwrap(),
                cpu.matmul_q5_k_output_rows(x, &q5).unwrap(),
                cpu.matmul_q6_k_output_rows(x, &q6).unwrap(),
                cpu.matmul_q8_0_output_rows(x, &q8).unwrap(),
            ]
        };
        let input: Vec<_> = (0..129 * k)
            .map(|i| match i / k {
                0 => 0.,
                6 => -127.,
                11 => 127.,
                _ => ((i * 443 % 307) as f32 - 157.) / 19.,
            })
            .collect();
        let reference: Vec<_> = input
            .chunks_exact(k)
            .map(|x| project(&Tensor::from_f32(vec![1, k], x.to_vec()).unwrap()))
            .collect();
        for m in [
            1, 3, 4, 5, 7, 8, 9, 12, 15, 23, 24, 26, 27, 31, 32, 33, 64, 96, 128, 129,
        ] {
            let x = Tensor::from_f32(vec![m, k], input[..m * k].to_vec()).unwrap();
            let before = CpuScalar::k_panel_rows();
            for (kind, y) in project(&x).iter().enumerate() {
                assert_eq!(y.shape().dims(), &[m, n]);
                for (r, out) in y.as_f32().unwrap().chunks_exact(n).enumerate() {
                    let single = reference[r][kind].as_f32().unwrap();
                    assert!(
                        out.iter()
                            .zip(single)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "threads={threads}, m={m}, row={r}, format={kind}"
                    );
                }
            }
            let full = m <= 128 && m.is_multiple_of(32) && m / 32 >= cpu.effective_threads();
            let tiled = full || ((24..=32).contains(&m) && cpu.effective_threads() <= 2);
            let expected = 3 * m as u64 * u64::from(tiled);
            assert_eq!(CpuScalar::k_panel_rows() - before, expected);
        }
    }
}

#[cfg(feature = "simd")]
#[test]
#[ignore = "paired single-row and four-row integer products on one core"]
fn integer_tile_probe() {
    use quantinfer_backend_cpu_simd::{ActivationQ8, ActivationQ8K, IntegerDot, SimdIsa};
    use std::time::Instant;
    let Some(dot) = IntegerDot::avx2() else {
        return;
    };
    for k in [1024, 3072] {
        let n = 1024;
        let (q4, q5, q6) = k_weight_fixture(k, n);
        let q8 = q8_weight_fixture(k, n);
        let input: Vec<_> = (0..4 * k)
            .map(|i| ((i * 433 % 271) as f32 - 123.) / 17.)
            .collect();
        let q4_input = quantinfer_backend_cpu_simd::AffineQ8K::quantize_halves(
            SimdIsa::Avx2,
            input.as_chunks().0,
        )
        .unwrap();
        let q5_input = quantinfer_backend_cpu_simd::AffineQ8K::quantize_affine(
            SimdIsa::Avx2,
            input.as_chunks().0,
        )
        .unwrap();
        let q6_input = ActivationQ8K::quantize_blocks(SimdIsa::Avx2, input.as_chunks().0).unwrap();
        let b = ActivationQ8::quantize_blocks(SimdIsa::Avx2, input.as_chunks().0).unwrap();
        macro_rules! measure {
            ($w:ident,$x:ident,$one:ident,$four:ident) => {{
                let stride = $x.len() / 4;
                let run = |tiled: bool| {
                    let mut out = vec![0.; 4 * n];
                    for (j, w) in $w.blocks().chunks_exact(stride).enumerate() {
                        let cols = if tiled {
                            dot.$four(&$x, w)
                        } else {
                            std::array::from_fn(|r| dot.$one(&$x[r * stride..(r + 1) * stride], w))
                        };
                        for (r, v) in cols.into_iter().enumerate() {
                            out[r * n + j] = v;
                        }
                    }
                    out
                };
                let expected = run(false);
                assert_eq!(run(true), expected);
                let mut times = [Vec::new(), Vec::new()];
                for sample in 0..31 {
                    for i in [sample % 2, 1 - sample % 2] {
                        let start = Instant::now();
                        let y = run(i == 1);
                        times[i].push(start.elapsed().as_secs_f64() * 1e6);
                        assert!(expected
                            .iter()
                            .zip(&y)
                            .all(|(a, b)| a.to_bits() == b.to_bits()));
                    }
                }
                times
                    .iter_mut()
                    .for_each(|v| v.sort_unstable_by(f64::total_cmp));
                eprintln!(
                    "{} k={k} single_us={:.2} tile_us={:.2} ratio={:.4}",
                    stringify!($one),
                    times[0][15],
                    times[1][15],
                    times[1][15] / times[0][15]
                );
            }};
        }
        measure!(q4, q4_input, local_q4, local_q4_four);
        measure!(q5, q5_input, local_q5, local_q5_four);
        measure!(q6, q6_input, q6, q6_four);
        measure!(q8, b, q8, q8_four);
    }
}

#[cfg(feature = "simd")]
#[test]
fn grouped_k_products_reuse_activations_without_changing_bits_or_counting_errors() {
    let (q4, q5, q6) = k_weight_fixture(1024, 37);
    let (k4, k5, k6) = k_weight_fixture(1024, 17);
    let (bad, _, _) = k_weight_fixture(256, 17);
    for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
        for threads in [1, 2, 3] {
            let strict = CpuScalar::with_config(CpuRuntimeConfig {
                isa,
                threads,
                workspace_reuse: true,
            });
            assert!(!strict.supports_k_groups());
            let Ok(cpu) = strict.with_integer_activations() else {
                continue;
            };
            assert!(cpu.supports_k_groups());
            for rows in [1, 2, 4, 7, 8, 11, 12, 13, 26, 32, 64, 128] {
                let x = Tensor::from_f32(
                    vec![rows, 1024],
                    (0..rows * 1024)
                        .map(|i| ((i * 197) % 353) as f32 * 0.09 - 14.)
                        .collect(),
                )
                .unwrap();
                macro_rules! pair {
                    ($one:ident,$group:ident,$q:ident,$k:ident,$idx:literal) => {{
                        let a = cpu.$one(&x, &$q).unwrap();
                        let b = cpu.$one(&x, &$k).unwrap();
                        let before = CpuScalar::k_input_batches();
                        let panels = CpuScalar::k_panel_rows();
                        let mut counts = CpuScalar::integer_projection_calls();
                        let out = cpu.$group(&x, &[&$q, &$k, &$k]).unwrap();
                        assert_eq!(out.len(), 3);
                        let expected = if cpu.use_k_panel(&x) {
                            3 * rows as u64
                        } else {
                            0
                        };
                        assert_eq!(CpuScalar::k_panel_rows() - panels, expected);
                        for (actual, want) in out.iter().zip([&a, &b, &b]) {
                            assert_eq!(actual.shape(), want.shape());
                            assert!(actual
                                .as_f32()
                                .unwrap()
                                .iter()
                                .zip(want.as_f32().unwrap())
                                .all(|(a, b)| a.to_bits() == b.to_bits()));
                        }
                        counts[$idx] += 3;
                        assert_eq!(CpuScalar::integer_projection_calls(), counts);
                        assert_eq!(CpuScalar::k_input_batches(), before + 1);
                    }};
                }
                pair!(matmul_q4_k_output_rows, matmul_q4_k_group, q4, k4, 0);
                pair!(matmul_q5_k_output_rows, matmul_q5_k_group, q5, k5, 1);
                pair!(matmul_q6_k_output_rows, matmul_q6_k_group, q6, k6, 2);
                let panels = CpuScalar::k_panel_rows();
                let before = (
                    CpuScalar::k_input_batches(),
                    CpuScalar::integer_projection_calls(),
                );
                assert!(cpu.matmul_q4_k_group(&x, &[]).unwrap().is_empty());
                assert!(cpu.matmul_q4_k_group(&x, &[&q4, &bad]).is_err());
                assert_eq!(panels, CpuScalar::k_panel_rows());
                assert_eq!(
                    before,
                    (
                        CpuScalar::k_input_batches(),
                        CpuScalar::integer_projection_calls()
                    )
                );
            }
        }
    }
}

#[cfg(feature = "simd")]
#[test]
#[ignore = "release measurement of shared K activation quantization and worker scheduling"]
fn grouped_k_probe() {
    use std::time::Instant;
    let (q4, q5, q6) = k_weight_fixture(1024, 2048);
    let (k4, k5, k6) = k_weight_fixture(1024, 1024);
    for threads in [1, 2] {
        let Ok(cpu) = CpuScalar::with_config(CpuRuntimeConfig {
            isa: CpuIsa::detect(),
            threads,
            workspace_reuse: true,
        })
        .with_integer_activations() else {
            return;
        };
        for m in [1, 26, 128] {
            let x = Tensor::from_f32(
                vec![m, 1024],
                (0..m * 1024)
                    .map(|i| ((i * 97) % 431) as f32 / 79. - 2.)
                    .collect(),
            )
            .unwrap();
            macro_rules! compare {
                ($one:ident,$group:ident,$q:ident,$k:ident) => {{
                    let weights = [&$q, &$k, &$k];
                    let run = |i| {
                        if i == 0 {
                            weights
                                .iter()
                                .map(|w| cpu.$one(&x, w).unwrap())
                                .collect::<Vec<_>>()
                        } else {
                            cpu.$group(&x, &weights).unwrap()
                        }
                    };
                    let reference = run(0);
                    let mut ratios = Vec::new();
                    for pair in 0..10 {
                        let mut ms = [0.; 2];
                        for i in [pair % 2, 1 - pair % 2] {
                            let start = Instant::now();
                            let output = run(i);
                            ms[i] = start.elapsed().as_secs_f64() * 1e3;
                            assert_eq!(output, reference);
                        }
                        if pair > 0 {
                            ratios.push(ms[1] / ms[0])
                        }
                    }
                    ratios.sort_by(f64::total_cmp);
                    eprintln!(
                        "{} threads={threads} rows={m} paired={:.4}",
                        stringify!($q),
                        ratios[4]
                    );
                }};
            }
            compare!(matmul_q4_k_output_rows, matmul_q4_k_group, q4, k4);
            compare!(matmul_q5_k_output_rows, matmul_q5_k_group, q5, k5);
            compare!(matmul_q6_k_output_rows, matmul_q6_k_group, q6, k6);
        }
    }
}

#[cfg(feature = "simd")]
#[test]
fn parallel_fma_columns_match_one_worker_at_short_prompt_boundaries() {
    use quantinfer_backend_cpu_simd::{FloatTile, SimdIsa};
    for (isa, simd, n) in [
        (CpuIsa::Avx2, SimdIsa::Avx2, 512),
        (CpuIsa::Avx2, SimdIsa::Avx2, 1024),
        (CpuIsa::Avx512, SimdIsa::Avx512, 512),
    ] {
        if FloatTile::full_fma(simd).is_none() {
            continue;
        }
        let backend = |threads| {
            CpuScalar::with_config(CpuRuntimeConfig {
                isa,
                threads,
                workspace_reuse: true,
            })
            .with_fused_prefill()
            .unwrap()
        };
        let (one, two) = (backend(1), backend(2));
        let k = 513;
        let input = |i: usize| ((i * 719 + 123) % 1583) as f32 / 721. - 1.;
        let x: Vec<_> = (0..32 * k).map(input).collect();
        let w: Vec<_> = (0..k * n).map(|i| input(3 * i)).collect();
        for rows in [23, 24, 25, 26, 31, 32] {
            let x = &x[..rows * k];
            let expected = one.matmul_rows(x, &w, rows, k, n).unwrap();
            let before = CpuScalar::float_projection_calls();
            let fused = CpuScalar::fused_projection_calls();
            let got = two.matmul_rows(x, &w, rows, k, n).unwrap();
            assert_eq!(CpuScalar::float_projection_calls().wrapping_sub(before), 1);
            assert_eq!(CpuScalar::fused_projection_calls().wrapping_sub(fused), 1);
            assert!(got
                .iter()
                .zip(expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }
}

#[cfg(feature = "simd")]
#[test]
fn fused_float_prefill_preserves_k_order_with_one_rounding_and_skips_decode() {
    use half::{bf16, f16};
    use quantinfer_core::DType;
    assert!(CpuScalar::new().with_fused_prefill().is_err());
    let k = 69;
    let n = 64;
    let data = |i: usize| ((i * 911 + 137) % 3041) as f32 / 1301. - 1.;
    let weights: Vec<_> = (0..k * n).map(data).collect();
    for (isa, threads) in [
        (CpuIsa::Avx2, 1),
        (CpuIsa::Avx2, 2),
        (CpuIsa::Avx512, 1),
        (CpuIsa::Avx512, 2),
    ] {
        let strict = CpuScalar::with_config(CpuRuntimeConfig {
            isa,
            threads,
            workspace_reuse: true,
        });
        let Ok(fused) = strict.with_fused_prefill() else {
            continue;
        };
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let bits = weights
                .iter()
                .map(|&x| {
                    if dtype == DType::F16 {
                        f16::from_f32(x).to_bits()
                    } else {
                        bf16::from_f32(x).to_bits()
                    }
                })
                .collect::<Vec<_>>();
            let w = match dtype {
                DType::F16 => bits.iter().map(|&b| f16::from_bits(b).to_f32()).collect(),
                DType::BF16 => bits.iter().map(|&b| bf16::from_bits(b).to_f32()).collect(),
                _ => weights.clone(),
            };
            let matrix = Tensor::from_f32(vec![k, n], w.clone()).unwrap();
            if dtype != DType::F32 && !strict.supports_compact_float(dtype, &[k, n]) {
                continue;
            }
            for rows in [1, 7, 8, 9, 10, 12, 13, 17, 19, 24, 26, 28, 30, 31, 32, 65] {
                let x = (0..rows * k).map(|i| data(i * 3 + 11)).collect::<Vec<_>>();
                let input = Tensor::from_f32(vec![rows, k], x.clone()).unwrap();
                let run = |cpu: CpuScalar| {
                    if dtype == DType::F32 {
                        cpu.matmul(&input, &matrix).unwrap()
                    } else {
                        cpu.matmul_compact_float(&input, dtype, &[k, n], &bits)
                            .unwrap()
                    }
                };
                let before = CpuScalar::fused_projection_calls();
                let control = run(strict);
                assert_eq!(CpuScalar::fused_projection_calls(), before);
                let got = run(fused);
                assert_eq!(
                    CpuScalar::fused_projection_calls().wrapping_sub(before),
                    u64::from(rows >= 8)
                );
                if rows < 8 {
                    assert_eq!(got, control);
                    continue;
                }
                assert_ne!(got, control);
                for (index, &value) in got.as_f32().unwrap().iter().enumerate() {
                    let mut expected = 0f32;
                    for i in 0..k {
                        expected = x[(index / n) * k + i].mul_add(w[i * n + index % n], expected);
                    }
                    assert_eq!(
                        value.to_bits(),
                        expected.to_bits(),
                        "{isa:?} {threads} {dtype:?} {rows} {index}"
                    );
                }
            }
        }
    }
}

#[cfg(feature = "simd")]
#[test]
#[ignore = "manual paired release-mode FMA probe"]
fn fused_prefill_probe() {
    use std::hint::black_box;
    use std::time::Instant;
    let k = 1024;
    let n = 1024;
    let data = |i: usize| ((i * 7919 + 17) % 4019) as f32 / 2143. - 1.;
    let w = Tensor::from_f32(vec![k, n], (0..k * n).map(data).collect()).unwrap();
    for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
        let strict = CpuScalar::with_config(CpuRuntimeConfig {
            isa,
            threads: 1,
            workspace_reuse: true,
        });
        let Ok(fused) = strict.with_fused_prefill() else {
            continue;
        };
        for rows in [8, 26, 128] {
            let x = Tensor::from_f32(
                vec![rows, k],
                (0..rows * k).map(|i| data(i * 3 + 11)).collect(),
            )
            .unwrap();
            let mut times = Vec::new();
            let mut max_error = 0f32;
            for trial in 0..12 {
                let mut pair = [0.; 2];
                let mut results = [None, None];
                for i in [trial % 2, 1 - trial % 2] {
                    let start = Instant::now();
                    let result = black_box([strict, fused][i].matmul(&x, &w).unwrap());
                    pair[i] = start.elapsed().as_secs_f64();
                    results[i] = Some(result);
                }
                let (a, b) = (results[0].as_ref().unwrap(), results[1].as_ref().unwrap());
                for (x, y) in a.as_f32().unwrap().iter().zip(b.as_f32().unwrap()) {
                    assert!(x.is_finite() && y.is_finite());
                    max_error = max_error.max((x - y).abs());
                }
                if trial > 0 {
                    times.push(pair[1] / pair[0]);
                }
            }
            times.sort_by(f64::total_cmp);
            eprintln!(
                "FMA {isa:?} rows={rows} ratio={:.4} max_abs={max_error}",
                times[5]
            );
        }
    }
}

#[cfg(feature = "simd")]
#[test]
#[ignore = "release-only 32-row AVX2 or VNNI versus four-row K projections, including activation packing"]
fn k_panel_probe() {
    use quantinfer_backend_cpu_simd::SimdIsa;
    use std::time::Instant;
    for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
        for threads in [1, 2] {
            let cpu = CpuScalar::with_config(CpuRuntimeConfig {
                isa,
                threads,
                workspace_reuse: true,
            })
            .with_integer_activations()
            .unwrap();
            let dot = cpu.integer_dot.unwrap();
            if isa == CpuIsa::Avx512 && dot.k_isa() != SimdIsa::Avx512 {
                continue;
            }
            for m in [26, 128] {
                for k in [1024, 2048, 3072] {
                    let (q4, q5, q6) = k_weight_fixture(k, 1024);
                    let x = Tensor::from_f32(
                        vec![m, k],
                        (0..m * k)
                            .map(|i| ((i * 197 % 353) as f32 - 160.) / 19.)
                            .collect(),
                    )
                    .unwrap();
                    macro_rules! measure {
                        ($weights:ident,$single:ident,$four:ident,$project:ident,$ty:ident,$quantize:ident) => {{
                            let before = CpuScalar::k_panel_rows();
                            let mut ratios = Vec::new();
                            for trial in 0..12 {
                                let mut out = [None, None];
                                let mut times = [0.; 2];
                                for i in [trial % 2, 1 - trial % 2] {
                                    let start = Instant::now();
                                    let y = if i == 0 {
                                        cpu.integer_rows(
                                            &x,
                                            $weights.shape(),
                                            $weights.blocks(),
                                            quantinfer_backend_cpu_simd::$ty::$quantize,
                                            |a, w| dot.$single(a, w),
                                            |a, w| dot.$four(a, w),
                                        )
                                    } else {
                                        cpu.$project(&x, &$weights)
                                    }
                                    .unwrap();
                                    times[i] = start.elapsed().as_secs_f64();
                                    out[i] = Some(y);
                                }
                                let [a, b] = out.map(Option::unwrap);
                                assert!(a
                                    .as_f32()
                                    .unwrap()
                                    .iter()
                                    .zip(b.as_f32().unwrap())
                                    .all(|(a, b)| a.to_bits() == b.to_bits()));
                                if trial > 0 {
                                    ratios.push(times[1] / times[0]);
                                }
                            }
                            assert_eq!(CpuScalar::k_panel_rows() - before, m as u64 * 12);
                            ratios.sort_by(f64::total_cmp);
                            eprintln!(
                                "PANEL {} isa={isa:?} rows={m} threads={threads} k={k} ratio={:.4}",
                                stringify!($weights),
                                ratios[5]
                            );
                        }};
                    }
                    measure!(
                        q4,
                        local_q4,
                        local_q4_four,
                        matmul_q4_k_output_rows,
                        AffineQ8K,
                        quantize_halves
                    );
                    measure!(
                        q5,
                        local_q5,
                        local_q5_four,
                        matmul_q5_k_output_rows,
                        AffineQ8K,
                        quantize_affine
                    );
                    measure!(
                        q6,
                        q6,
                        q6_four,
                        matmul_q6_k_output_rows,
                        ActivationQ8K,
                        quantize_blocks
                    );
                }
            }
        }
    }
}

#[cfg(feature = "simd")]
#[test]
fn native_bf16_dispatch_rounds_activations_keeps_f32_sums_and_excludes_decode() {
    use half::bf16;
    use quantinfer_core::DType;
    let backend = |isa| {
        CpuScalar::with_config(CpuRuntimeConfig {
            isa,
            threads: 2,
            workspace_reuse: true,
        })
    };
    assert!(CpuScalar::new().with_bf16_prefill().is_err());
    assert!(backend(CpuIsa::Avx2).with_bf16_prefill().is_err());
    let strict = backend(CpuIsa::Avx512);
    let available = {
        #[cfg(target_arch = "x86_64")]
        {
            CpuIsa::Avx512.effective() == CpuIsa::Avx512
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512bf16")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    };
    let native = strict.with_bf16_prefill();
    assert_eq!(native.is_ok(), available);
    let Ok(native) = native else {
        println!("native BF16 unavailable, verified explicit decline");
        return;
    };
    for (k, n) in [
        (1, 32),
        (31, 64),
        (32, 32),
        (63, 32),
        (64, 96),
        (65, 32),
        (129, 64),
    ] {
        let sample = |i: usize| ((i * 107 + 41) % 521) as f32 / 153. - 1.7;
        let bits = (0..k * n)
            .map(|i| bf16::from_f32(sample(i)).to_bits())
            .collect::<Vec<_>>();
        for m in [1, 7, 8, 9, 10, 11, 26, 28, 30, 32, 65] {
            let x = (0..m * k).map(|i| sample(3 * i + 59)).collect::<Vec<_>>();
            let input = Tensor::from_f32(vec![m, k], x.clone()).unwrap();
            let compute = |cpu: CpuScalar, dtype| {
                cpu.matmul_compact_float(&input, dtype, &[k, n], &bits)
                    .unwrap()
            };
            let before = CpuScalar::bf16_prefill_calls();
            let control = compute(strict, DType::BF16);
            assert_eq!(compute(native, DType::F16), compute(strict, DType::F16));
            assert_eq!(CpuScalar::bf16_prefill_calls(), before);
            let got = compute(native, DType::BF16);
            assert_eq!(
                CpuScalar::bf16_prefill_calls().wrapping_sub(before),
                u64::from(m >= 8)
            );
            if m < 8 {
                assert_eq!(got, control);
                continue;
            }
            let y = got.as_f32().unwrap();
            for r in 0..m {
                for col in 0..n {
                    let mut sum = 0f64;
                    let mut norm = 0f64;
                    for d in 0..k {
                        let product = bf16::from_f32(x[r * k + d]).to_f64()
                            * bf16::from_bits(bits[d * n + col]).to_f64();
                        sum += product;
                        norm += product.abs();
                    }
                    let error = (f64::from(y[r * n + col]) - sum).abs();
                    assert!(
                        error <= norm * 2e-6,
                        "m={m} k={k} n={n} row={r} col={col} error={error}"
                    );
                }
            }
        }
    }
    println!("verified native AVX512 BF16 prefill and strict decode");
}

#[cfg(feature = "simd")]
#[test]
fn native_bf16_two_workers_split_only_eligible_projections_and_count_once() {
    check_bf16_workers(false);
}

#[cfg(feature = "simd")]
#[test]
fn fused_bf16_two_workers_split_only_complete_register_tiles_and_count_once() {
    check_bf16_workers(true);
}

#[cfg(feature = "simd")]
fn check_bf16_workers(use_fma: bool) {
    let make = |threads| {
        let cpu = CpuScalar::with_config(CpuRuntimeConfig {
            isa: CpuIsa::Avx512,
            threads,
            workspace_reuse: true,
        });
        if use_fma {
            cpu.with_fused_prefill()
        } else {
            cpu.with_bf16_prefill()
        }
    };
    let Ok(cpu) = make(2) else { return };
    let single = make(1).unwrap();
    let (k, n) = (1025, 1024);
    let bits: Vec<_> = (0..k * n)
        .map(|i| half::bf16::from_f32((i * 397 % 3499) as f32 / 897. - 1.99).to_bits())
        .collect();
    // At 63 rows only the single worker gets a full 32-row block.
    // At 64 both workers do, and 65 adds an independent one-row tail.
    for m in [13, 15, 16, 25, 26, 27, 32, 33, 63, 64, 65] {
        let lhs = Tensor::from_f32(
            vec![m, k],
            (0..m * k)
                .map(|i| (i * 53 % 967) as f32 / 431. - 1.)
                .collect(),
        )
        .unwrap();
        let x = lhs.as_f32().unwrap();
        assert!(single.split_bf16_rows(x, &bits, m, k, n).unwrap().is_none());
        let split = cpu.split_bf16_rows(x, &bits, m, k, n).unwrap();
        assert_eq!(
            split.is_some(),
            if use_fma {
                m == 26
            } else {
                (16..=32).contains(&m)
            }
        );
        let run = |backend: CpuScalar| {
            backend
                .matmul_compact_float(&lhs, quantinfer_core::DType::BF16, &[k, n], &bits)
                .unwrap()
        };
        let control = run(single);
        let calls = || {
            [
                CpuScalar::float_projection_calls(),
                CpuScalar::compact_projection_calls(),
                CpuScalar::bf16_prefill_calls(),
                CpuScalar::fused_projection_calls(),
            ]
        };
        let [float, compact, native, fused] = calls();
        let actual = run(cpu);
        assert_eq!(
            calls(),
            [
                float + 1,
                compact + 1,
                native + u64::from(!use_fma),
                fused + u64::from(use_fma)
            ]
        );
        let expected = control.as_f32().unwrap();
        let assert_bits = |output: &[f32]| {
            assert_eq!(output.len(), expected.len());
            for (&a, &b) in output.iter().zip(expected) {
                assert!(a.is_finite());
                assert_eq!(a.to_bits(), b.to_bits());
            }
        };
        assert_bits(actual.as_f32().unwrap());
        if let Some(direct) = split {
            assert_bits(&direct);
        }
    }
}

#[cfg(feature = "simd")]
#[test]
#[ignore = "paired compact FMA and native BF16 projection on a capable host"]
fn native_bf16_prefill_probe() {
    use half::bf16;
    use quantinfer_core::DType;
    use std::{hint::black_box, time::Instant};
    let mut state = 331u32;
    let mut random = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state as i32 as f32 / (1u32 << 31) as f32
    };
    // Include both expansion and reduction in the FFN. The three
    // strides exercise different cache footprints at the same row count.
    for (k, n) in [(1024, 1024), (1024, 3072), (3072, 1024)] {
        let weights = (0..k * n)
            .map(|_| bf16::from_f32(random()).to_bits())
            .collect::<Vec<_>>();
        for threads in [1, 2] {
            let cpu = CpuScalar::with_config(CpuRuntimeConfig {
                isa: CpuIsa::Avx512,
                threads,
                workspace_reuse: true,
            });
            assert_eq!(cpu.effective_threads(), threads);
            let methods = [
                cpu.with_fused_prefill().unwrap(),
                cpu.with_bf16_prefill()
                    .expect("native AVX-512 BF16 hardware required"),
            ];
            for m in [8, 26, 128] {
                let input =
                    Tensor::from_f32(vec![m, k], (0..m * k).map(|_| random()).collect()).unwrap();
                let mut times = [[0u128; 7]; 2];
                let mut relative = 0.;
                for i in 0..8 {
                    let mut results = [None, None];
                    for j in [i % 2, 1 - i % 2] {
                        let start = Instant::now();
                        let before = CpuScalar::bf16_prefill_calls();
                        let y = methods[j]
                            .matmul_compact_float(&input, DType::BF16, &[k, n], &weights)
                            .unwrap();
                        let elapsed = start.elapsed().as_nanos();
                        assert_eq!(
                            CpuScalar::bf16_prefill_calls().wrapping_sub(before),
                            j as u64
                        );
                        if i > 0 {
                            times[j][i - 1] = elapsed;
                        }
                        results[j] = Some(black_box(y));
                    }
                    let [Some(a), Some(b)] = results else {
                        unreachable!()
                    };
                    let mut err = 0f64;
                    let mut norm = 0f64;
                    for (&x, &y) in a.as_f32().unwrap().iter().zip(b.as_f32().unwrap()) {
                        err += f64::from(x - y).powi(2);
                        norm += f64::from(x).powi(2);
                    }
                    relative = (err / norm).sqrt();
                    assert!(relative < 0.005);
                }
                for t in &mut times {
                    t.sort_unstable();
                }
                eprintln!("BF16 threads={threads} m={m} k={k} n={n} fma_ns={} native_ns={} relative_l2={relative:.6}",times[0][3],times[1][3]);
                if threads == 2 && m == 26 {
                    probe_bf16_column_split(methods[1], input.as_f32().unwrap(), &weights, k, n);
                }
            }
        }
    }
}

// Compare scheduling on the same native hardware, independently of
// the FMA reference and of differences between hosted runners.
#[cfg(feature = "simd")]
fn probe_bf16_column_split(cpu: CpuScalar, x: &[f32], w: &[u16], k: usize, n: usize) {
    use quantinfer_backend_cpu_simd::{FloatTile, SimdIsa};
    use std::{hint::black_box, time::Instant};

    let tile = FloatTile::native_bf16(SimdIsa::Avx512).unwrap();
    let rows = x.len() / k;
    let mut timings = [[0; 9]; 2];
    for trial in 0..10 {
        let mut results = [Vec::new(), Vec::new()];
        for j in [trial % 2, 1 - trial % 2] {
            let start = Instant::now();
            let values = if j == 0 {
                cpu.float_rows(x, w, rows, k, n, tile).unwrap()
            } else {
                cpu.split_bf16_rows(x, w, rows, k, n).unwrap().unwrap()
            };
            let elapsed = start.elapsed().as_nanos();
            if trial > 0 {
                timings[j][trial - 1] = elapsed;
            }
            results[j] = black_box(values);
        }
        let [a, b] = results;
        assert_eq!(a.len(), rows * n);
        assert_eq!(b.len(), a.len());
        assert!(a.iter().zip(&b).all(|(r, c)| r.to_bits() == c.to_bits()));
    }
    for t in &mut timings {
        t.sort_unstable();
    }
    eprintln!(
        "BF16 split m={rows} k={k} n={n} rows_ns={} columns_ns={}",
        timings[0][4], timings[1][4]
    );
}

#[cfg(feature = "simd")]
#[test]
#[ignore = "release comparison of compact tiled and streaming single-token projections"]
fn compact_row_stream_probe() {
    use quantinfer_core::DType;
    use std::{hint::black_box, time::Instant};
    // Rotate two independent sets of weights so neither side receives
    // a just-read matrix from its paired invocation. Each matched pair
    // still contains identical bits at the same coordinates.
    let copies = if std::env::var_os("QUANTINFER_GEMV_HOT").is_some() {
        1
    } else {
        32
    };
    let bank: Vec<_> = (0..copies * 3072 * 1024)
        .map(|i| (0x3200 + i * 7 % 1024) as u16)
        .collect();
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
            for ty in [DType::F16, DType::BF16] {
                let Some(tile) =
                    quantinfer_backend_cpu_simd::FloatTile::compact(cpu.float_isa().unwrap(), ty)
                else {
                    continue;
                };
                for (k, n) in [
                    (1024, 1024),
                    (1024, 2048),
                    (1024, 3072),
                    (2048, 1024),
                    (3072, 1024),
                ] {
                    let x = Tensor::from_f32(
                        vec![1, k],
                        (0..k).map(|i| (i % 103) as f32 / 53. - 1.).collect(),
                    )
                    .unwrap();
                    let mut ratios = vec![];
                    let mut times = [vec![], vec![]];
                    for trial in 0..22 {
                        let mut outputs = [None, None];
                        let mut elapsed = [0.; 2];
                        for i in [trial % 2, 1 - trial % 2] {
                            let pos = (trial * 2 + i) % copies * k * n;
                            let w = black_box(&bank[pos..pos + k * n]);
                            let t = Instant::now();
                            let y = if i == 0 {
                                let y = cpu
                                    .float_rows(x.as_f32().unwrap(), w, 1, k, n, tile)
                                    .unwrap();
                                Tensor::from_f32(vec![1, n], y).unwrap()
                            } else {
                                cpu.matmul_compact_float(&x, ty, &[k, n], w).unwrap()
                            };
                            elapsed[i] = t.elapsed().as_secs_f64() * 1e6;
                            outputs[i] = Some(y);
                        }
                        let [a, b] = outputs.map(Option::unwrap);
                        assert!(a
                            .as_f32()
                            .unwrap()
                            .iter()
                            .zip(b.as_f32().unwrap())
                            .all(|(u, v)| u.to_bits() == v.to_bits()));
                        if trial > 0 {
                            ratios.push(elapsed[1] / elapsed[0]);
                            for i in 0..2 {
                                times[i].push(elapsed[i]);
                            }
                        }
                    }
                    ratios.sort_by(f64::total_cmp);
                    for x in &mut times {
                        x.sort_by(f64::total_cmp);
                    }
                    eprintln!(
                        "STREAM {isa:?} {threads} {ty:?} {k} {n} {:.1} {:.1} {:.4}",
                        times[0][10], times[1][10], ratios[10]
                    );
                }
            }
        }
    }
}
