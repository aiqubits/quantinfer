use super::{CpuIsa, CpuRuntimeConfig, CpuScalar};
use quantinfer_core::{
    Q4KBlock, Q4_0Block, Q5KBlock, Q6KBlock, Q8_0Block, QuantizedTensor, QuantizedTensor4,
    QuantizedTensorQ4K, QuantizedTensorQ5K, QuantizedTensorQ6K, Tensor,
};
use quantinfer_kernel::KernelBackend;

/// Opt-in measurement of the actual K output-row kernels. Save every output bit
/// when comparing revisions; timings alone cannot establish a safe optimization.
#[test]
#[ignore = "manual release-mode K output-row measurement"]
fn k_output_rows_kernel_probe() {
    use std::io::Write;
    use std::time::Instant;
    let (inner, outputs) = (1024, 1024);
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
    let mut bits = std::fs::File::create(
        std::env::var("QUANTINFER_K_PROBE_OUTPUT").expect("set output bit archive path"),
    )
    .unwrap();
    for rows in [1, 26, 256] {
        let lhs = Tensor::from_f32(
            vec![rows, inner],
            (0..rows * inner)
                .map(|i| (i % 31) as f32 / 17.0 - 0.9)
                .collect(),
        )
        .unwrap();
        for threads in [1, 2] {
            let backend = CpuScalar::with_config(CpuRuntimeConfig {
                isa: CpuIsa::Avx2,
                threads,
                workspace_reuse: true,
            });
            for kind in 0..3 {
                let run = || match kind {
                    0 => backend.matmul_q4_k_output_rows(&lhs, &q4).unwrap(),
                    1 => backend.matmul_q5_k_output_rows(&lhs, &q5).unwrap(),
                    _ => backend.matmul_q6_k_output_rows(&lhs, &q6).unwrap(),
                };
                let expected = run();
                for &value in expected.as_f32().unwrap() {
                    bits.write_all(&value.to_bits().to_le_bytes()).unwrap();
                }
                for sample in 0..3 {
                    let start = Instant::now();
                    let actual = std::hint::black_box(run());
                    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
                    assert_eq!(actual, expected);
                    println!(
                        "{{\"kind\":\"q{}_k\",\"rows\":{rows},\"inner\":{inner},\"outputs\":{outputs},\"threads\":{threads},\"effective_threads\":{},\"effective_isa\":\"{:?}\",\"sample\":{sample},\"elapsed_ms\":{elapsed_ms}}}",
                        kind + 4,
                        backend.effective_threads(),
                        backend.config().isa.effective(),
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
                    .matmul_output_rows_k(&lhs, &shape, outputs * inner / 256, 256, |b, decoded| {
                        calls.fetch_add(1, Ordering::Relaxed);
                        decoded.copy_from_slice(&weights[b * 256..(b + 1) * 256]);
                    })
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

#[test]
fn shared_transpose_matmul_preserves_reductions_without_materializing_the_head() {
    for (inner, columns) in [(17, 37), (256, 1033)] {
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
                assert_eq!(backend.matmul(&lhs, &transpose).unwrap(), expected);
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
fn causal_attention_keeps_scalar_bits_with_grouping_offsets_tails_and_isa_fallbacks() {
    use quantinfer_kernel::{CausalAttention, CausalAttentionParams};
    for (tokens, key_tokens, query_heads, key_value_heads, head_dim, start_position) in [
        (1, 1, 1, 1, 1, 0),
        (1, 3, 4, 2, 3, 1),
        (2, 7, 6, 2, 7, 3),
        (3, 17, 4, 1, 9, 7),
        (1, 129, 16, 8, 128, 128),
        (4, 257, 16, 8, 128, 250),
        (1, 2048, 16, 8, 128, 2047),
        (8, 31, 8, 8, 33, 23),
        (2, 19, 4, 2, 129, 16),
        (3, 35, 6, 3, 127, 32),
    ] {
        let params = CausalAttentionParams {
            query_heads,
            key_value_heads,
            head_dim,
            key_tokens,
            start_position,
        };
        let data = |count, seed| {
            (0..count)
                .map(|i| ((i * 17 + seed) % 71) as f32 / 13.0 - 2.0)
                .collect::<Vec<_>>()
        };
        let query = Tensor::from_f32(
            vec![tokens, query_heads, head_dim],
            data(tokens * query_heads * head_dim, 5),
        )
        .unwrap();
        let keys = data(key_tokens * key_value_heads * head_dim, 11);
        let values = data(keys.len(), 19);
        let input = CausalAttention::new(&query, &keys, &values, params).unwrap();
        let expected = input.compute(&mut Vec::new()).unwrap();
        let expected: Vec<_> = expected
            .as_f32()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        for isa in [CpuIsa::Scalar, CpuIsa::Avx2, CpuIsa::Avx512, CpuIsa::Neon] {
            for threads in [1, 4] {
                let backend = CpuScalar::with_config(CpuRuntimeConfig {
                    isa,
                    threads,
                    workspace_reuse: true,
                });
                let mut workspace = Vec::with_capacity(key_tokens);
                let pointer = workspace.as_ptr();
                let actual = backend.causal_attention(input, &mut workspace).unwrap();
                assert_eq!(
                    actual
                        .as_f32()
                        .unwrap()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    expected,
                    "{isa:?}/{threads}: {params:?}"
                );
                assert_eq!(workspace.as_ptr(), pointer);
                assert_eq!(workspace.capacity(), key_tokens);
                let info = backend.attention_kernel_info();
                let expected_isa =
                    if matches!(isa, CpuIsa::Avx2 | CpuIsa::Avx512) && isa.effective() == isa {
                        isa
                    } else {
                        CpuIsa::Scalar
                    };
                assert_eq!(
                    info.qk.isa,
                    if expected_isa == CpuIsa::Scalar {
                        CpuIsa::Scalar
                    } else {
                        CpuIsa::Avx2
                    }
                );
                assert_eq!(info.av.isa, expected_isa);
            }
        }
    }
}
