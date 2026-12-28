use super::*;
use quantinfer_backend_cpu::CpuScalar;
use quantinfer_core::{QuantizationScheme, TensorStorageDescriptor};
use quantinfer_format::{qif, GgufWriter, ModelManifest, TensorManifest};
use quantinfer_quant::{quantize_q4_0, quantize_q4_k, quantize_q5_k, quantize_q6_k, quantize_q8_0};
use std::collections::BTreeMap;

#[test]
fn tied_head_sharing_checks_both_physical_orientations_and_preserves_explicit_mismatches() {
    use quantinfer_format::GgufValue;
    for output_rows in [false, true] {
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let mut writer = GgufWriter::new();
            if output_rows {
                writer.insert_metadata("qwen3.embedding_length", GgufValue::U32(2));
                writer
                    .add_f32_tensor("token_embd.weight", vec![2, 3], &[1., 2., 3., 4., 5., 6.])
                    .unwrap();
            }
            let values = if output_rows {
                vec![1., 2., 3., 4., 5., 6.]
            } else {
                vec![1., 3., 5., 2., 4., 6.]
            };
            match dtype {
                DType::F32 => writer
                    .add_f32_tensor("output.weight", vec![2, 3], &values)
                    .unwrap(),
                DType::F16 => writer
                    .add_f16_tensor("output.weight", vec![2, 3], &values)
                    .unwrap(),
                DType::BF16 => writer
                    .add_bf16_tensor("output.weight", vec![2, 3], &values)
                    .unwrap(),
                _ => unreachable!(),
            }
            let reader = GgufReader::open(writer.finish().unwrap()).unwrap();
            let mut embedding = Tensor::from_f32(vec![3, 2], vec![1., 2., 3., 4., 5., 6.]).unwrap();
            let head = try_shared_lm_head(&reader, "output.weight", &mut embedding, false)
                .unwrap()
                .unwrap();
            assert_eq!(
                head.shared_transpose_source_f32().unwrap().as_ptr(),
                embedding.as_f32().unwrap().as_ptr()
            );
            assert_eq!(head.as_f32().unwrap(), &[1., 3., 5., 2., 4., 6.]);
        }
    }
    let mut writer = GgufWriter::new();
    writer
        .add_f32_tensor("output.weight", vec![2, 3], &[9., 3., 5., 2., 4., 6.])
        .unwrap();
    let reader = GgufReader::open(writer.finish().unwrap()).unwrap();
    let mut embedding = Tensor::from_f32(vec![3, 2], vec![1., 2., 3., 4., 5., 6.]).unwrap();
    assert!(
        try_shared_lm_head(&reader, "output.weight", &mut embedding, false)
            .unwrap()
            .is_none()
    );
    assert_eq!(embedding.as_f32().unwrap(), &[1., 2., 3., 4., 5., 6.]);
    assert_eq!(
        load_native_float(&reader, "output.weight")
            .unwrap()
            .as_f32()
            .unwrap()[0],
        9.
    );
    assert!(try_shared_lm_head(&reader, "missing.weight", &mut embedding, false).is_err());
    assert!(
        try_shared_lm_head(&reader, "missing.weight", &mut embedding, true)
            .unwrap()
            .unwrap()
            .shared_transpose_source_f32()
            .is_some()
    );
}

fn physical_source(dtype: DType, shape: &[usize], values: &[f32]) -> GgufReader {
    let mut writer = GgufWriter::new();
    let tensor = Tensor::from_f32(shape.to_vec(), values.to_vec()).unwrap();
    match dtype {
        DType::F32 => writer
            .add_f32_tensor("weight", shape.to_vec(), values)
            .unwrap(),
        DType::F16 => writer
            .add_f16_tensor("weight", shape.to_vec(), values)
            .unwrap(),
        DType::BF16 => writer
            .add_bf16_tensor("weight", shape.to_vec(), values)
            .unwrap(),
        DType::Q8_0 => writer.add_q8_0_tensor("weight", &quantize_q8_0(&tensor).unwrap()),
        DType::Q4_0 => writer.add_q4_0_tensor("weight", &quantize_q4_0(&tensor).unwrap()),
        DType::Q4_K => writer.add_q4_k_tensor("weight", &quantize_q4_k(&tensor).unwrap()),
        DType::Q5_K => writer.add_q5_k_tensor("weight", &quantize_q5_k(&tensor).unwrap()),
        DType::Q6_K => writer.add_q6_k_tensor("weight", &quantize_q6_k(&tensor).unwrap()),
    }
    GgufReader::open(writer.finish().unwrap()).unwrap()
}

fn fixture(
    dtype: DType,
    shape: &[usize],
    values: &[f32],
    ggml: bool,
    output_rows: bool,
) -> (GgufReader, GgufReader) {
    let source = physical_source(dtype, shape, values);
    let (scheme, block) = match dtype {
        DType::F32 | DType::F16 | DType::BF16 => (QuantizationScheme::None, 0),
        DType::Q8_0 => (QuantizationScheme::Q8_0, 32),
        DType::Q4_0 => (QuantizationScheme::Q4_0, 32),
        DType::Q4_K => (QuantizationScheme::Q4_K, 256),
        DType::Q5_K => (QuantizationScheme::Q5_K, 256),
        DType::Q6_K => (QuantizationScheme::Q6_K, 256),
    };
    let logical: Shape = if ggml {
        shape.iter().rev().copied().collect::<Vec<_>>()
    } else {
        shape.to_vec()
    }
    .into();
    let mut descriptor = if block == 0 {
        TensorStorageDescriptor::floating(dtype, logical).unwrap()
    } else {
        TensorStorageDescriptor::quantized(dtype, scheme, logical, block).unwrap()
    };
    if output_rows {
        descriptor.physical_layout = quantinfer_format::GGML_OUTPUT_ROWS_LAYOUT.into();
    }
    let mut manifest = ModelManifest::new("matrix-layout", "llama");
    manifest.quantization = scheme;
    manifest.tensors.push(TensorManifest {
        name: "weight".into(),
        descriptor,
        checksum_sha256: None,
    });
    let metadata = BTreeMap::from([(
        "quantinfer.qif.ggml_dimension_order".into(),
        qif::MetadataValue::Bool(ggml),
    )]);
    let raw = source.tensor_bytes("weight").unwrap();
    let mut bytes = Vec::new();
    qif::write_qif(manifest, &metadata, |_| Ok(raw), &mut bytes).unwrap();
    qif::Reader::open(&bytes).unwrap().verify().unwrap();
    (GgufReader::open_artifact(bytes).unwrap(), source)
}

#[test]
fn non_square_core_matrices_follow_each_layout_and_dimension_order() {
    let (inner, columns, rows) = (256, 32, 3);
    let input: Vec<_> = (0..rows * inner)
        .map(|i| (i * 19 % 97) as f32 / 97.0 - 0.5)
        .collect();
    let input_tensor = Tensor::from_f32(vec![rows, inner], input.clone()).unwrap();
    let value = |i: usize, o: usize| ((i * 23 + o * 7 + i / 11) % 211) as f32 * 0.00373 - 0.39;
    for dtype in [
        DType::F32,
        DType::F16,
        DType::BF16,
        DType::Q8_0,
        DType::Q4_0,
        DType::Q4_K,
        DType::Q5_K,
        DType::Q6_K,
    ] {
        for ggml in [false, true] {
            for output_rows in [false, true] {
                // row_major is always row-major in the QIF logical axes. GGML
                // compatibility reverses those axes in the packed kernel view.
                let physical_rows = ggml || output_rows;
                let physical: Vec<_> = if physical_rows {
                    (0..columns)
                        .flat_map(|o| (0..inner).map(move |i| value(i, o)))
                        .collect()
                } else {
                    (0..inner)
                        .flat_map(|i| (0..columns).map(move |o| value(i, o)))
                        .collect()
                };
                let (reader, source) =
                    fixture(dtype, &[inner, columns], &physical, ggml, output_rows);
                let raw = crate::ggml::load_ggml_as_float(&source, "weight").unwrap();
                let actual = load_linear(&reader, "weight").unwrap();
                assert_eq!(actual.shape().dims(), &[inner, columns]);
                assert_eq!(
                    reader.tensor_bytes("weight").unwrap(),
                    source.tensor_bytes("weight").unwrap()
                );
                match &actual {
                    LinearWeight::Q8_0(w) | LinearWeight::Q8_0OutputRows(w) => {
                        assert_eq!(w, &source.tensor_q8_0("weight").unwrap())
                    }
                    LinearWeight::Q4_0(w) | LinearWeight::Q4_0OutputRows(w) => {
                        assert_eq!(w, &source.tensor_q4_0("weight").unwrap())
                    }
                    LinearWeight::Q4_K(w) | LinearWeight::Q4_KOutputRows(w) => {
                        assert_eq!(w, &source.tensor_q4_k("weight").unwrap())
                    }
                    LinearWeight::Q5_K(w) | LinearWeight::Q5_KOutputRows(w) => {
                        assert_eq!(w, &source.tensor_q5_k("weight").unwrap())
                    }
                    LinearWeight::Q6_K(w) | LinearWeight::Q6_KOutputRows(w) => {
                        assert_eq!(w, &source.tensor_q6_k("weight").unwrap())
                    }
                    _ => {}
                }
                let output = actual.matmul(&CpuScalar::new(), &input_tensor).unwrap();
                let prepared =
                    load_linear_for_backend(&reader, "weight", &CpuScalar::new(), None).unwrap();
                if dtype == DType::Q4_0 {
                    assert!(matches!(
                        &prepared,
                        LinearWeight::PackedQ4_0(_) | LinearWeight::PackedQ4_0OutputRows(_)
                    ));
                }
                assert_eq!(
                    prepared.matmul(&CpuScalar::new(), &input_tensor).unwrap(),
                    output
                );
                for r in 0..rows {
                    for o in 0..columns {
                        let expected: f64 = (0..inner)
                            .map(|i| {
                                let index = if physical_rows {
                                    o * inner + i
                                } else {
                                    i * columns + o
                                };
                                f64::from(input[r * inner + i])
                                    * f64::from(raw.as_f32().unwrap()[index])
                            })
                            .sum();
                        let actual = f64::from(output.as_f32().unwrap()[r * columns + o]);
                        assert!((actual-expected).abs() < 1e-4 + expected.abs()*1e-5,
                            "{dtype:?} ggml={ggml} layout_rows={output_rows} at [{r},{o}]: {actual} != {expected}");
                    }
                }
            }
        }
    }
}

#[test]
fn native_output_rows_reject_unaligned_packed_inner_width() {
    let (reader, _) = fixture(DType::Q8_0, &[31, 32], &[0.25; 31 * 32], false, true);
    let error = load_linear(&reader, "weight").unwrap_err().to_string();
    assert!(error.contains("input width 31"), "{error}");
}

#[test]
fn prepared_panels_respect_logical_axes_and_output_tail() {
    let cpu = CpuScalar::with_config(quantinfer_backend_cpu::CpuRuntimeConfig::default());
    for n in [16, 17, 48] {
        let k = 64;
        let values: Vec<_> = (0..k * n)
            .map(|i| ((i * 17 % 71) as f32 - 30.) / 13.)
            .collect();
        let (reader, _) = fixture(DType::Q4_0, &[k, n], &values, true, true);
        let p = load_linear_for_backend(&reader, "weight", &cpu, None).unwrap();
        assert_eq!(
            matches!(p, LinearWeight::PanelsQ4_0(_)),
            cpu.supports_q4_panels() && n % 16 == 0
        );
        let x = Tensor::from_f32(vec![5, k], values[..5 * k].to_vec()).unwrap();
        let expected = load_linear_for_backend(&reader, "weight", &CpuScalar::new(), None)
            .unwrap()
            .matmul(&CpuScalar::new(), &x)
            .unwrap();
        assert_eq!(p.matmul(&cpu, &x).unwrap(), expected);
    }
}

#[test]
fn compact_weight_storage_preserves_rotary_order_and_scalar_fallback() {
    use quantinfer_backend_cpu::{CpuIsa, CpuRuntimeConfig};
    for dtype in [DType::F16, DType::BF16] {
        for (k, n) in [(65, 96), (31, 33), (129, 32)] {
            let src: Vec<_> = (0..k * n)
                .map(|i| ((i * 37 % 113) as f32 - 62.) / 79.)
                .collect();
            for (ggml, physical, heads) in [
                (false, false, None),
                (false, true, None),
                (true, true, Some(3)),
            ] {
                if heads.is_some() && n != 96 {
                    continue;
                }
                let (reader, _) = fixture(dtype, &[k, n], &src, ggml, physical);
                let old =
                    load_linear_for_backend(&reader, "weight", &CpuScalar::new(), heads).unwrap();
                let x = Tensor::from_f32(vec![11, k], src[..11 * k].to_vec()).unwrap();
                let expected = old.matmul(&CpuScalar::new(), &x).unwrap();
                for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
                    let cpu = CpuScalar::with_config(CpuRuntimeConfig {
                        isa,
                        threads: 2,
                        workspace_reuse: true,
                    });
                    let weight = load_linear_for_backend(&reader, "weight", &cpu, heads).unwrap();
                    if let LinearWeight::CompactFloat { bits, .. } = &weight {
                        assert_eq!(weight.dtype(), dtype);
                        assert_eq!(std::mem::size_of_val(bits.as_slice()), k * n * 2);
                    } else {
                        assert!(!cpu.supports_compact_float(dtype, &[k, n]));
                    }
                    assert_eq!(weight.matmul(&cpu, &x).unwrap(), expected);
                    assert_eq!(weight.matmul(&CpuScalar::new(), &x).unwrap(), expected);
                }
            }
        }
    }
}

#[test]
fn compact_loading_rejects_non_finite_parameters_like_the_float_decoder() {
    for (dtype, infinity) in [(DType::F16, 0x7c00_u16), (DType::BF16, 0x7f80_u16)] {
        let mut writer = GgufWriter::new();
        match dtype {
            DType::F16 => writer.add_f16_tensor("weight", vec![2, 32], &[0.; 64]),
            _ => writer.add_bf16_tensor("weight", vec![2, 32], &[0.; 64]),
        }
        .unwrap();
        let mut file = writer.finish().unwrap();
        let end = file.len();
        for bad in [infinity, infinity | 0x8000, infinity | 1] {
            file[end - 2..].copy_from_slice(&bad.to_le_bytes());
            let reader = GgufReader::open(file.clone()).unwrap();
            assert!(reader.tensor_f32("weight").is_err());
            let err = crate::ggml::load_compact_float(&reader, "weight", dtype, None).unwrap_err();
            assert!(err.to_string().contains("non-finite"));
        }
    }
}

#[test]
fn independent_head_uses_only_exact_panels_in_both_physical_layouts() {
    use quantinfer_backend_cpu::CpuRuntimeConfig;
    let cpu = CpuScalar::with_config(CpuRuntimeConfig::default());
    let (hidden, vocab) = (37, 256);
    let mut data = (0..hidden * vocab)
        .map(|i| (i % 193) as f32 - 98.)
        .collect::<Vec<_>>();
    data[0] = -0.;
    for dtype in [DType::BF16, DType::F32, DType::F16] {
        for rows in [false, true] {
            let reader = physical_source(dtype, &[hidden, vocab], &data);
            let mut embedding = Tensor::zeros_f32(vec![vocab, hidden]).unwrap();
            let expected = load_lm_head(
                &reader,
                "weight",
                &mut embedding,
                &CpuScalar::new(),
                false,
                rows,
            )
            .unwrap();
            let head = load_lm_head(&reader, "weight", &mut embedding, &cpu, false, rows).unwrap();
            assert_eq!(head.shape().dims(), [hidden, vocab]);
            assert_eq!(
                head.tied_bf16_panels(true).is_some(),
                cpu.supports_tied_bf16()
            );
            assert!(embedding.tied_bf16_panels(false).is_none());
            assert!(head.shared_transpose_source_f32().is_none());
            for count in [1, 4, 7] {
                let x = Tensor::from_f32(
                    vec![count, hidden],
                    (0..count * hidden)
                        .map(|i| (i % 17) as f32 / 9. - 1.)
                        .collect(),
                )
                .unwrap();
                let left = CpuScalar::new().matmul(&x, &expected).unwrap();
                let right = cpu.matmul(&x, &head).unwrap();
                assert!(left
                    .as_f32()
                    .unwrap()
                    .iter()
                    .zip(right.as_f32().unwrap())
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
            assert!(expected
                .as_f32()
                .unwrap()
                .iter()
                .zip(head.as_f32().unwrap())
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            assert!(embedding.as_f32().unwrap().iter().all(|&v| v == 0.));
        }
    }
    for special in [1.00001, f32::INFINITY, f32::NAN] {
        // The writer rejects non-finite input. Corrupt the last element
        // of the single serialized weight to exercise the loader directly.
        let mut writer = GgufWriter::new();
        writer
            .add_f32_tensor("weight", vec![hidden, vocab], &data)
            .unwrap();
        let mut bytes = writer.finish().unwrap();
        bytes
            .last_chunk_mut::<4>()
            .unwrap()
            .copy_from_slice(&special.to_le_bytes());
        let reader = GgufReader::open(bytes).unwrap();
        assert!(independent_head(&reader, "weight", false)
            .unwrap()
            .is_none());
    }
    let reader = physical_source(DType::F32, &[1, 127], &[0.; 127]);
    assert!(independent_head(&reader, "weight", false)
        .unwrap()
        .is_none());
}

#[test]
#[ignore = "release-only paired independent vocabulary head load and single-row projection"]
fn independent_head_probe() {
    use quantinfer_backend_cpu::CpuRuntimeConfig;
    use std::{hint::black_box, time::Instant};
    let cpu = CpuScalar::with_config(CpuRuntimeConfig::default());
    assert!(cpu.supports_tied_bf16());
    let (hidden, vocab) = (1024, 16384);
    let data = (0..hidden * vocab)
        .map(|i| (i % 107) as f32 / 32.)
        .collect::<Vec<_>>();
    let reader = physical_source(DType::BF16, &[hidden, vocab], &data);
    drop(data);
    let x = Tensor::from_f32(
        vec![1, hidden],
        (0..hidden).map(|i| (i % 197) as f32 / 109. - 1.).collect(),
    )
    .unwrap();
    let mut measures = [vec![], vec![], vec![], vec![]];
    let mut reference = None;
    for pair in 0..=9 {
        for side in [pair % 2, 1 - pair % 2] {
            let start = Instant::now();
            let head = if side == 0 {
                crate::ggml::load_ggml_matrix(&reader, "weight", None).unwrap()
            } else {
                independent_head(&reader, "weight", true).unwrap().unwrap()
            };
            let setup = start.elapsed().as_secs_f64() * 1e3;
            let start = Instant::now();
            let logits = black_box(cpu.matmul(&x, &head).unwrap());
            let compute = start.elapsed().as_secs_f64() * 1e3;
            let bits: Vec<_> = logits
                .as_f32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(reference.get_or_insert_with(|| bits.clone()), &bits);
            if pair > 0 {
                measures[side].push(setup);
                measures[2 + side].push(compute);
            }
        }
    }
    for row in &mut measures {
        row.sort_by(f64::total_cmp);
    }
    println!(
        "ms setup plain/panels, compute plain/panels {:?}",
        measures.map(|m| m[4])
    );
}

#[test]
fn w8_panels_follow_ggml_rotary_permutation_and_skip_tail_and_native() {
    let strict = CpuScalar::with_config(quantinfer_backend_cpu::CpuRuntimeConfig::default());
    let Ok(integer) = CpuScalar::with_config(quantinfer_backend_cpu::CpuRuntimeConfig::default())
        .with_integer_activations()
    else {
        return;
    };
    for n in [16, 17, 48] {
        let k = 64;
        let values: Vec<_> = (0..k * n)
            .map(|i| ((i * 17 % 71) as f32 - 30.) / 13.)
            .collect();
        let heads = if n % 16 == 0 { Some(2) } else { None };
        let (reader, _) = fixture(DType::Q8_0, &[k, n], &values, true, true);
        let raw = load_linear_for_backend(&reader, "weight", &strict, heads).unwrap();
        assert!(matches!(raw, LinearWeight::Q8_0OutputRows(_)));
        let prepared = load_linear_for_backend(&reader, "weight", &integer, heads).unwrap();
        assert_eq!(
            matches!(prepared, LinearWeight::PanelsQ8_0(_)),
            integer.supports_q8_panels() && n % 16 == 0
        );
        assert_eq!(prepared.dtype(), DType::Q8_0);
        assert_eq!(prepared.shape(), raw.shape());
        let x = Tensor::from_f32(vec![5, k], values[..5 * k].to_vec()).unwrap();
        let expected = raw.matmul(&integer, &x).unwrap();
        assert_eq!(prepared.matmul(&integer, &x).unwrap(), expected);
        let outputs = LinearWeight::project_group(
            &integer,
            &x,
            [&prepared, &prepared],
            "gate_up",
            ["gate", "up"],
        )
        .unwrap();
        assert_eq!(outputs, [expected.clone(), expected]);
        let (native, _) = fixture(DType::Q8_0, &[k, n], &values, false, false);
        assert!(matches!(
            load_linear_for_backend(&native, "weight", &integer, None).unwrap(),
            LinearWeight::Q8_0(_)
        ));
    }
}

#[test]
fn k_projection_group_shares_only_homogeneous_ggml_inputs() {
    let Ok(cpu) = CpuScalar::with_config(quantinfer_backend_cpu::CpuRuntimeConfig::default())
        .with_integer_activations()
    else {
        return;
    };
    let values = |len| {
        (0..len)
            .map(|i| ((i * 41) % 619) as f32 / 51. - 6.)
            .collect::<Vec<_>>()
    };
    let prepare = |dtype, n| {
        let (reader, _) = fixture(dtype, &[512, n], &values(512 * n), true, true);
        load_linear_for_backend(&reader, "weight", &cpu, None).unwrap()
    };
    let x = Tensor::from_f32(vec![13, 512], values(13 * 512)).unwrap();
    let other = prepare(DType::Q6_K, 51);
    for dtype in [DType::Q4_K, DType::Q5_K, DType::Q6_K] {
        let query = prepare(dtype, 32);
        let key = prepare(dtype, 16);
        for (value, batches) in [
            (&key, 1),
            (&other, if dtype == DType::Q6_K { 1 } else { 3 }),
        ] {
            let weights = [&query, &key, value];
            let reference = weights.map(|w| w.matmul(&cpu, &x).unwrap());
            let before = CpuScalar::k_input_batches();
            let actual =
                LinearWeight::project_group(&cpu, &x, weights, "qkv", ["q", "k", "v"]).unwrap();
            assert_eq!(CpuScalar::k_input_batches() - before, batches);
            assert_eq!(actual, reference);
        }
    }
}

#[test]
fn k_group_keeps_distinct_adapters_and_unmodified_middle_projection() {
    let Ok(cpu) = CpuScalar::with_config(quantinfer_backend_cpu::CpuRuntimeConfig {
        threads: 2,
        ..Default::default()
    })
    .with_integer_activations() else {
        return;
    };
    let matrix = |m: usize, n: usize, seed: usize| {
        Tensor::from_f32(
            vec![m, n],
            (0..m * n)
                .map(|i| ((i * 139 + seed) % 307) as f32 / 173. - 1.)
                .collect(),
        )
        .unwrap()
    };
    for dtype in [DType::Q4_K, DType::Q5_K, DType::Q6_K] {
        let base = |n, seed| {
            let w = matrix(n, 256, seed);
            let (reader, _) = fixture(dtype, &[256, n], w.as_f32().unwrap(), true, true);
            load_linear_for_backend(&reader, "weight", &cpu, None).unwrap()
        };
        let adapter = |n, rank, seed| LinearWeight::Lora {
            base: Box::new(base(n, seed)),
            projection: LoraProjection::new(
                matrix(256, rank, seed + 11),
                matrix(rank, n, seed + 17),
                -0.125,
            )
            .unwrap(),
        };
        let q = adapter(64, 7, 1);
        let k = base(32, 2);
        let v = adapter(32, 8, 3);
        let gate = adapter(96, 5, 5);
        let up = adapter(96, 8, 7);
        for rows in [1, 11] {
            let x = matrix(rows, 256, 13);
            macro_rules! compare {
                ($weights:expr,$names:expr) => {{
                    let weights = $weights;
                    let reference = weights.map(|w| w.matmul(&cpu, &x).unwrap());
                    let before = CpuScalar::k_input_batches();
                    let mut trace = crate::operators::OperatorTrace::start().unwrap();
                    let actual =
                        LinearWeight::project_group(&cpu, &x, weights, "group", $names).unwrap();
                    let report = trace.take();
                    assert_eq!(CpuScalar::k_input_batches() - before, 1);
                    assert_eq!(report["group"].calls, 1);
                    assert_eq!(report["lora_delta"].calls, 2);
                    for (a, b) in actual.iter().zip(&reference) {
                        assert_eq!(a.shape(), b.shape());
                        assert!(a
                            .as_f32()
                            .unwrap()
                            .iter()
                            .zip(b.as_f32().unwrap())
                            .all(|(x, y)| x.to_bits() == y.to_bits()));
                    }
                }};
            }
            compare!([&q, &k, &v], ["q", "k", "v"]);
            compare!([&gate, &up], ["gate", "up"]);
        }
    }
}

#[test]
fn lut4_streaming_matches_ggml_decode_before_and_after_rotary_permutation() {
    for (n, heads) in [
        (7, None),
        (8, None),
        (10, Some(1)),
        (16, Some(2)),
        (36, Some(3)),
    ] {
        let k = 96;
        let values: Vec<_> = (0..k * n)
            .map(|i| ((i * 17 % 71) as f32 - 30.) / 13.)
            .collect();
        let (reader, _) = fixture(DType::Q4_0, &[k, n], &values, true, true);
        assert!(!reader.uses_legacy_quant_block_layout().unwrap());
        let LinearWeight::Q4_0OutputRows(raw) =
            crate::ggml::load_ggml_linear(&reader, "weight", heads).unwrap()
        else {
            panic!("expected logical Q4_0")
        };
        let LinearWeight::Lut4OutputRows(lut) =
            crate::ggml::load_ggml_lut4(&reader, "weight", heads).unwrap()
        else {
            panic!("expected prepared LUT4")
        };
        let expected = quantinfer_kernel::Lut4Weights::from_output_rows(&raw).unwrap();
        assert_eq!(lut.planes(), expected.planes());
        assert_eq!(lut.scales(), expected.scales());
        assert_eq!(lut.output_rows().unwrap(), raw);
        assert!(crate::ggml::load_ggml_lut4(&reader, "weight", Some(0)).is_err());
    }
}

#[test]
fn strict_k_panels_match_rotary_output_rows_at_tile_boundaries() {
    use quantinfer_backend_cpu::{CpuIsa, CpuRuntimeConfig};
    for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
        check_strict_k_panels(CpuScalar::with_config(CpuRuntimeConfig {
            isa,
            ..Default::default()
        }));
    }
}

fn check_strict_k_panels(cpu: CpuScalar) {
    let k = 512;
    for dtype in [DType::Q4_K, DType::Q5_K, DType::Q6_K] {
        let (supports, count) = if dtype == DType::Q4_K {
            (
                cpu.supports_q4_k_panels(),
                CpuScalar::q4_k_panel_rows as fn() -> u64,
            )
        } else if dtype == DType::Q5_K {
            (
                cpu.supports_q5_k_panels(),
                CpuScalar::q5_panel_rows as fn() -> u64,
            )
        } else {
            (
                cpu.supports_q6_k_panels(),
                CpuScalar::q6_panel_rows as fn() -> u64,
            )
        };
        for n in [16, 17, 32, 48, 64] {
            let heads = (n != 17).then_some(2);
            let values: Vec<_> = (0..k * n)
                .map(|i| ((i * 37 + i / 31) % 719) as f32 * 0.021 - 6.7)
                .collect();
            let (reader, _) = fixture(dtype, &[k, n], &values, true, true);
            let raw = crate::ggml::load_ggml_linear(&reader, "weight", heads).unwrap();
            let prepared = load_linear_for_backend(&reader, "weight", &cpu, heads).unwrap();
            let active = supports && n != 17;
            assert_eq!(
                matches!(
                    prepared,
                    LinearWeight::PanelsQ4_K(_)
                        | LinearWeight::PanelsQ5_K(_)
                        | LinearWeight::PanelsQ6_K(_)
                ),
                active
            );
            assert_eq!(prepared.dtype(), dtype);
            assert_eq!(prepared.shape(), raw.shape());
            assert!(matches!(
                load_linear_for_backend(&reader, "weight", &CpuScalar::new(), heads).unwrap(),
                LinearWeight::Q4_KOutputRows(_)
                    | LinearWeight::Q5_KOutputRows(_)
                    | LinearWeight::Q6_KOutputRows(_)
            ));
            if let Ok(integer) = cpu.with_integer_activations() {
                assert!(matches!(
                    load_linear_for_backend(&reader, "weight", &integer, heads).unwrap(),
                    LinearWeight::Q4_KOutputRows(_)
                        | LinearWeight::Q5_KOutputRows(_)
                        | LinearWeight::Q6_KOutputRows(_)
                ));
            }
            if n.is_multiple_of(16) {
                let (native, _) = fixture(dtype, &[k, n], &values, false, false);
                assert!(matches!(
                    load_linear_for_backend(&native, "weight", &cpu, None).unwrap(),
                    LinearWeight::Q4_K(_) | LinearWeight::Q5_K(_) | LinearWeight::Q6_K(_)
                ));
            }
            if !active {
                continue;
            }
            match (&raw, &prepared) {
                (LinearWeight::Q4_KOutputRows(original), LinearWeight::PanelsQ4_K(p)) => {
                    assert_eq!(&quantinfer_kernel::q4_k_output_rows(p).unwrap(), original)
                }
                (LinearWeight::Q5_KOutputRows(original), LinearWeight::PanelsQ5_K(p)) => {
                    assert_eq!(&quantinfer_kernel::q5_k_output_rows(p).unwrap(), original)
                }
                (LinearWeight::Q6_KOutputRows(original), LinearWeight::PanelsQ6_K(p)) => {
                    assert_eq!(&p.to_output_rows().unwrap(), original)
                }
                _ => panic!("wrong K panel format"),
            }
            let check = Tensor::from_f32(vec![2, k], values[..2 * k].to_vec()).unwrap();
            for fallback in [CpuScalar::new(), cpu]
                .into_iter()
                .chain(cpu.with_integer_activations().ok())
            {
                assert_eq!(
                    prepared.matmul(&fallback, &check).unwrap(),
                    raw.matmul(&fallback, &check).unwrap()
                );
            }
            let mismatch = Tensor::from_f32(vec![1, 256], vec![0.; 256]).unwrap();
            assert!(prepared.matmul(&cpu, &mismatch).is_err());
            for rows in [
                1, 2, 3, 4, 7, 8, 13, 15, 16, 17, 26, 32, 33, 64, 65, 128, 129,
            ] {
                let x = Tensor::from_f32(
                    vec![rows, k],
                    (0..rows * k)
                        .map(|i| ((i * 41 + i / 3) % 53) as f32 * 0.013 - 0.19)
                        .collect(),
                )
                .unwrap();
                let reference = raw.matmul(&CpuScalar::new(), &x).unwrap();
                for threads in [1, 2] {
                    let before = count();
                    let paired = CpuScalar::paired_k_rows();
                    let narrow = CpuScalar::avx2_affine_rows();
                    let worker = cpu.with_threads(threads);
                    let y = prepared.matmul(&worker, &x).unwrap();
                    let split = if rows * k * n >= 32768 {
                        worker.effective_threads()
                    } else {
                        1
                    };
                    let span = rows.div_ceil(split);
                    let isa = worker.config().isa.effective();
                    let groups = (0..rows)
                        .step_by(span)
                        .map(|i| span.min(rows - i))
                        .filter(|r| (8..=128).contains(r));
                    let expected = if isa == quantinfer_backend_cpu::CpuIsa::Avx512 && n % 32 == 0 {
                        groups.clone().sum::<usize>()
                    } else {
                        0
                    };
                    let expected_avx2 =
                        if isa == quantinfer_backend_cpu::CpuIsa::Avx2 && dtype != DType::Q6_K {
                            groups
                                .filter(|&r| dtype != DType::Q5_K || r != 16)
                                .sum::<usize>()
                        } else {
                            0
                        };
                    assert_eq!(
                        CpuScalar::avx2_affine_rows() - narrow,
                        expected_avx2 as u64,
                        "{dtype:?} rows={rows} n={n} threads={threads}"
                    );
                    assert_eq!(
                        CpuScalar::paired_k_rows() - paired,
                        expected as u64,
                        "{dtype:?} rows={rows} n={n} threads={threads}"
                    );
                    assert_eq!(count() - before, rows as u64);
                    assert!(
                        y.as_f32()
                            .unwrap()
                            .iter()
                            .zip(reference.as_f32().unwrap())
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{dtype:?} rows={rows} n={n} threads={threads}"
                    );
                }
            }
        }
    }
}

#[test]
fn strict_k_decode_groups_preserve_order_lora_counters_and_fallbacks() {
    use quantinfer_backend_cpu::{CpuIsa, CpuRuntimeConfig};
    let k = 512;
    let data = |len: usize, seed: usize| {
        (0..len)
            .map(|i| ((i * 43 + i / 17 + seed) % 383) as f32 * 0.025 - 4.25)
            .collect::<Vec<_>>()
    };
    for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
        let dual = CpuScalar::with_config(CpuRuntimeConfig {
            isa,
            threads: 2,
            ..Default::default()
        });
        for (dtype, supported, count) in [
            (
                DType::Q4_K,
                dual.supports_q4_k_panels(),
                CpuScalar::q4_k_panel_rows as fn() -> u64,
            ),
            (
                DType::Q5_K,
                dual.supports_q5_k_panels(),
                CpuScalar::q5_panel_rows,
            ),
            (
                DType::Q6_K,
                dual.supports_q6_k_panels(),
                CpuScalar::q6_panel_rows,
            ),
        ] {
            if !supported {
                continue;
            }
            let weight = |dtype, n, seed| {
                let (reader, _) = fixture(dtype, &[k, n], &data(k * n, seed), true, true);
                load_linear_for_backend(&reader, "weight", &dual, None).unwrap()
            };
            let q = LinearWeight::Lora {
                base: Box::new(weight(dtype, 128, 7)),
                projection: LoraProjection::new(
                    Tensor::from_f32(vec![k, 3], data(k * 3, 13)).unwrap(),
                    Tensor::from_f32(vec![3, 128], data(3 * 128, 17)).unwrap(),
                    -0.125,
                )
                .unwrap(),
            };
            let key = weight(dtype, 64, 5);
            let value = weight(dtype, 64, 11);
            let small = weight(dtype, 16, 23);
            let mixed = weight(
                if dtype == DType::Q6_K {
                    DType::Q5_K
                } else {
                    DType::Q6_K
                },
                64,
                13,
            );
            for cpu in [dual.with_threads(1), dual] {
                for rows in [1, 2] {
                    let input = Tensor::from_f32(vec![rows, k], data(rows * k, 33)).unwrap();
                    let active = rows == 1 && cpu.effective_threads() == 2;
                    let check = |out: &Tensor, reference: &Tensor| {
                        assert_eq!(out.shape(), reference.shape());
                        assert!(out
                            .as_f32()
                            .unwrap()
                            .iter()
                            .zip(reference.as_f32().unwrap())
                            .all(|(x, y)| x.to_bits() == y.to_bits()));
                    };
                    let group = [&q, &key, &value];
                    let expected = group.map(|w| w.matmul(&cpu, &input).unwrap());
                    let before = CpuScalar::k_panel_row_groups();
                    let mut trace = crate::operators::OperatorTrace::start().unwrap();
                    let calls = count();
                    let out =
                        LinearWeight::project_group(&cpu, &input, group, "qkv", ["q", "k", "v"])
                            .unwrap();
                    let calls_by_name = trace.take();
                    drop(trace);
                    assert_eq!(calls_by_name.contains_key("qkv"), active);
                    for name in ["q", "k", "v"] {
                        assert_eq!(calls_by_name.contains_key(name), !active);
                    }
                    for (actual, reference) in out.iter().zip(&expected) {
                        check(actual, reference);
                    }
                    assert_eq!(CpuScalar::k_panel_row_groups() - before, u64::from(active));
                    assert_eq!(count() - calls, 3 * rows as u64);
                    for (other, eligible) in [(&value, true), (&small, false), (&mixed, false)] {
                        let weights = [&key, other];
                        let expected = weights.map(|w| w.matmul(&cpu, &input).unwrap());
                        let groups = CpuScalar::k_panel_row_groups();
                        let out = LinearWeight::project_group(
                            &cpu,
                            &input,
                            weights,
                            "gate_up",
                            ["gate", "up"],
                        )
                        .unwrap();
                        for (actual, reference) in out.iter().zip(&expected) {
                            check(actual, reference);
                        }
                        assert_eq!(
                            CpuScalar::k_panel_row_groups() - groups,
                            u64::from(active && eligible)
                        );
                    }
                }
            }
            let invalid = Tensor::from_f32(vec![1, 256], data(256, 0)).unwrap();
            let groups = CpuScalar::k_panel_row_groups();
            assert!(LinearWeight::project_group(
                &dual,
                &invalid,
                [&key, &value],
                "gate_up",
                ["gate", "up"]
            )
            .is_err());
            assert_eq!(CpuScalar::k_panel_row_groups(), groups);
        }
    }
}

#[test]
fn balanced_compact_decode_groups_preserve_lora_and_fallback() {
    use quantinfer_backend_cpu::{CpuIsa, CpuRuntimeConfig};
    let k = 64;
    let values = |n: usize, seed: usize| {
        (0..n)
            .map(|i| ((i * 57 + seed) % 251) as f32 / 97. - 1.1)
            .collect::<Vec<_>>()
    };
    for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
        let dual = CpuScalar::with_config(CpuRuntimeConfig {
            isa,
            threads: 2,
            ..Default::default()
        });
        for dtype in [DType::F16, DType::BF16] {
            let weight = |dtype, n, seed| {
                let (reader, _) = fixture(dtype, &[k, n], &values(k * n, seed), true, true);
                load_linear_for_backend(&reader, "weight", &dual, None).unwrap()
            };
            let q = LinearWeight::Lora {
                base: Box::new(weight(dtype, 1024, 3)),
                projection: LoraProjection::new(
                    Tensor::from_f32(vec![k, 5], values(k * 5, 11)).unwrap(),
                    Tensor::from_f32(vec![5, 1024], values(5 * 1024, 23)).unwrap(),
                    -0.125,
                )
                .unwrap(),
            };
            let key = weight(dtype, 512, 7);
            let v = weight(dtype, 512, 13);
            let other = weight(
                if dtype == DType::F16 {
                    DType::BF16
                } else {
                    DType::F16
                },
                512,
                5,
            );
            for cpu in [dual.with_threads(1), dual] {
                for rows in [1, 2] {
                    let input = Tensor::from_f32(vec![rows, k], values(rows * k, 15)).unwrap();
                    let active = rows == 1
                        && cpu.effective_threads() == 2
                        && cpu.supports_compact_float(dtype, &[k, 512]);
                    for (group, balanced) in [
                        ([&q, &key, &v], true),
                        ([&key, &key, &v], false),
                        ([&q, &key, &other], false),
                    ] {
                        let expected = group.map(|w| w.matmul(&cpu, &input).unwrap());
                        let before = CpuScalar::compact_row_groups();
                        let out = LinearWeight::project_group(
                            &cpu,
                            &input,
                            group,
                            "qkv",
                            ["q", "k", "v"],
                        )
                        .unwrap();
                        assert_eq!(out, expected);
                        assert_eq!(
                            CpuScalar::compact_row_groups() - before,
                            u64::from(active && balanced)
                        );
                    }
                    let expected = [&key, &v].map(|w| w.matmul(&cpu, &input).unwrap());
                    let before = CpuScalar::compact_row_groups();
                    let projections = CpuScalar::compact_projection_calls();
                    let streams = CpuScalar::row_gemv_calls();
                    let out = LinearWeight::project_group(
                        &cpu,
                        &input,
                        [&key, &v],
                        "gate_up",
                        ["gate", "up"],
                    )
                    .unwrap();
                    assert_eq!(out, expected);
                    assert_eq!(CpuScalar::compact_row_groups() - before, u64::from(active));
                    if active {
                        assert_eq!(CpuScalar::compact_projection_calls() - projections, 2);
                        assert_eq!(CpuScalar::row_gemv_calls() - streams, 2);
                    }
                }
            }
        }
    }
}

#[test]
fn f32_stripes_preserve_ggml_channel_order_and_backend_fallback() {
    let (k, n) = (65, 96);
    let src: Vec<_> = (0..k * n).map(|i| (i as f32 - 3001.) / 997.).collect();
    let (reader, _) = fixture(DType::F32, &[k, n], &src, true, true);
    let cpu = CpuScalar::new();
    for heads in [None, Some(3)] {
        let old = load_linear_for_backend(&reader, "weight", &cpu, heads).unwrap();
        let packed = crate::ggml::load_ggml_f32_panels(&reader, "weight", heads).unwrap();
        assert_eq!(packed.dtype(), DType::F32);
        assert_eq!(old.shape(), packed.shape());
        let x = Tensor::from_f32(vec![2, k], src[..2 * k].to_vec()).unwrap();
        assert_eq!(
            old.matmul(&cpu, &x).unwrap(),
            packed.matmul(&cpu, &x).unwrap()
        );
        let LinearWeight::PanelsF32 { shape, mut panels } = packed else {
            panic!("missing F32 panels")
        };
        assert_eq!(panels.len() * 16, k * n);
        panels.pop();
        assert!(LinearWeight::PanelsF32 { shape, panels }
            .matmul(&cpu, &x)
            .is_err());
    }
    assert!(crate::ggml::load_ggml_f32_panels(&reader, "weight", Some(0)).is_err());
}

#[test]
fn f32_resident_panels_match_existing_fma_and_ordered_decode() {
    use quantinfer_backend_cpu::{CpuIsa, CpuRuntimeConfig};
    for isa in [CpuIsa::Avx2, CpuIsa::Avx512] {
        if isa.effective() != isa {
            continue;
        }
        let base = CpuScalar::with_config(CpuRuntimeConfig {
            isa,
            threads: 2,
            workspace_reuse: true,
        });
        let Ok(cpu) = base.with_fused_prefill() else {
            continue;
        };
        let (k, n) = (1024, 1024);

        assert!(cpu.with_threads(1).supports_f32_panels(&[k, n]));
        assert!(cpu.supports_f32_panels(&[k, n]));
        for shape in [[512, n], [k, 1000], [1025, n], [k, 4224]] {
            assert!(!cpu.supports_f32_panels(&shape));
        }
        let src: Vec<_> = (0..k * n)
            .map(|i| ((i * 37 % 277) as f32 - 135.) / 191.)
            .collect();
        let (reader, _) = fixture(DType::F32, &[k, n], &src, true, true);
        let old = load_linear_for_backend(&reader, "weight", &CpuScalar::new(), Some(8)).unwrap();
        for threads in 1..=cpu.effective_threads() {
            let base = base.with_threads(threads);
            let cpu = cpu.with_threads(threads);
            for (cpu, allow_fma) in [(cpu, true), (base, false)] {
                assert!(cpu.supports_f32_panels(&[k, n]));
                let packed = load_linear_for_backend(&reader, "weight", &cpu, Some(8)).unwrap();
                assert!(matches!(&packed, LinearWeight::PanelsF32 { .. }));
                for m in [1, 2, 7, 8, 26, 32, 33, 128, 129] {
                    let x = Tensor::from_f32(vec![m, k], src[..m * k].to_vec()).unwrap();
                    let expected = old.matmul(&cpu, &x).unwrap();
                    let counters = || {
                        [
                            CpuScalar::f32_panel_calls(),
                            CpuScalar::float_projection_calls(),
                            CpuScalar::fused_projection_calls(),
                            CpuScalar::row_gemv_calls(),
                        ]
                    };
                    let before = counters();
                    let actual = packed.matmul(&cpu, &x).unwrap();
                    let after = counters();
                    let tiled = u64::from(m >= 8);
                    let fused = tiled * u64::from(allow_fma);
                    assert_eq!(
                        std::array::from_fn(|j| after[j] - before[j]),
                        [1, tiled, fused, u64::from(m == 1)]
                    );
                    assert_eq!(actual.shape(), expected.shape());
                    assert!(
                        actual
                            .as_f32()
                            .unwrap()
                            .iter()
                            .zip(expected.as_f32().unwrap())
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "rows={m}"
                    );
                }
            }
        }
    }
}
