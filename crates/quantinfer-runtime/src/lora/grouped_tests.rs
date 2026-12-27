//! Compare the same LoRA deltas on grouped and independent GGML Q4 bases.
use super::*;
use quantinfer_backend_cpu::{CpuRuntimeConfig, CpuScalar};
use quantinfer_core::{PackedQ4_0Block, PackedQuantizedTensor4, Q4OutputPanels};

fn data(m: usize, n: usize, offset: usize) -> Tensor {
    Tensor::from_f32(
        vec![m, n],
        (0..m * n)
            .map(|i| (((i * 17 + offset) % 127) as f32 - 63.) / 128.)
            .collect(),
    )
    .unwrap()
}

fn weight(k: usize, n: usize, rank: usize, seed: usize) -> LinearWeight {
    let packed = PackedQuantizedTensor4::from_blocks(
        vec![k, n],
        (0..k * n / 32)
            .map(|i| PackedQ4_0Block {
                values: std::array::from_fn(|j| (i * 13 + j * 39 + seed) as u8),
                scale: (((i + seed) % 17) as f32 - 8.) / 113.,
            })
            .collect(),
    )
    .unwrap();
    let base = LinearWeight::PanelsQ4_0(Q4OutputPanels::pack(&packed).unwrap());
    if rank == 0 {
        return base;
    }
    LinearWeight::Lora {
        base: Box::new(base),
        projection: LoraProjection::new(data(k, rank, seed), data(rank, n, seed * 2), -0.25)
            .unwrap(),
    }
}

fn independent(w: &LinearWeight, cpu: &CpuScalar, input: &Tensor) -> Tensor {
    if let LinearWeight::Lora { base, projection } = w {
        let mut out = base.matmul(cpu, input).unwrap();
        projection.add_portable(cpu, input, &mut out).unwrap();
        out
    } else {
        w.matmul(cpu, input).unwrap()
    }
}

fn check<const N: usize>(
    cpu: &CpuScalar,
    input: &Tensor,
    weights: [&LinearWeight; N],
    adapted: usize,
    grouped: bool,
) {
    let expected = weights.map(|w| independent(w, cpu, input));
    let mut trace = crate::operators::OperatorTrace::start().unwrap();
    let actual = LinearWeight::project_group(cpu, input, weights, "group", ["single"; N]).unwrap();
    let report = trace.take();
    if grouped {
        assert_eq!(report["group"].calls, 1);
        assert_eq!(
            report.get("lora_delta").map_or(0, |t| t.calls),
            adapted as u64
        );
        assert!(!report.contains_key("single"));
    } else {
        assert_eq!(report["single"].calls, N as u64);
        assert!(!report.contains_key("group"));
    }
    for (a, b) in actual.iter().zip(&expected) {
        assert_eq!(a.shape(), b.shape());
        for (&x, &y) in a.as_f32().unwrap().iter().zip(b.as_f32().unwrap()) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }
}

#[test]
fn partial_qkv_full_gate_up_and_mixed_bases_match_independent_projections() {
    let q = weight(256, 128, 7, 23);
    let k = weight(256, 64, 0, 34);
    let v = weight(256, 64, 16, 45);
    let gate = weight(256, 256, 1, 21);
    let up = weight(256, 256, 8, 33);
    let plain = LinearWeight::F32(data(256, 64, 16));
    let cpu = CpuScalar::with_config(CpuRuntimeConfig {
        threads: 2,
        ..Default::default()
    });
    for cpu in [
        Some(CpuScalar::new()),
        Some(cpu),
        cpu.with_q8_activations().ok(),
    ]
    .into_iter()
    .flatten()
    {
        for m in [1, 3, 26, 128] {
            let input = data(m, 256, 17);
            check(&cpu, &input, [&q, &k, &v], 2, true);
            check(&cpu, &input, [&gate, &up], 2, true);
            check(&cpu, &input, [&q, &plain, &v], 2, false);
        }
    }
}

#[test]
#[ignore = "paired wall-clock timings for Qwen Q/V rank-8 LoRA"]
fn lora_group_probe() {
    let q = weight(1024, 2048, 8, 20);
    let k = weight(1024, 1024, 0, 21);
    let v = weight(1024, 1024, 8, 22);
    let weights = [&q, &k, &v];
    let cpu = CpuScalar::with_config(CpuRuntimeConfig {
        threads: 2,
        ..Default::default()
    });
    assert!(cpu.supports_q4_panels());
    for (mode, cpu) in [
        ("strict", Some(cpu)),
        ("vnni", cpu.with_q8_activations().ok()),
    ] {
        let Some(cpu) = cpu else { continue };
        for m in [1, 128] {
            let input = data(m, 1024, 38);
            check(&cpu, &input, weights, 2, true);
            let mut ms = [[0.; 7]; 2];
            let [old, new] = &mut ms;
            for (round, (a, b)) in old.iter_mut().zip(new).enumerate() {
                let sample = [a, b];
                for i in [round % 2, 1 - round % 2] {
                    let t = std::time::Instant::now();
                    let out = if i == 0 {
                        weights.map(|w| independent(w, &cpu, &input))
                    } else {
                        LinearWeight::project_group(&cpu, &input, weights, "qkv", ["q", "k", "v"])
                            .unwrap()
                    };
                    std::hint::black_box(&out);
                    *sample[i] = t.elapsed().as_secs_f64() * 1000.;
                }
            }
            for v in &mut ms {
                v.sort_by(f64::total_cmp);
            }
            eprintln!(
                "{mode} m={m} independent={:.4} grouped={:.4} ms",
                ms[0][3], ms[1][3]
            );
        }
    }
}

#[test]
fn direct_adapter_tiles_preserve_both_reductions_and_decline_unsupported_shapes() {
    use quantinfer_backend_cpu::CpuIsa;
    let input = data(11, 129, 37);
    for isa in [CpuIsa::Scalar, CpuIsa::Avx2, CpuIsa::Avx512] {
        let cpu = CpuScalar::with_config(CpuRuntimeConfig {
            isa,
            threads: 2,
            workspace_reuse: true,
        });
        let available = isa.effective() == isa
            && isa != CpuIsa::Scalar
            && CpuIsa::Avx2.effective() == CpuIsa::Avx2;
        for (rank, n) in [
            (1, 32),
            (4, 96),
            (7, 64),
            (8, 96),
            (16, 128),
            (32, 64),
            (64, 256),
            (8, 63),
            (128, 32),
        ] {
            let mut down = data(129, rank, 11);
            for x in down.as_f32_mut().unwrap() {
                *x /= 3.7;
            }
            let projection = LoraProjection::new(down, data(rank, n, 28), -0.3751).unwrap();
            let base = data(11, n, 31);
            let mut expected = base.clone();
            projection
                .add_portable(&cpu, &input, &mut expected)
                .unwrap();
            let rows = CpuScalar::lora_rows();
            let mut actual = base.clone();
            let done = cpu
                .try_add_lora(
                    &input,
                    &projection.down,
                    &projection.up,
                    projection.scale,
                    &mut actual,
                )
                .unwrap();
            assert_eq!(done, available && rank != 7 && rank <= 64 && n % 32 == 0);
            assert_eq!(
                CpuScalar::lora_rows().wrapping_sub(rows),
                if done { 11 } else { 0 }
            );
            if !done {
                assert_eq!(actual, base);
                projection.add_in_place(&cpu, &input, &mut actual).unwrap();
            }
            for (a, b) in actual
                .as_f32()
                .unwrap()
                .iter()
                .zip(expected.as_f32().unwrap())
            {
                assert_eq!(a.to_bits(), b.to_bits(), "rank={rank} n={n} {isa:?}");
            }
        }
        if available {
            let mut output = data(11, 128, 45);
            let original = output.clone();
            assert!(cpu
                .try_add_lora(&input, &data(129, 8, 1), &data(8, 64, 2), 0.25, &mut output)
                .is_err());
            assert_eq!(original, output);
        }
    }
}
