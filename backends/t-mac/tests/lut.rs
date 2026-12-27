use quantinfer_backend_tmac::{Lut4Weights, NativeLut4Kernel, TmacBackend};
use quantinfer_core::{Q4_0Block, QuantizedTensor4, Tensor};
use quantinfer_kernel::KernelBackend;

#[test]
fn scalar_and_simd_lut_matrices_match_an_independent_f64_dot_product() {
    let native = NativeLut4Kernel::new();
    let scalar = NativeLut4Kernel::scalar();
    for (m, n, k) in [
        (1, 1, 32),
        (3, 5, 64),
        (17, 9, 96),
        (2, 3, 128),
        (1, 8, 32),
        (7, 16, 64),
        (3, 31, 256),
    ] {
        let rhs = QuantizedTensor4::from_blocks(
            vec![k, n],
            (0..k * n / 32)
                .map(|block| Q4_0Block {
                    scale: [0.0, 0.1, -0.37, 0.5][block % 4],
                    values: std::array::from_fn(|index| {
                        ((index * 7 + index / 4 + block * 3) % 16) as u8
                    }),
                })
                .collect(),
        )
        .unwrap();
        let packed = Lut4Weights::from_output_rows(&rhs).unwrap();
        assert_eq!(packed.shape(), [k, n]);
        assert_eq!(packed.output_rows().unwrap(), rhs);
        assert_eq!(packed.packed_bytes(), k * n / 2 + k * n / 32 * 4);
        let values: Vec<_> = (0..m * k)
            .map(|index| (index % 23) as f32 * 0.173 - 1.3)
            .collect();
        let lhs = Tensor::from_f32(vec![m, k], values.clone()).unwrap();
        for kernel in [&native, &scalar] {
            let actual = kernel.matmul_prepared(&lhs, &packed).unwrap();
            for row in 0..m {
                for col in 0..n {
                    let mut expected = 0.0f64;
                    let mut magnitude = 0.0f64;
                    for channel in 0..k {
                        let block = &rhs.blocks()[col * (k / 32) + channel / 32];
                        let product = f64::from(values[row * k + channel])
                            * (f64::from(block.values[channel % 32]) - 8.0)
                            * f64::from(block.scale);
                        expected += product;
                        magnitude += product.abs();
                    }
                    let difference =
                        (f64::from(actual.as_f32().unwrap()[row * n + col]) - expected).abs();
                    assert!(
                        difference <= 512.0 * f64::from(f32::EPSILON) * magnitude + 1e-6,
                        "{m}x{k}x{n} [{row},{col}] error {difference}"
                    );
                }
            }
        }
        let backend = TmacBackend::open().unwrap();
        assert!(backend.supports_lut4());
        assert_eq!(
            backend.matmul_lut4(&lhs, &packed).unwrap(),
            native.matmul_prepared(&lhs, &packed).unwrap()
        );
        let portable = quantinfer_backend_cpu::CpuScalar::new();
        assert_eq!(
            portable.matmul_lut4(&lhs, &packed).unwrap(),
            portable.matmul_q4_0_output_rows(&lhs, &rhs).unwrap()
        );
        assert_eq!(
            backend
                .matmul_q4_0_output_rows(&lhs, &rhs)
                .unwrap()
                .as_f32()
                .unwrap(),
            native
                .matmul_prepared(&lhs, &packed)
                .unwrap()
                .as_f32()
                .unwrap()
        );
    }
}

#[test]
fn prepared_weights_are_immutable_snapshots_and_invalid_profiles_fail() {
    let mut rhs = QuantizedTensor4::from_blocks(
        vec![32, 1],
        vec![Q4_0Block {
            scale: 0.1,
            values: [9; 32],
        }],
    )
    .unwrap();
    let prepared = Lut4Weights::from_output_rows(&rhs).unwrap();
    rhs.blocks_mut()[0].values.fill(10);
    let lhs = Tensor::from_f32(vec![1, 32], vec![1.0; 32]).unwrap();
    let native = NativeLut4Kernel::new();
    assert!(
        (native
            .matmul_prepared(&lhs, &prepared)
            .unwrap()
            .as_f32()
            .unwrap()[0]
            - 3.2)
            .abs()
            < 1e-6
    );
    assert!(
        (TmacBackend::open()
            .unwrap()
            .matmul_q4_0_output_rows(&lhs, &rhs)
            .unwrap()
            .as_f32()
            .unwrap()[0]
            - 6.4)
            .abs()
            < 1e-6
    );
    rhs.blocks_mut()[0].values[0] = 16;
    assert!(Lut4Weights::from_output_rows(&rhs).is_err());
    rhs.blocks_mut()[0].values[0] = 0;
    rhs.blocks_mut()[0].scale = f32::NAN;
    assert!(Lut4Weights::from_output_rows(&rhs).is_err());
    let bad = QuantizedTensor4::from_blocks(
        vec![16, 2],
        vec![Q4_0Block {
            scale: 1.0,
            values: [8; 32],
        }],
    )
    .unwrap();
    assert!(Lut4Weights::from_output_rows(&bad).is_err());
    for value in [f32::NAN, f32::INFINITY, f32::MAX] {
        let input = Tensor::from_f32(vec![1, 32], vec![value; 32]).unwrap();
        assert!(native.matmul_prepared(&input, &prepared).is_err());
    }
}

#[test]
fn native_backend_uses_the_detected_cpu_for_vocabulary_and_attention() {
    use quantinfer_backend_cpu::{CpuRuntimeConfig, CpuScalar};
    use quantinfer_kernel::GqaPrefill;

    let backend = TmacBackend::open().unwrap();
    let cpu = CpuScalar::with_config(CpuRuntimeConfig::default());
    assert!(backend.supports_lut4());
    assert!(backend.supports_shared_transposed_f32());
    assert_eq!(backend.supports_tied_bf16(), cpu.supports_tied_bf16());

    let mut table = Tensor::from_f32(
        vec![256, 128],
        (0..256 * 128).map(|i| (i % 83) as f32 - 41.).collect(),
    )
    .unwrap();
    let input = Tensor::from_f32(
        vec![1, 128],
        (0..128).map(|i| ((i % 29) as f32 - 14.) / 32.).collect(),
    )
    .unwrap();
    let embedded = cpu.embedding(&table, &[1, 127, 128, 255]).unwrap();
    let shared = table.shared_transpose_f32().unwrap();
    let expected = cpu.matmul(&input, &shared).unwrap();
    let head = if backend.supports_tied_bf16() {
        table.try_tied_bf16().unwrap()
    } else {
        shared
    };
    assert_eq!(
        backend.embedding(&table, &[1, 127, 128, 255]).unwrap(),
        embedded
    );
    assert_eq!(backend.matmul(&input, &head).unwrap(), expected);

    let q = vec![0.25; 16 * 2048];
    let kv: Vec<_> = (0..32 * 1024).map(|i| (i % 17) as f32 / 17.).collect();
    let prefill = || GqaPrefill {
        queries: &q,
        keys: &kv,
        values: &kv,
        query_heads: 16,
        key_value_heads: 8,
        head_dim: 128,
        start_position: 16,
    };
    let mut a = vec![0.; q.len()];
    let mut b = a.clone();
    let rows = cpu
        .gqa_prefill_with_scratch(prefill(), &mut a, &mut vec![])
        .unwrap();
    assert_eq!(
        backend
            .gqa_prefill_with_scratch(prefill(), &mut b, &mut vec![])
            .unwrap(),
        rows
    );
    assert_eq!(a, b);
    let decode = || GqaPrefill {
        queries: &q[..2048],
        start_position: 31,
        ..prefill()
    };
    let mut a = vec![0.; 2048];
    let mut b = a.clone();
    assert_eq!(
        backend.gqa_decode(decode(), &mut b).unwrap(),
        cpu.gqa_decode(decode(), &mut a).unwrap()
    );
    assert_eq!(a, b);
}
