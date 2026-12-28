use super::*;
use quantinfer_core::Q4_0Block;

fn fixture(m: usize, k: usize, n: usize) -> (Tensor, Lut4Weights) {
    let x = Tensor::from_f32(
        vec![m, k],
        (0..m * k)
            .map(|i| ((i * 77 % 83) as f32 - 24.) / 37.)
            .collect(),
    )
    .unwrap();
    let w = QuantizedTensor4::from_blocks(
        vec![k, n],
        (0..k * n / 32)
            .map(|i| Q4_0Block {
                scale: ((i * 73 % 91) as f32 - 53.) / 512.,
                values: std::array::from_fn(|j| ((i * 7 + j * 11 + j / 5) % 16) as u8),
            })
            .collect(),
    )
    .unwrap();
    (x, Lut4Weights::from_output_rows(&w).unwrap())
}

fn check(kernel: &NativeLut4Kernel, x: &Tensor, w: &Lut4Weights) {
    let a = kernel.project::<false>(x, w).unwrap();
    let b = kernel.matmul_prepared(x, w).unwrap();
    for (&p, &q) in a.as_f32().unwrap().iter().zip(b.as_f32().unwrap()) {
        assert_eq!(p.to_bits(), q.to_bits());
    }
}

#[test]
fn full_tiles_tail_and_reused_tables_preserve_lane_order() {
    for n in [7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 40, 64, 257] {
        let (x, w) = fixture(5, 192, n);
        check(&NativeLut4Kernel::new(), &x, &w);
    }
    let x = Tensor::from_f32(vec![1, 32], vec![1.; 32]).unwrap();
    let raw = QuantizedTensor4::from_blocks(
        vec![32, 8],
        vec![
            Q4_0Block {
                scale: f32::MAX,
                values: [11; 32]
            };
            8
        ],
    )
    .unwrap();
    let w = Lut4Weights::from_output_rows(&raw).unwrap();
    assert!(NativeLut4Kernel::new().matmul_prepared(&x, &w).is_err());
}

#[test]
#[ignore = "paired prepared AVX2 lookup on identical packed snapshots"]
fn lut_eight_probe() {
    let mut kernel = NativeLut4Kernel::new();
    assert_eq!(kernel.isa(), LutIsa::Avx2);
    kernel.selector.width = 8;
    for m in [1, 26, 128] {
        let (x, w) = fixture(m, 1024, 2048);
        check(&kernel, &x, &w);
        let mut times = [[0.; 5]; 2];
        let [old, new] = &mut times;
        for (round, (a, b)) in old.iter_mut().zip(new).enumerate() {
            let pair = [a, b];
            for i in [round % 2, 1 - round % 2] {
                let t = std::time::Instant::now();
                let result = if i == 0 {
                    kernel.project::<false>(&x, &w)
                } else {
                    kernel.matmul_prepared(&x, &w)
                }
                .unwrap();
                std::hint::black_box(&result);
                *pair[i] = t.elapsed().as_secs_f64() * 1000.;
            }
        }
        for v in &mut times {
            v.sort_by(f64::total_cmp);
        }
        eprintln!("m={m} one={:.4} eight={:.4} ms", times[0][2], times[1][2]);
    }
}

#[test]
#[ignore = "time preparation per call versus per model for GGML Q4_0"]
fn lut_resident_probe() {
    let backend = TmacBackend::open().unwrap();
    for m in [1, 26, 128] {
        let (x, w) = fixture(m, 1024, 2048);
        let unpacked = w.output_rows().unwrap();
        let expected = backend.matmul_q4_0_output_rows(&x, &unpacked).unwrap();
        assert_eq!(expected, backend.matmul_lut4(&x, &w).unwrap());
        let mut times = [[0.; 5]; 2];
        let [old, new] = &mut times;
        for (round, (a, b)) in old.iter_mut().zip(new).enumerate() {
            let pair = [a, b];
            for i in [round % 2, 1 - round % 2] {
                let t = std::time::Instant::now();
                let result = if i == 0 {
                    backend.matmul_q4_0_output_rows(&x, &unpacked)
                } else {
                    backend.matmul_lut4(&x, &w)
                }
                .unwrap();
                *pair[i] = t.elapsed().as_secs_f64() * 1000.;
                assert_eq!(result, expected);
            }
        }
        for v in &mut times {
            v.sort_by(f64::total_cmp);
        }
        eprintln!(
            "m={m} repack={:.4} resident={:.4} ms bytes={}",
            times[0][2],
            times[1][2],
            w.packed_bytes()
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
#[ignore = "paired AVX2 and AVX-512F lookup on identical prepared stripes"]
fn lut_sixteen_probe() {
    let wide = NativeLut4Kernel::new();
    assert_eq!(wide.prepared_width(), 16);
    let mut narrow = NativeLut4Kernel::new();
    narrow.selector.width = 8;
    let kernels = [narrow, wide];
    for m in [1, 26, 128] {
        let (x, w) = fixture(m, 1024, 2048);
        let mut ratios = Vec::new();
        for trial in 0..12 {
            let mut pair = [0.; 2];
            let mut output = [None, None];
            for i in [trial % 2, 1 - trial % 2] {
                let start = std::time::Instant::now();
                let y = kernels[i].matmul_prepared(&x, &w).unwrap();
                pair[i] = start.elapsed().as_secs_f64();
                output[i] = Some(y);
            }
            let [a, b] = output.map(|y| y.unwrap());
            for (x, y) in a.as_f32().unwrap().iter().zip(b.as_f32().unwrap()) {
                assert_eq!(x.to_bits(), y.to_bits());
            }
            if trial > 0 {
                ratios.push(pair[1] / pair[0]);
            }
        }
        ratios.sort_by(f64::total_cmp);
        eprintln!("LUT16 rows={m} ratio={:.4}", ratios[5]);
    }
}
