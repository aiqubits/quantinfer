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
    for n in [7, 8, 9, 15, 16, 23, 64, 257] {
        let (x, w) = fixture(5, 192, n);
        check(&NativeLut4Kernel::new(), &x, &w);
    }
    let (x, mut w) = fixture(1, 32, 8);
    w.scales.fill(f32::MAX);
    assert!(NativeLut4Kernel::new().matmul_prepared(&x, &w).is_err());
}

#[test]
#[ignore = "paired prepared AVX2 lookup on identical packed snapshots"]
fn lut_eight_probe() {
    let kernel = NativeLut4Kernel::new();
    assert_eq!(kernel.isa(), LutIsa::Avx2);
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
