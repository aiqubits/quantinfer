//! Run the allocation probe alone in its own test binary. The allocator
//! observes requests from the caller and both Rayon workers together.
#![cfg(all(feature = "cpu-simd", target_arch = "x86_64"))]

#[path = "support/heap.rs"]
mod heap;

use quantinfer::{
    core::{
        PackedQ4_0Block, PackedQuantizedTensor4, Q4KOutputPanels, Q4OutputPanels, Shape, Tensor,
    },
    kernel::KernelBackend,
};
use quantinfer_backend_cpu::{CpuIsa, CpuRuntimeConfig, CpuScalar};

#[global_allocator]
static ALLOCATOR: heap::CountedSystem = heap::CountedSystem;

fn check_projection(name: &str, scratch: usize, calls: fn() -> u64, project: impl Fn() -> Tensor) {
    drop(project()); // Start the worker pool outside the measured interval.
    let before = calls();
    let baseline = heap::begin();
    let output = project();
    let peak = heap::peak().saturating_sub(baseline);
    let live = heap::live().saturating_sub(baseline);
    let bytes = std::mem::size_of_val(output.as_f32().unwrap());
    eprintln!("{name}: output={bytes} live={live} peak={peak}");
    assert_eq!(calls(), before + 1, "{name} dispatch");
    // Allow tensor metadata and scheduling, but no second half-matrix.
    assert!(
        live >= bytes && peak <= bytes + scratch + 8192,
        "{name} heap"
    );
}

#[test]
fn column_projections_need_no_second_output_buffer() {
    let cpu = CpuScalar::with_config(CpuRuntimeConfig {
        threads: 2,
        isa: CpuIsa::Avx2,
        ..Default::default()
    });
    if CpuIsa::Avx2.effective() != CpuIsa::Avx2 || cpu.effective_threads() != 2 {
        return;
    }

    // Match the model's forward pass, including its cached worker budget.
    cpu.with_forward_backend(measure_projections);
}

fn measure_projections(cpu: &CpuScalar) {
    if cpu.supports_q4_panels() {
        let input = Tensor::from_f32(vec![32, 2048], vec![1.; 32 * 2048]).unwrap();
        let packed = PackedQuantizedTensor4::from_blocks(
            vec![2048, 1024],
            (0..2048 * 1024 / 32)
                .map(|_| PackedQ4_0Block {
                    values: [0x88; 16],
                    scale: 1.,
                })
                .collect(),
        )
        .unwrap();
        let weights = Q4OutputPanels::pack(&packed).unwrap();
        check_projection(
            "Q4_0",
            // Each AVX2 worker reorders 1024 input channels at a time.
            2 * 32 * 1024 * size_of::<f32>(),
            || CpuScalar::short_q4_panel_calls().1,
            || cpu.matmul_q4_panels(&input, &weights).unwrap(),
        );
    }

    let input = Tensor::from_f32(vec![32, 1024], vec![1.; 32 * 1024]).unwrap();
    if cpu.supports_q4_k_panels() {
        let weights =
            Q4KOutputPanels::from_ggml_blocks(&Shape::from(vec![1024, 3072]), |_, _| &[0; 144])
                .unwrap();
        check_projection("Q4_K", 0, CpuScalar::k_column_splits, || {
            cpu.matmul_q4_k_panels(&input, &weights).unwrap()
        });
    }
    let shape = [1024, 4096];
    if cpu.supports_f32_panels(&shape) {
        let weights = vec![[1.; 16]; shape[0] * shape[1] / 16];
        check_projection("F32", 0, CpuScalar::float_projection_calls, || {
            cpu.matmul_f32_panels(&input, &shape, &weights).unwrap()
        });
    }
}
