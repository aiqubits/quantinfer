use quantinfer_backend_cpu_simd::{QuantizedDot, SimdIsa};

fn main() {
    let mut input = [0_f32; 32];
    input[0] = 1.;
    input[8] = 2_f32.powi(-25);
    input[16] = -1.;
    input[24] = 2_f32.powi(-25);
    let codes = [9_u8; 32];
    let expected = (input[0] + input[16]) + (input[8] + input[24]);
    println!(
        "canonical_16_lane_tree={expected:e} bits={:08x}",
        expected.to_bits()
    );
    for isa in [SimdIsa::Avx2, SimdIsa::Avx512] {
        if let Some(kernel) = QuantizedDot::for_isa(isa) {
            let value = kernel.q4(&input, 1., &codes);
            println!("{isa:?}={value:e} bits={:08x}", value.to_bits());
        }
    }
}
