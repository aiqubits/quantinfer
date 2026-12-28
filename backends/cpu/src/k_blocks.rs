//! Bounded block decoding; no full floating-point copy of quantized weights.
use quantinfer_core::{Q4KBlock, Q5KBlock, Q6KBlock};

fn scales(encoded: &[u8; 12]) -> ([u8; 8], [u8; 8]) {
    let mut scales = [0; 8];
    let mut mins = [0; 8];
    for i in 0..4 {
        scales[i] = encoded[i] & 0x3f;
        mins[i] = encoded[4 + i] & 0x3f;
        scales[4 + i] = (encoded[8 + i] & 0xf) | ((encoded[i] >> 6) << 4);
        mins[4 + i] = (encoded[8 + i] >> 4) | ((encoded[4 + i] >> 6) << 4);
    }
    (scales, mins)
}

pub(crate) fn q4(block: &Q4KBlock, output: &mut [f32; 256]) {
    let (scales, mins) = scales(&block.scales);
    for (subblock, output) in output.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let scale = block.scale * f32::from(scales[subblock]);
        let min = block.min_scale * f32::from(mins[subblock]);
        for (local, value) in output.iter_mut().enumerate() {
            let packed = block.values[(subblock / 2) * 32 + local];
            let code = if subblock.is_multiple_of(2) {
                packed & 15
            } else {
                packed >> 4
            };
            *value = scale * f32::from(code) - min;
        }
    }
}

pub(crate) fn q5(block: &Q5KBlock, output: &mut [f32; 256]) {
    let (scales, mins) = scales(&block.scales);
    for (subblock, output) in output.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let scale = block.scale * f32::from(scales[subblock]);
        let min = block.min_scale * f32::from(mins[subblock]);
        for (local, value) in output.iter_mut().enumerate() {
            let packed = block.values[(subblock / 2) * 32 + local];
            let low = if subblock.is_multiple_of(2) {
                packed & 15
            } else {
                packed >> 4
            };
            let code = low | (((block.high_bits[local] >> subblock) & 1) << 4);
            *value = scale * f32::from(code) - min;
        }
    }
}

pub(crate) fn q6(block: &Q6KBlock, output: &mut [f32; 256]) {
    for (subblock, dst) in output.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let scale = block.scale * f32::from(block.scales[subblock]);
        let half = subblock / 8;
        let group = (subblock / 2) % 4;
        let col = (subblock % 2) * 16;
        let lo = half * 64 + (group % 2) * 32 + col;
        let hi = half * 32 + col;
        let shift = group * 2;
        let nibble = (group / 2) * 4;
        for (i, y) in dst.iter_mut().enumerate() {
            let low = (block.low_bits[lo + i] >> nibble) & 15;
            let high = (block.high_bits[hi + i] >> shift) & 3;
            *y = scale * (i32::from(low | (high << 4)) - 32) as f32;
        }
    }
}

// Resolve the decoder once per projection, outside the K and output loops.
macro_rules! decoder {
    ($method:ident,$block:ty,$decode:ident) => {
        pub(crate) fn $method<'a>(
            &self,
            blocks: &'a [$block],
        ) -> impl Fn(usize, &mut [f32; 256]) + Sync + 'a {
            #[cfg(feature = "simd")]
            let simd = self
                .float_isa()
                .and_then(quantinfer_backend_cpu_simd::KDecoder::$decode);
            move |index, out| {
                let b = &blocks[index];
                #[cfg(feature = "simd")]
                if let Some(kernel) = &simd {
                    return kernel.decode(b, out);
                }
                $decode(b, out)
            }
        }
    };
}
impl super::CpuScalar {
    decoder!(decode_q4_k, Q4KBlock, q4);
    decoder!(decode_q5_k, Q5KBlock, q5);
    decoder!(decode_q6_k, Q6KBlock, q6);
}
