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
    for (subblock, output) in output.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let scale = block.scale * f32::from(block.scales[subblock]);
        for (local, value) in output.iter_mut().enumerate() {
            let index = subblock * 16 + local;
            let half = index / 128;
            let within = index % 128;
            let group = within / 32;
            let column = within % 32;
            let packed = block.low_bits[half * 64 + (group % 2) * 32 + column];
            let low = if group < 2 { packed & 15 } else { packed >> 4 };
            let high = (block.high_bits[half * 32 + column] >> (group * 2)) & 3;
            *value = scale * (i32::from(low | (high << 4)) - 32) as f32;
        }
    }
}
