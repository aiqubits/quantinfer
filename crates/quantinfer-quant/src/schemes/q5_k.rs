//! Q5_K quantization and dequantization.

use quantinfer_core::{Q5KBlock, QuantizedTensorQ5K, Tensor, Q4_K_BLOCK_SIZE};

use super::{affine_k::quantize_grid, validate_finite};
use crate::{QuantizationError, Result};

pub fn quantize_q5_k(input: &Tensor) -> Result<QuantizedTensorQ5K> {
    quantize_weighted(input, None)
}

pub(crate) fn quantize_weighted(
    input: &Tensor,
    importance: Option<&[f32]>,
) -> Result<QuantizedTensorQ5K> {
    let values = input.as_f32()?;
    validate_finite(values)?;
    if !values.len().is_multiple_of(Q4_K_BLOCK_SIZE) {
        return Err(QuantizationError::InvalidInput(
            "Q5_K requires a multiple of 256 elements".to_owned(),
        ));
    }
    let mut blocks = Vec::with_capacity(values.len() / Q4_K_BLOCK_SIZE);
    for (i, chunk) in values.as_chunks::<Q4_K_BLOCK_SIZE>().0.iter().enumerate() {
        let weights = importance.map(|w| {
            let rows = w.as_chunks::<Q4_K_BLOCK_SIZE>().0;
            &rows[i % rows.len()]
        });
        let grid = quantize_grid::<31>(chunk, weights)?;
        let mut low = [0_u8; 128];
        let mut high = [0_u8; 32];
        for group in 0..4 {
            for (index, bits) in high.iter_mut().enumerate() {
                let offset = group * 32 + index;
                let first = grid.codes[group * 64 + index];
                let second = grid.codes[group * 64 + 32 + index];
                low[offset] = (first & 0xf) | ((second & 0xf) << 4);
                if first & 0x10 != 0 {
                    *bits |= 1 << (2 * group);
                }
                if second & 0x10 != 0 {
                    *bits |= 1 << (2 * group + 1);
                }
            }
        }
        blocks.push(Q5KBlock {
            scale: grid.scale,
            min_scale: grid.min_scale,
            scales: grid.packed_scales(),
            high_bits: high,
            values: low,
        });
    }
    Ok(QuantizedTensorQ5K::from_blocks(
        input.shape().clone(),
        blocks,
    )?)
}

pub fn dequantize_q5_k(input: &QuantizedTensorQ5K) -> Result<Tensor> {
    let mut output = Vec::with_capacity(input.num_elements());
    for block in input.blocks() {
        let mut scales = [0_u8; 8];
        let mut mins = [0_u8; 8];
        for index in 0..4 {
            scales[index] = block.scales[index] & 0x3f;
            mins[index] = block.scales[4 + index] & 0x3f;
            scales[4 + index] = (block.scales[8 + index] & 0xf) | ((block.scales[index] >> 6) << 4);
            mins[4 + index] =
                (block.scales[8 + index] >> 4) | ((block.scales[4 + index] >> 6) << 4);
        }
        for index in 0..Q4_K_BLOCK_SIZE {
            let group = index / 64;
            let within = index % 64;
            let packed = block.values[group * 32 + within % 32];
            let mut q = if within < 32 {
                packed & 0xf
            } else {
                packed >> 4
            };
            if block.high_bits[within % 32]
                & (1 << (if within < 32 {
                    2 * group
                } else {
                    2 * group + 1
                }))
                != 0
            {
                q += 16;
            }
            let subblock = index / 32;
            output.push(
                block.scale * f32::from(scales[subblock]) * f32::from(q)
                    - block.min_scale * f32::from(mins[subblock]),
            );
        }
    }
    Ok(Tensor::from_f32(input.shape().clone(), output)?)
}
