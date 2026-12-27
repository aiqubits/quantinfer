//! Q4_K quantization and dequantization.

use quantinfer_core::{QuantizedTensorQ4K, Tensor, Q4_K_BLOCK_SIZE};

use super::{affine_k::quantize_grid, validate_finite};
use crate::{QuantizationError, Result};

pub fn quantize_q4_k(input: &Tensor) -> Result<QuantizedTensorQ4K> {
    quantize_weighted(input, None)
}

pub(crate) fn quantize_weighted(
    input: &Tensor,
    importance: Option<&[f32]>,
) -> Result<QuantizedTensorQ4K> {
    let values = input.as_f32()?;
    validate_finite(values)?;
    if !values.len().is_multiple_of(Q4_K_BLOCK_SIZE) {
        return Err(QuantizationError::InvalidInput(
            "Q4_K requires a multiple of 256 elements".to_owned(),
        ));
    }
    let mut blocks = Vec::with_capacity(values.len() / Q4_K_BLOCK_SIZE);
    for (i, chunk) in values.as_chunks::<Q4_K_BLOCK_SIZE>().0.iter().enumerate() {
        let weights = importance.map(|w| {
            let rows = w.as_chunks::<Q4_K_BLOCK_SIZE>().0;
            &rows[i % rows.len()]
        });
        let grid = quantize_grid::<15>(chunk, weights)?;
        blocks.push(grid.q4());
    }
    Ok(QuantizedTensorQ4K::from_blocks(
        input.shape().clone(),
        blocks,
    )?)
}

pub fn dequantize_q4_k(input: &QuantizedTensorQ4K) -> Result<Tensor> {
    let mut output = Vec::with_capacity(input.num_elements());
    for block in input.blocks() {
        let mut scales = [0_u8; 8];
        let mut mins = [0_u8; 8];
        for index in 0..4 {
            scales[index] = block.scales[index] & 0x3f;
            mins[index] = block.scales[4 + index] & 0x3f;
        }
        for index in 0..4 {
            scales[4 + index] =
                (block.scales[8 + index] & 0x0f) | ((block.scales[index] >> 6) << 4);
            mins[4 + index] =
                (block.scales[8 + index] >> 4) | ((block.scales[4 + index] >> 6) << 4);
        }
        for index in 0..Q4_K_BLOCK_SIZE {
            let group = index / 64;
            let within_group = index % 64;
            let packed = block.values[group * 32 + within_group % 32];
            let quantized = if within_group < 32 {
                packed & 0x0f
            } else {
                packed >> 4
            };
            let subblock = index / 32;
            let scale = block.scale * f32::from(scales[subblock]);
            let minimum = block.min_scale * f32::from(mins[subblock]);
            output.push(scale * f32::from(quantized) - minimum);
        }
    }
    Ok(Tensor::from_f32(input.shape().clone(), output)?)
}

#[cfg(test)]
mod fit_tests {
    use super::*;

    #[test]
    fn shifted_distributions_improve_after_serialized_affine_grid_fitting() {
        let values: [f32; 256] = std::array::from_fn(|i| {
            let group = (i / 32) as f32;
            let value = ((i * 17 % 53) as f32 / 53.0 - 0.5) * (0.03 + group * 0.01);
            if i % 32 == 0 {
                value * 2.7 - 0.015
            } else {
                value - 0.015
            }
        });
        let scales = std::array::from_fn(|i| {
            let group = &values[i * 32..(i + 1) * 32];
            let low = group.iter().copied().fold(0.0_f32, f32::min);
            (group.iter().copied().fold(f32::NEG_INFINITY, f32::max) - low) / 15.0
        });
        let mins = std::array::from_fn(|i| {
            -values[i * 32..(i + 1) * 32]
                .iter()
                .copied()
                .fold(0.0_f32, f32::min)
        });
        let baseline = super::super::affine_k::encode_block::<15>(&values, scales, mins)
            .unwrap()
            .0
            .q4();
        let baseline = QuantizedTensorQ4K::from_blocks(vec![256], vec![baseline]).unwrap();
        let input = Tensor::from_f32(vec![256], values.to_vec()).unwrap();
        let refined = quantize_q4_k(&input).unwrap();
        let mse = |packed: &QuantizedTensorQ4K| {
            dequantize_q4_k(packed)
                .unwrap()
                .as_f32()
                .unwrap()
                .iter()
                .zip(values)
                .map(|(&a, b)| (f64::from(a) - f64::from(b)).powi(2))
                .sum::<f64>()
        };
        assert!(
            mse(&refined) < mse(&baseline) * 0.99,
            "{} vs {}",
            mse(&refined),
            mse(&baseline)
        );
    }
}
