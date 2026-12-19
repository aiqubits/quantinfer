//! Q4_K quantization and dequantization.

use quantinfer_core::{Q4KBlock, QuantizedTensorQ4K, Tensor, Q4_K_BLOCK_SIZE};

use super::{stored_f16_scale, validate_finite};
use crate::{QuantizationError, Result};

pub fn quantize_q4_k(input: &Tensor) -> Result<QuantizedTensorQ4K> {
    let values = input.as_f32()?;
    validate_finite(values)?;
    if !values.len().is_multiple_of(Q4_K_BLOCK_SIZE) {
        return Err(QuantizationError::InvalidInput(
            "Q4_K requires a multiple of 256 elements".to_owned(),
        ));
    }
    let mut blocks = Vec::with_capacity(values.len() / Q4_K_BLOCK_SIZE);
    for chunk in values.as_chunks::<Q4_K_BLOCK_SIZE>().0 {
        let mut scales = [0.0_f32; 8];
        let mut mins = [0.0_f32; 8];
        for (subblock, values) in chunk.as_chunks::<32>().0.iter().enumerate() {
            let min = values
                .iter()
                .copied()
                .fold(f32::INFINITY, f32::min)
                .min(0.0);
            let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let scale = ((max - min) / 15.0).max(f32::EPSILON);
            scales[subblock] = scale;
            mins[subblock] = -min;
        }
        let (baseline, baseline_error) = encode_block(chunk, scales, mins)?;
        let fitted = std::array::from_fn::<_, 8, _>(|i| {
            fit_group(&chunk[i * 32..(i + 1) * 32], scales[i], mins[i])
        });
        let candidate = encode_block(chunk, fitted.map(|v| v.0), fitted.map(|v| v.1));
        blocks.push(match candidate {
            Ok((candidate, error)) if error < baseline_error => candidate,
            _ => baseline,
        });
    }
    Ok(QuantizedTensorQ4K::from_blocks(
        input.shape().clone(),
        blocks,
    )?)
}

// Fit the affine grid independently of any evaluation/calibration dataset.
// Retain the old min/max encoding unless the complete serialized codebook has
// lower reconstruction SSE, including both levels of scale/min quantization.
fn fit_group(values: &[f32], initial_scale: f32, initial_min: f32) -> (f32, f32) {
    let mut best = (f64::from(initial_scale), f64::from(initial_min));
    let mut best_error = f64::INFINITY;
    let sum_x = values.iter().map(|&x| f64::from(x)).sum::<f64>();
    for fraction in [1.0, 0.9, 0.8] {
        let center = f64::from(initial_scale) * 7.5 - f64::from(initial_min);
        let mut scale = f64::from(initial_scale) * fraction;
        let mut minimum = (scale * 7.5 - center).max(0.0);
        for _ in 0..5 {
            let (mut sum_q, mut sum_qq, mut sum_xq, mut error) = (0.0, 0.0, 0.0, 0.0);
            for &value in values {
                let value = f64::from(value);
                let q = ((value + minimum) / scale).round().clamp(0.0, 15.0);
                error += (scale * q - minimum - value).powi(2);
                sum_q += q;
                sum_qq += q * q;
                sum_xq += value * q;
            }
            if error < best_error {
                best_error = error;
                best = (scale, minimum);
            }
            let count = values.len() as f64;
            let determinant = count * sum_qq - sum_q * sum_q;
            if determinant <= 0.0 {
                break;
            }
            scale = ((count * sum_xq - sum_x * sum_q) / determinant).max(f64::from(f32::EPSILON));
            minimum = ((scale * sum_q - sum_x) / count).max(0.0);
            if minimum == 0.0 && sum_qq > 0.0 {
                scale = (sum_xq / sum_qq).max(f64::from(f32::EPSILON));
            }
        }
    }
    (best.0 as f32, best.1 as f32)
}

fn encode_block(
    chunk: &[f32; Q4_K_BLOCK_SIZE],
    scales: [f32; 8],
    mins: [f32; 8],
) -> Result<(Q4KBlock, f64)> {
    let mut quantized = [0_u8; Q4_K_BLOCK_SIZE];
    let scale_max = scales.iter().copied().fold(0.0, f32::max).max(f32::EPSILON);
    let min_max = mins.iter().copied().fold(0.0, f32::max);
    let d = stored_f16_scale(scale_max / 63.0)?;
    let dmin = stored_f16_scale(if min_max == 0.0 { 1.0 } else { min_max / 63.0 })?;
    let scale_values = if d == 0.0 {
        [0; 8]
    } else {
        scales.map(|value| (value / d).round().clamp(1.0, 63.0) as u8)
    };
    let min_values = if dmin == 0.0 {
        [0; 8]
    } else {
        mins.map(|value| (value / dmin).round().clamp(0.0, 63.0) as u8)
    };
    // Select codes only after both levels of scale/min quantization. This
    // is the codebook the F16 wire encoding and runtime actually decode.
    let mut error = 0.0;
    for (index, &value) in chunk.iter().enumerate() {
        let subblock = index / 32;
        let scale = f64::from(d) * f64::from(scale_values[subblock]);
        let minimum = f64::from(dmin) * f64::from(min_values[subblock]);
        quantized[index] = if scale == 0.0 {
            0
        } else {
            ((f64::from(value) + minimum) / scale)
                .round()
                .clamp(0.0, 15.0) as u8
        };
        error += (scale * f64::from(quantized[index]) - minimum - f64::from(value)).powi(2);
    }
    let mut packed_scales = [0_u8; 12];
    packed_scales[..4].copy_from_slice(&scale_values[..4]);
    packed_scales[4..8].copy_from_slice(&min_values[..4]);
    for index in 0..4 {
        packed_scales[8 + index] =
            (scale_values[4 + index] & 0x0f) | ((min_values[4 + index] & 0x0f) << 4);
        packed_scales[index] |= (scale_values[4 + index] >> 4) << 6;
        packed_scales[4 + index] |= (min_values[4 + index] >> 4) << 6;
    }
    let mut packed_values = [0_u8; Q4_K_BLOCK_SIZE / 2];
    for group in 0..4 {
        for index in 0..32 {
            let offset = group * 32 + index;
            packed_values[offset] =
                quantized[group * 64 + index] | (quantized[group * 64 + 32 + index] << 4);
        }
    }
    Ok((
        Q4KBlock {
            scale: d,
            min_scale: dmin,
            scales: packed_scales,
            values: packed_values,
        },
        error,
    ))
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
        let (baseline, _) = encode_block(&values, scales, mins).unwrap();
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
