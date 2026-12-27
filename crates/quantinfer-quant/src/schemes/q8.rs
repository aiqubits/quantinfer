//! Q8_0 quantization and dequantization.

use quantinfer_core::{Q8_0Block, QuantizedTensor, Tensor, Q8_0_BLOCK_SIZE};

use super::validate_finite;
use crate::{QuantizationError, Result};

pub fn quantize_q8_0(input: &Tensor) -> Result<QuantizedTensor> {
    let values = input.as_f32()?;
    if !values.len().is_multiple_of(Q8_0_BLOCK_SIZE) {
        return Err(QuantizationError::InvalidInput(
            "Q8_0 requires a multiple of 32 elements".to_owned(),
        ));
    }
    let blocks = values
        .as_chunks::<Q8_0_BLOCK_SIZE>()
        .0
        .iter()
        .map(quantize_q8_0_block)
        .collect::<Result<Vec<_>>>()?;
    Ok(QuantizedTensor::from_blocks(input.shape().clone(), blocks)?)
}

/// Quantize one native Q8_0 block without allocating a tensor.
pub fn quantize_q8_0_block(chunk: &[f32; Q8_0_BLOCK_SIZE]) -> Result<Q8_0Block> {
    validate_finite(chunk)?;
    let maximum = chunk.iter().copied().map(f32::abs).fold(0.0, f32::max);
    let mut scale = if maximum == 0.0 {
        1.0
    } else {
        (maximum / 127.0).max(f32::from_bits(1))
    };
    // Keep reconstructed extrema finite even when division rounded upwards.
    if !(scale * 127.0).is_finite() {
        scale = scale.next_down();
    }
    let values = chunk.map(|v| (v / scale).round().clamp(-127.0, 127.0) as i8);
    Ok(Q8_0Block { scale, values })
}

pub fn dequantize_q8_0(input: &QuantizedTensor) -> Result<Tensor> {
    let values = input
        .blocks()
        .iter()
        .flat_map(|block| {
            block
                .values
                .iter()
                .map(move |value| block.scale * f32::from(*value))
        })
        .collect();
    Ok(Tensor::from_f32(input.shape().clone(), values)?)
}
