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
    // Compare unsigned magnitudes so a NaN or infinity in any lane
    // propagates to the maximum. This also avoids a separate finite scan.
    let bits = chunk.iter().map(|v| v.abs().to_bits()).max().unwrap();
    let maximum = f32::from_bits(bits);
    validate_finite(&[maximum])?;
    let mut scale = if maximum == 0.0 {
        1.0
    } else {
        (maximum / 127.0).max(f32::from_bits(1))
    };
    // Keep reconstructed extrema finite even when division rounded upwards.
    if !(scale * 127.0).is_finite() {
        scale = scale.next_down();
    }
    let values = chunk.map(|v| round_q8(v / scale));
    Ok(Q8_0Block { scale, values })
}

// Truncating twice the magnitude gives the integer part and one half-bit.
// A signed right shift rounds negative half steps down, so only positive
// half steps need the bias to reproduce round()'s ties away from zero.
// Clamp first to keep the bias in range, including for saturated casts.
#[inline]
fn round_q8(x: f32) -> i8 {
    let twice = ((x * 2.0) as i16).clamp(-254, 254);
    ((twice + i16::from(twice > 0)) >> 1) as i8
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

#[cfg(test)]
mod tests {
    use super::{quantize_q8_0_block, round_q8};

    #[test]
    fn rounding_matches_scalar_at_every_integer_and_half_step() {
        for step in -256..=256 {
            let x = step as f32 * 0.5;
            for v in [x.next_down(), x, x.next_up()] {
                assert_eq!(round_q8(v), v.round().clamp(-127.0, 127.0) as i8, "{v}");
            }
        }
    }

    #[test]
    fn a_non_finite_value_in_any_lane_rejects_the_block() {
        for index in 0..32 {
            for bad in [
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NAN,
                f32::from_bits(0xff80_0001),
            ] {
                let mut values = [f32::MAX; 32];
                values[index] = bad;
                assert!(quantize_q8_0_block(&values).is_err());
            }
        }
    }

    #[test]
    fn extreme_blocks_keep_the_same_scales_and_codes_as_scalar() {
        for peak in [0., f32::from_bits(1), f32::MIN_POSITIVE, 127., f32::MAX] {
            let data = std::array::from_fn(|i| peak * ((i as f32 - 16.) / 16.));
            let block = quantize_q8_0_block(&data).unwrap();
            let mut scale = if peak == 0. {
                1.
            } else {
                (peak / 127.).max(f32::from_bits(1))
            };
            if !(scale * 127.).is_finite() {
                scale = scale.next_down();
            }
            assert_eq!(block.scale.to_bits(), scale.to_bits());
            assert_eq!(
                block.values,
                data.map(|v| (v / scale).round().clamp(-127., 127.) as i8)
            );
        }
    }
}
