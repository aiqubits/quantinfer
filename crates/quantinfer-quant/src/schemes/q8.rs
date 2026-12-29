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

// Above 2^23, adjacent f32 values are one unit apart. Adding the bias
// rounds the bounded magnitude to the nearest integer, with ties to even.
// The low byte then holds that integer directly, avoiding a saturating
// float-to-byte cast per lane. Restore ties away from zero only when the
// magnitude rounded down by exactly 0.5. All inputs have been validated.
#[inline]
fn round_q8(x: f32) -> i8 {
    const BIAS: f32 = 8_388_608.;
    let magnitude = x.abs().min(127.);
    let rounded = magnitude + BIAS;
    let half = magnitude - (rounded - BIAS) == 0.5;
    let code = (rounded.to_bits() as i8) + i8::from(half);
    if x.is_sign_negative() {
        -code
    } else {
        code
    }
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
    fn subnormal_scales_can_produce_ratios_beyond_the_code_range() {
        // 190 / 127 rounds to one unit of the subnormal lattice, so the
        // first two values really do exceed the representable code range.
        for units in [127, 128, 189, 190, 191, 192, 317, 318] {
            let data = std::array::from_fn(|i| {
                let value = f32::from_bits(units - (i / 2) as u32);
                if i % 2 == 0 {
                    value
                } else {
                    -value
                }
            });
            let block = quantize_q8_0_block(&data).unwrap();
            if units == 190 {
                assert_eq!(block.scale.to_bits(), 1);
                assert_eq!(&block.values[..2], &[127, -127]);
            }
            assert_eq!(
                block.values,
                data.map(|v| { (v / block.scale).round().clamp(-127., 127.) as i8 })
            );
        }
    }

    #[test]
    #[ignore = "exhaustive finite f32 comparison, run in release mode"]
    fn all_finite_q8_inputs_match_scalar_rounding() {
        for bits in 0..=u32::MAX {
            let x = f32::from_bits(bits);
            if x.is_finite() {
                assert_eq!(round_q8(x), x.round().clamp(-127., 127.) as i8, "{bits:#x}");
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
