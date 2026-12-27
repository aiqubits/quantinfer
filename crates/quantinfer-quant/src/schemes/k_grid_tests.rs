//! Exhaustive scalar oracle for the codebook that is actually serialized.
use super::{quantize_q4_k, quantize_q5_k, quantize_q6_k};
use crate::{NativeQ4KProvider, NativeQ5KProvider, NativeQ6KProvider, QuantizationProvider};
use half::f16;
use quantinfer_core::Tensor;

fn input() -> Tensor {
    let mut values = Vec::new();
    for block in 0..4 {
        for index in 0..256 {
            let value = ((index * 17 + block * 31) % 67) as f32 - 33.0;
            values.push(
                value / 19.0 * (block + 1) as f32 * 0.031 * (0.27 + (index / 32) as f32 * 0.09)
                    - 0.012,
            );
        }
    }
    values.extend([0.0; 256]);
    values.extend([-0.002; 256]);
    values.extend([1.0e-8; 256]);
    Tensor::from_f32(vec![values.len()], values).unwrap()
}
fn scale_min(bytes: &[u8; 12], sub: usize) -> (f64, f64) {
    let (s, m) = if sub < 4 {
        (bytes[sub] & 63, bytes[4 + sub] & 63)
    } else {
        let index = sub - 4;
        (
            (bytes[8 + index] & 15) | ((bytes[index] >> 6) << 4),
            (bytes[8 + index] >> 4) | ((bytes[index + 4] >> 6) << 4),
        )
    };
    (f64::from(s), f64::from(m))
}
fn best(value: f32, actual: i32, range: std::ops::RangeInclusive<i32>, scale: f64, min: f64) {
    let error = |code: i32| (scale * f64::from(code) - min - f64::from(value)).abs();
    let expected = range.map(error).fold(f64::INFINITY, f64::min);
    let tolerance = (scale.abs() * 64.0 + min.abs() + f64::from(value).abs())
        * f64::from(f32::EPSILON)
        + 1.0e-300;
    assert!(
        error(actual) <= expected + tolerance,
        "value {value} code {actual} error {} best {expected} scale {scale} min {min}",
        error(actual)
    );
}

#[test]
fn q4_k_uses_nearest_points_of_its_stored_f16_codebook() {
    let input = input();
    let packed = quantize_q4_k(&input).unwrap();
    for (values, block) in input
        .as_f32()
        .unwrap()
        .as_chunks::<256>()
        .0
        .iter()
        .zip(packed.blocks())
    {
        let wire_scale = f16::from_f32(block.scale).to_f32();
        let wire_min = f16::from_f32(block.min_scale).to_f32();
        for (index, &value) in values.iter().enumerate() {
            let (s, m) = scale_min(&block.scales, index / 32);
            let byte = block.values[index / 64 * 32 + index % 32];
            let code = if index % 64 < 32 {
                byte & 15
            } else {
                byte >> 4
            };
            best(
                value,
                i32::from(code),
                0..=15,
                f64::from(wire_scale) * s,
                f64::from(wire_min) * m,
            );
        }
        assert_eq!(block.scale, wire_scale);
        assert_eq!(block.min_scale, wire_min);
    }
}
#[test]
fn q5_k_uses_nearest_points_of_its_stored_f16_codebook() {
    let input = input();
    let packed = quantize_q5_k(&input).unwrap();
    for (values, block) in input
        .as_f32()
        .unwrap()
        .as_chunks::<256>()
        .0
        .iter()
        .zip(packed.blocks())
    {
        let wire_scale = f16::from_f32(block.scale).to_f32();
        let wire_min = f16::from_f32(block.min_scale).to_f32();
        for (index, &value) in values.iter().enumerate() {
            let (s, m) = scale_min(&block.scales, index / 32);
            let group = index / 64;
            let within = index % 64;
            let byte = block.values[group * 32 + within % 32];
            let low = if within < 32 { byte & 15 } else { byte >> 4 };
            let high = (block.high_bits[within % 32] >> (group * 2 + within / 32)) & 1;
            best(
                value,
                i32::from(low | (high << 4)),
                0..=31,
                f64::from(wire_scale) * s,
                f64::from(wire_min) * m,
            );
        }
        assert_eq!(block.scale, wire_scale);
        assert_eq!(block.min_scale, wire_min);
    }
}
#[test]
fn q6_k_uses_nearest_points_of_its_stored_f16_codebook() {
    let input = input();
    let packed = quantize_q6_k(&input).unwrap();
    for (values, block) in input
        .as_f32()
        .unwrap()
        .as_chunks::<256>()
        .0
        .iter()
        .zip(packed.blocks())
    {
        let wire_scale = f16::from_f32(block.scale).to_f32();
        for (index, &value) in values.iter().enumerate() {
            let half = index / 128;
            let stripe = index % 128 / 32;
            let column = index % 32;
            let low = block.low_bits[half * 64 + stripe % 2 * 32 + column];
            let low = if stripe < 2 { low & 15 } else { low >> 4 };
            let high = (block.high_bits[half * 32 + column] >> (stripe * 2)) & 3;
            best(
                value,
                i32::from(low | (high << 4)) - 32,
                -32..=31,
                f64::from(wire_scale) * f64::from(block.scales[index / 16]),
                0.0,
            );
        }
        assert_eq!(block.scale, wire_scale);
    }
}

#[test]
fn k_quant_providers_reject_nonrepresentable_wire_scales() {
    let input = Tensor::from_f32(vec![256], vec![f32::MAX; 256]).unwrap();
    let providers: [&dyn QuantizationProvider; 3] =
        [&NativeQ4KProvider, &NativeQ5KProvider, &NativeQ6KProvider];
    for provider in providers {
        assert!(provider.quantize(&input).is_err());
    }
}

#[test]
fn k_quant_reports_subgrid_loss() {
    let input = Tensor::from_f32(vec![256], vec![1.0e-8; 256]).unwrap();
    let providers: [&dyn QuantizationProvider; 3] =
        [&NativeQ4KProvider, &NativeQ5KProvider, &NativeQ6KProvider];
    for provider in providers {
        let packed = provider.quantize(&input).unwrap();
        assert!(provider
            .dequantize(&packed)
            .unwrap()
            .as_f32()
            .unwrap()
            .iter()
            .all(|&value| value == 0.0));
        assert_eq!(
            provider
                .error_report(&input, &packed)
                .unwrap()
                .relative_l2_error,
            1.0
        );
    }
}

#[test]
fn k_quant_keeps_values_resolvable_by_subnormal_f16_scales() {
    let input = Tensor::from_f32(vec![256], vec![5.0e-7; 256]).unwrap();
    let providers: [&dyn QuantizationProvider; 3] =
        [&NativeQ4KProvider, &NativeQ5KProvider, &NativeQ6KProvider];
    for provider in providers {
        let packed = provider.quantize(&input).unwrap();
        assert!(
            provider
                .error_report(&input, &packed)
                .unwrap()
                .relative_l2_error
                < 0.1
        );
    }
}

#[test]
fn affine_k_calibration_preserves_or_improves_every_serialized_block() {
    use crate::ImatrixKProvider;
    use quantinfer_core::{QuantizationAxis, QuantizationScheme};
    let mut state = 123u32;
    let mut random = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state as i32 as f32 / i32::MAX as f32
    };
    let importance = std::array::from_fn::<_, 768, _>(|i| match i {
        0..256 => random().abs().powi(4),
        256..512 if i % 32 != 0 && i >= 288 => 1.,
        _ => 0.,
    });
    let input = Tensor::from_f32(
        vec![768, 32],
        (0..768 * 32)
            .map(|i| {
                let channel = i % 768;
                if (256..512).contains(&channel) && channel % 32 == 0 {
                    -10.0
                } else {
                    (random() + ((i / 768) % 3) as f32 - 1.) * 0.02
                }
            })
            .collect(),
    )
    .unwrap();
    for native in [
        &NativeQ4KProvider as &dyn QuantizationProvider,
        &NativeQ5KProvider,
    ] {
        let calibrated = ImatrixKProvider::new(native.scheme(), &importance).unwrap();
        let descriptor = calibrated
            .storage_descriptor(input.shape().clone())
            .unwrap();
        assert_eq!(descriptor.quantization_axis, QuantizationAxis::Axis(0));
        let decode =
            |p: &dyn QuantizationProvider| p.dequantize(&p.quantize(&input).unwrap()).unwrap();
        let control = decode(native);
        let candidate = decode(&calibrated);
        let mut total = [0.; 2];
        for (i, weights) in input
            .as_f32()
            .unwrap()
            .as_chunks::<256>()
            .0
            .iter()
            .enumerate()
        {
            let offset = i * 256;
            let channels = &importance[offset % 768..offset % 768 + 256];
            let error = |data: &Tensor| {
                weights
                    .iter()
                    .zip(channels)
                    .zip(&data.as_f32().unwrap()[offset..offset + 256])
                    .map(|((&x, &w), &y)| f64::from(w) * (f64::from(y) - f64::from(x)).powi(2))
                    .sum::<f64>()
            };
            let (before, after) = (error(&control), error(&candidate));
            assert!(after <= before);
            if i % 3 == 2 {
                assert_eq!(
                    control.as_f32().unwrap()[offset..offset + 256],
                    candidate.as_f32().unwrap()[offset..offset + 256]
                );
            }
            if i % 3 == 0 {
                total[0] += before;
                total[1] += after;
            }
        }
        // The previous 3x3 search reached 0.747 and 0.659 on this fixed
        // fixture. Check the wider search after decoding the actual blocks.
        let limit = match native.scheme() {
            QuantizationScheme::Q4_K => 0.72,
            QuantizationScheme::Q5_K => 0.62,
            _ => unreachable!(),
        };
        assert!(total[1] < total[0] * limit, "weighted loss {total:?}");
        eprintln!("{:?} weighted loss {total:?}", native.scheme());
        assert!(calibrated
            .quantize(&input.clone().reshape(vec![256, 96]).unwrap())
            .is_err());
        for invalid in [
            vec![1.; 32],
            vec![0.; 256],
            vec![-1.; 256],
            vec![f32::NAN; 256],
        ] {
            assert!(ImatrixKProvider::new(native.scheme(), &invalid).is_err());
        }
    }
    assert!(ImatrixKProvider::new(QuantizationScheme::Q6_K, &importance).is_err());
}
