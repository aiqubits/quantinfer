//! Shared two-level affine quantization for GGML Q4_K and Q5_K.
use super::stored_f16_scale;
use crate::Result;
use quantinfer_core::{Q4KBlock, Q4_K_BLOCK_SIZE};

pub(super) struct Grid {
    pub scale: f32,
    pub min_scale: f32,
    scales: [u8; 8],
    mins: [u8; 8],
    pub codes: [u8; Q4_K_BLOCK_SIZE],
}

impl Grid {
    pub fn packed_scales(&self) -> [u8; 12] {
        let (scale_values, min_values) = (&self.scales, &self.mins);
        let mut packed_scales = [0_u8; 12];
        packed_scales[..4].copy_from_slice(&scale_values[..4]);
        packed_scales[4..8].copy_from_slice(&min_values[..4]);
        for index in 0..4 {
            packed_scales[8 + index] =
                (scale_values[4 + index] & 0x0f) | ((min_values[4 + index] & 0x0f) << 4);
            packed_scales[index] |= (scale_values[4 + index] >> 4) << 6;
            packed_scales[4 + index] |= (min_values[4 + index] >> 4) << 6;
        }
        packed_scales
    }

    pub fn q4(&self) -> Q4KBlock {
        let quantized = &self.codes;
        let mut packed_values = [0_u8; Q4_K_BLOCK_SIZE / 2];
        for group in 0..4 {
            for index in 0..32 {
                let offset = group * 32 + index;
                packed_values[offset] =
                    quantized[group * 64 + index] | (quantized[group * 64 + 32 + index] << 4);
            }
        }
        Q4KBlock {
            scale: self.scale,
            min_scale: self.min_scale,
            scales: self.packed_scales(),
            values: packed_values,
        }
    }
}

pub(super) fn quantize_grid<const MAX: u8>(
    chunk: &[f32; 256],
    importance: Option<&[f32; 256]>,
) -> Result<Grid> {
    let mut scales = [0.0_f32; 8];
    let mut mins = [0.0_f32; 8];
    for (subblock, values) in chunk.as_chunks::<32>().0.iter().enumerate() {
        let min = values
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min)
            .min(0.0);
        let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let scale = ((max - min) / f32::from(MAX)).max(f32::EPSILON);
        scales[subblock] = scale;
        mins[subblock] = -min;
    }
    let (baseline, baseline_error) = encode_block::<MAX>(chunk, scales, mins)?;
    // Preserve the native min/max Q5 and fitted Q4 encodings as controls.
    let mut best = baseline;
    if MAX == 15 {
        let fitted = std::array::from_fn::<_, 8, _>(|i| {
            fit_group::<MAX>(&chunk[i * 32..(i + 1) * 32], &[1.; 32], scales[i], mins[i])
        });
        if let Ok((candidate, error)) =
            encode_block::<MAX>(chunk, fitted.map(|p| p.0), fitted.map(|p| p.1))
        {
            if error < baseline_error {
                best = candidate;
            }
        }
    }
    let Some(weights) = importance else {
        return Ok(best);
    };
    // Refit with mean-square activation weights. Ignore inactive outliers
    // when seeding the solver, but retain a finite grid for silent groups.
    let fitted = std::array::from_fn::<_, 8, _>(|i| {
        let values = &chunk[i * 32..(i + 1) * 32];
        let w = &weights[i * 32..(i + 1) * 32];
        let active = values
            .iter()
            .zip(w)
            .filter(|(_, w)| **w > 0.)
            .map(|(&x, _)| x);
        let min = active.clone().fold(0.0f32, f32::min);
        let max = active.fold(f32::NEG_INFINITY, f32::max);
        if !max.is_finite() {
            return (scales[i], mins[i]);
        }
        fit_group::<MAX>(
            values,
            w,
            ((max - min) / f32::from(MAX)).max(f32::EPSILON),
            -min,
        )
    });
    if let Ok((mut candidate, _)) =
        encode_block::<MAX>(chunk, fitted.map(|p| p.0), fitted.map(|p| p.1))
    {
        // Each scale is stored in six bits. Revisit adjacent integer pairs
        // using the actual F16 global scales and F32 reconstruction order.
        let mut total = 0.;
        for i in 0..8 {
            let values = &chunk[i * 32..(i + 1) * 32];
            let w = &weights[i * 32..(i + 1) * 32];
            if w.iter().all(|&weight| weight == 0.) {
                continue;
            }
            let (s, m) = (candidate.scales[i], candidate.mins[i]);
            let mut error = f64::INFINITY;
            for scale in (s - 1).max(1)..=(s + 1).min(63) {
                for min in m.saturating_sub(1)..=(m + 1).min(63) {
                    let d = candidate.scale * f32::from(scale);
                    let offset = candidate.min_scale * f32::from(min);
                    let mut loss = 0.;
                    let mut codes = [0; 32];
                    for j in 0..32 {
                        codes[j] = code::<MAX>(values[j], f64::from(d), f64::from(offset));
                        loss += residual(values[j], d * f32::from(codes[j]) - offset, w[j]);
                    }
                    if loss < error {
                        error = loss;
                        candidate.scales[i] = scale;
                        candidate.mins[i] = min;
                        candidate.codes[i * 32..(i + 1) * 32].copy_from_slice(&codes);
                    }
                }
            }
            total += error;
        }
        let control = (0..8)
            .map(|i| {
                let d = best.scale * f32::from(best.scales[i]);
                let offset = best.min_scale * f32::from(best.mins[i]);
                (i * 32..(i + 1) * 32)
                    .map(|j| residual(chunk[j], d * f32::from(best.codes[j]) - offset, weights[j]))
                    .sum::<f64>()
            })
            .sum::<f64>();
        if total < control {
            best = candidate;
        }
    }
    Ok(best)
}

fn residual(value: f32, decoded: f32, importance: f32) -> f64 {
    f64::from(importance) * (f64::from(decoded) - f64::from(value)).powi(2)
}

fn code<const MAX: u8>(value: f32, scale: f64, minimum: f64) -> u8 {
    if scale == 0.0 {
        0
    } else {
        ((f64::from(value) + minimum) / scale)
            .round()
            .clamp(0., f64::from(MAX)) as u8
    }
}

fn fit_group<const MAX: u8>(
    values: &[f32],
    weights: &[f32],
    initial_scale: f32,
    initial_min: f32,
) -> (f32, f32) {
    let mut best = (f64::from(initial_scale), f64::from(initial_min));
    let mut best_error = f64::INFINITY;
    let sum_x = values
        .iter()
        .zip(weights)
        .map(|(&x, &w)| f64::from(w) * f64::from(x))
        .sum::<f64>();
    let count = weights.iter().copied().map(f64::from).sum::<f64>();
    for fraction in [1.0, 0.9, 0.8] {
        let center = f64::from(initial_scale) * (f64::from(MAX) * 0.5) - f64::from(initial_min);
        let mut scale = f64::from(initial_scale) * fraction;
        let mut minimum = (scale * (f64::from(MAX) * 0.5) - center).max(0.0);
        for _ in 0..5 {
            let (mut sum_q, mut sum_qq, mut sum_xq, mut error) = (0.0, 0.0, 0.0, 0.0);
            for (&value, &weight) in values.iter().zip(weights) {
                let w = f64::from(weight);
                let value = f64::from(value);
                let q = ((value + minimum) / scale)
                    .round()
                    .clamp(0.0, f64::from(MAX));
                error += w * (scale * q - minimum - value).powi(2);
                sum_q += w * q;
                sum_qq += w * q * q;
                sum_xq += w * value * q;
            }
            if error < best_error {
                best_error = error;
                best = (scale, minimum);
            }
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

pub(super) fn encode_block<const MAX: u8>(
    chunk: &[f32; Q4_K_BLOCK_SIZE],
    scales: [f32; 8],
    mins: [f32; 8],
) -> Result<(Grid, f64)> {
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
        quantized[index] = code::<MAX>(value, scale, minimum);
        error += (scale * f64::from(quantized[index]) - minimum - f64::from(value)).powi(2);
    }
    Ok((
        Grid {
            scale: d,
            min_scale: dmin,
            scales: scale_values,
            mins: min_values,
            codes: quantized,
        },
        error,
    ))
}
