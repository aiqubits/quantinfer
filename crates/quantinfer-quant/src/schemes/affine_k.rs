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
        search_local::<MAX>(&mut candidate, chunk, weights, &STEPS, &STEPS);
        if stored_loss(&candidate, chunk, weights) < stored_loss(&best, chunk, weights) {
            best = candidate;
        }
    }
    refine::<MAX>(&mut best, chunk, weights);
    regrid::<MAX>(&mut best, chunk, weights);
    Ok(best)
}

const STEPS: [i8; 9] = [0, -1, 1, -2, 2, -3, 3, -4, 4];

// Match the two levels of stored scales and F32 reconstruction in the kernel.
// Keep the same within-group reduction order as the first search.
fn stored_loss(grid: &Grid, chunk: &[f32; 256], weights: &[f32; 256]) -> f64 {
    (0..8)
        .map(|i| {
            let d = grid.scale * f32::from(grid.scales[i]);
            let m = grid.min_scale * f32::from(grid.mins[i]);
            (i * 32..(i + 1) * 32)
                .map(|j| residual(chunk[j], d * f32::from(grid.codes[j]) - m, weights[j]))
                .sum::<f64>()
        })
        .sum()
}

fn search_local<const MAX: u8>(
    candidate: &mut Grid,
    chunk: &[f32; 256],
    weights: &[f32; 256],
    scale_steps: &[i8],
    min_steps: &[i8],
) {
    for i in 0..8 {
        let values = &chunk[i * 32..(i + 1) * 32];
        let w = &weights[i * 32..(i + 1) * 32];
        if w.iter().all(|&weight| weight == 0.) {
            // Even silent groups need codes on the current grid.
            let d = f64::from(candidate.scale) * f64::from(candidate.scales[i]);
            let m = f64::from(candidate.min_scale) * f64::from(candidate.mins[i]);
            for (dst, &x) in candidate.codes[i * 32..(i + 1) * 32].iter_mut().zip(values) {
                *dst = code::<MAX>(x, d, m);
            }
            continue;
        }
        let (s, m) = (candidate.scales[i], candidate.mins[i]);
        let mut error = f64::INFINITY;
        // Visit nearby codes first to get an early upper bound. Each
        // remaining term is nonnegative for validated channel weights.
        for &ds in scale_steps {
            let Some(scale @ 1..=63) = s.checked_add_signed(ds) else {
                continue;
            };
            for &dm in min_steps {
                let Some(min @ 0..=63) = m.checked_add_signed(dm) else {
                    continue;
                };
                let d = candidate.scale * f32::from(scale);
                let offset = candidate.min_scale * f32::from(min);
                let mut loss = 0.;
                let mut codes = [0; 32];
                for j in 0..32 {
                    codes[j] = code::<MAX>(values[j], f64::from(d), f64::from(offset));
                    loss += residual(values[j], d * f32::from(codes[j]) - offset, w[j]);
                    if loss >= error {
                        break;
                    }
                }
                if loss < error {
                    error = loss;
                    candidate.scales[i] = scale;
                    candidate.mins[i] = min;
                    candidate.codes[i * 32..(i + 1) * 32].copy_from_slice(&codes);
                }
            }
        }
    }
}

// A scale chosen for the largest fitted group puts it at the six-bit
// limit. Leave four codes of headroom (the first search radius) in a
// second grid so a saturated group can also move upwards. Center each
// local search on the previous *physical* scale and offset.
fn regrid<const MAX: u8>(grid: &mut Grid, chunk: &[f32; 256], weights: &[f32; 256]) {
    if weights.iter().all(|&x| x == 0.) {
        return;
    }
    const FACTOR: f32 = 63. / 59.;
    let (Ok(scale), Ok(min_scale)) = (
        stored_f16_scale(grid.scale * FACTOR),
        stored_f16_scale(grid.min_scale * FACTOR),
    ) else {
        return;
    };
    if scale == 0. || (scale, min_scale) == (grid.scale, grid.min_scale) {
        return;
    }
    let mut candidate = Grid {
        scale,
        min_scale,
        scales: grid
            .scales
            .map(|s| (grid.scale * f32::from(s) / scale).round().clamp(1., 63.) as u8),
        mins: if min_scale == 0. {
            [0; 8]
        } else {
            grid.mins.map(|m| {
                (grid.min_scale * f32::from(m) / min_scale)
                    .round()
                    .clamp(0., 63.) as u8
            })
        },
        codes: grid.codes,
    };
    search_local::<MAX>(&mut candidate, chunk, weights, &STEPS[..5], &STEPS[..7]);
    refine::<MAX>(&mut candidate, chunk, weights);
    if stored_loss(&candidate, chunk, weights) < stored_loss(grid, chunk, weights) {
        *grid = candidate;
    }
}

/// Fit the two superblock scales against the actual integer grids. Keep
/// candidate codes private until the stored F16 scales reduce weighted loss.
fn refine<const MAX: u8>(grid: &mut Grid, chunk: &[f32; 256], weights: &[f32; 256]) {
    if weights.iter().all(|&x| x == 0.) {
        return;
    }
    for _ in 0..3 {
        // For fixed codes the decoded value is d*a - dmin*b.
        let (mut aa, mut ab, mut bb, mut ax, mut bx) = (0., 0., 0., 0., 0.);
        let mut before = 0.;
        for i in 0..256 {
            let w = f64::from(weights[i]);
            let x = f64::from(chunk[i]);
            let a = f64::from(grid.scales[i / 32]) * f64::from(grid.codes[i]);
            let b = f64::from(grid.mins[i / 32]);
            aa += w * a * a;
            ab += w * a * b;
            bb += w * b * b;
            ax += w * a * x;
            bx += w * b * x;
            let d = grid.scale * f32::from(grid.scales[i / 32]);
            let m = grid.min_scale * f32::from(grid.mins[i / 32]);
            before += residual(chunk[i], d * f32::from(grid.codes[i]) - m, weights[i]);
        }
        let det = aa * bb - ab * ab;
        let (d, m) = if aa > 0. && bb == 0. {
            (ax / aa, f64::from(grid.min_scale))
        } else if det > f64::EPSILON * aa * bb {
            let m = (ab * ax - aa * bx) / det;
            if m < 0. {
                (ax / aa, 0.)
            } else {
                ((bb * ax - ab * bx) / det, m)
            }
        } else {
            break;
        };
        if d <= 0. || !d.is_finite() || !m.is_finite() {
            break;
        }
        let (Ok(d), Ok(m)) = (stored_f16_scale(d as f32), stored_f16_scale(m as f32)) else {
            break;
        };
        if (d, m) == (grid.scale, grid.min_scale) {
            break;
        }
        let mut next = [0; 256];
        let mut after = 0.;
        for i in 0..256 {
            let scale = d * f32::from(grid.scales[i / 32]);
            let offset = m * f32::from(grid.mins[i / 32]);
            next[i] = code::<MAX>(chunk[i], f64::from(scale), f64::from(offset));
            after += residual(chunk[i], scale * f32::from(next[i]) - offset, weights[i]);
        }
        if after >= before {
            break;
        }
        grid.scale = d;
        grid.min_scale = m;
        let done = next == grid.codes;
        grid.codes = next;
        if done {
            break;
        }
    }
}

fn residual(value: f32, decoded: f32, importance: f32) -> f64 {
    f64::from(importance) * (f64::from(decoded) - f64::from(value)).powi(2)
}

fn code<const MAX: u8>(value: f32, scale: f64, minimum: f64) -> u8 {
    if scale == 0.0 {
        0
    } else {
        // The target range is unsigned. Below 0.5 even the greatest
        // representable value smaller than 0.5 must stay at zero: adding
        // 0.5 first would round that sum to 1. Above the boundary, adding
        // 0.5 then truncating agrees with ties-away for this small grid.
        let q = (f64::from(value) + minimum) / scale;
        if q < 0.5 {
            0
        } else {
            ((q + 0.5) as u8).min(MAX)
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn loss(grid: &Grid, x: &[f32; 256], w: &[f32; 256]) -> f64 {
        (0..256)
            .map(|i| {
                let d = grid.scale * f32::from(grid.scales[i / 32]);
                let m = grid.min_scale * f32::from(grid.mins[i / 32]);
                residual(x[i], d * f32::from(grid.codes[i]) - m, w[i])
            })
            .sum()
    }

    fn check_fit<const MAX: u8>() {
        let mut seed = 0x9c353u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as i32 as f32) / 2147483648.
        };
        let mut improved = 0;
        for row in 0..128 {
            let weights = std::array::from_fn(|_| next().powi(4));
            let values = std::array::from_fn(|_| {
                (next()
                    + match row % 3 {
                        0 => 1.1,
                        1 => -1.1,
                        _ => 0.,
                    })
                    * 0.03
            });
            let mut grid = quantize_grid::<MAX>(&values, None).unwrap();
            let before = loss(&grid, &values, &weights);
            refine::<MAX>(&mut grid, &values, &weights);
            let after = loss(&grid, &values, &weights);
            assert!(after <= before);
            improved += usize::from(after < before);
            assert!(grid.codes.iter().all(|&q| q <= MAX));
            for s in [grid.scale, grid.min_scale] {
                assert!(s.is_finite() && s >= 0.);
                assert_eq!(s, half::f16::from_f32(s).to_f32());
            }
        }
        assert!(improved > 64, "only {improved} improved");
        for value in [0., -0.002, 1e-8] {
            let mut grid = quantize_grid::<MAX>(&[value; 256], None).unwrap();
            let mut one = [0.; 256];
            one[30] = f32::MAX;
            for weights in [[0.; 256], one] {
                let before = loss(&grid, &[value; 256], &weights);
                refine::<MAX>(&mut grid, &[value; 256], &weights);
                assert!(loss(&grid, &[value; 256], &weights) <= before);
            }
        }
    }

    #[test]
    fn unsigned_codes_match_rounded_reference_at_all_half_steps() {
        for i in -2..=33 {
            let x = f64::from(i) + 0.5;
            for q in [x.next_down(), x, x.next_up(), -1e100, 1e100] {
                assert_eq!(code::<15>(0., 1., q), q.round().clamp(0., 15.) as u8);
                assert_eq!(code::<31>(0., 1., q), q.round().clamp(0., 31.) as u8);
            }
        }
        assert_eq!(code::<31>(1., 0., 1.), 0);
    }

    fn verify_regrid<const MAX: u8>() {
        let mut seed = 2139u32;
        let mut random = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as i32 as f32) / 2147483648.
        };
        let mut improved = 0;
        for row in 0..96 {
            let x = std::array::from_fn(|_| random() * 0.02);
            let w = std::array::from_fn(|i| {
                if row % 3 == 0 && i < 32 {
                    0.
                } else {
                    random().powi(4)
                }
            });
            let mut grid = quantize_grid::<MAX>(&x, None).unwrap();
            refine::<MAX>(&mut grid, &x, &w);
            let before = loss(&grid, &x, &w);
            regrid::<MAX>(&mut grid, &x, &w);
            let after = loss(&grid, &x, &w);
            assert!(after <= before);
            improved += usize::from(after < before);
            assert!(grid.scales.iter().chain(&grid.mins).all(|&s| s <= 63));
            assert!(grid.codes.iter().all(|&q| q <= MAX));
            for v in [grid.scale, grid.min_scale] {
                assert!(v.is_finite() && v >= 0.);
                assert_eq!(v, half::f16::from_f32(v).to_f32());
            }
        }
        assert!(improved > 0);
        let x = [0.25; 256];
        let mut grid = quantize_grid::<MAX>(&x, None).unwrap();
        for scale in [grid.scale, 65504.] {
            grid.scale = scale;
            let before = (grid.scale, grid.min_scale, grid.packed_scales(), grid.codes);
            let w = if scale == 65504. {
                [1.; 256]
            } else {
                [0.; 256]
            };
            regrid::<MAX>(&mut grid, &x, &w);
            assert_eq!(
                before,
                (grid.scale, grid.min_scale, grid.packed_scales(), grid.codes)
            );
        }
    }
    #[test]
    fn second_grid_keeps_first_fit_on_overflow_and_never_increases_loss() {
        verify_regrid::<15>();
        verify_regrid::<31>();
    }

    #[test]
    fn refit_respects_stored_scales_weighted_loss_and_singular_grids() {
        check_fit::<15>();
        check_fit::<31>();
    }
}
