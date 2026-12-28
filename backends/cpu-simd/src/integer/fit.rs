//! Evaluate both scales while each 32-value group is resident. Accumulate
//! the eight error lanes in the same order as the portable fit. Only the
//! selected codes need integer correction sums.

use super::AffineQ8K;
use std::arch::x86_64::*;

#[target_feature(enable = "avx2")]
fn encode(src: &[f32; 32], scale: f32, cost: &mut __m256, offsets: &mut f32) -> [i8; 32] {
    let step = _mm256_set1_ps(scale);
    let mut sum = _mm256_setzero_ps();
    let codes = std::array::from_fn(|i| {
        // SAFETY: four complete eight-float slices, unaligned loads.
        let v = unsafe { _mm256_loadu_ps(src.as_ptr().add(8 * i)) };
        let q = crate::activation::signed_codes_avx2(v, step);
        let err = _mm256_sub_ps(v, _mm256_mul_ps(_mm256_cvtepi32_ps(q), step));
        *cost = _mm256_add_ps(*cost, _mm256_mul_ps(err, err));
        sum = _mm256_add_ps(sum, err);
        q
    });
    let bias = lanes(sum).iter().sum::<f32>();
    *offsets += bias * bias;
    crate::activation::pack_avx2(codes)
}

#[target_feature(enable = "avx2")]
fn lanes(v: __m256) -> [f32; 8] {
    // SAFETY: __m256 is a vector of eight f32 values.
    unsafe { std::mem::transmute::<__m256, [f32; 8]>(v) }
}

#[target_feature(enable = "avx2")]
pub(super) fn batch(rows: &[[f32; 256]]) -> Option<Vec<AffineQ8K>> {
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let groups = row.as_chunks::<32>().0;
        let (peaks, peak) = AffineQ8K::peaks::<8>(row)?;
        let base = peak / 127. * 0.0625;
        if base < f32::MIN_POSITIVE {
            let (bytes, scale) = crate::activation::quantize(row)?;
            out.push(AffineQ8K::pack(bytes, scale));
            continue;
        }
        // SAFETY: the array contains eight complete magnitude bit patterns.
        let max = unsafe { _mm256_loadu_si256(peaks.as_ptr().cast()) };
        // Divide by the peak before multiplying by 16, including near f32::MAX.
        let ratio = _mm256_div_ps(_mm256_castsi256_ps(max), _mm256_set1_ps(peak));
        let local = _mm256_ceil_ps(_mm256_mul_ps(ratio, _mm256_set1_ps(16.)));
        let grid = lanes(_mm256_max_ps(local, _mm256_set1_ps(1.)));
        let scales = [base, base * (127. / 125.)];
        let mut bytes = [[0; 256]; 2];
        let mut cost = [_mm256_setzero_ps(); 2];
        let mut offsets = [0f32; 2];
        for (g, src) in groups.iter().enumerate() {
            for j in 0..2 {
                bytes[j].as_chunks_mut::<32>().0[g] =
                    encode(src, scales[j] * grid[g], &mut cost[j], &mut offsets[j]);
            }
        }
        let err = cost.map(|v| lanes(v).iter().sum::<f32>());
        let choice = usize::from(err[1] < err[0] && offsets[1] < offsets[0]);
        let factors = std::array::from_fn(|i| grid[i / 2] as i16);
        out.push(AffineQ8K::pack_grouped(
            bytes[choice],
            scales[choice],
            factors,
        ));
    }
    Some(out)
}

/// Accumulate scale corrections while the rounded values are still in
/// registers. Pack both candidate grids. Each code is in [-127, 127].
#[target_feature(enable = "avx2")]
pub(super) fn halves(row: &[f32; 256], base: f32, peak: f32, factors: [i16; 16]) -> AffineQ8K {
    let first = half_pass(row, base, &factors);
    let second = half_pass(row, peak / 126. * 0.0625, &factors);
    first.choose(second, factors)
}

#[target_feature(enable = "avx2")]
fn half_pass(row: &[f32; 256], base: f32, factors: &[i16; 16]) -> super::GridFit {
    let mut bytes = [0; 256];
    let mut cost = _mm256_setzero_ps();
    let mut offsets = 0.;
    let mut numerator = _mm256_setzero_ps();
    let mut denominator = _mm256_setzero_si256();
    for (j, src) in row.as_chunks::<32>().0.iter().enumerate() {
        let mut sums = _mm256_setzero_ps();
        let codes = std::array::from_fn(|i| {
            let f = _mm256_set1_epi32(i32::from(factors[2 * j + i / 2]));
            let step = _mm256_mul_ps(_mm256_set1_ps(base), _mm256_cvtepi32_ps(f));
            // SAFETY: four complete, potentially unaligned eight-float slices.
            let x = unsafe { _mm256_loadu_ps(src.as_ptr().add(i * 8)) };
            let code = crate::activation::signed_codes_avx2(x, step);
            let err = _mm256_sub_ps(x, _mm256_mul_ps(_mm256_cvtepi32_ps(code), step));
            cost = _mm256_add_ps(cost, _mm256_mul_ps(err, err));
            sums = _mm256_add_ps(sums, err);
            let q = _mm256_mullo_epi32(code, f);
            numerator = _mm256_add_ps(numerator, _mm256_mul_ps(err, _mm256_cvtepi32_ps(q)));
            denominator = _mm256_add_epi32(denominator, _mm256_mullo_epi32(q, q));
            code
        });
        let bias = lanes(sums).into_iter().sum::<f32>();
        offsets += bias * bias;
        bytes.as_chunks_mut::<32>().0[j] = crate::activation::pack_avx2(codes);
    }
    // SAFETY: all eight lanes are initialized signed 32-bit integers.
    let norm = unsafe { std::mem::transmute::<__m256i, [i32; 8]>(denominator) };
    super::GridFit {
        bytes,
        scale: AffineQ8K::refit_scale(base, lanes(numerator), norm),
        loss: lanes(cost).into_iter().sum(),
        offsets,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ties_and_neighbors_match_signed_scalar_rounding() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        // SAFETY: AVX2 was detected. Check every rounding boundary, both
        // signs and the two adjacent representable numbers.
        unsafe {
            for n in 0..=127 {
                let tie = n as f32 + 0.5;
                let near = [tie.next_down(), tie, tie.next_up(), 0.];
                let x = std::array::from_fn(|i| if i % 8 < 4 { near[i % 4] } else { -near[i % 4] });
                let mut costs = _mm256_setzero_ps();
                let mut offset = 0.;
                assert_eq!(
                    encode(&x, 1., &mut costs, &mut offset),
                    x.map(|v| v.round().clamp(-127., 127.) as i8)
                );
            }
        }
    }
}
