//! Direct output-row products with symmetric dynamic activations. The native
//! QIF axis is different. Callers must explicitly select this lossy path.
#[cfg(target_arch = "x86_64")]
mod fit;
mod panel;
mod strict;
use super::ActivationQ8;
pub use panel::KRows32;
use quantinfer_core::{Q4KBlock, Q5KBlock, Q6KBlock, Q8_0Block};
pub use strict::{KDecode16, KDecoder};

#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
#[derive(Clone, Debug)]
pub struct ActivationQ8K<const LOCAL: usize = 0> {
    bytes: [i8; 256],
    sums: [i16; 16],
    factors: [i16; LOCAL],
    scale: f32,
}

/// Local factors apply only to the affine Q4_K/Q5_K products. Uniform
/// activations retain their existing layout, including for Q6_K.
pub type AffineQ8K = ActivationQ8K<16>;

impl ActivationQ8K {
    pub fn quantize(x: &[f32; 256]) -> Option<Self> {
        let (bytes, scale) = crate::activation::quantize(x)?;
        Some(Self::pack(bytes, scale))
    }

    /// Quantize a projection input once before reusing it over output rows.
    pub fn quantize_blocks(isa: crate::SimdIsa, rows: &[[f32; 256]]) -> Option<Vec<Self>> {
        crate::activation::batch(isa, rows, Self::pack)
    }

    fn pack(bytes: [i8; 256], scale: f32) -> Self {
        let sums = std::array::from_fn(|i| {
            bytes[i * 16..i * 16 + 16]
                .iter()
                .map(|&q| i16::from(q))
                .sum()
        });
        Self {
            bytes,
            sums,
            factors: [],
            scale,
        }
    }
}

// The average residual over 32 codes also contributes to the affine
// offset. Charge its squared norm once more when selecting a starting
// grid. Require lower elementwise loss too, retaining the first on ties.
struct GridFit {
    bytes: [i8; 256],
    scale: f32,
    loss: f32,
    offsets: f32,
}

impl GridFit {
    fn choose(self, other: Self, factors: [i16; 16]) -> AffineQ8K {
        let best = if other.loss < self.loss
            && other.loss + other.offsets / 32. < self.loss + self.offsets / 32.
        {
            other
        } else {
            self
        };
        AffineQ8K::pack_grouped(best.bytes, best.scale, factors)
    }
}

impl AffineQ8K {
    /// Select a local step from the block step and its first three binary
    /// subdivisions. A smaller group can use the finer grid without clipping.
    pub fn quantize_grouped(isa: crate::SimdIsa, rows: &[[f32; 256]]) -> Option<Vec<Self>> {
        Self::grouped::<false, 8>(isa, rows)
    }

    /// Assign each group of 32 one of sixteen multiples of the base step.
    /// A signed 16-input sum still fits in i16 (16 * 127 * 16 = 32512).
    pub fn quantize_q4(isa: crate::SimdIsa, rows: &[[f32; 256]]) -> Option<Vec<Self>> {
        Self::grouped::<true, 8>(isa, rows)
    }

    /// Give each 16-input partial sum its own scale without changing the
    /// packed format or the 16-step limit on the integer correction.
    /// Compare starting grids using the full range and one spare code.
    /// Use the least-squares scale for the selected signed codes.
    pub fn quantize_halves(isa: crate::SimdIsa, rows: &[[f32; 256]]) -> Option<Vec<Self>> {
        Self::grouped::<true, 16>(isa, rows)
    }

    /// Fit Q5_K to one of two non-clipping grids per 256 values.
    /// Both use the same 16 local factors and the same integer products.
    /// The second grid leaves two codes of headroom. Require lower squared
    /// error for both individual values and 32-element group sums. Group
    /// sums enter the offset term of each affine dot product directly.
    pub fn quantize_affine(isa: crate::SimdIsa, rows: &[[f32; 256]]) -> Option<Vec<Self>> {
        #[cfg(target_arch = "x86_64")]
        if isa != crate::SimdIsa::Neon && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: complete fixed-width blocks and AVX2 was detected.
            return unsafe { fit::batch(rows) };
        }
        let mut blocks = Self::quantize_q4(isa, rows)?;
        Self::fit(rows, &mut blocks);
        Some(blocks)
    }

    // Sum independent lanes in a fixed order on all backends. Only replace
    // the incumbent on a strict improvement. There is no extra model state
    // or allocation, and the second grid cannot increase the integer bounds.
    #[inline(always)]
    fn fit(rows: &[[f32; 256]], blocks: &mut [Self]) {
        for (row, block) in rows.iter().zip(blocks) {
            // Uniform zero and subnormal fallbacks have no local grid.
            if !block.factors.contains(&16) {
                continue;
            }
            let scale = block.scale * (127. / 125.);
            let mut candidate = [0i8; 256];
            let mut costs = [[0f32; 8]; 2];
            let mut group_costs = [0f32; 2];
            for (g, src) in row.as_chunks::<32>().0.iter().enumerate() {
                let factor = f32::from(block.factors[2 * g]);
                let steps = [block.scale * factor, scale * factor];
                let other = &mut candidate.as_chunks_mut::<32>().0[g];
                *other = src.map(|x| (x / steps[1]).round().clamp(-127., 127.) as i8);
                for (mode, codes) in [&block.bytes.as_chunks::<32>().0[g], other]
                    .into_iter()
                    .enumerate()
                {
                    let mut errors = [0f32; 8];
                    for (x, q) in src.as_chunks::<8>().0.iter().zip(codes.as_chunks::<8>().0) {
                        for lane in 0..8 {
                            let err = x[lane] - f32::from(q[lane]) * steps[mode];
                            costs[mode][lane] += err * err;
                            errors[lane] += err;
                        }
                    }
                    let bias = errors.into_iter().sum::<f32>();
                    group_costs[mode] += bias * bias;
                }
            }
            let [original, trial] = costs.map(|v| v.iter().sum::<f32>());
            if trial < original && group_costs[1] < group_costs[0] {
                let factors = block.factors;
                *block = Self::pack_grouped(candidate, scale, factors);
            }
        }
    }

    fn grouped<const FINE: bool, const COUNT: usize>(
        isa: crate::SimdIsa,
        rows: &[[f32; 256]],
    ) -> Option<Vec<Self>> {
        #[cfg(target_arch = "x86_64")]
        if isa != crate::SimdIsa::Neon && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: all rows are complete blocks and AVX2 is available.
            return unsafe { Self::encode_x86::<FINE, COUNT>(rows) };
        }
        let _ = isa;
        Self::encode::<FINE, COUNT>(rows, |row, base, peak, factors| {
            if COUNT == 16 {
                let pass = |scale: f32| {
                    let mut bytes = [0i8; 256];
                    let mut num = [0f32; 8];
                    let mut den = [0i32; 8];
                    let mut cost = [0f32; 8];
                    let mut offsets = 0.;
                    for (j, group) in row.as_chunks::<32>().0.iter().enumerate() {
                        let mut sums = [0f32; 8];
                        for (i, &x) in group.iter().enumerate() {
                            let factor = factors[2 * j + i / 16];
                            let step = scale * f32::from(factor);
                            let code = (x / step).round().clamp(-127., 127.) as i8;
                            let err = x - f32::from(code) * step;
                            let q = i32::from(code) * i32::from(factor);
                            num[i % 8] += err * q as f32;
                            den[i % 8] += q * q;
                            cost[i % 8] += err * err;
                            sums[i % 8] += err;
                            bytes[j * 32 + i] = code;
                        }
                        let bias = sums.into_iter().sum::<f32>();
                        offsets += bias * bias;
                    }
                    GridFit {
                        bytes,
                        scale: Self::refit_scale(scale, num, den),
                        loss: cost.into_iter().sum(),
                        offsets,
                    }
                };
                pass(base).choose(pass(peak / 126. * 0.0625), factors)
            } else {
                let mut bytes = [0i8; 256];
                for (i, (&x, code)) in row.iter().zip(&mut bytes).enumerate() {
                    let step = base * f32::from(factors[i / 16]);
                    *code = (x / step).round().clamp(-127., 127.) as i8;
                }
                Self::pack_grouped(bytes, base, factors)
            }
        })
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn encode_x86<const FINE: bool, const COUNT: usize>(rows: &[[f32; 256]]) -> Option<Vec<Self>> {
        Self::encode::<FINE, COUNT>(rows, |row, base, peak, factors| {
            if COUNT == 16 {
                return fit::halves(row, base, peak, factors);
            }
            let mut bytes = [0; 256];
            for (i, (src, dst)) in row
                .as_chunks::<32>()
                .0
                .iter()
                .zip(bytes.as_chunks_mut::<32>().0)
                .enumerate()
            {
                *dst = crate::activation::encode_avx2(src, base * f32::from(factors[2 * i]));
            }
            Self::pack_grouped(bytes, base, factors)
        })
    }

    // With the local factors and signed codes held fixed, the least-squares
    // correction is dot(residual, q) / dot(q, q), q = factor * code.
    // Eight independent lanes give the same summation order on every ISA.
    #[inline(always)]
    fn refit_scale(base: f32, numerator: [f32; 8], denominator: [i32; 8]) -> f32 {
        // Even the full reduction is bounded by 256 * (16 * 127)^2 < 2^31.
        let norm = denominator.into_iter().sum::<i32>();
        if norm == 0 {
            return base;
        }
        let fitted = base + numerator.into_iter().sum::<f32>() / norm as f32;
        if fitted >= f32::MIN_POSITIVE && (fitted * 16.).is_finite() {
            fitted
        } else {
            base
        }
    }

    // Positive IEEE-754 bit patterns are ordered by magnitude, with
    // infinities and NaNs above every finite value.
    #[inline(always)]
    fn peaks<const COUNT: usize>(row: &[f32; 256]) -> Option<([u32; COUNT], f32)> {
        const { assert!(COUNT == 8 || COUNT == 16) };
        let mut peaks = [0u32; COUNT];
        for (dst, chunk) in peaks.iter_mut().zip(row.chunks_exact(256 / COUNT)) {
            *dst = chunk.iter().map(|v| v.abs().to_bits()).max()?;
        }
        let peak = f32::from_bits(*peaks.iter().max()?);
        peak.is_finite().then_some((peaks, peak))
    }

    // Inline the group loop into the ISA-specific entry point so peak
    // selection and scale rounding use the same instruction set as packing.
    #[inline(always)]
    fn encode<const FINE: bool, const COUNT: usize>(
        rows: &[[f32; 256]],
        pack: impl Fn(&[f32; 256], f32, f32, [i16; 16]) -> Self,
    ) -> Option<Vec<Self>> {
        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            let (peaks, peak) = Self::peaks::<COUNT>(row)?;
            let base = (peak / 127.) * if FINE { 0.0625 } else { 0.125 };
            if base < f32::MIN_POSITIVE {
                let (bytes, scale) = crate::activation::quantize(row)?;
                out.push(Self::pack(bytes, scale));
                continue;
            }
            let grid = peaks.map(|bits| {
                let max = f32::from_bits(bits);
                if FINE {
                    // Divide before multiplying to avoid overflow near f32::MAX.
                    ((max / peak) * 16.).ceil().max(1.) as i16
                } else if max <= peak * 0.125 {
                    1
                } else if max <= peak * 0.25 {
                    2
                } else if max <= peak * 0.5 {
                    4
                } else {
                    8
                }
            });
            // One factor per 16 signed values. A 32-value group repeats
            // its factor for the two independently corrected half sums.
            let factors: [i16; 16] = std::array::from_fn(|i| grid[i / (16 / COUNT)]);
            out.push(pack(row, base, peak, factors));
        }
        Some(out)
    }

    fn pack_grouped(bytes: [i8; 256], base: f32, factors: [i16; 16]) -> Self {
        let mut block = Self::pack(bytes, base);
        for (s, f) in block.sums.iter_mut().zip(factors) {
            *s *= f;
        }
        block.factors = factors;
        block
    }

    fn pack(bytes: [i8; 256], scale: f32) -> Self {
        let plain = ActivationQ8K::<0>::pack(bytes, scale);
        Self {
            bytes,
            scale,
            sums: plain.sums,
            factors: [1; 16],
        }
    }
}

type Product<A, W> = unsafe fn(&[A], &[W]) -> f32;

type Four<A, W> = unsafe fn(&[A], &[W]) -> [f32; 4];

#[derive(Clone, Copy, Debug)]
pub struct IntegerDot {
    k_isa: crate::SimdIsa,
    q8_four: Four<ActivationQ8, Q8_0Block>,
    q4_four: Four<ActivationQ8K, Q4KBlock>,
    local_q4_four: Four<AffineQ8K, Q4KBlock>,
    q5_four: Four<ActivationQ8K, Q5KBlock>,
    local_q5_four: Four<AffineQ8K, Q5KBlock>,
    q6_four: Four<ActivationQ8K, Q6KBlock>,
    q4: Product<ActivationQ8K, Q4KBlock>,
    local_q4: Product<AffineQ8K, Q4KBlock>,
    q5: Product<ActivationQ8K, Q5KBlock>,
    local_q5: Product<AffineQ8K, Q5KBlock>,
    q6: Product<ActivationQ8K, Q6KBlock>,
    q8: Product<ActivationQ8, Q8_0Block>,
}

macro_rules! checked_product {
    ($name:ident,$a:ty,$w:ty) => {
        pub fn $name(&self, x: &[$a], w: &[$w]) -> f32 {
            assert_eq!(x.len(), w.len());
            // SAFETY: construction checks all required features. Both buffers have one
            // complete block per iteration, with no partial tail.
            unsafe { (self.$name)(x, w) }
        }
    };
}

macro_rules! checked_four {
    ($name:ident, $a:ty, $w:ty) => {
        pub fn $name(&self, x: &[$a], w: &[$w]) -> [f32; 4] {
            assert_eq!(w.len().checked_mul(4), Some(x.len()));
            // SAFETY: construction checks all required features. All four input rows have
            // exactly one activation for each complete output weight block.
            unsafe { (self.$name)(x, w) }
        }
    };
}

impl IntegerDot {
    checked_four!(q8_four, ActivationQ8, Q8_0Block);
    checked_four!(q4_four, ActivationQ8K, Q4KBlock);
    checked_four!(local_q4_four, AffineQ8K, Q4KBlock);
    checked_four!(q5_four, ActivationQ8K, Q5KBlock);
    checked_four!(local_q5_four, AffineQ8K, Q5KBlock);
    checked_four!(q6_four, ActivationQ8K, Q6KBlock);

    /// Honor the requested ISA ceiling. K blocks can fall back to AVX2
    /// when AVX-512 lacks byte instructions or VNNI. Q8_0 stays on AVX2.
    pub fn for_isa(isa: crate::SimdIsa) -> Option<Self> {
        if isa == crate::SimdIsa::Neon {
            return None;
        }
        let dot = Self::avx2()?;
        #[cfg(target_arch = "x86_64")]
        if isa == crate::SimdIsa::Avx512
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            return Some(Self {
                k_isa: isa,
                q4_four: x86::q4_wide_tile::<4>,
                local_q4_four: x86::local_q4_wide_tile::<4>,
                q5_four: x86::q5_wide_tile::<4>,
                local_q5_four: x86::local_q5_wide_tile::<4>,
                q6_four: x86::q6_wide_tile::<4>,
                q4: x86::q4_wide,
                local_q4: x86::local_q4_wide,
                q5: x86::q5_wide,
                local_q5: x86::local_q5_wide,
                q6: x86::q6_wide,
                ..dot
            });
        }
        Some(dot)
    }

    pub fn k_isa(&self) -> crate::SimdIsa {
        self.k_isa
    }

    pub fn avx2() -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            return Some(Self {
                k_isa: crate::SimdIsa::Avx2,
                q8_four: x86::q8_four,
                q4_four: x86::q4_tile::<4>,
                local_q4_four: x86::local_q4_tile::<4>,
                q5_four: x86::q5_tile::<4>,
                local_q5_four: x86::local_q5_tile::<4>,
                q6_four: x86::q6_tile::<4>,
                q4: x86::q4,
                local_q4: x86::local_q4,
                q5: x86::q5,
                local_q5: x86::local_q5,
                q6: x86::q6,
                q8: x86::q8,
            });
        }
        None
    }
    checked_product!(q4, ActivationQ8K, Q4KBlock);
    checked_product!(local_q4, AffineQ8K, Q4KBlock);
    checked_product!(q5, ActivationQ8K, Q5KBlock);
    checked_product!(local_q5, AffineQ8K, Q5KBlock);
    checked_product!(q6, ActivationQ8K, Q6KBlock);
    checked_product!(q8, ActivationQ8, Q8_0Block);
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    fn sum(x: __m256i) -> i32 {
        let half = _mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256::<1>(x));
        let pair = _mm_add_epi32(half, _mm_shuffle_epi32::<0x4e>(half));
        _mm_cvtsi128_si32(_mm_add_epi32(pair, _mm_shuffle_epi32::<0xb1>(pair)))
    }

    // In four-row prefill, pair reductions across rows before
    // folding the two 128-bit halves. Single-row decode still reduces
    // directly. The integer sums are exact in both orders.
    #[target_feature(enable = "avx2")]
    fn sums<const M: usize>(v: [__m256i; M]) -> [i32; M] {
        const { assert!(M == 1 || M == 4) };
        if M == 1 {
            return [sum(v[0]); M];
        }
        let ab = _mm256_hadd_epi32(v[0], v[1]);
        let cd = _mm256_hadd_epi32(v[2], v[3]);
        let halves = _mm256_hadd_epi32(ab, cd);
        let dots = _mm_add_epi32(
            _mm256_castsi256_si128(halves),
            _mm256_extracti128_si256::<1>(halves),
        );
        let mut out = [0i32; M];
        // SAFETY: M is four. The register has four full i32 sums.
        unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), dots) };
        out
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn load(bytes: &[u8; 32]) -> __m256i {
        // SAFETY: unaligned load of exactly one complete 32-byte row.
        unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) }
    }

    #[target_feature(enable = "avx2")]
    fn load_signed(bytes: &[i8; 32]) -> __m256i {
        // SAFETY: unaligned load of exactly one complete 32-byte row.
        unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) }
    }

    #[target_feature(enable = "avx2")]
    fn signed_pairs(w: __m256i, x: __m256i) -> __m256i {
        // The unsigned magnitude may be 128. Activations exclude -128,
        // so sign transfer is exact and 2*128*127 fits signed i16.
        _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w))
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn q8(x: &[ActivationQ8], w: &[Q8_0Block]) -> f32 {
        let mut result = 0.;
        for (a, b) in x.iter().zip(w) {
            let pairs = signed_pairs(load_signed(&b.values), load_signed(&a.bytes));
            let dot = sum(_mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
            result += (a.scale * b.scale) * dot as f32;
        }
        result
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn q8_four(x: &[ActivationQ8], w: &[Q8_0Block]) -> [f32; 4] {
        let mut result = _mm_setzero_ps();
        for (k, b) in w.iter().enumerate() {
            let weight = load_signed(&b.values);
            let mut dots = [_mm256_setzero_si256(); 4];
            let mut scales = [0.; 4];
            for r in 0..4 {
                let a = &x[r * w.len() + k];
                let pairs = signed_pairs(weight, load_signed(&a.bytes));
                dots[r] = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
                scales[r] = a.scale;
            }
            // Each half contains four partial sums, one per input row.
            let ab = _mm256_hadd_epi32(dots[0], dots[1]);
            let cd = _mm256_hadd_epi32(dots[2], dots[3]);
            let halves = _mm256_hadd_epi32(ab, cd);
            let dot = _mm_add_epi32(
                _mm256_castsi256_si128(halves),
                _mm256_extracti128_si256::<1>(halves),
            );
            let factors = _mm_mul_ps(
                _mm_set_ps(scales[3], scales[2], scales[1], scales[0]),
                _mm_set1_ps(b.scale),
            );
            result = _mm_add_ps(result, _mm_mul_ps(factors, _mm_cvtepi32_ps(dot)));
        }
        let mut out = [0.; 4];
        // SAFETY: one complete four-float output vector.
        unsafe { _mm_storeu_ps(out.as_mut_ptr(), result) };
        out
    }

    // Affine codes and scales are at most 31 and 63. With a maximum
    // local factor of 16 the scaled sum is at most 256*31*127*63*16,
    // which fits i32. Uniform Q6 has no local factors.
    #[target_feature(enable = "avx2")]
    fn local_scales<const N: usize>(a: &ActivationQ8K<N>, scales: __m256i) -> __m256i {
        if N == 0 {
            return scales;
        }
        const { assert!(N == 0 || N == 16) };
        // SAFETY: there are sixteen signed scale factors.
        _mm256_mullo_epi16(scales, unsafe {
            _mm256_loadu_si256(a.factors.as_ptr().cast())
        })
    }

    #[target_feature(enable = "avx2")]
    fn local_affine<const M: usize, const N: usize>(
        a: [&ActivationQ8K<N>; M],
        scales: &[u8; 12],
        low: &[u8; 128],
        high: Option<&[u8; 32]>,
    ) -> [(i32, i32); M] {
        let mut total = [_mm256_setzero_si256(); M];
        let (s, m) = affine_scales(scales);
        let factors = a.map(|row| local_scales(row, _mm256_cvtepi8_epi16(s)));
        let high = high.map(|bytes| load(bytes));
        for g in 0..8 {
            let codes = affine_codes(low, high, g);
            // Q5_K uses at most 31*127*2 per signed i16 pair.
            for r in 0..M {
                let scale = _mm256_permutevar8x32_epi32(factors[r], _mm256_set1_epi32(g as i32));
                // The first 128-bit lane holds inputs 0..16, the other
                // holds 16..32. Each needs its own duplicated multiplier.
                let scale = _mm256_shuffle_epi8(
                    scale,
                    _mm256_setr_epi64x(
                        0x0100010001000100,
                        0x0100010001000100,
                        0x0302030203020302,
                        0x0302030203020302,
                    ),
                );
                let chunk = &a[r].bytes.as_chunks::<32>().0[g];
                let pairs = _mm256_maddubs_epi16(codes, load_signed(chunk));
                total[r] = _mm256_add_epi32(total[r], _mm256_madd_epi16(pairs, scale));
            }
        }
        let dots = sums::<M>(total);
        let mins = sums::<M>(std::array::from_fn(|r| correction(&a[r].sums, m)));
        std::array::from_fn(|r| (dots[r], mins[r]))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn affine_codes(low: &[u8; 128], high: Option<__m256i>, g: usize) -> __m256i {
        let mask = _mm256_set1_epi8(15);
        let packed = load(&low.as_chunks::<32>().0[g / 2]);
        let mut codes = _mm256_and_si256(
            if g.is_multiple_of(2) {
                packed
            } else {
                _mm256_srli_epi16::<4>(packed)
            },
            mask,
        );
        if let Some(bits) = high {
            let flag = _mm256_set1_epi8((1u8 << g) as i8);
            let present = _mm256_cmpeq_epi8(_mm256_and_si256(bits, flag), flag);
            codes = _mm256_or_si256(codes, _mm256_and_si256(present, _mm256_set1_epi8(16)));
        }
        codes
    }

    // Eight unsigned six-bit scales and minimums, stored as three
    // groups of four bytes. Repeat each value for the two 16-byte sums.
    #[target_feature(enable = "avx2")]
    fn affine_scales(packed: &[u8; 12]) -> (__m128i, __m256i) {
        let (s, m) = affine_params(packed);
        (
            _mm_unpacklo_epi8(s, s),
            _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(m, m)),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn affine_params(packed: &[u8; 12]) -> (__m128i, __m128i) {
        let [s, m, both] = packed.as_chunks::<4>().0 else {
            unreachable!()
        };
        let (s, m, both) = (
            u32::from_le_bytes(*s),
            u32::from_le_bytes(*m),
            u32::from_le_bytes(*both),
        );
        let unpack = |low: u32, high: u32| {
            let first = low & 0x3f3f3f3f;
            let last = (high & 0x0f0f0f0f) | ((low & 0xc0c0c0c0) >> 2);
            _mm_cvtsi64_si128((i64::from(last) << 32) | i64::from(first))
        };
        (unpack(s, both), unpack(m, both >> 4))
    }

    #[target_feature(enable = "avx2")]
    fn correction(sums: &[i16; 16], weights: __m256i) -> __m256i {
        // SAFETY: the sixteen signed group sums occupy 32 bytes.
        let sums = unsafe { _mm256_loadu_si256(sums.as_ptr().cast()) };
        _mm256_madd_epi16(sums, weights)
    }

    // A 64-code chunk spans four 16-byte groups. Each group scale
    // multiplies eight adjacent byte-pair sums.
    #[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
    fn expand_scales(s: __m128i, g: usize) -> __m512i {
        let pos = _mm256_set_epi64x(
            0x0303030303030303,
            0x0202020202020202,
            0x0101010101010101,
            0,
        );
        let idx = _mm256_add_epi8(pos, _mm256_set1_epi8((g * 4) as i8));
        _mm512_cvtepi8_epi16(_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(s), idx))
    }

    #[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
    fn accumulate_uniform<const M: usize>(
        totals: &mut [__m512i; M],
        rows: [&ActivationQ8K; M],
        g: usize,
        codes: __m512i,
        scales: __m512i,
    ) {
        for r in 0..M {
            let x = &rows[r].bytes.as_chunks::<64>().0[g];
            // SAFETY: x spans 64 bytes. The largest adjacent sum,
            // 2*63*127, fits a signed word without saturation.
            let input = unsafe { _mm512_loadu_si512(x.as_ptr().cast()) };
            totals[r] = _mm512_dpwssd_epi32(totals[r], _mm512_maddubs_epi16(codes, input), scales);
        }
    }

    // Each of four 16-byte groups has its own pre-scaled factor.
    #[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
    fn accumulate<const M: usize, const N: usize>(
        totals: &mut [__m512i; M],
        rows: [&ActivationQ8K<N>; M],
        g: usize,
        codes: __m512i,
        scales: [__m256i; M],
    ) {
        let off = _mm512_set1_epi16((g * 4) as i16);
        let index = _mm512_add_epi16(
            off,
            _mm512_set_epi64(
                0x0003000300030003,
                0x0003000300030003,
                0x0002000200020002,
                0x0002000200020002,
                0x0001000100010001,
                0x0001000100010001,
                0,
                0,
            ),
        );
        for r in 0..M {
            let scales = _mm512_permutexvar_epi16(index, _mm512_castsi256_si512(scales[r]));
            let x = &rows[r].bytes.as_chunks::<64>().0[g];
            // SAFETY: x spans 64 bytes. The largest adjacent sum,
            // 2*63*127, fits a signed word without saturation.
            let input = unsafe { _mm512_loadu_si512(x.as_ptr().cast()) };
            totals[r] = _mm512_dpwssd_epi32(totals[r], _mm512_maddubs_epi16(codes, input), scales);
        }
    }

    #[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
    fn fold(value: __m512i) -> __m256i {
        _mm256_add_epi32(
            _mm512_castsi512_si256(value),
            _mm512_extracti64x4_epi64::<1>(value),
        )
    }

    #[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
    fn local_affine_wide<const M: usize, const N: usize>(
        a: [&ActivationQ8K<N>; M],
        scales: &[u8; 12],
        low: &[u8; 128],
        high: Option<&[u8; 32]>,
    ) -> [(i32, i32); M] {
        let (s, m) = affine_scales(scales);
        let mut total = [_mm512_setzero_si512(); M];
        let factors = a.map(|row| local_scales(row, _mm256_cvtepi8_epi16(s)));
        let high = high.map(|bits| _mm512_broadcast_i64x4(load(bits)));
        for g in 0..4 {
            let packed = _mm512_broadcast_i64x4(load(&low.as_chunks::<32>().0[g]));
            let halves = _mm512_mask_srli_epi16::<4>(packed, 0xffff0000, packed);
            let mut codes = _mm512_and_si512(halves, _mm512_set1_epi8(15));
            if let Some(bits) = high {
                let flag = _mm512_mask_blend_epi8(
                    0xffffffff00000000,
                    _mm512_set1_epi8(1 << (2 * g)),
                    _mm512_set1_epi8((2u8 << (2 * g)) as i8),
                );
                let mask = _mm512_test_epi8_mask(bits, flag);
                codes = _mm512_mask_add_epi8(codes, mask, codes, _mm512_set1_epi8(16));
            }
            accumulate(&mut total, a, g, codes, factors);
        }
        let dots = sums::<M>(std::array::from_fn(|r| fold(total[r])));
        let mins = sums::<M>(std::array::from_fn(|r| correction(&a[r].sums, m)));
        std::array::from_fn(|r| (dots[r], mins[r]))
    }

    #[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
    pub(super) fn q6_wide_tile<const M: usize>(x: &[ActivationQ8K], w: &[Q6KBlock]) -> [f32; M] {
        let mut result = [0.; M];
        for (k, b) in w.iter().enumerate() {
            let rows: [_; M] = std::array::from_fn(|r| &x[r * w.len() + k]);
            let mut acc = [_mm512_setzero_si512(); M];
            // SAFETY: there are sixteen signed group scales.
            let s = unsafe { _mm_loadu_si128(b.scales.as_ptr().cast()) };
            for half in 0..2 {
                let bytes = &b.low_bits.as_chunks::<64>().0[half];
                // SAFETY: this half contains 64 bytes of packed low nibbles.
                let packed = unsafe { _mm512_loadu_si512(bytes.as_ptr().cast()) };
                let bits = _mm512_broadcast_i64x4(load(&b.high_bits.as_chunks::<32>().0[half]));
                for part in 0..2 {
                    let low = if part == 0 {
                        packed
                    } else {
                        _mm512_srli_epi16::<4>(packed)
                    };
                    let shifts = _mm512_mask_blend_epi16(
                        0xffff0000,
                        _mm512_set1_epi16(4 * part),
                        _mm512_set1_epi16(4 * part + 2),
                    );
                    let high = _mm512_srlv_epi16(bits, shifts);
                    let codes = _mm512_or_si512(
                        _mm512_and_si512(low, _mm512_set1_epi8(15)),
                        _mm512_and_si512(_mm512_slli_epi16::<4>(high), _mm512_set1_epi8(48)),
                    );
                    let g = half * 2 + part as usize;
                    accumulate_uniform(&mut acc, rows, g, codes, expand_scales(s, g));
                }
            }
            let scales = _mm256_cvtepi8_epi16(s);
            // Subtract the signed 32-code bias on group sums before
            // converting to F32. At most 256*63*127*128 fits in i32.
            let dots = sums::<M>(std::array::from_fn(|r| {
                let bias = _mm256_slli_epi32::<5>(correction(&rows[r].sums, scales));
                _mm256_sub_epi32(fold(acc[r]), bias)
            }));
            for r in 0..M {
                result[r] += (rows[r].scale * b.scale) * dots[r] as f32;
            }
        }
        result
    }
    macro_rules! product {
        ($name:ident, $tile:ident, $block:ty, $isa:literal,$input:ty) => {
            #[target_feature(enable = $isa)]
            pub(super) fn $name(x: &[$input], w: &[$block]) -> f32 {
                $tile::<1>(x, w)[0]
            }
        };
    }
    product!(q4, q4_tile, Q4KBlock, "avx2", ActivationQ8K);
    product!(local_q4, local_q4_tile, Q4KBlock, "avx2", AffineQ8K);
    product!(
        q4_wide,
        q4_wide_tile,
        Q4KBlock,
        "avx2,avx512f,avx512bw,avx512vnni",
        ActivationQ8K
    );
    product!(
        local_q4_wide,
        local_q4_wide_tile,
        Q4KBlock,
        "avx2,avx512f,avx512bw,avx512vnni",
        AffineQ8K
    );
    product!(q5, q5_tile, Q5KBlock, "avx2", ActivationQ8K);
    product!(local_q5, local_q5_tile, Q5KBlock, "avx2", AffineQ8K);
    product!(
        q5_wide,
        q5_wide_tile,
        Q5KBlock,
        "avx2,avx512f,avx512bw,avx512vnni",
        ActivationQ8K
    );
    product!(
        local_q5_wide,
        local_q5_wide_tile,
        Q5KBlock,
        "avx2,avx512f,avx512bw,avx512vnni",
        AffineQ8K
    );
    product!(q6, q6_tile, Q6KBlock, "avx2", ActivationQ8K);
    product!(
        q6_wide,
        q6_wide_tile,
        Q6KBlock,
        "avx2,avx512f,avx512bw,avx512vnni",
        ActivationQ8K
    );

    macro_rules! affine_tile {
        ($tile:ident, $block:ty, $b:ident, $high:expr, $kernel:ident, $isa:literal,$input:ty) => {
            #[target_feature(enable = $isa)]
            pub(super) fn $tile<const M: usize>(x: &[$input], w: &[$block]) -> [f32; M] {
                let mut result = [0.; M];
                for (k, $b) in w.iter().enumerate() {
                    // Decode the low/high bit planes and group scales once per output block.
                    let rows: [_; M] = std::array::from_fn(|r| &x[r * w.len() + k]);
                    let values = $kernel(rows, &$b.scales, &$b.values, $high);
                    for r in 0..M {
                        let (weighted, mins) = values[r];
                        result[r] += rows[r].scale
                            * ($b.scale * weighted as f32 - $b.min_scale * mins as f32);
                    }
                }
                result
            }
        };
    }
    affine_tile!(
        q4_tile,
        Q4KBlock,
        b,
        None,
        local_affine,
        "avx2",
        ActivationQ8K
    );
    affine_tile!(
        local_q4_tile,
        Q4KBlock,
        b,
        None,
        local_affine,
        "avx2",
        AffineQ8K
    );
    affine_tile!(
        q4_wide_tile,
        Q4KBlock,
        b,
        None,
        local_affine_wide,
        "avx2,avx512f,avx512bw,avx512vnni",
        ActivationQ8K
    );
    affine_tile!(
        local_q4_wide_tile,
        Q4KBlock,
        b,
        None,
        local_affine_wide,
        "avx2,avx512f,avx512bw,avx512vnni",
        AffineQ8K
    );
    affine_tile!(
        q5_tile,
        Q5KBlock,
        b,
        Some(&b.high_bits),
        local_affine,
        "avx2",
        ActivationQ8K
    );
    affine_tile!(
        local_q5_tile,
        Q5KBlock,
        b,
        Some(&b.high_bits),
        local_affine,
        "avx2",
        AffineQ8K
    );
    affine_tile!(
        q5_wide_tile,
        Q5KBlock,
        b,
        Some(&b.high_bits),
        local_affine_wide,
        "avx2,avx512f,avx512bw,avx512vnni",
        ActivationQ8K
    );
    affine_tile!(
        local_q5_wide_tile,
        Q5KBlock,
        b,
        Some(&b.high_bits),
        local_affine_wide,
        "avx2,avx512f,avx512bw,avx512vnni",
        AffineQ8K
    );

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn q6_codes(b: &Q6KBlock, i: usize) -> __m256i {
        let low = load(&b.low_bits.as_chunks::<32>().0[i / 4 * 2 + i % 2]);
        let low = if i % 4 < 2 {
            low
        } else {
            _mm256_srli_epi16::<4>(low)
        };
        let high = load(&b.high_bits.as_chunks::<32>().0[i / 4]);
        let high = _mm256_srl_epi16(high, _mm_cvtsi32_si128((i % 4 * 2) as i32));
        _mm256_or_si256(
            _mm256_and_si256(low, _mm256_set1_epi8(15)),
            _mm256_and_si256(_mm256_slli_epi16::<4>(high), _mm256_set1_epi8(48)),
        )
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn q6_tile<const M: usize>(x: &[ActivationQ8K], w: &[Q6KBlock]) -> [f32; M] {
        let mut result = [0.; M];
        for (k, b) in w.iter().enumerate() {
            let rows: [_; M] = std::array::from_fn(|r| &x[r * w.len() + k]);
            let mut acc = [_mm256_setzero_si256(); M];
            // SAFETY: the block contains sixteen signed scale bytes.
            let bytes = unsafe { _mm_loadu_si128(b.scales.as_ptr().cast()) };
            let scales = _mm256_cvtepi8_epi16(bytes);
            for i in 0..8 {
                let code = q6_codes(b, i);
                // Duplicate the eight signed scales for this half. Each
                // lane then broadcasts its own 16-input group's i16 scale.
                let half = if i < 4 {
                    _mm256_permute4x64_epi64::<0x44>(scales)
                } else {
                    _mm256_permute4x64_epi64::<0xee>(scales)
                };
                let idx = _mm256_set_epi64x(
                    0x0302030203020302,
                    0x0302030203020302,
                    0x0100010001000100,
                    0x0100010001000100,
                );
                let scale = _mm256_shuffle_epi8(
                    half,
                    _mm256_add_epi8(idx, _mm256_set1_epi8((4 * (i % 4)) as i8)),
                );
                for r in 0..M {
                    let chunk = &rows[r].bytes.as_chunks::<32>().0[i];
                    let pairs = _mm256_maddubs_epi16(code, load_signed(chunk));
                    acc[r] = _mm256_add_epi32(acc[r], _mm256_madd_epi16(pairs, scale));
                }
            }
            // Subtract the signed 32-code bias on group sums before
            // converting to F32. At most 256*63*127*128 fits in i32.
            let dots = sums::<M>(std::array::from_fn(|r| {
                let bias = _mm256_slli_epi32::<5>(correction(&rows[r].sums, scales));
                _mm256_sub_epi32(acc[r], bias)
            }));
            for r in 0..M {
                result[r] += (rows[r].scale * b.scale) * dots[r] as f32;
            }
        }
        result
    }
}

#[cfg(test)]
mod activation_tests {
    use super::*;
    use crate::SimdIsa;

    #[test]
    fn q6_panel_corrects_wrapping_words_before_signed_scaling() {
        let Some(avx2) = IntegerDot::for_isa(SimdIsa::Avx2) else {
            return;
        };
        for dot in [avx2, IntegerDot::for_isa(SimdIsa::Avx512).unwrap()] {
            for sign in [-127i8, 127] {
                let x = vec![ActivationQ8K::<0>::pack([sign; 256], 1.); 26];
                assert!(KRows32::pack_rows(dot, &x, 0).is_none());
                assert!(KRows32::pack_rows(dot, &x, 2).is_none());
                let panel = KRows32::pack_rows(dot, &x, 1).unwrap();
                for (bits, weight) in [(0, -32), (255, 31)] {
                    for scale in [i8::MIN, i8::MAX] {
                        let b = Q6KBlock {
                            scale: 1.,
                            scales: [scale; 16],
                            low_bits: [bits; 128],
                            high_bits: [bits; 64],
                        };
                        let y = panel.q6(&[b]);
                        let expected = (256 * i32::from(sign) * weight * i32::from(scale)) as f32;
                        assert_eq!(y[..26], [expected; 26]);
                        assert_eq!(y[26..], [0.; 6]);
                    }
                }
            }
        }
    }

    #[test]
    fn uniform_vnni_panels_keep_the_q4_and_q5_minimum_correction() {
        let Some(dot) = IntegerDot::for_isa(SimdIsa::Avx512) else {
            return;
        };
        if dot.k_isa() != SimdIsa::Avx512 {
            return;
        }
        let rows: Vec<_> = (0..32)
            .map(|i| {
                let code = [-127, -1, 0, 1, 127][i % 5];
                ActivationQ8K::<0>::pack([code; 256], 1.)
            })
            .collect();
        let panel = KRows32::pack(dot, &rows).unwrap();
        // All minima are 63. A zero code isolates the offset term,
        // including the largest possible signed correction.
        let q4 = Q4KBlock {
            scale: 1.,
            min_scale: 1.,
            scales: [255; 12],
            values: [0; 128],
        };
        let q5 = Q5KBlock {
            scale: 1.,
            min_scale: 1.,
            scales: [255; 12],
            values: [0; 128],
            high_bits: [0; 32],
        };
        let expected = std::array::from_fn(|i| -63. * 256. * f32::from(rows[i].bytes[0]));
        assert_eq!(panel.q4(&[q4]), expected);
        assert_eq!(panel.q5(&[q5]), expected);
    }

    #[test]
    fn avx2_uniform_panel_rejects_vnni_only_products() {
        let Some(dot) = IntegerDot::avx2() else {
            return;
        };
        let x = vec![ActivationQ8K::<0>::pack([1; 256], 1.); 32];
        assert!(KRows32::pack(dot, &x).is_none());
        let panel = KRows32::pack_rows(dot, &x, 1).unwrap();
        let q4 = Q4KBlock {
            scale: 1.,
            min_scale: 0.,
            scales: [0; 12],
            values: [0; 128],
        };
        let q5 = Q5KBlock {
            scale: 1.,
            min_scale: 0.,
            scales: [0; 12],
            values: [0; 128],
            high_bits: [0; 32],
        };
        assert!(std::panic::catch_unwind(|| panel.q4(&[q4])).is_err());
        assert!(std::panic::catch_unwind(|| panel.q5(&[q5])).is_err());
    }

    #[test]
    fn k_dot_respects_isa_ceiling_and_matches_scalar_integer_groups() {
        assert!(IntegerDot::for_isa(SimdIsa::Neon).is_none());
        let Some(avx2) = IntegerDot::for_isa(SimdIsa::Avx2) else {
            return;
        };
        let best = IntegerDot::for_isa(SimdIsa::Avx512).unwrap();
        assert_eq!(avx2.k_isa(), SimdIsa::Avx2);
        #[cfg(target_arch = "x86_64")]
        assert_eq!(
            best.k_isa() == SimdIsa::Avx512,
            std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vnni")
        );
        let mut seed = 913u32;
        for case in 0..100 {
            let mut byte = || {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                match case {
                    0 => 0,
                    1 | 2 => 255,
                    _ => (seed >> 24) as u8,
                }
            };
            let q4 = Q4KBlock {
                scale: 0.00071,
                min_scale: 0.013,
                scales: std::array::from_fn(|_| byte()),
                values: std::array::from_fn(|_| byte()),
            };
            let q5 = Q5KBlock {
                scale: q4.scale,
                min_scale: q4.min_scale,
                scales: q4.scales,
                values: q4.values,
                high_bits: std::array::from_fn(|_| byte()),
            };
            let q6 = Q6KBlock {
                scale: -0.00019,
                scales: std::array::from_fn(|_| match case {
                    0 | 1 => -128,
                    2 => 127,
                    _ => byte() as i8,
                }),
                low_bits: q4.values,
                high_bits: std::array::from_fn(|_| byte()),
            };
            let x: [_; 4] = std::array::from_fn(|r| {
                let mut x = AffineQ8K::pack(
                    std::array::from_fn(|_| match r {
                        0 => 127,
                        1 => -127,
                        2 => 0,
                        _ => (byte() as i8).max(-127),
                    }),
                    0.039,
                );
                for i in 0..16 {
                    let f = match case {
                        0 => 1,
                        1 => 16,
                        2 => {
                            if i % 2 == 0 {
                                16
                            } else {
                                15
                            }
                        }
                        _ if case % 2 == 0 && i % 2 == 1 => x.factors[i - 1],
                        _ => i16::from(byte() % 16) + 1,
                    };
                    x.factors[i] = f;
                    x.sums[i] *= f;
                }
                x
            });
            let uniform = x
                .each_ref()
                .map(|a| ActivationQ8K::<0>::pack(a.bytes, a.scale));
            let reference = |row: &AffineQ8K| {
                let (mut w4, mut w5, mut w6, mut min) = (0i32, 0i32, 0i32, 0i32);
                for (j, &input) in row.bytes.iter().enumerate() {
                    let a = i32::from(input) * i32::from(row.factors[j / 16]);
                    let g = j / 32;
                    let s = &q4.scales;
                    let (scale, m) = if g < 4 {
                        (s[g] & 63, s[g + 4] & 63)
                    } else {
                        (
                            (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4),
                            (s[g + 4] >> 4) | ((s[g] >> 6) << 4),
                        )
                    };
                    let low = (q4.values[j / 64 * 32 + j % 32] >> (4 * (g % 2))) & 15;
                    let high = (q5.high_bits[j % 32] >> g) & 1;
                    w4 += a * i32::from(scale) * i32::from(low);
                    w5 += a * i32::from(scale) * i32::from(low + 16 * high);
                    min += a * i32::from(m);
                    let lo = (q6.low_bits[j / 128 * 64 + j % 64] >> (4 * (j / 64 % 2))) & 15;
                    let hi = (q6.high_bits[j / 128 * 32 + j % 32] >> (2 * (g % 4))) & 3;
                    w6 += i32::from(input)
                        * i32::from(q6.scales[j / 16])
                        * (i32::from(lo + 16 * hi) - 32);
                }
                [
                    row.scale * (q4.scale * w4 as f32 - q4.min_scale * min as f32),
                    row.scale * (q5.scale * w5 as f32 - q5.min_scale * min as f32),
                    (row.scale * q6.scale) * w6 as f32,
                ]
                .map(|v| (0.0 + v).to_bits())
            };
            let expected = x.each_ref().map(reference);
            let plain = uniform
                .each_ref()
                .map(|row| reference(&AffineQ8K::pack(row.bytes, row.scale)));
            for dot in [avx2, best] {
                macro_rules! check {
                    ($one:ident, $four:ident, $w:ident, $i:literal, $input:ident,$reference:ident) => {{
                        let expected = &$reference;
                        let x = &$input;
                        let w = std::slice::from_ref(&$w);
                        let tile = dot.$four(x, w);
                        if dot.k_isa() == SimdIsa::Avx512 || !x[0].factors.is_empty() || $i == 2 {
                            let rows: Vec<_> = x.iter().cycle().take(32).cloned().collect();
                            let packed = KRows32::pack_rows(dot, &rows, 1).unwrap();
                            for (r, v) in packed.$one(w).iter().enumerate() {
                                assert_eq!(v.to_bits(), expected[r % 4][$i]);
                            }
                        }
                        for r in 0..4 {
                            assert_eq!(tile[r].to_bits(), expected[r][$i]);
                            assert_eq!(dot.$one(&x[r..=r], w).to_bits(), expected[r][$i]);
                        }
                        // Cross a row boundary with distinct neighboring
                        // blocks, signed scales and cancellation. The integer
                        // reduction may change, the F32 block order may not.
                        let mut blocks=vec![w[0].clone();5];
                        for (b,factor) in blocks.iter_mut().zip([1.,-0.5,2.,-2.,0.125]) {
                            b.scale*=factor;
                        }
                        let input:Vec<_>=(0..4).flat_map(|r|(0..5).map(move |k|(r+k)%4))
                            .map(|i|x[i].clone()).collect();
                        let tile=dot.$four(&input,&blocks);
                        for (r,row) in input.chunks_exact(blocks.len()).enumerate() {
                            let mut total=0f32;
                            for (a,b) in row.iter().zip(&blocks) {
                                total+=dot.$one(std::slice::from_ref(a),std::slice::from_ref(b));
                            }
                            assert_eq!(tile[r].to_bits(),total.to_bits());
                            assert_eq!(dot.$one(row,&blocks).to_bits(),total.to_bits());
                        }
                    }};
                }
                check!(q4, q4_four, q4, 0, uniform, plain);
                check!(local_q4, local_q4_four, q4, 0, x, expected);
                check!(q5, q5_four, q5, 1, uniform, plain);
                check!(local_q5, local_q5_four, q5, 1, x, expected);
                check!(q6, q6_four, q6, 2, uniform, plain);
            }
        }
    }

    fn reconstruction_error(row: &[f32; 256], block: &AffineQ8K) -> f64 {
        row.iter()
            .enumerate()
            .map(|(i, &x)| {
                let value = f64::from(block.scale)
                    * f64::from(block.bytes[i])
                    * f64::from(block.factors[i / 16]);
                (f64::from(x) - value).powi(2)
            })
            .sum()
    }

    #[test]
    fn q4_grid_selection_needs_both_improvements_and_keeps_ties() {
        let grid = |value, loss, offsets| super::GridFit {
            bytes: [value; 256],
            scale: f32::from(value),
            loss,
            offsets,
        };
        // The incumbent has per-element loss 4 and total cost 5.
        for (loss, offsets, expected) in [
            (3., 63., 2),
            (3., 64., 1),
            (3., 65., 1),
            (4., 0., 1),
            (5., 0., 1),
            (f32::INFINITY, 0., 1),
            (1., f32::NAN, 1),
        ] {
            let block = grid(1, 4., 32.).choose(grid(2, loss, offsets), [16; 16]);
            assert_eq!(block.scale, f32::from(expected));
            assert_eq!(block.bytes, [expected; 256]);
            assert_eq!(block.sums, [256 * i16::from(expected); 16]);
        }
    }

    #[test]
    fn q4_grid_selection_reduces_error_and_matches_the_fitted_scale() {
        let mut seed = 0x2308_u32;
        let rows: Vec<[f32; 256]> = (0..128)
            .map(|r| {
                std::array::from_fn(|i| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed as i32 as f32) * (1 + (i / 16 + r) % 16) as f32 * 1e-9
                })
            })
            .collect();
        let portable = AffineQ8K::quantize_halves(SimdIsa::Neon, &rows).unwrap();
        let mut before = 0.;
        let mut after = 0.;
        for (row, block) in rows.iter().zip(&portable) {
            let peak = row.iter().map(|v| v.abs()).fold(0f32, f32::max);
            let base = peak / 127. / 16.;
            let mut xy = 0.;
            let mut yy = 0.;
            for (i, &v) in row.iter().enumerate() {
                let factor = f32::from(block.factors[i / 16]);
                let step = base * factor;
                let code = (v / step).round().clamp(-127., 127.);
                before += (f64::from(v) - f64::from(code) * f64::from(step)).powi(2);
                let q = f64::from(block.bytes[i]) * f64::from(factor);
                xy += f64::from(v) * q;
                yy += q * q;
            }
            let expected = (xy / yy) as f32;
            assert!(expected.to_bits().abs_diff(block.scale.to_bits()) <= 1);
            after += reconstruction_error(row, block);
            for (g, codes) in block.bytes.as_chunks::<16>().0.iter().enumerate() {
                let sum = codes.iter().map(|&v| i16::from(v)).sum::<i16>();
                assert_eq!(block.sums[g], sum * block.factors[g]);
            }
        }
        assert!(after < before);
        for isa in [SimdIsa::Avx2, SimdIsa::Avx512] {
            let blocks = AffineQ8K::quantize_halves(isa, &rows).unwrap();
            for (actual, expected) in blocks.iter().zip(&portable) {
                assert_eq!(actual.scale.to_bits(), expected.scale.to_bits());
                assert_eq!(actual.bytes, expected.bytes);
                assert_eq!(actual.factors, expected.factors);
                assert_eq!(actual.sums, expected.sums);
            }
        }
    }

    #[test]
    fn half_grids_use_independent_factors_and_signed_corrections() {
        // Exact binary steps expose swapped halves and ties of either sign.
        let input: [f32; 256] = std::array::from_fn(|i| {
            let factor = (1 + i / 16) as f32;
            factor
                * match i % 16 {
                    0 => 127.,
                    1 => -127.,
                    2 => -0.,
                    3 => 0.5,
                    4 => -0.5,
                    5 => -1.5,
                    _ => 3.5,
                }
        });
        // The first grid is optimal when the last four large codes
        // are exact integers, so both signs of the half ties round out.
        let mut ties = input;
        for (i, group) in ties.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            group[12..].copy_from_slice(&[63., -63., 100., -100.].map(|v| v * (i + 1) as f32));
        }
        let samples = [
            input,
            [0.; 256],
            [f32::MAX; 256],
            [f32::MIN_POSITIVE; 256],
            [2032.; 256],
            [-2032.; 256],
            ties,
        ];
        let portable = AffineQ8K::quantize_halves(SimdIsa::Neon, &samples).unwrap();
        for isa in [SimdIsa::Neon, SimdIsa::Avx2, SimdIsa::Avx512] {
            let blocks = AffineQ8K::quantize_halves(isa, &samples).unwrap();
            let x = &blocks[0];
            // The one-spare-code grid wins for the first sample.
            // With factors held fixed, each group contributes
            // dot(x,q) = 2*127*126 + 1.5 + 10*3.5*3 and
            // dot(q,q) = 2*126^2 + 1 + 10*3^2, times factor squared.
            assert_eq!(x.scale, 32110.5 / 31843.);
            let full = &blocks[6];
            assert_eq!(full.scale, 1. - 14. / 60298.);
            for (i, codes) in x.bytes.as_chunks::<16>().0.iter().enumerate() {
                let factor = i as i16 + 1;
                assert_eq!(x.factors[i], factor);
                assert_eq!(
                    codes,
                    &[126, -126, 0, 0, 0, -1, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3]
                );
                assert_eq!(x.sums[i], 29 * factor);
                assert_eq!(full.factors[i], factor);
                assert_eq!(
                    full.bytes.as_chunks::<16>().0[i],
                    [127, -127, 0, 1, -1, -2, 4, 4, 4, 4, 4, 4, 63, -63, 100, -100]
                );
                assert_eq!(full.sums[i], 22 * factor);
            }
            assert_eq!(blocks[4].sums, [32512; 16]);
            assert_eq!(blocks[5].sums, [-32512; 16]);
            for (actual, expected) in blocks.iter().zip(&portable) {
                assert_eq!(actual.bytes, expected.bytes);
                assert_eq!(actual.scale.to_bits(), expected.scale.to_bits());
                assert_eq!(actual.factors, expected.factors);
                assert_eq!(actual.sums, expected.sums);
            }
            for bad in [
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::from_bits(1),
            ] {
                let mut tail = [0.; 256];
                tail[255] = bad;
                assert!(AffineQ8K::quantize_halves(isa, &[input, tail]).is_none());
            }
        }
    }

    #[test]
    fn q4_fine_steps_fit_nonbinary_groups_and_preserve_signed_limits() {
        let x: [f32; 256] = std::array::from_fn(|i| {
            let factor = [1, 3, 5, 6, 9, 11, 15, 16][i / 32] as f32;
            if i % 32 < 16 {
                127. * factor
            } else {
                -127. * factor
            }
        });
        let mut samples = vec![x, [0.; 256], [f32::MAX; 256], [f32::MIN_POSITIVE; 256]];
        let mut seed = 571u32;
        for _ in 0..200 {
            samples.push(std::array::from_fn(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed as i32 as f32 * (1 + i / 32) as f32
            }));
        }
        let expected = AffineQ8K::quantize_q4(SimdIsa::Neon, &samples).unwrap();
        assert_eq!(expected[0].scale, 1.);
        assert_eq!(
            expected[0].factors,
            [1, 1, 3, 3, 5, 5, 6, 6, 9, 9, 11, 11, 15, 15, 16, 16]
        );
        assert_eq!(&expected[0].sums[14..], &[32512, -32512]);
        assert_eq!(reconstruction_error(&x, &expected[0]), 0.);
        for isa in [SimdIsa::Avx2, SimdIsa::Avx512] {
            for bad in [f32::NAN, f32::INFINITY, f32::from_bits(1)] {
                assert!(AffineQ8K::quantize_q4(isa, &[x, [bad; 256]]).is_none());
            }
            let actual = AffineQ8K::quantize_q4(isa, &samples).unwrap();
            let coarse = AffineQ8K::quantize_grouped(isa, &samples).unwrap();
            let mut errors = [0.; 2];
            for (i, (a, b)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(a.bytes, b.bytes);
                assert_eq!(a.scale.to_bits(), b.scale.to_bits());
                assert_eq!(a.factors, b.factors);
                assert_eq!(a.sums, b.sums);
                if i >= 4 {
                    errors[0] += reconstruction_error(&samples[i], &coarse[i]);
                    errors[1] += reconstruction_error(&samples[i], a);
                }
            }
            assert!(errors[1] < errors[0]);
        }
    }

    fn group_sum_error(row: &[f32; 256], block: &AffineQ8K) -> f64 {
        row.as_chunks::<32>()
            .0
            .iter()
            .enumerate()
            .map(|(g, values)| {
                let original = values.iter().map(|&v| f64::from(v)).sum::<f64>();
                let code = i32::from(block.sums[2 * g]) + i32::from(block.sums[2 * g + 1]);
                (original - f64::from(code) * f64::from(block.scale)).powi(2)
            })
            .sum()
    }

    #[test]
    fn fitted_affine_grids_preserve_corrections_and_choose_lower_error() {
        let mut seed = 671u32;
        let mut rows = vec![
            [0.; 256],
            [f32::MIN_POSITIVE; 256],
            [f32::MAX; 256],
            std::array::from_fn(|i| if i % 32 < 16 { 127. } else { -127. }),
        ];
        for _ in 0..256 {
            rows.push(std::array::from_fn(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32 as f32) * (i / 32 + 1) as f32 / 2147483648.
            }));
        }
        let fixed = AffineQ8K::quantize_q4(SimdIsa::Neon, &rows).unwrap();
        let expected = AffineQ8K::quantize_affine(SimdIsa::Neon, &rows).unwrap();
        assert_eq!(&expected[3].sums[..2], &[32512, -32512]);
        for isa in [SimdIsa::Neon, SimdIsa::Avx2, SimdIsa::Avx512] {
            assert!(AffineQ8K::quantize_affine(isa, &[]).unwrap().is_empty());
            for bad in [f32::INFINITY, f32::NAN, f32::from_bits(1)] {
                assert!(AffineQ8K::quantize_affine(isa, &[rows[0], [bad; 256]]).is_none());
            }
            let mut changed = 0;
            let actual = AffineQ8K::quantize_affine(isa, &rows).unwrap();
            assert_eq!(actual.len(), rows.len());
            for (i, a) in actual.iter().enumerate() {
                let b = &expected[i];
                assert_eq!(a.bytes, b.bytes);
                assert_eq!(a.scale.to_bits(), b.scale.to_bits());
                assert_eq!(a.factors, fixed[i].factors);
                for (g, bytes) in a.bytes.as_chunks::<16>().0.iter().enumerate() {
                    let total = bytes.iter().map(|&v| i32::from(v)).sum::<i32>();
                    assert_eq!(i32::from(a.sums[g]), total * i32::from(a.factors[g]));
                }
                if a.scale != fixed[i].scale {
                    assert!(i >= 4);
                    changed += 1;
                    assert!(group_sum_error(&rows[i], a) < group_sum_error(&rows[i], &fixed[i]));
                    assert!(
                        reconstruction_error(&rows[i], a)
                            < reconstruction_error(&rows[i], &fixed[i])
                    );
                } else {
                    assert_eq!(a.bytes, fixed[i].bytes);
                }
            }
            assert!(changed > 0 && changed < rows.len() - 4);
        }
    }

    #[test]
    fn grouped_steps_preserve_ties_extremes_and_smaller_group_precision() {
        let row = std::array::from_fn(|j| {
            let step = [1., 2., 4., 8.][j / 32 % 4];
            [
                127.,
                -127.,
                0.5,
                -0.5,
                0.5f32.next_down(),
                -0.5f32.next_down(),
                0.,
                -0.,
            ][j % 8]
                * step
        });
        let mut seed = 23455u32;
        let mut samples = vec![row, [0.; 256], [f32::MAX; 256], [f32::MIN_POSITIVE; 256]];
        for _ in 0..200 {
            samples.push(std::array::from_fn(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32 as f32) / (1 << (i / 32)) as f32
            }));
        }
        let old = ActivationQ8K::quantize_blocks(SimdIsa::Avx2, &samples).unwrap();
        let scalar = AffineQ8K::quantize_grouped(SimdIsa::Neon, &samples).unwrap();
        assert_eq!(scalar[0].scale, 1.);
        assert_eq!(&scalar[0].bytes[..8], &[127, -127, 1, -1, 0, 0, 0, 0]);
        assert_eq!(&scalar[0].factors[..8], &[1, 1, 2, 2, 4, 4, 8, 8]);
        for isa in [SimdIsa::Avx2, SimdIsa::Avx512] {
            for bad in [
                f32::INFINITY,
                f32::NAN,
                f32::NEG_INFINITY,
                f32::from_bits(1),
            ] {
                let mut x = [0.; 256];
                x[255] = bad;
                assert!(AffineQ8K::quantize_grouped(isa, &[row, x]).is_none());
            }
            let blocks = AffineQ8K::quantize_grouped(isa, &samples).unwrap();
            let mut errors = [0.; 2];
            for (i, block) in blocks.iter().enumerate() {
                assert_eq!(block.bytes, scalar[i].bytes);
                assert_eq!(block.factors, scalar[i].factors);
                assert_eq!(block.scale.to_bits(), scalar[i].scale.to_bits());
                for (g, bytes) in block.bytes.as_chunks::<16>().0.iter().enumerate() {
                    assert_eq!(
                        block.sums[g],
                        bytes.iter().map(|&v| i16::from(v)).sum::<i16>() * block.factors[g]
                    );
                }
                let a =
                    reconstruction_error(&samples[i], &AffineQ8K::pack(old[i].bytes, old[i].scale));
                let b = reconstruction_error(&samples[i], block);
                assert!(b <= a);
                if i >= 4 {
                    errors[0] += a;
                    errors[1] += b;
                }
            }
            assert!(errors[1] < errors[0] * 0.3);
        }
    }

    #[test]
    fn batched_activation_corrections_match_per_block_quantization() {
        let mut seed = 4621u32;
        let input: Vec<[f32; 256]> = (0..133)
            .map(|i| {
                std::array::from_fn(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    if i % 19 == 0 {
                        0.
                    } else {
                        seed as i32 as f32 * 1e-8
                    }
                })
            })
            .collect();
        for isa in [SimdIsa::Avx2, SimdIsa::Avx512] {
            let wide = ActivationQ8K::quantize_blocks(isa, &input).unwrap();
            assert_eq!(wide.len(), input.len());
            for (block, row) in wide.iter().zip(&input) {
                let expected = ActivationQ8K::quantize(row).unwrap();
                assert_eq!(block.bytes, expected.bytes);
                assert_eq!(block.sums, expected.sums);
                assert_eq!(block.scale.to_bits(), expected.scale.to_bits());
            }
            let rows = input.as_flattened().as_chunks::<32>().0;
            let short = ActivationQ8::quantize_blocks(isa, rows).unwrap();
            assert_eq!(short.len(), rows.len());
            for (block, row) in short.iter().zip(rows) {
                let expected = ActivationQ8::quantize(row).unwrap();
                assert_eq!(block.bytes, expected.bytes);
                assert_eq!(block.correction, expected.correction);
                assert_eq!(block.scale.to_bits(), expected.scale.to_bits());
            }
        }
    }

    #[test]
    #[ignore = "single-core paired projection input quantization probe"]
    fn activation_quantize_probe() {
        fn measure<const N: usize, A>(
            single: fn(&[f32; N]) -> Option<A>,
            batch: impl Fn(SimdIsa, &[[f32; N]]) -> Option<Vec<A>>,
        ) {
            for floats in [1024, 26 * 1024, 128 * 1024, 128 * 3072] {
                let rows: Vec<[f32; N]> = (0..floats / N)
                    .map(|r| std::array::from_fn(|i| ((r * 59 + i * 7) % 193) as f32 / 11. - 7.))
                    .collect();
                let mut times = [[0.; 15]; 2];
                let repeat = (262144 / floats).max(1);
                for pair in 0..=15 {
                    for i in [pair % 2, 1 - pair % 2] {
                        let start = std::time::Instant::now();
                        for _ in 0..repeat {
                            let x = std::hint::black_box(&rows);
                            let output = if i == 0 {
                                x.iter().map(single).collect::<Option<Vec<_>>>()
                            } else {
                                batch(SimdIsa::Avx512, x)
                            };
                            std::hint::black_box(output.unwrap());
                        }
                        if pair > 0 {
                            times[i][pair - 1] =
                                start.elapsed().as_secs_f64() * 1e6 / repeat as f64;
                        }
                    }
                }
                let mut ratios: [f64; 15] = std::array::from_fn(|i| times[1][i] / times[0][i]);
                ratios.sort_by(f64::total_cmp);
                for t in &mut times {
                    t.sort_by(f64::total_cmp);
                }
                eprintln!(
                    "activation block={N} floats={floats} single={:.2} batch={:.2} us paired={:.3}",
                    times[0][7], times[1][7], ratios[7]
                );
            }
        }
        measure(ActivationQ8::quantize, ActivationQ8::quantize_blocks);
        measure(ActivationQ8K::quantize, ActivationQ8K::quantize_blocks);
    }
}
