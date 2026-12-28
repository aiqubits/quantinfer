//! Symmetric dynamic activations for GGML projections. The 32- and
//! 256-value formats share rounding, but each has one scale per block.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub(crate) fn quantize<const N: usize>(row: &[f32; N]) -> Option<([i8; N], f32)> {
    const { assert!(N == 32 || N == 256) };
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is available. Both supported lengths consist of whole tiles.
        return unsafe { avx2(row) };
    }
    scalar(row)
}

fn scalar<const N: usize>(row: &[f32; N]) -> Option<([i8; N], f32)> {
    if !row.iter().all(|x| x.is_finite()) {
        return None;
    }
    let peak = row.iter().map(|x| x.abs()).fold(0., f32::max);
    let scale = peak / 127.;
    if peak != 0. && scale == 0. {
        return None;
    }
    let bytes = if peak == 0. {
        [0; N]
    } else {
        row.map(|x| (x / scale).round().clamp(-127., 127.) as i8)
    };
    Some((bytes, scale))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn avx2<const N: usize>(row: &[f32; N]) -> Option<([i8; N], f32)> {
    // IEEE-754 magnitudes sort as unsigned words. Either infinity or
    // a NaN will become the maximum and fail the single finite test.
    let mut maximum = _mm256_setzero_si256();
    for chunk in row.as_chunks::<8>().0 {
        // SAFETY: chunk holds exactly one vector, possibly unaligned.
        let v = unsafe { _mm256_loadu_si256(chunk.as_ptr().cast()) };
        maximum = _mm256_max_epu32(maximum, _mm256_and_si256(v, _mm256_set1_epi32(i32::MAX)));
    }
    let halves = _mm_max_epu32(
        _mm256_castsi256_si128(maximum),
        _mm256_extracti128_si256::<1>(maximum),
    );
    let pair = _mm_max_epu32(halves, _mm_shuffle_epi32::<0x4e>(halves));
    let word = _mm_max_epu32(pair, _mm_shuffle_epi32::<0xb1>(pair));
    let peak = f32::from_bits(_mm_cvtsi128_si32(word) as u32);
    if !peak.is_finite() {
        return None;
    }
    let scale = peak / 127.;

    let mut output = [0i8; N];
    if scale == 0. {
        return (peak == 0.).then_some((output, scale));
    }
    for (src, dst) in row
        .as_chunks::<32>()
        .0
        .iter()
        .zip(output.as_chunks_mut::<32>().0)
    {
        *dst = encode_avx2(src, scale);
    }
    Some((output, scale))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) fn signed_codes_avx2(v: __m256, step: __m256) -> __m256i {
    let abs = _mm256_andnot_ps(_mm256_set1_ps(-0.), v);
    let x = _mm256_div_ps(abs, step);
    // Truncate after adding the float directly below 0.5. With
    // round-to-nearest-even, 0.5 + this bias rounds to 1, whereas
    // the predecessor of 0.5 plus itself is the predecessor of 1.
    // At larger half-integers the bias shortfall is below half an
    // ulp of the integer result. A value below the tie cannot cross it.
    let half = _mm256_set1_ps(f32::from_bits(0.5f32.to_bits() - 1));
    let magnitude = _mm256_cvttps_epi32(_mm256_add_ps(x, half));
    _mm256_sign_epi32(
        _mm256_min_epi32(magnitude, _mm256_set1_epi32(127)),
        _mm256_castps_si256(v),
    )
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) fn pack_avx2([a, b, c, d]: [__m256i; 4]) -> [i8; 32] {
    // Packs are lane-local. Restore consecutive groups of four bytes.
    let packed = _mm256_packs_epi16(_mm256_packs_epi32(a, b), _mm256_packs_epi32(c, d));
    let bytes = _mm256_permutevar8x32_epi32(packed, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    // SAFETY: both types are exactly 32 bytes and every bit pattern is valid.
    unsafe { std::mem::transmute::<__m256i, [i8; 32]>(bytes) }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) fn encode_avx2(src: &[f32; 32], scale: f32) -> [i8; 32] {
    encode_halves_avx2(src, [scale; 2])
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) fn encode_halves_avx2(src: &[f32; 32], scales: [f32; 2]) -> [i8; 32] {
    pack_avx2(std::array::from_fn(|i| {
        // SAFETY: four complete, potentially unaligned eight-float ranges.
        let v = unsafe { _mm256_loadu_ps(src.as_ptr().add(i * 8)) };
        signed_codes_avx2(v, _mm256_set1_ps(scales[i / 2]))
    }))
}

/// Dispatch once per projection, retaining the caller's requested ISA ceiling.
/// Preallocate exactly one activation record per complete input block.
pub(crate) fn batch<const N: usize, A>(
    isa: crate::SimdIsa,
    rows: &[[f32; N]],
    pack: impl Fn([i8; N], f32) -> A,
) -> Option<Vec<A>> {
    const { assert!(N == 32 || N == 256) };
    #[cfg(target_arch = "x86_64")]
    if isa == crate::SimdIsa::Avx512 && std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: AVX-512F is available and both lengths consist of full vectors.
        return unsafe { wide_batch(rows, pack) };
    }
    #[cfg(target_arch = "x86_64")]
    if isa == crate::SimdIsa::Avx2 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the requested ISA is supported and N is a multiple of 32.
        return unsafe { narrow_batch(rows, pack) };
    }
    let _ = isa;
    let mut result = Vec::with_capacity(rows.len());
    for row in rows {
        let (bytes, scale) = quantize(row)?;
        result.push(pack(bytes, scale));
    }
    Some(result)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn narrow_batch<const N: usize, A>(
    rows: &[[f32; N]],
    pack: impl Fn([i8; N], f32) -> A,
) -> Option<Vec<A>> {
    let mut result = Vec::with_capacity(rows.len());
    for row in rows {
        let (bytes, scale) = avx2(row)?;
        result.push(pack(bytes, scale));
    }
    Some(result)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn wide_batch<const N: usize, A>(
    rows: &[[f32; N]],
    pack: impl Fn([i8; N], f32) -> A,
) -> Option<Vec<A>> {
    let mut result = Vec::with_capacity(rows.len());
    for row in rows {
        let mut peak = _mm512_setzero_si512();
        let chunks = row.as_chunks::<16>().0;
        for chunk in chunks {
            // SAFETY: a chunk contains exactly sixteen f32 values.
            let x = unsafe { _mm512_loadu_si512(chunk.as_ptr().cast()) };
            // Finite positive float bits are ordered like integers. Inf and
            // every NaN payload sort above them, even in the first lane.
            peak = _mm512_max_epi32(peak, _mm512_and_epi32(x, _mm512_set1_epi32(i32::MAX)));
        }
        let peak = f32::from_bits(_mm512_reduce_max_epi32(peak) as u32);
        if !peak.is_finite() {
            return None;
        }
        let scale = peak / 127.;
        if scale < f32::MIN_POSITIVE {
            // An underflowed scale can round the quotient above 127. Retain
            // the scalar clamp, zero-block handling and rejection semantics.
            let (bytes, scale) = scalar(row)?;
            result.push(pack(bytes, scale));
            continue;
        }
        let mut bytes = [0; N];
        for (chunk, out) in chunks.iter().zip(bytes.as_chunks_mut::<16>().0) {
            // SAFETY: complete, possibly unaligned vectors on both sides.
            let x = unsafe { _mm512_loadu_ps(chunk.as_ptr()) };
            let sign = _mm512_and_epi32(_mm512_castps_si512(x), _mm512_set1_epi32(i32::MIN));
            let bias = _mm512_castsi512_ps(_mm512_or_epi32(sign, _mm512_set1_epi32(0x3f00_0000)));
            let quotient = _mm512_div_ps(x, _mm512_set1_ps(scale));
            // Add a signed half with directed rounding, then truncate. This
            // matches round() at ties and cannot cross the next integer for
            // a value just below a tie, even for 0.5f32.next_down().
            let shifted =
                _mm512_add_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(quotient, bias);
            let codes = _mm512_cvtepi32_epi8(_mm512_cvttps_epi32(shifted));
            // SAFETY: narrowing produces exactly sixteen signed bytes.
            unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), codes) };
        }
        result.push(pack(bytes, scale));
    }
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn activation_bytes_preserve_rounding_order_and_validation() {
        fn check<const N: usize>(row: [f32; N]) {
            let expected = scalar(&row);
            for isa in [crate::SimdIsa::Avx2, crate::SimdIsa::Avx512] {
                let rows = [[0.; N], row, [1.; N]];
                let actual = batch(isa, &rows, |bytes, scale| (bytes, scale.to_bits()));
                let reference = rows
                    .iter()
                    .map(|x| scalar(x).map(|(q, s)| (q, s.to_bits())))
                    .collect::<Option<Vec<_>>>();
                assert_eq!(actual, reference, "{isa:?} block size {N}");
            }
            let actual = quantize(&row);
            assert_eq!(actual.is_some(), expected.is_some());
            if let (Some((a, x)), Some((b, y))) = (actual, expected) {
                assert_eq!(a, b);
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
        for i in 0..32 {
            for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, -127.] {
                let mut row = [-0.; 32];
                row[i] = value;
                check(row);
            }
        }
        for i in 0..127 {
            let half = i as f32 + 0.5;
            let mut row = [
                half.next_down(),
                half,
                half.next_up(),
                -half.next_down(),
                -half,
                -half.next_up(),
                0.,
                -0.,
            ]
            .repeat(4);
            row[31] = 127.;
            let short: [f32; 32] = row.try_into().unwrap();
            check(short);
            check::<256>(std::array::from_fn(|j| short[j % 32]));
        }
        for i in 0..256 {
            let mut mixed = [f32::MAX; 256];
            mixed[i] = f32::from_bits(0xff80_0001);
            check(mixed);
        }
        // Division by 127 either underflows or produces a subnormal.
        // In particular, 190 units round to a one-unit step and both
        // signs must saturate instead of wrapping during the final pack.
        for bits in [1, 63, 64, 127, 190, 191] {
            let peak = f32::from_bits(bits);
            let mut values = [-0.; 256];
            values[254] = peak;
            values[255] = -peak;
            check(values);
            check::<32>(values[224..].try_into().unwrap());
        }
        let mut seed = 12345u32;
        for gain in [
            0.,
            f32::from_bits(1),
            f32::from_bits(80),
            f32::MIN_POSITIVE,
            1.,
            1e18,
            f32::MAX,
        ] {
            for _ in 0..256 {
                let data: [f32; 256] = std::array::from_fn(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    seed as i32 as f32 / 2147483648. * gain
                });
                check(data);
                check::<32>(data[..32].try_into().unwrap());
            }
        }
    }
}
