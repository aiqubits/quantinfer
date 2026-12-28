//! Single-row GGML products. Transpose byte codes before float expansion to
//! avoid an 8 x 256 f32 temporary and a second pass over its contents.
use super::super::x86::{affine_codes, affine_params, load, q6_codes};
use super::{Q4KBlock, Q5KBlock, Q6KBlock};
use std::arch::x86_64::*;

// Transpose each 8x16 byte lane into pairs of columns. Each output
// register holds columns 2*i and 2*i+1 in its low 128 bits and the
// corresponding two columns from the second half in its high bits.
#[target_feature(enable = "avx2")]
#[inline]
fn column_pairs(x: [__m256i; 8]) -> [__m256i; 8] {
    let mut out = [_mm256_setzero_si256(); 8];
    for half in 0..2 {
        let t: [__m256i; 4] = std::array::from_fn(|i| {
            if half == 0 {
                _mm256_unpacklo_epi8(x[2 * i], x[2 * i + 1])
            } else {
                _mm256_unpackhi_epi8(x[2 * i], x[2 * i + 1])
            }
        });
        let a = _mm256_unpacklo_epi16(t[0], t[1]);
        let b = _mm256_unpackhi_epi16(t[0], t[1]);
        let c = _mm256_unpacklo_epi16(t[2], t[3]);
        let d = _mm256_unpackhi_epi16(t[2], t[3]);
        out[4 * half] = _mm256_unpacklo_epi32(a, c);
        out[4 * half + 1] = _mm256_unpackhi_epi32(a, c);
        out[4 * half + 2] = _mm256_unpacklo_epi32(b, d);
        out[4 * half + 3] = _mm256_unpackhi_epi32(b, d);
    }
    out
}

// Split one transposed pair into two sets of output rows. The 512-bit
// kernel combines two 8-row groups before widening the signed bytes.
#[inline]
#[target_feature(enable = "avx2")]
fn eight([a]: [__m128i; 1]) -> [__m128i; 2] {
    [a, _mm_srli_si128::<8>(a)]
}

#[inline]
#[target_feature(enable = "avx2")]
fn sixteen([a, b]: [__m128i; 2]) -> [__m128i; 2] {
    [_mm_unpacklo_epi64(a, b), _mm_unpackhi_epi64(a, b)]
}

#[inline]
#[target_feature(enable = "avx2")]
fn affine_scales(packed: &[u8; 12]) -> __m128i {
    let (s, m) = affine_params(packed);
    _mm_unpacklo_epi64(s, m)
}

#[inline]
#[target_feature(enable = "avx2")]
fn signed_scales(scales: &[i8; 16]) -> __m128i {
    // SAFETY: Q6_K stores exactly sixteen signed subblock scales.
    unsafe { _mm_loadu_si128(scales.as_ptr().cast()) }
}

macro_rules! rows {
    ($name:ident,$block:ty,$isa:literal,$affine:literal, |$v:ident| $min:expr, $params:expr, |$g:ident| $codes:expr) => {
        #[target_feature(enable=$isa)]
        pub(in super::super) fn $name(x: &[f32; 256], weights: [&$block; 16], dst: &mut [f32; 16]) {
            for (w, out) in weights
                .as_chunks::<WIDTH>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<WIDTH>().0)
            {
                let scales = load_factors(&std::array::from_fn(|i| w[i].scale));
                let mins = load_factors(&std::array::from_fn(|i| {
                    let $v = w[i];
                    $min
                }));
                let params = transpose(std::array::from_fn(|i| {
                    let $v = w[i];
                    _mm256_broadcastsi128_si256($params)
                }));
                let mut sum = load_factors(out);
                for ($g, values) in x.as_chunks::<32>().0.iter().enumerate() {
                    // Q4_K and Q5_K store eight unsigned 6-bit scales and
                    // minima. Q6_K stores a signed scale per sixteen codes.
                    let (scale, min) = factors::<$affine>(&params, $g, scales, mins);
                    let codes = std::array::from_fn(|i| {
                        let $v = w[i];
                        $codes
                    });
                    sum = product::<$affine>(sum, values, codes, scale, min);
                }
                // SAFETY: out is one complete group of WIDTH output rows.
                unsafe { store(out.as_mut_ptr(), sum) };
            }
        }
    };
}

macro_rules! kernels {
    ($module:ident,$isa:literal,$width:literal,$split:ident,$vec:ty,$load:ident,$store:ident,
    $set:ident,$extend:ident,$float:ident,$mul:ident,$sub:ident,$add:ident) => {
        pub(super) mod $module {
            use super::*;
            use std::arch::x86_64::$store as store;
            const WIDTH: usize = $width;
            type Columns = [[__m256i; 8]; WIDTH / 8];
            #[inline]
            #[target_feature(enable=$isa)]
            fn load_factors(values: &[f32; WIDTH]) -> $vec {
                // SAFETY: each array contains exactly WIDTH floats.
                unsafe { $load(values.as_ptr()) }
            }
            #[inline]
            #[target_feature(enable=$isa)]
            fn transpose(rows: [__m256i; WIDTH]) -> Columns {
                std::array::from_fn(|h| column_pairs(std::array::from_fn(|i| rows[h * 8 + i])))
            }
            #[inline]
            #[target_feature(enable=$isa)]
            fn factors<const AFFINE: bool>(
                params: &Columns,
                g: usize,
                scales: $vec,
                mins: $vec,
            ) -> ([$vec; 2], $vec) {
                let pair = |i: usize| {
                    $split(std::array::from_fn(|h| {
                        _mm256_castsi256_si128(params[h][i])
                    }))
                };
                if AFFINE {
                    let get = |i| $float($extend(pair(i)[g % 2]));
                    ([$mul(scales, get(g / 2)); 2], $mul(mins, get(g / 2 + 4)))
                } else {
                    (pair(g).map(|c| $mul(scales, $float($extend(c)))), $set(0.))
                }
            }
            #[inline]
            #[target_feature(enable=$isa)]
            fn product<const AFFINE: bool>(
                mut sum: $vec,
                x: &[f32; 32],
                codes: [__m256i; WIDTH],
                scale: [$vec; 2],
                min: $vec,
            ) -> $vec {
                let columns = transpose(codes);
                for i in 0..2 {
                    for j in 0..8 {
                        let pair = $split(std::array::from_fn(|h| {
                            let v = columns[h][j];
                            if i == 0 {
                                _mm256_castsi256_si128(v)
                            } else {
                                _mm256_extracti128_si256::<1>(v)
                            }
                        }));
                        for (s, c) in pair.into_iter().enumerate() {
                            // Widen just before multiplication. A separate add
                            // preserves the strict scalar rounding order.
                            let w = $mul(scale[i], $float($extend(c)));
                            let w = if AFFINE { $sub(w, min) } else { w };
                            sum = $add(sum, $mul($set(x[i * 16 + 2 * j + s]), w));
                        }
                    }
                }
                sum
            }
            rows!(
                q4,
                Q4KBlock,
                $isa,
                true,
                |v| v.min_scale,
                affine_scales(&v.scales),
                |g| affine_codes(&v.values, None, g)
            );
            rows!(
                q5,
                Q5KBlock,
                $isa,
                true,
                |v| v.min_scale,
                affine_scales(&v.scales),
                |g| affine_codes(&v.values, Some(load(&v.high_bits)), g)
            );
            rows!(
                q6,
                Q6KBlock,
                $isa,
                false,
                |_v| 0.,
                signed_scales(&_v.scales),
                |g| _mm256_sub_epi8(q6_codes(_v, g), _mm256_set1_epi8(32))
            );
        }
    };
}

kernels!(
    narrow,
    "avx2",
    8,
    eight,
    __m256,
    _mm256_loadu_ps,
    _mm256_storeu_ps,
    _mm256_set1_ps,
    _mm256_cvtepi8_epi32,
    _mm256_cvtepi32_ps,
    _mm256_mul_ps,
    _mm256_sub_ps,
    _mm256_add_ps
);
kernels!(
    wide,
    "avx2,avx512f",
    16,
    sixteen,
    __m512,
    _mm512_loadu_ps,
    _mm512_storeu_ps,
    _mm512_set1_ps,
    _mm512_cvtepi8_epi32,
    _mm512_cvtepi32_ps,
    _mm512_mul_ps,
    _mm512_sub_ps,
    _mm512_add_ps
);
