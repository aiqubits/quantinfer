//! Ordered matrix-vector products for row-major floating weights, native packed weights and shared embeddings.
use super::SimdIsa;
use quantinfer_core::PackedQ4_0Block;

type RowRun<T> = unsafe fn(&[f32], &[T], &mut [f32], usize, usize);

#[derive(Clone, Copy)]
pub struct RowGemv<T = f32>(RowRun<T>);

impl RowGemv {
    pub fn for_isa(isa: SimdIsa) -> Option<Self> {
        match isa {
            #[cfg(target_arch = "x86_64")]
            SimdIsa::Avx2 if std::arch::is_x86_feature_detected!("avx2") => Some(Self(x86::row256)),
            #[cfg(target_arch = "x86_64")]
            SimdIsa::Avx512 if std::arch::is_x86_feature_detected!("avx512f") => {
                Some(Self(x86::row512))
            }
            _ => None,
        }
    }
}

impl RowGemv<u16> {
    pub fn compact(isa: SimdIsa, dtype: quantinfer_core::DType) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        {
            use quantinfer_core::DType;
            match (isa, dtype) {
                (SimdIsa::Avx512, DType::F16) if std::arch::is_x86_feature_detected!("avx512f") => {
                    Some(Self(x86::half_row512))
                }
                (SimdIsa::Avx512, DType::BF16)
                    if std::arch::is_x86_feature_detected!("avx512f") =>
                {
                    Some(Self(x86::bf_row512))
                }
                (SimdIsa::Avx2, DType::F16)
                    if std::arch::is_x86_feature_detected!("avx2")
                        && std::arch::is_x86_feature_detected!("f16c") =>
                {
                    Some(Self(x86::half_row256))
                }
                (SimdIsa::Avx2, DType::BF16) if std::arch::is_x86_feature_detected!("avx2") => {
                    Some(Self(x86::bf_row256))
                }
                _ => None,
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (isa, dtype);
            None
        }
    }
}

impl<T> RowGemv<T> {
    /// Add a row-vector product to consecutive output columns, in K order.
    pub fn accumulate(
        self,
        input: &[f32],
        weights: &[T],
        out: &mut [f32],
        stride: usize,
        start: usize,
    ) {
        assert!(stride > 0 && input.len().is_multiple_of(4));
        assert_eq!(input.len().checked_mul(stride), Some(weights.len()));
        assert!(out.len().is_multiple_of(16) && start <= stride && out.len() <= stride - start);
        // SAFETY: CPU features, all groups of four rows and the complete
        // destination range within each weight row have been checked.
        unsafe { (self.0)(input, weights, out, stride, start) };
    }
}

type Packed = unsafe fn(&[f32], &[PackedQ4_0Block], usize, usize, &mut [f32]);

#[derive(Clone, Copy)]
pub struct PackedQ4Gemv(Packed);

impl PackedQ4Gemv {
    pub fn for_isa(isa: SimdIsa) -> Option<Self> {
        match isa {
            #[cfg(target_arch = "x86_64")]
            SimdIsa::Avx2 if std::arch::is_x86_feature_detected!("avx2") => {
                Some(Self(x86::packed256))
            }
            #[cfg(target_arch = "x86_64")]
            SimdIsa::Avx512 if std::arch::is_x86_feature_detected!("avx512f") => {
                Some(Self(x86::packed512))
            }
            _ => None,
        }
    }

    /// Overwrite a complete output panel. Both stride and start are in 32-code blocks.
    pub fn apply(
        self,
        input: &[f32],
        blocks: &[PackedQ4_0Block],
        stride: usize,
        start: usize,
        out: &mut [f32],
    ) {
        assert!(stride > 0 && input.len().checked_mul(stride) == Some(blocks.len()));
        assert!(
            out.len().is_multiple_of(32) && start <= stride && out.len() / 32 <= stride - start
        );
        // SAFETY: the checked ISA and full panels cover all loads and stores.
        unsafe { (self.0)(input, blocks, stride, start, out) }
    }
}

/// Eight independent reductions on output rows. The embedding stays in place.
pub fn shared_f32_gemv(input: &[f32], rows: &[f32], out: &mut [f32]) -> bool {
    if input.is_empty()
        || !input.len().is_multiple_of(8)
        || !out.len().is_multiple_of(8)
        || input.len().checked_mul(out.len()) != Some(rows.len())
    {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present and both dimensions are complete multiples of eight.
        unsafe { x86::shared(input, rows, out) };
        return true;
    }
    false
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::PackedQ4_0Block;
    use crate::decode::x86::transpose;
    use crate::float_tiles::x86::{bf256, bf512, half256, half512};
    use std::arch::x86_64::*;

    macro_rules! row {
        ($name:ident,$isa:literal,$t:ty,$read:ident,$lanes:literal,$load:ident,$splat:ident,$add:ident,$mul:ident,$store:ident) => {
            #[target_feature(enable=$isa)]
            pub(super) fn $name(x: &[f32], w: &[$t], y: &mut [f32], stride: usize, start: usize) {
                // Stream four complete weight rows together. Each output is
                // updated in the original K order, with no fused operations.
                for (i, factors) in x.as_chunks::<4>().0.iter().enumerate() {
                    let [a, b, c, d] = factors.map(|f| $splat(f));
                    let base = i * 4 * stride + start;
                    for (j, out) in y.as_chunks_mut::<$lanes>().0.iter_mut().enumerate() {
                        // SAFETY: the wrapper validates all four input rows
                        // and a full output vector within each row's stride.
                        unsafe {
                            let p = w.as_ptr().add(base + j * $lanes);
                            // Compact weights consume only half a cache line
                            // or less per vector. Fetch the matching columns
                            // of the next four rows while this group is hot.
                            // i + 1 must still name a complete input group,
                            // so every address is inside the weight slice.
                            if size_of::<$t>() == 2 && i + 1 < x.len() / 4 {
                                for row in 4..8 {
                                    _mm_prefetch::<_MM_HINT_T0>(p.add(row * stride).cast());
                                }
                            }
                            let t = $load(out.as_ptr());
                            let t = $add(t, $mul(a, $read(p)));
                            let t = $add(t, $mul(b, $read(p.add(stride))));
                            let t = $add(t, $mul(c, $read(p.add(2 * stride))));
                            let t = $add(t, $mul(d, $read(p.add(3 * stride))));
                            $store(out.as_mut_ptr(), t);
                        }
                    }
                }
            }
        };
    }
    row!(
        row256,
        "avx2",
        f32,
        _mm256_loadu_ps,
        8,
        _mm256_loadu_ps,
        _mm256_set1_ps,
        _mm256_add_ps,
        _mm256_mul_ps,
        _mm256_storeu_ps
    );
    row!(
        half_row256,
        "avx2,f16c",
        u16,
        half256,
        8,
        _mm256_loadu_ps,
        _mm256_set1_ps,
        _mm256_add_ps,
        _mm256_mul_ps,
        _mm256_storeu_ps
    );
    row!(
        bf_row256,
        "avx2",
        u16,
        bf256,
        8,
        _mm256_loadu_ps,
        _mm256_set1_ps,
        _mm256_add_ps,
        _mm256_mul_ps,
        _mm256_storeu_ps
    );
    row!(
        row512,
        "avx512f",
        f32,
        _mm512_loadu_ps,
        16,
        _mm512_loadu_ps,
        _mm512_set1_ps,
        _mm512_add_ps,
        _mm512_mul_ps,
        _mm512_storeu_ps
    );
    row!(
        half_row512,
        "avx512f",
        u16,
        half512,
        16,
        _mm512_loadu_ps,
        _mm512_set1_ps,
        _mm512_add_ps,
        _mm512_mul_ps,
        _mm512_storeu_ps
    );
    row!(
        bf_row512,
        "avx512f",
        u16,
        bf512,
        16,
        _mm512_loadu_ps,
        _mm512_set1_ps,
        _mm512_add_ps,
        _mm512_mul_ps,
        _mm512_storeu_ps
    );

    #[target_feature(enable = "avx2")]
    pub(super) fn shared(input: &[f32], rows: &[f32], out: &mut [f32]) {
        let width = input.len();
        for (dst, patch) in out
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(rows.chunks_exact(width * 8))
        {
            let mut sum = _mm256_setzero_ps();
            for (i, tile) in input.as_chunks::<8>().0.iter().enumerate() {
                for (&x, col) in tile.iter().zip(transpose(patch, width, i * 8)) {
                    sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_set1_ps(x), col));
                }
            }
            // SAFETY: each destination contains exactly eight floats.
            unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), sum) };
        }
    }

    // Stream blocks in K-major order, decoding both nibbles directly into
    // registers. The small output panel is reused across all input channels.
    macro_rules! packed {
        ($name:ident, $isa:literal, $lanes:literal, $bytes:ident, $extend:ident, $load:ident,
         $set:ident,$mul:ident,$sub:ident,$cvt:ident,$add:ident,$store:ident,$and:ident,$mask:ident,$shift:ident) => {
            #[target_feature(enable=$isa)]
            pub(super) fn $name(
                input: &[f32],
                blocks: &[PackedQ4_0Block],
                stride: usize,
                start: usize,
                out: &mut [f32],
            ) {
                out.fill(0.);
                let dst = out.as_chunks_mut::<32>().0;
                for (&x, row) in input.iter().zip(blocks.chunks_exact(stride)) {
                    let factor = $set(x);
                    for (o, b) in dst.iter_mut().zip(&row[start..]) {
                        let scale = $set(b.scale);
                        for pos in (0..16).step_by($lanes) {
                            // SAFETY: 8 or 16 packed bytes inside b.values.
                            let bytes = unsafe { $bytes(b.values.as_ptr().add(pos).cast()) };
                            let codes = $extend(bytes);
                            for (offset, v) in [
                                (pos, $and(codes, $mask(15))),
                                (pos + 16, $shift::<4>(codes)),
                            ] {
                                let w = $mul(scale, $sub($cvt(v), $set(8.0)));
                                // SAFETY: each output half is 16 floats, covered by whole vectors.
                                unsafe {
                                    let ptr = o.as_mut_ptr().add(offset);
                                    $store(ptr, $add($load(ptr), $mul(factor, w)));
                                }
                            }
                        }
                    }
                }
            }
        };
    }
    packed!(
        packed256,
        "avx2",
        8,
        _mm_loadl_epi64,
        _mm256_cvtepu8_epi32,
        _mm256_loadu_ps,
        _mm256_set1_ps,
        _mm256_mul_ps,
        _mm256_sub_ps,
        _mm256_cvtepi32_ps,
        _mm256_add_ps,
        _mm256_storeu_ps,
        _mm256_and_si256,
        _mm256_set1_epi32,
        _mm256_srli_epi32
    );
    packed!(
        packed512,
        "avx512f",
        16,
        _mm_loadu_si128,
        _mm512_cvtepu8_epi32,
        _mm512_loadu_ps,
        _mm512_set1_ps,
        _mm512_mul_ps,
        _mm512_sub_ps,
        _mm512_cvtepi32_ps,
        _mm512_add_ps,
        _mm512_storeu_ps,
        _mm512_and_si512,
        _mm512_set1_epi32,
        _mm512_srli_epi32
    );
}
