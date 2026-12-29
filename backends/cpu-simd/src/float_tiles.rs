//! Ordered F32 accumulation with F32 or resident 16-bit weights. Every
//! register owns independent output columns. Inner products never reassociate.
#[cfg(target_arch = "x86_64")]
mod bf16;
#[cfg(target_arch = "x86_64")]
mod bf16_pairs;

use super::SimdIsa;
use quantinfer_core::DType;

type Run<T> = unsafe fn(&[f32], &[T], &mut [f32], usize, usize);
#[derive(Clone, Copy, Debug)]
pub struct FloatTile<T>(Run<T>, Run<T>, usize);

impl<T> FloatTile<T> {
    /// Minimum row count that reuses weights across a K block. AVX2
    /// compact ordered projections keep the 16-row crossover.
    pub fn minimum_group_rows(&self) -> usize {
        self.2
    }

    // Only stride-two entry points may be passed here. Each worker
    // receives a view starting at its first column in the full matrix.
    fn checked_halves<'a>(
        run: Run<T>,
        lhs: &'a [f32],
        rhs: &'a [T],
        inner: usize,
        columns: usize,
    ) -> Option<impl Fn(bool, &mut [f32]) + Sync + 'a>
    where
        T: Sync,
    {
        if inner == 0
            || columns == 0
            || !columns.is_multiple_of(64)
            || inner.checked_mul(columns)? != rhs.len()
            || !lhs.len().is_multiple_of(inner)
        {
            return None;
        }
        let rows = lhs.len() / inner;
        if !(8..=32).contains(&rows) {
            return None;
        }
        let width = columns / 2;
        let elements = rows.checked_mul(width)?;
        Some(move |right: bool, dst: &mut [f32]| {
            assert_eq!(dst.len(), elements);
            let offset = usize::from(right) * width;
            // SAFETY: the ISA was checked above. Both ranges have complete
            // 32-column groups and end within each original weight row.
            unsafe { run(lhs, &rhs[offset..], dst, inner, width) };
        })
    }

    /// Multiply up to 32 contiguous rows by the same row-major weight
    /// matrix. All columns must form complete 32-column groups. Only
    /// the continuing constructor reads the initial values in out.
    pub fn apply(&self, lhs: &[f32], rhs: &[T], out: &mut [f32], inner: usize, columns: usize) {
        assert!(columns > 0 && columns.is_multiple_of(32) && inner > 0);
        assert_eq!(inner.checked_mul(columns), Some(rhs.len()));
        assert!(lhs.len().is_multiple_of(inner));
        let m = lhs.len() / inner;
        assert!((1..=32).contains(&m));
        assert_eq!(m.checked_mul(columns), Some(out.len()));
        if m <= 4 {
            // SAFETY: constructors checked the ISA. Both 16- and 32-column
            // loops end exactly at the validated output stride.
            unsafe { (self.0)(lhs, rhs, out, inner, columns) };
            return;
        }
        // Include the final incomplete register tile in each depth block
        // so even one to four remaining rows reuse the same weight slice.
        if m >= self.2 {
            // SAFETY: constructors checked the ISA. The blocked entry point
            // handles all remaining row counts and complete column groups.
            unsafe { (self.1)(lhs, rhs, out, inner, columns) };
            return;
        }
        for (x, y) in lhs.chunks(4 * inner).zip(out.chunks_mut(4 * columns)) {
            // SAFETY: both slices have the same remaining row count, 1..=4.
            unsafe { (self.0)(x, rhs, y, inner, columns) };
        }
    }
}

impl FloatTile<f32> {
    pub fn full(isa: SimdIsa) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        match isa {
            SimdIsa::Avx512 if std::arch::is_x86_feature_detected!("avx512f") => {
                return Some(Self(x86::f32_512::<false>, x86::f32_512::<true>, 8))
            }
            SimdIsa::Avx2 if std::arch::is_x86_feature_detected!("avx2") => {
                return Some(Self(x86::f32_256::<false>, x86::f32_256::<true>, 8))
            }
            _ => {}
        }
        let _ = isa;
        None
    }

    /// As in full(), but each output starts from its previous value.
    /// Used only for ordered continuation across decoded weight windows.
    pub fn continuing(isa: SimdIsa) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        match isa {
            SimdIsa::Avx512 if std::arch::is_x86_feature_detected!("avx512f") => {
                return Some(Self(x86::continue512::<false>, x86::continue512::<true>, 8))
            }
            SimdIsa::Avx2 if std::arch::is_x86_feature_detected!("avx2") => {
                return Some(Self(x86::continue256::<false>, x86::continue256::<true>, 8))
            }
            _ => {}
        }
        let _ = isa;
        None
    }

    /// Prepare two disjoint column ranges of one FMA projection. The
    /// weights keep their original stride. Each output has half that stride.
    pub fn fma_halves<'a>(
        isa: SimdIsa,
        lhs: &'a [f32],
        rhs: &'a [f32],
        inner: usize,
        columns: usize,
    ) -> Option<impl Fn(bool, &mut [f32]) + Sync + 'a> {
        Self::checked_halves(Self::half_kernel(isa)?, lhs, rhs, inner, columns)
    }

    fn half_kernel(isa: SimdIsa) -> Option<Run<f32>> {
        #[cfg(target_arch = "x86_64")]
        if isa == SimdIsa::Avx512 && std::arch::is_x86_feature_detected!("avx512f") {
            return Some(x86::fma32_half::<true>);
        }
        #[cfg(target_arch = "x86_64")]
        if isa == SimdIsa::Avx2
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return Some(x86::fma32_half256::<true>);
        }
        let _ = isa;
        None
    }

    /// Explicit one-rounding multiply-add for multi-row prefill.
    pub fn full_fma(isa: SimdIsa) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        match isa {
            SimdIsa::Avx512 if std::arch::is_x86_feature_detected!("avx512f") => {
                return Some(Self(x86::fma32_512::<false>, x86::fma32_512::<true>, 8))
            }
            SimdIsa::Avx2
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma") =>
            {
                return Some(Self(x86::fma32_256::<false>, x86::fma32_block256, 8))
            }
            _ => {}
        }
        let _ = isa;
        None
    }
}

impl FloatTile<u16> {
    /// Round activations to BF16, then accumulate adjacent BF16 pairs in F32.
    /// The caller must supply resident BF16 bits, never FP16.
    pub fn native_bf16(isa: SimdIsa) -> Option<Self> {
        let run = Self::bf16_kernel::<1>(isa)?;
        Some(Self(run, run, 8))
    }

    /// Prepare disjoint BF16 column ranges with the original weight stride.
    /// As with native_bf16, the weight bits must be BF16, never FP16.
    pub fn bf16_halves<'a>(
        isa: SimdIsa,
        lhs: &'a [f32],
        rhs: &'a [u16],
        inner: usize,
        columns: usize,
    ) -> Option<impl Fn(bool, &mut [f32]) + Sync + 'a> {
        Self::checked_halves(Self::bf16_kernel::<2>(isa)?, lhs, rhs, inner, columns)
    }

    /// Split a resident BF16 matrix while keeping F32 activations and
    /// one FMA per depth element. No native BF16 dot product is used.
    pub fn bf16_fma_halves<'a>(
        isa: SimdIsa,
        lhs: &'a [f32],
        rhs: &'a [u16],
        inner: usize,
        columns: usize,
    ) -> Option<impl Fn(bool, &mut [f32]) + Sync + 'a> {
        #[cfg(target_arch = "x86_64")]
        let run = (isa == SimdIsa::Avx512 && std::arch::is_x86_feature_detected!("avx512f"))
            .then_some(x86::fma_bf16_half::<true> as Run<u16>);
        #[cfg(not(target_arch = "x86_64"))]
        let run = {
            let _ = isa;
            None
        };
        Self::checked_halves(run?, lhs, rhs, inner, columns)
    }

    fn bf16_kernel<const PARTS: usize>(isa: SimdIsa) -> Option<Run<u16>> {
        #[cfg(target_arch = "x86_64")]
        if isa == SimdIsa::Avx512
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512bf16")
        {
            return Some(bf16::run::<PARTS>);
        }
        let _ = isa;
        None
    }

    pub fn compact(isa: SimdIsa, dtype: DType) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if isa == SimdIsa::Avx512 && std::arch::is_x86_feature_detected!("avx512f") {
            return match dtype {
                DType::BF16 => Some(Self(
                    x86::bf16_512::<false>,
                    bf16_pairs::blocked::<false>,
                    8,
                )),
                DType::F16 => Some(Self(x86::f16_512::<false>, x86::f16_512::<true>, 8)),
                _ => None,
            };
        } else if isa == SimdIsa::Avx2 && std::arch::is_x86_feature_detected!("avx2") {
            return match dtype {
                DType::BF16 => Some(Self(x86::bf16_256::<false>, x86::bf16_256::<true>, 16)),
                DType::F16 if std::arch::is_x86_feature_detected!("f16c") => {
                    Some(Self(x86::f16_256::<false>, x86::f16_256::<true>, 16))
                }
                _ => None,
            };
        }
        let _ = (isa, dtype);
        None
    }

    /// Expand resident compact weights before performing FMA in F32.
    pub fn compact_fma(isa: SimdIsa, dtype: DType) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if FloatTile::full_fma(isa).is_some() {
            return match (isa, dtype) {
                (SimdIsa::Avx512, DType::BF16) => Some(Self(
                    x86::fma_bf16_512::<false>,
                    bf16_pairs::blocked::<true>,
                    8,
                )),
                (SimdIsa::Avx512, DType::F16) => {
                    Some(Self(x86::fma_f16_512::<false>, x86::fma_f16_512::<true>, 8))
                }
                (SimdIsa::Avx2, DType::BF16) => Some(Self(
                    x86::fma_bf16_256::<false>,
                    x86::fma_bf16_256::<true>,
                    8,
                )),
                (SimdIsa::Avx2, DType::F16) if std::arch::is_x86_feature_detected!("f16c") => {
                    Some(Self(x86::fma_f16_256::<false>, x86::fma_f16_256::<true>, 8))
                }
                _ => None,
            };
        }
        let _ = (isa, dtype);
        None
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86 {
    use std::arch::x86_64::*;

    // SAFETY for weight loaders: called only by the shape-checked
    // tile loops. Pointers address a complete vector in one weight row.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn bf256(p: *const u16) -> __m256 {
        let h = unsafe { _mm_loadu_si128(p.cast()) };
        _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(h)))
    }
    #[target_feature(enable = "avx2,f16c")]
    pub(crate) unsafe fn half256(p: *const u16) -> __m256 {
        _mm256_cvtph_ps(unsafe { _mm_loadu_si128(p.cast()) })
    }
    #[target_feature(enable = "avx512f")]
    pub(crate) unsafe fn bf512(p: *const u16) -> __m512 {
        let h = unsafe { _mm256_loadu_si256(p.cast()) };
        _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(h)))
    }
    #[target_feature(enable = "avx512f")]
    pub(crate) unsafe fn half512(p: *const u16) -> __m512 {
        _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(p.cast()) })
    }

    #[target_feature(enable = "avx2")]
    fn ordered256(v: __m256, w: __m256, sum: __m256) -> __m256 {
        _mm256_add_ps(sum, _mm256_mul_ps(v, w))
    }
    #[target_feature(enable = "avx512f")]
    fn ordered512(v: __m512, w: __m512, sum: __m512) -> __m512 {
        _mm512_add_ps(sum, _mm512_mul_ps(v, w))
    }

    // Each shape specifies SIMD lanes, register rows and depth per cache block.
    // F32 FMA on AVX2 holds 6 x 2 accumulators and uses a shorter depth
    // to reuse the weights across the register tiles of a prompt.
    macro_rules! tile {
        ($name:ident,$isa:literal,$t:ty,($lanes:literal,$height:literal,$block:literal),$read:ident,$load:ident,$set:ident,$madd:ident,$store:ident $(, accumulate = $carry:literal)? $(, stride_parts = $parts:literal)? $(, register_rows = $tall:literal)?) => {
            #[target_feature(enable=$isa)]
            pub(super) fn $name<const BLOCK: bool>(
                x: &[f32],
                w: &[$t],
                y: &mut [f32],
                k: usize,
                n: usize,
            ) {
                #[target_feature(enable=$isa)]
                fn rows<const M: usize, const MULTI: bool>(
                    x: &[f32],
                    w: &[$t],
                    y: &mut [f32],
                    k: usize,
                    n: usize,
                    depth: std::ops::Range<usize>,
                ) {
                    // A single tile includes decode and the vocabulary head.
                    // Retain a constant trip count in those hot paths.
                    let groups = if MULTI { x.len() / k / M } else { 1 };
                    for base in depth.step_by($block) {
                        let stop = (base + $block).min(k);
                        for group in 0..groups {
                            let x = &x[group * M * k..];
                            let y = &mut y[group * M * n..];
                            for col in (0..n).step_by(2 * $lanes) {
                                let mut sums = [[$set(0.); 2]; M];
                                if base != 0 $(|| $carry)? {
                                    for (r, s) in sums.iter_mut().enumerate() {
                                        // SAFETY: complete output block from the preceding K tile.
                                        unsafe {
                                            let p = y.as_ptr().add(r * n + col);
                                            s[0] = $load(p);
                                            s[1] = $load(p.add($lanes));
                                        }
                                    }
                                }
                                for i in base..stop {
                                    // SAFETY: i and the optional lookahead are
                                    // below k. Each weight row has one or two
                                    // n-wide ranges. Both loads fit this range.
                                    let (a, b) = unsafe {
                                        let stride = n $(* $parts)?;
                                        let p = w.as_ptr().add(i * stride + col);
                                        $(
                                            // The F32 AVX-512 tile spans two cache
                                            // lines. Stay inside this depth block.
                                            if $lanes == 16 && size_of::<$t>() == 4 && i + 5 < stop {
                                                let next = p.add(5 * n * $parts);
                                                _mm_prefetch::<_MM_HINT_T0>(next.cast());
                                                _mm_prefetch::<_MM_HINT_T0>(next.add($lanes).cast());
                                            }
                                        )?
                                        ($read(p), $read(p.add($lanes)))
                                    };
                                    for (r, s) in sums.iter_mut().enumerate() {
                                        // SAFETY: apply checks complete k-wide rows.
                                        // Each group has M rows, including the
                                        // specialized tail. r < M and i < stop <= k.
                                        let v = $set(unsafe { *x.get_unchecked(r * k + i) });
                                        s[0] = $madd(v, a, s[0]);
                                        s[1] = $madd(v, b, s[1]);
                                    }
                                }
                                for (r, s) in sums.iter().enumerate() {
                                    // SAFETY: output is exclusive and holds M full rows.
                                    unsafe {
                                        let p = y.as_mut_ptr().add(r * n + col);
                                        $store(p, s[0]);
                                        $store(p.add($lanes), s[1]);
                                    }
                                }
                            }
                        }
                    }
                }
                let count = x.len() / k;
                // BF16 FMA can keep 13 x 2 sums, both widened weights and
                // a broadcast in 32 ZMM registers. Use complete tiles only,
                // keeping jobs wider than 2048 columns on the 8-row path.
                $(
                    if BLOCK && n <= 2048 && count.is_multiple_of($tall) {
                        rows::<$tall, true>(x, w, y, k, n, 0..k);
                        return;
                    }
                )?
                let full = if BLOCK { count / $height * $height } else { 0 };
                if full == count {
                    rows::<$height, true>(x, w, y, k, n, 0..k);
                    return;
                }
                let step = if BLOCK { $block } else { k };
                for start in (0..k).step_by(step) {
                    let depth = start..(start + step).min(k);
                    if BLOCK {
                        rows::<$height, true>(x, w, y, k, n, depth.clone());
                    }
                    // Touch only the remaining rows. For the non-block
                    // entry point this is the entire job of up to four rows.
                    let x = &x[full * k..];
                    let y = &mut y[full * n..];
                    match count - full {
                        1 => rows::<1, false>(x, w, y, k, n, depth),
                        2 => rows::<2, false>(x, w, y, k, n, depth),
                        3 => rows::<3, false>(x, w, y, k, n, depth),
                        4 => rows::<4, false>(x, w, y, k, n, depth),
                        5 if $height > 5 => rows::<5, false>(x, w, y, k, n, depth),
                        6 if $height > 6 => rows::<6, false>(x, w, y, k, n, depth),
                        7 if $height > 7 => rows::<7, false>(x, w, y, k, n, depth),
                        _ => unreachable!(),
                    }
                }
            }
        };
    }
    tile!(
        continue256,
        "avx2",
        f32,
        (8, 4, 64),
        _mm256_loadu_ps,
        _mm256_loadu_ps,
        _mm256_set1_ps,
        ordered256,
        _mm256_storeu_ps,
        accumulate = true
    );
    tile!(
        f32_256,
        "avx2",
        f32,
        (8, 4, 64),
        _mm256_loadu_ps,
        _mm256_loadu_ps,
        _mm256_set1_ps,
        ordered256,
        _mm256_storeu_ps
    );
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn fma32_block256(x: &[f32], w: &[f32], y: &mut [f32], k: usize, n: usize) {
        // Short depths or narrow projections do not amortize the
        // additional partial-sum traffic of 32-deep blocks.
        if k >= 512 && n >= 1024 && x.len() / k >= 12 {
            fma32_six256::<true>(x, w, y, k, n);
        } else {
            fma32_256::<true>(x, w, y, k, n);
        }
    }
    tile!(
        fma32_256,
        "avx2,fma",
        f32,
        (8, 4, 64),
        _mm256_loadu_ps,
        _mm256_loadu_ps,
        _mm256_set1_ps,
        _mm256_fmadd_ps,
        _mm256_storeu_ps
    );
    tile!(
        fma32_six256,
        "avx2,fma",
        f32,
        (8, 6, 32),
        _mm256_loadu_ps,
        _mm256_loadu_ps,
        _mm256_set1_ps,
        _mm256_fmadd_ps,
        _mm256_storeu_ps
    );
    tile!(
        fma32_half256,
        "avx2,fma",
        f32,
        (8, 6, 32),
        _mm256_loadu_ps,
        _mm256_loadu_ps,
        _mm256_set1_ps,
        _mm256_fmadd_ps,
        _mm256_storeu_ps,
        stride_parts = 2
    );
    tile!(
        bf16_256,
        "avx2",
        u16,
        (8, 4, 64),
        bf256,
        _mm256_loadu_ps,
        _mm256_set1_ps,
        ordered256,
        _mm256_storeu_ps
    );
    tile!(
        fma_bf16_256,
        "avx2,fma",
        u16,
        (8, 4, 64),
        bf256,
        _mm256_loadu_ps,
        _mm256_set1_ps,
        _mm256_fmadd_ps,
        _mm256_storeu_ps
    );
    tile!(
        f16_256,
        "avx2,f16c",
        u16,
        (8, 4, 64),
        half256,
        _mm256_loadu_ps,
        _mm256_set1_ps,
        ordered256,
        _mm256_storeu_ps
    );
    tile!(
        fma_f16_256,
        "avx2,f16c,fma",
        u16,
        (8, 4, 64),
        half256,
        _mm256_loadu_ps,
        _mm256_set1_ps,
        _mm256_fmadd_ps,
        _mm256_storeu_ps
    );
    tile!(
        continue512,
        "avx512f",
        f32,
        (16, 8, 64),
        _mm512_loadu_ps,
        _mm512_loadu_ps,
        _mm512_set1_ps,
        ordered512,
        _mm512_storeu_ps,
        accumulate = true
    );
    tile!(
        f32_512,
        "avx512f",
        f32,
        (16, 8, 64),
        _mm512_loadu_ps,
        _mm512_loadu_ps,
        _mm512_set1_ps,
        ordered512,
        _mm512_storeu_ps
    );
    tile!(
        fma32_512,
        "avx512f",
        f32,
        (16, 8, 64),
        _mm512_loadu_ps,
        _mm512_loadu_ps,
        _mm512_set1_ps,
        _mm512_fmadd_ps,
        _mm512_storeu_ps,
        stride_parts = 1
    );
    tile!(
        fma32_half,
        "avx512f",
        f32,
        (16, 8, 64),
        _mm512_loadu_ps,
        _mm512_loadu_ps,
        _mm512_set1_ps,
        _mm512_fmadd_ps,
        _mm512_storeu_ps,
        stride_parts = 2
    );
    tile!(
        bf16_512,
        "avx512f",
        u16,
        (16, 8, 64),
        bf512,
        _mm512_loadu_ps,
        _mm512_set1_ps,
        ordered512,
        _mm512_storeu_ps
    );
    tile!(
        fma_bf16_512,
        "avx512f",
        u16,
        (16, 8, 64),
        bf512,
        _mm512_loadu_ps,
        _mm512_set1_ps,
        _mm512_fmadd_ps,
        _mm512_storeu_ps,
        register_rows = 13
    );
    tile!(
        fma_bf16_half,
        "avx512f",
        u16,
        (16, 8, 64),
        bf512,
        _mm512_loadu_ps,
        _mm512_set1_ps,
        _mm512_fmadd_ps,
        _mm512_storeu_ps,
        stride_parts = 2,
        register_rows = 13
    );
    tile!(
        f16_512,
        "avx512f",
        u16,
        (16, 8, 64),
        half512,
        _mm512_loadu_ps,
        _mm512_set1_ps,
        ordered512,
        _mm512_storeu_ps
    );
    tile!(
        fma_f16_512,
        "avx512f",
        u16,
        (16, 8, 64),
        half512,
        _mm512_loadu_ps,
        _mm512_set1_ps,
        _mm512_fmadd_ps,
        _mm512_storeu_ps
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fma_column_halves_validate_both_ranges_and_keep_the_full_weight_stride() {
        for isa in [SimdIsa::Avx2, SimdIsa::Avx512] {
            check_fma_halves(isa);
        }
    }

    fn check_fma_halves(isa: SimdIsa) {
        let (k, n) = (69, 192);
        let sample = |i: usize| ((i * 997 + 71) % 2909) as f32 / 1307. - 1.;
        let x: Vec<_> = (0..33 * k).map(sample).collect();
        let w: Vec<_> = (0..k * n).map(|i| sample(i * 5)).collect();
        for (a, b, inner, cols) in [
            (8 * k, k * n, 0, n),
            (8 * k, k * n, k, 0),
            (8 * k, k * n - 1, k, n),
            (8 * k - 1, k * n, k, n),
            (7 * k, k * n, k, n),
            (33 * k, k * n, k, n),
            (8 * k, k * 96, k, 96),
            (8 * k, k * n, usize::MAX, n),
        ] {
            assert!(FloatTile::fma_halves(isa, &x[..a], &w[..b], inner, cols).is_none());
        }
        assert!(FloatTile::fma_halves(SimdIsa::Neon, &x[..8 * k], &w, k, n).is_none());
        if FloatTile::full_fma(isa).is_none() {
            return;
        }
        for m in [8, 12, 13, 24, 25, 26, 27, 28, 29, 30, 31, 32] {
            let project = FloatTile::fma_halves(isa, &x[..m * k], &w, k, n).unwrap();
            for right in [false, true] {
                let mut out = vec![f32::NAN; m * n / 2];
                project(right, &mut out);
                for (idx, &v) in out.iter().enumerate() {
                    let row = idx / (n / 2);
                    let col = idx % (n / 2) + usize::from(right) * (n / 2);
                    let expected =
                        (0..k).fold(0f32, |sum, d| x[row * k + d].mul_add(w[d * n + col], sum));
                    assert_eq!(v.to_bits(), expected.to_bits());
                }
            }
        }
    }

    #[test]
    fn bf16_fma_complete_register_tiles_keep_depth_order_and_half_stride() {
        let isa = SimdIsa::Avx512;
        let Some(tile) = FloatTile::compact_fma(isa, quantinfer_core::DType::BF16) else {
            return;
        };
        for (k, n, sizes) in [
            (131, 192, &[8, 12, 13, 14, 25, 26, 27, 32][..]),
            // The full job at 2112 falls back, but both halves stay tall.
            (65, 2048, &[13, 26][..]),
            (65, 2112, &[13, 26][..]),
        ] {
            let sample = |i: usize| ((i * 719 + 123) % 1583) as f32 / 721. - 1.;
            let x: Vec<_> = (0..32 * k).map(sample).collect();
            let w: Vec<_> = (0..k * n)
                .map(|i| (sample(i * 3).to_bits() >> 16) as u16)
                .collect();
            for other in [SimdIsa::Neon, SimdIsa::Avx2] {
                assert!(FloatTile::bf16_fma_halves(other, &x, &w, k, n).is_none());
            }
            assert!(FloatTile::bf16_fma_halves(isa, &x, &w[1..], k, n).is_none());
            assert!(FloatTile::bf16_fma_halves(isa, &x, &w[..k * 96], k, 96).is_none());
            for &m in sizes {
                let lhs = &x[..m * k];
                let mut full = vec![f32::NAN; m * n];
                tile.apply(lhs, &w, &mut full, k, n);
                let project = FloatTile::bf16_fma_halves(isa, lhs, &w, k, n).unwrap();
                for right in [false, true] {
                    let mut half = vec![f32::NAN; m * n / 2];
                    project(right, &mut half);
                    for (i, value) in half.into_iter().enumerate() {
                        let row = i / (n / 2);
                        let col = i % (n / 2) + usize::from(right) * (n / 2);
                        let expected = (0..k).fold(0f32, |acc, d| {
                            let weight = f32::from_bits(u32::from(w[d * n + col]) << 16);
                            x[row * k + d].mul_add(weight, acc)
                        });
                        assert_eq!(value.to_bits(), expected.to_bits());
                        assert_eq!(full[row * n + col].to_bits(), expected.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn bf16_fma_block_preserves_column_order_across_depth_boundaries() {
        let Some(tile) = FloatTile::compact_fma(SimdIsa::Avx512, quantinfer_core::DType::BF16)
        else {
            return;
        };
        for (m, k, n) in [
            (32, 63, 64),
            (32, 64, 64),
            (32, 65, 128),
            (32, 127, 96),
            (32, 128, 192),
            (32, 129, 64),
            (31, 129, 128),
        ] {
            let x: Vec<_> = (0..m * k)
                .map(|i| ((i * 47 % 317) as f32 - 158.) / 39.)
                .collect();
            let w: Vec<_> = (0..=k * n)
                .map(|i| {
                    let bits = [
                        0x8000, 0x0000, 0x0081, 0x3f81, 0xc015, 0x4a0f, 0xca0f, 0x377f,
                    ];
                    bits[(i * 3 + (i / n) * 5 + i / 8) % bits.len()]
                })
                .collect();
            // Offset both buffers so neither kernel can assume aligned loads.
            let w = &w[1..];
            let mut output = vec![f32::NAN; m * n + 2];
            tile.apply(&x, w, &mut output[1..=m * n], k, n);
            assert!(output[0].is_nan() && output[m * n + 1].is_nan());
            for (r, row) in output[1..=m * n].chunks_exact(n).enumerate() {
                for (col, &value) in row.iter().enumerate() {
                    let expected = (0..k).fold(0f32, |sum, d| {
                        let weight = f32::from_bits(u32::from(w[d * n + col]) << 16);
                        x[r * k + d].mul_add(weight, sum)
                    });
                    assert_eq!(
                        value.to_bits(),
                        expected.to_bits(),
                        "m={m} k={k} n={n} r={r} col={col}"
                    );
                }
            }
        }
    }

    #[test]
    fn ordered_bf16_column_pairs_keep_separate_multiply_and_add() {
        let Some(tile) = FloatTile::compact(SimdIsa::Avx512, quantinfer_core::DType::BF16) else {
            return;
        };
        let n = 1024;
        for k in [1024, 2048, 3072] {
            let x: Vec<_> = (0..32 * k)
                .map(|i| ((i * 47 % 317) as f32 - 158.) / 39.)
                .collect();
            let w: Vec<_> = (0..k * n)
                .map(|i| {
                    let v = ((i * 719 + 123) % 1583) as f32 / 721. - 1.;
                    (v.to_bits() >> 16) as u16
                })
                .collect();
            let mut actual = vec![f32::NAN; 32 * n];
            tile.apply(&x, &w, &mut actual, k, n);
            // A 16-row call uses the original ordered tile for every depth.
            let mut expected = vec![0.; 32 * n];
            for (lhs, dst) in x
                .chunks_exact(16 * k)
                .zip(expected.chunks_exact_mut(16 * n))
            {
                tile.apply(lhs, &w, dst, k, n);
            }
            assert!(actual
                .iter()
                .zip(expected)
                .all(|(v, r)| v.is_finite() && v.to_bits() == r.to_bits()));
            // Sample both register shapes and verify that the inputs can
            // distinguish separate rounding from the optional FMA path.
            let mut different = false;
            for r in [0, 23, 24, 31] {
                for col in [0, 1, 15, 16, 31, 32, 63, 64, n - 1] {
                    let (mut separate, mut fused) = (0f32, 0f32);
                    for d in 0..k {
                        let a = x[r * k + d];
                        let b = f32::from_bits(u32::from(w[d * n + col]) << 16);
                        separate += a * b;
                        fused = a.mul_add(b, fused);
                    }
                    assert_eq!(actual[r * n + col].to_bits(), separate.to_bits());
                    different |= separate.to_bits() != fused.to_bits();
                }
            }
            assert!(different);
        }
    }

    #[test]
    fn avx2_fma_six_row_tiles_keep_the_original_inner_order() {
        let Some(tile) = FloatTile::full_fma(SimdIsa::Avx2) else {
            return;
        };
        let (k, n) = (513, 1024);
        let sample = |i: usize| ((i * 719 + 123) % 1583) as f32 / 721. - 1.;
        let x: Vec<_> = (0..32 * k).map(sample).collect();
        let w: Vec<_> = (0..k * n).map(|i| sample(3 * i)).collect();
        let mut expected = vec![0f32; 32 * n];
        for (row, out) in x.chunks_exact(k).zip(expected.chunks_exact_mut(n)) {
            for (&a, weights) in row.iter().zip(w.chunks_exact(n)) {
                for (b, &weight) in out.iter_mut().zip(weights) {
                    *b = a.mul_add(weight, *b);
                }
            }
        }
        for m in [11, 12, 13, 14, 15, 16, 17, 26, 32] {
            let mut out = vec![f32::NAN; m * n];
            tile.apply(&x[..m * k], &w, &mut out, k, n);
            assert!(
                out.iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "rows={m}"
            );
        }
    }

    #[test]
    fn incomplete_register_tiles_keep_partial_sums_across_depth_blocks() {
        let (k, n) = (135, 64);
        let w: Vec<_> = (0..k * n)
            .map(|i| (i * 13 % 97) as f32 / 59. - 0.7)
            .collect();
        let x: Vec<_> = (0..32 * k)
            .map(|i| (i * 71 % 137) as f32 / 71. - 1.)
            .collect();
        for isa in [SimdIsa::Avx2, SimdIsa::Avx512] {
            let Some(kernel) = FloatTile::continuing(isa) else {
                continue;
            };
            for m in 1..=32 {
                let mut actual: Vec<_> = (0..m * n).map(|i| (i % 13) as f32 / 11.).collect();
                let mut expected = actual.clone();
                for (input, output) in x.chunks_exact(k).zip(expected.chunks_exact_mut(n)) {
                    for (v, weights) in input.iter().zip(w.chunks_exact(n)) {
                        for (out, weight) in output.iter_mut().zip(weights) {
                            *out += v * weight;
                        }
                    }
                }
                kernel.apply(&x[..m * k], &w, &mut actual, k, n);
                assert!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{isa:?} rows={m}"
                );
            }
        }
    }

    #[test]
    fn native_bf16_halves_keep_the_full_row_stride_and_pad_only_the_final_pair() {
        let (k, n) = (129, 192);
        let bits: Vec<_> = (0..k * n)
            .map(|i| half::bf16::from_f32((i * 131 % 769) as f32 / 217. - 1.6).to_bits())
            .collect();
        let x: Vec<_> = (0..32 * k)
            .map(|i| (i * 89 % 337) as f32 / 113. - 1.4)
            .collect();
        assert!(FloatTile::bf16_halves(SimdIsa::Avx2, &x, &bits, k, n).is_none());
        let isa = SimdIsa::Avx512;
        let Some(tile) = FloatTile::native_bf16(isa) else {
            assert!(FloatTile::bf16_halves(isa, &x, &bits, k, n).is_none());
            return;
        };
        assert!(FloatTile::bf16_halves(isa, &x, &bits[..k * 96], k, 96).is_none());
        assert!(FloatTile::bf16_halves(isa, &x, &bits[1..], k, n).is_none());
        for m in 8..=32 {
            let lhs = &x[..m * k];
            let mut expected = vec![f32::NAN; m * n];
            tile.apply(lhs, &bits, &mut expected, k, n);
            let project = FloatTile::bf16_halves(isa, lhs, &bits, k, n).unwrap();
            for right in [false, true] {
                let mut actual = vec![f32::NAN; m * n / 2];
                project(right, &mut actual);
                let offset = usize::from(right) * n / 2;
                for (row, half) in expected.chunks_exact(n).zip(actual.chunks_exact(n / 2)) {
                    for (&v, &w) in row[offset..].iter().zip(half) {
                        assert!(w.is_finite());
                        assert_eq!(w.to_bits(), v.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn native_bf16_reused_weights_match_fresh_tiles_bit_for_bit() {
        let Some(kernel) = FloatTile::native_bf16(SimdIsa::Avx512) else {
            return;
        };
        // Non-dyadic fractions exercise activation rounding. Run an odd
        // tail after two full blocks, across three different column groups.
        let (k, n) = (139, 96);
        let w: Vec<_> = (0..k * n)
            .map(|i| half::bf16::from_f32(((i * 43 % 211) as f32 - 105.) / 37.).to_bits())
            .collect();
        let x: Vec<_> = (0..32 * k)
            .map(|i| ((i * 139 % 317) as f32 - 158.) / 29.)
            .collect();
        for m in 9..=32 {
            let mut expected = vec![f32::NAN; m * n];
            let mut actual = vec![f32::NAN; m * n];
            for (src, dst) in x[..m * k].chunks(8 * k).zip(expected.chunks_mut(8 * n)) {
                kernel.apply(src, &w, dst, k, n);
            }
            kernel.apply(&x[..m * k], &w, &mut actual, k, n);
            for (i, (a, b)) in actual.iter().zip(&expected).enumerate() {
                assert!(a.is_finite());
                assert_eq!(a.to_bits(), b.to_bits(), "m={m}, element {i}");
            }
        }
    }

    #[test]
    fn native_bf16_keeps_columns_and_depth_tails_in_order() {
        let Some(kernel) = FloatTile::native_bf16(SimdIsa::Avx512) else {
            return;
        };
        // Dyadic operands keep every scalar sum exact. A partial sum in
        // the internal lane order must not escape the last depth slice.
        const N: usize = 96;
        for k in [1, 63, 64, 65, 128, 129, 255] {
            let w: Vec<_> = (0..k * N)
                .map(|i| half::bf16::from_f32((i * 47 % 113) as f32 / 32. - 2.).to_bits())
                .collect();
            let x: Vec<_> = (0..32 * k)
                .map(|i| (i * 91 % 137) as f32 / 64. - 1.)
                .collect();
            let mut expected = vec![0.; 32 * N];
            for (input, output) in x.chunks_exact(k).zip(expected.as_chunks_mut::<N>().0) {
                for (&v, weights) in input.iter().zip(w.as_chunks::<N>().0) {
                    for (out, &weight) in output.iter_mut().zip(weights) {
                        *out += v * half::bf16::from_bits(weight).to_f32();
                    }
                }
            }
            for m in 1..=32 {
                let mut actual = vec![f32::NAN; m * N];
                kernel.apply(&x[..m * k], &w, &mut actual, k, N);
                assert_eq!(actual, expected[..m * N], "m={m} k={k}");
            }
        }
    }
}
