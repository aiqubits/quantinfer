//! GGML output-row GEMM and GEMV. Each SIMD lane owns one output channel.
//! The strict kernel matches the 16,8,4,2,1 tree of QuantizedDot. VNNI only
//! runs for explicitly quantized inputs and corrects unsigned Q4 zero points.
use super::{ActivationQ8, SimdIsa};
use quantinfer_core::OutputPanel;
#[cfg(any(test, target_arch = "x86_64"))]
use quantinfer_core::{Q4Panel, Q8Panel};

type Kernel<const GROUPS: usize> =
    unsafe fn(&[f32], &[ActivationQ8], &[OutputPanel<GROUPS>], &mut [f32], usize);
#[derive(Clone, Copy)]
pub struct PanelKernel<const GROUPS: usize = 4> {
    run: Kernel<GROUPS>,
    quantized: bool,
    pub lanes: usize,
}

impl PanelKernel {
    /// Explicit AVX2 Q4 by Q8 products. The VNNI-only selector
    /// continues to decline hosts without native dot-product support.
    pub fn q4_avx2() -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            return Some(Self {
                run: x86::q4_avx2,
                quantized: true,
                lanes: 8,
            });
        }
        None
    }

    pub fn select(isa: SimdIsa, quantized: bool) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if isa != SimdIsa::Neon && std::arch::is_x86_feature_detected!("avx2") {
            let wide = isa == SimdIsa::Avx512 && std::arch::is_x86_feature_detected!("avx512f");
            let (run, lanes): (Kernel<4>, _) = if quantized {
                if wide && std::arch::is_x86_feature_detected!("avx512vnni") {
                    (x86::dot512, 16)
                } else if std::arch::is_x86_feature_detected!("avxvnni") {
                    (x86::dot256, 8)
                } else {
                    return None;
                }
            } else if wide {
                (x86::strict512, 16)
            } else {
                (x86::strict256_select, 8)
            };
            return Some(Self {
                run,
                quantized,
                lanes,
            });
        }
        let _ = (isa, quantized);
        None
    }
}

impl PanelKernel<8> {
    pub fn select_q8(isa: SimdIsa) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if isa == SimdIsa::Avx512
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            return Some(Self {
                run: x86::q8,
                quantized: true,
                lanes: 16,
            });
        }
        #[cfg(target_arch = "x86_64")]
        if isa != SimdIsa::Neon && std::arch::is_x86_feature_detected!("avx2") {
            return Some(Self {
                run: x86::q8_avx2,
                quantized: true,
                lanes: 8,
            });
        }
        let _ = isa;
        None
    }
}

impl<const GROUPS: usize> PanelKernel<GROUPS> {
    pub fn quantizes_input(&self) -> bool {
        self.quantized
    }

    /// Number of input rows that can share one panel traversal without
    /// reducing the number of independent row tiles below the thread count.
    pub fn tile_rows(&self, rows: usize, threads: usize) -> usize {
        self.tile_rows_for_depth(rows, threads, 0)
    }

    /// Use the input depth to bound the per-worker activation reorder.
    /// Callers without a known depth can use the conservative tile_rows.
    pub fn tile_rows_for_depth(&self, rows: usize, threads: usize, inner: usize) -> usize {
        if self.quantized {
            // AVX-512 Q4 has kernels for every tail after a full eight-row
            // tile. Keep fine-grained work for two workers below three
            // full tiles. Q8 panels still only support 1..=4 and 8.
            let allow_tail = GROUPS == 4
                && matches!(inner, 1024 | 2048 | 3072)
                && (threads == 1 || (threads == 2 && rows >= 24));
            if self.lanes != 16 || rows / 8 < threads || (!rows.is_multiple_of(8) && !allow_tail) {
                return 4;
            }
            if threads == 2 && rows % 8 >= 5 {
                // Spread a long final tile over both workers. For 39 rows
                // six tiles of up to seven rows replace five of up to eight.
                let per_worker = rows.div_ceil(2);
                return per_worker.div_ceil(per_worker.div_ceil(8));
            }
            return 8;
        }
        // The AVX2 input reorder amortizes at eight rows. AVX-512
        // shares the unpacked weights directly across up to eight rows.
        let (minimum, limit) = if self.lanes == 8 {
            // Reorder at most 1024 inputs per row of a wide tile. Keep
            // the original scheduling for larger pools and other depths.
            if matches!(inner, 1024 | 2048 | 3072)
                && (1..=2).contains(&threads)
                && rows / threads >= 24
            {
                (8, 32)
            } else {
                (8, 16)
            }
        } else if threads == 2 && rows <= 48 {
            // Share a panel across up to eight rows for one to three
            // tiles per worker. 26 rows use 7/7/7/5 instead of 4/.../4/2.
            (8, 8)
        } else if threads > 1 {
            // Retain finer work stealing below four full tiles per worker.
            (32, 8)
        } else {
            (5, 8)
        };
        if rows / threads.max(1) >= minimum {
            // Keep each worker busy. Balance the last two tiles instead
            // of leaving a short row tail on a separate worker.
            let per_worker = rows.div_ceil(threads.max(1));
            let tile = per_worker.div_ceil(per_worker.div_ceil(limit));
            if rows.div_ceil(tile) < threads {
                rows / threads
            } else {
                tile
            }
        } else {
            4
        }
    }

    /// A caller can split a single row over disjoint output panel ranges.
    pub fn apply(
        &self,
        x: &[f32],
        a: &[ActivationQ8],
        panels: &[OutputPanel<GROUPS>],
        dst: &mut [f32],
        rows: usize,
    ) {
        assert!(
            ((1..=4).contains(&rows)
                || (!self.quantized && self.lanes == 8 && (5..=32).contains(&rows))
                || (self.lanes == 16
                    && (5..=8).contains(&rows)
                    && (!self.quantized || GROUPS == 4 || rows == 8)))
                && !dst.is_empty()
                && dst.len().is_multiple_of(16 * rows)
        );
        let cols = dst.len() / rows;
        let n = cols / 16;
        assert!(!panels.is_empty() && panels.len().is_multiple_of(n));
        let blocks = panels.len() / n;
        if rows > 16 {
            // Wide AVX2 tiles are limited to one, two or three
            // complete 1024-channel passes.
            assert!(
                matches!(blocks, 32 | 64 | 96),
                "unsupported wide AVX2 depth"
            );
        }
        assert_eq!(
            blocks.checked_mul(rows).and_then(|v| v.checked_mul(32)),
            Some(x.len())
        );
        assert_eq!(a.len(), if self.quantized { x.len() / 32 } else { 0 });
        // SAFETY: select checked the ISA. Only complete input blocks, panels
        // and output rows can reach the kernels. No buffers alias dst.
        unsafe { (self.run)(x, a, panels, dst, rows) };
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512f,avx512vnni")]
    pub(super) fn q8(
        _x: &[f32],
        a: &[ActivationQ8],
        panels: &[Q8Panel],
        dst: &mut [f32],
        rows: usize,
    ) {
        #[target_feature(enable = "avx512f,avx512vnni")]
        fn tile<const M: usize>(a: &[ActivationQ8], panels: &[Q8Panel], dst: &mut [f32]) {
            let columns = dst.len() / M;
            let blocks = a.len() / M;
            for (group, weights) in panels.chunks_exact(blocks).enumerate() {
                let mut sums = [_mm512_setzero_ps(); M];
                for (k, w) in weights.iter().enumerate() {
                    // The W8 panel stores w+128. Subtract 128 * sum(a)
                    // using the existing 8 * sum(a) Q4 zero-point correction.
                    // The integer chain stays within 32 * 127 * (255 + 128).
                    let mut acc: [__m512i; M] = std::array::from_fn(|r| {
                        _mm512_set1_epi32(-16 * a[r * blocks + k].correction)
                    });
                    for (g, bytes) in w.groups.iter().enumerate() {
                        // SAFETY: a weight group is exactly sixteen dwords.
                        let packed = unsafe { _mm512_loadu_si512(bytes.as_ptr().cast()) };
                        for (r, value) in acc.iter_mut().enumerate() {
                            let word = a[r * blocks + k].bytes.as_chunks::<4>().0[g];
                            let x = _mm512_set1_epi32(i32::from_le_bytes(word.map(|v| v as u8)));
                            *value = _mm512_dpbusd_epi32(*value, packed, x);
                        }
                    }
                    // SAFETY: scales has one value per output lane.
                    let scales = unsafe { _mm512_loadu_ps(w.scales.as_ptr()) };
                    for r in 0..M {
                        let factor = _mm512_mul_ps(_mm512_set1_ps(a[r * blocks + k].scale), scales);
                        sums[r] = _mm512_add_ps(
                            sums[r],
                            _mm512_mul_ps(factor, _mm512_cvtepi32_ps(acc[r])),
                        );
                    }
                }
                for (r, &sum) in sums.iter().enumerate() {
                    // SAFETY: apply checked M complete output rows and panel count.
                    unsafe {
                        _mm512_storeu_ps(dst.as_mut_ptr().add(r * columns + group * 16), sum)
                    };
                }
            }
        }
        match rows {
            1 => tile::<1>(a, panels, dst),
            2 => tile::<2>(a, panels, dst),
            3 => tile::<3>(a, panels, dst),
            4 => tile::<4>(a, panels, dst),
            8 => tile::<8>(a, panels, dst),
            _ => unreachable!(),
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn q8_avx2(
        _x: &[f32],
        a: &[ActivationQ8],
        panels: &[Q8Panel],
        dst: &mut [f32],
        rows: usize,
    ) {
        #[target_feature(enable = "avx2")]
        fn tile<const M: usize>(a: &[ActivationQ8], panels: &[Q8Panel], dst: &mut [f32]) {
            let columns = dst.len() / M;
            let blocks = a.len() / M;
            for (group, weights) in panels.chunks_exact(blocks).enumerate() {
                let mut sums = [[_mm256_setzero_ps(); M]; 2];
                for (k, w) in weights.iter().enumerate() {
                    // Single-row W8A8 streams both halves of a 576-byte
                    // block. Stay inside the current worker's output slice.
                    if M == 1 {
                        if let Some(next) = panels.get(group * blocks + k + 8) {
                            for codes in &next.groups {
                                _mm_prefetch::<_MM_HINT_T0>(codes.as_ptr().cast());
                            }
                            _mm_prefetch::<_MM_HINT_T0>(next.scales.as_ptr().cast());
                        }
                    }
                    for (half, sums) in sums.iter_mut().enumerate() {
                        let mut acc = [_mm256_setzero_si256(); M];
                        for (g, bytes) in w.groups.iter().enumerate() {
                            let chunk = &bytes.as_chunks::<32>().0[half];
                            // SAFETY: this half contains eight complete four-byte groups.
                            let biased = unsafe { _mm256_loadu_si256(chunk.as_ptr().cast()) };
                            // Undo the unsigned VNNI layout before transferring
                            // signs. The worst pair is 2*128*127, within i16.
                            let signed = _mm256_xor_si256(biased, _mm256_set1_epi8(-128));
                            let mag = _mm256_abs_epi8(signed);
                            for (r, value) in acc.iter_mut().enumerate() {
                                let word = a[r * blocks + k].bytes.as_chunks::<4>().0[g];
                                let x =
                                    _mm256_set1_epi32(i32::from_le_bytes(word.map(|v| v as u8)));
                                let pairs = _mm256_maddubs_epi16(mag, _mm256_sign_epi8(x, signed));
                                *value = _mm256_add_epi32(
                                    *value,
                                    _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)),
                                );
                            }
                        }
                        // SAFETY: the selected half contains eight output scales.
                        let scales =
                            unsafe { _mm256_loadu_ps(w.scales.as_chunks::<8>().0[half].as_ptr()) };
                        for r in 0..M {
                            let factor =
                                _mm256_mul_ps(_mm256_set1_ps(a[r * blocks + k].scale), scales);
                            sums[r] = _mm256_add_ps(
                                sums[r],
                                _mm256_mul_ps(factor, _mm256_cvtepi32_ps(acc[r])),
                            );
                        }
                    }
                }
                for (half, sums) in sums.iter().enumerate() {
                    for (r, &sum) in sums.iter().enumerate() {
                        // SAFETY: apply checked M complete rows of sixteen-lane panels.
                        unsafe {
                            _mm256_storeu_ps(
                                dst.as_mut_ptr().add(r * columns + group * 16 + half * 8),
                                sum,
                            )
                        };
                    }
                }
            }
        }
        match rows {
            1 => tile::<1>(a, panels, dst),
            2 => tile::<2>(a, panels, dst),
            3 => tile::<3>(a, panels, dst),
            4 => tile::<4>(a, panels, dst),
            _ => unreachable!(),
        }
    }

    // At 2^23 the F32 spacing is one. The low four mantissa bits
    // add a code in [0, 15], so subtracting 2^23 + 8 is exact.
    #[target_feature(enable = "avx2")]
    fn decode256(word: __m256i) -> __m256 {
        let bits = _mm256_and_si256(word, _mm256_set1_epi32(15));
        let float = _mm256_or_si256(bits, _mm256_set1_epi32(0x4b00_0000));
        _mm256_sub_ps(_mm256_castsi256_ps(float), _mm256_set1_ps(8_388_616.0))
    }

    // VPERMPS selects by the low four bits of each 32-bit index.
    // Adjacent nibbles do not need a separate mask.
    #[target_feature(enable = "avx512f")]
    fn decode512(word: __m512i) -> __m512 {
        let table = _mm512_setr_ps(
            -8., -7., -6., -5., -4., -3., -2., -1., 0., 1., 2., 3., 4., 5., 6., 7.,
        );
        _mm512_permutexvar_ps(word, table)
    }

    macro_rules! strict {
        ($name:ident,$isa:literal,$width:literal,$load:ident,$set:ident,$decode:ident,
         $shr:ident,$mul:ident,$add:ident,$loadf:ident,$store:ident) => {
            #[target_feature(enable=$isa)]
            pub(super) fn $name(x:&[f32], _a:&[ActivationQ8], panels:&[Q4Panel], dst:&mut[f32], rows:usize) {
                // Fix the number of live accumulators and eliminate dynamic
                // activation offsets inside each reduction tree.
                #[target_feature(enable=$isa)]
                fn tile<const M: usize>(x: &[f32], panels: &[Q4Panel], dst: &mut [f32]) {
                    let columns = dst.len() / M;
                    let x = x.as_chunks::<32>().0;
                    let blocks = x.len() / M;
                    for (group, weights) in panels.chunks_exact(blocks).enumerate() {
                        for lane in (0..16).step_by($width) {
                            let mut sums = [$set(0.); M];
                            for (k, w) in weights.iter().enumerate() {
                                if M == 1 {
                                    // AVX-512 consumes all sixteen columns in one pass.
                                    // Fetch eight 320-byte blocks ahead in this worker slice.
                                    // AVX2 revisits the upper half, so on its second pass
                                    // fetch the next panel at the same depth (at most 30 KiB).
                                    let ahead = if $width == 16 {
                                        panels.get(group * blocks + k + 8)
                                    } else if lane != 0 && blocks <= 96 {
                                        panels.get((group + 1) * blocks + k)
                                    } else {
                                        None
                                    };
                                    if let Some(next) = ahead {
                                        for codes in &next.groups {
                                            _mm_prefetch::<_MM_HINT_T0>(codes.as_ptr().cast());
                                        }
                                        _mm_prefetch::<_MM_HINT_T0>(next.scales.as_ptr().cast());
                                    }
                                }
                                // SAFETY: each group spans sixteen 32-bit words. The
                                // offset is 0 or 8 words for AVX2 and 0 for AVX512.
                                let packed = w.groups.each_ref().map(|g| unsafe {
                                    $load(g.as_ptr().add(lane * 4).cast())
                                });
                                let inputs: [&[f32; 32]; M] = std::array::from_fn(|r| &x[r * blocks + k]);
                                // Fold offsets 0+2 and 1+3 early. Each lane uses
                                // the same reduction tree as QuantizedDot.
                                macro_rules! step {
                                    ($i:literal) => {{
                                        let values = packed.map(|word| (
                                            $decode($shr::<{ $i * 8 }>(word)),
                                            $decode($shr::<{ $i * 8 + 4 }>(word)),
                                        ));
                                        // Keep the row loop here. Array::map can outline each
                                        // reduction and spill all eight weight vectors per row.
                                        let mut terms = [$set(0.); M];
                                        for r in 0..M {
                                            let input = inputs[r];
                                            macro_rules! term {
                                                ($g:literal) => {
                                                    $add(
                                                        $mul($set(input[$i + $g * 4]), values[$g].0),
                                                        $mul($set(input[$i + $g * 4 + 16]), values[$g].1),
                                                    )
                                                };
                                            }
                                            terms[r] = $add($add(term!(0), term!(2)), $add(term!(1), term!(3)));
                                        }
                                        terms
                                    }}
                                }
                                let mut even = step!(0);
                                for (acc, t) in even.iter_mut().zip(step!(2)) { *acc = $add(*acc, t); }
                                let mut odd = step!(1);
                                for (acc, t) in odd.iter_mut().zip(step!(3)) { *acc = $add(*acc, t); }
                                // SAFETY: the sixteen scales cover both lane widths.
                                let scale = unsafe { $loadf(w.scales.as_ptr().add(lane)) };
                                for r in 0..M {
                                    let dot = $add(even[r], odd[r]);
                                    sums[r] = $add(sums[r], $mul(dot, scale));
                                }
                            }
                            for (r, &sum) in sums.iter().enumerate() {
                                // SAFETY: the caller validated all complete 16-column panels.
                                unsafe { $store(dst.as_mut_ptr().add(r * columns + group * 16 + lane), sum) };
                            }
                        }
                    }
                }
                match rows {
                    1 => tile::<1>(x, panels, dst),
                    2 => tile::<2>(x, panels, dst),
                    3 => tile::<3>(x, panels, dst),
                    4 => tile::<4>(x, panels, dst),
                    5 if $width == 16 => tile::<5>(x, panels, dst),
                    6 if $width == 16 => tile::<6>(x, panels, dst),
                    7 if $width == 16 => tile::<7>(x, panels, dst),
                    8 if $width == 16 => tile::<8>(x, panels, dst),
                    _ => unreachable!(),
                }
            }
        }
    }
    strict!(
        strict256,
        "avx2",
        8,
        _mm256_loadu_si256,
        _mm256_set1_ps,
        decode256,
        _mm256_srli_epi32,
        _mm256_mul_ps,
        _mm256_add_ps,
        _mm256_loadu_ps,
        _mm256_storeu_ps
    );
    strict!(
        strict512,
        "avx512f",
        16,
        _mm512_loadu_si512,
        _mm512_set1_ps,
        decode512,
        _mm512_srli_epi32,
        _mm512_mul_ps,
        _mm512_add_ps,
        _mm512_loadu_ps,
        _mm512_storeu_ps
    );

    // AVX2 only has 16 vector registers. Put the bit-reversal
    // tree in memory order so a row can consume its inputs sequentially.
    // With five index bits, reversing them puts indices 0,16,8,24,...
    // next to one another without changing any floating-point operation.
    const fn tree_index(j: usize) -> usize {
        j.reverse_bits() >> (usize::BITS - 5)
    }

    // Reverse each five-bit position without a gather. The two halves
    // of a register stay independent throughout the transpose.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn reorder_block(src: &[f32; 32]) -> [f32; 32] {
        let [a, b, c, d] = src
            .as_chunks::<8>()
            .0
            .first_chunk::<4>()
            .unwrap()
            .each_ref()
            .map(|row| {
                // SAFETY: each row contains eight initialized floats.
                unsafe { _mm256_loadu_ps(row.as_ptr()) }
            });
        let ac_lo = _mm256_unpacklo_ps(a, c);
        let bd_lo = _mm256_unpacklo_ps(b, d);
        let ac_hi = _mm256_unpackhi_ps(a, c);
        let bd_hi = _mm256_unpackhi_ps(b, d);
        // Interleave the 0/8/16/24 quadrants, selecting offsets
        // 0, 2, 1, 3 in the order consumed by the reduction tree.
        let vectors = [
            _mm256_shuffle_ps::<0x44>(ac_lo, bd_lo),
            _mm256_shuffle_ps::<0x44>(ac_hi, bd_hi),
            _mm256_shuffle_ps::<0xee>(ac_lo, bd_lo),
            _mm256_shuffle_ps::<0xee>(ac_hi, bd_hi),
        ];
        let mut dst = [0.; 32];
        for (part, v) in dst.as_chunks_mut::<8>().0.iter_mut().zip(vectors) {
            // SAFETY: each part has space for one vector.
            unsafe { _mm256_storeu_ps(part.as_mut_ptr(), v) }
        }
        dst
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn strict256_select(
        x: &[f32],
        a: &[ActivationQ8],
        panels: &[Q4Panel],
        dst: &mut [f32],
        rows: usize,
    ) {
        // Keep the contiguous reorder below 192 KiB per worker.
        // Split deeper projections instead of decoding each output
        // panel once per four rows.
        if rows > 16 && x.len() > rows * 1024 {
            // Work on 1024 input channels at a time. A larger tile still
            // needs only 128 KiB of reorder storage at 32 rows.
            let mut scratch = Vec::new();
            if scratch.try_reserve_exact(rows * 32).is_err() {
                let inner = x.len() / rows;
                let cols = dst.len() / rows;
                // Fall back directly to the allocation-free kernel.
                for (inputs, out) in x.chunks(4 * inner).zip(dst.chunks_mut(4 * cols)) {
                    strict256(inputs, a, panels, out, inputs.len() / inner);
                }
                return;
            }
            scratch.resize(rows * 32, [0.; 32]);
            strict256_sliced::<32>(
                x.as_chunks::<32>().0,
                panels,
                dst,
                rows,
                x.len() / rows / 32,
                &mut scratch,
            );
        } else if rows >= 8 && x.len() > rows * 3072 {
            strict256_deep(x, panels, dst, rows);
        } else {
            strict256_rows(x, a, panels, dst, rows);
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn strict256_rows(
        x: &[f32],
        a: &[ActivationQ8],
        panels: &[Q4Panel],
        dst: &mut [f32],
        rows: usize,
    ) {
        if rows <= 4 {
            return strict256(x, a, panels, dst, rows);
        }
        let inner = x.len() / rows;
        let cols = dst.len() / rows;
        let blocks = inner / 32;
        let values = x.as_chunks::<32>().0;
        let mut reordered = Vec::new();
        if blocks > 96 || reordered.try_reserve_exact(values.len()).is_err() {
            for (inputs, out) in x.chunks(4 * inner).zip(dst.chunks_mut(4 * cols)) {
                strict256(inputs, a, panels, out, inputs.len() / inner);
            }
            return;
        }
        for k in 0..blocks {
            for r in 0..rows {
                let b = &values[r * blocks + k];
                reordered.push(reorder_block(b));
            }
        }
        strict256_blocks::<false>(&reordered, panels, dst, rows, blocks, 0);
    }

    // Keep the 8 KiB stack allocation out of decode and common depths.
    #[target_feature(enable = "avx2")]
    #[inline(never)]
    fn strict256_deep(x: &[f32], panels: &[Q4Panel], dst: &mut [f32], rows: usize) {
        strict256_sliced::<4>(
            x.as_chunks::<32>().0,
            panels,
            dst,
            rows,
            x.len() / rows / 32,
            &mut [[0.; 32]; 16 * 4],
        );
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    fn strict256_sliced<const DEPTH: usize>(
        values: &[[f32; 32]],
        panels: &[Q4Panel],
        dst: &mut [f32],
        rows: usize,
        blocks: usize,
        scratch: &mut [[f32; 32]],
    ) {
        // Reload partial sums only after the first pass. Even a short
        // last pass resumes at the next block in the original order.
        for start in (0..blocks).step_by(DEPTH) {
            let depth = (blocks - start).min(DEPTH);
            for k in 0..depth {
                for r in 0..rows {
                    let block = &values[r * blocks + start + k];
                    scratch[k * rows + r] = reorder_block(block);
                }
            }
            strict256_blocks::<true>(&scratch[..depth * rows], panels, dst, rows, blocks, start);
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn strict256_blocks<const SLICED: bool>(
        reordered: &[[f32; 32]],
        panels: &[Q4Panel],
        dst: &mut [f32],
        rows: usize,
        blocks: usize,
        start: usize,
    ) {
        let cols = dst.len() / rows;
        for (group, weights) in panels.chunks_exact(blocks).enumerate() {
            let weights = if SLICED {
                &weights[start..start + reordered.len() / rows]
            } else {
                weights
            };
            for lane in [0, 8] {
                let mut sums = [_mm256_setzero_ps(); 32];
                if SLICED && start != 0 {
                    for (r, d) in sums[..rows].iter_mut().enumerate() {
                        // SAFETY: the preceding slice wrote all rows and
                        // both halves of this complete 16-column panel.
                        *d = unsafe {
                            _mm256_loadu_ps(dst.as_ptr().add(r * cols + 16 * group + lane))
                        };
                    }
                }
                for (k, w) in weights.iter().enumerate() {
                    let mut codes = [_mm256_setzero_ps(); 32];
                    for (g, part) in w.groups.iter().enumerate() {
                        // SAFETY: each group has sixteen packed words and
                        // lane selects exactly one of its two halves.
                        let packed =
                            unsafe { _mm256_loadu_si256(part.as_ptr().add(lane * 4).cast()) };
                        macro_rules! unpack {
                            ($i:literal) => {{
                                codes[$i + 4 * g] =
                                    decode256(_mm256_srli_epi32::<{ $i * 8 }>(packed));
                                codes[$i + 4 * g + 16] =
                                    decode256(_mm256_srli_epi32::<{ $i * 8 + 4 }>(packed));
                            }};
                        }
                        unpack!(0);
                        unpack!(1);
                        unpack!(2);
                        unpack!(3);
                    }
                    // SAFETY: lane selects eight of the sixteen scales.
                    let scale = unsafe { _mm256_loadu_ps(w.scales.as_ptr().add(lane)) };
                    for r in 0..rows {
                        let input = &reordered[k * rows + r];
                        macro_rules! step {
                            ($i:literal) => {{
                                macro_rules! term {
                                    ($g:literal) => {{
                                        const J: usize = $i + 4 * $g;
                                        _mm256_add_ps(
                                            _mm256_mul_ps(
                                                _mm256_set1_ps(input[tree_index(J)]),
                                                codes[J],
                                            ),
                                            _mm256_mul_ps(
                                                _mm256_set1_ps(input[tree_index(J + 16)]),
                                                codes[J + 16],
                                            ),
                                        )
                                    }};
                                }
                                _mm256_add_ps(
                                    _mm256_add_ps(term!(0), term!(2)),
                                    _mm256_add_ps(term!(1), term!(3)),
                                )
                            }};
                        }
                        let dot = _mm256_add_ps(
                            _mm256_add_ps(step!(0), step!(2)),
                            _mm256_add_ps(step!(1), step!(3)),
                        );
                        sums[r] = _mm256_add_ps(sums[r], _mm256_mul_ps(dot, scale));
                    }
                }
                for (r, &sum) in sums[..rows].iter().enumerate() {
                    // SAFETY: apply validates rows and all full 16-column panels.
                    unsafe {
                        _mm256_storeu_ps(dst.as_mut_ptr().add(r * cols + 16 * group + lane), sum)
                    };
                }
            }
        }
    }

    // Broadcast each quartet of activations once for both halves of a
    // sixteen-column panel. Keep the low and high nibbles in input order.
    // A Q4 code is at most 15 and a signed activation at most 127
    // in magnitude. Eight pair sums stay within 8*2*15*127=30480.
    // Widen once, before adding the two halves and subtracting the
    // per-row zero point. No signed i16 saturation or wrap is possible.
    #[target_feature(enable = "avx2")]
    pub(super) fn q4_avx2(
        _x: &[f32],
        a: &[ActivationQ8],
        panels: &[Q4Panel],
        dst: &mut [f32],
        rows: usize,
    ) {
        #[target_feature(enable = "avx2")]
        fn tile<const M: usize>(a: &[ActivationQ8], panels: &[Q4Panel], dst: &mut [f32]) {
            let blocks = a.len() / M;
            let columns = dst.len() / M;
            let mask = _mm256_set1_epi8(15);
            for (group, weights) in panels.chunks_exact(blocks).enumerate() {
                let mut sums = [[_mm256_setzero_ps(); 2]; M];
                for (k, w) in weights.iter().enumerate() {
                    let input: [_; M] = std::array::from_fn(|r| &a[r * blocks + k]);
                    let mut acc = [[_mm256_setzero_si256(); 2]; M];
                    for (g, codes) in w.groups.iter().enumerate() {
                        // SAFETY: two independent sets of eight packed outputs.
                        let packed: [_; 2] = std::array::from_fn(|j| unsafe {
                            _mm256_loadu_si256(codes.as_ptr().add(j * 32).cast())
                        });
                        let lo = packed.map(|v| _mm256_and_si256(v, mask));
                        let hi = packed.map(|v| _mm256_and_si256(_mm256_srli_epi16::<4>(v), mask));
                        for (v, x) in acc.iter_mut().zip(input) {
                            let words = x.bytes.as_chunks::<4>().0;
                            let broadcast = |i: usize| {
                                _mm256_set1_epi32(i32::from_le_bytes(words[i].map(|v| v as u8)))
                            };
                            let low_input = broadcast(g);
                            let high_input = broadcast(g + 4);
                            for j in 0..2 {
                                let l = _mm256_maddubs_epi16(lo[j], low_input);
                                let h = _mm256_maddubs_epi16(hi[j], high_input);
                                v[j] = _mm256_add_epi16(v[j], _mm256_add_epi16(l, h));
                            }
                        }
                    }
                    // SAFETY: the two half panels have eight scales each.
                    let scale: [_; 2] = std::array::from_fn(|j| unsafe {
                        _mm256_loadu_ps(w.scales.as_ptr().add(j * 8))
                    });
                    for ((sum, v), x) in sums.iter_mut().zip(acc).zip(input) {
                        let correction = _mm256_set1_epi32(x.correction);
                        let xs = _mm256_set1_ps(x.scale);
                        for j in 0..2 {
                            let raw = _mm256_madd_epi16(v[j], _mm256_set1_epi16(1));
                            let dot = _mm256_sub_epi32(raw, correction);
                            let factors = _mm256_mul_ps(scale[j], xs);
                            sum[j] = _mm256_add_ps(
                                sum[j],
                                _mm256_mul_ps(_mm256_cvtepi32_ps(dot), factors),
                            );
                        }
                    }
                }
                for (r, row) in sums.into_iter().enumerate() {
                    for (j, sum) in row.into_iter().enumerate() {
                        // SAFETY: apply checked all rows and columns.
                        unsafe {
                            _mm256_storeu_ps(
                                dst.as_mut_ptr().add(r * columns + group * 16 + j * 8),
                                sum,
                            )
                        };
                    }
                }
            }
        }
        match rows {
            1 => tile::<1>(a, panels, dst),
            2 => tile::<2>(a, panels, dst),
            3 => tile::<3>(a, panels, dst),
            4 => tile::<4>(a, panels, dst),
            _ => unreachable!(),
        }
    }

    macro_rules! vnni {
        ($name:ident,$isa:literal,$width:literal,$load:ident,$set:ident,$seti:ident,
         $shr:ident,$and:ident,$dot:ident,$addi:ident,$cvt:ident,$mul:ident,$add:ident,$loadf:ident,$store:ident) => {
            #[target_feature(enable=$isa)]
            pub(super) fn $name(
                _x: &[f32],
                a: &[ActivationQ8],
                panels: &[Q4Panel],
                dst: &mut [f32],
                rows: usize,
            ) {
                #[target_feature(enable=$isa)]
                fn tile<const M: usize>(a: &[ActivationQ8], panels: &[Q4Panel], dst: &mut [f32]) {
                    let columns = dst.len() / M;
                    let blocks = a.len() / M;
                    let mask = $seti(0x0f0f0f0f);
                    for (group, weights) in panels.chunks_exact(blocks).enumerate() {
                        for lane in (0..16).step_by($width) {
                            let mut sums = [$set(0.); M];
                            for (k, w) in weights.iter().enumerate() {
                                // SAFETY: each load spans 8 or 16 complete output lanes.
                                let scale = unsafe { $loadf(w.scales.as_ptr().add(lane)) };
                                let codes = w.groups.each_ref().map(|g| {
                                    let word = unsafe { $load(g.as_ptr().add(lane * 4).cast()) };
                                    ($and(word, mask), $and($shr::<4>(word), mask))
                                });
                                if M >= 5 {
                                    // Interleave independent integer chains. Reuse each
                                    // unpacked nibble vector across all rows before the next
                                    // pair. Float accumulation still follows block order.
                                    let mut acc = [$seti(0); M];
                                    for (r, v) in acc.iter_mut().enumerate() {
                                        *v = $seti(-a[r * blocks + k].correction);
                                    }
                                    for (g, &(low, high)) in codes.iter().enumerate() {
                                        for (r, v) in acc.iter_mut().enumerate() {
                                            let words = a[r * blocks + k].bytes.as_chunks::<4>().0;
                                            let broadcast = |i: usize| {
                                                $seti(i32::from_le_bytes(words[i].map(|v| v as u8)))
                                            };
                                            *v = $dot(*v, low, broadcast(g));
                                            *v = $dot(*v, high, broadcast(g + 4));
                                        }
                                    }
                                    for (r, sum) in sums.iter_mut().enumerate() {
                                        let factor = $mul(scale, $set(a[r * blocks + k].scale));
                                        *sum = $add(*sum, $mul($cvt(acc[r]), factor));
                                    }
                                    continue;
                                }
                                for (r, sum) in sums.iter_mut().enumerate() {
                                    let x = &a[r * blocks + k];
                                    let words = x.bytes.as_chunks::<4>().0;
                                    let broadcast = |i: usize| {
                                        $seti(i32::from_le_bytes(words[i].map(|v| v as u8)))
                                    };
                                    let mut acc = $seti(-x.correction);
                                    if M == 1 {
                                        // Two independent integer chains for single-token decode.
                                        // Both stay within 32 * 127 * (15 + 8) before conversion.
                                        let mut upper = $seti(0);
                                        for (g, &(low, high)) in codes.iter().enumerate() {
                                            acc = $dot(acc, low, broadcast(g));
                                            upper = $dot(upper, high, broadcast(g + 4));
                                        }
                                        acc = $addi(acc, upper);
                                    } else {
                                        for (g, &(low, high)) in codes.iter().enumerate() {
                                            acc = $dot(acc, low, broadcast(g));
                                            acc = $dot(acc, high, broadcast(g + 4));
                                        }
                                    }
                                    *sum = $add(*sum, $mul($cvt(acc), $mul(scale, $set(x.scale))));
                                }
                            }
                            for (r, &sum) in sums.iter().enumerate() {
                                // SAFETY: complete row and complete output panel.
                                unsafe {
                                    $store(
                                        dst.as_mut_ptr().add(r * columns + group * 16 + lane),
                                        sum,
                                    )
                                };
                            }
                        }
                    }
                }
                match rows {
                    1 => tile::<1>(a, panels, dst),
                    2 => tile::<2>(a, panels, dst),
                    3 => tile::<3>(a, panels, dst),
                    4 => tile::<4>(a, panels, dst),
                    5 if $width == 16 => tile::<5>(a, panels, dst),
                    6 if $width == 16 => tile::<6>(a, panels, dst),
                    7 if $width == 16 => tile::<7>(a, panels, dst),
                    8 if $width == 16 => tile::<8>(a, panels, dst),
                    _ => unreachable!(),
                }
            }
        };
    }
    vnni!(
        dot256,
        "avx2,avxvnni",
        8,
        _mm256_loadu_si256,
        _mm256_set1_ps,
        _mm256_set1_epi32,
        _mm256_srli_epi32,
        _mm256_and_si256,
        _mm256_dpbusd_avx_epi32,
        _mm256_add_epi32,
        _mm256_cvtepi32_ps,
        _mm256_mul_ps,
        _mm256_add_ps,
        _mm256_loadu_ps,
        _mm256_storeu_ps
    );
    vnni!(
        dot512,
        "avx512f,avx512vnni",
        16,
        _mm512_loadu_si512,
        _mm512_set1_ps,
        _mm512_set1_epi32,
        _mm512_srli_epi32,
        _mm512_and_si512,
        _mm512_dpbusd_epi32,
        _mm512_add_epi32,
        _mm512_cvtepi32_ps,
        _mm512_mul_ps,
        _mm512_add_ps,
        _mm512_loadu_ps,
        _mm512_storeu_ps
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_decode_keeps_signed_extremes_and_stays_in_each_worker_slice() {
        for isa in [SimdIsa::Avx2, SimdIsa::Avx512] {
            let Some(kernel) = PanelKernel::select_q8(isa) else {
                continue;
            };
            for blocks in [1, 2, 3, 4, 5, 7, 8, 9, 32, 96] {
                let panels: Vec<_> = (0..3 * blocks)
                    .map(|p| Q8Panel {
                        groups: std::array::from_fn(|g| {
                            std::array::from_fn(|i| match (i / 4) % 4 {
                                0 => 0,
                                1 => 255,
                                2 => {
                                    if g % 2 == 0 {
                                        255
                                    } else {
                                        0
                                    }
                                }
                                _ => (p * 53 + g * 89 + i * 71) as u8,
                            })
                        }),
                        scales: std::array::from_fn(|i| ((p * 16 + i) as f32 - 77.) / 113.),
                    })
                    .collect();
                let x: Vec<f32> = (0..blocks * 32)
                    .map(|i| match i / 32 {
                        0 => -127.,
                        1 => 127.,
                        2 => 0.,
                        _ => (i * 59 % 255) as f32 - 127.,
                    })
                    .collect();
                let acts: Vec<_> = x
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .map(|row| ActivationQ8::quantize(row).unwrap())
                    .collect();
                let mut out = [f32::NAN; 48];
                for (dst, weights) in out.chunks_mut(32).zip(panels.chunks(2 * blocks)) {
                    kernel.apply(&x, &acts, weights, dst, 1);
                }
                for (i, &v) in out.iter().enumerate() {
                    let lane = i % 16;
                    let mut expected = 0f32;
                    for (k, act) in acts.iter().enumerate() {
                        let w = &panels[i / 16 * blocks + k];
                        let dot: i32 = act
                            .bytes
                            .iter()
                            .enumerate()
                            .map(|(d, &a)| {
                                let code = w.groups[d / 4][lane * 4 + d % 4];
                                (i32::from(code) - 128) * i32::from(a)
                            })
                            .sum();
                        expected += dot as f32 * (act.scale * w.scales[lane]);
                    }
                    assert_eq!(
                        v.to_bits(),
                        expected.to_bits(),
                        "{isa:?} blocks={blocks} col={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn q4_avx2_and_vnni_tiles_match_signed_scalar_products_and_block_order() {
        let panels: Vec<_> = (0..6)
            .map(|p| Q4Panel {
                groups: std::array::from_fn(|g| {
                    std::array::from_fn(|i| (i * 23 + g * 71 + p * 53) as u8)
                }),
                scales: std::array::from_fn(|i| ((p * 16 + i) as f32 - 45.) / 53.),
            })
            .collect();
        let x: Vec<_> = (0..24 * 32)
            .map(|i| match i / 32 {
                0 => -127.,
                1 => 127.,
                2 => 0.,
                _ => (i * 11 % 253) as f32 - 126.,
            })
            .collect();
        let input: Vec<_> = x
            .as_chunks::<32>()
            .0
            .iter()
            .map(|v| ActivationQ8::quantize(v).unwrap())
            .collect();
        for (isa, kernel) in [
            ("avx2", PanelKernel::q4_avx2()),
            ("avx-vnni", PanelKernel::select(SimdIsa::Avx2, true)),
            ("avx512-vnni", PanelKernel::select(SimdIsa::Avx512, true)),
        ] {
            let Some(kernel) = kernel else {
                continue;
            };
            let max_rows = if kernel.lanes == 16 { 8 } else { 4 };
            for rows in 1..=max_rows {
                let mut out = vec![f32::NAN; rows * 32];
                kernel.apply(&x[..rows * 96], &input[..rows * 3], &panels, &mut out, rows);
                for (i, value) in out.iter().enumerate() {
                    let mut expected = 0.;
                    for k in 0..3 {
                        let act = &input[i / 32 * 3 + k];
                        let w = &panels[i % 32 / 16 * 3 + k];
                        let lane = i % 16;
                        let dot: i32 = (0..32)
                            .map(|d| {
                                let byte = w.groups[d % 16 / 4][lane * 4 + d % 4];
                                let code = if d < 16 { byte & 15 } else { byte >> 4 };
                                (i32::from(code) - 8) * i32::from(act.bytes[d])
                            })
                            .sum();
                        expected += dot as f32 * (w.scales[lane] * act.scale);
                    }
                    assert_eq!(
                        expected.to_bits(),
                        value.to_bits(),
                        "{isa:?} row count {rows}, index {i}"
                    );
                }
            }
        }
    }

    #[test]
    fn avx2_q4_pair_accumulators_reach_both_extremes_without_saturation() {
        let Some(kernel) = PanelKernel::q4_avx2() else {
            return;
        };
        let panel = Q4Panel {
            groups: [[0xff; 64]; 4],
            scales: [1.; 16],
        };
        let values = [127., -127., 0., 127.];
        let x: Vec<_> = values.iter().flat_map(|&v| [v; 32]).collect();
        let a = values.map(|v| ActivationQ8::quantize(&[v; 32]).unwrap());
        let mut out = [0.; 64];
        kernel.apply(&x, &a, &[panel], &mut out, 4);
        for (row, v) in out.as_chunks::<16>().0.iter().zip(values) {
            assert_eq!(*row, [v * 7. * 32.; 16]);
        }
    }

    #[test]
    fn avx2_q4_halves_keep_independent_scales_and_codes_across_blocks() {
        let Some(kernel) = PanelKernel::q4_avx2() else {
            return;
        };
        // In each half, alternate full positive and negative contributions.
        // Use unequal scales so swapping halves in either block is observable.
        let panels = [false, true].map(|flip| Q4Panel {
            groups: [std::array::from_fn(|i| if (i < 32) ^ flip { 0xff } else { 0 }); 4],
            scales: std::array::from_fn(|i| if i < 8 { 2. } else { -3. }),
        });
        let x: Vec<_> = [127., -127., -127., 127., 0., 0., 127., 127.]
            .into_iter()
            .flat_map(|v| [v; 32])
            .collect();
        let a: Vec<_> = x
            .as_chunks::<32>()
            .0
            .iter()
            .map(|v| ActivationQ8::quantize(v).unwrap())
            .collect();
        for rows in 1..=4 {
            let mut out = vec![f32::NAN; 16 * rows];
            kernel.apply(&x[..64 * rows], &a[..2 * rows], &panels, &mut out, rows);
            for (r, row) in out.as_chunks::<16>().0.iter().enumerate() {
                let (a, b) = (x[64 * r], x[64 * r + 32]);
                assert_eq!(&row[..8], &[32. * 2. * (7. * a - 8. * b); 8]);
                assert_eq!(&row[8..], &[-32. * 3. * (-8. * a + 7. * b); 8]);
            }
        }
    }

    #[test]
    fn vnni_tail_selection_only_emits_supported_q4_shapes() {
        // Exercise scheduling even on builders without native VNNI.
        let wide = PanelKernel::<4> {
            run: |_, _, _, _, _| unreachable!(),
            quantized: true,
            lanes: 16,
        };
        let narrow = PanelKernel { lanes: 8, ..wide };
        let q8 = PanelKernel::<8> {
            run: |_, _, _, _, _| unreachable!(),
            quantized: true,
            lanes: 16,
        };
        for depth in [1024, 2048, 3072] {
            for threads in [1, 2] {
                for rows in 1..=128 {
                    let tile = wide.tile_rows_for_depth(rows, threads, depth);
                    let full = rows.is_multiple_of(8) && rows >= 8 * threads;
                    let has_tail_kernel = if threads == 1 { rows >= 8 } else { rows >= 24 };
                    let expected = match (threads, rows) {
                        (2, 37..=39 | 53..=55 | 69..=70) => 7,
                        _ if full || has_tail_kernel => 8,
                        _ => 4,
                    };
                    assert_eq!(tile, expected, "{rows} rows, {threads} workers");
                    assert_eq!(narrow.tile_rows_for_depth(rows, threads, depth), 4);
                    assert_eq!(
                        q8.tile_rows_for_depth(rows, threads, depth),
                        q8.tile_rows(rows, threads)
                    );
                }
                for rows in 25..=31 {
                    assert_eq!(wide.tile_rows_for_depth(rows, threads, depth), 8);
                    assert_eq!(wide.tile_rows(rows, threads), 4);
                    assert_eq!(wide.tile_rows_for_depth(rows, 3, depth), 4);
                }
            }
            assert_eq!(wide.tile_rows_for_depth(10, 1, depth), 8);
            assert_eq!(wide.tile_rows_for_depth(10, 2, depth), 4);
            assert_eq!(wide.tile_rows_for_depth(16, 2, depth), 8);
            assert_eq!(wide.tile_rows_for_depth(18, 2, depth), 4);
            assert_eq!(wide.tile_rows_for_depth(24, 2, depth), 8);
        }
        for depth in [992, 1056, 2016, 2080, 3040, 3104, 4096] {
            for rows in 25..=31 {
                assert_eq!(wide.tile_rows_for_depth(rows, 1, depth), 4);
            }
        }
    }

    #[test]
    fn strict_tiles_balance_workers_without_changing_decode_or_vnni() {
        let Some(kernel) = PanelKernel::select(SimdIsa::Avx2, false) else {
            return;
        };
        for (rows, threads, tile) in [
            (1, 1, 4),
            (7, 1, 4),
            (8, 1, 8),
            (8, 2, 4),
            (26, 2, 13),
            (26, 1, 13),
            (128, 2, 16),
        ] {
            assert_eq!(kernel.tile_rows(rows, threads), tile);
        }
        for (rows, threads, tile) in [
            (1, 1, 4),
            (23, 1, 12),
            (26, 1, 26),
            (26, 2, 13),
            (48, 2, 24),
            (63, 2, 32),
            (65, 2, 17),
            (128, 1, 32),
            (128, 2, 32),
            (128, 4, 16),
        ] {
            assert_eq!(kernel.tile_rows_for_depth(rows, threads, 1024), tile);
        }
        for rows in 1..=256 {
            for threads in 1..=16 {
                let tile = kernel.tile_rows(rows, threads);
                for depth in [992, 1056, 2016, 2080, 3040, 3104, 4096] {
                    assert_eq!(kernel.tile_rows_for_depth(rows, threads, depth), tile);
                }
                let expanded = kernel.tile_rows_for_depth(rows, threads, 1024);
                assert_eq!(kernel.tile_rows_for_depth(rows, threads, 2048), expanded);
                assert_eq!(kernel.tile_rows_for_depth(rows, threads, 3072), expanded);
                assert!(expanded == tile || (threads <= 2 && (17..=32).contains(&expanded)));
                assert!(expanded == 4 || rows.div_ceil(expanded) >= threads);
                assert!((4..=16).contains(&tile));
                assert!(tile == 4 || rows.div_ceil(tile) >= threads);
            }
        }
        if let Some(wide) = PanelKernel::select(SimdIsa::Avx512, false) {
            if wide.lanes == 16 {
                for (rows, threads, expected) in [
                    (1, 1, 4),
                    (5, 1, 5),
                    (8, 2, 4),
                    (10, 2, 4),
                    (13, 1, 7),
                    (26, 1, 7),
                    (15, 2, 4),
                    (16, 2, 8),
                    (17, 2, 5),
                    (24, 2, 6),
                    (26, 2, 7),
                    (32, 2, 8),
                    (34, 2, 6),
                    (48, 2, 8),
                    (49, 2, 4),
                    (63, 2, 4),
                    (64, 2, 8),
                    (95, 3, 4),
                    (96, 3, 8),
                    (128, 2, 8),
                ] {
                    assert_eq!(wide.tile_rows(rows, threads), expected);
                    for depth in [1024, 2048, 3072] {
                        assert_eq!(wide.tile_rows_for_depth(rows, threads, depth), expected);
                    }
                }
                for rows in 1usize..=256 {
                    for threads in 1..=16 {
                        let tile = wide.tile_rows(rows, threads);
                        assert!((4..=8).contains(&tile));
                        assert!(tile == 4 || rows.div_ceil(tile) >= threads);
                    }
                }
            }
        }
        if let Some(dynamic) = PanelKernel::select(SimdIsa::Avx2, true) {
            assert_eq!(dynamic.tile_rows(128, 2), 4);
            for depth in [1024, 2048, 3072] {
                assert_eq!(dynamic.tile_rows_for_depth(128, 2, depth), 4);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_reorder_preserves_every_lane_and_float_bit() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut input = std::array::from_fn(|j| f32::from_bits(0x7fc0_0000 | j as u32));
        input[..8].copy_from_slice(&[
            0.,
            -0.,
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN,
        ]);
        for _ in 0..32 {
            // SAFETY: AVX2 was detected on this host.
            let got = unsafe { x86::reorder_block(&input) };
            for (j, value) in got.iter().enumerate() {
                let source = j.reverse_bits() >> (usize::BITS - 5);
                assert_eq!(value.to_bits(), input[source].to_bits(), "lane {j}");
            }
            input.rotate_left(1);
        }
    }

    #[test]
    fn strict_panels_keep_the_ordered_tree_with_cancellation_across_blocks() {
        for blocks in [1, 5, 7, 8, 9, 32, 64] {
            check_ordered_panels(blocks);
        }
    }

    #[test]
    fn strict_panels_resume_across_depth_slices_and_all_final_block_counts() {
        // Last contiguous reorder, then one, two, three and four
        // blocks in the final slice. Exercise common wider FFN inputs too.
        for blocks in [96, 97, 98, 99, 100, 128, 344] {
            check_ordered_panels(blocks);
        }
    }

    #[test]
    fn wide_avx2_tiles_reject_unbounded_reorders() {
        let Some(kernel) = PanelKernel::select(SimdIsa::Avx2, false) else {
            return;
        };
        for blocks in [31, 33, 63, 65, 95, 97] {
            let panels = vec![
                Q4Panel {
                    groups: [[0; 64]; 4],
                    scales: [1.; 16]
                };
                blocks
            ];
            let x = vec![0.; 17 * blocks * 32];
            assert!(std::panic::catch_unwind(|| {
                kernel.apply(&x, &[], &panels, &mut [0.; 17 * 16], 17);
            })
            .is_err());
        }
    }

    fn check_ordered_panels(blocks: usize) {
        let mut seed = 571u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        let panels = (0..3 * blocks)
            .map(|_| Q4Panel {
                groups: std::array::from_fn(|_| std::array::from_fn(|_| (next() >> 24) as u8)),
                scales: std::array::from_fn(|_| next() as i32 as f32 / 1.7e10),
            })
            .collect::<Vec<_>>();
        let max_rows = if matches!(blocks, 32 | 64 | 96) {
            32
        } else {
            16
        };
        let input: Vec<_> = (0..max_rows * 32 * blocks)
            .map(|i| next() as i32 as f32 * [1e-10, 1e-14, 1e-6, 1e-11][i % 4])
            .collect();
        let mut expected = Vec::new();
        for row in input.chunks_exact(32 * blocks) {
            for weights in panels.chunks_exact(blocks) {
                for lane in 0..16 {
                    let mut sum = 0.;
                    for (x, w) in row.as_chunks::<32>().0.iter().zip(weights) {
                        let mut products: [f32; 32] = std::array::from_fn(|i| {
                            let byte = w.groups[i % 16 / 4][4 * lane + i % 4];
                            let code = if i < 16 { byte & 15 } else { byte >> 4 };
                            x[i] * (f32::from(code) - 8.)
                        });
                        for width in [16, 8, 4, 2, 1] {
                            for i in 0..width {
                                products[i] += products[i + width];
                            }
                        }
                        sum += products[0] * w.scales[lane];
                    }
                    expected.push(sum.to_bits());
                }
            }
        }
        for isa in [SimdIsa::Avx2, SimdIsa::Avx512] {
            let Some(kernel) = PanelKernel::select(isa, false) else {
                continue;
            };
            // Match a two-worker decode split. The second worker has a
            // single panel. Only AVX-512 can prefetch within that panel.
            let mut split = [f32::NAN; 48];
            for (worker, dst) in split.chunks_mut(32).enumerate() {
                let offset = worker * 2 * blocks;
                let count = dst.len() / 16 * blocks;
                kernel.apply(
                    &input[..32 * blocks],
                    &[],
                    &panels[offset..offset + count],
                    dst,
                    1,
                );
            }
            assert_eq!(&split.map(f32::to_bits), &expected[..48]);
            for rows in 1..=if kernel.lanes == 8 { max_rows } else { 8 } {
                let mut out = vec![f32::NAN; rows * 48];
                kernel.apply(&input[..rows * blocks * 32], &[], &panels, &mut out, rows);
                for (i, v) in out.into_iter().enumerate() {
                    assert_eq!(
                        v.to_bits(),
                        expected[i],
                        "{isa:?} blocks={blocks} rows={rows} index={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn strict_nibbles_match_integer_subtraction_at_every_offset_and_tile_height() {
        let panel = Q4Panel {
            groups: std::array::from_fn(|g| {
                std::array::from_fn(|i| {
                    let code = ((i / 4 + g * 4 + i % 4) % 16) as u8;
                    code | ((15 - code) << 4)
                })
            }),
            scales: std::array::from_fn(|i| if i % 2 == 0 { -0.125 } else { 0.5 }),
        };
        for isa in [SimdIsa::Avx2, SimdIsa::Avx512] {
            let Some(kernel) = PanelKernel::select(isa, false) else {
                continue;
            };
            for rows in 1..=if kernel.lanes == 8 { 16 } else { 8 } {
                for start in 0..32 {
                    let mut inputs = vec![0.; 32 * rows];
                    for r in 0..rows {
                        inputs[r * 32 + (start + r) % 32] = 1.;
                    }
                    let mut out = vec![f32::NAN; 16 * rows];
                    kernel.apply(&inputs, &[], std::slice::from_ref(&panel), &mut out, rows);
                    for (r, row) in out.as_chunks::<16>().0.iter().enumerate() {
                        let d = (start + r) % 32;
                        for (lane, actual) in row.iter().enumerate() {
                            let raw = ((lane + d) % 16) as i32;
                            let code = if d < 16 { raw } else { 15 - raw };
                            let expected = 0.0 + (code - 8) as f32 * panel.scales[lane];
                            assert_eq!(
                                actual.to_bits(),
                                expected.to_bits(),
                                "{isa:?} {r} {lane} {d}"
                            );
                        }
                    }
                }
            }
        }
    }
}
