//! CPU matrix and quantized block helpers.

use quantinfer_core::{
    PackedQuantizedTensor4, QuantizedTensor, QuantizedTensor4, Shape, Tensor, Q4_0_BLOCK_SIZE,
    Q8_0_BLOCK_SIZE,
};
#[cfg(feature = "simd")]
use quantinfer_core::{Q4_0Block, Q8_0Block};
#[cfg(test)]
use quantinfer_core::{
    QuantizedTensorQ4K, QuantizedTensorQ5K, QuantizedTensorQ6K, Q4_K_BLOCK_SIZE,
};
use quantinfer_kernel::{KernelError, Result};
use rayon::prelude::*;

use super::config::CpuScalar;
#[cfg(feature = "simd")]
use quantinfer_backend_cpu_simd::KRows32;

#[cfg(feature = "simd")]
type KProduct<W> = fn(&KRows32, &[W]) -> [f32; 32];

/// Canonical 32-product tree for Q4/Q8 output rows. Scale is applied after
/// reduction, matching the x86 SIMD paths. Blocks accumulate in input order.
fn quantized_block_dot<T: Copy>(
    input: &[f32; 32],
    codes: &[T; 32],
    scale: f32,
    convert: impl Fn(T) -> f32,
) -> f32 {
    let mut products: [f32; 32] = std::array::from_fn(|i| input[i] * convert(codes[i]));
    for value in &mut products[..16] {
        *value += 0.0;
    }
    for width in [16, 8, 4, 2, 1] {
        for i in 0..width {
            products[i] += products[i + width];
        }
    }
    products[0] * scale
}

thread_local! {
    // Count completed tiles on the submitting thread, outside the Rayon hot loop.
    static QUAD_AFFINE_GEMV: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static PAIRED_Q4_K_GEMV: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static AVX2_AFFINE_ROWS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static K_COLUMN_SPLITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static PAIRED_K_ROWS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static ORDERED_K_TILE_ROWS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static K_PANEL_ROWS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static COMPACT_GROUPS:std::cell::Cell<u64>=const {std::cell::Cell::new(0)};
    static ROW_GEMV: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static F32_PANELS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static FUSED_PROJECTIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static FLOAT_PROJECTIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static AVX2_Q4_PANELS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static SHORT_Q4_PANELS: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
    static STRICT_WIDE_PANELS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static GGML_PANELS: std::cell::Cell<(u64,u64)> = const { std::cell::Cell::new((0,0)) };
    static AMX_PANELS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static Q4_GEMV: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static TIED_HEAD: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static F32_GEMV: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static Q4_TILES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(feature = "simd")]
pub(crate) struct PanelInput<'a> {
    rows: usize,
    inner: usize,
    left: &'a [f32],
    activations: Vec<quantinfer_backend_cpu_simd::ActivationQ8>,
    parallel: bool,
}

impl CpuScalar {
    /// Balanced compact QKV or gate/up groups completed on this thread.
    pub fn compact_row_groups() -> u64 {
        COMPACT_GROUPS.get()
    }

    #[cfg(feature = "simd")]
    pub(crate) fn record_compact_group(projections: usize) {
        COMPACT_GROUPS.set(COMPACT_GROUPS.get().wrapping_add(1));
        ROW_GEMV.set(ROW_GEMV.get().wrapping_add(projections as u64));
    }

    /// Completed projections with resident 16-column F32 panels.
    pub fn f32_panel_calls() -> u64 {
        F32_PANELS.get()
    }

    /// Completed single-row SIMD products with F32 or compact weights.
    pub fn row_gemv_calls() -> u64 {
        ROW_GEMV.get()
    }

    /// Subset of tiled float projections which used explicit FMA.
    pub fn fused_projection_calls() -> u64 {
        FUSED_PROJECTIONS.get()
    }

    /// Completed F32 or compact tiled projections on the calling thread.
    pub fn float_projection_calls() -> u64 {
        FLOAT_PROJECTIONS.get()
    }

    /// Number of complete 16-row AMX panels on this submitting thread.
    pub fn amx_panels() -> u64 {
        AMX_PANELS.get()
    }

    /// Successful single-row SIMD calls (native Q4, shared F32).
    pub fn gemv_calls() -> (u64, u64) {
        (Q4_GEMV.get(), F32_GEMV.get())
    }

    /// Number of native packed Q4_0 SIMD 4x32 tiles completed on this caller
    /// thread, including work delegated to the pool. Use deltas for profiling.
    pub fn packed_q4_tile_count() -> u64 {
        Q4_TILES.get()
    }

    /// Successful calls using the lossless shared embedding layout.
    pub fn tied_head_calls() -> u64 {
        TIED_HEAD.get()
    }

    #[cfg(feature = "simd")]
    pub(crate) fn matmul_tied_head(
        &self,
        x: &[f32],
        panels: &[u16],
        rows: usize,
        hidden: usize,
        vocab: usize,
        kernel: quantinfer_backend_cpu_simd::TiedHead,
    ) -> Result<Tensor> {
        use quantinfer_core::TIED_PANEL;
        let len = rows
            .checked_mul(vocab)
            .ok_or_else(|| KernelError::InvalidInput("tied head output overflow".into()))?;
        let mut output = vec![0.; len];
        let threads = self.effective_threads();
        let stride = vocab.div_ceil(threads).div_ceil(TIED_PANEL) * TIED_PANEL;
        let parallel = threads > 1 && panels.len() >= 32768;
        // Usually distribute groups of four rows. For a single small
        // batch, two workers can split the vocabulary instead. Each panel
        // is then read by just one worker for all requests in the batch.
        let split_batch = parallel && threads == 2 && (2..=4).contains(&rows) && stride < vocab;
        let share_rows = rows >= 2 && rows.div_ceil(4) >= threads;
        let tile = ((share_rows || split_batch) && hidden >= 64)
            .then(|| {
                self.float_isa().and_then(|isa| {
                    quantinfer_backend_cpu_simd::FloatTile::compact(
                        isa,
                        quantinfer_core::DType::BF16,
                    )
                })
            })
            .flatten();
        let group_rows = if tile.is_some() { 4 } else { 1 };
        let compute = |(i, dst): (usize, &mut [f32])| {
            let start = i * group_rows * hidden;
            let count = dst.len() / vocab;
            let left = &x[start..start + count * hidden];
            if let Some(tile) = tile.filter(|_| count > 1) {
                let project = |weights: &[u16], mut outputs: [&mut [f32]; 4]| {
                    let mut block = [0.; 4 * TIED_PANEL];
                    let block = &mut block[..count * TIED_PANEL];
                    for (j, panel) in weights.chunks_exact(hidden * TIED_PANEL).enumerate() {
                        tile.apply(left, panel, block, hidden, TIED_PANEL);
                        let base = j * TIED_PANEL;
                        for (row, lanes) in
                            outputs.iter_mut().zip(block.as_chunks::<TIED_PANEL>().0)
                        {
                            row[base..base + TIED_PANEL].copy_from_slice(lanes);
                        }
                    }
                };
                let mut first: [&mut [f32]; 4] = Default::default();
                if split_batch {
                    let mut second: [&mut [f32]; 4] = Default::default();
                    for (r, out) in dst.chunks_exact_mut(vocab).enumerate() {
                        (first[r], second[r]) = out.split_at_mut(stride);
                    }
                    let (lo, hi) = panels.split_at(stride * hidden);
                    rayon::join(|| project(lo, first), || project(hi, second));
                } else {
                    for (r, out) in dst.chunks_exact_mut(vocab).enumerate() {
                        first[r] = out;
                    }
                    project(panels, first);
                }
            } else if parallel && stride < vocab && rows < threads {
                dst.par_chunks_mut(stride).enumerate().for_each(|(j, out)| {
                    let base = j * stride * hidden;
                    kernel.apply(left, &panels[base..base + out.len() * hidden], out);
                });
            } else {
                kernel.apply(left, panels, dst);
            }
        };
        if parallel {
            Self::pool_for(threads)?.install(|| {
                output
                    .par_chunks_mut(group_rows * vocab)
                    .enumerate()
                    .for_each(compute)
            });
        } else {
            output
                .chunks_mut(group_rows * vocab)
                .enumerate()
                .for_each(compute);
        }
        TIED_HEAD.set(TIED_HEAD.get().wrapping_add(1));
        Ok(Tensor::from_f32(vec![rows, vocab], output)?)
    }

    pub(crate) fn matmul_shared_transpose(
        &self,
        lhs: &[f32],
        rhs: &[f32],
        rows: usize,
        inner: usize,
        outputs: usize,
    ) -> Result<Tensor> {
        let elements = rows.checked_mul(outputs).ok_or_else(|| {
            KernelError::InvalidInput("matmul output size overflows usize".into())
        })?;
        let mut result = vec![0.0; elements];
        #[cfg(feature = "simd")]
        if rows == 1
            && inner >= 128
            && inner.is_multiple_of(8)
            && outputs >= 8
            && outputs.is_multiple_of(8)
            && matches!(
                self.config.isa.effective(),
                super::CpuIsa::Avx2 | super::CpuIsa::Avx512
            )
            && super::CpuIsa::Avx2.effective() == super::CpuIsa::Avx2
        {
            let threads = self.effective_threads();
            let chunk = outputs.div_ceil(threads).div_ceil(8) * 8;
            let compute = |(group, dst): (usize, &mut [f32])| {
                let start = group * chunk * inner;
                assert!(quantinfer_backend_cpu_simd::shared_f32_gemv(
                    lhs,
                    &rhs[start..start + dst.len() * inner],
                    dst
                ));
            };
            if chunk < outputs && rhs.len() >= 32768 {
                Self::pool_for(threads)?
                    .install(|| result.par_chunks_mut(chunk).enumerate().for_each(compute));
            } else {
                compute((0, &mut result));
            }
            F32_GEMV.set(F32_GEMV.get().wrapping_add(1));
            return Ok(Tensor::from_f32(vec![rows, outputs], result)?);
        }
        let compute = |start: usize, result: &mut [f32]| {
            let mut local = 0;
            while local < result.len() {
                let index = start + local;
                let row = index / outputs;
                let column = index % outputs;
                let count = (outputs - column).min(result.len() - local).min(4);
                let left = &lhs[row * inner..(row + 1) * inner];
                if count == 4 {
                    let a = &rhs[column * inner..(column + 1) * inner];
                    let b = &rhs[(column + 1) * inner..(column + 2) * inner];
                    let c = &rhs[(column + 2) * inner..(column + 3) * inner];
                    let d = &rhs[(column + 3) * inner..(column + 4) * inner];
                    let mut sums = [0.0; 4];
                    // Four independent reductions hide add latency while retaining
                    // each output's original inner-dimension arithmetic order.
                    for k in 0..inner {
                        sums[0] += left[k] * a[k];
                        sums[1] += left[k] * b[k];
                        sums[2] += left[k] * c[k];
                        sums[3] += left[k] * d[k];
                    }
                    result[local..local + 4].copy_from_slice(&sums);
                } else {
                    for output in 0..count {
                        let mut sum = 0.0;
                        for (&left, &right) in left
                            .iter()
                            .zip(&rhs[(column + output) * inner..(column + output + 1) * inner])
                        {
                            sum += left * right;
                        }
                        result[local + output] = sum;
                    }
                }
                local += count;
            }
        };
        let threads = self.effective_threads();
        if threads == 1 || elements.saturating_mul(inner) < 32_768 {
            compute(0, &mut result);
        } else {
            let chunk = elements.div_ceil(threads);
            Self::pool_for(threads)?.install(|| {
                result
                    .par_chunks_mut(chunk)
                    .enumerate()
                    .for_each(|(group, result)| compute(group * chunk, result))
            });
        }
        Ok(Tensor::from_f32(vec![rows, outputs], result)?)
    }

    /// Completed Q4_0 projections using AVX2 pairwise integer products.
    pub fn avx2_q4_panel_calls() -> u64 {
        AVX2_Q4_PANELS.get()
    }

    /// Short strict Q4_0 projections partitioned by weight and by output column.
    pub fn short_q4_panel_calls() -> (u64, u64) {
        SHORT_Q4_PANELS.get()
    }

    /// Subset of strict Q4_0 panel calls that ran the 16-lane AVX-512 kernel.
    pub fn strict_wide_q4_panel_calls() -> u64 {
        STRICT_WIDE_PANELS.get()
    }

    /// Successful strict and VNNI output-panel calls on this submitting thread.
    pub fn ggml_panel_calls() -> (u64, u64) {
        GGML_PANELS.get()
    }

    #[cfg(feature = "simd")]
    fn quantize_q8(&self, left: &[f32]) -> Result<Vec<quantinfer_backend_cpu_simd::ActivationQ8>> {
        use quantinfer_backend_cpu_simd::ActivationQ8;
        self.float_isa()
            .and_then(|isa| ActivationQ8::quantize_blocks(isa, left.as_chunks::<32>().0))
            .ok_or_else(|| {
                KernelError::InvalidInput("invalid or unrepresentable Q8 activation".into())
            })
    }

    #[cfg(feature = "simd")]
    pub(crate) fn panel_kernel(&self) -> Option<quantinfer_backend_cpu_simd::PanelKernel> {
        use super::config::CpuIsa;
        use quantinfer_backend_cpu_simd::{PanelKernel, SimdIsa};
        let isa = match self.config.isa.effective() {
            CpuIsa::Avx2 => SimdIsa::Avx2,
            CpuIsa::Avx512 => SimdIsa::Avx512,
            _ => return None,
        };
        if self.q8_dot.is_some_and(|dot| !dot.uses_vnni()) {
            return PanelKernel::q4_avx2();
        }
        PanelKernel::select(isa, self.q8_dot.is_some())
    }

    #[cfg(feature = "simd")]
    pub(crate) fn matmul_panels(
        &self,
        lhs: &Tensor,
        weights: &[&quantinfer_core::Q4OutputPanels],
    ) -> Result<Vec<Tensor>> {
        let Some(kernel) = self.panel_kernel() else {
            return weights
                .iter()
                .map(|w| self.matmul_packed_q4(lhs, &w.output_rows()?, true))
                .collect();
        };
        if weights.is_empty() {
            return Ok(vec![]);
        }
        let input = self.panel_input(lhs, weights, kernel)?;
        #[cfg(all(feature = "amx", target_os = "linux", target_arch = "x86_64"))]
        if self.q8_dot.is_some_and(|dot| dot.uses_vnni())
            && input.rows >= 16
            && input.rows.is_multiple_of(16)
            && quantinfer_backend_cpu_simd::amx_int8_available()
        {
            if let Some(outputs) = self.amx_group(
                &input,
                weights,
                quantinfer_backend_cpu_simd::amx_output_panel,
            )? {
                let panels = (input.rows / 16) as u64 * outputs.len() as u64;
                AMX_PANELS.set(AMX_PANELS.get().wrapping_add(panels));
                return Ok(outputs);
            }
        }
        let outputs = self.project_panels(input, weights, kernel)?;
        let (strict, vnni) = GGML_PANELS.get();
        let n = outputs.len() as u64;
        match self.q8_dot {
            None => {
                GGML_PANELS.set((strict.wrapping_add(n), vnni));
                if kernel.lanes == 16 {
                    STRICT_WIDE_PANELS.set(STRICT_WIDE_PANELS.get().wrapping_add(n));
                }
            }
            Some(dot) if dot.uses_vnni() => GGML_PANELS.set((strict, vnni.wrapping_add(n))),
            Some(_) => AVX2_Q4_PANELS.set(AVX2_Q4_PANELS.get().wrapping_add(n)),
        }
        Ok(outputs)
    }

    // If a worker cannot acquire tile permission, discard all partial
    // projections. The VNNI retry reuses the same validated Q8 inputs.
    #[cfg(all(feature = "amx", target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn amx_group(
        &self,
        input: &PanelInput<'_>,
        weights: &[&quantinfer_core::Q4OutputPanels],
        run: impl Fn(
                &[quantinfer_backend_cpu_simd::ActivationQ8],
                &[quantinfer_core::Q4Panel],
                &mut [f32],
            ) -> bool
            + Sync,
    ) -> Result<Option<Vec<Tensor>>> {
        let stride = 16 * (input.inner / 32);
        let project = |&weight: &&quantinfer_core::Q4OutputPanels| -> Result<Option<Tensor>> {
            let columns = weight.shape().dims()[1];
            let mut result = vec![0.; input.rows * columns];
            let tile = |(index, dst): (usize, &mut [f32])| {
                let start = index * stride;
                run(
                    &input.activations[start..start + stride],
                    weight.panels(),
                    dst,
                )
            };
            let ok = if input.parallel && input.rows > 16 {
                result.par_chunks_mut(16 * columns).enumerate().all(tile)
            } else {
                result.chunks_mut(16 * columns).enumerate().all(tile)
            };
            if !ok {
                return Ok(None);
            }
            Ok(Some(Tensor::from_f32(vec![input.rows, columns], result)?))
        };
        // Collecting into Option rejects the group if any tile declined.
        if input.parallel && (input.rows > 16 || weights.len() > 1) {
            Self::pool_for(self.effective_threads())?
                .install(|| weights.par_iter().map(project).collect())
        } else {
            weights.iter().map(project).collect()
        }
    }

    #[cfg(feature = "simd")]
    pub(crate) fn panel_input<'a, const G: usize>(
        &self,
        lhs: &'a Tensor,
        weights: &[&quantinfer_core::OutputPanels<G>],
        kernel: quantinfer_backend_cpu_simd::PanelKernel<G>,
    ) -> Result<PanelInput<'a>> {
        let (rows, inner) = self.expect_matrix(lhs, "lhs")?;
        let mut work = 0usize;
        for weight in weights {
            let shape = weight.shape().dims();
            if shape[0] != inner {
                return Err(KernelError::InvalidInput(
                    "projection panel dimensions do not align".into(),
                ));
            }
            let elements = rows.checked_mul(shape[1]).ok_or_else(|| {
                KernelError::InvalidInput("matmul output size overflows usize".into())
            })?;
            work = work.saturating_add(elements.saturating_mul(inner));
        }
        let left = self.f32_values(lhs, "lhs")?;
        let activations = if kernel.quantizes_input() {
            self.quantize_q8(left)?
        } else {
            vec![]
        };
        Ok(PanelInput {
            rows,
            inner,
            left,
            activations,
            parallel: self.effective_threads() > 1 && work >= 32768,
        })
    }

    #[cfg(feature = "simd")]
    pub(crate) fn project_panels<const G: usize>(
        &self,
        input: PanelInput<'_>,
        weights: &[&quantinfer_core::OutputPanels<G>],
        kernel: quantinfer_backend_cpu_simd::PanelKernel<G>,
    ) -> Result<Vec<Tensor>> {
        let PanelInput {
            rows,
            inner,
            left,
            activations,
            parallel,
        } = input;
        let blocks = inner / 32;
        let threads = self.effective_threads();
        // Give each worker a full input tile on short Qwen3 prompts. Q and
        // K+V have equal widths, as do gate/up and the final K/V pair.
        let short = G == 4
            && !kernel.quantizes_input()
            && parallel
            && threads == 2
            && match self.config.isa.effective() {
                super::config::CpuIsa::Avx2 => matches!(rows, 8..=16 | 24..=32),
                super::config::CpuIsa::Avx512 => (5..=15).contains(&rows),
                _ => false,
            };
        let by_weight = short
            && inner == 1024
            && match weights {
                [a, b] => matches!(a.shape().dims()[1], 1024 | 3072) && a.shape() == b.shape(),
                [q, k, v] => {
                    q.shape().dims()[1] == 2048
                        && k.shape().dims()[1] == 1024
                        && k.shape() == v.shape()
                }
                _ => false,
            };
        if short
            && matches!(inner, 2048 | 3072)
            && weights.len() == 1
            && weights[0].shape().dims()[1] == 1024
        {
            // O and down each have 1024 columns. Each worker writes 512.
            let tile = kernel.tile_rows_for_depth(rows, 1, inner);
            let panels = weights[0].panels();
            let halves = panels.split_at(panels.len() / 2);
            let project = |right: bool, out: &mut [f32]| {
                let w = if right { halves.1 } else { halves.0 };
                for (x, y) in left.chunks(tile * inner).zip(out.chunks_mut(tile * 512)) {
                    kernel.apply(x, &[], w, y, x.len() / inner);
                }
            };
            if let Some((result, ())) = Self::column_halves(rows, 1024, project)? {
                let output = Tensor::from_f32(vec![rows, 1024], result)?;
                let (groups, splits) = SHORT_Q4_PANELS.get();
                SHORT_Q4_PANELS.set((groups, splits.wrapping_add(1)));
                return Ok(vec![output]);
            }
        }
        let tile = kernel.tile_rows_for_depth(rows, if by_weight { 1 } else { threads }, inner);
        // The pool and quantized inputs are shared across all projections.
        // Group and output partitioning both run inside the bounded pool.
        let project = |&weight: &&quantinfer_core::OutputPanels<G>| -> Result<Tensor> {
            let columns = weight.shape().dims()[1];
            let panels = weight.panels();
            let mut result = vec![0.; rows * columns];
            if parallel && rows == 1 && columns >= 32 {
                // In a two-worker strict Q4 GEMV, give each worker two
                // contiguous ranges. Either can finish the other half of
                // a busy worker's range. Keep at least 16 panels per full
                // chunk to amortize prefetch and scheduling.
                let tasks = if G == 4
                    && !kernel.quantizes_input()
                    && threads == 2
                    && (1024..=3072).contains(&inner)
                    && (1024..=3072).contains(&columns)
                {
                    4
                } else {
                    threads
                };
                let chunk = columns.div_ceil(tasks).div_ceil(16) * 16;
                result
                    .par_chunks_mut(chunk)
                    .enumerate()
                    .for_each(|(i, dst)| {
                        let first = i * (chunk / 16) * blocks;
                        let end = first + dst.len() / 16 * blocks;
                        kernel.apply(left, &activations, &panels[first..end], dst, 1)
                    });
            } else {
                let compute = |(i, dst): (usize, &mut [f32])| {
                    let r = dst.len() / columns;
                    let first = i * tile;
                    let x = &left[first * inner..(first + r) * inner];
                    let a = if activations.is_empty() {
                        &[][..]
                    } else {
                        &activations[first * blocks..(first + r) * blocks]
                    };
                    kernel.apply(x, a, panels, dst, r);
                };
                if parallel && rows > tile && !by_weight {
                    result
                        .par_chunks_mut(tile * columns)
                        .enumerate()
                        .for_each(compute);
                } else {
                    result
                        .chunks_mut(tile * columns)
                        .enumerate()
                        .for_each(compute);
                }
            }
            Ok(Tensor::from_f32(vec![rows, columns], result)?)
        };
        let outputs = if parallel && (rows == 1 || rows > tile || weights.len() > 1) {
            Self::pool_for(threads)?.install(|| {
                if let [one] = weights {
                    Ok(vec![project(one)?])
                } else {
                    weights.par_iter().map(project).collect::<Result<Vec<_>>>()
                }
            })?
        } else {
            weights.iter().map(project).collect::<Result<Vec<_>>>()?
        };
        if by_weight {
            let (groups, splits) = SHORT_Q4_PANELS.get();
            SHORT_Q4_PANELS.set((groups.wrapping_add(outputs.len() as u64), splits));
        }
        Ok(outputs)
    }

    pub(crate) fn matmul_packed_q4(
        &self,
        lhs: &Tensor,
        rhs: &PackedQuantizedTensor4,
        output_rows: bool,
    ) -> Result<Tensor> {
        let (rows, inner) = self.expect_matrix(lhs, "lhs")?;
        let &[input, columns] = rhs.shape().dims() else {
            return Err(KernelError::InvalidInput(
                "packed Q4_0 weight must be rank 2".into(),
            ));
        };
        if input != inner || (output_rows && !inner.is_multiple_of(32)) {
            return Err(KernelError::InvalidInput(
                "packed Q4_0 dimensions do not align".into(),
            ));
        }
        let left = self.f32_values(lhs, "lhs")?;
        let blocks = rhs.blocks();
        if output_rows {
            let row_blocks = inner / 32;
            #[cfg(feature = "simd")]
            if let Some(dot) = self.q8_dot {
                let activations = self.quantize_q8(left)?;
                #[cfg(all(feature = "amx", target_os = "linux", target_arch = "x86_64"))]
                if dot.uses_vnni()
                    && rows >= 16
                    && rows.is_multiple_of(16)
                    && columns > 0
                    && columns.is_multiple_of(16)
                    && quantinfer_backend_cpu_simd::amx_int8_available()
                {
                    let elements = rows.checked_mul(columns).ok_or_else(|| {
                        KernelError::InvalidInput("matmul output size overflows usize".into())
                    })?;
                    let mut result = vec![0.; elements];
                    let panel = |(tile, dst): (usize, &mut [f32])| {
                        let start = tile * 16 * row_blocks;
                        quantinfer_backend_cpu_simd::amx_panel(
                            &activations[start..start + 16 * row_blocks],
                            blocks,
                            dst,
                        )
                    };
                    let threads = self.effective_threads();
                    let complete = if rows > 16 && threads > 1 {
                        Self::pool_for(threads)?
                            .install(|| result.par_chunks_mut(16 * columns).enumerate().all(panel))
                    } else {
                        result.chunks_mut(16 * columns).enumerate().all(panel)
                    };
                    if complete {
                        AMX_PANELS.set(AMX_PANELS.get().wrapping_add((rows / 16) as u64));
                        return Ok(Tensor::from_f32(vec![rows, columns], result)?);
                    }
                    // A worker lacked tile permission. Discard any partial output
                    // and use the same quantized blocks for the full VNNI call.
                }
                return self.map_outputs(rows, inner, columns, |row, col| {
                    Ok(dot.apply(
                        &activations[row * row_blocks..(row + 1) * row_blocks],
                        &blocks[col * row_blocks..(col + 1) * row_blocks],
                    ))
                });
            }
            #[cfg(feature = "simd")]
            let dot = self.config.isa.quantized_dot();
            return self.output_rows_with(left, rows, inner, columns, |left, column| {
                let mut sum = 0.0;
                for (left, block) in left
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .zip(&blocks[column * row_blocks..(column + 1) * row_blocks])
                {
                    #[cfg(feature = "simd")]
                    if let Some(kernel) = dot {
                        sum += kernel.q4(left, block.scale, &block.unpack_values());
                        continue;
                    }
                    sum += quantized_block_dot(left, &block.unpack_values(), block.scale, |code| {
                        f32::from(code) - 8.0
                    });
                }
                Ok(sum)
            });
        }
        let value = |index: usize| {
            let block = &blocks[index / 32];
            Ok(block.scale * (f32::from(block.code(index % 32)) - 8.0))
        };
        #[cfg(feature = "simd")]
        if let Some(kernel) = self.config.isa.quantized_add() {
            if rows == 1 && inner > 0 && columns > 0 && columns.is_multiple_of(32) {
                use quantinfer_backend_cpu_simd::{PackedQ4Gemv, SimdIsa};
                let isa = match self.config.isa {
                    super::CpuIsa::Avx512 => SimdIsa::Avx512,
                    _ => SimdIsa::Avx2,
                };
                if let Some(gemv) = PackedQ4Gemv::for_isa(isa) {
                    let mut result = vec![0.; columns];
                    let threads = self.effective_threads();
                    let tile = columns.div_ceil(threads).div_ceil(32).min(32) * 32;
                    let compute = |(group, dst): (usize, &mut [f32])| {
                        gemv.apply(left, blocks, columns / 32, group * (tile / 32), dst)
                    };
                    if threads > 1 && tile < columns && blocks.len() >= 1024 {
                        Self::pool_for(threads)?
                            .install(|| result.par_chunks_mut(tile).enumerate().for_each(compute));
                    } else {
                        compute((0, &mut result));
                    }
                    Q4_GEMV.set(Q4_GEMV.get().wrapping_add(1));
                    return Ok(Tensor::from_f32(vec![1, columns], result)?);
                }
            }
            if rows >= 4 && columns.is_multiple_of(32) && inner > 0 && columns > 0 {
                if let Some(tile) = self.config.isa.packed_q4_rows() {
                    return self.packed_q4_tiles(left, rhs, rows, kernel, tile);
                }
            }
            let output = self.matmul_rows_blocks(
                left,
                rows,
                inner,
                columns,
                |output, index, left| {
                    let block = &blocks[index];
                    kernel.q4(output, left, block.scale, &block.unpack_values());
                },
                value,
            )?;
            return Ok(Tensor::from_f32(vec![rows, columns], output)?);
        }
        Ok(Tensor::from_f32(
            vec![rows, columns],
            self.matmul_rows_blocks(
                left,
                rows,
                inner,
                columns,
                |output, index, left| {
                    let block = &blocks[index];
                    for (output, code) in output.iter_mut().zip(block.unpack_values()) {
                        *output += left * (block.scale * (f32::from(code) - 8.0));
                    }
                },
                value,
            )?,
        )?)
    }

    #[cfg(feature = "simd")]
    fn packed_q4_tiles(
        &self,
        left: &[f32],
        rhs: &PackedQuantizedTensor4,
        rows: usize,
        kernel: quantinfer_backend_cpu_simd::QuantizedAdd,
        tile: quantinfer_backend_cpu_simd::PackedQ4Rows,
    ) -> Result<Tensor> {
        // The caller validated the matrix and selected complete 32-column blocks.
        let inner = rhs.shape().dims()[0];
        let columns = rhs.shape().dims()[1];
        let blocks = rhs.blocks();
        let elements = rows.checked_mul(columns).ok_or_else(|| {
            KernelError::InvalidInput("matmul output size overflows usize".into())
        })?;
        let mut output = vec![0.; elements];
        let compute = |(group, result): (usize, &mut [f32])| {
            let first = group * 4 * inner;
            if result.len() == 4 * columns {
                tile.apply(&left[first..first + 4 * inner], blocks, result);
                return;
            }
            // The last one to three rows keep the single-row kernel.
            for (row, result) in result.chunks_exact_mut(columns).enumerate() {
                let input = &left[first + row * inner..first + (row + 1) * inner];
                for (&factor, weights) in input.iter().zip(blocks.chunks_exact(columns / 32)) {
                    for (dst, block) in result.as_chunks_mut::<32>().0.iter_mut().zip(weights) {
                        kernel.q4(dst, factor, block.scale, &block.unpack_values());
                    }
                }
            }
        };
        let threads = self.effective_threads();
        if threads > 1 && rows > 4 && elements.saturating_mul(inner) >= 32_768 {
            Self::pool_for(threads)?.install(|| {
                output
                    .par_chunks_mut(4 * columns)
                    .enumerate()
                    .for_each(compute)
            });
        } else {
            output.chunks_mut(4 * columns).enumerate().for_each(compute);
        }
        Q4_TILES.set(
            Q4_TILES
                .get()
                .wrapping_add(((rows / 4) * (columns / 32)) as u64),
        );
        Ok(Tensor::from_f32(vec![rows, columns], output)?)
    }

    pub(crate) fn matmul_rows_with<F>(
        &self,
        lhs_values: &[f32],
        rows: usize,
        inner: usize,
        columns: usize,
        value: F,
    ) -> Result<Vec<f32>>
    where
        F: Fn(usize) -> Result<f32> + Sync + Send,
    {
        #[cfg(feature = "simd")]
        if let Some(kernel) = self.config.isa.scaled_add() {
            return self.matmul_rows_accumulate(
                lhs_values,
                rows,
                inner,
                columns,
                |output, index, left, start| {
                    let mut decoded = [0.0; 256];
                    for (column, weight) in decoded[..output.len()].iter_mut().enumerate() {
                        *weight = value(index * columns + start + column)?;
                    }
                    kernel.apply(output, &decoded[..output.len()], left);
                    Ok(())
                },
            );
        }
        self.matmul_rows_accumulate(
            lhs_values,
            rows,
            inner,
            columns,
            |output, index, left, column_start| {
                let rhs_offset = index * columns + column_start;
                for (column, result) in output.iter_mut().enumerate() {
                    *result += left * value(rhs_offset + column)?;
                }
                Ok(())
            },
        )
    }

    pub(crate) fn matmul_rows_blocks<F, V>(
        &self,
        lhs: &[f32],
        rows: usize,
        inner: usize,
        columns: usize,
        block: F,
        value: V,
    ) -> Result<Vec<f32>>
    where
        F: Fn(&mut [f32; 32], usize, f32) + Sync,
        V: Fn(usize) -> Result<f32> + Sync,
    {
        self.matmul_rows_accumulate(
            lhs,
            rows,
            inner,
            columns,
            |mut output, index, left, start| {
                let mut offset = index * columns + start;
                // Non-multiple-of-32 output widths and channel tails remain valid.
                while !offset.is_multiple_of(32) && !output.is_empty() {
                    output[0] += left * value(offset)?;
                    offset += 1;
                    output = &mut output[1..];
                }
                while output.len() >= 32 {
                    let (head, tail) = output.split_at_mut(32);
                    block(
                        head.try_into().expect("32 output channels"),
                        offset / 32,
                        left,
                    );
                    offset += 32;
                    output = tail;
                }
                for (local, result) in output.iter_mut().enumerate() {
                    *result += left * value(offset + local)?;
                }
                Ok(())
            },
        )
    }

    // For native K layouts each block is one contiguous group of
    // output channels. Decode a bounded 16 x 256 window once and reuse
    // it across a row tile without rounding or regrouping the K sum.
    #[cfg(feature = "simd")]
    fn native_k_window(
        kernel: quantinfer_backend_cpu_simd::FloatTile<f32>,
        lhs: &[f32],
        dst: &mut [f32],
        inner: usize,
        columns: usize,
        decode: &impl Fn(usize, &mut [f32; 256]),
    ) {
        const WINDOW: usize = 16;
        let rows = dst.len() / columns;
        // At most 33 KiB of temporary storage per active worker.
        debug_assert!((1..=16).contains(&rows));
        let mut weights = [[0.; 256]; WINDOW];
        let mut left = [0.; 16 * WINDOW];
        let mut sums = [0.; 16 * 256];
        let sums = &mut sums[..rows * 256];
        for panel in 0..columns / 256 {
            sums.fill(0.);
            for start in (0..inner).step_by(WINDOW) {
                let count = WINDOW.min(inner - start);
                for (k, w) in weights[..count].iter_mut().enumerate() {
                    decode((start + k) * (columns / 256) + panel, w);
                }
                for (src, row) in lhs.chunks_exact(inner).zip(left.chunks_exact_mut(count)) {
                    row.copy_from_slice(&src[start..start + count]);
                }
                kernel.apply(
                    &left[..rows * count],
                    weights[..count].as_flattened(),
                    sums,
                    count,
                    256,
                );
            }
            for (row, src) in dst.chunks_exact_mut(columns).zip(sums.as_chunks::<256>().0) {
                row[panel * 256..][..256].copy_from_slice(src);
            }
        }
    }

    pub(crate) fn matmul_rows_k<F>(
        &self,
        lhs: &[f32],
        rows: usize,
        inner: usize,
        columns: usize,
        decode: F,
    ) -> Result<Vec<f32>>
    where
        F: Fn(usize, &mut [f32; 256]) + Sync,
    {
        // Native K blocks span 256 output channels. Share an expanded block
        // between consecutive query rows, keeping the K reduction in order.
        if rows >= 2 && columns != 0 && columns.is_multiple_of(256) {
            let len = rows
                .checked_mul(columns)
                .ok_or_else(|| KernelError::InvalidInput("K output size overflow".into()))?;
            let mut out = vec![0.; len];
            let threads = self.effective_threads();
            let tile = rows.div_ceil(threads).min(8);
            #[cfg(feature = "simd")]
            let window = (inner >= 64 && rows.div_ceil(threads) >= 8)
                .then(|| {
                    self.float_isa()
                        .and_then(quantinfer_backend_cpu_simd::FloatTile::continuing)
                })
                .flatten();
            #[cfg(feature = "simd")]
            let tile = if window.is_some() {
                rows.div_ceil(threads).min(16)
            } else {
                tile
            };
            #[cfg(feature = "simd")]
            let scaled = self.config.isa.scaled_add();
            let compute = |(group, dst): (usize, &mut [f32])| {
                let first = group * tile;
                #[cfg(feature = "simd")]
                if let Some(kernel) = window {
                    let start = first * inner;
                    return Self::native_k_window(
                        kernel,
                        &lhs[start..start + (dst.len() / columns) * inner],
                        dst,
                        inner,
                        columns,
                        &decode,
                    );
                }
                let mut decoded = [0.; 256];
                for col in 0..columns / 256 {
                    let start = col * 256;
                    for k in 0..inner {
                        decode(k * (columns / 256) + col, &mut decoded);
                        for (r, row) in dst.chunks_exact_mut(columns).enumerate() {
                            let factor = lhs[(first + r) * inner + k];
                            let panel = &mut row[start..start + 256];
                            #[cfg(feature = "simd")]
                            if let Some(kernel) = scaled {
                                kernel.apply(panel, &decoded, factor);
                                continue;
                            }
                            for (value, w) in panel.iter_mut().zip(&decoded) {
                                *value += factor * w;
                            }
                        }
                    }
                }
            };
            if threads > 1 && len.saturating_mul(inner) >= 32768 {
                Self::pool_for(threads)?.install(|| {
                    out.par_chunks_mut(tile * columns)
                        .enumerate()
                        .for_each(compute)
                });
            } else {
                out.chunks_mut(tile * columns).enumerate().for_each(compute);
            }
            return Ok(out);
        }
        self.matmul_rows_accumulate(
            lhs,
            rows,
            inner,
            columns,
            |mut output, index, left, start| {
                let mut offset = index * columns + start;
                while !output.is_empty() {
                    let mut decoded = [0.0; 256];
                    decode(offset / 256, &mut decoded);
                    let local = offset % 256;
                    let count = output.len().min(256 - local);
                    let (head, tail) = output.split_at_mut(count);
                    let weights = &decoded[local..local + count];
                    #[cfg(feature = "simd")]
                    if let Some(kernel) = self.config.isa.scaled_add() {
                        kernel.apply(head, weights, left);
                    } else {
                        for (result, &weight) in head.iter_mut().zip(weights) {
                            *result += left * weight;
                        }
                    }
                    #[cfg(not(feature = "simd"))]
                    for (result, &weight) in head.iter_mut().zip(weights) {
                        *result += left * weight;
                    }
                    output = tail;
                    offset += count;
                }
                Ok(())
            },
        )
    }

    pub(crate) fn matmul_rows_accumulate<F>(
        &self,
        lhs_values: &[f32],
        rows: usize,
        inner: usize,
        columns: usize,
        accumulate: F,
    ) -> Result<Vec<f32>>
    where
        F: Fn(&mut [f32], usize, f32, usize) -> Result<()> + Sync,
    {
        if columns == 0 {
            return Err(KernelError::InvalidInput(
                "matmul output must have at least one column".to_owned(),
            ));
        }
        let output_elements = rows.checked_mul(columns).ok_or_else(|| {
            KernelError::InvalidInput("matmul output size overflows usize".to_owned())
        })?;
        let mut output = vec![0.0; output_elements];
        let compute_group = |first_row: usize, output: &mut [f32]| -> Result<()> {
            // Keep a small output tile in cache, reusing each RHS row across
            // four input rows. Each output retains the scalar reduction order.
            for (group, output) in output.chunks_mut(columns.saturating_mul(4)).enumerate() {
                let first = first_row + group * 4;
                for start in (0..columns).step_by(256) {
                    let end = (start + 256).min(columns);
                    for index in 0..inner {
                        for (row, output) in output.chunks_mut(columns).enumerate() {
                            accumulate(
                                &mut output[start..end],
                                index,
                                lhs_values[(first + row) * inner + index],
                                start,
                            )?;
                        }
                    }
                }
            }
            Ok(())
        };
        let threads = self.effective_threads();
        let channel_tile = columns
            .div_ceil(threads)
            .div_ceil(32)
            .saturating_mul(32)
            .min(256);
        if threads == 1 || output_elements.saturating_mul(inner) < 32_768 {
            compute_group(0, &mut output)?;
        } else {
            Self::pool_for(threads)?.install(|| -> Result<()> {
                if rows >= threads {
                    let group_rows = rows.div_ceil(threads);
                    output
                        .par_chunks_mut(group_rows * columns)
                        .enumerate()
                        .try_for_each(|(group, output)| compute_group(group * group_rows, output))
                } else {
                    // Decode has one input row: partition its output channels.
                    output
                        .par_chunks_mut(columns)
                        .enumerate()
                        .try_for_each(|(row, output)| {
                            output
                                .par_chunks_mut(channel_tile)
                                .enumerate()
                                .try_for_each(|(tile, output)| {
                                    for index in 0..inner {
                                        accumulate(
                                            output,
                                            index,
                                            lhs_values[row * inner + index],
                                            tile * channel_tile,
                                        )?;
                                    }
                                    Ok(())
                                })
                        })
                }
            })?;
        }
        Ok(output)
    }

    fn output_rows_with<F>(
        &self,
        lhs: &[f32],
        rows: usize,
        inner: usize,
        outputs: usize,
        dot: F,
    ) -> Result<Tensor>
    where
        F: Fn(&[f32], usize) -> Result<f32> + Sync,
    {
        self.map_outputs(rows, inner, outputs, |row, col| {
            dot(&lhs[row * inner..(row + 1) * inner], col)
        })
    }

    #[cfg(feature = "simd")]
    pub(crate) fn integer_rows<const BLOCK: usize, A: Sync, W: Sync>(
        &self,
        lhs: &Tensor,
        shape: &Shape,
        weights: &[W],
        quantize: impl FnOnce(quantinfer_backend_cpu_simd::SimdIsa, &[[f32; BLOCK]]) -> Option<Vec<A>>,
        dot: impl Fn(&[A], &[W]) -> f32 + Sync,
        four: impl Fn(&[A], &[W]) -> [f32; 4] + Sync,
    ) -> Result<Tensor> {
        let input = self.prepare_integer(lhs, quantize)?;
        let run = || input.project(shape, weights, &dot, &four, None);
        if input.threads > 1
            && weights
                .len()
                .saturating_mul(BLOCK)
                .saturating_mul(input.rows)
                >= 32768
        {
            Self::pool_for(input.threads)?.install(run)
        } else {
            run()
        }
    }

    #[cfg(feature = "simd")]
    fn prepare_integer<const BLOCK: usize, A>(
        &self,
        lhs: &Tensor,
        quantize: impl FnOnce(quantinfer_backend_cpu_simd::SimdIsa, &[[f32; BLOCK]]) -> Option<Vec<A>>,
    ) -> Result<IntegerInput<A>> {
        let (rows, inner) = self.expect_matrix(lhs, "lhs")?;
        if inner == 0 || !inner.is_multiple_of(BLOCK) {
            return Err(KernelError::InvalidInput(
                "invalid integer projection dimensions".into(),
            ));
        }
        let blocks = self.f32_values(lhs, "lhs")?.as_chunks::<BLOCK>().0;
        let x = self
            .float_isa()
            .and_then(|isa| quantize(isa, blocks))
            .ok_or_else(|| {
                KernelError::InvalidInput("invalid or unrepresentable integer activation".into())
            })?;

        Ok(IntegerInput {
            rows,
            inner,
            stride: inner / BLOCK,
            threads: self.effective_threads(),
            x,
        })
    }

    /// Successful 64-column AVX-512 Q4_K or Q5_K projections on this thread.
    pub fn quad_affine_gemv_calls() -> u64 {
        QUAD_AFFINE_GEMV.get()
    }

    #[cfg(feature = "simd")]
    pub(crate) fn record_quad_affine_gemv(count: usize) {
        QUAD_AFFINE_GEMV.set(QUAD_AFFINE_GEMV.get().wrapping_add(count as u64));
    }

    /// Successful 32-column AVX2 Q4_K single-row projections on this thread.
    pub fn paired_q4_k_gemv_calls() -> u64 {
        PAIRED_Q4_K_GEMV.get()
    }

    #[cfg(feature = "simd")]
    pub(crate) fn record_paired_q4_k_gemv(count: usize) {
        PAIRED_Q4_K_GEMV.set(PAIRED_Q4_K_GEMV.get().wrapping_add(count as u64));
    }

    /// Strict Q4_K and Q5_K rows processed by the AVX2 output-column kernel.
    pub fn avx2_affine_rows() -> u64 {
        AVX2_AFFINE_ROWS.get()
    }

    /// Strict K projections completed by two workers splitting the output columns.
    pub fn k_column_splits() -> u64 {
        K_COLUMN_SPLITS.get()
    }

    /// Actual rows accumulated in paired K panels, counted once across column halves.
    pub fn paired_k_rows() -> u64 {
        PAIRED_K_ROWS.get()
    }

    /// Strict K projection rows completed by SIMD tiles, excluding padding and scalar tails.
    pub fn ordered_k_tile_rows() -> u64 {
        ORDERED_K_TILE_ROWS.get()
    }

    /// Completed real output rows across K panel projections, excluding padding.
    pub fn k_panel_rows() -> u64 {
        K_PANEL_ROWS.get()
    }

    #[cfg(feature = "simd")]
    pub(crate) fn use_k_panel(&self, lhs: &Tensor) -> bool {
        // Keep the additional packed input below 512 KiB per group.
        // A single nearly full tile can split columns between two workers.
        // Larger chunks still need one complete row tile per worker.
        let &[rows, 1024 | 2048 | 3072] = lhs.shape().dims() else {
            return false;
        };
        let threads = self.effective_threads();
        let full = (32..=128).contains(&rows) && rows.is_multiple_of(32) && rows / 32 >= threads;
        let short = (24..=32).contains(&rows) && threads <= 2;
        (full || short) && self.integer_dot.is_some()
    }

    #[cfg(feature = "simd")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn k_group<T: Sync, W: Sync, const N: usize>(
        &self,
        lhs: &Tensor,
        weights: &[&T],
        view: fn(&T) -> (&Shape, &[W]),
        quantize: impl FnOnce(
            quantinfer_backend_cpu_simd::SimdIsa,
            &[[f32; 256]],
        ) -> Option<Vec<quantinfer_backend_cpu_simd::ActivationQ8K<N>>>,
        dot: impl Fn(&[quantinfer_backend_cpu_simd::ActivationQ8K<N>], &[W]) -> f32 + Sync,
        four: impl Fn(&[quantinfer_backend_cpu_simd::ActivationQ8K<N>], &[W]) -> [f32; 4] + Sync,
        wide: KProduct<W>,
    ) -> Result<Vec<Tensor>> {
        if weights.is_empty() {
            return Ok(Vec::new());
        }
        let input = self.prepare_integer(lhs, quantize)?;
        // Share both the input quantization and the interleaved lanes
        // across QKV or gate/up. Allocation failure keeps the four-row path.
        let panels: Option<Vec<_>> = if self.use_k_panel(lhs) {
            self.integer_dot.and_then(|isa| {
                input
                    .x
                    .chunks(32 * input.stride)
                    .map(|rows| KRows32::pack_rows(isa, rows, input.stride))
                    .collect()
            })
        } else {
            None
        };
        let project = |&w: &&T| {
            let (shape, blocks) = view(w);
            input.project(
                shape,
                blocks,
                &dot,
                &four,
                panels.as_deref().map(|v| (v, wide)),
            )
        };
        // Run all matrices and their subdivisions in the same bounded pool.
        let completed: Vec<Tensor> = if input.threads > 1 {
            Self::pool_for(input.threads)?
                .install(|| weights.par_iter().map(project).collect::<Result<_>>())?
        } else {
            weights.iter().map(project).collect::<Result<_>>()?
        };
        if panels.is_some() {
            let rows = (input.rows as u64).wrapping_mul(completed.len() as u64);
            K_PANEL_ROWS.set(K_PANEL_ROWS.get().wrapping_add(rows));
        }
        Ok(completed)
    }

    fn map_outputs<F>(&self, rows: usize, inner: usize, outputs: usize, dot: F) -> Result<Tensor>
    where
        F: Fn(usize, usize) -> Result<f32> + Sync,
    {
        let elements = rows.checked_mul(outputs).ok_or_else(|| {
            KernelError::InvalidInput("matmul output size overflows usize".into())
        })?;
        let mut result = vec![0.0; elements];
        let compute = |start: usize, result: &mut [f32]| -> Result<()> {
            for (local, value) in result.iter_mut().enumerate() {
                let index = start + local;
                let row = index / outputs;
                *value = dot(row, index % outputs)?;
            }
            Ok(())
        };
        let threads = self.effective_threads();
        if threads == 1 || elements.saturating_mul(inner) < 32_768 {
            compute(0, &mut result)?;
        } else {
            let chunk = elements.div_ceil(threads);
            Self::pool_for(threads)?.install(|| {
                result
                    .par_chunks_mut(chunk)
                    .enumerate()
                    .try_for_each(|(group, result)| compute(group * chunk, result))
            })?;
        }
        Ok(Tensor::from_f32(vec![rows, outputs], result)?)
    }

    #[cfg(feature = "simd")]
    pub(crate) fn float_rows<T: Sync>(
        &self,
        x: &[f32],
        w: &[T],
        rows: usize,
        k: usize,
        n: usize,
        tile: quantinfer_backend_cpu_simd::FloatTile<T>,
    ) -> Result<Vec<f32>> {
        let elements = rows
            .checked_mul(n)
            .ok_or_else(|| KernelError::InvalidInput("floating output size overflow".into()))?;
        let mut y = vec![0.; elements];
        let threads = self.effective_threads();
        // Reuse a K slice across adjacent register tiles, keeping at least
        // one job per worker. Small matrices retain four-row scheduling.
        let block = match (k, rows / threads) {
            (64.., 32..) => 32,
            // One worker can reuse each weight slice for the entire
            // short prompt, including the rows beyond the first sixteen.
            (64.., 16..=31) if threads == 1 => rows,
            (64.., 16..) => 16,
            // Balance short prompts across workers. Eight rows share a
            // weight pass. A 26-row prompt uses two 13-row jobs on two CPUs.
            (64.., 8..) if tile.minimum_group_rows() == 8 => rows.div_ceil(threads),
            _ => 4,
        };
        let compute = |(i, out): (usize, &mut [f32])| {
            let start = i * block * k;
            tile.apply(&x[start..start + (out.len() / n) * k], w, out, k, n);
        };
        let chunk = block.saturating_mul(n);
        if threads > 1 && rows > block && elements.saturating_mul(k) >= 32768 {
            Self::pool_for(threads)?
                .install(|| y.par_chunks_mut(chunk).enumerate().for_each(compute));
        } else {
            y.chunks_mut(chunk).enumerate().for_each(compute);
        }
        if self.float_prefill == super::config::FloatPrefill::Fused && rows >= 8 {
            FUSED_PROJECTIONS.set(FUSED_PROJECTIONS.get().wrapping_add(1));
        }
        FLOAT_PROJECTIONS.set(FLOAT_PROJECTIONS.get().wrapping_add(1));
        Ok(y)
    }

    #[cfg(feature = "simd")]
    pub(crate) fn stream_row<T: Sync + Copy>(
        &self,
        input: &[f32],
        weights: &[T],
        columns: usize,
        kernel: quantinfer_backend_cpu_simd::RowGemv<T>,
    ) -> Result<Vec<f32>> {
        // Keep each output slice within 16 KiB. On Qwen3 this
        // streams the whole row in one job per physical worker.
        let threads = self.effective_threads();
        let width = columns.div_ceil(threads).min(4096).next_multiple_of(32);
        let mut y = vec![0.; columns];
        let compute = |(i, out): (usize, &mut [f32])| {
            if threads > 1 && size_of::<T>() == 2 {
                // Vec may straddle a shared cache line at a job boundary. Keep
                // the repeated compact updates private until the final copy.
                #[repr(align(64))]
                struct Scratch([f32; 4096]);
                let mut scratch = Scratch([0.; 4096]);
                let dst = &mut scratch.0[..out.len()];
                kernel.accumulate(input, weights, dst, columns, i * width);
                out.copy_from_slice(dst);
            } else {
                kernel.accumulate(input, weights, out, columns, i * width);
            }
        };
        if threads > 1 {
            Self::pool_for(threads)?
                .install(|| y.par_chunks_mut(width).enumerate().for_each(compute));
        } else {
            y.chunks_mut(width).enumerate().for_each(compute);
        }
        ROW_GEMV.set(ROW_GEMV.get().wrapping_add(1));
        Ok(y)
    }

    #[cfg(feature = "simd")]
    pub(crate) fn f32_panel_kernel(
        &self,
        shape: &[usize],
    ) -> Option<quantinfer_backend_cpu_simd::F32PanelKernel> {
        let &[k, n] = shape else { return None };
        if self.float_prefill == super::config::FloatPrefill::Bf16
            || !(1024..=4096).contains(&k)
            || !k.is_multiple_of(512)
            || !(1024..=4096).contains(&n)
            || !n.is_multiple_of(128)
        {
            return None;
        }
        quantinfer_backend_cpu_simd::F32PanelKernel::for_workers(
            self.float_isa()?,
            self.effective_threads(),
        )
    }

    #[cfg(feature = "simd")]
    pub(crate) fn project_f32_panels(
        &self,
        lhs: &Tensor,
        shape: &[usize],
        weights: &[[f32; 16]],
    ) -> Result<Tensor> {
        let kernel = self
            .f32_panel_kernel(shape)
            .ok_or_else(|| KernelError::Unsupported("F32 projection panels".into()))?;
        let (rows, k) = self.expect_matrix(lhs, "lhs")?;
        let n = shape[1];
        if k != shape[0] || weights.len() != k * (n / 16) {
            return Err(KernelError::InvalidInput(
                "inconsistent F32 panel dimensions".into(),
            ));
        }
        let size = rows
            .checked_mul(n)
            .ok_or_else(|| KernelError::InvalidInput("F32 panel output size overflow".into()))?;
        let x = self.f32_values(lhs, "lhs")?;
        let fused = rows >= 8 && self.float_prefill == super::config::FloatPrefill::Fused;
        let half = weights.len() / 2;
        let split = |right: bool, out: &mut [f32]| {
            let start = usize::from(right) * half;
            kernel.apply(x, &weights[start..start + half], out, k, n / 2, fused);
        };
        // Each short worker reads half the weights. For large batches
        // split complete rows to avoid interleaving the result.
        let single = self.effective_threads() == 1;
        let by_column = if !single && (8..=32).contains(&rows) {
            Self::project_column_halves(rows, n, split)?
        } else {
            None
        };
        let out = if let Some(out) = by_column {
            out
        } else if single {
            let mut out = vec![0.; size];
            kernel.apply(x, weights, &mut out, k, n, fused);
            if rows == 1 {
                ROW_GEMV.set(ROW_GEMV.get().wrapping_add(1));
            } else if rows >= 8 {
                FLOAT_PROJECTIONS.set(FLOAT_PROJECTIONS.get().wrapping_add(1));
            }
            out
        } else {
            let mut out = vec![0.; size];
            let pool = Self::pool_for(2)?;
            if rows == 1 {
                let (left, right) = out.split_at_mut(n / 2);
                pool.install(|| rayon::join(|| split(false, left), || split(true, right)));
                ROW_GEMV.set(ROW_GEMV.get().wrapping_add(1));
            } else if rows != 0 {
                let chunk = rows.div_ceil(2).min(128);
                pool.install(|| {
                    out.par_chunks_mut(chunk * n)
                        .enumerate()
                        .for_each(|(i, dst)| {
                            let start = i * chunk * k;
                            let input = &x[start..start + dst.len() / n * k];
                            kernel.apply(input, weights, dst, k, n, fused);
                        })
                });
                if rows >= 8 {
                    FLOAT_PROJECTIONS.set(FLOAT_PROJECTIONS.get().wrapping_add(1));
                }
            }
            out
        };
        let result = Tensor::from_f32(vec![rows, n], out)?;
        if fused {
            FUSED_PROJECTIONS.set(FUSED_PROJECTIONS.get().wrapping_add(1));
        }
        F32_PANELS.set(F32_PANELS.get().wrapping_add(1));
        Ok(result)
    }

    // Two short row jobs would each stream the full F32 matrix. Instead,
    // assign half the columns to each worker and reuse them across all rows.
    #[cfg(feature = "simd")]
    fn split_fma_rows(
        &self,
        lhs: &[f32],
        rhs: &[f32],
        rows: usize,
        inner: usize,
        columns: usize,
    ) -> Result<Option<Vec<f32>>> {
        if self.float_prefill != super::config::FloatPrefill::Fused
            || !(24..32).contains(&rows)
            || inner < 512
            || !(512..=4096).contains(&columns)
            || self.effective_threads() != 2
        {
            return Ok(None);
        }
        let Some(project) = self.float_isa().and_then(|isa| {
            if isa == quantinfer_backend_cpu_simd::SimdIsa::Avx2 && columns < 1024 {
                return None;
            }
            quantinfer_backend_cpu_simd::FloatTile::fma_halves(isa, lhs, rhs, inner, columns)
        }) else {
            return Ok(None);
        };
        let result = Self::project_column_halves(rows, columns, project)?;
        if result.is_some() {
            FUSED_PROJECTIONS.set(FUSED_PROJECTIONS.get().wrapping_add(1));
        }
        Ok(result)
    }

    #[cfg(feature = "simd")]
    pub(crate) fn split_bf16_rows(
        &self,
        lhs: &[f32],
        rhs: &[u16],
        rows: usize,
        inner: usize,
        columns: usize,
    ) -> Result<Option<Vec<f32>>> {
        if !(16..=32).contains(&rows)
            || inner < 1024
            || !(1024..=4096).contains(&columns)
            || self.effective_threads() != 2
        {
            return Ok(None);
        }
        if self.float_prefill == super::config::FloatPrefill::Fused {
            // Give each worker two complete 13-row register tiles, with
            // disjoint weights. Other sizes keep the existing row split.
            if rows != 26 {
                return Ok(None);
            }
            let Some(project) = self.float_isa().and_then(|isa| {
                quantinfer_backend_cpu_simd::FloatTile::bf16_fma_halves(
                    isa, lhs, rhs, inner, columns,
                )
            }) else {
                return Ok(None);
            };
            let result = Self::project_column_halves(rows, columns, project)?;
            if result.is_some() {
                FUSED_PROJECTIONS.set(FUSED_PROJECTIONS.get().wrapping_add(1));
            }
            return Ok(result);
        }
        if self.float_prefill != super::config::FloatPrefill::Bf16 {
            return Ok(None);
        }
        let Some(project) = self.float_isa().and_then(|isa| {
            quantinfer_backend_cpu_simd::FloatTile::bf16_halves(isa, lhs, rhs, inner, columns)
        }) else {
            return Ok(None);
        };
        Self::project_column_halves(rows, columns, project)
    }

    #[cfg(feature = "simd")]
    fn project_column_halves(
        rows: usize,
        columns: usize,
        project: impl Fn(bool, &mut [f32]) + Sync,
    ) -> Result<Option<Vec<f32>>> {
        Ok(
            Self::column_halves(rows, columns, project)?.map(|(output, ())| {
                FLOAT_PROJECTIONS.set(FLOAT_PROJECTIONS.get().wrapping_add(1));
                output
            }),
        )
    }

    #[cfg(feature = "simd")]
    // The joined output holds all left half-rows followed by all right
    // half-rows. Destination 2*r takes source r and 2*r+1 takes rows+r.
    // Follow the inverse permutation one cycle at a time, saving only its
    // first half-row before the first overwrite. The two ends stay fixed.
    #[inline(never)]
    fn interleave_columns(result: &mut [f32], rows: usize, width: usize) {
        assert!((1..=32).contains(&rows) && (1..=2048).contains(&width));
        assert_eq!(result.len(), rows * width * 2);
        let mut scratch = [0.; 2048];
        let saved = &mut scratch[..width];
        let mut seen = 0u64;
        for first in 1..2 * rows - 1 {
            if seen & (1 << first) != 0 {
                continue;
            }
            saved.copy_from_slice(&result[first * width..(first + 1) * width]);
            let mut dst = first;
            loop {
                seen |= 1 << dst;
                let src = dst / 2 + (dst % 2) * rows;
                if src == first {
                    result[dst * width..(dst + 1) * width].copy_from_slice(saved);
                    break;
                }
                result.copy_within(src * width..(src + 1) * width, dst * width);
                dst = src;
            }
        }
    }

    // Both halves cover the same input rows. Report row coverage only once.
    #[cfg(feature = "simd")]
    pub(super) fn column_halves<R: Send + Eq>(
        rows: usize,
        columns: usize,
        project: impl Fn(bool, &mut [f32]) -> R + Sync,
    ) -> Result<Option<(Vec<f32>, R)>> {
        // At most 64 half-rows in the visited mask and 2048 floats in scratch.
        if !(1..=32).contains(&rows) || !(2..=4096).contains(&columns) || !columns.is_multiple_of(2)
        {
            return Ok(None);
        }
        let mut result = vec![0.; rows * columns];
        let (left, right) = result.split_at_mut(rows * (columns / 2));
        let (left_rows, right_rows) = Self::pool_for(2)?
            .install(|| rayon::join(|| project(false, left), || project(true, right)));
        if left_rows != right_rows {
            return Err(KernelError::InvalidInput(
                "inconsistent column tile coverage".into(),
            ));
        }
        Self::interleave_columns(&mut result, rows, columns / 2);
        Ok(Some((result, left_rows)))
    }

    pub(crate) fn matmul_rows(
        &self,
        lhs_values: &[f32],
        rhs_values: &[f32],
        rows: usize,
        inner: usize,
        columns: usize,
    ) -> Result<Vec<f32>> {
        #[cfg(feature = "simd")]
        if rows == 1
            && inner >= 64
            && inner.is_multiple_of(4)
            && columns >= 512
            && columns.is_multiple_of(32)
        {
            if let Some(kernel) = self
                .float_isa()
                .and_then(quantinfer_backend_cpu_simd::RowGemv::for_isa)
            {
                return self.stream_row(lhs_values, rhs_values, columns, kernel);
            }
        }
        #[cfg(feature = "simd")]
        if rows >= 8 && inner >= 64 && columns >= 32 && columns.is_multiple_of(32) {
            if let Some(result) =
                self.split_fma_rows(lhs_values, rhs_values, rows, inner, columns)?
            {
                return Ok(result);
            }
            if let Some(tile) = self.float_isa().and_then(
                if self.float_prefill == super::config::FloatPrefill::Fused {
                    quantinfer_backend_cpu_simd::FloatTile::full_fma
                } else {
                    quantinfer_backend_cpu_simd::FloatTile::full
                },
            ) {
                return self.float_rows(lhs_values, rhs_values, rows, inner, columns, tile);
            }
        }
        #[cfg(feature = "simd")]
        if let Some(kernel) = self.config.isa.scaled_add() {
            return self.matmul_rows_accumulate(
                lhs_values,
                rows,
                inner,
                columns,
                |output, index, left, column_start| {
                    let start = index * columns + column_start;
                    kernel.apply(output, &rhs_values[start..start + output.len()], left);
                    Ok(())
                },
            );
        }
        self.matmul_rows_accumulate(
            lhs_values,
            rows,
            inner,
            columns,
            |output, index, left, column_start| {
                let start = index * columns + column_start;
                // Borrow one contiguous row segment instead of looking up each
                // element through the generic fallible weight accessor. Each
                // output still accumulates products in inner-dimension order.
                let right = &rhs_values[start..start + output.len()];
                for (value, &weight) in output.iter_mut().zip(right) {
                    *value += left * weight;
                }
                Ok(())
            },
        )
    }

    pub(crate) fn matmul_output_rows<B, T>(
        &self,
        lhs: &Tensor,
        rhs_shape: &Shape,
        blocks: &[B],
        unpack: impl Fn(&B) -> (f32, &[T; 32]) + Sync,
        convert: impl Fn(T) -> f32 + Sync,
    ) -> Result<Tensor>
    where
        T: Copy + Sync,
        B: Sync,
    {
        let (rows, inner) = self.expect_matrix(lhs, "lhs")?;
        let &[input, outputs] = rhs_shape.dims() else {
            return Err(KernelError::InvalidInput(
                "expected rank-2 quantized matrix".to_owned(),
            ));
        };
        if input != inner || input == 0 || outputs == 0 || !input.is_multiple_of(32) {
            return Err(KernelError::InvalidInput(
                "invalid quantized output rows".to_owned(),
            ));
        }
        let row_blocks = inner / 32;
        self.output_rows_with(
            self.f32_values(lhs, "lhs")?,
            rows,
            inner,
            outputs,
            |left, output| {
                let mut sum = 0.0;
                for (left, block) in left
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .zip(&blocks[output * row_blocks..(output + 1) * row_blocks])
                {
                    let (scale, codes) = unpack(block);
                    sum += quantized_block_dot(left, codes, scale, &convert);
                }
                Ok(sum)
            },
        )
    }

    pub(crate) fn quantized_value(&self, tensor: &QuantizedTensor, index: usize) -> Result<f32> {
        let block = tensor
            .blocks()
            .get(index / Q8_0_BLOCK_SIZE)
            .ok_or_else(|| KernelError::InvalidInput("Q8_0 index is out of bounds".to_owned()))?;
        Ok(block.scale * f32::from(block.values[index % Q8_0_BLOCK_SIZE]))
    }

    pub(crate) fn quantized_value_q4_0(
        &self,
        tensor: &QuantizedTensor4,
        index: usize,
    ) -> Result<f32> {
        let block = tensor
            .blocks()
            .get(index / Q4_0_BLOCK_SIZE)
            .ok_or_else(|| KernelError::InvalidInput("Q4_0 index is out of bounds".to_owned()))?;
        Ok(block.scale * (f32::from(block.values[index % Q4_0_BLOCK_SIZE]) - 8.0))
    }

    #[cfg(test)]
    pub(crate) fn quantized_value_q4_k(
        &self,
        tensor: &QuantizedTensorQ4K,
        index: usize,
    ) -> Result<f32> {
        let block = tensor
            .blocks()
            .get(index / Q4_K_BLOCK_SIZE)
            .ok_or_else(|| KernelError::InvalidInput("Q4_K index is out of bounds".to_owned()))?;
        let local = index % Q4_K_BLOCK_SIZE;
        let mut scales = [0_u8; 8];
        let mut mins = [0_u8; 8];
        for subblock in 0..4 {
            scales[subblock] = block.scales[subblock] & 0x3f;
            mins[subblock] = block.scales[4 + subblock] & 0x3f;
            scales[4 + subblock] =
                (block.scales[8 + subblock] & 0x0f) | ((block.scales[subblock] >> 6) << 4);
            mins[4 + subblock] =
                (block.scales[8 + subblock] >> 4) | ((block.scales[4 + subblock] >> 6) << 4);
        }
        let group = local / 64;
        let within_group = local % 64;
        let packed = block.values[group * 32 + within_group % 32];
        let quantized = if within_group < 32 {
            packed & 0x0f
        } else {
            packed >> 4
        };
        let subblock = local / 32;
        Ok(
            block.scale * f32::from(scales[subblock]) * f32::from(quantized)
                - block.min_scale * f32::from(mins[subblock]),
        )
    }

    #[cfg(test)]
    pub(crate) fn quantized_value_q5_k(
        &self,
        tensor: &QuantizedTensorQ5K,
        index: usize,
    ) -> Result<f32> {
        let block = tensor
            .blocks()
            .get(index / Q4_K_BLOCK_SIZE)
            .ok_or_else(|| KernelError::InvalidInput("Q5_K index is out of bounds".to_owned()))?;
        let local = index % Q4_K_BLOCK_SIZE;
        let mut scales = [0_u8; 8];
        let mut mins = [0_u8; 8];
        for subblock in 0..4 {
            scales[subblock] = block.scales[subblock] & 0x3f;
            mins[subblock] = block.scales[4 + subblock] & 0x3f;
            scales[4 + subblock] =
                (block.scales[8 + subblock] & 0xf) | ((block.scales[subblock] >> 6) << 4);
            mins[4 + subblock] =
                (block.scales[8 + subblock] >> 4) | ((block.scales[4 + subblock] >> 6) << 4);
        }
        let group = local / 64;
        let within = local % 64;
        let packed = block.values[group * 32 + within % 32];
        let mut q = if within < 32 {
            packed & 0xf
        } else {
            packed >> 4
        };
        if block.high_bits[within % 32]
            & (1 << (if within < 32 {
                2 * group
            } else {
                2 * group + 1
            }))
            != 0
        {
            q += 16;
        }
        let subblock = local / 32;
        Ok(block.scale * f32::from(scales[subblock]) * f32::from(q)
            - block.min_scale * f32::from(mins[subblock]))
    }

    #[cfg(test)]
    pub(crate) fn quantized_value_q6_k(
        &self,
        tensor: &QuantizedTensorQ6K,
        index: usize,
    ) -> Result<f32> {
        let block = tensor
            .blocks()
            .get(index / Q4_K_BLOCK_SIZE)
            .ok_or_else(|| KernelError::InvalidInput("Q6_K index is out of bounds".to_owned()))?;
        let local = index % Q4_K_BLOCK_SIZE;
        let ip = local / 128;
        let within = local % 128;
        let chunk = within / 32;
        let il = within % 32;
        let packed = block.low_bits[ip * 64 + if chunk.is_multiple_of(2) { il } else { 32 + il }];
        let low = if chunk < 2 { packed & 0xf } else { packed >> 4 };
        let high = block.high_bits[ip * 32 + il];
        let q = low | (((high >> (chunk * 2)) & 3) << 4);
        let subblock = local / 16;
        Ok(block.scale * f32::from(block.scales[subblock]) * (i32::from(q) - 32) as f32)
    }

    // A single token cannot fill a row tile. Each task owns a group of
    // columns with independent sums in scalar input order.
    #[cfg(feature = "simd")]
    pub(crate) fn strict_affine_kernel<const H: usize>(
        &self,
    ) -> Option<quantinfer_backend_cpu_simd::StrictAffineK<H>> {
        if self.integer_dot.is_some() {
            return None;
        }
        self.float_isa()
            .and_then(quantinfer_backend_cpu_simd::StrictAffineK::for_isa)
    }

    #[cfg(feature = "simd")]
    fn qwen3_k_shape(dims: &[usize]) -> bool {
        matches!(dims, [1024, 1024 | 2048 | 3072] | [2048 | 3072, 1024])
    }

    #[cfg(feature = "simd")]
    fn grouped_affine_decode(&self, dims: &[usize]) -> bool {
        self.effective_threads() <= 2 && Self::qwen3_k_shape(dims)
    }

    #[cfg(feature = "simd")]
    pub(crate) fn pair_q4_k_decode(&self, dims: &[usize]) -> bool {
        self.grouped_affine_decode(dims)
            && self.float_isa() == Some(quantinfer_backend_cpu_simd::SimdIsa::Avx2)
    }

    #[cfg(feature = "simd")]
    pub(crate) fn quad_affine_decode(&self, dims: &[usize]) -> bool {
        self.grouped_affine_decode(dims)
            && self.float_isa() == Some(quantinfer_backend_cpu_simd::SimdIsa::Avx512)
    }

    #[cfg(feature = "simd")]
    pub(crate) fn strict_affine_panels<const H: usize>(
        &self,
        lhs: &Tensor,
        rhs: &quantinfer_core::AffineKOutputPanels<H>,
    ) -> Result<Tensor> {
        let kernel = self.strict_affine_kernel::<H>().ok_or_else(|| {
            KernelError::Unsupported(
                "affine K panels require strict AVX-512F or AVX2 with FMA and F16C".into(),
            )
        })?;
        let dims = rhs.shape().dims();
        let single = matches!(lhs.shape().dims(), [1, k] if *k == dims[0]);
        if single && kernel.supports_row_quad() && self.grouped_affine_decode(dims) {
            let x = self.f32_values(lhs, "lhs")?;
            let output = self.ordered_k_decode(x, dims[1], |start, blocks, sums| {
                let first = start / 16;
                kernel.row_quad(blocks, &rhs.panels()[first..first + 4 * blocks.len()], sums);
            })?;
            Self::record_quad_affine_gemv(1);
            return Ok(output);
        }
        if single && kernel.pairs_decode_columns() && self.grouped_affine_decode(dims) {
            let x = self.f32_values(lhs, "lhs")?;
            let output =
                self.ordered_k_decode(x, rhs.shape().dims()[1], |start, blocks, sums| {
                    let first = start / 16;
                    kernel.row_pair(blocks, &rhs.panels()[first..first + 2 * blocks.len()], sums);
                })?;
            Self::record_paired_q4_k_gemv(1);
            return Ok(output);
        }
        self.strict_k_panels(
            lhs,
            rhs.shape(),
            rhs.panels(),
            |x, w, y| kernel.row(x, w, y),
            |x, w, y, k, n| kernel.batch_output_rows(x, w, y, k, n),
        )
    }

    #[cfg(feature = "simd")]
    pub(crate) fn strict_q6_kernel(&self) -> Option<quantinfer_backend_cpu_simd::StrictQ6K> {
        if self.integer_dot.is_some() {
            return None;
        }
        self.float_isa()
            .and_then(quantinfer_backend_cpu_simd::StrictQ6K::for_isa)
    }

    #[cfg(feature = "simd")]
    pub(crate) fn strict_q6_panels(
        &self,
        lhs: &Tensor,
        rhs: &quantinfer_core::Q6KOutputPanels,
    ) -> Result<Tensor> {
        let kernel = self.strict_q6_kernel().ok_or_else(|| {
            KernelError::Unsupported("Q6_K panels require strict AVX-512F or AVX2 with FMA".into())
        })?;
        self.strict_k_panels(
            lhs,
            rhs.shape(),
            rhs.panels(),
            |x, w, y| kernel.row(x, w, y),
            |x, w, y, k, n| (kernel.batch_paired_rows(x, w, y, k, n), 0),
        )
    }

    #[cfg(feature = "simd")]
    pub(crate) fn strict_k_row_group<W: Sync, P: Sync, const WIDTH: usize>(
        &self,
        lhs: &Tensor,
        weights: &[&W],
        view: impl Fn(&W) -> (&Shape, &[P]) + Sync,
        row: impl Fn(&[[f32; 256]], &[P], &mut [f32; WIDTH]) + Sync,
    ) -> Result<Option<Vec<Tensor>>> {
        let (rows, k) = self.expect_matrix(lhs, "lhs")?;
        if rows != 1 || self.effective_threads() != 2 || !matches!(weights.len(), 2 | 3) {
            return Ok(None);
        }
        for w in weights {
            let dims = view(w).0.dims();
            if dims[0] != k || !dims[1].is_multiple_of(WIDTH) || k.saturating_mul(dims[1]) < 32768 {
                return Ok(None);
            }
        }
        // Panel constructors require complete 256-input, 16-output tiles.
        // Submit QKV or gate/up once. Within each matrix keep the output
        // tiles stealable if the other worker finishes its matrix early.
        let x = self.f32_values(lhs, "lhs")?.as_chunks::<256>().0;
        let mut output = weights
            .iter()
            .map(|w| vec![0.; view(w).0.dims()[1]])
            .collect::<Vec<_>>();
        Self::pool_for(2)?.install(|| {
            output.par_iter_mut().zip(weights).for_each(|(out, w)| {
                out.as_chunks_mut::<WIDTH>()
                    .0
                    .par_iter_mut()
                    .zip_eq(view(w).1.par_chunks_exact(x.len() * (WIDTH / 16)))
                    .for_each(|(dst, panels)| row(x, panels, dst));
            });
        });
        let output = output
            .into_iter()
            .map(|y| Tensor::from_f32(vec![1, y.len()], y))
            .collect::<quantinfer_core::Result<Vec<_>>>()?;
        Ok(Some(output))
    }

    #[cfg(feature = "simd")]
    fn strict_k_panels<P: Sync>(
        &self,
        lhs: &Tensor,
        shape: &Shape,
        w: &[P],
        row: impl Fn(&[[f32; 256]], &[P], &mut [f32; 16]) + Sync,
        batch: impl Fn(&[f32], &[P], &mut [f32], usize, usize) -> (usize, usize) + Sync,
    ) -> Result<Tensor> {
        let (rows, k) = self.expect_matrix(lhs, "lhs")?;
        if shape.dims()[0] != k {
            return Err(KernelError::InvalidInput(
                "K panel input width mismatch".into(),
            ));
        }
        let n = shape.dims()[1];
        let x = self.f32_values(lhs, "lhs")?;
        if rows == 1 {
            return self.ordered_k_decode(x, n, |start, blocks, sums| {
                let index = start / 16;
                row(blocks, &w[index..index + blocks.len()], sums);
            });
        }
        let len = rows.checked_mul(n).ok_or_else(|| {
            KernelError::InvalidInput("matmul output size overflows usize".into())
        })?;
        let threads = self.effective_threads();
        // Row partitioning can drop one or both workers below the 8-row
        // kernel threshold. For short Qwen3 chunks share x and halve the
        // panel stream instead. The balanced 8+8 and 12+12 cases did not
        // consistently benefit.
        let split = if threads == 2
            && matches!(rows, 8..=15 | 17..=23 | 25..=32)
            && Self::qwen3_k_shape(shape.dims())
        {
            let (left, right) = w.split_at(w.len() / 2);
            Self::column_halves(rows, n, |second, out| {
                batch(x, if second { right } else { left }, out, k, n / 2)
            })?
        } else {
            None
        };
        let by_column = split.is_some();
        let (result, (paired, avx2)) = if let Some(output) = split {
            output
        } else {
            let mut result = vec![0.; len];
            let counts = if threads > 1 && len.saturating_mul(k) >= 32768 {
                let span = rows.div_ceil(threads);
                Self::pool_for(threads)?.install(|| {
                    result
                        .par_chunks_mut(span * n)
                        .zip(x.par_chunks(span * k))
                        .map(|(out, src)| batch(src, w, out, k, n))
                        .reduce(|| (0, 0), |(a, b), (c, d)| (a + c, b + d))
                })
            } else {
                batch(x, w, &mut result, k, n)
            };
            (result, counts)
        };
        let tensor = Tensor::from_f32(vec![rows, n], result)?;
        if by_column {
            K_COLUMN_SPLITS.set(K_COLUMN_SPLITS.get().wrapping_add(1));
        }
        AVX2_AFFINE_ROWS.set(AVX2_AFFINE_ROWS.get().wrapping_add(avx2 as u64));
        PAIRED_K_ROWS.set(PAIRED_K_ROWS.get().wrapping_add(paired as u64));
        Ok(tensor)
    }

    #[cfg(feature = "simd")]
    fn ordered_k_decode<const N: usize>(
        &self,
        input: &[f32],
        outputs: usize,
        accumulate: impl Fn(usize, &[[f32; 256]], &mut [f32; N]) + Sync,
    ) -> Result<Tensor> {
        let blocks = input.as_chunks::<256>().0;
        let mut result = vec![0.; outputs];
        let compute = |(group, y): (usize, &mut [f32; N])| {
            let mut sums = [0.; N];
            accumulate(group * N * blocks.len(), blocks, &mut sums);
            *y = sums;
        };
        let slices = result.as_chunks_mut::<N>().0;
        let threads = self.effective_threads();
        if threads > 1 && input.len().saturating_mul(outputs) >= 32_768 {
            Self::pool_for(threads)?
                .install(|| slices.par_iter_mut().enumerate().for_each(compute));
        } else {
            slices.iter_mut().enumerate().for_each(compute);
        }
        Ok(Tensor::from_f32(vec![1, outputs], result)?)
    }

    // One 256-element K block at a time. Transpose each activation slice
    // once for all outputs. No persistent copy of the decoded weights.
    #[cfg(feature = "simd")]
    fn ordered_k_rows<const ROWS: usize>(
        tile: quantinfer_backend_cpu_simd::OrderedKTile<ROWS>,
        x: &[f32],
        y: &mut [f32],
        inner: usize,
        outputs: usize,
        decode: &impl Fn(usize, &mut [f32; 256]),
    ) {
        let blocks = inner / 256;
        let mut inputs = [[0.; ROWS]; 256];
        let mut weights = [[0.; 256]; 8];
        for (src, dst) in x.chunks(ROWS * inner).zip(y.chunks_mut(ROWS * outputs)) {
            for block in 0..blocks {
                for (row, values) in src.chunks_exact(inner).enumerate() {
                    for (a, &v) in inputs.iter_mut().zip(&values[block * 256..][..256]) {
                        a[row] = v;
                    }
                }
                for first in (0..outputs).step_by(8) {
                    let mut sums = [[0.; ROWS]; 8];
                    for (col, w) in weights.iter_mut().enumerate() {
                        decode((first + col) * blocks + block, w);
                    }
                    if block > 0 {
                        for (row, values) in dst.chunks_exact(outputs).enumerate() {
                            for (s, &v) in sums.iter_mut().zip(&values[first..][..8]) {
                                s[row] = v;
                            }
                        }
                    }
                    tile.accumulate(&inputs, &weights, &mut sums);
                    // Inactive lanes never participate in any other lane's sum.
                    for (row, values) in dst.chunks_exact_mut(outputs).enumerate() {
                        for (v, s) in values[first..][..8].iter_mut().zip(&sums) {
                            *v = s[row];
                        }
                    }
                }
            }
        }
    }

    pub(crate) fn matmul_output_rows_k<B: Sync, F>(
        &self,
        lhs: &Tensor,
        rhs_shape: &Shape,
        weights: &[B],
        block_size: usize,
        #[cfg(feature = "simd")] direct: Option<quantinfer_backend_cpu_simd::KDecode16<B>>,
        decode: F,
    ) -> Result<Tensor>
    where
        F: Fn(usize, &mut [f32; 256]) + Sync,
    {
        let (rows, inner) = self.expect_matrix(lhs, "lhs")?;
        let &[input, outputs] = rhs_shape.dims() else {
            return Err(KernelError::InvalidInput(
                "expected rank-2 quantized matrix".to_owned(),
            ));
        };
        if block_size != 256 {
            return Err(KernelError::InvalidInput(
                "invalid K-quant block size".to_owned(),
            ));
        }
        let row_blocks = input
            .checked_div(block_size)
            .ok_or_else(|| KernelError::InvalidInput("invalid K-quant block size".to_owned()))?;
        if input != inner
            || input == 0
            || outputs == 0
            || !input.is_multiple_of(block_size)
            || weights.len()
                != outputs.checked_mul(row_blocks).ok_or_else(|| {
                    KernelError::InvalidInput("quantized output rows overflow usize".to_owned())
                })?
        {
            return Err(KernelError::InvalidInput(
                "invalid quantized output rows".to_owned(),
            ));
        }
        #[cfg(feature = "simd")]
        let dot = self.config.isa.decoded_k_dot();
        #[cfg(feature = "simd")]
        if rows == 1 && outputs.is_multiple_of(8) && dot.is_some() {
            let x = self.f32_values(lhs, "lhs")?;
            if let Some(kernel) = direct.filter(|_| outputs.is_multiple_of(16)) {
                return self.ordered_k_decode(x, outputs, |start, blocks, sums| {
                    for (i, x) in blocks.iter().enumerate() {
                        let group =
                            std::array::from_fn(|col| &weights[start + col * blocks.len() + i]);
                        kernel.accumulate(x, group, sums);
                    }
                });
            }
            if let Some(kernel) = self
                .float_isa()
                .and_then(quantinfer_backend_cpu_simd::OrderedKRow::for_isa)
            {
                return self.ordered_k_decode(x, outputs, |start, blocks, sums| {
                    let mut expanded = [[0.; 256]; 8];
                    for (i, x) in blocks.iter().enumerate() {
                        for (col, w) in expanded.iter_mut().enumerate() {
                            decode(start + col * blocks.len() + i, w);
                        }
                        kernel.accumulate(x, &expanded, sums);
                    }
                });
            }
        }
        if rows >= 4 {
            let left = self.f32_values(lhs, "lhs")?;
            let elements = rows.checked_mul(outputs).ok_or_else(|| {
                KernelError::InvalidInput("matmul output size overflows usize".into())
            })?;
            let mut result = vec![0.0; elements];
            #[cfg(feature = "simd")]
            let tiles = self.float_isa().and_then(|isa| {
                use quantinfer_backend_cpu_simd::OrderedKTile;
                let regular = OrderedKTile::for_isa(isa)?;
                let full = OrderedKTile::wide_for_isa(isa)
                    .or_else(|| OrderedKTile::<32>::avx2_for_isa(isa))?;
                Some((
                    regular,
                    full,
                    OrderedKTile::<8>::avx2_for_isa(isa),
                    OrderedKTile::<24>::avx2_for_isa(isa),
                ))
            });
            let compute = |start_row: usize, result: &mut [f32]| {
                let group_rows = result.len() / outputs;
                #[cfg(feature = "simd")]
                if let Some((regular, full, small, medium)) =
                    tiles.filter(|_| group_rows >= 8 && outputs.is_multiple_of(8))
                {
                    let start = start_row * inner;
                    let input = &left[start..start + group_rows * inner];
                    // Decode each weight block once for up to 32 tokens.
                    // Use the smallest complete vector tile for a short tail.
                    let tail = group_rows % 32;
                    let split = if tail <= 16 || (tail <= 24 && medium.is_some()) {
                        group_rows - tail
                    } else {
                        group_rows
                    };
                    if split != 0 {
                        Self::ordered_k_rows(
                            full,
                            &input[..split * inner],
                            &mut result[..split * outputs],
                            inner,
                            outputs,
                            &decode,
                        );
                    }
                    if split < group_rows {
                        let x = &input[split * inner..];
                        let y = &mut result[split * outputs..];
                        match (tail, small, medium) {
                            (1..=8, Some(tile), _) => {
                                Self::ordered_k_rows(tile, x, y, inner, outputs, &decode)
                            }
                            (17..=24, _, Some(tile)) => {
                                Self::ordered_k_rows(tile, x, y, inner, outputs, &decode)
                            }
                            _ => Self::ordered_k_rows(regular, x, y, inner, outputs, &decode),
                        }
                    }
                    return group_rows;
                }
                for row in (0..group_rows).step_by(4) {
                    let count = (group_rows - row).min(4);
                    let first = (start_row + row) * inner;
                    for output in 0..outputs {
                        let mut sums = [0.0; 4];
                        for block in 0..row_blocks {
                            let mut decoded = [0.0; 256];
                            decode(output * row_blocks + block, &mut decoded);
                            let offset = first + block * block_size;
                            if count == 4 {
                                let a = &left[offset..offset + block_size];
                                let b = &left[offset + inner..offset + inner + block_size];
                                let c = &left[offset + 2 * inner..offset + 2 * inner + block_size];
                                let d = &left[offset + 3 * inner..offset + 3 * inner + block_size];
                                // Reuse a bounded decoded block across four tokens.
                                // Independent sums hide add latency without changing
                                // any output's block or element accumulation order.
                                for (k, &weight) in decoded.iter().enumerate() {
                                    sums[0] += a[k] * weight;
                                    sums[1] += b[k] * weight;
                                    sums[2] += c[k] * weight;
                                    sums[3] += d[k] * weight;
                                }
                            } else {
                                for (r, sum) in sums[..count].iter_mut().enumerate() {
                                    let input =
                                        &left[offset + r * inner..offset + r * inner + block_size];
                                    #[cfg(feature = "simd")]
                                    if let Some(dot) = dot {
                                        *sum = dot.apply(
                                            *sum,
                                            input.try_into().expect("K-quant block"),
                                            &decoded,
                                        );
                                        continue;
                                    }
                                    for (&value, &weight) in input.iter().zip(&decoded) {
                                        *sum += value * weight;
                                    }
                                }
                            }
                        }
                        for (r, &sum) in sums[..count].iter().enumerate() {
                            result[(row + r) * outputs + output] = sum;
                        }
                    }
                }
                0
            };
            let threads = self.effective_threads();
            let completed = if threads == 1 || elements.saturating_mul(inner) < 32_768 {
                compute(0, &mut result)
            } else {
                let chunk_rows = rows.div_ceil(4).div_ceil(threads) * 4;
                Self::pool_for(threads)?.install(|| {
                    result
                        .par_chunks_mut(chunk_rows * outputs)
                        .enumerate()
                        .map(|(group, result)| compute(group * chunk_rows, result))
                        .sum::<usize>()
                })
            };
            if completed > 0 {
                ORDERED_K_TILE_ROWS.set(ORDERED_K_TILE_ROWS.get().wrapping_add(completed as u64));
            }
            return Ok(Tensor::from_f32(vec![rows, outputs], result)?);
        }
        self.output_rows_with(
            self.f32_values(lhs, "lhs")?,
            rows,
            inner,
            outputs,
            |left, output_index| {
                let mut sum = 0.0;
                for block_index in 0..row_blocks {
                    let mut decoded = [0.0; 256];
                    decode(output_index * row_blocks + block_index, &mut decoded);
                    #[cfg(feature = "simd")]
                    if let Some(dot) = dot {
                        let left = &left[block_index * block_size..(block_index + 1) * block_size];
                        sum = dot.apply(sum, left.try_into().expect("K-quant block"), &decoded);
                        continue;
                    }
                    for (local, &weight) in decoded.iter().enumerate() {
                        sum += left[block_index * block_size + local] * weight;
                    }
                }
                Ok(sum)
            },
        )
    }

    #[cfg(feature = "simd")]
    pub(crate) fn matmul_output_rows_q8_simd(
        &self,
        lhs: &Tensor,
        rhs_shape: &Shape,
        blocks: &[Q8_0Block],
        dot: quantinfer_backend_cpu_simd::QuantizedDot,
    ) -> Result<Tensor> {
        let (rows, inner) = self.expect_matrix(lhs, "lhs")?;
        let &[input, outputs] = rhs_shape.dims() else {
            return Err(KernelError::InvalidInput(
                "expected rank-2 quantized matrix".to_owned(),
            ));
        };
        let row_blocks = inner / Q8_0_BLOCK_SIZE;
        if input != inner
            || input == 0
            || outputs == 0
            || !input.is_multiple_of(Q8_0_BLOCK_SIZE)
            || blocks.len() != outputs * row_blocks
        {
            return Err(KernelError::InvalidInput(
                "invalid quantized output rows".to_owned(),
            ));
        }
        self.output_rows_with(
            self.f32_values(lhs, "lhs")?,
            rows,
            inner,
            outputs,
            |left, output| {
                let row = &blocks[output * row_blocks..(output + 1) * row_blocks];
                Ok(left
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .zip(row)
                    .map(|(left, block)| dot.q8(left, block.scale, &block.values))
                    .sum())
            },
        )
    }

    #[cfg(feature = "simd")]
    pub(crate) fn matmul_output_rows_q4_simd(
        &self,
        lhs: &Tensor,
        rhs_shape: &Shape,
        blocks: &[Q4_0Block],
        dot: quantinfer_backend_cpu_simd::QuantizedDot,
    ) -> Result<Tensor> {
        let (rows, inner) = self.expect_matrix(lhs, "lhs")?;
        let &[input, outputs] = rhs_shape.dims() else {
            return Err(KernelError::InvalidInput(
                "expected rank-2 quantized matrix".to_owned(),
            ));
        };
        let row_blocks = inner / Q4_0_BLOCK_SIZE;
        if input != inner
            || input == 0
            || outputs == 0
            || !input.is_multiple_of(Q4_0_BLOCK_SIZE)
            || blocks.len() != outputs * row_blocks
        {
            return Err(KernelError::InvalidInput(
                "invalid quantized output rows".to_owned(),
            ));
        }
        self.output_rows_with(
            self.f32_values(lhs, "lhs")?,
            rows,
            inner,
            outputs,
            |left, output| {
                let row = &blocks[output * row_blocks..(output + 1) * row_blocks];
                Ok(left
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .zip(row)
                    .map(|(left, block)| dot.q4(left, block.scale, &block.values))
                    .sum())
            },
        )
    }
}

#[cfg(feature = "simd")]
struct IntegerInput<A> {
    rows: usize,
    inner: usize,
    stride: usize,
    threads: usize,
    x: Vec<A>,
}

#[cfg(feature = "simd")]
impl<A: Sync> IntegerInput<A> {
    // The caller chooses the bounded pool once per input, including for
    // QKV and gate/up groups. Counters stay on the submitting thread.
    fn project<W: Sync>(
        &self,
        shape: &Shape,
        weights: &[W],
        dot: &(impl Fn(&[A], &[W]) -> f32 + Sync),
        four: &(impl Fn(&[A], &[W]) -> [f32; 4] + Sync),
        panels: Option<(&[KRows32], KProduct<W>)>,
    ) -> Result<Tensor> {
        let (rows, inner, stride, x) = (self.rows, self.inner, self.stride, &self.x);
        let invalid = || KernelError::InvalidInput("invalid integer projection dimensions".into());
        let &[input, outputs] = shape.dims() else {
            return Err(invalid());
        };
        if input != inner || outputs == 0 || outputs.checked_mul(stride) != Some(weights.len()) {
            return Err(invalid());
        }
        let elements = rows.checked_mul(outputs).ok_or_else(invalid)?;
        let mut result = vec![0.; elements];
        let parallel = self.threads > 1 && elements.saturating_mul(inner) >= 32768;
        if let Some((tiles, wide)) = panels {
            if tiles.len() == 1 && parallel && outputs > 1 {
                // Split each row into disjoint halves without materializing
                // a temporary transposed output or repeating either dot.
                let mid = outputs.div_ceil(2);
                let (mut left, mut right): (Vec<_>, Vec<_>) = result
                    .chunks_exact_mut(outputs)
                    .map(|row| row.split_at_mut(mid))
                    .unzip();
                let (first, last) = weights.split_at(mid * stride);
                let part = |out: &mut [&mut [f32]], w: &[W]| {
                    for (col, block) in w.chunks_exact(stride).enumerate() {
                        for (row, value) in out.iter_mut().zip(wide(&tiles[0], block)) {
                            row[col] = value;
                        }
                    }
                };
                rayon::join(|| part(&mut left, first), || part(&mut right, last));
                return Ok(Tensor::from_f32(vec![rows, outputs], result)?);
            }
            let compute = |(tile, dst): (usize, &mut [f32])| {
                for (col, w) in weights.chunks_exact(stride).enumerate() {
                    for (r, value) in wide(&tiles[tile], w)
                        .into_iter()
                        .take(dst.len() / outputs)
                        .enumerate()
                    {
                        dst[r * outputs + col] = value;
                    }
                }
            };
            if parallel {
                result
                    .par_chunks_mut(32 * outputs)
                    .enumerate()
                    .for_each(compute);
            } else {
                result
                    .chunks_mut(32 * outputs)
                    .enumerate()
                    .for_each(compute);
            }
        } else if rows / 4 >= self.threads {
            let compute = |(tile, dst): (usize, &mut [f32])| {
                let first = tile * 4 * stride;
                let count = dst.len() / outputs;
                let input = &x[first..first + count * stride];
                if count == 4 {
                    for (col, w) in weights.chunks_exact(stride).enumerate() {
                        for (r, value) in four(input, w).into_iter().enumerate() {
                            dst[r * outputs + col] = value;
                        }
                    }
                } else {
                    for (row, out) in input
                        .chunks_exact(stride)
                        .zip(dst.chunks_exact_mut(outputs))
                    {
                        for (value, w) in out.iter_mut().zip(weights.chunks_exact(stride)) {
                            *value = dot(row, w);
                        }
                    }
                }
            };
            if parallel {
                result
                    .par_chunks_mut(4 * outputs)
                    .enumerate()
                    .for_each(compute);
            } else {
                result.chunks_mut(4 * outputs).enumerate().for_each(compute);
            }
        } else {
            let chunk = elements.div_ceil(self.threads).max(1);
            let compute = |(group, out): (usize, &mut [f32])| {
                for (i, value) in out.iter_mut().enumerate() {
                    let index = group * chunk + i;
                    let (row, col) = (index / outputs, index % outputs);
                    *value = dot(
                        &x[row * stride..(row + 1) * stride],
                        &weights[col * stride..(col + 1) * stride],
                    );
                }
            };
            if parallel {
                result.par_chunks_mut(chunk).enumerate().for_each(compute);
            } else {
                result.chunks_mut(chunk).enumerate().for_each(compute);
            }
        }
        Ok(Tensor::from_f32(vec![rows, outputs], result)?)
    }
}
