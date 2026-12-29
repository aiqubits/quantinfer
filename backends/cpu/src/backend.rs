//! CPU KernelBackend operator implementations.

use quantinfer_core::{
    PackedQuantizedTensor4, QuantizedTensor, QuantizedTensor4, QuantizedTensorQ4K,
    QuantizedTensorQ5K, QuantizedTensorQ6K, Shape, Tensor, Q4_K_BLOCK_SIZE,
};
use quantinfer_kernel::{KernelBackend, KernelError, Result};

use super::config::CpuScalar;

thread_local! {
    static COMPACT_PROJECTIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static BF16_PREFILL: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static K_ROW_GROUPS: std::cell::Cell<u64> = const {std::cell::Cell::new(0)};
    static Q4_K_PANEL_ROWS: std::cell::Cell<u64> = const {std::cell::Cell::new(0)};
    static Q5_PANEL_ROWS: std::cell::Cell<u64> = const {std::cell::Cell::new(0)};
    static Q6_PANEL_ROWS: std::cell::Cell<u64> = const {std::cell::Cell::new(0)};
    static K_INPUT_BATCHES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static INTEGER_PROJECTIONS: std::cell::Cell<[u64; 4]> = const {std::cell::Cell::new([0; 4])};
    static Q8_PANELS: std::cell::Cell<(u64,u64)> = const { std::cell::Cell::new((0,0)) };
    static LORA_ROWS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static PAGED_ROWS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static GROUPED_DECODE_ROWS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static DECODE_ROWS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static GQA_WIDE:std::cell::Cell<u64>=const{std::cell::Cell::new(0)};
    static ONLINE_ROWS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static DENSE_ROWS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static GQA_ROWS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

impl CpuScalar {
    /// Successful grouped single-row strict K dispatches on the submitting thread.
    pub fn k_panel_row_groups() -> u64 {
        K_ROW_GROUPS.get()
    }

    /// Successful strict GGML Q4_K projection rows on this thread.
    pub fn q4_k_panel_rows() -> u64 {
        Q4_K_PANEL_ROWS.get()
    }

    /// Successful strict GGML Q5_K projection rows on this thread.
    pub fn q5_panel_rows() -> u64 {
        Q5_PANEL_ROWS.get()
    }

    /// Successful strict GGML Q6_K projection rows on this thread.
    pub fn q6_panel_rows() -> u64 {
        Q6_PANEL_ROWS.get()
    }

    /// Successful F16 or BF16 projections retaining compact weights.
    pub fn compact_projection_calls() -> u64 {
        COMPACT_PROJECTIONS.get()
    }

    /// Completed native BF16 matrix products on the caller thread.
    pub fn bf16_prefill_calls() -> u64 {
        BF16_PREFILL.get()
    }

    /// Completed integer projection calls on this thread, in Q4_K, Q5_K,
    /// Q6_K, Q8_0 order. Excludes strict, failed and native QIF operations.
    pub fn integer_projection_calls() -> [u64; 4] {
        INTEGER_PROJECTIONS.get()
    }

    /// Successful K activation quantizations, one per group or single projection.
    pub fn k_input_batches() -> u64 {
        K_INPUT_BATCHES.get()
    }

    #[cfg(feature = "simd")]
    fn record_k(index: usize, count: usize) {
        if count > 0 {
            K_INPUT_BATCHES.set(K_INPUT_BATCHES.get().wrapping_add(1));
            for _ in 0..count {
                Self::record_integer(index);
            }
        }
    }

    #[cfg(feature = "simd")]
    fn record_integer(index: usize) {
        let mut counts = INTEGER_PROJECTIONS.get();
        counts[index] = counts[index].wrapping_add(1);
        INTEGER_PROJECTIONS.set(counts);
    }

    /// Number of completed W8A8 output projections using panels.
    pub fn q8_panel_calls() -> u64 {
        let (avx2, vnni) = Self::q8_panel_counts();
        avx2.wrapping_add(vnni)
    }

    /// Completed W8A8 panels on this caller, in AVX2 and AVX-512 VNNI order.
    pub fn q8_panel_counts() -> (u64, u64) {
        Q8_PANELS.get()
    }

    #[cfg(feature = "simd")]
    fn q8_panel_kernel(&self) -> Option<quantinfer_backend_cpu_simd::PanelKernel<8>> {
        self.integer_dot?;
        quantinfer_backend_cpu_simd::PanelKernel::select_q8(self.float_isa()?)
    }

    /// Adapter rows completed without materializing a full output delta.
    pub fn lora_rows() -> u64 {
        LORA_ROWS.get()
    }

    /// Causal query rows evaluated directly on paged F32 storage.
    pub fn gqa_paged_rows() -> u64 {
        PAGED_ROWS.get()
    }

    /// Successful single-query calls, summed across layers on the caller.
    pub fn gqa_decode_rows() -> u64 {
        DECODE_ROWS.get()
    }

    /// Decode rows which traversed four adjacent F32 KV heads at a time.
    pub fn gqa_grouped_decode_rows() -> u64 {
        GROUPED_DECODE_ROWS.get()
    }

    /// Completed AVX-512 8x2 rows, a subset of gqa_prefill_rows.
    pub fn gqa_wide_rows() -> u64 {
        GQA_WIDE.get()
    }

    /// Completed online softmax rows across all layers on this caller.
    pub fn gqa_online_rows() -> u64 {
        ONLINE_ROWS.get()
    }

    /// Dense variable-head SIMD query rows across prefill and decode.
    pub fn gqa_dense_rows() -> u64 {
        DENSE_ROWS.get()
    }

    /// Specialized SIMD GQA prefill rows, summed across layers on this caller.
    pub fn gqa_prefill_rows() -> u64 {
        GQA_ROWS.get()
    }
}

#[cfg(feature = "simd")]
impl CpuScalar {
    fn dense_gqa(
        &self,
        input: quantinfer_kernel::GqaPrefill<'_>,
        output: &mut [f32],
        scores: &mut Vec<f32>,
    ) -> Result<usize> {
        if self.float_isa().is_none() || !matches!(input.head_dim, 64 | 128 | 256) {
            return Ok(0);
        }
        let rows = quantinfer_backend_cpu_simd::DenseAttention {
            queries: input.queries,
            keys: input.keys,
            values: input.values,
            query_heads: input.query_heads,
            kv_heads: input.key_value_heads,
            head_dim: input.head_dim,
            start: input.start_position,
        }
        .apply(output, scores)
        .ok_or_else(|| {
            KernelError::InvalidInput("inconsistent dense attention buffers or scratch".into())
        })?;
        DENSE_ROWS.set(DENSE_ROWS.get().wrapping_add(rows as u64));
        Ok(rows)
    }

    fn compact_gqa<T: quantinfer_backend_cpu_simd::KvElement>(
        &self,
        input: quantinfer_kernel::GqaPrefill<'_, T>,
        output: &mut [f32],
        scores: &mut Vec<f32>,
    ) -> Result<bool> {
        use super::CpuIsa;
        if (input.query_heads, input.key_value_heads, input.head_dim) != (16, 8, 128)
            || !matches!(self.config.isa.effective(), CpuIsa::Avx2 | CpuIsa::Avx512)
            || CpuIsa::Avx2.effective() != CpuIsa::Avx2
        {
            return Ok(false);
        }
        if input.queries.len() == 2048 {
            let hit = self.decode_group(input, output, true)?;
            if hit {
                DECODE_ROWS.set(DECODE_ROWS.get().wrapping_add(1));
            }
            return Ok(hit);
        }
        // A full compact tile feeds both query heads at eight positions.
        // Keep narrow tiles and their existing tails on unaligned chunks.
        let count = input.queries.len() / 2048;
        let wide =
            self.config.isa.effective() == CpuIsa::Avx512 && count >= 32 && count.is_multiple_of(8);
        let rows = self.tiled_prefill(input, output, scores, wide)?;
        if wide {
            GQA_WIDE.set(GQA_WIDE.get().wrapping_add(rows as u64));
        }
        if self.gqa_tail(input, output, rows)? != count {
            return Err(KernelError::InvalidInput(
                "unavailable compact GQA tail".into(),
            ));
        }
        GQA_ROWS.set(GQA_ROWS.get().wrapping_add(rows as u64));
        Ok(true)
    }

    // The tile kernels have already validated the full causal range and
    // restored any output borrowed as scratch. Count only complete tiles
    // in GQA_ROWS and keep these single-row calls out of decode telemetry.
    fn gqa_tail<T: quantinfer_backend_cpu_simd::KvElement>(
        &self,
        input: quantinfer_kernel::GqaPrefill<'_, T>,
        output: &mut [f32],
        rows: usize,
    ) -> Result<usize> {
        let queries = input.queries.as_chunks::<2048>().0;
        for (i, dst) in output
            .as_chunks_mut::<2048>()
            .0
            .iter_mut()
            .enumerate()
            .skip(rows)
        {
            let single = quantinfer_kernel::GqaPrefill {
                queries: &queries[i],
                start_position: input.start_position + i,
                ..input
            };
            if !self.decode_group(single, dst, false)? {
                return Ok(i);
            }
        }
        Ok(output.len() / 2048)
    }

    fn decode_group<T: quantinfer_backend_cpu_simd::KvElement>(
        &self,
        input: quantinfer_kernel::GqaPrefill<'_, T>,
        output: &mut [f32],
        count_decode: bool,
    ) -> Result<bool> {
        use super::CpuIsa;
        use quantinfer_backend_cpu_simd::{GqaDecode, SimdIsa};
        use rayon::prelude::*;
        if (input.query_heads, input.key_value_heads, input.head_dim) != (16, 8, 128) {
            return Ok(false);
        }
        let isa = match self.config.isa.effective() {
            CpuIsa::Avx2 => SimdIsa::Avx2,
            CpuIsa::Avx512 => SimdIsa::Avx512,
            _ => return Ok(false),
        };
        let Some(kernel) = GqaDecode::for_isa(isa) else {
            return Ok(false);
        };
        let invalid = || KernelError::InvalidInput("inconsistent GQA decode buffers".into());
        let end = input
            .start_position
            .checked_add(1)
            .and_then(|n| n.checked_mul(T::ROW))
            .ok_or_else(invalid)?;
        if input.queries.len() != 2048
            || output.len() != 2048
            || input.keys.len() != input.values.len()
            || !input.keys.len().is_multiple_of(T::ROW)
            || input.keys.len() < end
        {
            return Err(invalid());
        }
        let threads = if input.start_position >= 511 {
            self.effective_threads()
        } else {
            1
        };
        let heads = GqaDecode::pairs_per_task::<T>(end / T::ROW, threads);
        let width = heads * 256;
        let compute = |(i, out): (usize, &mut [f32])| {
            let q = &input.queries[i * width..][..width];
            let k = &input.keys[..end];
            let v = &input.values[..end];
            if heads == 4 {
                kernel.four_pairs(i * heads, q, k, v, out);
            } else {
                kernel.pair(i, q, k, v, out);
            }
        };
        if threads > 1 {
            Self::pool_for(threads)?
                .install(|| output.par_chunks_mut(width).enumerate().for_each(compute));
        } else {
            output.chunks_mut(width).enumerate().for_each(compute);
        }
        if count_decode && heads == 4 {
            GROUPED_DECODE_ROWS.set(GROUPED_DECODE_ROWS.get().wrapping_add(1));
        }

        Ok(true)
    }
}

#[cfg(feature = "simd")]
macro_rules! k_integer_group {
    ($group:ident,$one:ident,$ty:ty,$dot:ident,$four:ident,$index:literal,$activation:ident,$quantize:ident) => {
        fn $group(&self, lhs: &Tensor, weights: &[&$ty]) -> Result<Vec<Tensor>> {
            let Some(dot) = self.integer_dot else {
                return weights.iter().map(|w| self.$one(lhs, w)).collect();
            };
            self.k_group(
                lhs,
                weights,
                |w| (w.shape(), w.blocks()),
                quantinfer_backend_cpu_simd::$activation::$quantize,
                |x, w| dot.$dot(x, w),
                |x, w| dot.$four(x, w),
                quantinfer_backend_cpu_simd::KRows32::$dot,
            )
            .inspect(|out| Self::record_k($index, out.len()))
        }
    };
}

impl KernelBackend for CpuScalar {
    #[cfg(feature = "simd")]
    fn gqa_paged(
        &self,
        input: quantinfer_kernel::PagedGqa<'_>,
        output: &mut [f32],
        scores: &mut Vec<f32>,
    ) -> Result<bool> {
        if (input.query_heads, input.key_value_heads, input.head_dim) != (16, 8, 128) {
            return Ok(false);
        }
        let Some(kernel) = self
            .float_isa()
            .and_then(quantinfer_backend_cpu_simd::GqaDecode::for_isa)
        else {
            return Ok(false);
        };
        let rows = input.queries.len() / 2048;
        self.paged_attention(input, output, scores, kernel)?;
        PAGED_ROWS.set(PAGED_ROWS.get().wrapping_add(rows as u64));
        Ok(true)
    }

    #[cfg(feature = "simd")]
    fn supports_q4_panels(&self) -> bool {
        self.panel_kernel().is_some()
    }

    #[cfg(feature = "simd")]
    fn supports_q4_panel_row_selection(&self) -> bool {
        // Keep the activation quantization, validation and AMX tiling of
        // dynamic Q8 prefill independent of the requested output rows.
        self.q8_dot.is_none() && self.supports_q4_panels()
    }

    #[cfg(feature = "simd")]
    fn supports_f32_panel_row_selection(&self) -> bool {
        // Fused prefill changes rounding at eight rows. Only ordered F32
        // panels use the same multiply/add sequence as a single row.
        self.float_prefill == super::config::FloatPrefill::Strict
            && !self.online
            && self.float_isa().is_some()
            && self.effective_threads() <= 2
    }

    #[cfg(feature = "simd")]
    fn supports_kv_only_prefill(&self, dtype: quantinfer_core::DType) -> bool {
        use quantinfer_core::DType;
        !self.online
            && match dtype {
                DType::F32 => self.supports_f32_panel_row_selection(),
                DType::Q4_0 => self.supports_q4_panel_row_selection(),
                DType::Q4_K | DType::Q5_K | DType::Q6_K => {
                    self.supports_k_panel_row_selection(dtype)
                }
                _ => false,
            }
    }

    #[cfg(feature = "simd")]
    fn supports_last_query_prefill(&self, dtype: quantinfer_core::DType) -> bool {
        self.supports_kv_only_prefill(dtype) && self.effective_threads() <= 2
    }

    #[cfg(feature = "simd")]
    fn matmul_q4_panels(
        &self,
        lhs: &Tensor,
        rhs: &quantinfer_core::Q4OutputPanels,
    ) -> Result<Tensor> {
        Ok(self
            .matmul_panels(lhs, &[rhs])?
            .pop()
            .expect("one panel projection"))
    }

    #[cfg(feature = "simd")]
    fn matmul_q4_panel_group(
        &self,
        lhs: &Tensor,
        weights: &[&quantinfer_core::Q4OutputPanels],
    ) -> Result<Vec<Tensor>> {
        self.matmul_panels(lhs, weights)
    }

    #[cfg(feature = "simd")]
    fn try_k_panel_row_group(
        &self,
        lhs: &Tensor,
        weights: quantinfer_kernel::KPanelGroup<'_>,
    ) -> Result<Option<Vec<Tensor>>> {
        use quantinfer_kernel::KPanelGroup;

        macro_rules! project {
            ($weights:ident, $kernel:expr, $counter:ident, $row:ident) => {{
                let Some(kernel) = $kernel else {
                    return Ok(None);
                };
                let output = self.strict_k_row_group(
                    lhs,
                    $weights,
                    |w| (w.shape(), w.panels()),
                    |x, w, y| kernel.$row(x, w, y),
                )?;
                if let Some(rows) = &output {
                    $counter.set($counter.get().wrapping_add(rows.len() as u64));
                    K_ROW_GROUPS.set(K_ROW_GROUPS.get().wrapping_add(1));
                }
                Ok::<_, KernelError>(output)
            }};
        }
        macro_rules! quad {
            ($weights:ident, $h:literal, $counter:ident) => {{
                let output = project!(
                    $weights,
                    self.strict_affine_kernel::<$h>(),
                    $counter,
                    row_quad
                )?;
                if let Some(rows) = &output {
                    Self::record_quad_affine_gemv(rows.len());
                }
                Ok(output)
            }};
        }
        match weights {
            KPanelGroup::Q4(w) if w.iter().all(|p| self.quad_affine_decode(p.shape().dims())) => {
                quad!(w, 0, Q4_K_PANEL_ROWS)
            }
            KPanelGroup::Q5(w) if w.iter().all(|p| self.quad_affine_decode(p.shape().dims())) => {
                quad!(w, 32, Q5_PANEL_ROWS)
            }
            KPanelGroup::Q4(w) if w.iter().all(|p| self.pair_q4_k_decode(p.shape().dims())) => {
                let output = project!(
                    w,
                    self.strict_affine_kernel::<0>(),
                    Q4_K_PANEL_ROWS,
                    row_pair
                )?;
                if let Some(rows) = &output {
                    Self::record_paired_q4_k_gemv(rows.len());
                }
                Ok(output)
            }
            KPanelGroup::Q4(w) => {
                project!(w, self.strict_affine_kernel::<0>(), Q4_K_PANEL_ROWS, row)
            }
            KPanelGroup::Q5(w) => {
                project!(w, self.strict_affine_kernel::<32>(), Q5_PANEL_ROWS, row)
            }
            KPanelGroup::Q6(w) => project!(w, self.strict_q6_kernel(), Q6_PANEL_ROWS, row),
        }
    }

    #[cfg(feature = "simd")]
    fn supports_k_panel_row_selection(&self, dtype: quantinfer_core::DType) -> bool {
        use quantinfer_core::DType;
        match dtype {
            DType::Q4_K => self.supports_q4_k_panels(),
            DType::Q5_K => self.supports_q5_k_panels(),
            DType::Q6_K => self.supports_q6_k_panels(),
            _ => false,
        }
    }

    #[cfg(feature = "simd")]
    fn supports_q4_k_panels(&self) -> bool {
        self.strict_affine_kernel::<0>().is_some()
    }
    #[cfg(feature = "simd")]
    fn matmul_q4_k_panels(
        &self,
        lhs: &Tensor,
        rhs: &quantinfer_core::Q4KOutputPanels,
    ) -> Result<Tensor> {
        if !self.supports_q4_k_panels() {
            return self.matmul_q4_k_output_rows(lhs, &quantinfer_kernel::q4_k_output_rows(rhs)?);
        }
        let y = self.strict_affine_panels(lhs, rhs)?;
        Q4_K_PANEL_ROWS.set(
            Q4_K_PANEL_ROWS
                .get()
                .wrapping_add(y.shape().dims()[0] as u64),
        );
        Ok(y)
    }

    #[cfg(feature = "simd")]
    fn supports_q5_k_panels(&self) -> bool {
        self.strict_affine_kernel::<32>().is_some()
    }
    #[cfg(feature = "simd")]
    fn matmul_q5_k_panels(
        &self,
        lhs: &Tensor,
        rhs: &quantinfer_core::Q5KOutputPanels,
    ) -> Result<Tensor> {
        if !self.supports_q5_k_panels() {
            return self.matmul_q5_k_output_rows(lhs, &quantinfer_kernel::q5_k_output_rows(rhs)?);
        }
        let y = self.strict_affine_panels(lhs, rhs)?;
        Q5_PANEL_ROWS.set(Q5_PANEL_ROWS.get().wrapping_add(y.shape().dims()[0] as u64));
        Ok(y)
    }

    #[cfg(feature = "simd")]
    fn supports_q6_k_panels(&self) -> bool {
        self.strict_q6_kernel().is_some()
    }
    #[cfg(feature = "simd")]
    fn matmul_q6_k_panels(
        &self,
        lhs: &Tensor,
        rhs: &quantinfer_core::Q6KOutputPanels,
    ) -> Result<Tensor> {
        if !self.supports_q6_k_panels() {
            return self.matmul_q6_k_output_rows(lhs, &rhs.to_output_rows()?);
        }
        let y = self.strict_q6_panels(lhs, rhs)?;
        Q6_PANEL_ROWS.set(Q6_PANEL_ROWS.get().wrapping_add(y.shape().dims()[0] as u64));
        Ok(y)
    }

    #[cfg(feature = "simd")]
    fn supports_q8_panels(&self) -> bool {
        self.q8_panel_kernel().is_some()
    }

    #[cfg(feature = "simd")]
    fn matmul_q8_panels(
        &self,
        lhs: &Tensor,
        rhs: &quantinfer_core::Q8OutputPanels,
    ) -> Result<Tensor> {
        Ok(self
            .matmul_q8_panel_group(lhs, &[rhs])?
            .pop()
            .expect("one panel projection"))
    }

    #[cfg(feature = "simd")]
    fn matmul_q8_panel_group(
        &self,
        lhs: &Tensor,
        weights: &[&quantinfer_core::Q8OutputPanels],
    ) -> Result<Vec<Tensor>> {
        let Some(kernel) = self.q8_panel_kernel() else {
            return weights
                .iter()
                .map(|w| self.matmul_q8_0_output_rows(lhs, &w.output_rows()?))
                .collect();
        };
        if weights.is_empty() {
            return Ok(vec![]);
        }
        let input = self.panel_input(lhs, weights, kernel)?;
        let out = self.project_panels(input, weights, kernel)?;
        let (avx2, vnni) = Self::q8_panel_counts();
        let calls = out.len() as u64;
        Q8_PANELS.set(if kernel.lanes == 16 {
            (avx2, vnni.wrapping_add(calls))
        } else {
            (avx2.wrapping_add(calls), vnni)
        });
        for _ in &out {
            Self::record_integer(3);
        }
        Ok(out)
    }

    #[cfg(feature = "simd")]
    fn gqa_decode(
        &self,
        input: quantinfer_kernel::GqaPrefill<'_>,
        output: &mut [f32],
    ) -> Result<bool> {
        if (input.query_heads, input.key_value_heads, input.head_dim) != (16, 8, 128) {
            if input.query_heads.checked_mul(input.head_dim) != Some(input.queries.len()) {
                return Ok(false);
            }
            return self
                .dense_gqa(input, output, &mut Vec::new())
                .map(|n| n == 1);
        }
        let hit = self.decode_group(input, output, true)?;
        if hit {
            DECODE_ROWS.set(DECODE_ROWS.get().wrapping_add(1));
        }
        Ok(hit)
    }

    #[cfg(feature = "simd")]
    fn gqa_f16(
        &self,
        input: quantinfer_kernel::GqaPrefill<'_, half::f16>,
        output: &mut [f32],
        scores: &mut Vec<f32>,
    ) -> Result<bool> {
        self.compact_gqa(input, output, scores)
    }

    #[cfg(feature = "simd")]
    fn gqa_q8_0(
        &self,
        input: quantinfer_kernel::GqaPrefill<'_, quantinfer_core::Q8_0Block>,
        output: &mut [f32],
        scores: &mut Vec<f32>,
    ) -> Result<bool> {
        self.compact_gqa(input, output, scores)
    }

    #[cfg(feature = "simd")]
    fn gqa_prefill_with_scratch(
        &self,
        input: quantinfer_kernel::GqaPrefill<'_>,
        output: &mut [f32],
        scores: &mut Vec<f32>,
    ) -> Result<usize> {
        use super::CpuIsa;
        if (input.query_heads, input.key_value_heads, input.head_dim) != (16, 8, 128) {
            return self.dense_gqa(input, output, scores);
        }
        let isa = self.config.isa.effective();
        if !matches!(isa, CpuIsa::Avx2 | CpuIsa::Avx512) {
            return Ok(0);
        }
        let count = input.queries.len() / 2048;
        let end = input.start_position.saturating_add(count);
        let rows = if self.online {
            let rows = self.online_prefill(input, output)?;
            ONLINE_ROWS.set(ONLINE_ROWS.get().wrapping_add(rows as u64));
            rows
        } else if count < 16 && end <= 2048 {
            // Tiny chunks can borrow the uncomputed output suffix.
            self.gqa_prefill_prefix(input, output)?
        } else if isa == CpuIsa::Avx512 && end < 128 {
            // The complete prefix needs at most 32 KiB of stack scores.
            // Keep the 8 KiB bound for the shortest prompts.
            let (wide, narrow) = if end <= 32 {
                Self::short_wide::<{ 32 * 64 }>(input, output)?
            } else {
                Self::short_wide::<{ 128 * 64 }>(input, output)?
            };
            GQA_WIDE.set(GQA_WIDE.get().wrapping_add(wide as u64));
            GQA_ROWS.set(GQA_ROWS.get().wrapping_add((wide + narrow) as u64));
            wide + narrow
        } else {
            // Longer prefixes retain the parallel split for aligned rows.
            let wide = isa == CpuIsa::Avx512
                && end >= 128
                && (32..=128).contains(&count)
                // Use the existing stack budget for a short prefix or
                // the narrow path's batched score budget on longer ones.
                && (count.is_multiple_of(8) || end <= 256 || (count >= 64 && end <= 2048));
            let rows = self.tiled_prefill(input, output, scores, wide)?;
            if wide {
                GQA_WIDE.set(GQA_WIDE.get().wrapping_add((rows / 8 * 8) as u64));
            }
            GQA_ROWS.set(GQA_ROWS.get().wrapping_add(rows as u64));
            rows
        };
        if rows < count {
            if end <= 4096 {
                return self.gqa_tail(input, output, rows);
            }
            if !self.online {
                return self.ordered_suffix(input, output, scores, rows);
            }
        }
        Ok(rows)
    }

    #[cfg(feature = "simd")]
    fn gqa_prefill_prefix(
        &self,
        input: quantinfer_kernel::GqaPrefill<'_>,
        output: &mut [f32],
    ) -> Result<usize> {
        use super::CpuIsa;
        if (input.query_heads, input.key_value_heads, input.head_dim) != (16, 8, 128)
            || !matches!(self.config.isa.effective(), CpuIsa::Avx2 | CpuIsa::Avx512)
        {
            return Ok(0);
        }
        let rows = quantinfer_backend_cpu_simd::gqa_prefill_16x8x128(
            input.queries,
            input.keys,
            input.values,
            input.start_position,
            output,
        )
        .ok_or_else(|| KernelError::InvalidInput("inconsistent GQA prefill buffers".into()))?;
        if rows > 0 {
            GQA_ROWS.set(GQA_ROWS.get().wrapping_add(rows as u64));
        }
        Ok(rows)
    }

    fn backend_id(&self) -> Option<quantinfer_kernel::BackendId> {
        Some(quantinfer_kernel::BackendId::Cpu)
    }

    fn with_forward_backend<R>(&self, run: impl FnOnce(&Self) -> R) -> R {
        // available_parallelism can read affinity and cgroup files. Avoid
        // a new query at each projection, without caching across requests.
        let mut local = *self;
        local.forward_threads = std::num::NonZeroUsize::new(self.current_thread_limit());
        run(&local)
    }

    fn reuse_workspace(&self) -> bool {
        self.config.workspace_reuse
    }

    fn supports_packed_q4_0(&self) -> bool {
        true
    }

    #[cfg(feature = "simd")]
    fn supports_tied_bf16(&self) -> bool {
        self.float_isa()
            .and_then(quantinfer_backend_cpu_simd::TiedHead::for_isa)
            .is_some()
    }

    fn supports_shared_transposed_f32(&self) -> bool {
        true
    }

    fn matmul_q4_0_packed(&self, lhs: &Tensor, rhs: &PackedQuantizedTensor4) -> Result<Tensor> {
        self.matmul_packed_q4(lhs, rhs, false)
    }

    fn matmul_q4_0_packed_output_rows(
        &self,
        lhs: &Tensor,
        rhs: &PackedQuantizedTensor4,
    ) -> Result<Tensor> {
        self.matmul_packed_q4(lhs, rhs, true)
    }

    fn matmul_q8_0_output_rows(&self, lhs: &Tensor, rhs: &QuantizedTensor) -> Result<Tensor> {
        #[cfg(feature = "simd")]
        if let Some(dot) = self.integer_dot {
            return self
                .integer_rows(
                    lhs,
                    rhs.shape(),
                    rhs.blocks(),
                    quantinfer_backend_cpu_simd::ActivationQ8::quantize_blocks,
                    |x, w| dot.q8(x, w),
                    |x, w| dot.q8_four(x, w),
                )
                .inspect(|_| Self::record_integer(3));
        }
        #[cfg(feature = "simd")]
        if let Some(dot) = self.config.isa.quantized_dot() {
            return self.matmul_output_rows_q8_simd(lhs, rhs.shape(), rhs.blocks(), dot);
        }
        self.matmul_output_rows(
            lhs,
            rhs.shape(),
            rhs.blocks(),
            |block| (block.scale, &block.values),
            f32::from,
        )
    }

    fn matmul_q4_0_output_rows(&self, lhs: &Tensor, rhs: &QuantizedTensor4) -> Result<Tensor> {
        #[cfg(feature = "simd")]
        if let Some(dot) = self.config.isa.quantized_dot() {
            return self.matmul_output_rows_q4_simd(lhs, rhs.shape(), rhs.blocks(), dot);
        }
        self.matmul_output_rows(
            lhs,
            rhs.shape(),
            rhs.blocks(),
            |block| (block.scale, &block.values),
            |code| f32::from(code) - 8.0,
        )
    }

    #[cfg(feature = "simd")]
    fn supports_f32_panels(&self, shape: &[usize]) -> bool {
        self.f32_panel_kernel(shape).is_some()
    }

    #[cfg(feature = "simd")]
    fn matmul_f32_panels(
        &self,
        lhs: &Tensor,
        shape: &[usize],
        weights: &[[f32; 16]],
    ) -> Result<Tensor> {
        self.project_f32_panels(lhs, shape, weights)
    }

    #[cfg(feature = "simd")]
    fn supports_compact_float(&self, dtype: quantinfer_core::DType, shape: &[usize]) -> bool {
        matches!(shape,[k,n] if *k>0 && *n>0 && n.is_multiple_of(32))
            && self
                .float_isa()
                .and_then(|isa| quantinfer_backend_cpu_simd::FloatTile::compact(isa, dtype))
                .is_some()
    }

    #[cfg(feature = "simd")]
    fn try_compact_row_group(
        &self,
        lhs: &Tensor,
        weights: &[quantinfer_kernel::CompactProjection<'_>],
    ) -> Result<Option<Vec<Tensor>>> {
        let (rows, k) = self.expect_matrix(lhs, "lhs")?;
        if rows != 1
            || k < 64
            || !k.is_multiple_of(4)
            || !matches!(weights.len(), 2 | 3)
            || self.effective_threads() != 2
        {
            return Ok(None);
        }
        let dtype = weights[0].dtype;
        let Some(kernel) = self
            .float_isa()
            .and_then(|isa| quantinfer_backend_cpu_simd::RowGemv::compact(isa, dtype))
        else {
            return Ok(None);
        };
        let mut widths = [0; 3];
        for (d, w) in widths.iter_mut().zip(weights) {
            let &[inner, n] = w.shape else {
                return Ok(None);
            };
            if w.dtype != dtype
                || k != inner
                || !(512..=4096).contains(&n)
                || !n.is_multiple_of(32)
                || k.checked_mul(n) != Some(w.bits.len())
            {
                return Ok(None);
            }
            *d = n;
        }
        // Q versus K+V or gate versus up. With balanced contiguous
        // streams each worker owns whole matrices and output vectors.
        if widths[0] != widths[1] + widths[2] {
            return Ok(None);
        }
        let input = self.f32_values(lhs, "lhs")?;
        let mut output = widths[..weights.len()]
            .iter()
            .map(|&n| vec![0.; n])
            .collect::<Vec<_>>();
        let (a, b) = output.split_at_mut(1);
        let run = |w: &[quantinfer_kernel::CompactProjection<'_>], y: &mut [Vec<f32>]| {
            for (mat, row) in w.iter().zip(y) {
                let stride = row.len();
                kernel.accumulate(input, mat.bits, row, stride, 0);
            }
        };
        Self::pool_for(2)?
            .install(|| rayon::join(|| run(&weights[..1], a), || run(&weights[1..], b)));
        let output = output
            .into_iter()
            .map(|row| Tensor::from_f32(vec![1, row.len()], row))
            .collect::<quantinfer_core::Result<Vec<_>>>()?;
        COMPACT_PROJECTIONS.set(COMPACT_PROJECTIONS.get().wrapping_add(output.len() as u64));
        Self::record_compact_group(output.len());
        Ok(Some(output))
    }

    #[cfg(feature = "simd")]
    fn matmul_compact_float(
        &self,
        lhs: &Tensor,
        dtype: quantinfer_core::DType,
        shape: &[usize],
        bits: &[u16],
    ) -> Result<Tensor> {
        let (rows, inner) = self.expect_matrix(lhs, "lhs")?;
        let invalid = || KernelError::InvalidInput("invalid compact floating projection".into());
        let &[k, n] = shape else {
            return Err(invalid());
        };
        if k != inner
            || k == 0
            || n == 0
            || !n.is_multiple_of(32)
            || k.checked_mul(n) != Some(bits.len())
        {
            return Err(invalid());
        }
        if rows == 1 && inner >= 64 && inner.is_multiple_of(4) && n >= 512 {
            if let Some(kernel) = self
                .float_isa()
                .and_then(|isa| quantinfer_backend_cpu_simd::RowGemv::compact(isa, dtype))
            {
                let output = self.stream_row(self.f32_values(lhs, "lhs")?, bits, n, kernel)?;
                COMPACT_PROJECTIONS.set(COMPACT_PROJECTIONS.get().wrapping_add(1));
                return Ok(Tensor::from_f32(vec![1, n], output)?);
            }
        }
        use super::config::FloatPrefill;
        let native = self.float_prefill == FloatPrefill::Bf16
            && rows >= 8
            && dtype == quantinfer_core::DType::BF16;
        let kernel = self
            .float_isa()
            .and_then(|isa| {
                if native {
                    quantinfer_backend_cpu_simd::FloatTile::native_bf16(isa)
                } else if self.float_prefill == FloatPrefill::Fused && rows >= 8 {
                    quantinfer_backend_cpu_simd::FloatTile::compact_fma(isa, dtype)
                } else {
                    quantinfer_backend_cpu_simd::FloatTile::compact(isa, dtype)
                }
            })
            .ok_or_else(|| KernelError::Unsupported("compact projection ISA unavailable".into()))?;
        let x = self.f32_values(lhs, "lhs")?;
        let split = if dtype == quantinfer_core::DType::BF16
            && self.float_prefill != FloatPrefill::Strict
        {
            self.split_bf16_rows(x, bits, rows, inner, n)?
        } else {
            None
        };
        let output = match split {
            Some(y) => y,
            None => self.float_rows(x, bits, rows, inner, n, kernel)?,
        };
        COMPACT_PROJECTIONS.set(COMPACT_PROJECTIONS.get().wrapping_add(1));
        if native {
            BF16_PREFILL.set(BF16_PREFILL.get().wrapping_add(1));
        }
        Ok(Tensor::from_f32(vec![rows, n], output)?)
    }

    #[cfg(feature = "simd")]
    fn try_add_lora(
        &self,
        input: &Tensor,
        down: &Tensor,
        up: &Tensor,
        scale: f32,
        output: &mut Tensor,
    ) -> Result<bool> {
        use rayon::prelude::*;
        let Some(isa) = self.float_isa() else {
            return Ok(false);
        };
        let (m, k) = self.expect_matrix(input, "input")?;
        let (inner, rank) = self.expect_matrix(down, "LoRA down")?;
        let (r, n) = self.expect_matrix(up, "LoRA up")?;
        if k != inner || rank != r || output.shape().dims() != [m, n] {
            return Err(KernelError::InvalidInput(
                "inconsistent LoRA dimensions".into(),
            ));
        }
        let Some(tile) = quantinfer_backend_cpu_simd::LoraTile::new(
            isa,
            rank,
            down.as_f32()?,
            up.as_f32()?,
            scale,
        ) else {
            return Ok(false);
        };
        let input = input.as_f32()?;
        let output = output.as_f32_mut()?;
        let threads = self.effective_threads();
        if threads > 1
            && m >= 8
            && (input.len().saturating_add(output.len())).saturating_mul(rank) >= 32768
        {
            Self::pool_for(threads)?.install(|| {
                input
                    .par_chunks(4 * k)
                    .zip(output.par_chunks_mut(4 * n))
                    .for_each(|(x, y)| tile.apply(x, y))
            });
        } else {
            tile.apply(input, output);
        }
        LORA_ROWS.set(LORA_ROWS.get().wrapping_add(m as u64));
        Ok(true)
    }

    fn matmul(&self, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
        let (m, k) = self.expect_matrix(lhs, "lhs")?;
        let (rhs_k, n) = self.expect_matrix(rhs, "rhs")?;
        if k != rhs_k {
            return Err(KernelError::InvalidInput(format!(
                "matmul dimensions do not align: lhs is {m}x{k}, rhs is {rhs_k}x{n}"
            )));
        }
        let lhs_values = self.f32_values(lhs, "lhs")?;
        #[cfg(feature = "simd")]
        if let Some(panels) = rhs.tied_bf16_panels(true) {
            if let Some(kernel) = self
                .float_isa()
                .and_then(quantinfer_backend_cpu_simd::TiedHead::for_isa)
            {
                return self.matmul_tied_head(lhs_values, panels, m, k, n, kernel);
            }
        }
        if let Some(values) = rhs.shared_transpose_source_f32() {
            return self.matmul_shared_transpose(lhs_values, values, m, k, n);
        }
        let rhs_values = self.f32_values(rhs, "rhs")?;
        let output = self.matmul_rows(lhs_values, rhs_values, m, k, n)?;
        Ok(Tensor::from_f32(vec![m, n], output)?)
    }

    fn matmul_q8_0(&self, lhs: &Tensor, rhs: &QuantizedTensor) -> Result<Tensor> {
        let (m, k) = self.expect_matrix(lhs, "lhs")?;
        let rhs_shape = rhs.shape().dims();
        if rhs_shape.len() != 2 || rhs_shape[0] != k {
            return Err(KernelError::InvalidInput(
                "Q8_0 rhs must be a rank-2 matrix with a matching inner dimension".to_owned(),
            ));
        }
        let n = rhs_shape[1];
        let lhs_values = self.f32_values(lhs, "lhs")?;
        #[cfg(feature = "simd")]
        if let Some(kernel) = self.config.isa.quantized_add() {
            let output = self.matmul_rows_blocks(
                lhs_values,
                m,
                k,
                n,
                |output, index, left| {
                    let block = &rhs.blocks()[index];
                    kernel.q8(output, left, block.scale, &block.values);
                },
                |index| self.quantized_value(rhs, index),
            )?;
            return Ok(Tensor::from_f32(vec![m, n], output)?);
        }
        let output = self.matmul_rows_blocks(
            lhs_values,
            m,
            k,
            n,
            |output, index, left| {
                let block = &rhs.blocks()[index];
                // Decode each contiguous block once. Keep the original scale,
                // multiply and per-output accumulation order (no reassociation).
                for (output, &code) in output.iter_mut().zip(&block.values) {
                    *output += left * (block.scale * f32::from(code));
                }
            },
            |index| self.quantized_value(rhs, index),
        )?;
        Ok(Tensor::from_f32(vec![m, n], output)?)
    }

    fn matmul_q4_0(&self, lhs: &Tensor, rhs: &QuantizedTensor4) -> Result<Tensor> {
        let (m, k) = self.expect_matrix(lhs, "lhs")?;
        let rhs_shape = rhs.shape().dims();
        if rhs_shape.len() != 2 || rhs_shape[0] != k {
            return Err(KernelError::InvalidInput(
                "Q4_0 rhs must be a rank-2 matrix with a matching inner dimension".to_owned(),
            ));
        }
        let n = rhs_shape[1];
        let lhs_values = self.f32_values(lhs, "lhs")?;
        #[cfg(feature = "simd")]
        if let Some(kernel) = self.config.isa.quantized_add() {
            let output = self.matmul_rows_blocks(
                lhs_values,
                m,
                k,
                n,
                |output, index, left| {
                    let block = &rhs.blocks()[index];
                    kernel.q4(output, left, block.scale, &block.values);
                },
                |index| self.quantized_value_q4_0(rhs, index),
            )?;
            return Ok(Tensor::from_f32(vec![m, n], output)?);
        }
        let output = self.matmul_rows_with(lhs_values, m, k, n, |index| {
            self.quantized_value_q4_0(rhs, index)
        })?;
        Ok(Tensor::from_f32(vec![m, n], output)?)
    }

    fn matmul_q4_k(&self, lhs: &Tensor, rhs: &QuantizedTensorQ4K) -> Result<Tensor> {
        let (m, k) = self.expect_matrix(lhs, "lhs")?;
        let rhs_shape = rhs.shape().dims();
        if rhs_shape.len() != 2 || rhs_shape[0] != k {
            return Err(KernelError::InvalidInput(
                "Q4_K rhs must be a rank-2 matrix with a matching inner dimension".to_owned(),
            ));
        }
        let n = rhs_shape[1];
        let lhs_values = self.f32_values(lhs, "lhs")?;
        let output = self.native_q4_k(lhs_values, m, k, n, rhs.blocks())?;
        Ok(Tensor::from_f32(vec![m, n], output)?)
    }

    fn matmul_q5_k(&self, lhs: &Tensor, rhs: &QuantizedTensorQ5K) -> Result<Tensor> {
        let (m, k) = self.expect_matrix(lhs, "lhs")?;
        let rhs_shape = rhs.shape().dims();
        if rhs_shape.len() != 2 || rhs_shape[0] != k {
            return Err(KernelError::InvalidInput(
                "Q5_K rhs must be a rank-2 matrix with a matching inner dimension".to_owned(),
            ));
        }
        let n = rhs_shape[1];
        let lhs_values = self.f32_values(lhs, "lhs")?;
        let output = self.native_q5_k(lhs_values, m, k, n, rhs.blocks())?;
        Ok(Tensor::from_f32(vec![m, n], output)?)
    }

    fn matmul_q6_k(&self, lhs: &Tensor, rhs: &QuantizedTensorQ6K) -> Result<Tensor> {
        let (m, k) = self.expect_matrix(lhs, "lhs")?;
        let rhs_shape = rhs.shape().dims();
        if rhs_shape.len() != 2 || rhs_shape[0] != k {
            return Err(KernelError::InvalidInput(
                "Q6_K rhs must be a rank-2 matrix with a matching inner dimension".to_owned(),
            ));
        }
        let n = rhs_shape[1];
        let lhs_values = self.f32_values(lhs, "lhs")?;
        let output = self.native_q6_k(lhs_values, m, k, n, rhs.blocks())?;
        Ok(Tensor::from_f32(vec![m, n], output)?)
    }

    #[cfg(feature = "simd")]
    fn supports_k_groups(&self) -> bool {
        self.integer_dot.is_some()
    }

    #[cfg(feature = "simd")]
    k_integer_group!(
        matmul_q4_k_group,
        matmul_q4_k_output_rows,
        QuantizedTensorQ4K,
        local_q4,
        local_q4_four,
        0,
        AffineQ8K,
        quantize_halves
    );
    #[cfg(feature = "simd")]
    k_integer_group!(
        matmul_q5_k_group,
        matmul_q5_k_output_rows,
        QuantizedTensorQ5K,
        local_q5,
        local_q5_four,
        1,
        AffineQ8K,
        quantize_affine
    );
    #[cfg(feature = "simd")]
    k_integer_group!(
        matmul_q6_k_group,
        matmul_q6_k_output_rows,
        QuantizedTensorQ6K,
        q6,
        q6_four,
        2,
        ActivationQ8K,
        quantize_blocks
    );

    fn matmul_q4_k_output_rows(&self, lhs: &Tensor, rhs: &QuantizedTensorQ4K) -> Result<Tensor> {
        #[cfg(feature = "simd")]
        if let Some(dot) = self.integer_dot {
            if self.use_k_panel(lhs) {
                return self
                    .matmul_q4_k_group(lhs, &[rhs])
                    .map(|mut out| out.remove(0));
            }
            return self
                .integer_rows(
                    lhs,
                    rhs.shape(),
                    rhs.blocks(),
                    quantinfer_backend_cpu_simd::AffineQ8K::quantize_halves,
                    |x, w| dot.local_q4(x, w),
                    |x, w| dot.local_q4_four(x, w),
                )
                .inspect(|_| Self::record_k(0, 1));
        }
        self.matmul_output_rows_k(
            lhs,
            rhs.shape(),
            rhs.blocks(),
            Q4_K_BLOCK_SIZE,
            #[cfg(feature = "simd")]
            self.float_isa()
                .and_then(quantinfer_backend_cpu_simd::KDecode16::q4),
            self.decode_q4_k(rhs.blocks()),
        )
    }

    fn matmul_q5_k_output_rows(&self, lhs: &Tensor, rhs: &QuantizedTensorQ5K) -> Result<Tensor> {
        #[cfg(feature = "simd")]
        if let Some(dot) = self.integer_dot {
            if self.use_k_panel(lhs) {
                return self
                    .matmul_q5_k_group(lhs, &[rhs])
                    .map(|mut out| out.remove(0));
            }
            return self
                .integer_rows(
                    lhs,
                    rhs.shape(),
                    rhs.blocks(),
                    quantinfer_backend_cpu_simd::AffineQ8K::quantize_affine,
                    |x, w| dot.local_q5(x, w),
                    |x, w| dot.local_q5_four(x, w),
                )
                .inspect(|_| Self::record_k(1, 1));
        }
        self.matmul_output_rows_k(
            lhs,
            rhs.shape(),
            rhs.blocks(),
            Q4_K_BLOCK_SIZE,
            #[cfg(feature = "simd")]
            self.float_isa()
                .and_then(quantinfer_backend_cpu_simd::KDecode16::q5),
            self.decode_q5_k(rhs.blocks()),
        )
    }

    fn matmul_q6_k_output_rows(&self, lhs: &Tensor, rhs: &QuantizedTensorQ6K) -> Result<Tensor> {
        #[cfg(feature = "simd")]
        if let Some(dot) = self.integer_dot {
            if self.use_k_panel(lhs) {
                return self
                    .matmul_q6_k_group(lhs, &[rhs])
                    .map(|mut out| out.remove(0));
            }
            return self
                .integer_rows(
                    lhs,
                    rhs.shape(),
                    rhs.blocks(),
                    quantinfer_backend_cpu_simd::ActivationQ8K::quantize_blocks,
                    |x, w| dot.q6(x, w),
                    |x, w| dot.q6_four(x, w),
                )
                .inspect(|_| Self::record_k(2, 1));
        }
        self.matmul_output_rows_k(
            lhs,
            rhs.shape(),
            rhs.blocks(),
            Q4_K_BLOCK_SIZE,
            #[cfg(feature = "simd")]
            self.float_isa()
                .and_then(quantinfer_backend_cpu_simd::KDecode16::q6),
            self.decode_q6_k(rhs.blocks()),
        )
    }

    fn rms_norm(&self, input: &Tensor, weight: &Tensor, epsilon: f32) -> Result<Tensor> {
        let last_dim = self.expect_last_dim(input, "input")?;
        let weight_values = self.f32_values(weight, "weight")?;
        if weight.shape().dims() != [last_dim] || weight_values.len() != last_dim {
            return Err(KernelError::InvalidInput(
                "RMSNorm weight must match the input last dimension".to_owned(),
            ));
        }
        let input_values = self.f32_values(input, "input")?;
        let mut output = vec![0.0; input_values.len()];
        #[cfg(feature = "simd")]
        let done = if let Some(isa) = self
            .float_isa()
            .filter(|_| input_values.len() / last_dim >= 8)
        {
            quantinfer_backend_cpu_simd::rms_norm_rows_for_isa(
                isa,
                input_values,
                None,
                weight_values,
                epsilon,
                &mut output,
            )
        } else {
            0
        };
        #[cfg(not(feature = "simd"))]
        let done = 0;
        for row in done / last_dim..input_values.len() / last_dim {
            let start = row * last_dim;
            let values = &input_values[start..start + last_dim];
            let mean_square =
                values.iter().map(|value| value * value).sum::<f32>() / last_dim as f32;
            let inverse = (mean_square + epsilon).sqrt().recip();
            for column in 0..last_dim {
                output[start + column] = values[column] * inverse * weight_values[column];
            }
        }
        Ok(Tensor::from_f32(input.shape().clone(), output)?)
    }

    fn add_rms_norm(
        &self,
        hidden: &Tensor,
        mut projected: Tensor,
        weight: &Tensor,
        epsilon: f32,
    ) -> Result<(Tensor, Tensor)> {
        let width = self.expect_last_dim(hidden, "hidden")?;
        if width == 0 || hidden.shape() != projected.shape() || weight.shape().dims() != [width] {
            return Err(KernelError::InvalidInput(
                "invalid residual or RMSNorm weight shape".into(),
            ));
        }
        let w = weight.as_f32()?;
        let input = hidden.as_f32()?;
        let residual = projected.as_f32_mut()?;
        let mut normalized = Vec::with_capacity(input.len());
        #[cfg(feature = "simd")]
        if input.len() / width >= 8
            && matches!(
                self.config.isa.effective(),
                super::CpuIsa::Avx2 | super::CpuIsa::Avx512
            )
        {
            normalized.resize(input.len(), 0.);
            let done = quantinfer_backend_cpu_simd::rms_norm_rows(
                input,
                Some(residual),
                w,
                epsilon,
                &mut normalized,
            );
            normalized.truncate(done);
        }
        let done = normalized.len();
        for (src, dst) in input[done..]
            .chunks_exact(width)
            .zip(residual[done..].chunks_exact_mut(width))
        {
            let squares = src
                .iter()
                .zip(dst.iter_mut())
                .map(|(x, y)| {
                    let sum = *x + *y;
                    *y = sum;
                    sum * sum
                })
                .sum::<f32>();
            let inv = (squares / width as f32 + epsilon).sqrt().recip();
            normalized.extend(dst.iter().zip(w).map(|(x, scale)| x * inv * scale));
        }
        Ok((
            projected,
            Tensor::from_f32(hidden.shape().clone(), normalized)?,
        ))
    }

    fn rms_norm_rope(
        &self,
        mut input: Tensor,
        weight: &Tensor,
        epsilon: f32,
        cos: &[f32],
        sin: &[f32],
    ) -> Result<Tensor> {
        let &[tokens, heads, width] = input.shape().dims() else {
            return Err(KernelError::InvalidInput(
                "expected rank-three normalized RoPE input".into(),
            ));
        };
        let pairs = width / 2;
        if width == 0
            || !width.is_multiple_of(2)
            || weight.shape().dims() != [width]
            || sin.len() != cos.len()
            || (cos.len() != pairs && cos.len() != tokens * pairs)
        {
            return Err(KernelError::InvalidInput(
                "invalid normalized RoPE weights or tables".into(),
            ));
        }
        let w = weight.as_f32()?;
        #[cfg(feature = "simd")]
        if let Some(isa) = self.float_isa() {
            if quantinfer_backend_cpu_simd::rms_norm_rope_for_isa(
                isa,
                input.as_f32_mut()?,
                heads,
                w,
                epsilon,
                cos,
                sin,
            ) {
                return Ok(input);
            }
        }
        for (row, dst) in input.as_f32_mut()?.chunks_exact_mut(width).enumerate() {
            let base = if cos.len() == pairs {
                0
            } else {
                row / heads * pairs
            };
            let squares = dst.iter().map(|x| x * x).sum::<f32>();
            let inv = (squares / width as f32 + epsilon).sqrt().recip();
            let (lo, hi) = dst.split_at_mut(pairs);
            for i in 0..pairs {
                let a = lo[i] * inv * w[i];
                let b = hi[i] * inv * w[i + pairs];
                let (c, s) = (cos[base + i], sin[base + i]);
                lo[i] = a * c - b * s;
                hi[i] = a * s + b * c;
            }
        }
        Ok(input)
    }

    fn rms_norm_heads(&self, input: &Tensor, weight: &Tensor, epsilon: f32) -> Result<Tensor> {
        let dims = input.shape().dims();
        if dims.len() != 3 {
            return Err(KernelError::InvalidInput(
                "head RMSNorm input must have shape [tokens, heads, head_dim]".to_owned(),
            ));
        }
        self.rms_norm(input, weight, epsilon)
    }

    fn softmax(&self, input: &Tensor) -> Result<Tensor> {
        let last_dim = self.expect_last_dim(input, "input")?;
        let input_values = self.f32_values(input, "input")?;
        let mut output = vec![0.0; input_values.len()];
        for row in 0..input_values.len() / last_dim {
            let start = row * last_dim;
            let values = &input_values[start..start + last_dim];
            let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let dst = &mut output[start..start + last_dim];
            for (out, value) in dst.iter_mut().zip(values) {
                *out = (*value - maximum).exp();
            }
            let sum = dst.iter().copied().sum::<f32>();
            for out in dst {
                *out /= sum;
            }
        }
        Ok(Tensor::from_f32(input.shape().clone(), output)?)
    }

    fn silu_mul(&self, gate: &Tensor, up: &Tensor) -> Result<Tensor> {
        if gate.shape() != up.shape() {
            return Err(KernelError::InvalidInput(
                "SwiGLU inputs must have identical shapes".to_owned(),
            ));
        }
        let gate_values = self.f32_values(gate, "gate")?;
        let up_values = self.f32_values(up, "up")?;
        let output = gate_values
            .iter()
            .zip(up_values)
            .map(|(gate_value, up_value)| gate_value / (1.0 + (-gate_value).exp()) * up_value)
            .collect();
        Ok(Tensor::from_f32(gate.shape().clone(), output)?)
    }

    fn silu_mul_owned(&self, mut gate: Tensor, up: &Tensor) -> Result<Tensor> {
        if gate.shape() != up.shape() {
            return Err(KernelError::InvalidInput(
                "SwiGLU inputs must have identical shapes".into(),
            ));
        }
        let up = self.f32_values(up, "up")?;
        let values = gate.as_f32_mut()?;
        #[cfg(all(
            feature = "simd",
            target_arch = "x86_64",
            target_os = "linux",
            target_env = "gnu"
        ))]
        if self
            .float_isa()
            .is_some_and(|isa| quantinfer_backend_cpu_simd::swiglu_in_place_for(isa, values, up))
        {
            return Ok(gate);
        }
        for (g, u) in values.iter_mut().zip(up) {
            *g = *g / (1.0 + (-*g).exp()) * u;
        }
        Ok(gate)
    }

    fn apply_rope(&self, input: &Tensor, cos: &[f32], sin: &[f32]) -> Result<Tensor> {
        let dims = input.shape().dims();
        if dims.len() != 3 || !dims[2].is_multiple_of(2) {
            return Err(KernelError::InvalidInput(
                "RoPE input must have shape [tokens, heads, even_head_dim]".to_owned(),
            ));
        }
        let head_dim = dims[2];
        let pair_count = head_dim / 2;
        if cos.len() != pair_count && cos.len() != dims[0] * pair_count {
            return Err(KernelError::InvalidInput(
                "RoPE tables must have one row or one row per token".to_owned(),
            ));
        }
        if sin.len() != cos.len() {
            return Err(KernelError::InvalidInput(
                "RoPE cosine and sine tables must have identical lengths".to_owned(),
            ));
        }
        let input_values = self.f32_values(input, "input")?;
        let mut output = input_values.to_vec();
        for token in 0..dims[0] {
            for head in 0..dims[1] {
                let start = (token * dims[1] + head) * head_dim;
                let table_offset = if cos.len() == pair_count {
                    0
                } else {
                    token * pair_count
                };
                for pair in 0..pair_count {
                    let first = input_values[start + pair];
                    let second = input_values[start + pair_count + pair];
                    output[start + pair] =
                        first * cos[table_offset + pair] - second * sin[table_offset + pair];
                    output[start + pair_count + pair] =
                        first * sin[table_offset + pair] + second * cos[table_offset + pair];
                }
            }
        }
        Ok(Tensor::from_f32(input.shape().clone(), output)?)
    }

    fn embedding(&self, table: &Tensor, token_ids: &[usize]) -> Result<Tensor> {
        let (vocabulary, hidden) = self.expect_matrix(table, "embedding table")?;
        let capacity = token_ids
            .len()
            .checked_mul(hidden)
            .ok_or_else(|| KernelError::InvalidInput("embedding output overflow".into()))?;
        let mut output = Vec::with_capacity(capacity);
        let panels = table.tied_bf16_panels(false);
        let table_values = if panels.is_none() {
            self.f32_values(table, "embedding table")?
        } else {
            &[]
        };
        for token_id in token_ids {
            if *token_id >= vocabulary {
                return Err(KernelError::InvalidInput(format!(
                    "token id {token_id} is outside vocabulary size {vocabulary}"
                )));
            }
            if let Some(panels) = panels {
                use quantinfer_core::TIED_PANEL;
                let start = (token_id / TIED_PANEL) * TIED_PANEL * hidden;
                let lane = token_id % TIED_PANEL;
                output.extend(
                    panels[start..start + TIED_PANEL * hidden]
                        .as_chunks::<TIED_PANEL>()
                        .0
                        .iter()
                        .map(|row| f32::from_bits(u32::from(row[lane]) << 16)),
                );
            } else {
                output.extend_from_slice(&table_values[token_id * hidden..(token_id + 1) * hidden]);
            }
        }
        Ok(Tensor::from_f32(
            Shape::from(vec![token_ids.len().max(1), hidden]),
            output,
        )?)
    }
}
