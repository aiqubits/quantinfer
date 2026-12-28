//! Backend-independent kernel contracts.

#![forbid(unsafe_code)]

mod lut4;
pub use lut4::Lut4Weights;

use std::fmt;

use quantinfer_core::{
    CoreError, PackedQuantizedTensor4, QuantizedTensor, QuantizedTensor4, QuantizedTensorQ4K,
    QuantizedTensorQ5K, QuantizedTensorQ6K, Tensor,
};

fn affine_rows<const H: usize, T>(
    rhs: &quantinfer_core::AffineKOutputPanels<H>,
    decode: impl Fn(&quantinfer_core::AffineKPanel<H>, usize, [u8; 12]) -> T,
) -> Vec<T> {
    let stride = rhs.shape().dims()[0] / 256;
    let mut blocks = Vec::with_capacity(rhs.panels().len() * 16);
    for group in rhs.panels().chunks_exact(stride) {
        for lane in 0..16 {
            for p in group {
                let mut scales = [0; 12];
                let v = |i: usize| p.params[i][lane];
                for j in 0..4 {
                    scales[j] = v(j) | ((v(j + 4) >> 4) << 6);
                    scales[j + 4] = v(j + 8) | ((v(j + 12) >> 4) << 6);
                    scales[j + 8] = (v(j + 4) & 15) | (v(j + 12) << 4);
                }
                blocks.push(decode(p, lane, scales));
            }
        }
    }
    blocks
}

/// Restore ordinary Q4_K rows if a model is used with another backend.
/// This is a cold fallback. The loading backend consumes panels directly.
pub fn q4_k_output_rows(rhs: &quantinfer_core::Q4KOutputPanels) -> Result<QuantizedTensorQ4K> {
    let blocks = affine_rows(rhs, |p, lane, scales| quantinfer_core::Q4KBlock {
        scale: half::f16::from_bits(p.scale[lane]).to_f32(),
        min_scale: half::f16::from_bits(p.min[lane]).to_f32(),
        scales,

        values: std::array::from_fn(|i| p.low[i][lane]),
    });
    Ok(QuantizedTensorQ4K::from_blocks(
        rhs.shape().clone(),
        blocks,
    )?)
}

/// Restore ordinary Q5_K rows if a model is used with another backend.
/// This is a cold fallback. The loading backend consumes panels directly.
pub fn q5_k_output_rows(rhs: &quantinfer_core::Q5KOutputPanels) -> Result<QuantizedTensorQ5K> {
    let blocks = affine_rows(rhs, |p, lane, scales| quantinfer_core::Q5KBlock {
        scale: half::f16::from_bits(p.scale[lane]).to_f32(),
        min_scale: half::f16::from_bits(p.min[lane]).to_f32(),
        scales,
        high_bits: std::array::from_fn(|i| p.high[i][lane]),
        values: std::array::from_fn(|i| p.low[i][lane]),
    });
    Ok(QuantizedTensorQ5K::from_blocks(
        rhs.shape().clone(),
        blocks,
    )?)
}

pub type Result<T> = std::result::Result<T, KernelError>;

#[derive(Debug, Clone, PartialEq)]
pub enum KernelError {
    InvalidInput(String),
    Core(CoreError),
    Unsupported(String),
}

impl fmt::Display for KernelError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(message) | Self::Unsupported(message) => {
                formatter.write_str(message)
            }
            Self::Core(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for KernelError {}

impl From<CoreError> for KernelError {
    fn from(error: CoreError) -> Self {
        Self::Core(error)
    }
}

/// Registered implementation identities for mandatory backend requirements.
/// Identity does not attest hardware availability or acceleration of every op.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BackendId {
    Cpu,
    Wgpu,
    Cuda,
    Metal,
    Ascend,
    Tmac,
    KleidiAi,
}

impl BackendId {
    pub const ALL: &'static [Self] = &[
        Self::Cpu,
        Self::Wgpu,
        Self::Cuda,
        Self::Metal,
        Self::Ascend,
        Self::Tmac,
        Self::KleidiAi,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Wgpu => "wgpu",
            Self::Cuda => "cuda",
            Self::Metal => "metal",
            Self::Ascend => "ascend",
            Self::Tmac => "t-mac",
            Self::KleidiAi => "kleidiai",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|id| id.name() == name)
    }
}

/// Borrowed causal grouped-query attention inputs, in token/head/dimension order.
/// Query row i sees keys and values through start_position + i inclusive.
/// The decoded KV slices can include additional, invisible rows.
pub struct GqaPrefill<'a, T = f32> {
    pub queries: &'a [f32],
    pub keys: &'a [T],
    pub values: &'a [T],
    pub query_heads: usize,
    pub key_value_heads: usize,
    pub head_dim: usize,
    pub start_position: usize,
}

// Only the references are copied, including for non-Copy block types.
impl<T> Copy for GqaPrefill<'_, T> {}
impl<T> Clone for GqaPrefill<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

/// F32 KV pages in logical token order. Each page contains complete
/// [token, kv_head, dimension] rows. Capacity beyond the causal end is invisible.
pub type PagedGqa<'a> = GqaPrefill<'a, std::sync::Arc<Vec<f32>>>;

/// Borrowed row-major F16 or BF16 matrix, retaining the stored bit pattern.
#[derive(Clone, Copy)]
pub struct CompactProjection<'a> {
    pub dtype: quantinfer_core::DType,
    pub shape: &'a [usize],
    pub bits: &'a [u16],
}

/// Homogeneous, resident K panels for a single QKV or gate/up input.
/// The three encodings retain their own lossless physical layouts.
pub enum KPanelGroup<'a> {
    Q4(&'a [&'a quantinfer_core::Q4KOutputPanels]),
    Q5(&'a [&'a quantinfer_core::Q5KOutputPanels]),
    Q6(&'a [&'a quantinfer_core::Q6KOutputPanels]),
}

/// The minimal operator contract required by the first native CPU runtime.
pub trait KernelBackend {
    /// Custom backends default to no registered identity. This cannot satisfy
    /// a mandatory backend declaration until explicitly implemented.
    fn backend_id(&self) -> Option<BackendId> {
        None
    }

    /// Run one decoder stack with any per-call execution settings. The
    /// supplied handle is for this call only. New batches and prefill
    /// chunks get a fresh view of the caller's resources.
    fn with_forward_backend<R>(&self, run: impl FnOnce(&Self) -> R) -> R
    where
        Self: Sized,
    {
        run(self)
    }

    /// Keep temporary buffers across calls within one sequence.
    fn reuse_workspace(&self) -> bool {
        false
    }

    /// Optional direct paged attention. A decline leaves output untouched.
    /// A successful implementation completes every causal query independently.
    fn gqa_paged(
        &self,
        _input: PagedGqa<'_>,
        _output: &mut [f32],
        _scores: &mut Vec<f32>,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Optional direct F16 KV attention. True completes all rows. A decline
    /// leaves output unchanged and uses the runtime's decoded F32 path.
    fn gqa_f16(
        &self,
        _input: GqaPrefill<'_, half::f16>,
        _output: &mut [f32],
        _scores: &mut Vec<f32>,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Optional direct attention over native 32-code KV blocks.
    /// Returning false leaves output untouched for the decoded F32 fallback.
    fn gqa_q8_0(
        &self,
        _input: GqaPrefill<'_, quantinfer_core::Q8_0Block>,
        _output: &mut [f32],
        _scores: &mut Vec<f32>,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Request-local score storage for long causal chunks.
    fn gqa_prefill_with_scratch(
        &self,
        input: GqaPrefill<'_>,
        output: &mut [f32],
        _scores: &mut Vec<f32>,
    ) -> Result<usize> {
        self.gqa_prefill_prefix(input, output)
    }

    /// Compute one causal row. False leaves the zeroed output untouched.
    /// Implementations must ignore KV rows after start_position.
    fn gqa_decode(&self, _input: GqaPrefill<'_>, _output: &mut [f32]) -> Result<bool> {
        Ok(false)
    }

    /// Write a prefix of complete query tokens into zeroed, query-shaped output.
    /// Return the number of completed tokens, leaving all remaining rows zero
    /// for the runtime's ordered scalar implementation. Zero declines the work.
    fn gqa_prefill_prefix(&self, _input: GqaPrefill<'_>, _output: &mut [f32]) -> Result<usize> {
        Ok(0)
    }

    fn matmul(&self, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor>;

    /// Optionally add scale * ((input @ down) @ up) in place, preserving
    /// both reductions. Returning false leaves output untouched.
    fn try_add_lora(
        &self,
        _input: &Tensor,
        _down: &Tensor,
        _up: &Tensor,
        _scale: f32,
        _output: &mut Tensor,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Keep F32 output-row weights in [columns / 16, depth, 16] order.
    fn supports_f32_panels(&self, _shape: &[usize]) -> bool {
        false
    }

    fn matmul_f32_panels(
        &self,
        _lhs: &Tensor,
        _shape: &[usize],
        _weights: &[[f32; 16]],
    ) -> Result<Tensor> {
        Err(KernelError::Unsupported("F32 projection panels".into()))
    }

    /// Keep row-major projection weights as FP16 or BF16. Backends that
    /// decline continue to receive their existing F32 tensor representation.
    fn supports_compact_float(&self, _dtype: quantinfer_core::DType, _shape: &[usize]) -> bool {
        false
    }

    /// Optional single-row QKV or gate/up dispatch. A decline leaves
    /// each projection to the ordinary per-matrix path.
    fn try_compact_row_group(
        &self,
        _lhs: &Tensor,
        _weights: &[CompactProjection<'_>],
    ) -> Result<Option<Vec<Tensor>>> {
        Ok(None)
    }

    /// Optional ordered single-row K products. Return outputs in weight
    /// order or decline so the caller can run each projection separately.
    fn try_k_panel_row_group(
        &self,
        _lhs: &Tensor,
        _weights: KPanelGroup<'_>,
    ) -> Result<Option<Vec<Tensor>>> {
        Ok(None)
    }

    fn matmul_compact_float(
        &self,
        _lhs: &Tensor,
        _dtype: quantinfer_core::DType,
        _shape: &[usize],
        _bits: &[u16],
    ) -> Result<Tensor> {
        Err(KernelError::Unsupported(
            "compact floating projection".into(),
        ))
    }

    fn matmul_q8_0(&self, lhs: &Tensor, rhs: &QuantizedTensor) -> Result<Tensor>;

    fn matmul_q4_0(&self, lhs: &Tensor, rhs: &QuantizedTensor4) -> Result<Tensor>;

    /// Whether Dense loaders can retain packed Q4_0 codes for this backend.
    fn supports_packed_q4_0(&self) -> bool {
        false
    }

    /// Request a persistent packed layout only for compatible GGML output rows.
    fn supports_q4_panels(&self) -> bool {
        false
    }

    /// Opt into gathering just the requested rows before the last layer's
    /// Q4_0 output projection and MLP. Every retained row must produce the
    /// same bits, including normalization and activation, at either batch size.
    fn supports_q4_panel_row_selection(&self) -> bool {
        false
    }

    /// Select final rows only if resident F32 panels, normalization and
    /// activation use identical arithmetic at every supported batch size.
    fn supports_f32_panel_row_selection(&self) -> bool {
        false
    }

    /// Opt into projecting K and V alone for an intermediate prompt chunk
    /// in the final layer. Both projections and their normalization must be
    /// bit-identical to full QKV, and omitted work must have no side effects.
    fn supports_kv_only_prefill(&self, _dtype: quantinfer_core::DType) -> bool {
        false
    }

    /// The final query row of a strict 16/8/128 F32 GQA prompt can be
    /// projected, normalized, rotated and attended as one decode row with
    /// identical bits. Requires the same K/V guarantees as cache-only prefill.
    fn supports_last_query_prefill(&self, _dtype: quantinfer_core::DType) -> bool {
        false
    }

    fn matmul_q4_panels(
        &self,
        lhs: &Tensor,
        rhs: &quantinfer_core::Q4OutputPanels,
    ) -> Result<Tensor> {
        self.matmul_q4_0_packed_output_rows(lhs, &rhs.output_rows()?)
    }

    /// Projections share one input. Return one matrix per weight, in order.
    fn matmul_q4_panel_group(
        &self,
        lhs: &Tensor,
        weights: &[&quantinfer_core::Q4OutputPanels],
    ) -> Result<Vec<Tensor>> {
        weights
            .iter()
            .map(|w| self.matmul_q4_panels(lhs, w))
            .collect()
    }

    /// Like supports_q4_panel_row_selection, but for a homogeneous set of
    /// strict K panels. An integer or unsupported layout must opt out.
    fn supports_k_panel_row_selection(&self, _dtype: quantinfer_core::DType) -> bool {
        false
    }

    /// Directly interleaved GGML Q4_K blocks for strict projections.
    fn supports_q4_k_panels(&self) -> bool {
        false
    }

    fn matmul_q4_k_panels(
        &self,
        lhs: &Tensor,
        rhs: &quantinfer_core::Q4KOutputPanels,
    ) -> Result<Tensor> {
        self.matmul_q4_k_output_rows(lhs, &q4_k_output_rows(rhs)?)
    }

    /// Directly interleaved GGML Q5_K blocks for strict projections.
    fn supports_q5_k_panels(&self) -> bool {
        false
    }

    fn matmul_q5_k_panels(
        &self,
        lhs: &Tensor,
        rhs: &quantinfer_core::Q5KOutputPanels,
    ) -> Result<Tensor> {
        self.matmul_q5_k_output_rows(lhs, &q5_k_output_rows(rhs)?)
    }

    /// Directly interleaved GGML Q6_K blocks for strict projections.
    fn supports_q6_k_panels(&self) -> bool {
        false
    }

    fn matmul_q6_k_panels(
        &self,
        lhs: &Tensor,
        rhs: &quantinfer_core::Q6KOutputPanels,
    ) -> Result<Tensor> {
        self.matmul_q6_k_output_rows(lhs, &rhs.to_output_rows()?)
    }

    /// Persistent Q8_0 panels are independent of the GGML Q4_0 panel path.
    fn supports_q8_panels(&self) -> bool {
        false
    }
    fn matmul_q8_panels(
        &self,
        lhs: &Tensor,
        rhs: &quantinfer_core::Q8OutputPanels,
    ) -> Result<Tensor> {
        self.matmul_q8_0_output_rows(lhs, &rhs.output_rows()?)
    }

    fn matmul_q8_panel_group(
        &self,
        lhs: &Tensor,
        weights: &[&quantinfer_core::Q8OutputPanels],
    ) -> Result<Vec<Tensor>> {
        weights
            .iter()
            .map(|w| self.matmul_q8_panels(lhs, w))
            .collect()
    }

    /// Opt in to exact BF16 panels for shared embeddings and output heads.
    fn supports_tied_bf16(&self) -> bool {
        false
    }

    fn supports_shared_transposed_f32(&self) -> bool {
        false
    }

    /// Prepare bit planes once when loading a GGML Q4_0 model.
    fn supports_lut4(&self) -> bool {
        false
    }

    /// A different backend can still consume an already-prepared matrix.
    fn matmul_lut4(&self, lhs: &Tensor, rhs: &Lut4Weights) -> Result<Tensor> {
        self.matmul_q4_0_output_rows(lhs, &rhs.output_rows()?)
    }

    fn matmul_q4_0_packed(&self, lhs: &Tensor, rhs: &PackedQuantizedTensor4) -> Result<Tensor> {
        self.matmul_q4_0(lhs, &rhs.unpack()?)
    }

    fn matmul_q4_0_packed_output_rows(
        &self,
        lhs: &Tensor,
        rhs: &PackedQuantizedTensor4,
    ) -> Result<Tensor> {
        self.matmul_q4_0_output_rows(lhs, &rhs.unpack()?)
    }

    /// The RHS has logical shape [input, output] with consecutive blocks per output.
    fn matmul_q8_0_output_rows(&self, _lhs: &Tensor, _rhs: &QuantizedTensor) -> Result<Tensor> {
        Err(KernelError::Unsupported(
            "Q8_0 output rows are unsupported".to_owned(),
        ))
    }

    /// The RHS has logical shape [input, output] with consecutive blocks per output.
    fn matmul_q4_0_output_rows(&self, _lhs: &Tensor, _rhs: &QuantizedTensor4) -> Result<Tensor> {
        Err(KernelError::Unsupported(
            "Q4_0 output rows are unsupported".to_owned(),
        ))
    }

    fn matmul_q4_k(&self, lhs: &Tensor, rhs: &QuantizedTensorQ4K) -> Result<Tensor>;

    fn matmul_q5_k(&self, lhs: &Tensor, rhs: &QuantizedTensorQ5K) -> Result<Tensor>;

    fn matmul_q6_k(&self, lhs: &Tensor, rhs: &QuantizedTensorQ6K) -> Result<Tensor>;

    /// Whether the runtime should group homogeneous GGML K projections.
    fn supports_k_groups(&self) -> bool {
        false
    }

    fn matmul_q4_k_group(
        &self,
        lhs: &Tensor,
        weights: &[&QuantizedTensorQ4K],
    ) -> Result<Vec<Tensor>> {
        weights
            .iter()
            .map(|w| self.matmul_q4_k_output_rows(lhs, w))
            .collect()
    }

    fn matmul_q5_k_group(
        &self,
        lhs: &Tensor,
        weights: &[&QuantizedTensorQ5K],
    ) -> Result<Vec<Tensor>> {
        weights
            .iter()
            .map(|w| self.matmul_q5_k_output_rows(lhs, w))
            .collect()
    }

    fn matmul_q6_k_group(
        &self,
        lhs: &Tensor,
        weights: &[&QuantizedTensorQ6K],
    ) -> Result<Vec<Tensor>> {
        weights
            .iter()
            .map(|w| self.matmul_q6_k_output_rows(lhs, w))
            .collect()
    }

    /// The RHS has logical shape [input, output] with consecutive K-quant blocks per output.
    fn matmul_q4_k_output_rows(&self, _lhs: &Tensor, _rhs: &QuantizedTensorQ4K) -> Result<Tensor> {
        Err(KernelError::Unsupported(
            "Q4_K output rows are unsupported".to_owned(),
        ))
    }

    /// The RHS has logical shape [input, output] with consecutive K-quant blocks per output.
    fn matmul_q5_k_output_rows(&self, _lhs: &Tensor, _rhs: &QuantizedTensorQ5K) -> Result<Tensor> {
        Err(KernelError::Unsupported(
            "Q5_K output rows are unsupported".to_owned(),
        ))
    }

    /// The RHS has logical shape [input, output] with consecutive K-quant blocks per output.
    fn matmul_q6_k_output_rows(&self, _lhs: &Tensor, _rhs: &QuantizedTensorQ6K) -> Result<Tensor> {
        Err(KernelError::Unsupported(
            "Q6_K output rows are unsupported".to_owned(),
        ))
    }

    fn rms_norm(&self, input: &Tensor, weight: &Tensor, epsilon: f32) -> Result<Tensor>;

    /// Return both the residual sum and its normalized projection input.
    fn add_rms_norm(
        &self,
        hidden: &Tensor,
        mut projected: Tensor,
        weight: &Tensor,
        epsilon: f32,
    ) -> Result<(Tensor, Tensor)> {
        if hidden.shape() != projected.shape() {
            return Err(KernelError::InvalidInput(
                "residual tensors must have identical shapes".into(),
            ));
        }
        for (x, y) in hidden.as_f32()?.iter().zip(projected.as_f32_mut()?) {
            let sum = *x + *y;
            *y = sum;
        }
        let normalized = self.rms_norm(&projected, weight, epsilon)?;
        Ok((projected, normalized))
    }

    /// Consume the temporary Q or K so a backend can normalize and rotate in place.
    fn rms_norm_rope(
        &self,
        input: Tensor,
        weight: &Tensor,
        epsilon: f32,
        cos: &[f32],
        sin: &[f32],
    ) -> Result<Tensor> {
        self.apply_rope(&self.rms_norm_heads(&input, weight, epsilon)?, cos, sin)
    }

    fn rms_norm_heads(&self, input: &Tensor, weight: &Tensor, epsilon: f32) -> Result<Tensor>;

    fn softmax(&self, input: &Tensor) -> Result<Tensor>;

    fn silu_mul(&self, gate: &Tensor, up: &Tensor) -> Result<Tensor>;

    /// Permit backends to reuse a consumed gate projection's allocation.
    fn silu_mul_owned(&self, gate: Tensor, up: &Tensor) -> Result<Tensor> {
        self.silu_mul(&gate, up)
    }

    /// Apply RoPE. Tables may contain one head-dimension row or one row per token.
    fn apply_rope(&self, input: &Tensor, cos: &[f32], sin: &[f32]) -> Result<Tensor>;

    fn embedding(&self, table: &Tensor, token_ids: &[usize]) -> Result<Tensor>;
}
