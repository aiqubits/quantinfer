//! Shared dense linear-weight loading and tensor transforms.

use quantinfer_core::{
    DType, PackedQuantizedTensor4, QuantizedTensor, QuantizedTensor4, QuantizedTensorQ4K,
    QuantizedTensorQ5K, QuantizedTensorQ6K, Shape, Tensor,
};
use quantinfer_format::{GgmlType, GgufReader};
use quantinfer_kernel::KernelBackend;

use crate::{LoraProjection, Result, RuntimeError};

#[derive(Debug, Clone)]
#[allow(non_camel_case_types)]
pub enum LinearWeight {
    F32(Tensor),
    /// GGML F32 projection stripes, physically [output / 16, input, 16].
    PanelsF32 {
        shape: Shape,
        panels: Vec<[f32; 16]>,
    },
    CompactFloat {
        dtype: DType,
        shape: Shape,
        bits: Vec<u16>,
    },
    Q8_0(QuantizedTensor),
    Q4_0(QuantizedTensor4),
    PackedQ4_0(PackedQuantizedTensor4),
    PackedQ4_0OutputRows(PackedQuantizedTensor4),
    PanelsQ4_0(quantinfer_core::Q4OutputPanels),
    PanelsQ4_K(quantinfer_core::Q4KOutputPanels),
    PanelsQ5_K(quantinfer_core::Q5KOutputPanels),
    PanelsQ6_K(quantinfer_core::Q6KOutputPanels),
    PanelsQ8_0(quantinfer_core::Q8OutputPanels),
    Lut4OutputRows(quantinfer_kernel::Lut4Weights),
    Q4_K(QuantizedTensorQ4K),
    Q5_K(QuantizedTensorQ5K),
    Q6_K(QuantizedTensorQ6K),
    Q4_KOutputRows(QuantizedTensorQ4K),
    Q5_KOutputRows(QuantizedTensorQ5K),
    Q6_KOutputRows(QuantizedTensorQ6K),
    Q8_0OutputRows(QuantizedTensor),
    Q4_0OutputRows(QuantizedTensor4),
    Lora {
        base: Box<LinearWeight>,
        projection: LoraProjection,
    },
}

impl LinearWeight {
    pub fn shape(&self) -> &Shape {
        match self {
            Self::CompactFloat { shape, .. } | Self::PanelsF32 { shape, .. } => shape,
            Self::PanelsQ4_0(p) => p.shape(),
            Self::PanelsQ4_K(p) => p.shape(),
            Self::PanelsQ5_K(p) => p.shape(),
            Self::PanelsQ6_K(p) => p.shape(),
            Self::PanelsQ8_0(p) => p.shape(),
            Self::Lut4OutputRows(p) => p.logical_shape(),
            Self::F32(tensor) => tensor.shape(),
            Self::Q8_0(tensor) | Self::Q8_0OutputRows(tensor) => tensor.shape(),
            Self::Q4_0(tensor) | Self::Q4_0OutputRows(tensor) => tensor.shape(),
            Self::PackedQ4_0(tensor) | Self::PackedQ4_0OutputRows(tensor) => tensor.shape(),
            Self::Q4_K(tensor) | Self::Q4_KOutputRows(tensor) => tensor.shape(),
            Self::Q5_K(tensor) | Self::Q5_KOutputRows(tensor) => tensor.shape(),
            Self::Q6_K(tensor) | Self::Q6_KOutputRows(tensor) => tensor.shape(),
            Self::Lora { base, .. } => base.shape(),
        }
    }

    pub fn dtype(&self) -> DType {
        match self {
            Self::CompactFloat { dtype, .. } => *dtype,
            Self::F32(_) | Self::PanelsF32 { .. } => DType::F32,
            Self::Q8_0(_) | Self::Q8_0OutputRows(_) | Self::PanelsQ8_0(_) => DType::Q8_0,
            Self::Q4_0(_)
            | Self::Q4_0OutputRows(_)
            | Self::PackedQ4_0(_)
            | Self::Lut4OutputRows(_)
            | Self::PanelsQ4_0(_)
            | Self::PackedQ4_0OutputRows(_) => DType::Q4_0,
            Self::Q4_K(_) | Self::Q4_KOutputRows(_) | Self::PanelsQ4_K(_) => DType::Q4_K,
            Self::Q5_K(_) | Self::Q5_KOutputRows(_) | Self::PanelsQ5_K(_) => DType::Q5_K,
            Self::Q6_K(_) | Self::Q6_KOutputRows(_) | Self::PanelsQ6_K(_) => DType::Q6_K,
            Self::Lora { base, .. } => base.dtype(),
        }
    }

    /// A homogeneous panel group shares input conversion and worker dispatch.
    /// Apply each adapter to its own grouped base output. Mixed base dtypes
    /// and nested adapters keep the independent projection path.
    pub(crate) fn project_group<const N: usize>(
        backend: &impl KernelBackend,
        input: &Tensor,
        weights: [&Self; N],
        group: &'static str,
        names: [&'static str; N],
    ) -> Result<[Tensor; N]> {
        use crate::operators::{timed, timed_group};
        let bases = weights.map(|w| match w {
            Self::Lora { base, .. } => base.as_ref(),
            _ => w,
        });
        let grouped = if bases.iter().all(|w| matches!(w, Self::PanelsQ4_0(_))) {
            let panels = bases.map(|w| match w {
                Self::PanelsQ4_0(p) => p,
                _ => unreachable!(),
            });
            Some(timed(group, || {
                backend.matmul_q4_panel_group(input, &panels)
            })?)
        } else if bases.iter().all(|w| matches!(w, Self::PanelsQ8_0(_))) {
            let panels = bases.map(|w| match w {
                Self::PanelsQ8_0(p) => p,
                _ => unreachable!(),
            });
            Some(timed(group, || {
                backend.matmul_q8_panel_group(input, &panels)
            })?)
        } else if matches!(N, 2 | 3)
            && matches!(input.shape().dims(), [1, _])
            && bases.iter().all(|w| matches!(w, Self::CompactFloat { .. }))
        {
            let views = bases.map(|w| match w {
                Self::CompactFloat { dtype, shape, bits } => quantinfer_kernel::CompactProjection {
                    dtype: *dtype,
                    shape: shape.dims(),
                    bits,
                },
                _ => unreachable!(),
            });
            timed_group(group, || backend.try_compact_row_group(input, &views))?
        } else if matches!(N, 2 | 3)
            && matches!(input.shape().dims(), [1, _])
            && matches!(
                bases[0],
                Self::PanelsQ4_K(_) | Self::PanelsQ5_K(_) | Self::PanelsQ6_K(_)
            )
        {
            use quantinfer_kernel::KPanelGroup;
            macro_rules! ordered {
                ($variant:ident, $kind:ident) => {{
                    let panels = bases.map(|w| match w {
                        Self::$variant(p) => p,
                        _ => unreachable!(),
                    });
                    timed_group(group, || {
                        backend.try_k_panel_row_group(input, KPanelGroup::$kind(&panels))
                    })?
                }};
            }
            if bases.iter().all(|w| matches!(w, Self::PanelsQ4_K(_))) {
                ordered!(PanelsQ4_K, Q4)
            } else if bases.iter().all(|w| matches!(w, Self::PanelsQ5_K(_))) {
                ordered!(PanelsQ5_K, Q5)
            } else if bases.iter().all(|w| matches!(w, Self::PanelsQ6_K(_))) {
                ordered!(PanelsQ6_K, Q6)
            } else {
                None
            }
        } else if backend.supports_k_groups() && N > 1 {
            macro_rules! grouped {
                ($variant:ident,$project:ident) => {{
                    let refs = bases.map(|w| match w {
                        Self::$variant(w) => w,
                        _ => unreachable!(),
                    });
                    Some(timed(group, || backend.$project(input, &refs))?)
                }};
            }
            if bases.iter().all(|w| matches!(w, Self::Q4_KOutputRows(_))) {
                grouped!(Q4_KOutputRows, matmul_q4_k_group)
            } else if bases.iter().all(|w| matches!(w, Self::Q5_KOutputRows(_))) {
                grouped!(Q5_KOutputRows, matmul_q5_k_group)
            } else if bases.iter().all(|w| matches!(w, Self::Q6_KOutputRows(_))) {
                grouped!(Q6_KOutputRows, matmul_q6_k_group)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(grouped) = grouped {
            let mut outputs: [Tensor; N] = grouped.try_into().map_err(|_| {
                RuntimeError::InvalidInput("incorrect projection group size".into())
            })?;
            for (w, output) in weights.into_iter().zip(&mut outputs) {
                if let Self::Lora { projection, .. } = w {
                    timed("lora_delta", || {
                        projection.add_in_place(backend, input, output)
                    })?;
                }
            }
            return Ok(outputs);
        }
        let mut out: [Option<Tensor>; N] = std::array::from_fn(|_| None);
        for ((slot, w), name) in out.iter_mut().zip(weights).zip(names) {
            *slot = Some(timed(name, || w.matmul(backend, input))?);
        }
        Ok(out.map(Option::unwrap))
    }

    pub(crate) fn matmul<B: KernelBackend>(&self, backend: &B, input: &Tensor) -> Result<Tensor> {
        match self {
            Self::CompactFloat { dtype, shape, bits } => {
                if backend.supports_compact_float(*dtype, shape.dims()) {
                    return Ok(backend.matmul_compact_float(input, *dtype, shape.dims(), bits)?);
                }
                // A prepared model can also be evaluated with a different backend.
                let values = match dtype {
                    DType::F16 => bits
                        .iter()
                        .map(|&v| half::f16::from_bits(v).to_f32())
                        .collect(),
                    DType::BF16 => bits
                        .iter()
                        .map(|&v| half::bf16::from_bits(v).to_f32())
                        .collect(),
                    _ => {
                        return Err(RuntimeError::InvalidInput(
                            "invalid compact float dtype".into(),
                        ))
                    }
                };
                Ok(backend.matmul(input, &Tensor::from_f32(shape.clone(), values)?)?)
            }
            Self::PanelsF32 { shape, panels } => {
                let invalid = || RuntimeError::InvalidInput("invalid F32 projection panels".into());
                let &[k, n] = shape.dims() else {
                    return Err(invalid());
                };
                if k == 0
                    || n == 0
                    || !n.is_multiple_of(16)
                    || k.checked_mul(n) != panels.len().checked_mul(16)
                {
                    return Err(invalid());
                }
                if backend.supports_f32_panels(shape.dims()) {
                    return Ok(backend.matmul_f32_panels(input, shape.dims(), panels)?);
                }
                // A different backend can use the same prepared model.
                let mut weights = vec![0.; k * n];
                for (col, stripe) in panels.chunks_exact(k).enumerate() {
                    for (dst, src) in weights.chunks_exact_mut(n).zip(stripe) {
                        dst[col * 16..][..16].copy_from_slice(src);
                    }
                }
                Ok(backend.matmul(input, &Tensor::from_f32(vec![k, n], weights)?)?)
            }
            Self::F32(weight) => Ok(backend.matmul(input, weight)?),
            Self::Q8_0(weight) => Ok(backend.matmul_q8_0(input, weight)?),
            Self::Q4_0(weight) => Ok(backend.matmul_q4_0(input, weight)?),
            Self::PackedQ4_0(weight) => Ok(backend.matmul_q4_0_packed(input, weight)?),
            Self::PanelsQ4_0(p) => Ok(backend.matmul_q4_panels(input, p)?),
            Self::PanelsQ4_K(p) => Ok(backend.matmul_q4_k_panels(input, p)?),
            Self::PanelsQ5_K(p) => Ok(backend.matmul_q5_k_panels(input, p)?),
            Self::PanelsQ6_K(p) => Ok(backend.matmul_q6_k_panels(input, p)?),
            Self::PanelsQ8_0(p) => Ok(backend.matmul_q8_panels(input, p)?),
            Self::Lut4OutputRows(p) => Ok(backend.matmul_lut4(input, p)?),
            Self::PackedQ4_0OutputRows(weight) => {
                Ok(backend.matmul_q4_0_packed_output_rows(input, weight)?)
            }
            Self::Q4_K(weight) => Ok(backend.matmul_q4_k(input, weight)?),
            Self::Q5_K(weight) => Ok(backend.matmul_q5_k(input, weight)?),
            Self::Q6_K(weight) => Ok(backend.matmul_q6_k(input, weight)?),
            Self::Q4_KOutputRows(weight) => Ok(backend.matmul_q4_k_output_rows(input, weight)?),
            Self::Q5_KOutputRows(weight) => Ok(backend.matmul_q5_k_output_rows(input, weight)?),
            Self::Q6_KOutputRows(weight) => Ok(backend.matmul_q6_k_output_rows(input, weight)?),
            Self::Q8_0OutputRows(weight) => Ok(backend.matmul_q8_0_output_rows(input, weight)?),
            Self::Q4_0OutputRows(weight) => Ok(backend.matmul_q4_0_output_rows(input, weight)?),
            Self::Lora { base, projection } => {
                projection.add_to(backend, input, base.matmul(backend, input)?)
            }
        }
    }
}

pub(crate) fn load_linear_for_backend(
    reader: &GgufReader,
    name: &str,
    backend: &impl KernelBackend,
    rope_heads: Option<usize>,
) -> Result<LinearWeight> {
    let info = reader.tensor_info(name)?;
    if matches!(info.dtype, GgmlType::F16 | GgmlType::BF16) {
        let dtype = if info.dtype == GgmlType::F16 {
            DType::F16
        } else {
            DType::BF16
        };
        if backend.supports_compact_float(dtype, &info.shape) {
            return crate::ggml::load_compact_float(reader, name, dtype, rope_heads);
        }
    }
    // A LUT-capable backend can also accept native packed Q4. The
    // per-matrix axis decides which representation is valid, including
    // QIF files with output rows but native dimension order.
    if info.dtype == GgmlType::Q4_0
        && backend.supports_lut4()
        && reader.matrix_uses_output_rows(name)?
    {
        if !reader.uses_legacy_quant_block_layout()?
            && matches!(info.shape.as_slice(), [k,_] if *k != 0 && k.is_multiple_of(32))
        {
            return crate::ggml::load_ggml_lut4(reader, name, rope_heads);
        }
        let loaded = crate::ggml::load_ggml_linear(reader, name, rope_heads)?;
        if let LinearWeight::Q4_0OutputRows(w) = &loaded {
            return Ok(LinearWeight::Lut4OutputRows(
                quantinfer_kernel::Lut4Weights::from_output_rows(w)?,
            ));
        }
        return Ok(loaded);
    }
    if backend.supports_packed_q4_0() && info.dtype == GgmlType::Q4_0 {
        return if reader.matrix_uses_output_rows(name)? {
            // Q/K permutation must run before interleaving output channels.
            let loaded = crate::ggml::load_ggml_packed_q4(reader, name, rope_heads)?;
            if backend.supports_q4_panels() {
                if let LinearWeight::PackedQ4_0OutputRows(weight) = &loaded {
                    if weight.shape().dims()[1].is_multiple_of(16) {
                        return Ok(LinearWeight::PanelsQ4_0(
                            quantinfer_core::Q4OutputPanels::pack(weight)?,
                        ));
                    }
                }
            }
            Ok(loaded)
        } else {
            Ok(LinearWeight::PackedQ4_0(reader.tensor_q4_0_packed(name)?))
        };
    }
    if reader.uses_ggml_output_rows()? {
        if info.dtype == GgmlType::F32 && backend.supports_f32_panels(&info.shape) {
            return crate::ggml::load_ggml_f32_panels(reader, name, rope_heads);
        }
        if ((info.dtype == GgmlType::Q4_K && backend.supports_q4_k_panels())
            || (info.dtype == GgmlType::Q5_K && backend.supports_q5_k_panels())
            || (info.dtype == GgmlType::Q6_K
                && backend.supports_q6_k_panels()
                && !reader.uses_legacy_quant_block_layout()?))
            && matches!(info.shape.as_slice(),[k,n] if *k>0 && k.is_multiple_of(256) && *n>0 && n.is_multiple_of(16))
        {
            return crate::ggml::load_ggml_k_panels(reader, name, rope_heads);
        }
        if info.dtype == GgmlType::Q8_0
            && backend.supports_q8_panels()
            && matches!(info.shape.as_slice(),[_,n] if n.is_multiple_of(16))
        {
            return crate::ggml::load_ggml_q8_panels(reader, name, rope_heads);
        }
        crate::ggml::load_ggml_linear(reader, name, rope_heads)
    } else {
        load_linear(reader, name)
    }
}

fn head_values(
    bytes: &[u8],
    dtype: GgmlType,
    hidden: usize,
    vocabulary: usize,
) -> Result<impl Fn(usize) -> f32 + '_> {
    let width = if dtype == GgmlType::F32 { 4 } else { 2 };
    let expected_bytes = hidden
        .checked_mul(vocabulary)
        .and_then(|n| n.checked_mul(width))
        .ok_or_else(|| RuntimeError::InvalidInput("LM head size overflows usize".into()))?;
    if bytes.len() != expected_bytes {
        return Err(RuntimeError::InvalidInput(
            "LM head byte length does not match shape".into(),
        ));
    }
    Ok(move |index: usize| {
        let offset = index * width;
        match dtype {
            GgmlType::F32 => f32::from_le_bytes(
                bytes[offset..offset + 4]
                    .try_into()
                    .expect("checked F32 length"),
            ),
            GgmlType::F16 => half::f16::from_le_bytes(
                bytes[offset..offset + 2]
                    .try_into()
                    .expect("checked F16 length"),
            )
            .to_f32(),
            GgmlType::BF16 => half::bf16::from_le_bytes(
                bytes[offset..offset + 2]
                    .try_into()
                    .expect("checked BF16 length"),
            )
            .to_f32(),
            _ => unreachable!("checked floating dtype"),
        }
    })
}

/// Share the embedding only after equality has been established. An
/// independent output head may still use the same exact CPU panel kernel.
pub(crate) fn load_lm_head(
    reader: &GgufReader,
    name: &str,
    embedding: &mut Tensor,
    backend: &impl KernelBackend,
    tied: bool,
    ggml: bool,
) -> Result<Tensor> {
    if (tied || ggml) && backend.supports_shared_transposed_f32() {
        if let Some(head) = try_shared_lm_head(reader, name, embedding, tied)? {
            return Ok(if backend.supports_tied_bf16() {
                embedding.try_tied_bf16().unwrap_or(head)
            } else {
                head
            });
        }
    }
    if tied && reader.tensor_info(name).is_err() {
        return transpose_matrix(embedding);
    }
    if backend.supports_tied_bf16() {
        if let Some(head) = independent_head(reader, name, ggml)? {
            return Ok(head);
        }
    }
    if ggml {
        crate::ggml::load_ggml_matrix(reader, name, None)
    } else {
        load_native_float(reader, name)
    }
}

// Read directly from the serialized weights so a large independent head
// needs neither a full F32 source nor a second transposed F32 allocation.
fn independent_head(reader: &GgufReader, name: &str, ggml: bool) -> Result<Option<Tensor>> {
    use quantinfer_core::TIED_PANEL;
    let info = reader.tensor_info(name)?;
    let &[hidden, vocab] = info.shape.as_slice() else {
        return Ok(None);
    };
    if !vocab.is_multiple_of(TIED_PANEL)
        || !matches!(info.dtype, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
    {
        return Ok(None);
    }
    let rows = ggml || reader.matrix_uses_output_rows(name)?;
    let data = reader.tensor_data(name)?;
    let value = head_values(data.as_ref(), info.dtype, hidden, vocab)?;
    let mut panels = Vec::with_capacity(hidden * vocab);
    for base in (0..vocab).step_by(TIED_PANEL) {
        // Limit outstanding strided streams on output-row checkpoints.
        let tile = if rows { 8 } else { TIED_PANEL };
        let begin = panels.len();
        panels.resize(begin + hidden * TIED_PANEL, 0);
        for lane in (0..TIED_PANEL).step_by(tile) {
            for k in 0..hidden {
                let start = begin + k * TIED_PANEL + lane;
                for (j, dst) in panels[start..start + tile].iter_mut().enumerate() {
                    let v = base + lane + j;
                    let f = value(if rows { v * hidden + k } else { k * vocab + v });
                    if !f.is_finite() || f.to_bits() & 0xffff != 0 {
                        return Ok(None);
                    }
                    *dst = (f.to_bits() >> 16) as u16;
                }
            }
        }
    }
    Ok(Some(Tensor::from_bf16_head_panels(hidden, vocab, panels)?))
}

/// GGML exporters can store an explicit identical output without a tying flag.
/// A missing head can only be synthesized when the model declares tying.
/// A different explicit head keeps its existing independent weight semantics.
pub(crate) fn try_shared_lm_head(
    reader: &GgufReader,
    name: &str,
    embedding: &mut Tensor,
    tied: bool,
) -> Result<Option<Tensor>> {
    let &[vocabulary, hidden] = embedding.shape().dims() else {
        return Ok(None);
    };
    let info = match reader.tensor_info(name) {
        Ok(info) => info,
        Err(_) if tied => return Ok(Some(embedding.shared_transpose_f32()?)),
        Err(error) => return Err(error.into()),
    };
    if info.shape != [hidden, vocabulary]
        || !matches!(info.dtype, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
    {
        return Ok(None);
    }
    let output_rows = reader.matrix_uses_output_rows(name)?;
    let data = reader.tensor_data(name)?;
    let bytes = data.as_ref();
    let value = head_values(bytes, info.dtype, hidden, vocabulary)?;
    let values = embedding.as_f32()?;
    if output_rows {
        for (index, &expected) in values.iter().enumerate() {
            if value(index).to_bits() != expected.to_bits() {
                return Ok(None);
            }
        }
    } else {
        // Bound the working set of both physical orientations while comparing.
        for h in (0..hidden).step_by(64) {
            for v in (0..vocabulary).step_by(64) {
                for column in h..(h + 64).min(hidden) {
                    for row in v..(v + 64).min(vocabulary) {
                        if value(column * vocabulary + row).to_bits()
                            != values[row * hidden + column].to_bits()
                        {
                            return Ok(None);
                        }
                    }
                }
            }
        }
    }
    Ok(Some(embedding.shared_transpose_f32()?))
}

pub(crate) fn load_linear(reader: &GgufReader, name: &str) -> Result<LinearWeight> {
    if reader.matrix_uses_output_rows(name)? {
        return crate::ggml::load_ggml_linear(reader, name, None);
    }
    match reader.tensor_info(name)?.dtype {
        GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => {
            Ok(LinearWeight::F32(reader.tensor_f32(name)?))
        }
        GgmlType::Q8_0 => Ok(LinearWeight::Q8_0(reader.tensor_q8_0(name)?)),
        GgmlType::Q4_0 => Ok(LinearWeight::Q4_0(reader.tensor_q4_0(name)?)),
        GgmlType::Q4_K => Ok(LinearWeight::Q4_K(reader.tensor_q4_k(name)?)),
        GgmlType::Q6_K => Ok(LinearWeight::Q6_K(reader.tensor_q6_k(name)?)),
        GgmlType::Q5_K => Ok(LinearWeight::Q5_K(reader.tensor_q5_k(name)?)),
    }
}

/// Decode a floating native-view tensor, honoring a matrix's physical layout.
/// GGML embedding/table reshaping remains in the dimension-order adapter.
pub(crate) fn load_native_float(reader: &GgufReader, name: &str) -> Result<Tensor> {
    let info = reader.tensor_info(name)?;
    if !matches!(info.dtype, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
        return Err(RuntimeError::InvalidInput(format!(
            "native model tensor {name} requires floating point storage"
        )));
    }
    if info.shape.len() == 2 && reader.matrix_uses_output_rows(name)? {
        crate::ggml::load_ggml_matrix(reader, name, None)
    } else {
        reader.tensor_storage_layout(name)?;
        Ok(reader.tensor_f32(name)?)
    }
}

pub(crate) fn transpose_matrix(tensor: &Tensor) -> Result<Tensor> {
    let dims = tensor.shape().dims();
    if dims.len() != 2 {
        return Err(RuntimeError::InvalidInput(
            "tensor transform requires a matrix".to_owned(),
        ));
    }
    let rows = dims[0];
    let columns = dims[1];
    let source = tensor.as_f32()?;
    let mut values = vec![0.0; source.len()];
    for row in 0..rows {
        for column in 0..columns {
            values[column * rows + row] = source[row * columns + column];
        }
    }
    Ok(Tensor::from_f32(vec![columns, rows], values)?)
}

pub(crate) fn add(mut lhs: Tensor, rhs: &Tensor) -> Result<Tensor> {
    if lhs.shape() != rhs.shape() {
        return Err(RuntimeError::InvalidInput(
            "residual tensors must have identical shapes".to_owned(),
        ));
    }
    for (left, right) in lhs.as_f32_mut()?.iter_mut().zip(rhs.as_f32()?) {
        *left += *right;
    }
    Ok(lhs)
}

#[cfg(test)]
mod tests;
