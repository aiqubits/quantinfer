//! GGML matrix layout and projection-row transforms.

use quantinfer_core::{
    PackedQuantizedTensor4, QuantizedTensor, QuantizedTensor4, QuantizedTensorQ4K,
    QuantizedTensorQ5K, QuantizedTensorQ6K, Tensor, Q4_0_BLOCK_SIZE, Q4_K_BLOCK_SIZE,
    Q8_0_BLOCK_SIZE,
};
use quantinfer_format::{qk_channel, GgmlType, GgufReader};

use super::loader::load_ggml_as_float;
use crate::{linear::LinearWeight, Result, RuntimeError};

pub(crate) fn load_ggml_packed_q4(
    reader: &GgufReader,
    name: &str,
    rope_heads: Option<usize>,
) -> Result<LinearWeight> {
    let weight = reader.tensor_q4_0_packed(name)?;
    let &[input, output] = weight.shape().dims() else {
        return Err(RuntimeError::InvalidInput(
            "packed Q4_0 projection must be rank 2".into(),
        ));
    };
    if !input.is_multiple_of(Q4_0_BLOCK_SIZE) {
        return Err(RuntimeError::InvalidInput(
            "packed Q4_0 output rows require block-aligned input".into(),
        ));
    }
    let weight = if let Some(dim) = rope_head_dim(name, output, rope_heads)? {
        PackedQuantizedTensor4::from_blocks(
            weight.shape().clone(),
            reorder_ggml_rows(weight.blocks(), input / Q4_0_BLOCK_SIZE, dim),
        )?
    } else {
        weight
    };
    Ok(LinearWeight::PackedQ4_0OutputRows(weight))
}

fn source_rows(name: &str, n: usize, rope_heads: Option<usize>) -> Result<Option<Vec<usize>>> {
    Ok(rope_head_dim(name, n, rope_heads)?.map(|dim| {
        let mut source = vec![0; n];
        for row in 0..n {
            source[qk_channel(row, dim)] = row;
        }
        source
    }))
}

/// Convert canonical Q4_0 to resident LUT bit planes without materializing
/// unpacked codes or making a second matrix for the Q/K permutation.
pub(crate) fn load_ggml_lut4(
    reader: &GgufReader,
    name: &str,
    rope_heads: Option<usize>,
) -> Result<LinearWeight> {
    let info = reader.tensor_info(name)?;
    let invalid = || RuntimeError::InvalidInput(format!("invalid GGML LUT4 matrix {name}"));
    let &[k, n] = info.shape.as_slice() else {
        return Err(invalid());
    };
    if info.dtype != GgmlType::Q4_0 || k == 0 || n == 0 || !k.is_multiple_of(32) {
        return Err(invalid());
    }
    let data = reader.tensor_data(name)?;
    let (blocks, tail) = data.as_chunks::<18>();
    let stride = k / 32;
    if !tail.is_empty() || stride.checked_mul(n) != Some(blocks.len()) {
        return Err(invalid());
    }
    let permutation = source_rows(name, n, rope_heads)?;
    let lut = quantinfer_kernel::Lut4Weights::from_packed_output_blocks(
        &info.shape.clone().into(),
        |row, index| {
            let physical = permutation.as_ref().map_or(row, |p| p[row]);
            let bytes = &blocks[physical * stride + index];
            quantinfer_core::PackedQ4_0Block {
                scale: half::f16::from_le_bytes([bytes[0], bytes[1]]).to_f32(),
                values: bytes[2..].try_into().expect("16-byte Q4_0 payload"),
            }
        },
    )?;
    Ok(LinearWeight::Lut4OutputRows(lut))
}

pub(crate) fn load_ggml_k_panels(
    reader: &GgufReader,
    name: &str,
    rope_heads: Option<usize>,
) -> Result<LinearWeight> {
    use quantinfer_core::{Q4KOutputPanels, Q5KOutputPanels, Q6KBlock, Q6KOutputPanels};
    let info = reader.tensor_info(name)?;
    let invalid = || RuntimeError::InvalidInput(format!("invalid GGML K panel matrix {name}"));
    let &[k, n] = info.shape.as_slice() else {
        return Err(invalid());
    };
    if k == 0 || !k.is_multiple_of(256) || n == 0 || !n.is_multiple_of(16) {
        return Err(invalid());
    }
    let data = reader.tensor_data(name)?;
    let stride = k / 256;
    let size = match info.dtype {
        GgmlType::Q4_K => 144,
        GgmlType::Q5_K => 176,
        GgmlType::Q6_K if !reader.uses_legacy_quant_block_layout()? => 210,
        _ => return Err(invalid()),
    };
    if stride
        .checked_mul(n)
        .and_then(|count| count.checked_mul(size))
        != Some(data.len())
    {
        return Err(invalid());
    }
    let permutation = source_rows(name, n, rope_heads)?;
    let offset =
        |row: usize, index: usize| permutation.as_ref().map_or(row, |p| p[row]) * stride + index;
    let shape = info.shape.clone().into();
    if info.dtype == GgmlType::Q4_K {
        let blocks = data.as_chunks::<144>().0;
        Ok(LinearWeight::PanelsQ4_K(Q4KOutputPanels::from_ggml_blocks(
            &shape,
            |row, i| &blocks[offset(row, i)],
        )?))
    } else if info.dtype == GgmlType::Q5_K {
        let blocks = data.as_chunks::<176>().0;
        Ok(LinearWeight::PanelsQ5_K(Q5KOutputPanels::from_ggml_blocks(
            &shape,
            |row, i| &blocks[offset(row, i)],
        )?))
    } else {
        let blocks = data.as_chunks::<210>().0;
        Ok(LinearWeight::PanelsQ6_K(
            Q6KOutputPanels::from_output_blocks(&shape, |row, i| {
                let b = &blocks[offset(row, i)];
                Q6KBlock {
                    scale: half::f16::from_le_bytes([b[208], b[209]]).to_f32(),
                    scales: std::array::from_fn(|j| b[192 + j] as i8),
                    low_bits: b[..128].try_into().unwrap(),
                    high_bits: b[128..192].try_into().unwrap(),
                }
            })?,
        ))
    }
}

/// Decode GGML blocks straight into the resident W8A8 layout. Only the
/// Q/K source row indices need temporary storage, never a decoded matrix.
pub(crate) fn load_ggml_q8_panels(
    reader: &GgufReader,
    name: &str,
    rope_heads: Option<usize>,
) -> Result<LinearWeight> {
    use quantinfer_core::{Q8OutputPanels, Q8_0Block};
    let info = reader.tensor_info(name)?;
    let invalid = || RuntimeError::InvalidInput(format!("invalid GGML Q8_0 panel matrix {name}"));
    let &[k, n] = info.shape.as_slice() else {
        return Err(invalid());
    };
    if info.dtype != GgmlType::Q8_0
        || k == 0
        || !k.is_multiple_of(32)
        || n == 0
        || !n.is_multiple_of(16)
    {
        return Err(invalid());
    }
    let data = reader.tensor_data(name)?;
    let (blocks, tail) = data.as_chunks::<34>();
    let stride = k / 32;
    if !tail.is_empty() || stride.checked_mul(n) != Some(blocks.len()) {
        return Err(invalid());
    }
    let permutation = source_rows(name, n, rope_heads)?;
    let panels = Q8OutputPanels::from_output_blocks(&info.shape.clone().into(), |row, index| {
        let physical = permutation.as_ref().map_or(row, |p| p[row]);
        let bytes = &blocks[physical * stride + index];
        Q8_0Block {
            scale: half::f16::from_le_bytes([bytes[0], bytes[1]]).to_f32(),
            values: std::array::from_fn(|i| bytes[2 + i] as i8),
        }
    })?;
    Ok(LinearWeight::PanelsQ8_0(panels))
}

pub(crate) fn load_ggml_linear(
    reader: &GgufReader,
    name: &str,
    rope_heads: Option<usize>,
) -> Result<LinearWeight> {
    let info = reader.tensor_info(name)?;
    let &[input, output] = info.shape.as_slice() else {
        return Err(RuntimeError::InvalidInput(format!(
            "GGML matrix {name} must be rank 2"
        )));
    };
    match info.dtype {
        GgmlType::Q8_0 if input != 0 && input.is_multiple_of(Q8_0_BLOCK_SIZE) => {
            let weight = reader.tensor_q8_0(name)?;
            let weight = if let Some(dim) = rope_head_dim(name, output, rope_heads)? {
                QuantizedTensor::from_blocks(
                    weight.shape().clone(),
                    reorder_ggml_rows(weight.blocks(), input / Q8_0_BLOCK_SIZE, dim),
                )?
            } else {
                weight
            };
            Ok(LinearWeight::Q8_0OutputRows(weight))
        }
        GgmlType::Q4_0 if input != 0 && input.is_multiple_of(Q4_0_BLOCK_SIZE) => {
            let weight = reader.tensor_q4_0(name)?;
            let weight = if let Some(dim) = rope_head_dim(name, output, rope_heads)? {
                QuantizedTensor4::from_blocks(
                    weight.shape().clone(),
                    reorder_ggml_rows(weight.blocks(), input / Q4_0_BLOCK_SIZE, dim),
                )?
            } else {
                weight
            };
            Ok(LinearWeight::Q4_0OutputRows(weight))
        }
        GgmlType::Q4_K if input != 0 && input.is_multiple_of(Q4_K_BLOCK_SIZE) => {
            let weight = reader.tensor_q4_k(name)?;
            let weight = if let Some(dim) = rope_head_dim(name, output, rope_heads)? {
                QuantizedTensorQ4K::from_blocks(
                    weight.shape().clone(),
                    reorder_ggml_rows(weight.blocks(), input / Q4_K_BLOCK_SIZE, dim),
                )?
            } else {
                weight
            };
            Ok(LinearWeight::Q4_KOutputRows(weight))
        }
        GgmlType::Q5_K if input != 0 && input.is_multiple_of(Q4_K_BLOCK_SIZE) => {
            let weight = reader.tensor_q5_k(name)?;
            let weight = if let Some(dim) = rope_head_dim(name, output, rope_heads)? {
                QuantizedTensorQ5K::from_blocks(
                    weight.shape().clone(),
                    reorder_ggml_rows(weight.blocks(), input / Q4_K_BLOCK_SIZE, dim),
                )?
            } else {
                weight
            };
            Ok(LinearWeight::Q5_KOutputRows(weight))
        }
        GgmlType::Q6_K if input != 0 && input.is_multiple_of(Q4_K_BLOCK_SIZE) => {
            let weight = reader.tensor_q6_k(name)?;
            let weight = if let Some(dim) = rope_head_dim(name, output, rope_heads)? {
                QuantizedTensorQ6K::from_blocks(
                    weight.shape().clone(),
                    reorder_ggml_rows(weight.blocks(), input / Q4_K_BLOCK_SIZE, dim),
                )?
            } else {
                weight
            };
            Ok(LinearWeight::Q6_KOutputRows(weight))
        }
        GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => Ok(LinearWeight::F32(load_ggml_matrix(
            reader, name, rope_heads,
        )?)),
        dtype => Err(RuntimeError::InvalidInput(format!(
            "unsupported GGML projection {name} with input width {input} and type {dtype:?}"
        ))),
    }
}

fn rope_head_dim(name: &str, output: usize, rope_heads: Option<usize>) -> Result<Option<usize>> {
    rope_heads
        .map(|heads| {
            if heads == 0
                || output == 0
                || !output.is_multiple_of(heads)
                || !(output / heads).is_multiple_of(2)
            {
                return Err(RuntimeError::InvalidInput(format!(
                    "GGML matrix {name} has an invalid RoPE layout"
                )));
            }
            Ok(output / heads)
        })
        .transpose()
}

fn reorder_ggml_rows<T: Clone>(blocks: &[T], row_blocks: usize, dim: usize) -> Vec<T> {
    let mut ordered = blocks.to_vec();
    for (row, values) in blocks.chunks_exact(row_blocks).enumerate() {
        let start = qk_channel(row, dim) * row_blocks;
        ordered[start..start + row_blocks].clone_from_slice(values);
    }
    ordered
}

/// Retain 16-bit storage in logical [input, output] order. Permute Q/K
/// channels directly on the bit pattern, before any floating conversion.
pub(crate) fn load_compact_float(
    reader: &GgufReader,
    name: &str,
    dtype: quantinfer_core::DType,
    heads: Option<usize>,
) -> Result<LinearWeight> {
    let shape = &reader.tensor_info(name)?.shape;
    let invalid = || RuntimeError::InvalidInput(format!("invalid compact projection {name}"));
    let &[k, n] = shape.as_slice() else {
        return Err(invalid());
    };
    let raw = reader.tensor_data(name)?;
    let (src, remainder) = raw.as_chunks::<2>();
    if !remainder.is_empty() || k == 0 || n == 0 || k.checked_mul(n) != Some(src.len()) {
        return Err(invalid());
    }
    // This path bypasses tensor_f32. Preserve the same finite-weight rule
    // before the raw bytes reach any kernel, including scalar fallback.
    let exponent = match dtype {
        quantinfer_core::DType::F16 => 0x7c00,
        quantinfer_core::DType::BF16 => 0x7f80,
        _ => return Err(invalid()),
    };
    if src
        .iter()
        .any(|&v| u16::from_le_bytes(v) & exponent == exponent)
    {
        return Err(RuntimeError::InvalidInput(format!(
            "GGUF tensor {name} contains non-finite values"
        )));
    }
    let bits = if reader.matrix_uses_output_rows(name)? {
        let dim = if reader.uses_ggml_output_rows()? {
            rope_head_dim(name, n, heads)?
        } else {
            None
        };
        let mut dst = vec![0; src.len()];
        for j in (0..n).step_by(64) {
            let stop = (j + 64).min(n);
            for i in (0..k).step_by(64) {
                for col in j..stop {
                    let output = dim.map_or(col, |d| qk_channel(col, d));
                    for row in i..(i + 64).min(k) {
                        dst[row * n + output] = u16::from_le_bytes(src[col * k + row]);
                    }
                }
            }
        }
        dst
    } else {
        src.iter().map(|&v| u16::from_le_bytes(v)).collect()
    };
    Ok(LinearWeight::CompactFloat {
        dtype,
        shape: shape.clone().into(),
        bits,
    })
}

/// Keep the same checked source tensor as the ordinary F32 loader.
/// Apply the Q/K channel permutation directly into the final stripes.
pub(crate) fn load_ggml_f32_panels(
    reader: &GgufReader,
    name: &str,
    rope_heads: Option<usize>,
) -> Result<LinearWeight> {
    let tensor = reader.tensor_f32(name)?;
    let invalid = || RuntimeError::InvalidInput(format!("invalid F32 panel shape for {name}"));
    let &[k, n] = tensor.shape().dims() else {
        return Err(invalid());
    };
    if k == 0 || n == 0 || !n.is_multiple_of(16) {
        return Err(invalid());
    }
    let head_dim = rope_head_dim(name, n, rope_heads)?;
    let source = tensor.as_f32()?;
    let mut panels = vec![[0.; 16]; source.len() / 16];
    for (index, column) in source.chunks_exact(k).enumerate() {
        let output = head_dim.map_or(index, |d| qk_channel(index, d));
        let base = output / 16 * k;
        for (dst, &v) in panels[base..base + k].iter_mut().zip(column) {
            dst[output % 16] = v;
        }
    }
    Ok(LinearWeight::PanelsF32 {
        shape: tensor.shape().clone(),
        panels,
    })
}

pub(crate) fn load_ggml_matrix(
    reader: &GgufReader,
    name: &str,
    rope_heads: Option<usize>,
) -> Result<Tensor> {
    let tensor = load_ggml_as_float(reader, name)?;
    let &[input, output] = tensor.shape().dims() else {
        return Err(RuntimeError::InvalidInput(format!(
            "GGML matrix {name} must be rank 2"
        )));
    };
    let source = tensor.as_f32()?;
    let mut weights = vec![0.0; source.len()];
    let head_dim = rope_head_dim(name, output, rope_heads)?;
    // Bound both sides of the transpose's working set, including large LM heads.
    // This only reorders independent copies; floating bits and RoPE rows are unchanged.
    const TILE: usize = 64;
    for output_start in (0..output).step_by(TILE) {
        let output_end = (output_start + TILE).min(output);
        for input_start in (0..input).step_by(TILE) {
            let input_end = (input_start + TILE).min(input);
            let rows = &source[output_start * input..output_end * input];
            for (local_output, row) in rows.chunks_exact(input).enumerate() {
                let output_index = output_start + local_output;
                let column = head_dim.map_or(output_index, |dim| qk_channel(output_index, dim));
                for (local_input, &value) in row[input_start..input_end].iter().enumerate() {
                    weights[(input_start + local_input) * output + column] = value;
                }
            }
        }
    }
    Ok(Tensor::from_f32(vec![input, output], weights)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use quantinfer_format::GgufWriter;

    #[test]
    fn floating_gguf_matrix_layout_preserves_bits_at_tile_edges_and_qk_channels() {
        for dtype in [GgmlType::F32, GgmlType::F16, GgmlType::BF16] {
            for input in [1, 7, 63, 64, 65, 127, 257] {
                let plain = [1, 3, 63, 64, 65, 129, 257].map(|output| (output, None));
                let rotary = [(8, Some(1)), (24, Some(3)), (128, Some(1)), (384, Some(3))];
                for (output, heads) in plain.into_iter().chain(rotary) {
                    let mut state = 0x5b12_3a09_u32;
                    let source: Vec<_> = (0..input * output)
                        .map(|index| {
                            state ^= state << 13;
                            state ^= state >> 17;
                            state ^= state << 5;
                            let bits = if index % 17 == 0 {
                                (state & 1) << 31
                            } else if index % 19 == 0 {
                                ((state & 1) << 31) | 1
                            } else {
                                (state & 0x807f_ffff) | 0x3f00_0000
                            };
                            f32::from_bits(bits)
                        })
                        .collect();
                    let mut writer = GgufWriter::new();
                    match dtype {
                        GgmlType::F32 => {
                            writer.add_f32_tensor("matrix", vec![input, output], &source)
                        }
                        GgmlType::F16 => {
                            writer.add_f16_tensor("matrix", vec![input, output], &source)
                        }
                        GgmlType::BF16 => {
                            writer.add_bf16_tensor("matrix", vec![input, output], &source)
                        }
                        _ => unreachable!(),
                    }
                    .unwrap();
                    let reader = GgufReader::open(writer.finish().unwrap()).unwrap();
                    let decoded = reader.tensor_f32("matrix").unwrap();
                    let result = load_ggml_matrix(&reader, "matrix", heads).unwrap();
                    assert_eq!(result.shape().dims(), &[input, output]);
                    let actual = result.as_f32().unwrap();
                    let decoded = decoded.as_f32().unwrap();
                    for feature in 0..input {
                        for channel in 0..output {
                            // Invert adjacent-pair RoPE storage independently of qk_channel.
                            let stored_row = heads.map_or(channel, |heads| {
                                let width = output / heads;
                                let head = channel / width;
                                let local = channel % width;
                                head * width + 2 * (local % (width / 2)) + local / (width / 2)
                            });
                            assert_eq!(
                                actual[feature * output + channel].to_bits(),
                                decoded[stored_row * input + feature].to_bits(),
                                "{dtype:?} {input}x{output}, heads={heads:?}, [{feature},{channel}]"
                            );
                        }
                    }
                }
            }
        }
    }
}
