//! Physical KV values and explicit F32 views.
use half::{f16, slice::HalfFloatSliceExt};
use quantinfer_core::{Q8_0Block, Q8_0_BLOCK_SIZE as BLOCK};
use serde::{Deserialize, Serialize};

use crate::{Result, RuntimeError};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KvStorage {
    #[default]
    F32,
    F16,
    /// A native F32 scale and 32 signed codes per block, distinct from GGML wire bytes.
    Q8_0,
}

impl KvStorage {
    /// Per-code payload only. Use storage_bytes to include block metadata.
    pub fn element_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::Q8_0 => 1,
        }
    }

    pub fn storage_bytes(self, elements: usize) -> Result<usize> {
        if self == Self::Q8_0 {
            if !elements.is_multiple_of(BLOCK) {
                return Err(RuntimeError::InvalidInput(
                    "Q8_0 KV requires a head dimension divisible by 32".into(),
                ));
            }
            (elements / BLOCK)
                .checked_mul(size_of::<Q8_0Block>())
                .ok_or_else(allocation_error)
        } else {
            elements
                .checked_mul(self.element_bytes())
                .ok_or_else(allocation_error)
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum KvValues {
    F32(Vec<f32>),
    F16(Vec<f16>),
    Q8_0(Vec<Q8_0Block>),
    Paged(super::pages::Pages),
}

fn allocation_error() -> RuntimeError {
    RuntimeError::InvalidInput("cannot allocate KV storage within its capacity".into())
}

fn reserve<T>(values: &mut Vec<T>, required: usize, maximum: usize) -> Result<()> {
    if required > maximum {
        return Err(allocation_error());
    }
    if values.capacity() < required {
        let target = required
            .max(values.capacity().saturating_mul(2))
            .min(maximum);
        values
            .try_reserve_exact(target - values.len())
            .map_err(|_| allocation_error())?;
    }
    Ok(())
}

impl KvValues {
    pub fn new(storage: KvStorage) -> Self {
        match storage {
            KvStorage::F32 => Self::F32(Vec::new()),
            KvStorage::F16 => Self::F16(Vec::new()),
            KvStorage::Q8_0 => Self::Q8_0(Vec::new()),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::Paged(p) => p.len(),
            Self::F16(v) => v.len(),
            Self::Q8_0(v) => v.len() * BLOCK,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::F32(v) => v.len() * 4,
            Self::Paged(p) => p.len() * 4,
            Self::F16(v) => v.len() * 2,
            Self::Q8_0(v) => v.len() * size_of::<Q8_0Block>(),
        }
    }

    pub fn allocated_bytes(&self) -> usize {
        match self {
            Self::F32(v) => v.capacity() * 4,
            Self::Paged(p) => p.allocated() * 4,
            Self::F16(v) => v.capacity() * 2,
            Self::Q8_0(v) => v.capacity() * size_of::<Q8_0Block>(),
        }
    }

    pub fn validate_append(&self, values: &[f32]) -> Result<()> {
        if matches!(self, Self::Q8_0(_))
            && (!values.len().is_multiple_of(BLOCK) || values.iter().any(|v| !v.is_finite()))
        {
            return Err(RuntimeError::InvalidInput(
                "Q8_0 KV requires complete finite blocks".into(),
            ));
        }
        if matches!(self, Self::F16(_))
            && values
                .iter()
                .any(|&v| !v.is_finite() || !f16::from_f32(v).is_finite())
        {
            return Err(RuntimeError::InvalidInput(
                "KV value is not representable as finite F16".into(),
            ));
        }
        Ok(())
    }

    pub fn reserve(&mut self, required: usize, maximum: usize) -> Result<()> {
        match self {
            Self::F32(v) => reserve(v, required, maximum),
            Self::Paged(p) => p.reserve(required, maximum),
            Self::F16(v) => reserve(v, required, maximum),
            Self::Q8_0(v) => reserve(v, required / BLOCK, maximum / BLOCK),
        }
    }

    pub fn extend_from_slice(&mut self, values: &[f32]) {
        match self {
            Self::F32(v) => v.extend_from_slice(values),
            Self::Paged(p) => p.extend(values),
            Self::Q8_0(v) => {
                for chunk in values.as_chunks::<BLOCK>().0 {
                    v.push(quantize_kv_block(chunk));
                }
            }
            Self::F16(v) => {
                let start = v.len();
                v.resize(start + values.len(), f16::ZERO);
                v[start..].convert_from_f32_slice(values);
            }
        }
    }

    pub fn truncate(&mut self, len: usize) {
        match self {
            Self::F32(v) => v.truncate(len),
            Self::Paged(p) => p.truncate(len),
            Self::F16(v) => v.truncate(len),
            Self::Q8_0(v) => v.truncate(len / BLOCK),
        }
    }

    pub fn clear(&mut self) {
        self.truncate(0);
    }

    pub fn as_f32(&self) -> Result<&[f32]> {
        match self {
            Self::F32(v) => Ok(v),
            Self::Paged(_) => Err(RuntimeError::InvalidInput(
                "paged KV is non-contiguous, use keys()/values()".into(),
            )),
            Self::F16(_) | Self::Q8_0(_) => Err(RuntimeError::InvalidInput(
                "Compact KV has no borrowed F32 slice; use keys()/values() to decode".into(),
            )),
        }
    }

    pub fn decoded(&self) -> Vec<f32> {
        match self {
            Self::F32(v) => v.clone(),
            Self::Paged(p) => p.decoded(),
            Self::Q8_0(blocks) => decoded_blocks(blocks).collect(),
            Self::F16(v) => {
                let mut decoded = vec![0.0; v.len()];
                v.convert_to_f32_slice(&mut decoded);
                decoded
            }
        }
    }

    pub fn decode_into<'a>(
        &'a self,
        scratch: &'a mut Vec<f32>,
        maximum: usize,
    ) -> Result<&'a [f32]> {
        match self {
            Self::F32(values) => Ok(values),
            Self::Paged(_) => Err(RuntimeError::InvalidInput(
                "paged KV requires a page view".into(),
            )),
            Self::Q8_0(blocks) => {
                reserve(scratch, self.len(), maximum)?;
                scratch.clear();
                scratch.extend(decoded_blocks(blocks));
                Ok(scratch)
            }
            Self::F16(values) => {
                reserve(scratch, values.len(), maximum)?;
                scratch.resize(values.len(), 0.0);
                values.convert_to_f32_slice(scratch);
                Ok(scratch)
            }
        }
    }
}

fn decoded_blocks(blocks: &[Q8_0Block]) -> impl Iterator<Item = f32> + '_ {
    blocks
        .iter()
        .flat_map(|block| block.values.map(|v| f32::from(v) * block.scale))
}

/// Compare the actual F32 reconstructions seen by attention. Accumulate in
/// F64 to cover subnormals and values near f32::MAX without overflow.
fn reconstruction_error(input: &[f32; BLOCK], block: &Q8_0Block) -> (f64, f64) {
    let mut peak = 0.0f64;
    let mut squared = 0.0;
    for (&x, &q) in input.iter().zip(&block.values) {
        let delta = f64::from(x) - f64::from(f32::from(q) * block.scale);
        peak = peak.max(delta.abs());
        squared += delta * delta;
    }
    (peak, squared)
}

// Reuse the native layout. Moving the peak down a few codes changes
// rounding for the other entries without clipping the largest channel.
// Only accept a strictly better worst error and a lower squared error
// than the original block. Keep the lowest squared error among them.
fn quantize_kv_block(input: &[f32; BLOCK]) -> Q8_0Block {
    let mut best = quantinfer_quant::quantize_q8_0_block(input)
        .expect("both K and V validated before appending");
    let (bound, mut loss) = reconstruction_error(input, &best);
    if loss == 0.0 {
        return best;
    }
    let peak = input.iter().copied().map(f32::abs).fold(0.0, f32::max);
    'trial: for limit in [126., 125., 124.] {
        let scale = peak / limit;
        if !scale.is_normal() || !(scale * limit).is_finite() {
            continue;
        }
        // The largest magnitude maps to at most 126. A reciprocal plus
        // signed half-step proposes codes, then actual rounded F32 products
        // decide whether to keep them. Both error bounds are monotonic.
        let inverse = scale.recip();
        let mut values = [0; BLOCK];
        let mut squared = 0.;
        for (&v, q) in input.iter().zip(&mut values) {
            *q = (v * inverse + 0.5f32.copysign(v)) as i8;
            let delta = f64::from(v) - f64::from(f32::from(*q) * scale);
            squared += delta * delta;
            if delta.abs() >= bound || squared >= loss {
                continue 'trial;
            }
        }
        best = Q8_0Block { scale, values };
        loss = squared;
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_fitting_never_increases_peak_or_squared_reconstruction_error() {
        let mut seed = 17u32;
        let mut improved = 0;
        for gain in [f32::from_bits(1), 1.0e-20, 1., 1.0e20, f32::MAX] {
            for _ in 0..128 {
                let input = std::array::from_fn(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed as i32 as f32 / 2147483648.0) * gain
                });
                let original = quantinfer_quant::quantize_q8_0_block(&input).unwrap();
                let fitted = quantize_kv_block(&input);
                let (a, b) = reconstruction_error(&input, &original);
                let (x, y) = reconstruction_error(&input, &fitted);
                assert!(x.is_finite() && y.is_finite() && x <= a && y <= b);
                if original != fitted {
                    assert!(x < a && y < b);
                    improved += 1;
                }
            }
        }
        assert!(improved > 0);
    }
}
