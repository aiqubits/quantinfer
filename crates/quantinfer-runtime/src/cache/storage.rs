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

// Positive F32 encodings sort by magnitude, with infinities and all NaN
// payloads above the finite range. An integer reduction lets the compiler
// vectorize validation without converting each F16 element twice.
fn max_magnitude_bits(values: &[f32]) -> u32 {
    values.iter().map(|v| v.abs().to_bits()).max().unwrap_or(0)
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
            && (!values.len().is_multiple_of(BLOCK)
                || max_magnitude_bits(values) >= f32::INFINITY.to_bits())
        {
            return Err(RuntimeError::InvalidInput(
                "Q8_0 KV requires complete finite blocks".into(),
            ));
        }
        // Round-to-nearest-even overflows at the midpoint between the
        // largest finite half (65504) and the next power of two (65536).
        const HALF_OVERFLOW: u32 = 65_520.0_f32.to_bits();
        if matches!(self, Self::F16(_)) && max_magnitude_bits(values) >= HALF_OVERFLOW {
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
                    v.push(
                        quantinfer_quant::quantize_q8_0_block(chunk)
                            .expect("both K and V validated before appending"),
                    );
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_cache_writes_the_native_blocks_even_at_extreme_scales() {
        let mut cache = KvValues::new(KvStorage::Q8_0);
        let mut expected = Vec::new();
        for peak in [0., f32::from_bits(1), 1., 1000., f32::MAX] {
            let values = std::array::from_fn(|i| (i as f32 / 16. - 1.) * peak);
            cache.validate_append(&values).unwrap();
            cache.extend_from_slice(&values);
            expected.push(quantinfer_quant::quantize_q8_0_block(&values).unwrap());
        }
        assert!(cache.decoded().iter().all(|x| x.is_finite()));
        let KvValues::Q8_0(blocks) = cache else {
            unreachable!()
        };
        assert_eq!(blocks, expected);
    }
}
