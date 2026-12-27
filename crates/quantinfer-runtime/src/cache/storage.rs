//! Physical KV values and explicit F32 views.
use half::{f16, slice::HalfFloatSliceExt};
use serde::{Deserialize, Serialize};

use crate::{Result, RuntimeError};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KvStorage {
    #[default]
    F32,
    F16,
}

impl KvStorage {
    pub fn element_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum KvValues {
    F32(Vec<f32>),
    F16(Vec<f16>),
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
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::Paged(p) => p.len(),
            Self::F16(v) => v.len(),
        }
    }

    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::F32(v) => v.len() * 4,
            Self::Paged(p) => p.len() * 4,
            Self::F16(v) => v.len() * 2,
        }
    }

    pub fn allocated_bytes(&self) -> usize {
        match self {
            Self::F32(v) => v.capacity() * 4,
            Self::Paged(p) => p.allocated() * 4,
            Self::F16(v) => v.capacity() * 2,
        }
    }

    pub fn validate_append(&self, values: &[f32]) -> Result<()> {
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
        }
    }

    pub fn extend_from_slice(&mut self, values: &[f32]) {
        match self {
            Self::F32(v) => v.extend_from_slice(values),
            Self::Paged(p) => p.extend(values),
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
            Self::F16(_) => Err(RuntimeError::InvalidInput(
                "F16 KV has no borrowed F32 slice; use keys()/values() to decode".into(),
            )),
        }
    }

    pub fn decoded(&self) -> Vec<f32> {
        match self {
            Self::F32(v) => v.clone(),
            Self::Paged(p) => p.decoded(),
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
            Self::F16(values) => {
                reserve(scratch, values.len(), maximum)?;
                scratch.resize(values.len(), 0.0);
                values.convert_to_f32_slice(scratch);
                Ok(scratch)
            }
        }
    }
}
