//! Resident Q4_0 storage: one F32 scale and sixteen packed code bytes per block.
use crate::{CoreError, Result, Shape};

use super::{Q4_0Block, QuantizedTensor4, Q4_0_BLOCK_SIZE};

#[derive(Debug, Clone, PartialEq)]
pub struct PackedQ4_0Block {
    pub scale: f32,
    /// Low nibbles are logical values 0..16, high nibbles are values 16..32.
    pub values: [u8; Q4_0_BLOCK_SIZE / 2],
}

impl PackedQ4_0Block {
    pub fn code(&self, index: usize) -> u8 {
        assert!(index < Q4_0_BLOCK_SIZE);
        let byte = self.values[index % 16];
        if index < 16 {
            byte & 15
        } else {
            byte >> 4
        }
    }

    pub fn unpack_values(&self) -> [u8; Q4_0_BLOCK_SIZE] {
        std::array::from_fn(|index| self.code(index))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PackedQuantizedTensor4 {
    shape: Shape,
    blocks: Vec<PackedQ4_0Block>,
}

impl PackedQuantizedTensor4 {
    pub fn from_blocks(shape: impl Into<Shape>, blocks: Vec<PackedQ4_0Block>) -> Result<Self> {
        let shape = shape.into();
        shape.validate()?;
        let elements = shape.num_elements()?;
        if !elements.is_multiple_of(Q4_0_BLOCK_SIZE) || elements / Q4_0_BLOCK_SIZE != blocks.len() {
            return Err(CoreError::InvalidData(
                "packed Q4_0 block count does not match tensor shape".into(),
            ));
        }
        if blocks.iter().any(|block| !block.scale.is_finite()) {
            return Err(CoreError::InvalidData(
                "packed Q4_0 scales must be finite".into(),
            ));
        }
        Ok(Self { shape, blocks })
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn blocks(&self) -> &[PackedQ4_0Block] {
        &self.blocks
    }

    pub fn allocated_bytes(&self) -> usize {
        self.blocks.capacity() * std::mem::size_of::<PackedQ4_0Block>()
    }

    /// Compatibility conversion for backends that explicitly request logical codes.
    pub fn unpack(&self) -> Result<QuantizedTensor4> {
        QuantizedTensor4::from_blocks(
            self.shape.clone(),
            self.blocks
                .iter()
                .map(|block| Q4_0Block {
                    scale: block.scale,
                    values: block.unpack_values(),
                })
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_codes_preserve_both_nibble_halves_and_use_twenty_bytes() {
        let blocks = vec![PackedQ4_0Block {
            scale: -0.25,
            values: std::array::from_fn(|i| i as u8 | (((15 - i) as u8) << 4)),
        }];
        let tensor = PackedQuantizedTensor4::from_blocks(vec![32, 1], blocks).unwrap();
        let logical = tensor.unpack().unwrap();
        assert_eq!(tensor.allocated_bytes(), 20);
        assert_eq!(std::mem::size_of::<Q4_0Block>(), 36);
        for i in 0..16 {
            assert_eq!(logical.blocks()[0].values[i], i as u8);
            assert_eq!(logical.blocks()[0].values[i + 16], (15 - i) as u8);
        }
        assert_eq!(logical.blocks()[0].scale, -0.25);
    }

    #[test]
    fn packed_blocks_validate_shape_count_and_scale() {
        let block = PackedQ4_0Block {
            scale: 1.0,
            values: [0; 16],
        };
        assert!(PackedQuantizedTensor4::from_blocks(vec![33], vec![block.clone()]).is_err());
        assert!(PackedQuantizedTensor4::from_blocks(vec![64], vec![block.clone()]).is_err());
        assert!(PackedQuantizedTensor4::from_blocks(
            vec![32],
            vec![PackedQ4_0Block {
                scale: f32::INFINITY,
                ..block
            }]
        )
        .is_err());
    }
}
