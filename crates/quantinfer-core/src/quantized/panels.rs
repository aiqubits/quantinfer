//! Resident GGML Q4_0 and Q8_0 panels. This is not a serialization layout.
use super::{PackedQ4_0Block, PackedQuantizedTensor4, Q8_0Block, QuantizedTensor};
use crate::{CoreError, Result, Shape};

/// Sixteen output channels for the same 32 consecutive inputs. Each
/// lane holds four bytes for one column within each group.
#[derive(Clone, Debug)]
#[repr(C)]
pub struct OutputPanel<const GROUPS: usize> {
    pub groups: [[u8; 64]; GROUPS],
    pub scales: [f32; 16],
}

/// Q4 packs the codes at offsets 0 and +16 into the two nibbles.
pub type Q4Panel = OutputPanel<4>;
/// Q8 codes are shifted by 128 for unsigned by signed dot products.
pub type Q8Panel = OutputPanel<8>;
const _: () = assert!(size_of::<Q4Panel>() == 16 * size_of::<PackedQ4_0Block>());
const _: () = assert!(size_of::<Q8Panel>() == 16 * size_of::<Q8_0Block>());

#[derive(Debug, Clone)]
pub struct OutputPanels<const GROUPS: usize> {
    shape: Shape,
    panels: Vec<OutputPanel<GROUPS>>,
}

pub type Q4OutputPanels = OutputPanels<4>;
pub type Q8OutputPanels = OutputPanels<8>;

impl<const GROUPS: usize> OutputPanels<GROUPS> {
    fn interleave(
        shape: &Shape,
        write: impl Fn(&mut OutputPanel<GROUPS>, usize, usize, usize) -> Result<()>,
    ) -> Result<Self> {
        let &[input, output] = shape.dims() else {
            return Err(CoreError::InvalidShape("expected a panel matrix".into()));
        };
        if input == 0 || output == 0 || !input.is_multiple_of(32) || !output.is_multiple_of(16) {
            return Err(CoreError::InvalidShape(
                "projection panel needs 32 inputs and 16 outputs per tile".into(),
            ));
        }
        shape.validate()?;
        let stride = input / 32;
        let mut panels = Vec::new();
        panels
            .try_reserve_exact(shape.num_elements()? / (16 * 32))
            .map_err(|_| CoreError::InvalidData("unable to allocate projection panels".into()))?;
        for start in (0..output).step_by(16) {
            for k in 0..stride {
                let mut panel = OutputPanel {
                    groups: [[0; 64]; GROUPS],
                    scales: [0.; 16],
                };
                for lane in 0..16 {
                    write(&mut panel, lane, start + lane, k)?;
                }
                panels.push(panel);
            }
        }
        Ok(Self {
            shape: shape.clone(),
            panels,
        })
    }

    pub fn panels(&self) -> &[OutputPanel<GROUPS>] {
        &self.panels
    }
    pub fn shape(&self) -> &Shape {
        &self.shape
    }
    pub fn allocated_bytes(&self) -> usize {
        self.panels.capacity() * size_of::<OutputPanel<GROUPS>>()
    }
}

impl Q4OutputPanels {
    pub fn pack(source: &PackedQuantizedTensor4) -> Result<Self> {
        let stride = source.shape().dims().first().copied().unwrap_or(0) / 32;
        Self::interleave(source.shape(), |panel, lane, row, k| {
            let block = &source.blocks()[row * stride + k];
            panel.scales[lane] = block.scale;
            for (g, codes) in block.values.as_chunks::<4>().0.iter().enumerate() {
                panel.groups[g][lane * 4..lane * 4 + 4].copy_from_slice(codes);
            }
            Ok(())
        })
    }

    /// Lossless fallback for kernels which do not understand this layout.
    pub fn output_rows(&self) -> Result<PackedQuantizedTensor4> {
        let mut blocks = Vec::with_capacity(self.panels.len() * 16);
        for group in self.panels.chunks_exact(self.shape.dims()[0] / 32) {
            for lane in 0..16 {
                blocks.extend(group.iter().map(|panel| PackedQ4_0Block {
                    scale: panel.scales[lane],
                    values: std::array::from_fn(|i| panel.groups[i / 4][lane * 4 + i % 4]),
                }));
            }
        }
        PackedQuantizedTensor4::from_blocks(self.shape.clone(), blocks)
    }
}

impl Q8OutputPanels {
    pub fn pack(source: &QuantizedTensor) -> Result<Self> {
        let stride = source.shape().dims().first().copied().unwrap_or(0) / 32;
        Self::from_output_blocks(source.shape(), |row, k| {
            source.blocks()[row * stride + k].clone()
        })
    }

    /// Read each logical output block once, without an intermediate row matrix.
    pub fn from_output_blocks(
        shape: &Shape,
        read: impl Fn(usize, usize) -> Q8_0Block,
    ) -> Result<Self> {
        Self::interleave(shape, |panel, lane, row, k| {
            let block = read(row, k);
            if !block.scale.is_finite() {
                return Err(CoreError::InvalidData("non-finite Q8_0 panel scale".into()));
            }
            panel.scales[lane] = block.scale;
            for (g, codes) in block.values.as_chunks::<4>().0.iter().enumerate() {
                panel.groups[g][lane * 4..lane * 4 + 4]
                    .copy_from_slice(&codes.map(|v| v as u8 ^ 0x80));
            }
            Ok(())
        })
    }

    /// Restore signed GGML codes exactly, including -128 and negative scales.
    pub fn output_rows(&self) -> Result<QuantizedTensor> {
        let mut blocks = Vec::with_capacity(self.panels.len() * 16);
        for group in self.panels.chunks_exact(self.shape.dims()[0] / 32) {
            for lane in 0..16 {
                blocks.extend(group.iter().map(|panel| Q8_0Block {
                    scale: panel.scales[lane],
                    values: std::array::from_fn(|i| {
                        (panel.groups[i / 4][lane * 4 + i % 4] ^ 0x80) as i8
                    }),
                }));
            }
        }
        QuantizedTensor::from_blocks(self.shape.clone(), blocks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn q8_roundtrip_preserves_signed_extremes_and_resident_size() {
        for (k, n) in [(32, 16), (96, 48), (32, 17), (16, 32)] {
            let input = QuantizedTensor::from_blocks(
                vec![k, n],
                (0..k * n / 32)
                    .map(|i| Q8_0Block {
                        scale: (i as f32 - 18.) / 32.,
                        values: std::array::from_fn(|j| (i * 32 + j) as i8),
                    })
                    .collect(),
            )
            .unwrap();
            if k % 32 != 0 || n % 16 != 0 {
                assert!(Q8OutputPanels::pack(&input).is_err());
                continue;
            }
            let packed = Q8OutputPanels::pack(&input).unwrap();
            assert_eq!(
                packed.allocated_bytes(),
                std::mem::size_of_val(input.blocks())
            );
            assert_eq!(packed.output_rows().unwrap(), input);
        }
    }

    #[test]
    fn q8_rejects_invalid_scales_and_shapes_before_use() {
        let shape = Shape::from(vec![32, 16]);
        assert!(
            Q8OutputPanels::from_output_blocks(&shape, |_, _| Q8_0Block {
                scale: f32::NAN,
                values: [0; 32]
            })
            .is_err()
        );
        for dims in [vec![], vec![32], vec![32, 0], vec![usize::MAX - 31, 32]] {
            assert!(
                Q8OutputPanels::from_output_blocks(&dims.into(), |_, _| unreachable!()).is_err()
            );
        }
    }

    #[test]
    fn roundtrip_preserves_every_nibble_and_scale() {
        for (input, output) in [(32, 16), (96, 48), (256, 32), (32, 17), (16, 32)] {
            let q = PackedQuantizedTensor4::from_blocks(
                vec![input, output],
                (0..input * output / 32)
                    .map(|i| PackedQ4_0Block {
                        scale: (i as f32 - 10.) / 32.,
                        values: std::array::from_fn(|j| (i * 31 + j * 7) as u8),
                    })
                    .collect(),
            )
            .unwrap();
            if input % 32 != 0 || output % 16 != 0 {
                assert!(Q4OutputPanels::pack(&q).is_err());
                continue;
            }
            let p = Q4OutputPanels::pack(&q).unwrap();
            assert_eq!(p.allocated_bytes(), q.allocated_bytes());
            assert_eq!(p.output_rows().unwrap(), q);
        }
    }
}
