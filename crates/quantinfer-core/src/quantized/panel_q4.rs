//! Resident GGML Q4_0 panels. This is not a serialization layout.
use super::{PackedQ4_0Block, PackedQuantizedTensor4};
use crate::{CoreError, Result, Shape};

/// Sixteen output channels for the same 32 consecutive inputs. Each dword
/// contains four adjacent codes in its low nibbles and the +16 codes above.
#[derive(Clone, Debug)]
#[repr(C)]
pub struct Q4Panel {
    pub groups: [[u8; 64]; 4],
    pub scales: [f32; 16],
}

const _: () = assert!(size_of::<Q4Panel>() == 16 * size_of::<PackedQ4_0Block>());

#[derive(Debug, Clone)]
pub struct Q4OutputPanels {
    shape: Shape,
    panels: Vec<Q4Panel>,
}

impl Q4OutputPanels {
    pub fn pack(source: &PackedQuantizedTensor4) -> Result<Self> {
        let &[input, output] = source.shape().dims() else {
            return Err(CoreError::InvalidShape("expected Q4 matrix".into()));
        };
        if input == 0 || output == 0 || !input.is_multiple_of(32) || !output.is_multiple_of(16) {
            return Err(CoreError::InvalidShape(
                "Q4 panel needs 32 inputs and 16 outputs per tile".into(),
            ));
        }
        let stride = input / 32;
        let mut panels = Vec::new();
        panels
            .try_reserve_exact(source.blocks().len() / 16)
            .map_err(|_| CoreError::InvalidData("unable to allocate Q4 panels".into()))?;
        for rows in source.blocks().chunks_exact(16 * stride) {
            for k in 0..stride {
                let mut panel = Q4Panel {
                    groups: [[0; 64]; 4],
                    scales: [0.; 16],
                };
                for lane in 0..16 {
                    let block = &rows[lane * stride + k];
                    panel.scales[lane] = block.scale;
                    for (g, codes) in block.values.as_chunks::<4>().0.iter().enumerate() {
                        panel.groups[g][lane * 4..lane * 4 + 4].copy_from_slice(codes);
                    }
                }
                panels.push(panel);
            }
        }
        Ok(Self {
            shape: source.shape().clone(),
            panels,
        })
    }
    pub fn panels(&self) -> &[Q4Panel] {
        &self.panels
    }
    pub fn shape(&self) -> &Shape {
        &self.shape
    }
    pub fn allocated_bytes(&self) -> usize {
        self.panels.capacity() * size_of::<Q4Panel>()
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

#[cfg(test)]
mod tests {
    use super::*;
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
