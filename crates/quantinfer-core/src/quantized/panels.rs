//! Resident GGML Q4_0, Q4_K, Q5_K and Q8_0 panels. This is not a serialization layout.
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

/// One GGML Q4_K or Q5_K super-block for sixteen consecutive output channels.
/// Keeping the original binary16 scale bits leaves four bytes per lane
/// to unpack the eight scale/min pairs without growing resident storage.
#[derive(Clone, Debug)]
#[repr(C)]
pub struct AffineKPanel<const H: usize> {
    pub scale: [u16; 16],
    pub min: [u16; 16],
    pub params: [[u8; 16]; 16],
    pub low: [[u8; 16]; 128],
    pub high: [[u8; 16]; H],
}
pub type Q4KPanel = AffineKPanel<0>;
pub type Q5KPanel = AffineKPanel<32>;
const _: () = assert!(size_of::<Q4KPanel>() == 16 * size_of::<super::Q4KBlock>());
const _: () = assert!(size_of::<Q5KPanel>() == 16 * size_of::<super::Q5KBlock>());

#[derive(Clone, Debug)]
pub struct AffineKOutputPanels<const H: usize> {
    shape: Shape,
    panels: Vec<AffineKPanel<H>>,
}

pub type Q4KOutputPanels = AffineKOutputPanels<0>;
pub type Q5KOutputPanels = AffineKOutputPanels<32>;

impl<const H: usize> AffineKOutputPanels<H> {
    /// Read raw little-endian GGML blocks in logical (output, K block)
    /// order. Native QIF weights may have full-precision scales.
    pub fn from_ggml_blocks<'a, const B: usize>(
        shape: &Shape,
        block: impl Fn(usize, usize) -> &'a [u8; B],
    ) -> Result<Self> {
        if !matches!((H, B), (0, 144) | (32, 176)) {
            return Err(CoreError::InvalidData(
                "invalid affine K block width".into(),
            ));
        }
        let &[k, n] = shape.dims() else {
            return Err(CoreError::InvalidShape(
                "expected an affine K matrix".into(),
            ));
        };
        if k == 0 || n == 0 || !k.is_multiple_of(256) || !n.is_multiple_of(16) {
            return Err(CoreError::InvalidShape(
                "affine K panel needs 256 inputs and 16 outputs per tile".into(),
            ));
        }
        shape.validate()?;
        let mut panels = Vec::new();
        panels
            .try_reserve_exact(shape.num_elements()? / (256 * 16))
            .map_err(|_| CoreError::InvalidData("unable to allocate affine K panels".into()))?;
        for start in (0..n).step_by(16) {
            for index in 0..k / 256 {
                let b: [_; 16] = std::array::from_fn(|lane| block(start + lane, index));
                let scale = b.map(|v| u16::from_le_bytes([v[0], v[1]]));
                let min = b.map(|v| u16::from_le_bytes([v[2], v[3]]));
                if scale.iter().chain(&min).any(|s| s & 0x7c00 == 0x7c00) {
                    return Err(CoreError::InvalidData("non-finite affine K scale".into()));
                }
                let mut params = [[0; 16]; 16];
                for (lane, v) in b.iter().enumerate() {
                    let s = &v[4..16];
                    for j in 0..4 {
                        params[j][lane] = s[j] & 63;
                        params[j + 4][lane] = (s[j + 8] & 15) | ((s[j] >> 6) << 4);
                        params[j + 8][lane] = s[j + 4] & 63;
                        params[j + 12][lane] = (s[j + 8] >> 4) | ((s[j + 4] >> 6) << 4);
                    }
                }
                panels.push(AffineKPanel {
                    scale,
                    min,
                    params,
                    low: std::array::from_fn(|j| b.map(|v| v[16 + H + j])),
                    high: std::array::from_fn(|j| b.map(|v| v[16 + j])),
                });
            }
        }
        Ok(Self {
            shape: shape.clone(),
            panels,
        })
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }
    pub fn panels(&self) -> &[AffineKPanel<H>] {
        &self.panels
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn affine_panels_validate_shape_scales_and_extreme_codes() {
        let shape = vec![256, 16].into();
        assert!(Q4KOutputPanels::from_ggml_blocks(&shape, |_, _| &[0; 176]).is_err());
        assert!(Q5KOutputPanels::from_ggml_blocks(&shape, |_, _| &[0; 144]).is_err());
        assert!(Q4KOutputPanels::from_ggml_blocks(&shape, |_, _| &[255; 144]).is_err());
        let mut low = [0; 144];
        low[16] = 1;
        low[143] = 255;
        let four = Q4KOutputPanels::from_ggml_blocks(&shape, |_, _| &low).unwrap();
        assert_eq!(four.panels()[0].low[0], [1; 16]);
        assert_eq!(four.panels()[0].low[127], [255; 16]);
        for shape in [
            vec![0, 16],
            vec![256, 0],
            vec![255, 16],
            vec![256, 17],
            vec![256],
        ] {
            assert!(
                Q5KOutputPanels::from_ggml_blocks::<176>(&shape.into(), |_, _| panic!(
                    "invalid shape read"
                ))
                .is_err()
            );
        }
        for i in [1, 3] {
            let mut invalid = [0; 176];
            invalid[i] = 0xfc;
            assert!(
                Q5KOutputPanels::from_ggml_blocks(&vec![256, 16].into(), |_, _| &invalid).is_err()
            );
        }
        let mut raw = [255; 176];
        raw[..4].copy_from_slice(&[1, 0, 0, 128]);
        let panels = Q5KOutputPanels::from_ggml_blocks(&vec![256, 16].into(), |_, _| &raw).unwrap();
        let [p] = panels.panels() else {
            panic!("expected one panel")
        };
        assert_eq!(p.scale, [1; 16]);
        assert_eq!(p.min, [0x8000; 16]);
        assert_eq!(p.params, [[63; 16]; 16]);
        assert_eq!(p.high, [[255; 16]; 32]);
        assert_eq!(p.low, [[255; 16]; 128]);
    }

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
