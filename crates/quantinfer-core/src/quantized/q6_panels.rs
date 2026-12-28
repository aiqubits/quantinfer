//! Lossless Q6_K layout for ordered products over sixteen output channels.
use super::{Q6KBlock, QuantizedTensorQ6K};
use crate::{CoreError, Result, Shape};

#[derive(Clone, Debug)]
#[repr(C)]
pub struct Q6KPanel {
    pub scale: [f32; 16],
    pub scales: [[i8; 16]; 16],
    /// Each lane packs four consecutive six-bit codes into three bytes.
    /// The top two bits of each byte hold successive pairs from code four.
    pub codes: [[[u8; 16]; 3]; 64],
}
const _: () = assert!(size_of::<Q6KPanel>() == 16 * size_of::<Q6KBlock>());

#[derive(Clone, Debug)]
pub struct Q6KOutputPanels {
    shape: Shape,
    panels: Vec<Q6KPanel>,
}

impl Q6KOutputPanels {
    /// Fetch one block at a time in logical (output, K block) order so the
    /// source need not materialize a second copy of the entire projection.
    pub fn from_output_blocks(
        shape: &Shape,
        block: impl Fn(usize, usize) -> Q6KBlock,
    ) -> Result<Self> {
        let &[k, n] = shape.dims() else {
            return Err(CoreError::InvalidShape("expected a Q6_K matrix".into()));
        };
        if k == 0 || n == 0 || !k.is_multiple_of(256) || !n.is_multiple_of(16) {
            return Err(CoreError::InvalidShape(
                "Q6_K panel needs 256 inputs and 16 outputs per tile".into(),
            ));
        }
        shape.validate()?;
        let mut panels = Vec::new();
        panels
            .try_reserve_exact(shape.num_elements()? / (256 * 16))
            .map_err(|_| CoreError::InvalidData("unable to allocate Q6_K panels".into()))?;
        for start in (0..n).step_by(16) {
            for index in 0..k / 256 {
                let mut panel = Q6KPanel {
                    scale: [0.; 16],
                    scales: [[0; 16]; 16],
                    codes: [[[0; 16]; 3]; 64],
                };
                for lane in 0..16 {
                    let b = block(start + lane, index);
                    if !b.scale.is_finite() {
                        return Err(CoreError::InvalidData("non-finite Q6_K scale".into()));
                    }
                    panel.scale[lane] = b.scale;
                    for (v, s) in panel.scales.iter_mut().zip(b.scales) {
                        v[lane] = s;
                    }
                    for (idx, parts) in panel.codes.iter_mut().enumerate() {
                        let [a, b, c, d] = std::array::from_fn(|j| {
                            let pos = idx * 4 + j;
                            let low =
                                b.low_bits[pos / 128 * 64 + pos % 64] >> ((pos % 128 / 64) * 4);
                            let high =
                                b.high_bits[pos / 128 * 32 + pos % 32] >> ((pos % 128 / 32) * 2);
                            (low & 15) | ((high & 3) << 4)
                        });
                        parts[0][lane] = a | (d << 6);
                        parts[1][lane] = b | ((d & 12) << 4);
                        parts[2][lane] = c | ((d & 48) << 2);
                    }
                }
                panels.push(panel);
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
    pub fn panels(&self) -> &[Q6KPanel] {
        &self.panels
    }

    /// Restore the original blocks if the caller changes CPU backends.
    pub fn to_output_rows(&self) -> Result<QuantizedTensorQ6K> {
        let mut rows = Vec::new();
        rows.try_reserve_exact(self.shape.num_elements()? / 256)
            .map_err(|_| CoreError::InvalidData("unable to allocate Q6_K rows".into()))?;
        for stripe in self.panels.chunks_exact(self.shape.dims()[0] / 256) {
            for lane in 0..16 {
                for p in stripe {
                    let mut b = Q6KBlock {
                        scale: p.scale[lane],
                        scales: p.scales.map(|s| s[lane]),
                        low_bits: [0; 128],
                        high_bits: [0; 64],
                    };
                    for (idx, parts) in p.codes.iter().enumerate() {
                        let [w, x, y] = parts.map(|v| v[lane]);
                        let z = (w >> 6) | ((x >> 4) & 12) | ((y >> 2) & 48);
                        for (j, code) in [w, x, y, z].into_iter().enumerate() {
                            let pos = idx * 4 + j;
                            b.low_bits[pos / 128 * 64 + pos % 64] |=
                                (code & 15) << ((pos % 128 / 64) * 4);
                            b.high_bits[pos / 128 * 32 + pos % 32] |=
                                ((code >> 4) & 3) << ((pos % 128 / 32) * 2);
                        }
                    }
                    rows.push(b);
                }
            }
        }
        QuantizedTensorQ6K::from_blocks(self.shape.clone(), rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q6_panels_round_trip_signed_scales_and_all_code_bits() {
        let block = |row: usize, i: usize| Q6KBlock {
            scale: (row as f32 - 9.) * 0.031 + i as f32,
            scales: std::array::from_fn(|j| (j * 91 + row * 13 + i) as i8),
            low_bits: std::array::from_fn(|j| (j * 197 + row * 13 + i) as u8),
            high_bits: std::array::from_fn(|j| (j * 17 + row * 137 + i) as u8),
        };
        for dims in [
            vec![256],
            vec![0, 16],
            vec![256, 0],
            vec![255, 16],
            vec![256, 17],
            vec![usize::MAX - 255, 32],
        ] {
            assert!(
                Q6KOutputPanels::from_output_blocks(&dims.into(), |_, _| unreachable!()).is_err()
            );
        }
        let shape = vec![512, 32].into();
        assert!(
            Q6KOutputPanels::from_output_blocks(&shape, |_, _| Q6KBlock {
                scale: f32::NAN,
                ..block(0, 0)
            })
            .is_err()
        );
        let panels = Q6KOutputPanels::from_output_blocks(&shape, block).unwrap();
        assert_eq!(panels.panels().len(), 4);
        let rows = panels.to_output_rows().unwrap();
        for (i, b) in rows.blocks().iter().enumerate() {
            assert_eq!(b, &block(i / 2, i % 2));
        }
    }
}
