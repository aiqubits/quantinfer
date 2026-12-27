use crate::{KernelError, Result};
use quantinfer_core::QuantizedTensor4;

/// Immutable packed snapshot. Mutating the source Core tensor later does not
/// change this prepared object; applications may share it across requests.
#[derive(Debug, Clone)]
pub struct Lut4Weights {
    shape: quantinfer_core::Shape,
    planes: Vec<u16>,
    scales: Vec<f32>,
}

impl Lut4Weights {
    pub fn from_output_rows(rhs: &QuantizedTensor4) -> Result<Self> {
        let [k, n] = rhs.shape().dims() else {
            return Err(KernelError::InvalidInput(
                "LUT4 RHS must be a matrix".into(),
            ));
        };
        if *k == 0 || *n == 0 || !k.is_multiple_of(32) {
            return Err(KernelError::InvalidInput(
                "LUT4 requires nonempty output rows and K divisible by 32".into(),
            ));
        }
        let count = rhs
            .blocks()
            .len()
            .checked_mul(8)
            .ok_or_else(|| KernelError::InvalidInput("LUT4 packed length overflows".into()))?;
        let mut planes = Vec::new();
        let mut scales = Vec::new();
        planes
            .try_reserve_exact(count)
            .map_err(|_| KernelError::InvalidInput("cannot allocate LUT4 bit planes".into()))?;
        scales
            .try_reserve_exact(rhs.blocks().len())
            .map_err(|_| KernelError::InvalidInput("cannot allocate LUT4 scales".into()))?;

        planes.resize(count, 0);
        scales.resize(rhs.blocks().len(), 0.);
        let blocks = k / 32;
        // Adjacent output columns share the same activation tables. Keep
        // incomplete groups in the original single-column layout.
        for (column, weights) in rhs.blocks().chunks_exact(blocks).enumerate() {
            let (base, lane, width) = layout(column, *n);
            for (b, block) in weights.iter().enumerate() {
                if !block.scale.is_finite() || block.values.iter().any(|&code| code > 15) {
                    return Err(KernelError::InvalidInput(
                        "LUT4 requires finite scales and valid four-bit codes".into(),
                    ));
                }
                let offset = base * blocks + b * width;
                scales[offset + lane] = block.scale;
                for (g, group) in block.values.as_chunks::<4>().0.iter().enumerate() {
                    planes[8 * offset + width * g + lane] = transpose(*group);
                }
            }
        }
        Ok(Self {
            shape: rhs.shape().clone(),
            planes,
            scales,
        })
    }

    pub fn shape(&self) -> [usize; 2] {
        [self.shape.dims()[0], self.shape.dims()[1]]
    }
    pub fn logical_shape(&self) -> &quantinfer_core::Shape {
        &self.shape
    }

    /// Full groups interleave eight consecutive columns. Any remaining
    /// columns follow individually, in increasing output order.
    pub fn planes(&self) -> &[u16] {
        &self.planes
    }
    pub fn scales(&self) -> &[f32] {
        &self.scales
    }

    /// Start at one column and step by the same stride in both slices.
    pub fn column(&self, column: usize) -> (&[u16], &[f32], usize) {
        let [k, n] = self.shape();
        assert!(column < n);
        let (base, lane, stride) = layout(column, n);
        let offset = base * (k / 32);
        (
            &self.planes[8 * offset + lane..],
            &self.scales[offset + lane..],
            stride,
        )
    }

    /// Reconstruct the original GGML output rows for an alternate backend.
    pub fn output_rows(&self) -> Result<QuantizedTensor4> {
        let [k, n] = self.shape();
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(self.scales.len())
            .map_err(|_| KernelError::InvalidInput("cannot restore LUT4 output rows".into()))?;
        for col in 0..n {
            let (planes, scales, stride) = self.column(col);
            for b in 0..k / 32 {
                let mut values = [0; 32];
                for (g, group) in values.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let word = swap_axes(planes[(b * 8 + g) * stride]) ^ 0x8888;
                    *group = std::array::from_fn(|j| ((word >> (j * 4)) & 15) as u8);
                }
                blocks.push(quantinfer_core::Q4_0Block {
                    scale: scales[b * stride],
                    values,
                });
            }
        }
        Ok(QuantizedTensor4::from_blocks(self.shape.clone(), blocks)?)
    }

    /// Bit-plane/scale payload only; excludes allocator and struct overhead.
    pub fn packed_bytes(&self) -> usize {
        self.planes.len() * size_of::<u16>() + self.scales.len() * size_of::<f32>()
    }
}

fn layout(column: usize, n: usize) -> (usize, usize, usize) {
    if column < n / 8 * 8 {
        (column / 8 * 8, column % 8, 8)
    } else {
        (column, 0, 1)
    }
}

// Convert offset binary to signed 4-bit codes, then transpose the 4 x 4
// bit matrix. Exchange the low index bits and then the high index bits.
fn transpose(codes: [u8; 4]) -> u16 {
    let [a, b, c, d] = codes.map(u16::from);
    swap_axes((a | (b << 4) | (c << 8) | (d << 12)) ^ 0x8888)
}

fn swap_axes(mut x: u16) -> u16 {
    let t = (x ^ (x >> 3)) & 0x0a0a;
    x ^= t ^ (t << 3);
    let t = (x ^ (x >> 6)) & 0x00cc;
    x ^ t ^ (t << 6)
}

#[test]
fn all_code_groups_preserve_the_original_signed_planes() {
    for word in 0..=u16::MAX {
        let codes = std::array::from_fn(|i| ((word >> (i * 4)) & 15) as u8);
        let mut reference = 0;
        for bit in 0..4 {
            for (lane, &code) in codes.iter().enumerate() {
                reference |= u16::from(((code ^ 8) >> bit) & 1) << (bit * 4 + lane);
            }
        }
        assert_eq!(transpose(codes), reference);
    }
}
