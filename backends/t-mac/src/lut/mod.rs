//! A native LUT4 profile following the T-MAC bit-plane/lookup method. It does
//! not invoke the upstream TVM compiler or claim its tuning/performance results.
mod lookup;
use crate::{TmacBackend, TmacKernel};
pub use lookup::LutIsa;
use lookup::Selector;
use quantinfer_backend_cpu::CpuScalar;
use quantinfer_core::{QuantizedTensor4, Tensor};
pub use quantinfer_kernel::Lut4Weights;
use quantinfer_kernel::{KernelBackend, KernelError, Result};
use quantinfer_runtime::{CpuScalarProvider, KernelCapability, RuntimeProvider};

pub struct NativeLut4Kernel {
    selector: Selector,
    cpu: CpuScalar,
}
impl std::fmt::Debug for NativeLut4Kernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeLut4Kernel")
            .field("isa", &self.isa())
            .field("prepared_width", &self.prepared_width())
            .finish()
    }
}
impl Default for NativeLut4Kernel {
    fn default() -> Self {
        Self::new()
    }
}
impl NativeLut4Kernel {
    pub fn new() -> Self {
        Self {
            selector: Selector::detect(),
            cpu: CpuScalar::new(),
        }
    }
    pub fn scalar() -> Self {
        Self {
            selector: Selector::scalar(),
            cpu: CpuScalar::new(),
        }
    }
    /// Lookup ISA for individual columns, including the final tail.
    pub fn isa(&self) -> LutIsa {
        self.selector.isa
    }

    /// Maximum columns evaluated together for full prepared groups.
    /// AVX-512F uses sixteen, AVX2 uses eight and single-column paths use one.
    pub fn prepared_width(&self) -> usize {
        self.selector.width
    }

    pub fn matmul_prepared(&self, lhs: &Tensor, rhs: &Lut4Weights) -> Result<Tensor> {
        self.project::<true>(lhs, rhs)
    }

    fn project<const GROUPED: bool>(&self, lhs: &Tensor, rhs: &Lut4Weights) -> Result<Tensor> {
        let [m, k] = lhs.shape().dims() else {
            return Err(KernelError::InvalidInput(
                "LUT4 lhs must be a matrix".into(),
            ));
        };
        let [inner, n] = rhs.shape();
        if *m == 0 || *k != inner {
            return Err(KernelError::InvalidInput(
                "LUT4 matrix dimensions disagree".into(),
            ));
        }
        let values = lhs.as_f32()?;
        if values.iter().any(|value| !value.is_finite()) {
            return Err(KernelError::InvalidInput(
                "LUT4 activations must be finite".into(),
            ));
        }
        let count = m
            .checked_mul(n)
            .ok_or_else(|| KernelError::InvalidInput("LUT4 output size overflows".into()))?;
        let mut output = Vec::new();
        output
            .try_reserve_exact(count)
            .map_err(|_| KernelError::InvalidInput("cannot allocate LUT4 output".into()))?;
        output.resize(count, 0.0);
        let mut tables = Vec::new();
        tables
            .try_reserve_exact(k / 4)
            .map_err(|_| KernelError::InvalidInput("cannot allocate LUT4 tables".into()))?;
        tables.resize(k / 4, [0.0f32; 16]);
        for row in 0..*m {
            for (table, x) in tables
                .iter_mut()
                .zip(values[row * k..(row + 1) * k].as_chunks::<4>().0)
            {
                table[0] = 0.0;
                for pattern in 1usize..16 {
                    let bit = pattern.trailing_zeros() as usize;
                    table[pattern] = table[pattern & (pattern - 1)] + x[bit];
                }
                if table.iter().any(|value| !value.is_finite()) {
                    return Err(KernelError::InvalidInput(
                        "LUT4 activation table overflow".into(),
                    ));
                }
            }
            let out = &mut output[row * n..(row + 1) * n];
            let done = if GROUPED {
                self.selector.project_groups(&tables, rhs, out)
            } else {
                0
            };
            for (column, dst) in out.iter_mut().enumerate().skip(done) {
                let (planes, scales, width) = rhs.column(column);
                let mut sum = 0.0;
                for block in 0..k / 32 {
                    let mut unscaled = 0.0;
                    for group in 0..8 {
                        let index = block * 8 + group;
                        unscaled += self.selector.dot(&tables[index], planes[index * width]);
                    }
                    sum += unscaled * scales[block * width];
                }
                *dst = sum;
            }
            if out.iter().any(|x| !x.is_finite()) {
                return Err(KernelError::InvalidInput("LUT4 matmul overflow".into()));
            }
        }
        Ok(Tensor::from_f32(vec![*m, n], output)?)
    }
}

impl TmacKernel for NativeLut4Kernel {
    fn native_lut4(&self) -> Option<&NativeLut4Kernel> {
        Some(self)
    }
    fn matmul_q4_0(&self, lhs: &Tensor, rhs: &QuantizedTensor4) -> Result<Tensor> {
        self.cpu.matmul_q4_0(lhs, rhs)
    }
    fn matmul_q4_0_output_rows(
        &self,
        lhs: &Tensor,
        rhs: &QuantizedTensor4,
    ) -> Option<Result<Tensor>> {
        Some(
            Lut4Weights::from_output_rows(rhs)
                .and_then(|packed| self.matmul_prepared(lhs, &packed)),
        )
    }
    fn capabilities(&self) -> Vec<KernelCapability> {
        CpuScalarProvider::default().capabilities().to_vec()
    }
}

impl TmacBackend<NativeLut4Kernel> {
    pub fn open() -> Result<Self> {
        // Keep the native LUT selector independent of the CPU implementation
        // for attention, norm and the vocabulary head. The detected config
        // respects the CPU SIMD build feature and defaults to one thread.
        let mut backend = Self::new(NativeLut4Kernel::new());
        backend.fallback = CpuScalar::with_config(Default::default());
        Ok(backend)
    }
    pub fn implementation(&self) -> LutIsa {
        self.kernel.isa()
    }
}

#[cfg(test)]
mod tests;
