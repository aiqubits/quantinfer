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

/// Successful native LUT4 projections on the calling thread. Count output
/// elements, including tails, in the implementation that actually ran.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Lut4Counts {
    /// Native-axis Q4_0 CPU projections, excluded from all LUT counters.
    pub native_q4_cpu: u64,
    pub projections: u64,
    pub rows: u64,
    pub avx512x16: u64,
    pub avx2x8: u64,
    pub avx2x1: u64,
    pub neon: u64,
    pub scalar: u64,
}

thread_local! {
    static COUNTS: std::cell::Cell<Lut4Counts> = std::cell::Cell::default();
}

impl Lut4Counts {
    pub fn current() -> Self {
        COUNTS.get()
    }

    pub fn since(self, start: Self) -> Self {
        Self {
            native_q4_cpu: self.native_q4_cpu.wrapping_sub(start.native_q4_cpu),
            projections: self.projections.wrapping_sub(start.projections),
            rows: self.rows.wrapping_sub(start.rows),
            avx512x16: self.avx512x16.wrapping_sub(start.avx512x16),
            avx2x8: self.avx2x8.wrapping_sub(start.avx2x8),
            avx2x1: self.avx2x1.wrapping_sub(start.avx2x1),
            neon: self.neon.wrapping_sub(start.neon),
            scalar: self.scalar.wrapping_sub(start.scalar),
        }
    }

    pub(super) fn record_native_fallback() {
        let mut c = COUNTS.get();
        c.native_q4_cpu = c.native_q4_cpu.wrapping_add(1);
        COUNTS.set(c);
    }

    fn record(isa: LutIsa, rows: usize, elements: usize, grouped: usize, wide: usize) {
        let mut counts = Self::current();
        counts.projections = counts.projections.wrapping_add(1);
        counts.rows = counts.rows.wrapping_add(rows as u64);
        counts.avx512x16 = counts.avx512x16.wrapping_add(wide as u64);
        counts.avx2x8 = counts.avx2x8.wrapping_add((grouped - wide) as u64);
        let single = match isa {
            LutIsa::Avx2 => &mut counts.avx2x1,
            LutIsa::Neon => &mut counts.neon,
            LutIsa::Scalar => &mut counts.scalar,
        };
        *single = single.wrapping_add((elements - grouped) as u64);
        COUNTS.set(counts);
    }
}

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
        let (mut grouped, mut wide) = (0, 0);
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
            let (done, paired) = if GROUPED {
                self.selector.project_groups(&tables, rhs, out)
            } else {
                (0, 0)
            };
            grouped += done;
            wide += paired;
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
        let result = Tensor::from_f32(vec![*m, n], output)?;
        Lut4Counts::record(self.isa(), *m, count, grouped, wide);
        Ok(result)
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
