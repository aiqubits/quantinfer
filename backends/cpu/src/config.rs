//! CPU ISA, runtime configuration, and shared tensor validation.

use quantinfer_core::{DType, Tensor};
use quantinfer_kernel::{KernelError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuIsa {
    Scalar,
    Avx2,
    Avx512,
    Neon,
}

impl CpuIsa {
    /// The ISA that can actually execute in this binary on this host.
    pub fn effective(self) -> Self {
        #[cfg(feature = "simd")]
        if self.scaled_add().is_some() {
            return self;
        }
        Self::Scalar
    }

    pub fn detect() -> Self {
        #[cfg(feature = "simd")]
        for isa in [Self::Avx512, Self::Avx2, Self::Neon] {
            if isa.scaled_add().is_some() {
                return isa;
            }
        }
        Self::Scalar
    }

    #[cfg(feature = "simd")]
    pub(crate) fn scaled_add(self) -> Option<quantinfer_backend_cpu_simd::ScaledAdd> {
        use quantinfer_backend_cpu_simd::{ScaledAdd, SimdIsa};

        let isa = match self {
            Self::Scalar => return None,
            Self::Avx2 => SimdIsa::Avx2,
            Self::Avx512 => SimdIsa::Avx512,
            Self::Neon => SimdIsa::Neon,
        };
        ScaledAdd::for_isa(isa)
    }

    #[cfg(feature = "simd")]
    pub(crate) fn attention_dot_rows(
        self,
    ) -> Option<quantinfer_backend_cpu_simd::AttentionDotRows> {
        use quantinfer_backend_cpu_simd::{AttentionDotRows, SimdIsa};
        AttentionDotRows::for_isa(match self {
            Self::Avx2 => SimdIsa::Avx2,
            Self::Avx512 => SimdIsa::Avx512,
            _ => return None,
        })
    }

    #[cfg(feature = "simd")]
    pub(crate) fn quantized_add(self) -> Option<quantinfer_backend_cpu_simd::QuantizedAdd> {
        use quantinfer_backend_cpu_simd::{QuantizedAdd, SimdIsa};
        QuantizedAdd::for_isa(match self {
            Self::Scalar => return None,
            Self::Avx2 => SimdIsa::Avx2,
            Self::Avx512 => SimdIsa::Avx512,
            Self::Neon => SimdIsa::Neon,
        })
    }

    #[cfg(feature = "simd")]
    pub(crate) fn quantized_dot(self) -> Option<quantinfer_backend_cpu_simd::QuantizedDot> {
        use quantinfer_backend_cpu_simd::{QuantizedDot, SimdIsa};

        let isa = match self {
            Self::Scalar => return None,
            Self::Avx2 => SimdIsa::Avx2,
            Self::Avx512 => SimdIsa::Avx512,
            Self::Neon => SimdIsa::Neon,
        };
        QuantizedDot::for_isa(isa)
    }

    #[cfg(feature = "simd")]
    pub(crate) fn decoded_k_dot(self) -> Option<quantinfer_backend_cpu_simd::DecodedKDot> {
        use quantinfer_backend_cpu_simd::{DecodedKDot, SimdIsa};
        DecodedKDot::for_isa(match self {
            Self::Avx2 => SimdIsa::Avx2,
            Self::Avx512 => SimdIsa::Avx512,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuRuntimeConfig {
    pub isa: CpuIsa,
    pub threads: usize,
    pub workspace_reuse: bool,
}

impl Default for CpuRuntimeConfig {
    fn default() -> Self {
        Self {
            isa: CpuIsa::detect(),
            threads: 1,
            workspace_reuse: true,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CpuScalar {
    pub(crate) config: CpuRuntimeConfig,
}

/// Dispatch information for a concrete in-memory weight dtype and layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuKernelInfo {
    pub isa: CpuIsa,
    pub name: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuAttentionKernelInfo {
    pub qk: CpuKernelInfo,
    pub av: CpuKernelInfo,
}

impl Default for CpuScalar {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuScalar {
    pub const fn new() -> Self {
        Self {
            config: CpuRuntimeConfig {
                isa: CpuIsa::Scalar,
                threads: 1,
                workspace_reuse: true,
            },
        }
    }

    pub const fn with_config(config: CpuRuntimeConfig) -> Self {
        Self { config }
    }

    pub const fn config(&self) -> CpuRuntimeConfig {
        self.config
    }

    pub const fn with_threads(mut self, threads: usize) -> Self {
        self.config.threads = threads;
        self
    }

    /// Actual attention implementations; independent of the matmul dispatch.
    pub fn attention_kernel_info(&self) -> CpuAttentionKernelInfo {
        #[cfg(feature = "simd")]
        if self.config.isa.attention_dot_rows().is_some() && self.config.isa.scaled_add().is_some()
        {
            return CpuAttentionKernelInfo {
                qk: CpuKernelInfo {
                    isa: self.config.isa,
                    name: if self.config.isa == CpuIsa::Avx512 {
                        "causal_qk_rows16"
                    } else {
                        "causal_qk_rows8"
                    },
                },
                av: CpuKernelInfo {
                    isa: self.config.isa,
                    name: "causal_av_scaled_add",
                },
            };
        }
        CpuAttentionKernelInfo {
            qk: CpuKernelInfo {
                isa: CpuIsa::Scalar,
                name: "causal_qk_scalar",
            },
            av: CpuKernelInfo {
                isa: CpuIsa::Scalar,
                name: "causal_av_scalar",
            },
        }
    }

    pub fn kernel_info(&self, dtype: DType, output_rows: bool) -> CpuKernelInfo {
        if output_rows && matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return CpuKernelInfo {
                isa: CpuIsa::Scalar,
                name: "f32_output_dot",
            };
        }
        #[cfg(feature = "simd")]
        {
            let isa = self.config.isa.effective();
            if isa != CpuIsa::Scalar {
                let name = match (dtype, output_rows) {
                    (DType::F32 | DType::F16 | DType::BF16, _) => Some("f32_scaled_add"),
                    (DType::Q8_0, true) => Some("q8_0_output_dot"),
                    (DType::Q4_0, true) => Some("q4_0_output_dot"),
                    (DType::Q4_K | DType::Q5_K | DType::Q6_K, true)
                        if isa.decoded_k_dot().is_some() =>
                    {
                        Some("decoded_k_output_dot")
                    }
                    (DType::Q8_0, false) if isa.quantized_add().is_some() => {
                        Some("q8_0_native_add")
                    }
                    (DType::Q4_0, false) if isa.quantized_add().is_some() => {
                        Some("q4_0_native_add")
                    }
                    (_, false) => Some("decode_scaled_add"),
                    _ => None,
                };
                if let Some(name) = name {
                    return CpuKernelInfo { isa, name };
                }
            }
        }
        let _ = (dtype, output_rows);
        CpuKernelInfo {
            isa: CpuIsa::Scalar,
            name: if output_rows {
                "scalar_output_dot"
            } else {
                "scalar_native_add"
            },
        }
    }

    pub(crate) fn f32_values<'a>(&self, tensor: &'a Tensor, name: &str) -> Result<&'a [f32]> {
        tensor
            .as_f32()
            .map_err(|error| KernelError::InvalidInput(format!("{name} must be F32: {error}")))
    }

    pub(crate) fn expect_matrix(&self, tensor: &Tensor, name: &str) -> Result<(usize, usize)> {
        let dims = tensor.shape().dims();
        if dims.len() != 2 {
            return Err(KernelError::InvalidInput(format!(
                "{name} must be rank 2, got rank {}",
                dims.len()
            )));
        }
        Ok((dims[0], dims[1]))
    }

    pub(crate) fn expect_last_dim(&self, tensor: &Tensor, name: &str) -> Result<usize> {
        tensor.shape().last_dim().ok_or_else(|| {
            KernelError::InvalidInput(format!("{name} must have at least one dimension"))
        })
    }
}
