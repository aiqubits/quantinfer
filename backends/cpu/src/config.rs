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
    pub(crate) fn packed_q4_rows(self) -> Option<quantinfer_backend_cpu_simd::PackedQ4Rows> {
        use quantinfer_backend_cpu_simd::{PackedQ4Rows, SimdIsa};
        PackedQ4Rows::for_isa(match self {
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

#[cfg(feature = "simd")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FloatPrefill {
    Strict,
    Fused,
    Bf16,
}

#[derive(Debug, Clone, Copy)]
pub struct CpuScalar {
    pub(crate) config: CpuRuntimeConfig,
    pub(crate) forward_threads: Option<std::num::NonZeroUsize>,
    #[cfg(feature = "simd")]
    pub(crate) online: bool,
    #[cfg(feature = "simd")]
    pub(crate) float_prefill: FloatPrefill,
    #[cfg(feature = "simd")]
    pub(crate) q8_dot: Option<quantinfer_backend_cpu_simd::Q4Q8Dot>,
    #[cfg(feature = "simd")]
    pub(crate) integer_dot: Option<quantinfer_backend_cpu_simd::IntegerDot>,
}

/// Dispatch information for a concrete in-memory weight dtype and layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuKernelInfo {
    pub isa: CpuIsa,
    pub name: &'static str,
}

impl Default for CpuScalar {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuScalar {
    pub const fn new() -> Self {
        Self::with_config(CpuRuntimeConfig {
            isa: CpuIsa::Scalar,
            threads: 1,
            workspace_reuse: true,
        })
    }

    pub const fn with_config(config: CpuRuntimeConfig) -> Self {
        Self {
            config,
            forward_threads: None,
            #[cfg(feature = "simd")]
            online: false,
            #[cfg(feature = "simd")]
            float_prefill: FloatPrefill::Strict,
            #[cfg(feature = "simd")]
            q8_dot: None,
            #[cfg(feature = "simd")]
            integer_dot: None,
        }
    }

    /// Opt into fused multiply-add for tiled multi-row float projections.
    /// Accumulation remains F32 in K order, with a single rounding per step.
    pub fn with_fused_prefill(self) -> Result<Self> {
        #[cfg(feature = "simd")]
        if self
            .float_isa()
            .and_then(quantinfer_backend_cpu_simd::FloatTile::full_fma)
            .is_some()
        {
            return Ok(Self {
                float_prefill: FloatPrefill::Fused,
                ..self
            });
        }
        Err(KernelError::Unsupported(
            "fused prefill requires cpu-simd with AVX-512F or AVX2 and FMA".into(),
        ))
    }

    /// Select native BF16 dot products for compact BF16 matrices with at
    /// least eight input rows. The activation conversion changes logits.
    /// Strict ordered products are retained for other dtypes and decode.
    pub fn with_bf16_prefill(self) -> Result<Self> {
        #[cfg(feature = "simd")]
        if self
            .float_isa()
            .and_then(quantinfer_backend_cpu_simd::FloatTile::native_bf16)
            .is_some()
        {
            return Ok(Self {
                float_prefill: FloatPrefill::Bf16,
                ..self
            });
        }
        Err(KernelError::Unsupported(
            "BF16 prefill requires cpu-simd with AVX-512F, BW and BF16".into(),
        ))
    }

    /// Opt into FMA and blockwise softmax for complete eight-row tiles
    /// of dense F32 16/8/128 GQA. Changes rounding. Decode is unchanged.
    pub fn with_online_attention(self) -> Result<Self> {
        #[cfg(feature = "simd")]
        if match self.config.isa.effective() {
            CpuIsa::Avx512 => true,
            #[cfg(target_arch = "x86_64")]
            CpuIsa::Avx2 => std::arch::is_x86_feature_detected!("fma"),
            _ => false,
        } {
            return Ok(Self {
                online: true,
                ..self
            });
        }
        Err(KernelError::Unsupported(
            "online attention requires cpu-simd with AVX-512F or AVX2 and FMA".into(),
        ))
    }

    /// Opt into lossy per-block activation quantization for packed GGML Q4_0
    /// output rows only. The native QIF axis and other formats remain strict.
    pub fn with_q8_activations(self) -> Result<Self> {
        #[cfg(feature = "simd")]
        {
            use quantinfer_backend_cpu_simd::{SimdIsa, VnniDot};
            let isa = match self.config.isa.effective() {
                CpuIsa::Avx2 => Some(SimdIsa::Avx2),
                CpuIsa::Avx512 => Some(SimdIsa::Avx512),
                _ => None,
            };
            if let Some(dot) = isa.and_then(VnniDot::for_isa) {
                return Ok(Self {
                    q8_dot: Some(dot.into()),
                    ..self
                });
            }
        }
        Err(KernelError::Unsupported(
            "Q8 activations require x86 VNNI and the cpu-simd feature".into(),
        ))
    }

    /// Opt into the same per-block Q4_0 activation rounding using AVX2
    /// pairwise products. Never selects VNNI or AMX for these projections.
    pub fn with_avx2_q8_activations(self) -> Result<Self> {
        #[cfg(feature = "simd")]
        if self.float_isa().is_some() {
            if let Some(dot) = quantinfer_backend_cpu_simd::Q4Q8Dot::avx2() {
                return Ok(Self {
                    q8_dot: Some(dot),
                    ..self
                });
            }
        }
        Err(KernelError::Unsupported(
            "AVX2 Q8 activations require AVX2 and cpu-simd".into(),
        ))
    }

    /// Experimental Q8_0 and K-quant output rows only. This introduces
    /// activation rounding and must be enabled separately from Q4 VNNI.
    pub fn with_integer_activations(self) -> Result<Self> {
        #[cfg(feature = "simd")]
        if let Some(dot) = self
            .float_isa()
            .and_then(quantinfer_backend_cpu_simd::IntegerDot::for_isa)
        {
            return Ok(Self {
                integer_dot: Some(dot),
                ..self
            });
        }
        Err(KernelError::Unsupported(
            "integer activations require AVX2 and cpu-simd".into(),
        ))
    }

    pub const fn config(&self) -> CpuRuntimeConfig {
        self.config
    }

    pub const fn with_threads(mut self, threads: usize) -> Self {
        self.forward_threads = None;
        self.config.threads = threads;
        self
    }

    #[cfg(feature = "simd")]
    pub(crate) fn float_isa(&self) -> Option<quantinfer_backend_cpu_simd::SimdIsa> {
        use quantinfer_backend_cpu_simd::SimdIsa;
        match self.config.isa.effective() {
            CpuIsa::Avx2 => Some(SimdIsa::Avx2),
            CpuIsa::Avx512 => Some(SimdIsa::Avx512),
            _ => None,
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
                    (DType::Q8_0, true) if self.integer_dot.is_some() => {
                        return CpuKernelInfo {
                            isa: CpuIsa::Avx2,
                            name: "q8_0_q8_0_avx2",
                        }
                    }
                    (DType::Q4_K | DType::Q5_K | DType::Q6_K, true)
                        if self.integer_dot.is_some_and(|dot| {
                            dot.k_isa() == quantinfer_backend_cpu_simd::SimdIsa::Avx512
                        }) =>
                    {
                        return CpuKernelInfo {
                            isa: CpuIsa::Avx512,
                            name: "k_q8_k_avx512_vnni",
                        }
                    }
                    (DType::Q4_K | DType::Q5_K | DType::Q6_K, true)
                        if self.integer_dot.is_some() =>
                    {
                        return CpuKernelInfo {
                            isa: CpuIsa::Avx2,
                            name: "k_q8_k_avx2",
                        }
                    }
                    (DType::Q8_0, true) => Some("q8_0_output_dot"),
                    (DType::Q4_0, true) if self.q8_dot.is_some_and(|dot| !dot.uses_vnni()) => {
                        return CpuKernelInfo {
                            isa: CpuIsa::Avx2,
                            name: "q4_0_q8_avx2",
                        };
                    }
                    (DType::Q4_0, true) if self.q8_dot.is_some() => Some("q4_0_q8_vnni"),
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
