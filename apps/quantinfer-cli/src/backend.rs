#[cfg(any(
    test,
    feature = "tmac",
    all(feature = "wgpu", not(target_arch = "wasm32")),
    all(feature = "cuda", any(target_os = "linux", target_os = "windows")),
    all(feature = "metal", target_os = "macos"),
    all(feature = "ascend", target_os = "linux"),
    all(
        feature = "kleidiai",
        target_arch = "aarch64",
        target_os = "linux",
        target_endian = "little"
    )
))]
mod gpu_plan;

use quantinfer::cpu::{CpuModel, DenseModel};
use quantinfer::kernel::KernelBackend;
use quantinfer_format::{GgufReader, ModelManifest};
use quantinfer_runtime::{
    DecoderModel, InferenceProfile, KvCache, LoraAdapter, Result as RuntimeResult,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Cpu,
    #[cfg(feature = "tmac")]
    Tmac,
    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    Wgpu,
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    Cuda,
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Metal,
    #[cfg(all(feature = "ascend", target_os = "linux"))]
    Ascend,
    #[cfg(all(
        feature = "kleidiai",
        target_arch = "aarch64",
        target_os = "linux",
        target_endian = "little"
    ))]
    KleidiAi,
}

impl Backend {
    pub fn parse(name: Option<&str>) -> Result<Self, String> {
        match name.unwrap_or("cpu") {
            "cpu" => Ok(Self::Cpu),
            "wgpu" => {
                #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
                {
                    Ok(Self::Wgpu)
                }
                #[cfg(not(all(feature = "wgpu", not(target_arch = "wasm32"))))]
                {
                    Err(
                        "WGPU generation requires a native CLI built with --features wgpu"
                            .to_owned(),
                    )
                }
            }
            "cuda" => {
                #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
                {
                    Ok(Self::Cuda)
                }
                #[cfg(not(all(
                    feature = "cuda",
                    any(target_os = "linux", target_os = "windows")
                )))]
                {
                    Err("CUDA generation requires a Linux or Windows CLI built with --features cuda".to_owned())
                }
            }
            "metal" => {
                #[cfg(all(feature = "metal", target_os = "macos"))]
                {
                    Ok(Self::Metal)
                }
                #[cfg(not(all(feature = "metal", target_os = "macos")))]
                {
                    Err(
                        "Metal generation requires a macOS CLI built with --features metal"
                            .to_owned(),
                    )
                }
            }
            "ascend" => {
                #[cfg(all(feature = "ascend", target_os = "linux"))]
                {
                    Ok(Self::Ascend)
                }
                #[cfg(not(all(feature = "ascend", target_os = "linux")))]
                {
                    Err(
                        "Ascend generation requires a Linux CLI built with --features ascend"
                            .into(),
                    )
                }
            }
            "kleidiai" => {
                #[cfg(all(
                    feature = "kleidiai",
                    target_arch = "aarch64",
                    target_os = "linux",
                    target_endian = "little"
                ))]
                {
                    Ok(Self::KleidiAi)
                }
                #[cfg(not(all(
                    feature = "kleidiai",
                    target_arch = "aarch64",
                    target_os = "linux",
                    target_endian = "little"
                )))]
                {
                    Err(
                        "KleidiAI requires a Linux AArch64 CLI built with --features kleidiai"
                            .into(),
                    )
                }
            }
            "t-mac" => {
                #[cfg(feature = "tmac")]
                {
                    Ok(Self::Tmac)
                }
                #[cfg(not(feature = "tmac"))]
                {
                    Err("T-MAC LUT4 requires a CLI built with --features tmac".into())
                }
            }
            name => Err(format!(
                "unknown --backend {name}; use cpu, wgpu, cuda, metal, ascend, kleidiai, or t-mac"
            )),
        }
    }

    pub fn load(
        self,
        reader: &GgufReader,
        manifest: Option<&ModelManifest>,
        profile: Option<&InferenceProfile>,
        threads: Option<usize>,
    ) -> Result<Box<dyn Generator>, String> {
        match self {
            #[cfg(feature = "tmac")]
            Self::Tmac => load_accelerator(
                reader,
                manifest,
                quantinfer::tmac::TmacBackend::open,
                quantinfer::core::Device::Cpu,
            ),
            Self::Cpu => resolve_cpu(reader, manifest, profile, threads)
                .and_then(|backend| {
                    CpuModel::with_backend(backend, reader, manifest)
                        .map_err(|error| error.to_string())
                })
                .map(|model| Box::new(model) as Box<dyn Generator>)
                .map_err(|error| error.to_string()),
            #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
            Self::Wgpu => load_gpu(reader, manifest, || {
                quantinfer::wgpu::WgpuBackend::open(false)
            }),
            #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
            Self::Cuda => load_gpu(reader, manifest, || quantinfer::cuda::CudaBackend::open(0)),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal => load_gpu(reader, manifest, quantinfer::metal::MetalBackend::open),
            #[cfg(all(feature = "ascend", target_os = "linux"))]
            Self::Ascend => load_accelerator(
                reader,
                manifest,
                || quantinfer::ascend::AscendBackend::open(0),
                quantinfer::core::Device::Npu,
            ),
            #[cfg(all(
                feature = "kleidiai",
                target_arch = "aarch64",
                target_os = "linux",
                target_endian = "little"
            ))]
            Self::KleidiAi => load_accelerator(
                reader,
                manifest,
                quantinfer::kleidiai::KleidiAiBackend::open,
                quantinfer::core::Device::Cpu,
            ),
        }
    }
}

pub fn resolve_cpu(
    reader: &GgufReader,
    manifest: Option<&ModelManifest>,
    profile: Option<&InferenceProfile>,
    threads: Option<usize>,
) -> Result<quantinfer::cpu::CpuScalar, String> {
    let backend = if let Some(profile) = profile {
        let manifest = manifest
            .or(reader.embedded_manifest())
            .ok_or_else(|| "inference profiles require a model manifest".to_owned())?;
        quantinfer::cpu::resolve_profiled_backend(reader, manifest, profile)
    } else {
        quantinfer::cpu::resolve_backend(reader, manifest)
    }
    .map_err(|error| error.to_string())?;
    Ok(threads.map_or(backend, |threads| backend.with_threads(threads)))
}

pub fn cpu_execution_report(
    reader: &GgufReader,
    backend: quantinfer::cpu::CpuScalar,
    shared_head: bool,
) -> Result<serde_json::Value, String> {
    use quantinfer::core::DType;
    use quantinfer_format::GgmlType;
    let mut kernels = std::collections::BTreeMap::new();
    for tensor in reader
        .tensors()
        .iter()
        .filter(|t| t.shape.len() == 2 && t.name.starts_with("blk."))
    {
        let dtype = match tensor.dtype {
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => DType::F32,
            GgmlType::Q8_0 => DType::Q8_0,
            GgmlType::Q4_0 => DType::Q4_0,
            GgmlType::Q4_K => DType::Q4_K,
            GgmlType::Q5_K => DType::Q5_K,
            GgmlType::Q6_K => DType::Q6_K,
        };
        let output_rows = dtype != DType::F32
            && reader
                .matrix_uses_output_rows(&tensor.name)
                .map_err(|error| error.to_string())?;
        let kernel = backend.kernel_info(dtype, output_rows);
        kernels.insert(format!("{dtype:?}:{output_rows}"), serde_json::json!({
            "dtype":format!("{dtype:?}"),"layout":if output_rows {"output_rows"} else {"row_major"},
            "isa":format!("{:?}",kernel.isa),"kernel":kernel.name,
        }));
    }
    // Dense heads are F32; a verified tied head can retain output-row storage
    // shared with the embedding instead of a separate row-major allocation.
    let head = backend.kernel_info(DType::F32, shared_head);
    kernels.insert(
        format!("F32:{shared_head}"),
        serde_json::json!({
            "dtype":"F32","layout":if shared_head {"output_rows"} else {"row_major"},"isa":format!("{:?}",head.isa),"kernel":head.name,
        }),
    );
    let attention = backend.attention_kernel_info();
    Ok(
        serde_json::json!({"requested_isa":format!("{:?}",backend.config().isa),
        "effective_isa":format!("{:?}",backend.config().isa.effective()),
        "requested_threads":backend.config().threads,"effective_threads":backend.effective_threads(),
        "matmul_dispatch":kernels.into_values().collect::<Vec<_>>(),
        "attention_dispatch": {
            "qk":{"isa":format!("{:?}",attention.qk.isa),"kernel":attention.qk.name},
            "av":{"isa":format!("{:?}",attention.av.isa),"kernel":attention.av.name},
            "softmax":"scalar","threads":1
        } }),
    )
}

#[cfg(any(
    all(feature = "wgpu", not(target_arch = "wasm32")),
    all(feature = "cuda", any(target_os = "linux", target_os = "windows")),
    all(feature = "metal", target_os = "macos")
))]
fn load_gpu<B: KernelBackend + quantinfer_runtime::RuntimeProvider + 'static>(
    reader: &GgufReader,
    manifest: Option<&ModelManifest>,
    open: impl FnOnce() -> quantinfer::kernel::Result<B>,
) -> Result<Box<dyn Generator>, String> {
    load_accelerator(reader, manifest, open, quantinfer::core::Device::Gpu)
}

#[cfg(any(
    feature = "tmac",
    all(feature = "wgpu", not(target_arch = "wasm32")),
    all(feature = "cuda", any(target_os = "linux", target_os = "windows")),
    all(feature = "metal", target_os = "macos"),
    all(feature = "ascend", target_os = "linux"),
    all(
        feature = "kleidiai",
        target_arch = "aarch64",
        target_os = "linux",
        target_endian = "little"
    )
))]
fn load_accelerator<B: KernelBackend + quantinfer_runtime::RuntimeProvider + 'static>(
    reader: &GgufReader,
    manifest: Option<&ModelManifest>,
    open: impl FnOnce() -> quantinfer::kernel::Result<B>,
    device: quantinfer::core::Device,
) -> Result<Box<dyn Generator>, String> {
    let manifest = manifest.or(reader.embedded_manifest());
    if let Some(manifest) = manifest {
        quantinfer_runtime::validate_manifest_for_runtime(manifest)
            .map_err(|error| error.to_string())?;
        reader
            .validate_manifest(manifest)
            .map_err(|error| error.to_string())?;
    }
    let backend = open().map_err(|error| error.to_string())?;
    gpu_plan::validate_on_device(reader, manifest, &backend, device)?;
    DenseModel::with_backend(backend, reader, manifest)
        .map(|model| Box::new(model) as Box<dyn Generator>)
        .map_err(|error| error.to_string())
}

pub trait Generator: DecoderModel {
    fn vocab_size(&self) -> usize;
    fn max_position_embeddings(&self) -> usize;
    fn new_cache(&self, context_length: usize) -> RuntimeResult<KvCache>;
    fn attach_lora(&mut self, adapter: LoraAdapter) -> RuntimeResult<()>;
    fn shared_lm_head_bytes(&self) -> usize;
}

impl<B: KernelBackend> Generator for DenseModel<B> {
    fn shared_lm_head_bytes(&self) -> usize {
        let head = match self {
            DenseModel::Qwen3(model) => &model.lm_head,
            DenseModel::Llama(model) => &model.lm_head,
        };
        head.shared_transpose_source_f32()
            .map_or(0, std::mem::size_of_val)
    }
    fn vocab_size(&self) -> usize {
        self.vocab_size()
    }

    fn max_position_embeddings(&self) -> usize {
        self.max_position_embeddings()
    }

    fn new_cache(&self, context_length: usize) -> RuntimeResult<KvCache> {
        self.new_cache(context_length)
    }

    fn attach_lora(&mut self, adapter: LoraAdapter) -> RuntimeResult<()> {
        self.attach_lora(adapter)
    }
}

#[cfg(test)]
mod cpu_report_tests {
    #[test]
    fn quantized_ggml_head_is_reported_as_the_materialized_float_kernel() {
        use quantinfer::core::{Q8_0Block, QuantizedTensor};
        use quantinfer_format::{GgufReader, GgufValue, GgufWriter};
        let mut writer = GgufWriter::new();
        writer.insert_metadata("qwen3.embedding_length", GgufValue::U32(32));
        writer
            .add_f32_tensor("token_embd.weight", vec![32, 48], &vec![0.0; 32 * 48])
            .unwrap();
        for (name, columns) in [("output.weight", 48), ("blk.0.attn_q.weight", 64)] {
            let tensor = QuantizedTensor::from_blocks(
                vec![32, columns],
                vec![
                    Q8_0Block {
                        scale: 0.5,
                        values: [1; 32]
                    };
                    columns
                ],
            )
            .unwrap();
            writer.add_q8_0_tensor(name, &tensor);
        }
        let reader = GgufReader::open(writer.finish().unwrap()).unwrap();
        assert!(reader.uses_ggml_output_rows().unwrap());
        let report =
            super::cpu_execution_report(&reader, quantinfer::cpu::CpuScalar::new(), false).unwrap();
        let dispatch = report["matmul_dispatch"].as_array().unwrap();
        assert_eq!(dispatch.len(), 2);
        assert!(dispatch.iter().any(|d| d["dtype"] == "F32"
            && d["layout"] == "row_major"
            && d["kernel"] == "scalar_native_add"));
        assert!(dispatch.iter().any(|d| d["dtype"] == "Q8_0"
            && d["layout"] == "output_rows"
            && d["kernel"] == "scalar_output_dot"));
    }
}
