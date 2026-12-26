//! Sequential, activation-calibrated whole-model quantization workflow.

#[cfg(feature = "autoround")]
pub(crate) mod autoround;
#[cfg(feature = "awq")]
pub(crate) mod awq;
mod dataset;
#[cfg(feature = "gptq")]
mod gptq;
mod layer;
#[cfg(feature = "gptq")]
pub(crate) use gptq::run;
mod model;
mod options;
mod packing;
mod source;
mod validation;

use dataset::PromptEntry;
use options::WorkflowOptions;
use quantinfer::{
    cpu::{load_gguf_tokenizer, CpuModel, ModelSource},
    tokenizer::Tokenizer,
};
use quantinfer_format::{qif, ExecutionVariant};
use serde_json::{json, Value};
use std::{collections::BTreeMap, fs, io::Write, path::Path};

pub(super) struct ProductionContext<'a> {
    pub model: &'a mut CpuModel,
    pub manifest: &'a mut quantinfer_format::ModelManifest,
    pub spec: &'a quantinfer::model::ModelSpec,
    pub prompts: &'a [Vec<usize>],
    pub context: usize,
    pub ggml: bool,
    pub statistics_bytes: usize,
}

pub(super) struct Production {
    pub payloads: BTreeMap<String, Vec<u8>>,
    pub records: Vec<Value>,
    pub details: BTreeMap<String, Value>,
}

trait ModelQuantizer {
    fn name(&self) -> &'static str;
    fn id(&self) -> &'static str;
    fn bits(&self) -> usize;
    fn scheme(&self) -> quantinfer_core::QuantizationScheme;
    fn parameters(&self) -> Value;
    fn produce(&self, context: ProductionContext<'_>) -> Result<Production, String>;
}

fn execute(options: WorkflowOptions, algorithm: &impl ModelQuantizer) -> Result<(), String> {
    let executable = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut executable = fs::File::open(executable).map_err(|e| e.to_string())?;
    let executable_sha256 =
        quantinfer_format::sha256_reader(&mut executable).map_err(|e| e.to_string())?;
    let dataset = dataset::read_dataset(&options.dataset, options.dataset_bytes)?;
    let source = ModelSource::open(&options.input).map_err(|e| e.to_string())?;
    let reader = source.open_reader(None).map_err(|e| e.to_string())?;
    let package_manifest = source.package().map(|p| &p.manifest);
    let (mut manifest, mut metadata, identity) = source::describe(&reader, package_manifest)?;
    let spec = CpuModel::spec_from_gguf(&reader, package_manifest).map_err(|e| e.to_string())?;
    let tokenizer = load_gguf_tokenizer(&reader).map_err(|e| e.to_string())?;
    let mut model =
        CpuModel::from_gguf(&reader, package_manifest, None).map_err(|e| e.to_string())?;
    let calibration_backend = cpu_backend_report(
        quantinfer::cpu::resolve_backend(&reader, package_manifest).map_err(|e| e.to_string())?,
    );
    let context = options.context.unwrap_or(spec.max_sequence_length.min(512));
    if context == 0 || context > spec.max_sequence_length {
        return Err("calibration context is outside the model capacity".into());
    }
    let tokenize = |entries: &[PromptEntry]| -> Result<Vec<Vec<usize>>, String> {
        entries
            .iter()
            .enumerate()
            .map(|(index, entry)| {
                let tokens = match entry {
                    PromptEntry::Text(text) => tokenizer.encode(text).map_err(|e| e.to_string())?,
                    PromptEntry::Tokens(tokens) => tokens.clone(),
                };
                if tokens.is_empty() || tokens.len() > context {
                    return Err(format!(
                        "dataset sample {} needs 1 to {context} tokens",
                        index + 1
                    ));
                }
                if let Some(token) = tokens.iter().find(|&&token| token >= spec.vocabulary.size) {
                    return Err(format!(
                        "dataset sample {} contains token {token} outside vocabulary size {}",
                        index + 1,
                        spec.vocabulary.size
                    ));
                }
                Ok(tokens)
            })
            .collect()
    };
    let prompts = tokenize(&dataset.entries)?;
    let validation_dataset = options
        .validation
        .as_ref()
        .map(|p| dataset::read_dataset(p, options.dataset_bytes))
        .transpose()?;
    let holdouts = validation_dataset
        .as_ref()
        .map(|d| tokenize(&d.entries))
        .transpose()?
        .unwrap_or_default();
    if holdouts.len() > options.maximum_validation_prompts {
        return Err("holdout dataset exceeds --max-validation-prompts".into());
    }
    if !holdouts.is_empty() && options.minimum_top10 > spec.vocabulary.size.min(10) {
        return Err("--minimum-top10-overlap exceeds the available vocabulary".into());
    }
    // Architecture adapters describe tensor semantics; tokenizer IDs come from
    // the artifact. In particular Qwen3's architecture spec has no EOS ID.
    let mut eos_ids = quantinfer::cpu::load_eos_token_ids(&reader).map_err(|e| e.to_string())?;
    if eos_ids.is_empty() {
        eos_ids.extend(spec.vocabulary.eos_token_id);
    }
    let eos = eos_ids.first().copied();
    let baseline = validation::capture(&model, &holdouts, context, &eos_ids)?;
    let ggml = reader.uses_ggml_output_rows().map_err(|e| e.to_string())?;
    let Production {
        payloads,
        records,
        details,
    } = algorithm.produce(ProductionContext {
        model: &mut model,
        manifest: &mut manifest,
        spec: &spec,
        prompts: &prompts,
        context,
        ggml,
        statistics_bytes: options.statistics_bytes,
    })?;
    let actual = validation::capture(&model, &holdouts, context, &eos_ids)?;
    let quality = validation::measure(&baseline, &actual)?;
    let mut report = json!({"schema_version":1,"algorithm":algorithm.id(),"input":options.input,"output":options.output,
        "source":identity,"producer_executable_sha256":executable_sha256,"calibration_backend":calibration_backend,
        "calibration_tokens_sha256":dataset::tokens_sha256(&prompts)?,
        "validation_tokens_sha256":options.validation.as_ref().map(|_|dataset::tokens_sha256(&holdouts)).transpose()?,
        "calibration_dataset_sha256":dataset.sha256,"calibration_prompts":prompts.len(),"calibration_token_rows":prompts.iter().map(Vec::len).sum::<usize>(),
        "layers":spec.layers.len(),"eos_token_id":eos,"eos_token_ids":eos_ids,"quantized_projections":records.len(),"projections":records,
        "validation_dataset_sha256":validation_dataset.as_ref().map(|d|d.sha256.as_str()),"quality_status":if holdouts.is_empty(){"not_evaluated"}else{"passed"},
        "quality_thresholds":{"maximum_kl":options.maximum_kl,"minimum_top10_overlap":options.minimum_top10},"holdouts":quality,"artifact_parity":false,"payload_verified":false});
    if let Value::Object(parameters) = algorithm.parameters() {
        report
            .as_object_mut()
            .expect("report object")
            .extend(parameters);
    }
    report
        .as_object_mut()
        .expect("report object")
        .extend(details);
    if let Err(error) =
        validation::check_quality(&quality, options.maximum_kl, options.minimum_top10)
    {
        report["quality_status"] = json!("failed");
        report["quality_error"] = json!(error);
        if let Some(path) = &options.report {
            if let Err(write_error) = write_report(path, &report) {
                return Err(format!(
                    "{error}; could not save failure diagnostics: {write_error}"
                ));
            }
        }
        return Err(error);
    }
    manifest.model_id = options.model_id.clone().unwrap_or_else(|| {
        format!(
            "{}-{}{}",
            options
                .input
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy(),
            algorithm.name(),
            algorithm.bits()
        )
    });
    manifest.quantization = algorithm.scheme();
    manifest.execution_variants = vec![ExecutionVariant {
        name: format!("{}-cpu", algorithm.name()),
        quantization: manifest.quantization,
        dtype: "f32-accumulation".into(),
        runtime_provider: "cpu-scalar".into(),
        kernel_provider: "cpu-scalar".into(),
    }];
    metadata.insert(
        "quantinfer.quantization.algorithm".into(),
        qif::MetadataValue::String(algorithm.id().into()),
    );
    metadata.insert(
        "quantinfer.quantization.variant".into(),
        qif::MetadataValue::String(manifest.quantization.name().into()),
    );
    let parent = options
        .output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let staging = tempfile::tempdir_in(parent).map_err(|e| e.to_string())?;
    let prepared = staging.path().join("artifact");
    options.qif.publish_tensors(
        manifest,
        &metadata,
        |name| {
            if let Some(bytes) = payloads.get(name) {
                Ok(bytes.as_slice())
            } else {
                reader.tensor_bytes(name)
            }
        },
        &prepared,
    )?;
    let artifact = ModelSource::open(&prepared).map_err(|e| e.to_string())?;
    let artifact_reader = artifact.open_reader(None).map_err(|e| e.to_string())?;
    artifact_reader.verify_qif().map_err(|e| e.to_string())?;
    for (name, bytes) in &payloads {
        if artifact_reader
            .tensor_data(name)
            .map_err(|e| e.to_string())?
            .as_ref()
            != bytes.as_slice()
        {
            return Err(format!("published bytes changed for {name}"));
        }
    }
    let reloaded = CpuModel::from_gguf(&artifact_reader, None, None).map_err(|e| e.to_string())?;
    report["artifact_verification_backend"] = cpu_backend_report(
        quantinfer::cpu::resolve_backend(&artifact_reader, None).map_err(|e| e.to_string())?,
    );
    let parity_prompts = if holdouts.is_empty() {
        vec![prompts[0].clone()]
    } else {
        holdouts.clone()
    };
    let parity_reference = if holdouts.is_empty() {
        validation::capture(&model, &parity_prompts, context, &eos_ids)?
    } else {
        actual
    };
    let parity = validation::capture(&reloaded, &parity_prompts, context, &eos_ids)?;
    validation::verify_parity(&parity_reference, &parity)?;
    drop(reloaded);
    drop(artifact_reader);
    report["artifact_parity"] = json!(true);
    report["payload_verified"] = json!(true);
    // The complete candidate is verified while private. Publication is the last
    // artifact operation; an optional report is a separate sidecar.
    if prepared.is_dir() {
        if fs::symlink_metadata(&options.output).is_ok() {
            return Err("output became occupied during quantization".into());
        }
        fs::rename(&prepared, &options.output).map_err(|e| e.to_string())?;
    } else {
        tempfile::TempPath::try_from_path(&prepared)
            .map_err(|e| e.to_string())?
            .persist_noclobber(&options.output)
            .map_err(|e| e.to_string())?;
    }
    if let Some(path) = &options.report {
        write_report(path, &report)?;
    }
    println!(
        "{}_quantized_projections={}",
        algorithm.name(),
        records.len()
    );
    println!(
        "{}_quality_status={}",
        algorithm.name(),
        if holdouts.is_empty() {
            "not_evaluated"
        } else {
            "passed"
        }
    );
    Ok(())
}

fn cpu_backend_report(backend: quantinfer::cpu::CpuScalar) -> Value {
    let kernel = |dtype, output_rows| {
        let info = backend.kernel_info(dtype, output_rows);
        json!({"isa":format!("{:?}",info.isa),"kernel":info.name})
    };
    let cpu_model = fs::read_to_string("/proc/cpuinfo").ok().and_then(|text| {
        text.lines().find_map(|line| {
            line.strip_prefix("model name")
                .and_then(|v| v.split_once(':'))
                .map(|(_, v)| v.trim().to_owned())
        })
    });
    json!({"architecture":std::env::consts::ARCH,"os":std::env::consts::OS,"cpu_model":cpu_model,
        "requested_isa":format!("{:?}",backend.config().isa),"effective_isa":format!("{:?}",backend.config().isa.effective()),
        "requested_threads":backend.config().threads,"effective_threads":backend.effective_threads(),
        "float_native":kernel(quantinfer_core::DType::F32,false),
        "q4_output_rows":kernel(quantinfer_core::DType::Q4_0,true),"q8_output_rows":kernel(quantinfer_core::DType::Q8_0,true)})
}

fn write_report(path: &Path, value: &Value) -> Result<(), String> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut temporary = tempfile::NamedTempFile::new_in(parent).map_err(|e| e.to_string())?;
    serde_json::to_writer_pretty(temporary.as_file_mut(), value).map_err(|e| e.to_string())?;
    temporary.write_all(b"\n").map_err(|e| e.to_string())?;
    temporary
        .persist_noclobber(path)
        .map_err(|e| format!("artifact published, report could not be saved: {e}"))?;
    Ok(())
}
