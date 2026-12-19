//! Full-Hessian GPTQ production, independent from source and publication policy.
use super::{layer as execution, model, packing, validation, Production, ProductionContext};
use quantinfer::{model::TensorRole, runtime::dense_storage_name};
use quantinfer_adapter_gptq::{GptqProvider, GptqQuantizationOptions, HessianCalibration};
use quantinfer_quant::{CalibratedQuantizationProvider, QuantizationProvider};
use serde_json::json;
use std::collections::BTreeMap;

pub(super) fn produce(
    context: ProductionContext<'_>,
    provider: &GptqProvider,
) -> Result<Production, String> {
    let ProductionContext {
        model,
        manifest,
        spec,
        prompts,
        context,
        ggml,
        statistics_bytes,
    } = context;
    let mut hidden = execution::embed_prompts(model, spec, prompts, statistics_bytes)?;
    let mut publisher = Publisher {
        provider,
        tensors: manifest
            .tensors
            .iter_mut()
            .map(|t| (t.name.clone(), t))
            .collect(),
        payloads: BTreeMap::new(),
        records: Vec::new(),
        statistics_bytes,
        ggml_llama: ggml && spec.architecture == "llama",
    };
    for (index, layer_spec) in spec.layers.iter().enumerate() {
        let mut layer = execution::Layer {
            model,
            index,
            context,
        };
        let attention = layer.normalized(TensorRole::InputNormalization, &hidden)?;
        publisher.group(
            &mut layer,
            model::GROUPS[0],
            &attention,
            layer_spec.attention.head_dim,
        )?;
        let output = layer.observe(&attention, TensorRole::OutputProjection)?;
        publisher.group(
            &mut layer,
            model::GROUPS[1],
            &output,
            layer_spec.attention.head_dim,
        )?;
        drop(output);
        let residual = layer.ffn_residual(&hidden, &attention)?;
        drop(attention);
        let feed_forward = layer.normalized(TensorRole::PostAttentionNormalization, &residual)?;
        drop(residual);
        publisher.group(
            &mut layer,
            model::GROUPS[2],
            &feed_forward,
            layer_spec.attention.head_dim,
        )?;
        let down = layer.observe(&feed_forward, TensorRole::DownProjection)?;
        publisher.group(
            &mut layer,
            model::GROUPS[3],
            &down,
            layer_spec.attention.head_dim,
        )?;
        drop(down);
        drop(feed_forward);
        if index + 1 < spec.layers.len() {
            layer.advance(&mut hidden)?;
        }
        println!("gptq_layer={}/{}", index + 1, spec.layers.len());
    }
    Ok(Production {
        payloads: publisher.payloads,
        records: publisher.records,
        details: BTreeMap::new(),
    })
}

struct Publisher<'a> {
    provider: &'a GptqProvider,
    tensors: BTreeMap<String, &'a mut quantinfer_format::TensorManifest>,
    payloads: BTreeMap<String, Vec<u8>>,
    records: Vec<serde_json::Value>,
    statistics_bytes: usize,
    ggml_llama: bool,
}

impl Publisher<'_> {
    fn group(
        &mut self,
        layer: &mut execution::Layer<'_>,
        roles: &[TensorRole],
        samples: &[quantinfer_core::Tensor],
        head_dim: usize,
    ) -> Result<(), String> {
        let input = layer.weight(roles[0])?.shape().dims()[0];
        let mut calibration =
            HessianCalibration::new(input, self.statistics_bytes).map_err(|e| e.to_string())?;
        for sample in samples {
            calibration
                .observe_rows(sample)
                .map_err(|e| e.to_string())?;
        }
        for &role in roles {
            let name = dense_storage_name(role, Some(layer.index));
            let weights = layer.weight(role)?;
            let quantized = self
                .provider
                .quantize_calibrated(weights, &calibration)
                .map_err(|e| format!("cannot quantize {name}: {e}"))?;
            let error = self
                .provider
                .error_report(weights, &quantized)
                .map_err(|e| e.to_string())?;
            let rope_dim = (self.ggml_llama
                && matches!(
                    role,
                    TensorRole::QueryProjection | TensorRole::KeyProjection
                ))
            .then_some(head_dim);
            let raw = packing::encoded_projection(&quantized, &name, rope_dim)?;
            let tensor = self
                .tensors
                .get_mut(&name)
                .ok_or_else(|| format!("manifest is missing {name}"))?;
            let mut descriptor = self
                .provider
                .storage_descriptor(weights.shape().clone())
                .map_err(|e| e.to_string())?;
            descriptor.logical_shape = tensor.descriptor.logical_shape.clone();
            tensor.descriptor = descriptor;
            tensor.checksum_sha256 = None;
            self.records.push(json!({"tensor":name,"layer":layer.index,"role":format!("{role:?}"),"calibration_rows":calibration.rows(),
                "source_core_f32_sha256":validation::tensor_hash(weights)?,"payload_sha256":quantinfer_format::sha256_hex(&raw),
                "maximum_weight_error":error.max_absolute_error,"mean_weight_error":error.mean_absolute_error,"relative_l2":error.relative_l2_error}));
            self.payloads.insert(name.clone(), raw);
            model::replace_projection(
                layer.model,
                layer.index,
                role,
                packing::runtime_weight(quantized)?,
            )?;
            println!("gptq_projection={name}");
        }
        Ok(())
    }
}

const OPTIONS: &[(&str, bool)] = &[
    ("--bits", true),
    ("--group-size", true),
    ("--damping", true),
    ("--activation-order", false),
    ("--maximum-workspace-bytes", true),
];

pub(crate) fn run(arguments: &[String]) -> Result<(), String> {
    use super::options::{integer, number, WorkflowOptions};
    let options = WorkflowOptions::parse(arguments, OPTIONS)?;
    let d = GptqQuantizationOptions::default();
    let provider = GptqProvider::new(GptqQuantizationOptions {
        bits: integer(arguments, "--bits", d.bits)?,
        group_size: integer(arguments, "--group-size", d.group_size)?,
        damping: number(arguments, "--damping", d.damping)?,
        activation_order: arguments.iter().any(|a| a == "--activation-order"),
        maximum_workspace_bytes: integer(
            arguments,
            "--maximum-workspace-bytes",
            d.maximum_workspace_bytes,
        )?,
    })
    .map_err(|e| e.to_string())?;
    super::execute(options, &Workflow(provider))
}

struct Workflow(GptqProvider);
impl super::ModelQuantizer for Workflow {
    fn name(&self) -> &'static str {
        "gptq"
    }
    fn id(&self) -> &'static str {
        "gptq-static-signed-f16"
    }
    fn bits(&self) -> usize {
        self.0.options().bits
    }
    fn scheme(&self) -> quantinfer_core::QuantizationScheme {
        self.0.scheme()
    }
    fn parameters(&self) -> serde_json::Value {
        let o = self.0.options();
        json!({"bits":o.bits,"group_size":o.group_size,"damping":o.damping,"activation_order":o.activation_order})
    }
    fn produce(&self, context: ProductionContext<'_>) -> Result<Production, String> {
        produce(context, &self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quantinfer::{
        cpu::CpuModel,
        runtime::{DecoderModel, LinearWeight},
    };
    mod fixture {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/calibrated_fixture.rs"
        ));
    }

    #[test]
    fn layerwise_observations_match_full_model_replay() {
        for architecture in ["qwen3", "llama"] {
            for ggml in [false, true] {
                for bits in [4, 8] {
                    let reader =
                        quantinfer_format::GgufReader::open(fixture::model(architecture, ggml))
                            .unwrap();
                    let mut actual = CpuModel::from_gguf(&reader, None, None).unwrap();
                    let mut expected = CpuModel::from_gguf(&reader, None, None).unwrap();
                    let spec = CpuModel::spec_from_gguf(&reader, None).unwrap();
                    let (mut manifest, _) =
                        quantinfer_format::qif::describe_gguf(&reader, "fixture").unwrap();
                    let mut reference_manifest = manifest.clone();
                    let prompts = vec![vec![1, 2, 3], vec![2, 3, 1, 2]];
                    let provider = GptqProvider::new(GptqQuantizationOptions {
                        bits,
                        ..Default::default()
                    })
                    .unwrap();
                    let reference = reference_produce(
                        ProductionContext {
                            model: &mut expected,
                            manifest: &mut reference_manifest,
                            spec: &spec,
                            prompts: &prompts,
                            context: 16,
                            ggml,
                            statistics_bytes: 512 * 1024 * 1024,
                        },
                        &provider,
                    )
                    .unwrap();
                    let optimized = produce(
                        ProductionContext {
                            model: &mut actual,
                            manifest: &mut manifest,
                            spec: &spec,
                            prompts: &prompts,
                            context: 16,
                            ggml,
                            statistics_bytes: 512 * 1024 * 1024,
                        },
                        &provider,
                    )
                    .unwrap();
                    assert_eq!(
                        optimized.payloads, reference.payloads,
                        "{architecture}/{ggml}/{bits}"
                    );
                    assert_eq!(optimized.records, reference.records);
                    for prompt in &prompts {
                        assert_eq!(
                            actual
                                .forward(prompt, &mut actual.new_cache(16).unwrap())
                                .unwrap(),
                            expected
                                .forward(prompt, &mut expected.new_cache(16).unwrap())
                                .unwrap()
                        );
                    }
                }
            }
        }
    }
    fn reference_produce(
        context: ProductionContext<'_>,
        provider: &GptqProvider,
    ) -> Result<Production, String> {
        let ProductionContext {
            model,
            manifest,
            spec,
            prompts,
            context,
            ggml,
            statistics_bytes,
        } = context;
        let mut payloads = BTreeMap::<String, Vec<u8>>::new();
        let mut records = Vec::new();
        for layer in 0..spec.layers.len() {
            for roles in model::GROUPS {
                let input = model::projection(model, layer, roles[0])?.shape().dims()[0];
                let mut calibration =
                    HessianCalibration::new(input, statistics_bytes).map_err(|e| e.to_string())?;
                for tokens in prompts {
                    let mut observer =
                        |observed_layer,
                         observed_roles: &[TensorRole],
                         activations: &quantinfer_core::Tensor| {
                            if observed_layer == layer
                                && observed_roles.iter().any(|role| roles.contains(role))
                            {
                                calibration.observe_rows(activations).map_err(|e| {
                                    quantinfer::runtime::RuntimeError::InvalidInput(e.to_string())
                                })?;
                            }
                            Ok(())
                        };
                    model
                        .observe_projections(
                            tokens,
                            &mut model.new_cache(context).map_err(|e| e.to_string())?,
                            &mut observer,
                        )
                        .map_err(|e| e.to_string())?;
                }
                for &role in roles {
                    let name = dense_storage_name(role, Some(layer));
                    let LinearWeight::F32(weights) = model::projection(model, layer, role)? else {
                        return Err(format!("{name} is not a floating projection"));
                    };
                    let quantized = provider
                        .quantize_calibrated(weights, &calibration)
                        .map_err(|e| format!("cannot quantize {name}: {e}"))?;
                    let error = provider
                        .error_report(weights, &quantized)
                        .map_err(|e| e.to_string())?;
                    let rope_dim = (ggml
                        && spec.architecture == "llama"
                        && matches!(
                            role,
                            TensorRole::QueryProjection | TensorRole::KeyProjection
                        ))
                    .then_some(spec.layers[layer].attention.head_dim);
                    let raw = packing::encoded_projection(&quantized, &name, rope_dim)?;
                    let tensor = manifest
                        .tensors
                        .iter_mut()
                        .find(|t| t.name == name)
                        .ok_or_else(|| format!("manifest is missing {name}"))?;
                    let mut descriptor = provider
                        .storage_descriptor(weights.shape().clone())
                        .map_err(|e| e.to_string())?;
                    descriptor.logical_shape = tensor.descriptor.logical_shape.clone();
                    tensor.descriptor = descriptor;
                    tensor.checksum_sha256 = None;
                    records.push(json!({"tensor":name,"layer":layer,"role":format!("{role:?}"),"calibration_rows":calibration.rows(),
                    "source_core_f32_sha256":validation::tensor_hash(weights)?,"payload_sha256":quantinfer_format::sha256_hex(&raw),
                    "maximum_weight_error":error.max_absolute_error,"mean_weight_error":error.mean_absolute_error,"relative_l2":error.relative_l2_error}));
                    payloads.insert(name.clone(), raw);
                    model::replace_projection(
                        model,
                        layer,
                        role,
                        packing::runtime_weight(quantized)?,
                    )?;
                    println!("gptq_projection={name}");
                }
            }
        }
        Ok(Production {
            payloads,
            records,
            details: BTreeMap::new(),
        })
    }
}
