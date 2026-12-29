//! Command-line configuration for the HTTP server.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::time::Duration;

use crate::engine;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Q8Activation {
    Vnni,
    Avx2,
}

pub(crate) struct Settings {
    pub(crate) bind: String,
    pub(crate) models: BTreeMap<String, PathBuf>,
    pub(crate) q8_activation_model: Option<(String, Q8Activation)>,
    pub(crate) online_attention_model: Option<String>,
    pub(crate) model_registry: Option<PathBuf>,
    pub(crate) studio: Option<StudioSettings>,
    pub(crate) context_length: usize,
    pub(crate) threads: NonZeroUsize,
    pub(crate) fixed_isa: Option<quantinfer::cpu::CpuIsa>,
    pub(crate) maximum_requests: usize,
    pub(crate) batch: engine::BatchLimits,
    pub(crate) kv_budget_bytes: usize,
    pub(crate) numa_node: Option<usize>,
    pub(crate) kv_page_tokens: Option<usize>,
    pub(crate) kv_storage: quantinfer::runtime::KvStorage,
    pub(crate) request_timeout: Duration,
    pub(crate) requests_per_second: Option<NonZeroUsize>,
}

pub(crate) struct StudioSettings {
    pub(crate) root: PathBuf,
    pub(crate) converter: PathBuf,
    pub(crate) cli: PathBuf,
}

impl Settings {
    pub(crate) fn parse(args: impl IntoIterator<Item = String>) -> Result<Self, String> {
        let mut settings = Self {
            bind: "127.0.0.1:8080".to_owned(),
            models: BTreeMap::new(),
            model_registry: None,
            q8_activation_model: None,
            online_attention_model: None,
            studio: None,
            context_length: 512,
            threads: NonZeroUsize::MIN,
            fixed_isa: None,
            maximum_requests: 8,
            batch: engine::BatchLimits {
                sequences: NonZeroUsize::new(8).unwrap(),
                tokens: NonZeroUsize::new(512).unwrap(),
            },
            numa_node: None,
            kv_page_tokens: None,
            kv_storage: quantinfer::runtime::KvStorage::F32,
            kv_budget_bytes: 512 * 1024 * 1024,
            request_timeout: Duration::from_secs(60),
            requests_per_second: None,
        };
        let mut seen = BTreeSet::new();
        let (mut studio_root, mut studio_converter, mut studio_cli) = (None, None, None);
        let mut args = args.into_iter();
        while let Some(flag) = args.next() {
            let value = args
                .next()
                .ok_or_else(|| format!("{flag} requires a value"))?;
            if flag != "--model" && !seen.insert(flag.clone()) {
                return Err(format!("duplicate server option {flag}"));
            }
            let number = || {
                value
                    .parse::<usize>()
                    .map_err(|error| format!("invalid {flag}: {error}"))
            };
            match flag.as_str() {
                "--bind" => settings.bind = value,
                "--cpu-isa" => {
                    use quantinfer::cpu::CpuIsa;
                    let isa = match value.as_str() {
                        "avx2" => CpuIsa::Avx2,
                        "avx512" => CpuIsa::Avx512,
                        _ => return Err("--cpu-isa expects avx2 or avx512".into()),
                    };
                    if isa.effective() != isa {
                        return Err(format!(
                            "--cpu-isa {value} unavailable in this build or on this host"
                        ));
                    }
                    settings.fixed_isa = Some(isa);
                }
                "--threads" => {
                    settings.threads = NonZeroUsize::new(number()?)
                        .ok_or_else(|| "--threads must be positive".to_owned())?;
                }
                "--context-length" => settings.context_length = number()?,
                "--max-requests" => settings.maximum_requests = number()?,
                "--max-batch-sequences" | "--max-batch-tokens" => {
                    let limit = NonZeroUsize::new(number()?)
                        .ok_or_else(|| format!("{flag} must be positive"))?;
                    if flag == "--max-batch-sequences" {
                        settings.batch.sequences = limit;
                    } else {
                        settings.batch.tokens = limit;
                    }
                }
                "--q4-activation-q8" | "--q4-activation-q8-avx2" => {
                    if settings.q8_activation_model.is_some() {
                        return Err("select only one Q4_0 activation mode".into());
                    }
                    let mode = if flag == "--q4-activation-q8" {
                        Q8Activation::Vnni
                    } else {
                        Q8Activation::Avx2
                    };
                    settings.q8_activation_model = Some((value, mode));
                }
                "--online-attention" => settings.online_attention_model = Some(value),
                "--numa-node" => settings.numa_node = Some(number()?),
                "--kv-page-tokens" => settings.kv_page_tokens = Some(number()?),
                "--kv-cache-dtype" => {
                    settings.kv_storage = match value.as_str() {
                        "f16" => quantinfer::runtime::KvStorage::F16,
                        "q8_0" => quantinfer::runtime::KvStorage::Q8_0,
                        "f32" => quantinfer::runtime::KvStorage::F32,
                        _ => return Err("--kv-cache-dtype must be f32, f16 or q8_0".into()),
                    }
                }
                "--kv-budget-bytes" => settings.kv_budget_bytes = number()?,
                "--requests-per-second" => {
                    settings.requests_per_second = Some(
                        NonZeroUsize::new(number()?)
                            .ok_or_else(|| format!("{flag} must be positive"))?,
                    );
                }
                "--request-timeout-ms" => {
                    settings.request_timeout = Duration::from_millis(number()? as u64)
                }
                "--model-registry" => settings.model_registry = Some(PathBuf::from(value)),
                "--studio-dir" => studio_root = Some(PathBuf::from(value)),
                "--studio-converter" => studio_converter = Some(PathBuf::from(value)),
                "--studio-cli" => studio_cli = Some(PathBuf::from(value)),
                "--model" => {
                    let (name, path) = value
                        .split_once('=')
                        .filter(|(name, path)| !name.is_empty() && !path.is_empty())
                        .ok_or_else(|| "--model requires NAME=PATH".to_owned())?;
                    if settings
                        .models
                        .insert(name.to_owned(), PathBuf::from(path))
                        .is_some()
                    {
                        return Err(format!("duplicate model name {name}"));
                    }
                }
                _ => return Err(format!("unknown server option {flag}")),
            }
        }
        if settings.fixed_isa.is_some() && settings.models.is_empty() {
            return Err("--cpu-isa requires a fixed --model".into());
        }
        if let Some((name, _)) = &settings.q8_activation_model {
            if !settings.models.contains_key(name) {
                return Err("Q4_0 activation mode must name a fixed --model".into());
            }
        }
        if let Some(ref name) = settings.online_attention_model {
            if settings
                .q8_activation_model
                .as_ref()
                .map(|(model, _)| model)
                != Some(name)
                || settings.kv_page_tokens.is_some()
                || settings.kv_storage != quantinfer::runtime::KvStorage::F32
                || settings.batch.tokens.get() < 8
                || settings.context_length < 8
            {
                return Err("--online-attention must name the Q4_0 activation model and requires contiguous F32 KV and at least eight context and batch tokens".into());
            }
        }
        if settings.context_length == 0
            || !(1..=1024).contains(&settings.maximum_requests)
            || settings.kv_budget_bytes == 0
            || settings.request_timeout.is_zero()
        {
            return Err("context, request timeout and KV budget must be positive and --max-requests must be 1..=1024".to_owned());
        }
        if let Some(size) = settings.kv_page_tokens {
            if size == 0
                || size > settings.context_length
                || settings.kv_storage != quantinfer::runtime::KvStorage::F32
            {
                return Err("--kv-page-tokens requires F32 KV and a size between one and the configured context length".into());
            }
        }
        settings.studio = match (studio_root, studio_converter, studio_cli) {
            (None, None, None) => None,
            (Some(root), Some(converter), Some(cli)) => Some(StudioSettings {
                root,
                converter,
                cli,
            }),
            _ => {
                return Err("set --studio-dir, --studio-converter and --studio-cli together".into())
            }
        };
        Ok(settings)
    }
}
