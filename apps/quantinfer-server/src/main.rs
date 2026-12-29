//! Optional HTTP inference service.

mod config;
mod engine;
mod numa;
mod rate;
mod registry;
mod routes;
mod state;
mod studio;

use std::env;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use axum::extract::DefaultBodyLimit;
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::json;
use tokio::net::TcpListener;

use config::Settings;
use engine::Metrics;
use rate::RateLimit;
use registry::ModelRegistry;
use routes::{error_response, generate, list_models, metrics_response, studio, studio_registry};
use state::AppState;
fn main() {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("quantinfer-server [--bind ADDRESS] [--model NAME=PATH] [--q4-activation-q8 NAME | --q4-activation-q8-avx2 NAME] [--online-attention NAME] [--model-registry FILE] [--context-length N] [--threads N] [--cpu-isa avx2|avx512] [--max-requests N] [--max-batch-sequences N] [--max-batch-tokens N] [--kv-budget-bytes N] [--kv-cache-dtype f32|f16|q8_0] [--kv-page-tokens N] [--numa-node N] [--request-timeout-ms N] [--requests-per-second N]");
        println!("Studio management on loopback: --studio-dir DIR --studio-converter PATH --studio-cli PATH");
        return;
    }
    let result = Settings::parse(args).and_then(|settings| {
        if let Some(node) = settings.numa_node {
            numa::bind(node)?;
        }
        run(settings)
    });
    if let Err(error) = result {
        eprintln!("quantinfer-server: {error}");
        std::process::exit(1);
    }
}

#[tokio::main]
async fn run(settings: Settings) -> Result<(), String> {
    if settings.kv_storage == quantinfer::runtime::KvStorage::Q8_0 {
        eprintln!("warning: experimental Q8_0 KV changes logits and may change generated tokens. Use the default F32 KV to avoid cache quantization.");
    }
    let listener = TcpListener::bind(&settings.bind)
        .await
        .map_err(|error| format!("cannot bind {}: {error}", settings.bind))?;
    let address = listener.local_addr().map_err(|error| error.to_string())?;
    let jobs = settings
        .studio
        .as_ref()
        .map(|studio| studio::Jobs::new(&studio.root, &studio.converter, &studio.cli, address))
        .transpose()?;
    let models = Arc::new(ModelRegistry::new(
        settings.models,
        settings.q8_activation_model,
        settings.online_attention_model,
        settings.threads,
        settings.fixed_isa,
        settings.model_registry,
        jobs.as_deref().map(studio::Jobs::registry_path),
    )?);
    #[cfg(unix)]
    let reload = models.watch()?;
    let metrics = Arc::new(Metrics::default());
    let (queue, worker) = engine::start(
        settings.maximum_requests,
        settings.kv_budget_bytes,
        settings.batch,
        metrics.clone(),
    )?;
    let state = Arc::new(AppState {
        models: models.clone(),
        queue,
        metrics,
        context_length: settings.context_length,
        kv_storage: settings.kv_storage,
        kv_page_tokens: settings.kv_page_tokens,
        preprocessing: Arc::new(tokio::sync::Semaphore::new(settings.maximum_requests)),
        request_timeout: settings.request_timeout,
        rate_limit: settings
            .requests_per_second
            .map(|limit| Mutex::new(RateLimit::new(limit, Instant::now()))),
    });
    let mut router = Router::new()
        .route("/healthz", get(|| async { Json(json!({"status": "ok"})) }))
        .route("/v1/models", get(list_models))
        .route("/v1/generate", post(generate))
        .route("/metrics", get(metrics_response))
        .route("/studio", get(studio))
        .route("/studio/api/registry", get(studio_registry))
        .with_state(state);
    if let Some(jobs) = &jobs {
        router = router.merge(studio::router(jobs.clone(), models));
    }
    let router = router
        .fallback(|| async { error_response((StatusCode::NOT_FOUND, "not_found".to_owned())) })
        .layer(DefaultBodyLimit::max(64 * 1024));
    println!("quantinfer-server listening on {address}");
    let served = axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(|error| error.to_string());
    #[cfg(unix)]
    if let Some(reload) = reload {
        reload.abort();
    }
    if let Some(jobs) = jobs {
        jobs.close().await;
    }
    served?;
    worker
        .join()
        .map_err(|_| "decode worker panicked".to_owned())
}

async fn shutdown_signal() {
    #[cfg(unix)]
    if let Ok(mut terminate) =
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
    {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = terminate.recv() => {}
        }
        return;
    }
    let _ = tokio::signal::ctrl_c().await;
}

#[cfg(test)]
mod tests {
    use super::{
        config::{Q8Activation, Settings},
        routes::STUDIO_HTML,
    };

    #[test]
    fn fixed_cpu_isa_is_explicit_and_must_be_available() {
        use quantinfer::cpu::CpuIsa;
        let parse = |args: &[&str]| Settings::parse(args.iter().map(|s| s.to_string()));
        assert!(parse(&["--model", "a=a.gguf"]).unwrap().fixed_isa.is_none());
        assert!(parse(&["--model", "a=a.gguf", "--cpu-isa", "unknown"]).is_err());
        for (name, isa) in [("avx2", CpuIsa::Avx2), ("avx512", CpuIsa::Avx512)] {
            assert!(parse(&["--model-registry", "managed.json", "--cpu-isa", name]).is_err());
            let result = parse(&["--cpu-isa", name, "--model", "a=a.gguf", "--threads", "2"]);
            if isa.effective() == isa {
                let settings = result.unwrap();
                assert_eq!(settings.fixed_isa, Some(isa));
                assert_eq!(settings.threads.get(), 2);
                assert!(settings.q8_activation_model.is_none());
            } else {
                assert!(result.is_err());
            }
        }
    }

    #[test]
    fn q8_activations_require_one_explicitly_named_fixed_model() {
        let parse = |args: &[&str]| Settings::parse(args.iter().map(|s| s.to_string()));
        let models = ["--model", "a=a.gguf", "--model", "b=b.gguf"];
        assert!(parse(&models).unwrap().q8_activation_model.is_none());
        let mut args = models.to_vec();
        args.extend(["--q4-activation-q8", "b"]);
        assert_eq!(
            parse(&args).unwrap().q8_activation_model,
            Some(("b".to_string(), Q8Activation::Vnni))
        );
        let mut avx2 = models.to_vec();
        avx2.extend(["--q4-activation-q8-avx2", "a", "--online-attention", "a"]);
        assert_eq!(
            parse(&avx2).unwrap().q8_activation_model,
            Some(("a".to_string(), Q8Activation::Avx2))
        );
        avx2.extend(["--q4-activation-q8", "a"]);
        assert!(parse(&avx2).is_err());
        assert!(parse(&["--q4-activation-q8-avx2", "a", "--model", "b=b.gguf"]).is_err());
        assert!(parse(&[
            "--q4-activation-q8-avx2",
            "a",
            "--model",
            "a=a.gguf",
            "--online-attention",
            "b"
        ])
        .is_err());
        args.extend(["--q4-activation-q8", "a"]);
        assert!(parse(&args).is_err());
        assert!(parse(&["--model-registry", "models.json", "--q4-activation-q8", "a"]).is_err());
        assert!(parse(&["--q4-activation-q8", "missing", "--model", "b=x"]).is_err());
    }

    #[test]
    fn online_attention_is_bound_to_one_dense_f32_q8_model() {
        let base = [
            "--model",
            "a=a.gguf",
            "--model",
            "b=b.gguf",
            "--online-attention",
            "a",
        ];
        let parse =
            |extra: &[&str]| Settings::parse(base.iter().chain(extra).map(|x| x.to_string()));
        assert!(parse(&[]).is_err());
        assert!(parse(&["--q4-activation-q8", "b"]).is_err());
        let mut args = vec!["--q4-activation-q8", "a"];
        assert_eq!(
            parse(&args).unwrap().online_attention_model.as_deref(),
            Some("a")
        );
        for pair in [
            ["--online-attention", "a"],
            ["--kv-page-tokens", "16"],
            ["--kv-cache-dtype", "f16"],
            ["--kv-cache-dtype", "q8_0"],
            ["--max-batch-tokens", "7"],
            ["--context-length", "7"],
        ] {
            args.extend(pair);
            assert!(parse(&args).is_err());
            args.truncate(2);
        }
    }

    #[test]
    fn cpu_thread_limit_is_positive_and_explicit() {
        let parse = |args: &[&str]| Settings::parse(args.iter().map(|s| s.to_string()));
        assert_eq!(parse(&["--model", "a=a.gguf"]).unwrap().threads.get(), 1);
        assert_eq!(
            parse(&[
                "--model",
                "a=a.gguf",
                "--threads",
                "2",
                "--q4-activation-q8",
                "a"
            ])
            .unwrap()
            .threads
            .get(),
            2
        );
        for value in ["0", "-1", "auto"] {
            assert!(parse(&["--model", "a=a.gguf", "--threads", value]).is_err());
        }
        assert!(parse(&["--model", "a=a.gguf", "--threads", "2", "--threads", "1"]).is_err());
    }

    #[test]
    fn parses_multiple_models_and_rejects_invalid_limits() {
        let args = [
            "--model",
            "smol=smol.gguf",
            "--model",
            "qwen=qwen",
            "--max-requests",
            "4",
        ];
        let settings = Settings::parse(args.into_iter().map(str::to_owned)).unwrap();
        assert_eq!(settings.models.len(), 2);
        assert_eq!(settings.maximum_requests, 4);
        let parsed =
            Settings::parse(["--kv-page-tokens", "16", "--numa-node", "0"].map(str::to_owned))
                .unwrap();
        assert_eq!(
            (parsed.kv_page_tokens, parsed.numa_node),
            (Some(16), Some(0))
        );
        assert_eq!(
            Settings::parse(["--kv-cache-dtype", "q8_0"].map(str::to_owned))
                .unwrap()
                .kv_storage,
            quantinfer::runtime::KvStorage::Q8_0
        );
        assert!(Settings::parse(
            ["--kv-page-tokens", "16", "--kv-cache-dtype", "q8_0"].map(str::to_owned)
        )
        .is_err());
        assert!(Settings::parse(["--kv-page-tokens", "0"].map(str::to_owned)).is_err());
        assert!(Settings::parse(
            ["--kv-page-tokens", "16", "--kv-cache-dtype", "f16"].map(str::to_owned)
        )
        .is_err());
        assert!(Settings::parse(["--max-requests", "0"].into_iter().map(str::to_owned)).is_err());
        assert!(Settings::parse(
            ["--bind", "127.0.0.1:1", "--bind", "127.0.0.1:2"]
                .into_iter()
                .map(str::to_owned),
        )
        .is_err());
    }

    #[test]
    fn studio_page_uses_public_runtime_endpoints() {
        assert!(STUDIO_HTML.contains("/v1/models"));
        assert!(STUDIO_HTML.contains("/v1/generate"));
        assert!(STUDIO_HTML.contains("/metrics"));
        assert!(STUDIO_HTML.contains("/studio/api/registry"));
        assert!(STUDIO_HTML.contains("Live generation samples"));
        assert!(STUDIO_HTML.contains("tokens/s"));
    }
}
