//! Repository validation and benchmark task runner.

mod bench;
mod conformance;
mod qif_bench;
mod tokenizer_golden;

use std::env;

fn main() {
    let command = env::args().nth(1);
    match command.as_deref() {
        Some("bench") => bench::run(),
        Some("conformance" | "conformance-synthetic") => conformance::run(),
        Some("qif-bench") => qif_bench::run(),
        Some("qif-bench-worker") => qif_bench::run_worker(),
        Some("tokenizer-golden") => tokenizer_golden::run(),
        None | Some("--help") | Some("-h") => print_help(),
        Some(command) => {
            eprintln!("quantinfer-xtask: unknown command {command}");
            std::process::exit(1);
        }
    }
}

pub(crate) fn option_value(flag: &str) -> Option<String> {
    env::args()
        .skip(2)
        .collect::<Vec<_>>()
        .windows(2)
        .find(|pair| pair[0] == flag)
        .map(|pair| pair[1].clone())
}

fn print_help() {
    println!("Usage: cargo run -p quantinfer-xtask -- bench|qif-bench [--qif PATH] [--safetensors PATH] [--gguf PATH] [--tensor NAME] [--qif-tensor NAME] [--safetensors-tensor NAME] [--gguf-tensor NAME]|conformance-synthetic|conformance|tokenizer-golden --tokenizer PATH --golden PATH");
    println!("conformance-synthetic (legacy alias: conformance): synthetic fixtures only; no model downloads or real-model acceptance.");
    println!("Real Qwen3-0.6B acceptance: .github/workflows/model-conformance.yml with model_scope=qwen3-0.6b; see docs/developer-guide/README.md.");
}
