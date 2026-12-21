//! Reference CPU kernels implemented without a vendor runtime dependency.

#![forbid(unsafe_code)]

mod backend;
mod config;
mod k_blocks;
mod matmul;
mod parallel;

pub use config::{CpuAttentionKernelInfo, CpuIsa, CpuKernelInfo, CpuRuntimeConfig, CpuScalar};

#[cfg(test)]
mod tests;
