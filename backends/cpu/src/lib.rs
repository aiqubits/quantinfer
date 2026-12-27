//! Reference CPU kernels implemented without a vendor runtime dependency.

#![forbid(unsafe_code)]

mod backend;
mod config;
mod k_blocks;
mod matmul;
mod parallel;
#[cfg(feature = "simd")]
mod prefill;

pub use config::{CpuIsa, CpuKernelInfo, CpuRuntimeConfig, CpuScalar};

#[cfg(test)]
mod tests;
