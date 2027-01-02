//! Exact width limits and execution-cost models for neural networks.
//!
//! Each submodule states the architecture, limit, or execution convention under
//! which its result holds.

pub mod exponents;
pub mod flash_attention;
pub mod kernels;
pub mod roofline;

#[cfg(test)]
mod tests;
