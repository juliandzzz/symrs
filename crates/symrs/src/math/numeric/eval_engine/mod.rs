//! Compilation, interpretation and native code generation for evaluation.

mod batch;
pub mod codegen;
pub use codegen::DomainCheckPolicy;
pub mod execute;
pub mod high_prec;
pub mod ir;
pub mod jet;
#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    any(target_os = "macos", target_os = "linux")
))]
mod jit;
pub mod native;
pub mod numeric;
mod power;
#[cfg(test)]
mod special_tests;
pub mod stage;
pub use power::PowerBranch;
pub use precision::NumericError;
mod precision;
