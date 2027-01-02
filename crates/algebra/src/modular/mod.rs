mod black_box;
pub mod extension;
pub(crate) mod ff_kernel;
pub mod finite_field;
pub mod half_gcd;
pub mod modular_arithmetic;
pub mod modular_coprime;
pub mod multivariate_reconstruct;
pub mod number_theory;
pub mod padic;
mod reconstruction;
pub mod structured_coprime;
pub mod trace_vm;
mod zp64;

pub use black_box::{BlackBoxEvalError, ModularBlackBox, reconstruct_modular};
pub use ff_kernel::{KernelError, KernelResult};
pub(crate) use reconstruction::{CrtPrimeStep, WangReconstruction, interpolate_rational_adaptive};
pub use reconstruction::{
    crt_bigint, crt_merge, reconstruct_rational, reconstruct_univariate_rational_zp64,
};
pub(crate) use zp64::large_prime_fields;
pub use zp64::{PrimePool, Zp64, large_primes};
