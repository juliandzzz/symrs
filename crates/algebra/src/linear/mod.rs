pub mod matrix;
mod modular_solve;
pub mod normal_forms;
pub mod sparse_matrix;
pub mod sparse_zp64;

pub use modular_solve::{
    ModularSolveLimits, solve_sparse_rational_modular, solve_sparse_rational_modular_with_limits,
    solve_sparse_rational_modular_with_primes,
};
