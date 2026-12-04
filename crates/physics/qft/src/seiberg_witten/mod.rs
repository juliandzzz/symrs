//! Exact weak-coupling data for pure four-dimensional N=2 gauge theory.
//!
//! The SU(2) curve is `y² = (x − u)(x² − Λ⁴)`, with electric eigenvalues
//! `(a, −a)` and `a ~ √u`. Its instanton parameter is `q = Λ⁴/4`. The
//! geometric dual period is oriented so that `da_D/da ~ (i/π) log(8u/Λ²)`;
//! the Nekrasov-normalized instanton prepotential is `4πi` times the
//! instanton part of the geometric primitive `∫ a_D da`.

mod curve;
mod nekrasov;

pub use curve::{Su2Curve, Su2Periods, su2_mirror_map, su2_periods, su2_prepotential};
pub use nekrasov::{
    NekrasovError, NekrasovWeight, nekrasov_fixed_points, nekrasov_partition_function,
    nekrasov_sw_limit,
};

#[cfg(test)]
mod tests;
