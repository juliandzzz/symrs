//! Exact multi-parameter Pfaffian systems and exact rational path pullback.
//!
//! A [`MultiParameterDifferentialEquation`] stores one square coefficient
//! matrix `A_k(lambda, eps)` per flow parameter with the column-vector
//! convention `dI = sum_k A_k I dlambda_k`.  Compatibility requires
//! `d_i A_j - d_j A_i + A_j A_i - A_i A_j = 0`: differentiating
//! `dI = A I` gives `d(dI) = (dA - A∧A) I`, so `dA = A∧A` for a column
//! vector.  In components `A∧A = sum_{i<j} [A_i, A_j] dlambda_i∧dlambda_j`,
//! while `dA = sum_{i<j} (d_i A_j - d_j A_i) dlambda_i∧dlambda_j`, hence
//! `d_i A_j - d_j A_i = A_i A_j - A_j A_i` and the residual above vanishes.
//! The opposite sign belongs to the row-vector convention `dI = I A` and is
//! incompatible with the column transport of [`super::DifferentialEquationSystem`].
//!
//! A [`ParameterPath`] is a piecewise complex-rational curve.  Every
//! coordinate is an exact pair of real rational functions of the segment
//! coordinate `t`; [`MultiParameterDifferentialEquation::pullback_along_segment`]
//! substitutes that curve exactly into the Pfaffian system and applies the
//! chain rule.  No floating point enters the pullback.  Complex coordinates
//! are Gaussian rational functions, and a real coefficient `N/D` is evaluated
//! through the exact conjugate quotient
//! `(N_re + i N_im)/(D_re + i D_im) = ((N_re D_re + N_im D_im) +
//! i (N_im D_re - N_re D_im))/(D_re^2 + D_im^2)`.

mod gaussian;
mod path;
mod system;

pub use gaussian::ComplexRational;
pub use path::{ParameterPath, PathSegment};
pub use system::MultiParameterDifferentialEquation;

use rayon::prelude::*;

use super::FlowError;

/// Local path coordinate symbol.
const PATH_PARAMETER: &str = "t";

/// The canonical local path coordinate.
fn path_parameter() -> symrs_algebra::Symbol {
    symrs_algebra::Symbol::new(PATH_PARAMETER)
}

/// Runs `map` over `items` in order, in parallel when requested and worthwhile.
pub(super) fn parallel_map<T, U>(
    items: &[T],
    threads: usize,
    map: impl Fn(&T) -> Result<U, FlowError> + Sync + Send,
) -> Result<Vec<U>, FlowError>
where
    T: Sync,
    U: Send,
{
    if threads == 1 || items.len() < 2 {
        return items.iter().map(map).collect();
    }
    let map = &map;
    let run = || items.par_iter().map(map).collect::<Vec<_>>();
    let ordered = if threads > 1 {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|error| {
                FlowError::InvalidInput(format!("cannot build flow worker pool: {error}"))
            })?;
        pool.install(run)
    } else {
        run()
    };
    ordered.into_iter().collect()
}

#[cfg(test)]
mod tests;
