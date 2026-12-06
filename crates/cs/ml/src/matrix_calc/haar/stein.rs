use std::collections::HashSet;

use num_rational::BigRational;
use symrs::{Expr, SymbolicExprMatrix, differentiate, pi};

use super::{HaarError, require_nonnegative};

/// Returns `variance * div Φ`, replacing the pairing integrand under expectation.
///
/// For a centered real Gaussian matrix `ξ` with independent entries of common
/// variance `v`, `E[⟨ξ, Φ(ξ)⟩_F] = E[v div Φ(ξ)]`. The divergence sums
/// `∂Φᵢⱼ/∂ξᵢⱼ`; it is not the ordinary trace of the matrix-valued derivative.
/// `coordinates` contains distinct scalar symbols, and `field` contains the
/// corresponding matrix components of `Φ`. `v` cannot depend on `ξ`.
///
/// This is an integration-by-parts rewrite, not a pointwise equality or a
/// Gaussian integrator. The caller must ensure weak differentiability and
/// Gaussian integrability of the pairing and coordinate derivatives. At `v=0`
/// the same equality holds for a field defined and differentiable at zero.
pub fn gaussian_stein_integrand(
    coordinates: &SymbolicExprMatrix,
    field: &SymbolicExprMatrix,
    variance: &Expr,
) -> Result<Expr, HaarError> {
    if coordinates.shape() != field.shape() {
        return Err(HaarError::SteinShape {
            coordinates: coordinates.shape(),
            field: field.shape(),
        });
    }
    let variance = require_nonnegative(variance.clone(), HaarError::InvalidVariance)?;
    let variance_parameters: HashSet<_> = variance.free_symbols_iter().collect();
    let mut differentiated = Vec::new();
    let mut symbols = HashSet::new();
    for row in 0..coordinates.rows() {
        for col in 0..coordinates.columns() {
            let coordinate = coordinates.entry(row, col)?;
            let symbol = coordinate
                .as_symbol()
                .ok_or(HaarError::InvalidCoordinate(row, col))?;
            if !symbols.insert(symbol.clone()) {
                return Err(HaarError::DuplicateCoordinate(row, col));
            }
            if variance_parameters.contains(symbol) {
                return Err(HaarError::DependentVariance);
            }
            differentiated.push(differentiate(&field.entry(row, col)?, symbol)?);
        }
    }
    let result = variance * Expr::add(differentiated);
    Ok(result.with_conditions(
        coordinates
            .domain_conditions()
            .iter()
            .chain(field.domain_conditions())
            .cloned(),
    ))
}

/// The asymptotic square-Gaussian quarter-circle ratio `E[s²] / E[s]²`.
///
/// For a square centered i.i.d. Gaussian matrix scaled by `1/√n`, the empirical
/// singular-value law converges to `√(4−s²)/π` on `[0, 2]`. Their squares have the
/// unit-mean aspect-one Marchenko–Pastur law, so `E[s²] = 1`. Integrating
/// `s √(4−s²)/π` with `t = 4−s²` gives `E[s] = 2³/(3π)`.
/// The ratio is scale-invariant, and is the inverse squared mean-to-RMS ratio.
pub fn gaussian_quarter_circle_efficiency() -> Expr {
    let inverse_mean_over_pi = BigRational::new(3.into(), 2_i32.pow(3).into());
    Expr::from_normalized_rational(inverse_mean_over_pi.pow(2))
        * Expr::pow(pi(), 2).expect("squaring pi is defined")
}
