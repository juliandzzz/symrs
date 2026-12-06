//! Exact perturbation theory and few-body gravity in geometrized units (`G = c = 1`,
//! except where a coupling is explicitly supplied). Domain guards belong to the
//! underlying symbolic expressions; mode and normalization conventions are documented
//! at each physics entry point.

pub mod bhpt;
pub mod cosmology;
pub mod pn_eft;

use symrs_core::Expr;

/// Coefficients of `a(x) y″ + b(x) y′ + c(x) y = 0`, without dividing through
/// by the leading coefficient (so a singular point is still recognizable).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SecondOrderOde {
    pub second: Expr,
    pub first: Expr,
    pub value: Expr,
}

impl SecondOrderOde {
    /// Left-hand side evaluated on the value, slope and curvature of a trial field.
    pub fn residual(&self, value: &Expr, first: &Expr, second: &Expr) -> Expr {
        &self.second * second + &self.first * first + &self.value * value
    }
}
