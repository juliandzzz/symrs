//! Equal-time in-in correlators from the probability measure `|Ψ[φ]|²`.
//! These connected tree results suppress the spatial momentum delta function
//! and assume a single real scalar with zero tadpole. Only `Re ψₙ` enters; an
//! imaginary local boundary phase drops out. Loops require further contractions.

use symrs_core::{Expr, ExprError};

/// Boundary contraction joining two cubic vertices in one momentum partition.
pub struct BoundaryExchange<'a> {
    pub left_cubic_real: &'a Expr,
    pub right_cubic_real: &'a Expr,
    pub internal_power: &'a Expr,
}

/// Inverse Gaussian kernel: P(k) = 1/(2 Re ψ₂(k)). Normalizability needs Re ψ₂>0.
pub fn power_spectrum(quadratic_real: &Expr) -> Result<Expr, ExprError> {
    (2 * quadratic_real).pow_i64(-1)
}

/// Tree bispectrum in the convention `log Ψ=−Σψₙφⁿ/n!`.
pub fn connected_bispectrum(external_power: [&Expr; 3], cubic_real: &Expr) -> Expr {
    -2 * cubic_real * Expr::mul(external_power.map(Expr::clone))
}

/// Tree trispectrum. Supply the complete `Re ψ₄` (including bulk exchange and
/// any contact) and **one** boundary contraction per allowed channel. The
/// boundary contractions are additional to the bulk-exchange part of ψ₄, and
/// arise by expanding the two cubic vertices in `|Ψ|²` to second order.
pub fn connected_trispectrum<'a>(
    external_power: [&Expr; 4],
    quartic_real: &Expr,
    exchanges: impl IntoIterator<Item = BoundaryExchange<'a>>,
) -> Expr {
    let exchange = Expr::add(exchanges.into_iter().map(|channel| {
        4 * channel.left_cubic_real * channel.right_cubic_real * channel.internal_power
    }));
    Expr::mul(external_power.map(Expr::clone)) * (exchange - 2 * quartic_real)
}
