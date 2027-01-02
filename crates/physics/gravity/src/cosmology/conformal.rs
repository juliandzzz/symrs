//! Constant bulk `λφ³/3!` potential for a conformally coupled scalar in de Sitter.
//! This is distinct from a cubic coupling constant in the *rescaled* field.

use symrs::math::{PolylogError, polylog};
use symrs::{ln, pi};
use symrs_core::{ExactConstant, Expr, ExprError, rat};
use thiserror::Error;

/// Coefficients in `log Ψ[χ₀] = −Σψₙ χ₀ⁿ/n!`, with χ=aφ, a=−1/(Hη), H>0,
/// and positive wavenumbers in the Bunch–Davies state. The action contains
/// `−∫√−g λφ³/3!`; there is no independent quartic vertex.
#[derive(Debug, Clone)]
pub struct BulkConformalCubic {
    vertex: Expr,
}

#[derive(Debug, Error)]
pub enum ConformalError {
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Polylogarithm(#[from] PolylogError),
}

impl BulkConformalCubic {
    pub fn new(coupling: &Expr, hubble: &Expr) -> Result<Self, ExprError> {
        Ok(Self {
            vertex: coupling.div(hubble)?,
        })
    }

    /// Exact vertex strength `λ/H` multiplying the bulk time dependence.
    pub const fn vertex_strength(&self) -> &Expr {
        &self.vertex
    }

    /// Renormalized ψ₃ in a scheme subtracting the late-time imaginary local
    /// phase. `i ∫_ε^∞ exp(−iEt) dt/t = π/2 − i[γ + log(Eε)] + o(1)`.
    /// Changing the positive subtraction momentum μ changes only that phase.
    pub fn psi3(
        &self,
        momenta: [&Expr; 3],
        subtraction_momentum: &Expr,
    ) -> Result<Expr, ExprError> {
        let total = Expr::add(momenta.map(Expr::clone));
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        Ok(&self.vertex * (rat(1, 2)? * pi() - i * ln(total.div(subtraction_momentum)?)))
    }

    /// Finite tree exchange for a single partition. `s` is the magnitude of the
    /// internal **vector** sum, `A` and `B` are the two sums of external magnitudes.
    /// Sum over the three partitions for identical fields. Physical A,B>0 and
    /// `0 ≤ s ≤ min(A,B)` put the dilogarithms on their real principal branches.
    ///
    /// In Euclidean time each vertex carries `iλ/(Hz)`. Integrating the conformal
    /// propagator against the two `1/z` weights amounts to integrating its
    /// rational seed `1/[(A+B)(A+s)(B+s)]` over A and B from their given values
    /// to infinity. The total-energy singularity is now a branch, **not** a
    /// simple pole. Differentiating in both vertex energies recovers the seed.
    pub fn psi4_exchange_channel(
        &self,
        left: [&Expr; 2],
        right: [&Expr; 2],
        s: &Expr,
    ) -> Result<Expr, ConformalError> {
        let a = left[0] + left[1];
        let b = right[0] + right[1];
        let integral = if s.is_zero() {
            ln(1 + b.div(&a)?).div(&b)? + ln(1 + a.div(&b)?).div(&a)?
        } else {
            // The final integration uses t=(v−s)/(v+s), giving (1/2s) ∫ᵧ¹
            // [log(1−xt)−log(1−t)] dt/t.
            let x = (&a - s).div(&(&a + s))?;
            let y = (&b - s).div(&(&b + s))?;
            let value =
                rat(1, 6)? * pi() * pi() + polylog(2, &x * &y)? - polylog(2, x)? - polylog(2, y)?;
            value.div(&(2 * s))?
        };
        Ok(&self.vertex * &self.vertex * integral)
    }
}
