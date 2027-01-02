//! Bilateral Mano–Suzuki–Takasugi recurrence, gr-qc/9603020, Eqs. (2.7)–(2.10).

use symrs_core::{ExactConstant, Expr, int};

use super::{KerrMode, ResponseError};
use crate::bhpt::spectrum::RadialCoefficients;

impl KerrMode {
    /// The exact MST row `αₙ aₙ₊₁ + βₙ aₙ + γₙ aₙ₋₁ = 0`, for **signed** n.
    /// Here `ε = 2Mω`, `ν` is the renormalized angular momentum, and `λ`
    /// is the *radial* separation constant, including `(aω)² − 2maω`.
    /// Symbolic spin carries the subextremal domain. At an exact pole the
    /// individual row is undefined; [`super::mst_nu_series`] clears poles
    /// before doing the low-frequency expansion.
    pub fn mst_coefficients(
        &self,
        n: i64,
        nu: &Expr,
        epsilon: &Expr,
        lambda: &Expr,
    ) -> Result<RadialCoefficients, ResponseError> {
        let t = nu + n;
        let s = -i64::from(self.spin as u32);
        let e2 = epsilon * epsilon;
        let drift = epsilon - i64::from(self.m) * &self.chi;
        let i_kappa = Expr::exact_constant(ExactConstant::ImaginaryUnit) * &self.kappa;
        let coupling = |u: &Expr, sign: i64| {
            let shifted = u + sign * s;
            let numerator = epsilon * (&shifted * &shifted + &e2) * (sign * &i_kappa * u - &drift);
            numerator.div(&(u * (2 * u + sign)))
        };
        let angular = &t * (&t + 1);
        let offset = epsilon * &drift;
        let beta = &angular - lambda - int(s * (s + 1))
            + &e2
            + &offset
            + (offset * (s * s + &e2)).div(&angular)?;
        Ok(RadialCoefficients {
            alpha: self.guard(coupling(&(&t + 1), 1)?),
            beta: self.guard(beta),
            gamma: self.guard(coupling(&t, -1)?),
        })
    }
}
