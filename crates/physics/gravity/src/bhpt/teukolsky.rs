//! Separated Boyer–Lindquist master equations (Teukolsky, ApJ **185**, 635, 1973).

use crate::SecondOrderOde;
use symrs_core::{ExactConstant, Expr, ExprError, int};
use thiserror::Error;

/// Subextremal Kerr mode with Fourier convention `exp(−iωt + imφ)`. The angular
/// separation constant is A, equal to ℓ(ℓ+1)−s(s+1) at aω=0; the radial constant
/// λ differs from A by `(aω)²−2maω`. Use a in units of length, not dimensionless a/M.
#[derive(Debug, Clone)]
pub struct KerrMode {
    spin: i64,
    m: i32,
    mass: Expr,
    a: Expr,
    omega: Expr,
    angular_eigenvalue: Expr,
}

#[derive(Debug, Error)]
#[error("unsupported Teukolsky spin weight {0}; expected −2 to 2")]
pub struct InvalidSpinWeight(pub i8);

impl KerrMode {
    pub fn new(
        spin: i8,
        m: i32,
        mass: Expr,
        a: Expr,
        omega: Expr,
        angular_eigenvalue: Expr,
    ) -> Result<Self, InvalidSpinWeight> {
        if !(-2..=2).contains(&spin) {
            return Err(InvalidSpinWeight(spin));
        }
        Ok(Self {
            spin: spin.into(),
            m,
            mass,
            a,
            omega,
            angular_eigenvalue,
        })
    }

    /// Type of the **unrescaled** extreme Newman–Penrose component for
    /// this mode (before any Kinnersley tetrad radial prefactors).
    pub fn ghp_type(&self) -> super::ghp::GhpType {
        super::ghp::GhpType::new(2 * self.spin, 0)
    }

    pub fn radial_separation_constant(&self) -> Expr {
        let c = &self.a * &self.omega;
        &self.angular_eigenvalue + &c * &c - 2 * i64::from(self.m) * c
    }

    /// Radial equation for R(r), using Δ⁻ˢ(Δˢ⁺¹ R′)′ as the principal part.
    pub fn radial(&self, r: &Expr) -> Result<SecondOrderOde, ExprError> {
        let is = Expr::exact_constant(ExactConstant::ImaginaryUnit) * self.spin;
        let r2_a2 = r * r + &self.a * &self.a;
        let delta = &r2_a2 - 2 * &self.mass * r;
        let k = r2_a2 * &self.omega - i64::from(self.m) * &self.a;
        let value = (&k * (&k - 2 * &is * (r - &self.mass))).div(&delta)?
            + 4 * is * &self.omega * r
            - self.radial_separation_constant();
        Ok(SecondOrderOde {
            second: delta,
            first: 2 * (self.spin + 1) * (r - &self.mass),
            value,
        })
    }

    /// Angular equation in `u = cos θ`, with regularity required at both poles.
    pub fn angular(&self, u: &Expr) -> Result<SecondOrderOde, ExprError> {
        let one_minus_u2 = 1 - u * u;
        let cu = &self.a * &self.omega * u;
        let m_plus_su = int(i64::from(self.m)) + self.spin * u;
        let value = &cu * &cu - 2 * self.spin * &cu + self.spin + &self.angular_eigenvalue
            - (&m_plus_su * &m_plus_su).div(&one_minus_u2)?;
        Ok(SecondOrderOde {
            second: one_minus_u2,
            first: -2 * u,
            value,
        })
    }
}
