//! Point-mass PM and adiabatic quadrupolar tidal scattering.

use num_rational::BigRational;
use num_traits::{One, Signed};
use symrs_core::{ExactConstant, Expr, ExprError, ExprView, rat};
use thiserror::Error;

use super::{eob_real_energy_per_m, sqrt_exact};

/// Known physical-domain violations or an undefined exact expression.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum ScatteringError {
    /// The relative Lorentz factor must exceed one.
    #[error("unbound timelike scattering requires gamma > 1")]
    RelativeLorentzFactor,
    /// The symmetric mass ratio is in `[0, 1/4]`, including the probe limit.
    #[error("the symmetric mass ratio must be in [0, 1/4]")]
    SymmetricMassRatio,
    /// Impact parameter is a strictly positive magnitude.
    #[error("the impact parameter must be positive")]
    ImpactParameter,
    /// Angular momentum is a strictly positive magnitude.
    #[error("the reduced angular momentum must be positive")]
    AngularMomentum,
    /// A root or inverse could not be constructed.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Point-mass contributions to the **full** deflection angle, in radians.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PointMassScattering {
    /// `O(G)` at fixed physical impact parameter and incoming energy.
    pub one_pm: Expr,
    /// `O(G²)` at fixed physical impact parameter and incoming energy.
    pub two_pm: Expr,
}

/// Leading conservative corrections to the **full** angle, in radians.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuadrupolarTidalScattering {
    /// Response to the electric quadrupole operator.
    pub electric: Expr,
    /// Response to the magnetic quadrupole operator.
    pub magnetic: Expr,
}

/// Invariants of unbound massive two-body scattering (or its probe limit).
///
/// `gamma = -u1·u2` is the relative Lorentz factor, and
/// `Gamma = H_real/M = sqrt(1 + 2 nu (gamma - 1))` is the c.m. energy factor.
/// `p_inf = sqrt(gamma² - 1)` is the reduced *effective* momentum. The physical
/// c.m. momentum is `P_inf = mu p_inf/Gamma`, so `j = (b/(GM)) p_inf/Gamma`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScatteringKinematics {
    p_inf_sq: Expr,
    p_inf: Expr,
    real_energy_factor: Expr,
}

impl ScatteringKinematics {
    /// Build kinematics at fixed `gamma > 1` and `0 <= nu <= 1/4`.
    /// Checks these bounds for rational inputs; symbolic inputs are formal and
    /// must obey the same conditions when evaluated.
    pub fn new(gamma: &Expr, nu: &Expr) -> Result<Self, ScatteringError> {
        if let ExprView::Rational(value) = gamma.view()
            && value <= &BigRational::one()
        {
            return Err(ScatteringError::RelativeLorentzFactor);
        }
        if let ExprView::Rational(value) = nu.view()
            && (value.is_negative() || value > &BigRational::new(1.into(), 4.into()))
        {
            return Err(ScatteringError::SymmetricMassRatio);
        }
        let p_inf_sq = (gamma - 1) * (gamma + 1);
        Ok(Self {
            p_inf: sqrt_exact(p_inf_sq.clone())?,
            p_inf_sq,
            real_energy_factor: eob_real_energy_per_m(nu, gamma)?,
        })
    }

    /// Exact asymptotic c.m. momentum divided by `mu`, not `p_inf`.
    pub fn cm_momentum_per_mu(&self) -> Result<Expr, ExprError> {
        self.p_inf.div(&self.real_energy_factor)
    }

    /// Convert a positive physical `b/(GM)` to `j = |J|/(G M mu)`.
    pub fn angular_momentum(&self, b_over_gm: &Expr) -> Result<Expr, ScatteringError> {
        if is_nonpositive_rational(b_over_gm) {
            return Err(ScatteringError::ImpactParameter);
        }
        Ok(b_over_gm * self.cm_momentum_per_mu()?)
    }

    /// Convert positive `j = |J|/(G M mu)` to the physical `b/(GM)`.
    pub fn impact_parameter_over_gm(&self, j: &Expr) -> Result<Expr, ScatteringError> {
        if is_nonpositive_rational(j) {
            return Err(ScatteringError::AngularMomentum);
        }
        Ok((j * &self.real_energy_factor).div(&self.p_inf)?)
    }

    /// Conservative point-mass scattering through 2PM at fixed `gamma` and `j`.
    ///
    /// The coefficients are exact at arbitrary incoming speed; no expansion
    /// in `gamma - 1` is used. See [Damour](https://arxiv.org/abs/1710.10599),
    /// Eqs. (2.18)–(2.20), based on Westpfahl's 2PM result. Those equations
    /// express the *half* angle; the two terms returned here include the factor of two.
    pub fn point_mass_at_j(&self, j: &Expr) -> Result<PointMassScattering, ScatteringError> {
        let inv_j = inverse_angular_momentum(j)?;
        Ok(PointMassScattering {
            one_pm: (2 * (1 + 2 * &self.p_inf_sq) * &inv_j).div(&self.p_inf)?,
            two_pm: self
                .schwarzschild_2pm_angle(&inv_j)?
                .div(&self.real_energy_factor)?,
        })
    }

    /// Conservative point-mass scattering through 2PM at physical `b/(GM)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symrs_core::{int, rat};
    /// use symrs_gravity::pn_eft::dynamics::ScatteringKinematics;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let probe = ScatteringKinematics::new(&rat(5, 4)?, &int(0))?;
    /// assert_eq!(probe.angular_momentum(&int(8))?, int(6));
    /// assert_eq!(probe.point_mass_at_b(&int(8))?.one_pm, rat(17, 18)?);
    /// # Ok(())
    /// # }
    /// ```
    pub fn point_mass_at_b(
        &self,
        b_over_gm: &Expr,
    ) -> Result<PointMassScattering, ScatteringError> {
        self.point_mass_at_j(&self.angular_momentum(b_over_gm)?)
    }

    /// Post-Schwarzschild 2PM effective mass-shell deformation `Q/mu² = u² q₂`.
    ///
    /// Here `u = GM/R` with Schwarzschild areal radius `R`. In the energy gauge of
    /// [Damour](https://arxiv.org/abs/1710.10599), Eqs. (4.3), (5.7), (5.12),
    /// `q₂ = (3/2)(5 gamma² − 1)(1 − 1/Gamma)`. At this order the reduced
    /// Schwarzschild energy in the coefficient can be replaced by its asymptotic
    /// value `gamma`. In the squared effective Hamiltonian the term is multiplied
    /// by `A_Schw = 1 − 2u`, not added directly to `H_eff/mu`.
    ///
    /// This is a separate PM energy gauge, not a term to add to the PN-matched
    /// EOB potentials. The strict 2PN metric alone cannot encode scattering at
    /// arbitrary incoming speed.
    pub fn eob_mass_shell_correction_2pm(&self, u: &Expr) -> Result<Expr, ExprError> {
        Ok(u * u * self.eob_q2()?)
    }

    /// Full `O(G²)` EOB scattering angle at `j`, including the mass-shell term.
    ///
    /// At fixed `gamma`, the deformation gives `δp_r = −u² q₂/(2 p_r,0)`
    /// to 2PM, with `p_r,0 = sqrt(p_inf² − j²u²)`. In the doubled radial action
    /// the factors `u²` and `dR/(GM) = −du/u²` cancel, so
    /// `δI_r = −q₂ ∫_0^(p_inf/j) du/p_r,0 = −π q₂/(2j)` (substitute
    /// `u = (p_inf/j) sin θ`). Then `δχ = −∂_j δI_r = −π q₂/(2j²)`.
    /// Adding this to the Schwarzschild full angle yields its 2PM part divided
    /// by `Gamma`, as in [`Self::point_mass_at_j`]. There is no 1PM correction.
    /// This is the full-angle form of Damour's Eqs. (5.5)–(5.6).
    pub fn eob_point_mass_2pm_at_j(&self, j: &Expr) -> Result<Expr, ScatteringError> {
        let inv_j = inverse_angular_momentum(j)?;
        let schwarzschild = self.schwarzschild_2pm_angle(&inv_j)?;
        let deformation = rat(-1, 2)?
            * Expr::exact_constant(ExactConstant::Pi)
            * self.eob_q2()?
            * &inv_j
            * &inv_j;
        Ok(schwarzschild + deformation)
    }

    /// Leading (linear in response, `O(G²)` at fixed dimensional coefficients)
    /// adiabatic quadrupolar tide at physical `b/(GM)`, exact in relative speed.
    ///
    /// Normalize each body's action as `∫dτ [(λ_E/4) E_ab E^ab + (2 λ_B/3) B_ab B^ab]`,
    /// with `E_ab = C_{aµbν} u^µ u^ν` and `B_ab = (*C)_{aµbν} u^µ u^ν` the
    /// electric and left-dual magnetic tensors for the body's four-velocity.
    /// Equivalently, `H_ab = 2 B_ab` and the magnetic action is
    /// `λ_B H_ab H^ab/6`. The `weighted_*` inputs are dimensionless sums
    /// `G[(m2/m1) λ_1 + (m1/m2) λ_2]/(GM)^5` for each response separately.
    ///
    /// On the unperturbed straight worldline, put `y = τ p_inf/b`,
    /// `s = p_inf²`. Boost the static field of the companion along the incident
    /// velocity. In units `(G m_companion/b³)²`, the squared magnetic tensor is
    /// `18 s (y² + 1 + s)/(1 + y²)^5`; the electric square exceeds it by
    /// the static Weyl invariant `6/(1 + y²)^3`. Integrating over `τ` yields
    /// the kernels `F_B` and `F_E` below. The reduced radial action is
    /// `[weighted_electric F_E/4 + 2 weighted_magnetic F_B/3] (GM/b)^5`.
    /// Its negative `j` derivative at fixed energy multiplies each term by
    /// `5/j`, since `b` is proportional to `j` at that energy. See
    /// [Bini, Damour and Geralico](https://arxiv.org/abs/2001.00352),
    /// Eqs. (2.21), (3.4), (3.8), (4.39) and (6.2).
    pub fn quadrupolar_tides_at_b(
        &self,
        b_over_gm: &Expr,
        weighted_electric: &Expr,
        weighted_magnetic: &Expr,
    ) -> Result<QuadrupolarTidalScattering, ScatteringError> {
        let j = self.angular_momentum(b_over_gm)?;
        let pi = Expr::exact_constant(ExactConstant::Pi);
        let f_b = rat(45, 64)? * &pi * &self.p_inf * (8 + 7 * &self.p_inf_sq);
        let f_e = &f_b + (rat(9, 4)? * pi).div(&self.p_inf)?;
        let minus_derivative = (5 * b_over_gm.pow_i64(-5)?).div(&j)?;
        Ok(QuadrupolarTidalScattering {
            electric: &minus_derivative * rat(1, 4)? * weighted_electric * f_e,
            magnetic: minus_derivative * rat(2, 3)? * weighted_magnetic * f_b,
        })
    }

    fn schwarzschild_2pm_angle(&self, inv_j: &Expr) -> Result<Expr, ExprError> {
        Ok(rat(3, 4)?
            * Expr::exact_constant(ExactConstant::Pi)
            * (4 + 5 * &self.p_inf_sq)
            * inv_j
            * inv_j)
    }

    fn eob_q2(&self) -> Result<Expr, ExprError> {
        Ok(rat(3, 2)? * (4 + 5 * &self.p_inf_sq) * (1 - self.real_energy_factor.pow_i64(-1)?))
    }
}

fn inverse_angular_momentum(j: &Expr) -> Result<Expr, ScatteringError> {
    if is_nonpositive_rational(j) {
        return Err(ScatteringError::AngularMomentum);
    }
    Ok(j.pow_i64(-1)?)
}

fn is_nonpositive_rational(expr: &Expr) -> bool {
    matches!(expr.view(), ExprView::Rational(value) if !value.is_positive())
}
