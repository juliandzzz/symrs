//! Schwarzschild master potentials and the Chandrasekhar intertwiner
//! (Chandrasekhar, *The Mathematical Theory of Black Holes*, ch. 4).

use symrs::math::{DifferentiationError, RationalFunctionError};
use symrs::{RationalFunction, differentiate};
use symrs_core::{ExactConstant, Expr, ExprError, Symbol, rat};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum PotentialError {
    #[error("the mass and angular label must be independent of radial coordinate {0}")]
    RadiusInParameter(String),
    #[error("Regge–Wheeler spin must be 0, 1 or 2, got {0}")]
    InvalidSpin(u8),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    RationalField(#[from] RationalFunctionError),
}

/// `D = ∂/∂r_* + W` maps axial solutions into polar solutions. Its inverse on a
/// frequency eigenspace is `D†/(ω²−β)`; the algebraically special frequency
/// `ω²=β` is not covered by this argument. Both ends have the same limit W₀ of W.
#[derive(Debug, Clone)]
pub struct DarbouxPair {
    pub regge_wheeler: Expr,
    pub zerilli: Expr,
    pub superpotential: Expr,
    pub beta: Expr,
    asymptote: Expr,
    lapse: Expr,
    radius: Symbol,
}

/// `V = (1−2M/r)[ℓ(ℓ+1)/r² + 2M(1−s²)/r³]`; physical modes have ℓ ≥ s.
pub fn regge_wheeler(r: &Expr, mass: &Expr, ell: &Expr, spin: u8) -> Result<Expr, PotentialError> {
    if spin > 2 {
        return Err(PotentialError::InvalidSpin(spin));
    }
    let spin = i64::from(spin);
    Ok(lapse(r, mass)?
        * ((ell * (ell + 1)).div(&(r * r))? + (2 * (1 - spin * spin) * mass).div(&(r * r * r))?))
}

/// Even-parity gravitational potential, ℓ ≥ 2 and M > 0.
pub fn zerilli(r: &Expr, mass: &Expr, ell: &Expr) -> Result<Expr, ExprError> {
    let n = angular_parameter(ell)?;
    let d = &n * r + 3 * mass;
    let nr = &n * r;
    let top = 2
        * ((&n + 1) * &nr * &nr * r
            + 3 * mass * &nr * &nr
            + 9 * mass * mass * &nr
            + 9 * mass * mass * mass);
    Ok(lapse(r, mass)? * top.div(&(r * r * r * &d * &d))?)
}

impl DarbouxPair {
    /// Mass and multipole are held constant in the tortoise derivative. The exterior
    /// problem has `r > 2M`, `M > 0`, and integer `ℓ ≥ 2`.
    pub fn new(radius: Symbol, mass: &Expr, ell: &Expr) -> Result<Self, PotentialError> {
        if mass.contains_symbol(&radius) || ell.contains_symbol(&radius) {
            return Err(PotentialError::RadiusInParameter(radius.name().to_owned()));
        }
        let r = Expr::symbol(radius.name());
        let lapse = lapse(&r, mass)?;
        let n = angular_parameter(ell)?;
        let asymptote = (&n * (&n + 1)).div(&(3 * mass))?;
        let superpotential = &asymptote + (3 * mass * &lapse).div(&(&r * (&n * &r + 3 * mass)))?;
        Ok(Self {
            regge_wheeler: regge_wheeler(&r, mass, ell, 2)?,
            zerilli: zerilli(&r, mass, ell)?,
            beta: -(&asymptote * &asymptote),
            superpotential,
            asymptote,
            lapse,
            radius,
        })
    }

    /// Polar solution from an axial solution and its **tortoise** derivative.
    pub fn axial_to_polar(&self, axial: &Expr, axial_star_prime: &Expr) -> Expr {
        axial_star_prime + &self.superpotential * axial
    }

    /// Inverse on a frequency eigenspace; undefined at the algebraically special
    /// eigenvalue ω²=β where the intertwiner can have a kernel.
    pub fn polar_to_axial(
        &self,
        polar: &Expr,
        polar_star_prime: &Expr,
        omega_squared: &Expr,
    ) -> Result<Expr, ExprError> {
        (&self.superpotential * polar - polar_star_prime).div(&(omega_squared - &self.beta))
    }

    /// Independently differentiate W and check both potential identities in Q(r,M,ℓ).
    /// This is a rational-function certificate on the common nonsingular domain.
    pub fn certify(&self) -> Result<bool, PotentialError> {
        let derivative = &self.lapse * differentiate(&self.superpotential, &self.radius)?;
        let common = &self.superpotential * &self.superpotential + &self.beta;
        for residual in [
            &common - &derivative - &self.regge_wheeler,
            &common + &derivative - &self.zerilli,
        ] {
            if !RationalFunction::from_expr_algebraic(&residual)?.is_zero() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// For incidence from infinity, `R_polar/R_axial=(W₀+iω)/(W₀−iω)`;
    /// its modulus is one for real ω, whereas the transmission amplitude is unchanged.
    pub fn reflection_phase(&self, omega: &Expr) -> Result<Expr, ExprError> {
        let iw = Expr::exact_constant(ExactConstant::ImaginaryUnit) * omega;
        (&self.asymptote + &iw).div(&(&self.asymptote - iw))
    }
}

fn lapse(r: &Expr, mass: &Expr) -> Result<Expr, ExprError> {
    Ok(1 - (2 * mass).div(r)?)
}

fn angular_parameter(ell: &Expr) -> Result<Expr, ExprError> {
    Ok(rat(1, 2)? * (ell - 1) * (ell + 2))
}
