//! Algebraic Stieltjes transforms of limiting random-matrix spectral laws.
//!
//! The convention is `G(z) = ∫ (z - x)⁻¹ dμ(x)`. In particular `Im G(z) < 0`
//! when `Im z > 0`. The physical branch is the analytic germ at infinity
//! with `z G(z) → 1`, continued off the support of the law. A residual may
//! vanish on other branches; this module does not solve for or select roots.

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::Expr;
use thiserror::Error;

/// Largest product length, bounding the exponent in exact residual evaluation.
pub const MAX_GINIBRE_FACTORS: u32 = 64;

/// A limiting spectral probability law with validated exact parameters.
#[derive(Clone, Debug)]
pub struct SpectralLaw(Law);

/// Invalid parameters for an exact spectral law.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum SpectralLawError {
    #[error("semicircle variance must be a nonnegative rational")]
    InvalidVariance,
    #[error("Marchenko–Pastur aspect ratio must be a nonnegative rational")]
    InvalidAspectRatio,
    #[error("free-Poisson rate must be a nonnegative rational")]
    InvalidRate,
    #[error("free-Poisson jump size must be a nonnegative rational")]
    InvalidJump,
    #[error("Ginibre product has {requested} factors; limit is {MAX_GINIBRE_FACTORS}")]
    TooManyGinibreFactors { requested: u32 },
}

impl SpectralLaw {
    /// Centered Wigner semicircle of variance `variance`. It is the limiting
    /// eigenvalue law of the `n × n` Gaussian orthogonal ensemble with
    /// off-diagonal variance `variance/n` and diagonal variance `2*variance/n`.
    /// Zero variance gives a point mass at zero.
    ///
    /// # Errors
    /// Returns [`SpectralLawError::InvalidVariance`] for a negative or malformed rational.
    pub fn semicircle(variance: BigRational) -> Result<Self, SpectralLawError> {
        let variance = nonnegative(variance).ok_or(SpectralLawError::InvalidVariance)?;
        Ok(Self(Law::Semicircle { variance }))
    }

    /// Unit-mean Marchenko–Pastur law for `X Xᵀ / n`, where the `p × n` matrix
    /// `X` has independent standard real Gaussian entries and `p, n → ∞`
    /// with `p/n → aspect`. At aspect zero the law is a point mass at one.
    /// For `aspect > 1` there is an atom of mass `1 - 1/aspect` at zero.
    ///
    /// # Errors
    /// Returns [`SpectralLawError::InvalidAspectRatio`] for a negative or malformed rational.
    pub fn marchenko_pastur(aspect: BigRational) -> Result<Self, SpectralLawError> {
        let jump = nonnegative(aspect).ok_or(SpectralLawError::InvalidAspectRatio)?;
        Ok(Self(Law::FreePoisson {
            mean: BigRational::one(),
            jump,
        }))
    }

    /// Free-Poisson law with free cumulants `κ_j = rate × jump^j` for `j ≥ 1`.
    /// The mean is `rate × jump`, not generally one. For a positive jump the
    /// atom at zero has mass `max(1 - rate, 0)`. Zero rate or jump gives
    /// a point mass at zero.
    ///
    /// # Errors
    /// Returns [`SpectralLawError::InvalidRate`] or [`SpectralLawError::InvalidJump`]
    /// for a negative or malformed rational.
    pub fn free_poisson(rate: BigRational, jump: BigRational) -> Result<Self, SpectralLawError> {
        let rate = nonnegative(rate).ok_or(SpectralLawError::InvalidRate)?;
        let jump = nonnegative(jump).ok_or(SpectralLawError::InvalidJump)?;
        let mean = &rate * &jump;
        let jump = if rate.is_zero() {
            BigRational::zero()
        } else {
            jump
        };
        Ok(Self(Law::FreePoisson { mean, jump }))
    }

    /// Limiting law of squared singular values of a fixed number of independent
    /// square `n × n` complex Ginibre matrices as `n → ∞`, with centered
    /// circular Gaussian entries normalized by `E[|X_ij|²] = 1/n`.
    /// One factor gives aspect-one Marchenko–Pastur; the empty product is the
    /// identity, with all mass at one.
    ///
    /// # Errors
    /// Returns [`SpectralLawError::TooManyGinibreFactors`] above [`MAX_GINIBRE_FACTORS`].
    pub fn ginibre_product(factors: u32) -> Result<Self, SpectralLawError> {
        if factors > MAX_GINIBRE_FACTORS {
            return Err(SpectralLawError::TooManyGinibreFactors { requested: factors });
        }
        Ok(Self(Law::GinibreProduct(factors)))
    }

    /// Constructs a residual `P(z, g)` that vanishes for `g = G(z)` off the
    /// support. Pass distinct symbols to construct the polynomial over the
    /// rationals, or expressions to substitute their values. Conditions already
    /// on the provided expressions are preserved by the expression constructors.
    ///
    /// Writing `u = zg - 1`, the residuals are `u - variance*g²` for
    /// semicircle, `u - g(1 + aspect*u)` for Marchenko–Pastur,
    /// `u - jump*g(rate + u)` for nondegenerate free Poisson, and
    /// `u - g(zg)^k` for `k` Ginibre factors (the zeroth power is constant).
    ///
    /// For `t = 1/z` and `M(t) = z G(z)`, the residual has a unique analytic
    /// germ with `M(0) = 1`: at `t = 0` it reduces to `M - 1`. The residual
    /// itself does not impose that branch.
    pub fn stieltjes_residual(&self, z: &Expr, g: &Expr) -> Expr {
        let zg = Expr::mul([z.clone(), g.clone()]);
        let balance = Expr::add([zg.clone(), Expr::integer(-1)]);
        let correction = match &self.0 {
            Law::Semicircle { variance } => Expr::mul([
                Expr::from_normalized_rational(variance.clone()),
                g.clone(),
                g.clone(),
            ]),
            Law::FreePoisson { mean, jump } => Expr::mul([
                g.clone(),
                Expr::add([
                    Expr::from_normalized_rational(mean.clone()),
                    Expr::mul([
                        Expr::from_normalized_rational(jump.clone()),
                        balance.clone(),
                    ]),
                ]),
            ]),
            Law::GinibreProduct(0) => g.clone(),
            Law::GinibreProduct(factors) => Expr::mul([
                g.clone(),
                Expr::pow(zg, *factors).expect("a positive integer power is defined"),
            ]),
        };
        Expr::add([balance, Expr::mul([Expr::integer(-1), correction])])
    }
}

#[derive(Clone, Debug)]
enum Law {
    Semicircle {
        variance: BigRational,
    },
    FreePoisson {
        mean: BigRational,
        jump: BigRational,
    },
    GinibreProduct(u32),
}

fn nonnegative(value: BigRational) -> Option<BigRational> {
    let (numerator, denominator) = value.into_raw();
    if denominator.is_zero() {
        return None;
    }
    let value = BigRational::new(numerator, denominator);
    (!value.is_negative()).then_some(value)
}

#[cfg(test)]
mod tests;
