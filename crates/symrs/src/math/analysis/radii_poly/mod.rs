//! Certified radii-polynomial checks for fixed points and polynomial differential equations.

pub(crate) mod chebyshev;
mod finite;
mod ivp;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::ball::{Error, RealBall, Result};
use symrs_algebra::high_precision::BinaryPrecision;

pub use chebyshev::{ChebyshevPolynomial, WeightedL1Space};
pub use finite::{FiniteRootCertificate, certify_finite_fixed_point};
pub use ivp::{ChebyshevIvpCertificate, certify_polynomial_ivp};

/// Bounds for `p(r) = Y₀ + (Z₀ + Z₁ - 1) r + sum_{k >= 2} Z_k r^k`.
///
/// For a fixed-point conclusion, the caller must independently establish
/// `||T(c) - c|| <= upper(Y₀)` and a uniform bound
/// `||DT(x)|| <= upper(Z₀) + upper(Z₁) + sum_{k >= 2} upper(Z_k) r^(k-1)`
/// for **every** `x` in the closed radius-`r` ball around `c` in a real
/// Banach space. Use the same norm for the displacement, ball, and operator
/// norm. The map must be continuously Fréchet differentiable on a neighborhood
/// of that ball. A bound only at `c`, on a finite truncation, or on samples
/// does not meet the contract.
///
/// Strict negativity then proves that `T` contracts the ball into itself and
/// has a unique fixed point there. The scalar check does not establish its
/// own premises or that a fixed point solves some other equation. The concrete
/// certifiers in this module establish both.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RadiiPolynomialBounds {
    /// Nonnegative displacement bound.
    pub y0: RealBall,
    /// First nonnegative contribution to the radius-independent derivative bound.
    pub z0: RealBall,
    /// Second nonnegative contribution to the radius-independent derivative bound.
    pub z1: RealBall,
    /// Nonnegative higher-order coefficients: `z2[j]` bounds the term in `r^(j+2)`.
    pub z2: Vec<RealBall>,
}

impl RadiiPolynomialBounds {
    /// Verifies strict negativity using the exact endpoint enclosure of `p(r)`.
    ///
    /// Returns [`Error::Domain`] for a nonpositive radius or a bound ball with a
    /// negative endpoint; returns [`Error::NoCertificate`] if the enclosure
    /// does not prove `p(r) < 0` (including equality).
    pub fn certify(&self, radius: &BigRational) -> Result<RadiiPolynomialCertificate> {
        validate_radius(radius)?;
        let bounds = [&self.y0, &self.z0, &self.z1].into_iter().chain(&self.z2);
        let mut precision = self.y0.precision();
        for bound in bounds {
            if bound.lower().is_negative() {
                return Err(Error::Domain(
                    "radii polynomial bound balls must be nonnegative",
                ));
            }
            if bound.precision().bits() < precision.bits() {
                precision = bound.precision();
            }
        }
        let q_lower = self.derivative_endpoint(radius, RealBall::lower);
        let q_upper = self.derivative_endpoint(radius, RealBall::upper);
        let displacement_upper = self.y0.upper();
        let value = RealBall::from_bounds(
            self.y0.lower() + radius * (q_lower - BigRational::one()),
            &displacement_upper + radius * (&q_upper - BigRational::one()),
            precision,
        )?;
        if !value.is_strictly_negative() {
            return Err(Error::NoCertificate);
        }
        Ok(RadiiPolynomialCertificate {
            radius: radius.clone(),
            displacement_upper,
            contraction_upper: q_upper,
            value,
        })
    }

    fn from_exact(
        displacement_upper: &BigRational,
        derivative_upper: &[BigRational],
        precision: BinaryPrecision,
    ) -> Self {
        let ball = |cap: &BigRational| RealBall::from_rational(cap, precision);
        let zero = RealBall::zero(precision);
        let (z1, z2) = match derivative_upper.split_first() {
            Some((constant, tail)) => (ball(constant), tail.iter().map(ball).collect()),
            None => (zero.clone(), Vec::new()),
        };
        Self {
            y0: ball(displacement_upper),
            z0: zero,
            z1,
            z2,
        }
    }

    // The full derivative majorant is uniform in the whole proof ball, and
    // all powers of its positive radius are nonnegative.
    fn derivative_endpoint(
        &self,
        radius: &BigRational,
        endpoint: fn(&RealBall) -> BigRational,
    ) -> BigRational {
        let tail = self
            .z2
            .iter()
            .rev()
            .fold(BigRational::zero(), |acc, bound| {
                (acc + endpoint(bound)) * radius
            });
        endpoint(&self.z0) + endpoint(&self.z1) + tail
    }
}

/// A numerical witness of strict radii-polynomial negativity at a positive radius.
///
/// Used alone, this witness implies a fixed point only under the majorant
/// contract of [`RadiiPolynomialBounds`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RadiiPolynomialCertificate {
    radius: BigRational,
    displacement_upper: BigRational,
    contraction_upper: BigRational,
    value: RealBall,
}

impl RadiiPolynomialCertificate {
    /// Radius `r` in the norm of the proof.
    pub fn radius(&self) -> &BigRational {
        &self.radius
    }

    /// Upper bound `Y₀` on `||T(c) - c||`.
    pub fn displacement_upper(&self) -> &BigRational {
        &self.displacement_upper
    }

    /// Upper bound `q < 1` on the Lipschitz constant on the proof ball.
    pub fn contraction_upper(&self) -> &BigRational {
        &self.contraction_upper
    }

    /// The strictly negative enclosure of `p(r)` used in the proof.
    pub fn polynomial_at_radius(&self) -> &RealBall {
        &self.value
    }
}

fn validate_radius(radius: &BigRational) -> Result<()> {
    if !radius.is_positive() {
        return Err(Error::Domain("certification radius must be positive"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radii_polynomial_uses_all_terms_and_requires_strict_negativity() {
        let precision = BinaryPrecision::new(64).unwrap();
        let quarter = BigRational::new(1.into(), 4.into());
        let half = &quarter + &quarter;
        let quarter_ball = RealBall::from_rational(&quarter, precision);
        let mut p = RadiiPolynomialBounds {
            y0: quarter_ball.clone(),
            z0: RealBall::zero(precision),
            z1: quarter_ball.clone(),
            z2: vec![quarter_ball.clone(), quarter_ball],
        };
        let proof = p.certify(&half).unwrap();
        assert_eq!(
            proof.contraction_upper(),
            &BigRational::new(7.into(), 16.into())
        );
        assert_eq!(
            proof.polynomial_at_radius().upper(),
            BigRational::new((-1).into(), 32.into())
        );
        assert!(p.certify(&quarter).is_err());
        assert!(matches!(
            p.certify(&BigRational::zero()),
            Err(Error::Domain(_))
        ));

        p.z1 = RealBall::zero(precision);
        p.z2.clear();
        assert_eq!(p.certify(&quarter), Err(Error::NoCertificate));
        p.y0 = RealBall::from_bounds(BigRational::zero(), half.clone(), precision).unwrap();
        assert_eq!(p.certify(&half), Err(Error::NoCertificate));
        p.z0 = RealBall::from_rational(&-quarter, precision);
        assert!(matches!(p.certify(&half), Err(Error::Domain(_))));
    }
}
