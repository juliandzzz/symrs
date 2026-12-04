//! Exact ray-transfer matrices and Gaussian beam propagation.
//!
//! Rays use height and the paraxial angle in radians, not the index-weighted
//! angle. The Gaussian parameter is the upper-half-plane convention, with
//! a waist at `q = i z_R` and forward propagation increasing `Re(q)`.

use num_traits::Signed;
use symrs::math::calculus::REAL_POSITIVE_DOMAIN_PREDICATE;
use symrs_core::{DomainCondition, Expr, ExprError};
use thiserror::Error;

/// A row-major ray-transfer matrix `[[A, B], [C, D]]` with real entries.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AbcdMatrix([[Expr; 2]; 2]);

/// A geometrical paraxial ray in a single transverse plane.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Ray {
    /// Signed transverse height measured from the optical axis.
    pub height: Expr,
    /// Signed paraxial angle from the optical axis, in radians.
    pub angle: Expr,
}

/// A Gaussian beam parameter `q = x + i y`, where `x` and `y` are real and `y > 0`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GaussianQ {
    real: Expr,
    imaginary: Expr,
}

/// Reasons why a paraxial element or beam transformation is undefined.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum ParaxialError {
    /// A finite Gaussian beam requires positive imaginary part.
    #[error("Gaussian q must have positive imaginary part")]
    NonPositiveImaginaryPart,
    /// The matrix must preserve the upper half-plane.
    #[error("Gaussian q propagation requires a positive ABCD determinant")]
    NonPositiveDeterminant,
    /// A focal length or a propagation denominator was zero.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

impl AbcdMatrix {
    /// Constructs a matrix from real-valued expressions in row-major order.
    pub const fn new(entries: [[Expr; 2]; 2]) -> Self {
        Self(entries)
    }

    /// Borrows the matrix entries in row-major order.
    pub const fn entries(&self) -> &[[Expr; 2]; 2] {
        &self.0
    }

    /// Translation by a signed distance in a homogeneous medium.
    pub fn free_space(distance: impl Into<Expr>) -> Self {
        Self::new([[1.into(), distance.into()], [0.into(), 1.into()]])
    }

    /// A thin lens with a signed focal length, positive for a converging lens.
    ///
    /// # Errors
    /// Returns an expression error for a zero focal length. A symbolic focal
    /// length retains a nonzero condition.
    pub fn thin_lens(focal_length: impl Into<Expr>) -> Result<Self, ParaxialError> {
        let power = Expr::integer(-1).div(&focal_length.into())?;
        Ok(Self::new([[1.into(), 0.into()], [power, 1.into()]]))
    }

    /// Returns the matrix of the system that applies `self` and then `next`.
    #[must_use]
    pub fn then(&self, next: &Self) -> Self {
        Self::new(std::array::from_fn(|r| {
            std::array::from_fn(|c| &next.0[r][0] * &self.0[0][c] + &next.0[r][1] * &self.0[1][c])
        }))
    }

    /// Returns `A D - B C`.
    pub fn determinant(&self) -> Expr {
        let [[a, b], [c, d]] = self.entries();
        a * d - b * c
    }

    /// Applies this matrix to the ray as a column vector.
    pub fn propagate_ray(&self, ray: &Ray) -> Ray {
        let [[a, b], [c, d]] = self.entries();
        Ray {
            height: a * &ray.height + b * &ray.angle,
            angle: c * &ray.height + d * &ray.angle,
        }
    }

    /// Applies `q ↦ (A q + B) / (C q + D)`.
    ///
    /// The matrix must have positive determinant. A symbolic determinant
    /// contributes a positivity condition to both result components.
    ///
    /// # Errors
    /// Returns an error for a known nonpositive determinant or zero denominator.
    pub fn propagate_q(&self, q: &GaussianQ) -> Result<GaussianQ, ParaxialError> {
        let det = require_positive(self.determinant(), ParaxialError::NonPositiveDeterminant)?;
        let [[a, b], [c, d]] = self.entries();
        let (x, y) = q.parts();
        let u = a * x + b;
        let v = a * y;
        let s = c * x + d;
        let t = c * y;
        let norm = &s * &s + &t * &t;
        let real = (&u * &s + &v * &t)
            .div(&norm)?
            .with_conditions(det.domain_conditions().iter().cloned());
        let imaginary = (det * y).div(&norm)?;
        Ok(GaussianQ { real, imaginary })
    }
}

impl GaussianQ {
    /// Constructs a Gaussian parameter from its real and imaginary parts.
    ///
    /// A symbolic imaginary part contributes a real positivity condition to
    /// that part. The caller supplies a real-valued expression for `real`.
    ///
    /// # Errors
    /// Returns [`ParaxialError::NonPositiveImaginaryPart`] if the imaginary part
    /// is a nonpositive rational.
    pub fn new(real: impl Into<Expr>, imaginary: impl Into<Expr>) -> Result<Self, ParaxialError> {
        Ok(Self {
            real: real.into(),
            imaginary: require_positive(imaginary.into(), ParaxialError::NonPositiveImaginaryPart)?,
        })
    }

    /// Borrows the real and imaginary parts, in that order.
    pub const fn parts(&self) -> (&Expr, &Expr) {
        (&self.real, &self.imaginary)
    }
}

fn require_positive(value: Expr, error: ParaxialError) -> Result<Expr, ParaxialError> {
    match value.as_rational() {
        Some(rational) if !rational.is_positive() => Err(error),
        Some(_) => Ok(value),
        None => Ok(value.with_domain_condition(DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [value.clone()],
        ))),
    }
}

#[cfg(test)]
mod tests;
