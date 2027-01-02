//! Exact ray-transfer matrices and Gaussian beam propagation.
//!
//! Rays use height and the paraxial angle in radians, not the index-weighted
//! angle. The Gaussian parameter is the upper-half-plane convention, with
//! a waist at `q = i z_R` and forward propagation increasing `Re(q)`.

use num_rational::BigRational;
use num_traits::Signed;
use symrs::math::calculus::REAL_POSITIVE_DOMAIN_PREDICATE;
use symrs::math::{Assumptions, Predicate, PredicateDecision, complex_im};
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

    /// Tests for a unique upper-half-plane round-trip fixed point.
    ///
    /// For real entries this requires `4 det(M) > tr(M)^2`; for unit
    /// determinant it is the usual `|A + D| < 2`. Marginal cavities are
    /// not strictly stable. Returns `Unknown` if the entries are not established
    /// to be real or if the comparison is undecidable under `assumptions`.
    pub fn resonator_stability(&self, assumptions: &Assumptions) -> PredicateDecision {
        self.resonator_gap(assumptions)
            .map_or(PredicateDecision::Unknown, |gap| {
                assumptions.decide(&Predicate::positive(gap))
            })
    }

    /// Returns the unique fixed point with `Im(q) > 0` of a strictly stable
    /// round-trip matrix, or `None` if strict stability is false or unproved.
    ///
    /// # Errors
    /// Propagates an exact expression construction error.
    pub fn resonator_mode(
        &self,
        assumptions: &Assumptions,
    ) -> Result<Option<GaussianQ>, ParaxialError> {
        let Some(gap) = self.resonator_gap(assumptions) else {
            return Ok(None);
        };
        if assumptions.decide(&Predicate::positive(gap.clone())) != PredicateDecision::True {
            return Ok(None);
        }
        let [[a, _], [c, d]] = self.entries();
        let twice_c = 2 * c;
        let real = (a - d).div(&twice_c)?;
        let radicand = gap.div(&(&twice_c * &twice_c))?;
        let imaginary = Expr::pow_rational(radicand, BigRational::new(1.into(), 2.into()))?;
        Ok(Some(GaussianQ { real, imaginary }))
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

    fn resonator_gap(&self, assumptions: &Assumptions) -> Option<Expr> {
        let zero = Expr::integer(0);
        if self.entries().iter().flatten().any(|entry| {
            let imaginary = complex_im(entry, Some(assumptions));
            assumptions.decide(&Predicate::equal(imaginary, zero.clone()))
                != PredicateDecision::True
        }) {
            return None;
        }
        let [[a, _], [_, d]] = self.entries();
        let trace = a + d;
        Some(4 * self.determinant() - &trace * &trace)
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
mod tests {
    use super::*;

    #[test]
    fn ray_propagation_composes_in_travel_order() {
        let ray = Ray {
            height: 1.into(),
            angle: 2.into(),
        };
        let translation = AbcdMatrix::free_space(3);
        let lens = AbcdMatrix::thin_lens(7).expect("nonzero focal length");
        let system = translation.then(&lens);
        let output = system.propagate_ray(&ray);
        assert_eq!(output, lens.propagate_ray(&translation.propagate_ray(&ray)));
        assert_eq!(
            output,
            Ray {
                height: 7.into(),
                angle: 1.into()
            }
        );
        assert_eq!(system.determinant(), 1.into());
    }

    #[test]
    fn free_space_moves_the_waist_parameter_then_a_lens_focuses_it() {
        let translation = AbcdMatrix::free_space(3);
        let lens = AbcdMatrix::thin_lens(3).expect("nonzero focal length");
        let waist = GaussianQ::new(0, 2).expect("positive Rayleigh range");
        let translated = translation.propagate_q(&waist).expect("unit determinant");
        assert_eq!(
            translated,
            GaussianQ::new(3, 2).expect("positive Rayleigh range")
        );
        let focused = lens.propagate_q(&translated).expect("unit determinant");
        assert_eq!(
            focused.parts(),
            (
                &Expr::integer(-3),
                &Expr::rational(9, 2).expect("positive ratio")
            )
        );
        assert_eq!(translation.then(&lens).propagate_q(&waist), Ok(focused));
    }

    #[test]
    fn propagation_supports_positive_nonunit_determinants() {
        let index_step = AbcdMatrix::new([[1.into(), 0.into()], [0.into(), 2.into()]]);
        let incoming = GaussianQ::new(4, 6).expect("positive Rayleigh range");
        assert_eq!(index_step.propagate_q(&incoming), GaussianQ::new(2, 3));
    }

    #[test]
    fn resonator_finds_the_upper_half_plane_fixed_point() {
        let facts = Assumptions::new();
        let fourier = AbcdMatrix::new([[0.into(), 1.into()], [(-1).into(), 0.into()]]);
        assert_eq!(fourier.resonator_stability(&facts), PredicateDecision::True);
        let q = fourier.resonator_mode(&facts).unwrap().unwrap();
        assert_eq!(q, GaussianQ::new(0, 1).unwrap());
        assert_eq!(fourier.propagate_q(&q).unwrap(), q);

        let scaled_shifted = AbcdMatrix::new([[2.into(), 4.into()], [(-2).into(), 0.into()]]);
        let q = scaled_shifted.resonator_mode(&facts).unwrap().unwrap();
        assert_eq!(q.parts().0, &Expr::rational(-1, 2).unwrap());
        let propagated = scaled_shifted.propagate_q(&q).unwrap();
        assert_eq!(propagated, q);

        let marginal = AbcdMatrix::free_space(2);
        assert_eq!(
            marginal.resonator_stability(&facts),
            PredicateDecision::False
        );
        assert!(marginal.resonator_mode(&facts).unwrap().is_none());
        let reflection = AbcdMatrix::new([[1.into(), 0.into()], [0.into(), (-1).into()]]);
        assert_eq!(
            reflection.resonator_stability(&facts),
            PredicateDecision::False
        );
        let unknown = AbcdMatrix::new([[Expr::symbol("x"), 1.into()], [(-1).into(), 0.into()]]);
        assert_eq!(
            unknown.resonator_stability(&facts),
            PredicateDecision::Unknown
        );
        assert!(unknown.resonator_mode(&facts).unwrap().is_none());
        let i = Expr::exact_constant(symrs_core::ExactConstant::ImaginaryUnit);
        let complex = AbcdMatrix::new([[i.clone(), 0.into()], [0.into(), -i]]);
        assert_eq!(
            complex.resonator_stability(&facts),
            PredicateDecision::Unknown
        );
        assert!(complex.resonator_mode(&facts).unwrap().is_none());
        let x = Expr::symbol("x");
        let scaled = AbcdMatrix::new([[0.into(), x.clone()], [-&x, 0.into()]]);
        assert_eq!(
            scaled.resonator_stability(&facts),
            PredicateDecision::Unknown
        );
        let positive_x = facts.with_assumption(Predicate::positive(x), true).unwrap();
        assert_eq!(
            scaled.resonator_stability(&positive_x),
            PredicateDecision::True
        );
    }

    #[test]
    fn propagates_symbolic_q_with_positivity_conditions() {
        let z = Expr::symbol("z");
        let z_r = Expr::symbol("z_R");
        let waist = GaussianQ::new(0, &z_r).expect("symbolic Rayleigh range");
        let translated = AbcdMatrix::free_space(&z)
            .propagate_q(&waist)
            .expect("unit determinant");
        let positive_range =
            DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [z_r.clone()]);
        assert_eq!(
            translated.parts().0,
            &z.with_domain_condition(positive_range.clone())
        );
        assert_eq!(
            translated.parts().1,
            &z_r.with_domain_condition(positive_range)
        );

        let scale = Expr::symbol("n_ratio");
        let index_step = AbcdMatrix::new([[1.into(), 0.into()], [0.into(), scale.clone()]]);
        let result = index_step
            .propagate_q(&translated)
            .expect("symbolic determinant");
        let positive_det = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [scale]);
        assert!(result.parts().0.domain_conditions().contains(&positive_det));
        assert!(result.parts().1.domain_conditions().contains(&positive_det));
    }

    #[test]
    fn rejects_nonphysical_gaussian_inputs_and_zero_focal_length() {
        assert_eq!(
            GaussianQ::new(0, 0),
            Err(ParaxialError::NonPositiveImaginaryPart)
        );
        assert_eq!(
            GaussianQ::new(0, -1),
            Err(ParaxialError::NonPositiveImaginaryPart)
        );
        let waist = GaussianQ::new(0, 1).expect("positive Rayleigh range");
        for d in [0, -1] {
            let matrix = AbcdMatrix::new([[1.into(), 0.into()], [0.into(), d.into()]]);
            assert_eq!(
                matrix.propagate_q(&waist),
                Err(ParaxialError::NonPositiveDeterminant)
            );
        }
        assert!(matches!(
            AbcdMatrix::thin_lens(0),
            Err(ParaxialError::Expression(_))
        ));
    }
}
