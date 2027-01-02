//! Exact Newton polygons and Hensel lifts by root valuation.

use num_bigint::BigInt;
use num_rational::{BigRational, Ratio};
use num_traits::Zero;
use symrs_algebra::modular::finite_field::{FiniteFieldPolynomial, MAX_FINITE_FIELD_DEGREE};
use symrs_algebra::polynomial::NewtonPolygon as Hull;

use super::{Padic, PadicField, canonical, exponent, remove_prime, residue_error};
use crate::{AntError, Result};

/// The lower convex hull of the nonzero integer coefficient valuation points.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NewtonPolygon {
    vertices: Vec<(usize, u64)>,
    segments: Vec<NewtonSegment>,
}

impl NewtonPolygon {
    /// Returns `(degree, valuation)` vertices in increasing degree order.
    /// The first degree is the multiplicity of the exactly zero root.
    #[must_use]
    pub fn vertices(&self) -> &[(usize, u64)] {
        &self.vertices
    }

    /// Iterates over maximal segments in increasing degree order.
    pub fn segments(&self) -> impl ExactSizeIterator<Item = NewtonSegment> + '_ {
        self.segments.iter().copied()
    }

    fn from_points(points: impl IntoIterator<Item = (usize, u64)>) -> Result<Self> {
        let hull = Hull::from_integer_points(points)?;
        let vertices: Vec<_> = hull
            .vertices()
            .iter()
            .map(|(degree, valuation)| {
                (
                    usize::try_from(degree).expect("input degree"),
                    u64::try_from(valuation.numer()).expect("input valuation"),
                )
            })
            .collect();
        let segments = vertices
            .windows(2)
            .zip(hull.segments())
            .map(|(pair, segment)| {
                let weight = segment.root_valuation();
                NewtonSegment {
                    start: pair[0],
                    end: pair[1],
                    width: usize::try_from(segment.multiplicity()).expect("degree difference"),
                    valuation: Ratio::new_raw(
                        i128::try_from(weight.numer()).expect("difference of two u64 valuations"),
                        i128::try_from(weight.denom()).expect("degree difference"),
                    ),
                }
            })
            .collect();
        Ok(Self { vertices, segments })
    }
}

/// A maximal segment of a lower Newton polygon.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NewtonSegment {
    start: (usize, u64),
    end: (usize, u64),
    width: usize,
    valuation: Ratio<i128>,
}

impl NewtonSegment {
    /// Returns the left `(degree, valuation)` endpoint.
    #[must_use]
    pub const fn start(self) -> (usize, u64) {
        self.start
    }

    /// Returns the right `(degree, valuation)` endpoint.
    #[must_use]
    pub const fn end(self) -> (usize, u64) {
        self.end
    }

    /// Returns the number of roots with this segment’s valuation, counted with multiplicity.
    #[must_use]
    pub const fn multiplicity(self) -> usize {
        self.width
    }

    /// Returns the negative slope, the common valuation of these roots in an algebraic closure.
    #[must_use]
    pub fn root_valuation(self) -> BigRational {
        BigRational::new_raw(
            (*self.valuation.numer()).into(),
            (*self.valuation.denom()).into(),
        )
    }
}

impl PadicField {
    /// Builds the exact lower Newton polygon of an integer polynomial.
    /// Coefficients are in ascending degree order; exact zero coefficients are omitted.
    ///
    /// # Errors
    ///
    /// Rejects the zero polynomial and inputs outside the work limits.
    pub fn newton_polygon(self, polynomial: &[BigInt]) -> Result<NewtonPolygon> {
        let polynomial = self.polynomial(polynomial)?;
        let prime = BigInt::from(self.prime());
        let points =
            valued_terms(polynomial, &prime).map(|(degree, valuation, _)| (degree, valuation));
        NewtonPolygon::from_points(points)
    }

    /// Lifts the unique monic factor containing all roots of the chosen segment.
    ///
    /// `segment_index` is zero-based in increasing degree order. If the root
    /// valuation is `r` and the segment has width `d`, the normalized factor in
    /// `u = x / p^r` is lifted modulo `p^digits`. Returned coefficients in `x`
    /// are in ascending degree order, with absolute precision `digits + (d-i)r`
    /// for the coefficient of degree `i`. The monic factor need not be irreducible.
    /// For an isolated positive fractional valuation, coefficients are known
    /// to absolute precision `digits`, without scaling the roots.
    ///
    /// # Errors
    ///
    /// Rejects the zero polynomial, absent segments, zero digits and work limit
    /// violations. A fractional valuation is supported when it is positive and
    /// all other nonzero roots have nonpositive valuation.
    pub fn lift_newton_segment(
        self,
        polynomial: &[BigInt],
        segment_index: usize,
        digits: u32,
    ) -> Result<Vec<Padic>> {
        self.check_lift_digits(digits)?;
        let polynomial = self.polynomial(polynomial)?;
        if polynomial.len() > MAX_FINITE_FIELD_DEGREE + 1 {
            return Err(AntError::ResourceLimit(
                "Newton polynomial exceeds the residue-field degree limit",
            ));
        }
        let prime = BigInt::from(self.prime());
        let terms: Vec<_> = valued_terms(polynomial, &prime).collect();
        let polygon = NewtonPolygon::from_points(
            terms
                .iter()
                .map(|&(degree, valuation, _)| (degree, valuation)),
        )?;
        let segment = polygon
            .segments()
            .nth(segment_index)
            .ok_or(AntError::InvalidInput("Newton segment index out of range"))?;
        let width = segment.multiplicity();
        if !segment.valuation.is_integer() {
            let lowest = polygon.vertices()[0].0;
            if segment.valuation > Ratio::zero()
                && segment.start.0 == lowest
                && polygon.vertices().iter().all(|&(_, v)| v >= segment.end.1)
            {
                let normalized =
                    scale_polynomial(polynomial.len(), terms, &prime, segment.end, 0, digits);
                return self.lift_positive_factor(&normalized[lowest..], width, digits);
            }
            return Err(AntError::Unsupported(
                "fractional Newton segment not isolated by reduction modulo p",
            ));
        }
        let root_valuation = segment.valuation.to_integer();
        let offset = exponent(root_valuation * width as i128)?;
        exponent(i128::from(offset) + i128::from(digits))?;

        let scaled = scale_polynomial(
            polynomial.len(),
            terms,
            &prime,
            segment.start,
            root_valuation,
            digits,
        );
        let approximation =
            FiniteFieldPolynomial::from_integer_coefficients(self.residue_field, &scaled)
                .map_err(residue_error)?;
        let leading = approximation.coefficients()[segment.end.0];
        let inverse = self
            .residue_field
            .inverse(leading)
            .expect("Newton right endpoint has nonzero residue");
        let residual: Vec<_> = approximation.coefficients()[segment.start.0..=segment.end.0]
            .iter()
            .map(|&coefficient| self.residue_field.multiply(coefficient, inverse))
            .collect();
        let monic = FiniteFieldPolynomial::from_coefficients(self.residue_field, &residual)
            .map_err(residue_error)?;
        let mut right = vec![0; segment.start.0 + 1];
        right[segment.start.0] = leading;
        let complement = FiniteFieldPolynomial::from_coefficients(self.residue_field, &right)
            .map_err(residue_error)?;
        let (factor, _) = self.lift_pair(&scaled, &monic, &complement, digits)?;
        factor
            .into_iter()
            .enumerate()
            .map(|(degree, coefficient)| {
                let offset = exponent((width - degree) as i128 * root_valuation)?;
                Padic::from_scaled(self.prime(), coefficient, offset, digits)
            })
            .collect()
    }

    fn lift_positive_factor(
        self,
        polynomial: &[BigInt],
        width: usize,
        digits: u32,
    ) -> Result<Vec<Padic>> {
        // Exactly the positive-valuation roots reduce to zero. Their factor
        // is the lift of x^width; the residual complement has nonzero constant.
        let residual =
            FiniteFieldPolynomial::from_integer_coefficients(self.residue_field, polynomial)
                .map_err(residue_error)?;
        let mut monomial = vec![0; width + 1];
        monomial[width] = 1;
        let monic = FiniteFieldPolynomial::from_coefficients(self.residue_field, &monomial)
            .map_err(residue_error)?;
        let complement = FiniteFieldPolynomial::from_coefficients(
            self.residue_field,
            &residual.coefficients()[width..],
        )
        .map_err(residue_error)?;
        let (factor, _) = self.lift_pair(polynomial, &monic, &complement, digits)?;
        factor
            .into_iter()
            .map(|coefficient| Padic::from_scaled(self.prime(), coefficient, 0, digits))
            .collect()
    }
}

fn scale_polynomial(
    length: usize,
    terms: Vec<(usize, u64, BigInt)>,
    prime: &BigInt,
    (left_degree, left_valuation): (usize, u64),
    root_valuation: i128,
    digits: u32,
) -> Vec<BigInt> {
    let modulus = prime.pow(digits);
    let mut scaled = vec![BigInt::ZERO; length];
    for (degree, valuation, unit) in terms {
        let excess = (degree as i128 - left_degree as i128) * root_valuation
            + i128::from(valuation)
            - i128::from(left_valuation);
        if excess < i128::from(digits) {
            let excess =
                u32::try_from(excess).expect("Newton supporting line lies below every point");
            scaled[degree] = canonical(unit * prime.pow(excess), &modulus);
        }
    }
    scaled
}

fn valued_terms<'a>(
    coefficients: &'a [BigInt],
    prime: &'a BigInt,
) -> impl Iterator<Item = (usize, u64, BigInt)> + 'a {
    coefficients
        .iter()
        .enumerate()
        .filter(|(_, value)| !value.is_zero())
        .map(|(degree, value)| {
            let (valuation, unit) = remove_prime(value.clone(), prime);
            (degree, valuation, unit)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lower_hull_preserves_zero_root_multiplicity_and_fractional_slopes() {
        let field = PadicField::new(3).unwrap();
        let poly = [0, 0, 9, 27, 3, 0, 0, 1, 0].map(BigInt::from);
        let polygon = field.newton_polygon(&poly).unwrap();
        assert_eq!(polygon.vertices(), &[(2, 2), (4, 1), (7, 0)]);
        let slopes: Vec<_> = polygon
            .segments()
            .map(NewtonSegment::root_valuation)
            .collect();
        assert_eq!(
            slopes,
            [
                BigRational::new(1.into(), 2.into()),
                BigRational::new(1.into(), 3.into())
            ]
        );
        assert!(matches!(
            field.lift_newton_segment(&poly, 0, 4),
            Err(AntError::Unsupported(_))
        ));
        assert!(matches!(
            field.lift_newton_segment(&poly, 2, 4),
            Err(AntError::InvalidInput(_))
        ));
    }

    #[test]
    fn lifts_isolated_fractional_segment_at_absolute_precision() {
        let field = PadicField::new(2).unwrap();
        let polynomial = [2, -2, -1, 1].map(BigInt::from);
        let with_content_and_zero_root = [0, 16, -16, -8, 8].map(BigInt::from);
        let expected = [-2, 0, 1].map(|n| Padic::from_scaled(2, n.into(), 0, 10).unwrap());
        for polynomial in [&polynomial[..], &with_content_and_zero_root] {
            assert_eq!(
                field.lift_newton_segment(polynomial, 0, 10).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn segment_lift_separates_repeated_residual_roots_and_handles_negative_valuation() {
        let field = PadicField::new(5).unwrap();
        // (x - 5)^2 * (5x - 1): two roots of valuation 1 and one of valuation -1.
        let poly = [-25, 135, -51, 5].map(BigInt::from);
        let polygon = field.newton_polygon(&poly).unwrap();
        assert_eq!(polygon.vertices(), &[(0, 2), (2, 0), (3, 1)]);
        let positive = field.lift_newton_segment(&poly, 0, 6).unwrap();
        let expected = [25, -10, 1]
            .map(BigInt::from)
            .map(BigRational::from_integer);
        for (index, (coefficient, rational)) in positive.iter().zip(expected).enumerate() {
            let precision = 8 - index as i64;
            assert_eq!(coefficient.precision(), Some(precision));
            let actual = field
                .approximate_rational(&rational, 6)
                .unwrap()
                .truncate(precision)
                .unwrap();
            assert_eq!(*coefficient, actual);
        }
        let negative = field.lift_newton_segment(&poly, 1, 6).unwrap();
        assert_eq!(
            negative[0],
            field
                .approximate_rational(&BigRational::new((-1).into(), 5.into()), 6)
                .unwrap()
        );
        assert_eq!(
            negative[1],
            field
                .approximate_rational(&BigRational::from_integer(1.into()), 6)
                .unwrap()
        );
    }
}
