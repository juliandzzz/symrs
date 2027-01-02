//! Exact rational torsion by Nagell–Lutz enumeration and Mazur’s order bound.

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::factorization::{FactorizationOutcome, factor_univariate_polynomial};
use symrs_algebra::rational::univariate::UniPolynomial;
use symrs_core::Symbol;

use super::model::WeierstrassChange;
use super::{RationalPoint, WeierstrassCurve, rational};
use crate::certification::certified_factors;
use crate::{AntError, Result};

/// The complete rational torsion subgroup, with points on the input model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TorsionSubgroup {
    points: Vec<RationalPoint>,
    factors: [usize; 2],
}

impl TorsionSubgroup {
    /// Every point of the subgroup, starting with infinity.
    pub fn points(&self) -> &[RationalPoint] {
        &self.points
    }

    /// Nontrivial invariant factors, in divisibility order.
    pub fn invariant_factors(&self) -> &[usize] {
        match self.factors {
            [1, 1] => &[],
            [1, _] => &self.factors[1..],
            _ => &self.factors,
        }
    }
}

/// Bounds the number of nonnegative ordinates in the Nagell–Lutz search.
#[derive(Clone, Copy, Debug)]
pub struct TorsionLimits {
    max_y_candidates: usize,
}

impl Default for TorsionLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl TorsionLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_y_candidates: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_y_candidates(mut self, count: usize) -> Self {
        self.max_y_candidates = count;
        self
    }
}

impl WeierstrassCurve {
    /// Returns only the rational torsion points, starting with infinity.
    ///
    /// # Errors
    /// Propagates any error from [`Self::torsion_subgroup`].
    pub fn torsion_points(&self, limits: TorsionLimits) -> Result<Vec<RationalPoint>> {
        Ok(self.torsion_subgroup(limits)?.points)
    }

    /// Enumerates the entire rational torsion subgroup and determines its invariant factors.
    ///
    /// Nagell–Lutz restricts the search on a short integral equation to integer
    /// points with ordinate zero or ordinate square dividing its discriminant/16.
    /// Candidate orders are tested through Mazur’s bound of 12.
    ///
    /// # Errors
    /// Returns a typed error if either factorization or candidate enumeration
    /// exceeds its supported bounds; no partial subgroup is returned.
    pub fn torsion_subgroup(&self, limits: TorsionLimits) -> Result<TorsionSubgroup> {
        let (integral, denominator) = self.integral_equation();
        let inv = integral.invariants();
        // x_short = 36*x_integral + 3*b₂; y_short = 108*(2*y_integral + a₁*x_integral + a₃).
        let short = Self::from_normalized([
            rational(0),
            rational(0),
            rational(0),
            -&inv.c4 * BigInt::from(27),
            -&inv.c6 * BigInt::from(54),
        ]);
        let change = WeierstrassChange::between(
            self.coefficients(),
            short.coefficients(),
            &self.invariants().b2,
            &short.invariants().b2,
            BigRational::new(BigInt::one(), denominator * 6_u32),
        );
        let delta_over_16 = short.invariants().discriminant.numer().magnitude() >> 4_usize;
        let unsigned_y = ordinates(delta_over_16, limits)?;
        let mut points = vec![RationalPoint::Infinity];
        let mut full_two_torsion = false;
        let symbol = Symbol::new("x");
        for y in unsigned_y {
            symrs_core::check_cancelled()?;
            let y = BigRational::from_integer(BigInt::from(y));
            let polynomial = UniPolynomial::from_coefficients([
                &short.coefficients()[4] - y.pow(2),
                short.coefficients()[3].clone(),
                rational(0),
                rational(1),
            ]);
            let roots = integer_roots(&polynomial, &symbol)?;
            let order_two = y.is_zero();
            full_two_torsion |= order_two && roots.len() == 3;
            for x in roots {
                let p = RationalPoint::Affine { x, y: y.clone() };
                if order_two || short.is_torsion_on_short_model(&p) {
                    points.push(change.to_old(&p));
                    if !order_two {
                        points.push(change.to_old(&short.negate_point(&p)));
                    }
                }
            }
        }
        // Mazur: only the noncyclic groups have three nonidentity points of order two.
        let order = points.len();
        let factors = if full_two_torsion {
            [2, order / 2]
        } else {
            [1, order]
        };
        Ok(TorsionSubgroup { points, factors })
    }

    fn is_torsion_on_short_model(&self, point: &RationalPoint) -> bool {
        let mut multiple = point.clone();
        for _ in 2..=12 {
            multiple = self.add_points(&multiple, point);
            match &multiple {
                RationalPoint::Infinity => return true,
                RationalPoint::Affine { x, y } if !x.is_integer() || !y.is_integer() => {
                    return false;
                }
                _ => {}
            }
        }
        false
    }
}

fn ordinates(delta: BigUint, limits: TorsionLimits) -> Result<Vec<BigUint>> {
    let factors = certified_factors(&delta)?;
    let count = factors
        .iter()
        .try_fold(1_usize, |count, (_, exponent)| {
            count.checked_mul(usize::try_from(exponent / 2 + 1).ok()?)
        })
        .and_then(|count| count.checked_add(1))
        .filter(|&count| count <= limits.max_y_candidates)
        .ok_or(AntError::ResourceLimit("Nagell–Lutz ordinate candidates"))?;
    let mut ordinates = Vec::new();
    ordinates
        .try_reserve_exact(count)
        .map_err(|_| AntError::ResourceLimit("Nagell–Lutz ordinate allocation"))?;
    ordinates.push(BigUint::zero());
    ordinates.push(BigUint::one());
    for (p, exponent) in factors {
        let first = ordinates.len();
        let mut power = BigUint::one();
        for _ in 0..(exponent / 2) {
            power *= &p;
            for i in 1..first {
                symrs_core::check_cancelled()?;
                ordinates.push(&ordinates[i] * &power);
            }
        }
    }
    Ok(ordinates)
}

pub(super) fn integer_roots(poly: &UniPolynomial, symbol: &Symbol) -> Result<Vec<BigRational>> {
    let factorization = factor_univariate_polynomial(&poly.to_polynomial(symbol))
        .map_err(|_| AntError::Arithmetic("elliptic two-torsion cubic factorization invariant"))?;
    let complete = match factorization {
        FactorizationOutcome::Complete(complete) => complete,
        FactorizationOutcome::ResourceExhausted(_) => {
            return Err(AntError::ResourceLimit(
                "elliptic two-torsion cubic factorization",
            ));
        }
        _ => unreachable!("monic univariate cubic is supported"),
    };
    let mut roots = Vec::new();
    for factor in complete.factors() {
        let factor = UniPolynomial::from_polynomial(factor.polynomial(), symbol, 3)
            .expect("factors of a univariate cubic are univariate of degree at most three");
        if factor.degree() == Some(1) && factor[0].is_integer() {
            roots.push(-&factor[0]);
        }
    }
    Ok(roots)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elliptic::CurveArithmeticLimits;

    #[test]
    fn finds_all_five_torsion_points_on_11a1() {
        let e = WeierstrassCurve::from_integers([0, -1, 1, -10, -20]).unwrap();
        let p = RationalPoint::Affine {
            x: rational(5),
            y: rational(5),
        };
        let subgroup = e.torsion_subgroup(TorsionLimits::default()).unwrap();
        let torsion = subgroup.points();
        assert_eq!(torsion.len(), 5);
        assert_eq!(subgroup.invariant_factors(), [5]);
        for k in 0..5 {
            assert!(
                torsion.contains(
                    &e.multiply(&p, &k.into(), CurveArithmeticLimits::default())
                        .unwrap()
                )
            );
        }
        assert!(matches!(
            e.torsion_points(TorsionLimits::default().with_max_y_candidates(1)),
            Err(AntError::ResourceLimit(_))
        ));
    }

    #[test]
    fn distinguishes_full_two_torsion_and_infinite_order() {
        let curve = WeierstrassCurve::from_integers([0, 5, 0, 4, 0]).unwrap();
        let subgroup = curve.torsion_subgroup(TorsionLimits::default()).unwrap();
        let points = subgroup.points();
        assert_eq!(points.len(), 8);
        assert_eq!(subgroup.invariant_factors(), [2, 4]);
        for x in [-4, -1, 0] {
            assert!(points.contains(&RationalPoint::Affine {
                x: rational(x),
                y: rational(0)
            }));
        }
        let rank_one = WeierstrassCurve::from_integers([0, 0, 1, -1, 0]).unwrap();
        let subgroup = rank_one.torsion_subgroup(TorsionLimits::default()).unwrap();
        assert_eq!(subgroup.points(), [RationalPoint::Infinity]);
        assert!(subgroup.invariant_factors().is_empty());
    }
}
