//! Sufficient orthant sign certificates from exposed Newton faces.

use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use symrs::Polynomial;
use symrs::solvers::homotopy::{HomotopyError, newton_polytope};
use symrs::solvers::polyhedra::PolyhedronLimits;
use symrs_algebra::Monomial;
use symrs_core::check_cancelled;

use crate::Result;

use super::DeterminantSign;

/// Try to certify the sign of a critical polynomial on the entire open
/// positive orthant. Opposite exposed signs imply a positive zero by continuity.
/// `None` means inconclusive, not absence of a root: an interior term can
/// change the sign even when all vertex coefficients agree. This test does
/// not impose any steady-state, conservation or rate constraints.
pub fn orthant_sign(
    polynomial: &Polynomial,
    limits: PolyhedronLimits,
) -> Result<Option<DeterminantSign>> {
    check_cancelled()?;
    if let Some(sign) = coefficient_sign(polynomial) {
        return Ok(Some(sign));
    }
    Ok(opposite_faces(polynomial, limits)?.then_some(DeterminantSign::ChangesSign))
}

pub(crate) fn coefficient_sign(polynomial: &Polynomial) -> Option<DeterminantSign> {
    if polynomial.is_zero() {
        Some(DeterminantSign::IdenticallyZero)
    } else if polynomial.terms().all(|(_, c)| c.is_positive()) {
        Some(DeterminantSign::StrictlyPositive)
    } else if polynomial.terms().all(|(_, c)| c.is_negative()) {
        Some(DeterminantSign::StrictlyNegative)
    } else {
        None
    }
}

// Along x_i = t^w_i, divide by the largest power of t and send t to
// infinity. The limit is the sum over ALL terms in the exposed face,
// not just its vertices. A zero limit alone gives no sign information.
pub(super) fn opposite_faces(polynomial: &Polynomial, limits: PolyhedronLimits) -> Result<bool> {
    let mut terms = polynomial.terms();
    let (_, first) = terms.next().expect("mixed coefficients");
    let opposite =
        |value: &BigRational| !value.is_zero() && value.is_positive() != first.is_positive();
    // The lexicographic extremes are exposed; the full face gives p(1,…,1).
    if opposite(terms.next_back().expect("mixed coefficients").1) {
        return Ok(true);
    }
    let mut sum = BigRational::zero();
    for (_, coefficient) in polynomial {
        check_cancelled()?;
        sum += coefficient;
    }
    if opposite(&sum) {
        return Ok(true);
    }
    if polynomial.variables().len() == 1 {
        return Ok(false);
    }

    let support: Vec<_> = polynomial
        .terms()
        .map(|(powers, _)| powers.to_vec())
        .collect();
    let hull = newton_polytope(&support, limits)?;
    for vertex in hull.points() {
        check_cancelled()?;
        let powers = vertex
            .iter()
            .map(|q| q.to_u32().expect("a vertex belongs to the support"))
            .collect();
        if opposite(&polynomial.terms[&Monomial(powers)]) {
            return Ok(true);
        }
    }
    let facets = hull.to_h(limits).map_err(HomotopyError::from)?;
    for face in facets.inequalities() {
        let mut sum = BigRational::zero();
        for (powers, coefficient) in polynomial {
            check_cancelled()?;
            let weight: BigRational = powers
                .iter()
                .zip(face.normal())
                .filter(|(p, _)| **p != 0)
                .map(|(&p, w)| w * BigRational::from_integer(p.into()))
                .sum();
            if &weight == face.bound() {
                sum += coefficient;
            }
        }
        if opposite(&sum) {
            return Ok(true);
        }
    }
    Ok(false)
}
