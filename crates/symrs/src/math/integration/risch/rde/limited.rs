//! Limited integration over Q(x) and projection through primitive towers.

use super::super::hermite;
use super::super::polynomial::{base_coordinates, fraction, monomial, scalar};
use crate::{RationalFunction as Function, Symbol};
use num_rational::BigRational;

use super::super::{DifferentialTower, Result, RischError};

/// Finds `y` in Q(x) and rational constants `c` with `target = Dy + Σ cᵢ termsᵢ`.
/// Returns `None` exactly when the normal remainders are inconsistent.
pub fn limited_integrate(
    variable: &Symbol,
    target: &Function,
    terms: &[Function],
) -> Result<Option<(Function, Vec<BigRational>)>> {
    let tower = DifferentialTower::new(variable.clone());
    let mut parts = Vec::new();
    for term in terms.iter().chain([target]) {
        symrs_core::check_cancelled()?;
        tower.validate(term)?;
        let reduced = hermite::reduce(&tower, 0, term, &Function::zero())?;
        let mut primitive = reduced.rational;
        for (degree, coefficient) in reduced.modes {
            primitive = primitive.add(&monomial(
                variable,
                degree + 1,
                &coefficient.div(&scalar(degree + 1))?,
            )?)?;
        }
        let remainder = fraction(&reduced.normal_numerator, &reduced.normal_denominator)?;
        parts.push((primitive, remainder));
    }
    let (mut y, remainder) = parts.pop().expect("target included");
    let columns: Vec<_> = parts.iter().map(|(_, r)| r).collect();
    let Some(constants) = base_coordinates(&columns, &remainder, variable)? else {
        return Ok(None);
    };
    let mut rhs = target.clone();
    for (((primitive, _), term), coefficient) in parts.iter().zip(terms).zip(&constants) {
        let constant = Function::from_rational(coefficient.clone());
        y = y.sub(&primitive.mul(&constant)?)?;
        rhs = rhs.sub(&term.mul(&constant)?)?;
    }
    if tower.derive(&y)? != rhs {
        return Err(RischError::Invariant("limited integral mismatch"));
    }
    Ok(Some((y, constants)))
}
