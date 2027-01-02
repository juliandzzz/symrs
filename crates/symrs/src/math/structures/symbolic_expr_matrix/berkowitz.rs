//! Division-free characteristic coefficients, in descending degree order.

use std::borrow::Cow;
use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;
use symrs_algebra::linear::{
    CanonicalRing, RingContext, charpoly::characteristic_polynomial_sparse_metered,
};
use symrs_algebra::{UniPolynomial, integer_lcm};

use super::SymbolicMatrixError;
use super::field::{FieldRow, FieldWork, PolynomialShears, RationalEntry};
use crate::{RationalFunction, Symbol};

// The trailing block enters every Krylov power. Peel the widest row or
// column first, so that its support occurs only linearly, as in det(A).
pub(super) fn polynomial_determinant(
    rows: &[FieldRow],
    work: &mut FieldWork,
) -> Result<RationalFunction, SymbolicMatrixError> {
    let shears = PolynomialShears::plan(rows, work)?;
    let mut rows = Cow::Borrowed(rows);
    if !shears.is_empty() {
        let mut stored = rows.iter().map(FieldRow::len).sum();
        shears.apply(rows.to_mut(), &mut stored, work)?;
    }
    let rows = rows.as_ref();
    let mut weights = vec![0usize; rows.len()];
    for (i, row) in rows.iter().enumerate() {
        crate::check_cancelled()?;
        for (&j, value) in row {
            let width = value.numerator().term_count();
            weights[i] = weights[i].saturating_add(width);
            weights[j] = weights[j].saturating_add(width);
        }
    }
    if weights.is_sorted_by(|a, b| a >= b) {
        return determinant(rows, &work.fork(), work);
    }
    let mut order: Vec<_> = (0..rows.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(weights[i]));
    let mut position = vec![0; rows.len()];
    for (index, &i) in order.iter().enumerate() {
        position[i] = index;
    }
    let permuted: Vec<_> = order
        .into_iter()
        .map(|i| {
            rows[i]
                .iter()
                .map(|(&j, v)| (position[j], v.clone()))
                .collect()
        })
        .collect();
    determinant(&permuted, &work.fork(), work)
}

pub(super) fn determinant<T: Clone, R: RingContext<T, Error = SymbolicMatrixError>>(
    rows: &[BTreeMap<usize, T>],
    ring: &R,
    work: &mut FieldWork,
) -> Result<T, SymbolicMatrixError> {
    let mut coefficients = coefficients(rows, ring, work, std::convert::identity)?;
    let constant = coefficients.pop().expect("monic characteristic polynomial");
    if rows.len().is_multiple_of(2) {
        Ok(constant)
    } else {
        work.charge(1)?;
        ring.neg(&constant)
    }
}

pub(super) fn characteristic(
    rows: &[FieldRow],
    variable: &Symbol,
    work: &mut FieldWork,
) -> Result<RationalFunction, SymbolicMatrixError> {
    let coefficients = coefficients(rows, &work.fork(), work, std::convert::identity)?;
    let lambda = RationalFunction::variable(variable.clone());
    coefficients
        .into_iter()
        .skip(1)
        .try_fold(RationalFunction::one(), |acc, c| {
            let shifted = work.mul(&acc, &lambda)?;
            if c.is_zero() {
                Ok(shifted)
            } else {
                work.add(&shifted, &c)
            }
        })
}

pub(super) fn rational_characteristic(
    order: usize,
    entries: &[RationalEntry<'_>],
    work: &mut FieldWork,
) -> Result<UniPolynomial, SymbolicMatrixError> {
    // The monic leading term must survive conversion to u32 polynomial exponents.
    u32::try_from(order).map_err(|_| crate::math::RationalFunctionError::ExponentOverflow)?;
    // For B = d A the k-th coefficient scales by d^k. Clearing once keeps
    // the Krylov products in the integer ring, without per-entry GCDs.
    let mut scale = BigInt::one();
    for &(_, _, value) in entries {
        crate::check_cancelled()?;
        if !value.is_integer() {
            work.charge(1)?;
            scale = integer_lcm(&scale, value.denom());
        }
    }
    let mut rows = vec![BTreeMap::new(); order];
    for &(row, col, value) in entries {
        crate::check_cancelled()?;
        let integer = if scale.is_one() {
            value.numer().clone()
        } else {
            work.charge(2)?;
            value.numer() * (&scale / value.denom())
        };
        rows[row].insert(col, integer);
    }
    let mut denominator = BigInt::one();
    let mut rational = Vec::with_capacity(order + 1);
    let scaled = coefficients(&rows, &CanonicalRing, work, |never| match never {})?;
    for value in scaled {
        crate::check_cancelled()?;
        rational.push(BigRational::new(value, denominator.clone()));
        if !scale.is_one() {
            denominator *= &scale;
        }
    }
    Ok(UniPolynomial::from_coefficients(rational.into_iter().rev()))
}

fn coefficients<T: Clone, R: RingContext<T>>(
    rows: &[BTreeMap<usize, T>],
    ring: &R,
    work: &mut FieldWork,
    arithmetic: impl FnOnce(R::Error) -> SymbolicMatrixError,
) -> Result<Vec<T>, SymbolicMatrixError> {
    Ok(work
        .metered(
            |meter| characteristic_polynomial_sparse_metered(ring, rows, meter),
            arithmetic,
        )?
        .expect("square matrix rows"))
}
