//! Exact coefficient matching and bounded rational reconstruction for Gram search.

use super::{Result, SosError};
use crate::polynomial::Work;
use num_rational::BigRational as Q;
use num_traits::{One, Signed, Zero};
use std::cell::RefCell;
use symrs_algebra::linear::CheckedRational;
use symrs_algebra::linear::exact_field::{FieldError, rref_augmented_metered};
use symrs_algebra::linear::normal_forms::DenseMatrix;

pub(super) struct Affine {
    pub(super) origin: Vec<Q>,
    pub(super) directions: Vec<Vec<Q>>,
}

pub(super) fn reduce(rows: &[Vec<Q>], n: usize, work: &mut Work) -> Result<Option<Affine>> {
    super::check_workspace::<Q>(rows.len(), n + 1)?;
    let matrix = DenseMatrix::new(rows.len(), n + 1, rows.iter().flatten().cloned().collect())
        .map_err(|_| SosError::AllocationLimit)?;
    let shared = RefCell::new(&mut *work);
    let field = CheckedRational::new(|value| shared.borrow().check_coefficient(value));
    let mut failure = None;
    let reduced = rref_augmented_metered(&field, matrix, n, &mut |steps| {
        shared.borrow_mut().charge(steps).map_err(|error| {
            failure = Some(error);
            symrs_core::Cancelled::requested()
        })
    })
    .map_err(|error| match error {
        FieldError::Cancelled(e) => failure.map_or_else(|| e.into(), SosError::Expansion),
        FieldError::Arithmetic(e) => e.into(),
        FieldError::Shape(_) => SosError::AllocationLimit,
        FieldError::NonUnit => SosError::Input("invalid Gram pivot"),
    })?;
    let pivot_columns = reduced.pivots;
    let rows = reduced.matrix.as_slice().chunks_exact(n + 1);
    if rows
        .clone()
        .skip(pivot_columns.len())
        .any(|row| !row[n].is_zero())
    {
        return Ok(None);
    }
    let mut origin = vec![Q::zero(); n];
    for (row, &column) in rows.clone().zip(&pivot_columns) {
        origin[column] = row[n].clone();
    }
    work.charge(n.saturating_mul(n - pivot_columns.len()))?;
    super::check_workspace::<Q>(n, n - pivot_columns.len())?;
    let directions = (0..n)
        .filter(|c| pivot_columns.binary_search(c).is_err())
        .map(|free| {
            symrs_core::check_cancelled()?;
            let mut direction = vec![Q::zero(); n];
            direction[free] = Q::one();
            for (row, &column) in rows.clone().zip(&pivot_columns) {
                direction[column] = -&row[free];
            }
            Ok(direction)
        })
        .collect::<Result<_>>()?;
    Ok(Some(Affine { origin, directions }))
}

pub(super) fn round_rational(value: &Q, bound: u32) -> Q {
    use num_bigint::BigInt;
    let bound = BigInt::from(bound);
    if value.denom() <= &bound {
        return value.clone();
    }
    let (mut n, mut d) = (value.numer().abs(), value.denom().clone());
    let (mut p0, mut q0, mut p1, mut q1) =
        (BigInt::zero(), BigInt::one(), BigInt::one(), BigInt::zero());
    loop {
        let quotient = &n / &d;
        let next_q = &q0 + &quotient * &q1;
        if next_q > bound {
            break;
        }
        (p0, p1) = (p1.clone(), p0 + &quotient * p1);
        (q0, q1) = (q1, next_q);
        (n, d) = (d.clone(), n % d);
    }
    let k = (&bound - &q0) / &q1;
    let a = Q::new(p0 + &k * &p1, q0 + &k * &q1);
    let b = Q::new(p1, q1);
    let positive = value.abs();
    let rounded = if (&b - &positive).abs() <= (&a - &positive).abs() {
        b
    } else {
        a
    };
    if value.is_negative() {
        -rounded
    } else {
        rounded
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reduction_keeps_free_columns_and_reports_budget_failures() {
        use crate::polynomial::{ExpansionError, PolynomialLimits, PolynomialResource};
        let rows =
            [[0, 3, 1, 1], [0, 2, 0, 1]].map(|row| row.map(|n| Q::from_integer(n.into())).to_vec());
        let limits = PolynomialLimits::unbounded();
        let affine = reduce(&rows, 3, &mut Work::new(limits)).unwrap().unwrap();
        assert_eq!(affine.directions, [vec![Q::one(), Q::zero(), Q::zero()]]);
        for (limit, expected) in [
            (limits.with_max_steps(1), PolynomialResource::Steps),
            (
                limits.with_max_coefficient_bits(1),
                PolynomialResource::CoefficientBits,
            ),
        ] {
            assert!(
                matches!(reduce(&rows, 3, &mut Work::new(limit)), Err(SosError::Expansion(ExpansionError::Limit(resource))) if resource == expected)
            );
        }
    }

    #[test]
    fn rounds_to_nearest_fraction_with_bounded_denominator() {
        let value = Q::from_float(-0.334).unwrap();
        assert_eq!(round_rational(&value, 2), Q::new((-1).into(), 2.into()));
        assert_eq!(round_rational(&value, 16), Q::new((-1).into(), 3.into()));
    }
}
