//! Algebraic identities over several coefficient contexts and Big-O boundaries.

use super::*;
use crate::linear::{CanonicalField, CanonicalRing};
use crate::{Expr, Zp64};
use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_core::{CancellationToken, with_cancellation};

fn rationals(values: &[i64]) -> Vec<BigRational> {
    values
        .iter()
        .map(|&x| BigRational::from_integer(x.into()))
        .collect()
}

fn power(values: &[i64]) -> TruncatedPowerSeries<BigRational> {
    TruncatedPowerSeries::new(rationals(values))
}

#[test]
fn power_series_respect_precision_and_unit_requirements() {
    let field = CanonicalField::new();
    let ring = CanonicalRing;
    let a = power(&[1, 2, -3, 4, 0]);
    let b = power(&[0, 0, 1, -1]);
    assert_eq!(a.sub(&b, &ring).unwrap(), power(&[1, 2, -4, 5]));
    assert_eq!(a.add(&b, &ring).unwrap(), power(&[1, 2, -2, 3]));
    assert_eq!(a.mul(&b, &ring).unwrap(), power(&[0, 0, 1, 1]));
    assert_eq!(
        a.mul_with_policy(&b, &ring, scaling::Bounded(2)).unwrap(),
        power(&[0, 0])
    );
    assert_eq!(
        a.mul_with_policy(&b, &ring, scaling::Bounded(usize::MAX))
            .unwrap()
            .precision(),
        4
    );
    assert_eq!(
        a.mul(&a.inv(&field).unwrap(), &ring).unwrap(),
        power(&[1, 0, 0, 0, 0])
    );
    assert_eq!(
        a.pow(3, &ring).unwrap().div(&a, &field).unwrap(),
        a.mul(&a, &ring).unwrap()
    );
    assert_eq!(b.valuation(&ring), Ok(2));
    assert_eq!(b.inv(&field), Err(SeriesError::NonUnit));
    assert_eq!(a.exp(&field), Err(SeriesError::InvalidConstant));
    assert_eq!(b.log(&field), Err(SeriesError::InvalidConstant));
    assert_eq!(b.compose(&a, &ring), Err(SeriesError::InvalidConstant));
    assert_eq!(b.revert(&field), Err(SeriesError::NonUnit));
}

#[test]
fn calculus_and_miller_recurrences_round_trip() {
    let field = CanonicalField::new();
    let f = power(&[0, -2, 3, 4, -1, 0, 0]);
    assert_eq!(f.exp(&field).unwrap().log(&field).unwrap(), f);
    assert_eq!(
        f.diff(&CanonicalRing).unwrap().integrate(&field).unwrap(),
        f
    );
    let unit = power(&[1, 1, 2, 3, 5, 8, 13]);
    let half = BigRational::new(1.into(), 2.into());
    let sqrt = unit.unit_pow(&half, &field).unwrap();
    assert_eq!(sqrt.pow(2, &CanonicalRing).unwrap(), unit);
}

#[test]
fn coefficient_and_full_convolutions_match_for_short_polynomials() {
    let left = rationals(&[1, 3, 0, -1]);
    let right = rationals(&[-1, 2]);
    let full = convolve(&left, &right, 8, &CanonicalRing).unwrap();
    assert_eq!(full, rationals(&[-1, -1, 6, 1, -2, 0, 0, 0]));
    for (n, expected) in full.iter().enumerate() {
        assert_eq!(
            &product_coefficient(&left, &right, n, &CanonicalRing).unwrap(),
            expected
        );
    }
    assert_eq!(
        product_coefficient(&left, &right, usize::MAX, &CanonicalRing).unwrap(),
        rationals(&[0])[0]
    );
    assert_eq!(
        convolve(&left, &right, usize::MAX, &CanonicalRing),
        Err(SeriesError::Overflow)
    );
    let integers = unit_quotient(
        &[BigInt::from(1)],
        &[1.into(), (-1).into(), (-1).into()],
        8,
        &CanonicalRing,
    )
    .unwrap();
    assert_eq!(integers, [1, 1, 2, 3, 5, 8, 13, 21].map(BigInt::from));
}

#[test]
fn newton_reversion_works_above_the_characteristic() {
    for prime in [2, 3, 11, 101] {
        let field = Zp64::new(prime).unwrap();
        let ring = FieldRing(&field);
        for n in [2, 3, 9, 16, 31, 96] {
            let f = TruncatedPowerSeries::new(
                (0..n)
                    .map(|k| if k == 0 { 0 } else { (k * k + k + 1) % prime })
                    .enumerate()
                    .map(|(i, c)| if i == 1 { 1 } else { c })
                    .collect(),
            );
            let g = f.revert(&field).unwrap();
            let mut identity = vec![0; n as usize];
            identity[1] = 1;
            assert_eq!(g.compose(&f, &ring).unwrap().coefficients(), identity);
            assert_eq!(f.compose(&g, &ring).unwrap().coefficients(), identity);
        }
    }
    let field = Zp64::new(3).unwrap();
    assert_eq!(
        TruncatedPowerSeries::new(vec![1, 1, 1]).integrate(&field),
        Err(SeriesError::NonUnit)
    );
}

#[test]
fn lagrange_and_newton_agree_at_non_square_precisions() {
    let field = CanonicalField::new();
    let phi = power(&[1, 3, 1, 0, -1, 0, 0, 1, 0, 0]);
    let h = power(&[3, -4, 0, 7, -4, 1, 1, 0, 4, 2, 9]);
    let mut x_over_phi = vec![BigRational::from_integer(0.into())];
    x_over_phi.extend(phi.inv(&field).unwrap().into_coefficients());
    let z = TruncatedPowerSeries::new(x_over_phi)
        .revert(&field)
        .unwrap();
    assert_eq!(
        h.lagrange_compose(&phi, &field).unwrap(),
        h.compose(&z, &CanonicalRing).unwrap()
    );
}

#[test]
fn laurent_negative_windows_preserve_valuation_and_log_obstructions() {
    let field = CanonicalField::new();
    let ring = CanonicalRing;
    let l = |v, c: &[i64]| TruncatedLaurentSeries::new(v, rationals(c)).unwrap();
    let p = l(-3, &[0, 1, 0, 3, -2]);
    let q = l(-1, &[3, 4, 5, 6]);
    assert_eq!(p.valuation(&ring), Ok(-2));
    assert_eq!(p.add(&q, &ring).unwrap(), l(-3, &[0, 1, 3, 7, 3]));
    assert_eq!(q.sub(&p, &ring).unwrap(), l(-3, &[0, -1, 3, 1, 7]));
    assert_eq!(p.inv(&field).unwrap(), l(2, &[1, 0, -3, 2]));
    assert_eq!(q.div(&p, &field).unwrap(), l(1, &[3, 4, -4, 0]));
    assert_eq!(p.integrate(&field).unwrap().diff(&ring).unwrap(), p);
    assert_eq!(q.integrate(&field), Err(SeriesError::LogarithmicTerm));
    assert_eq!(
        l(-4, &[1]).integrate(&field),
        Err(SeriesError::LogarithmicTerm)
    );
    assert_eq!(l(-1, &[0, 2, 3]).regular(&ring).unwrap(), power(&[2, 3]));
    assert_eq!(
        TruncatedLaurentSeries::new(i64::MAX, rationals(&[1])),
        Err(SeriesError::Overflow)
    );
    assert_eq!(l(i64::MIN, &[1]).inv(&field), Err(SeriesError::Overflow));
    assert_eq!(
        l(i64::MAX - 1, &[1]).diff(&ring).unwrap().precision(),
        i64::MAX - 1
    );
}

#[test]
fn laurent_substitution_handles_poles_and_valuation_gaps() {
    let field = CanonicalField::new();
    let l = |v, c: &[i64]| TruncatedLaurentSeries::new(v, rationals(c)).unwrap();
    // (1/t + 2 + O(t)) at t = x²(1 + x + O(x^5)).
    let outer = l(-1, &[1, 2]);
    let inner = l(1, &[0, 1, 1, 0, 0, 0]);
    assert_eq!(
        outer.compose(&inner, &field).unwrap(),
        l(-2, &[1, -1, 3, -1])
    );
    assert_eq!(
        outer.compose(&outer, &field),
        Err(SeriesError::InvalidConstant)
    );
    assert_eq!(
        outer.compose(&l(1, &[0, 0]), &field),
        Err(SeriesError::NonUnit)
    );
}

#[test]
fn formal_inversion_retains_nonzero_conditions_and_rejects_uncertain_pivots() {
    let x = Expr::symbol("x");
    assert_eq!(FormalExprField.try_is_zero(&x), Err(IndeterminateZero));
    let reciprocal = TruncatedPowerSeries::new(vec![x])
        .inv(&FormalExprField)
        .unwrap();
    assert_eq!(reciprocal.coefficients()[0].domain_conditions().len(), 1);
    let zero = TruncatedPowerSeries::new(vec![Expr::integer(0)]);
    let product = zero.mul(&reciprocal, &CanonicalRing).unwrap();
    assert_eq!(product.coefficients()[0].domain_conditions().len(), 1);
}

#[test]
fn cancellation_reaches_the_kernel() {
    let token = CancellationToken::new();
    token.cancel();
    let a = power(&[1, 2, 3]);
    let result = with_cancellation(&token, || a.mul(&a, &CanonicalRing));
    assert!(matches!(result, Err(SeriesError::Cancelled(_))));
}
