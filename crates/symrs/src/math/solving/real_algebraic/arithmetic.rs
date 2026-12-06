//! Exact arithmetic on real-algebraic values by elimination and interval enclosures.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use crate::math::{GroebnerBasis, GroebnerLimits};
use crate::polynomial::Monomial;
use crate::{Polynomial, Symbol};

use super::isolation::{refine_interval, sturm_sequence};
use super::univariate::{AlgebraicContext, UniPoly};
use super::{
    RationalInterval, RealAlgebraic, RealAlgebraicError, RealAlgebraicLimits,
    RealAlgebraicResource, real_roots_with_limits,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum BinaryOperation {
    Add,
    Subtract,
    Multiply,
    Divide,
}

pub(super) fn rational_power(
    value: &BigRational,
    mut exponent: usize,
    context: &mut AlgebraicContext,
) -> Result<BigRational, RealAlgebraicError> {
    let mut result = BigRational::one();
    let mut factor = value.clone();
    while exponent > 0 {
        context.bump_polynomial_step()?;
        if exponent & 1 == 1 {
            result *= &factor;
            context.check_rational(&result)?;
        }
        exponent >>= 1;
        if exponent > 0 {
            factor = &factor * &factor;
            context.check_rational(&factor)?;
        }
    }
    Ok(result)
}

pub(super) fn arithmetic_eliminant(
    left: &UniPoly,
    right: &UniPoly,
    operation: BinaryOperation,
    limits: GroebnerLimits,
) -> Result<Polynomial, RealAlgebraicError> {
    let x = Symbol::new("__ra_a");
    let y = Symbol::new("__ra_b");
    let inverse = Symbol::new("__ra_c");
    let result = Symbol::new("__ra_z");
    let mut generators = vec![
        left.to_polynomial(x.clone()),
        right.to_polynomial(y.clone()),
    ];
    let relation = match operation {
        BinaryOperation::Add => sparse_polynomial(vec![
            (vec![(result.clone(), 1)], BigRational::one()),
            (vec![(x.clone(), 1)], -BigRational::one()),
            (vec![(y.clone(), 1)], -BigRational::one()),
        ]),
        BinaryOperation::Subtract => sparse_polynomial(vec![
            (vec![(result.clone(), 1)], BigRational::one()),
            (vec![(x.clone(), 1)], -BigRational::one()),
            (vec![(y.clone(), 1)], BigRational::one()),
        ]),
        BinaryOperation::Multiply => sparse_polynomial(vec![
            (vec![(result.clone(), 1)], BigRational::one()),
            (vec![(x.clone(), 1), (y.clone(), 1)], -BigRational::one()),
        ]),
        BinaryOperation::Divide => {
            generators.push(sparse_polynomial(vec![
                (
                    vec![(y.clone(), 1), (inverse.clone(), 1)],
                    BigRational::one(),
                ),
                (Vec::new(), -BigRational::one()),
            ]));
            sparse_polynomial(vec![
                (vec![(result.clone(), 1), (y, 1)], BigRational::one()),
                (vec![(x, 1)], -BigRational::one()),
            ])
        }
    };
    generators.push(relation);
    let basis = GroebnerBasis::compute_with_limits(generators, limits)?;
    if basis.is_unit_ideal() {
        return Err(RealAlgebraicError::InvariantViolation(
            "arithmetic equations generated the unit ideal",
        ));
    }
    basis
        .univariate_eliminant(&result)
        .cloned()
        .ok_or(RealAlgebraicError::InvariantViolation(
            "arithmetic elimination did not produce a univariate result polynomial",
        ))
}

fn sparse_polynomial(terms: Vec<(Vec<(Symbol, u32)>, BigRational)>) -> Polynomial {
    let variables = terms
        .iter()
        .flat_map(|(monomial, _)| monomial.iter().map(|(symbol, _)| symbol.clone()))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    let mut polynomial_terms = BTreeMap::new();
    for (monomial, coefficient) in terms {
        let mut exponents = vec![0; variables.len()];
        for (symbol, exponent) in monomial {
            let index = variables
                .binary_search(&symbol)
                .expect("all monomial variables were collected");
            exponents[index] = exponent;
        }
        let monomial = Monomial(exponents.into_boxed_slice());
        let combined = polynomial_terms
            .get(&monomial)
            .cloned()
            .unwrap_or_else(BigRational::zero)
            + coefficient;
        if combined.is_zero() {
            polynomial_terms.remove(&monomial);
        } else {
            polynomial_terms.insert(monomial, combined);
        }
    }
    Polynomial {
        variables,
        terms: polynomial_terms,
    }
}

pub(super) fn arithmetic_interval(
    operation: BinaryOperation,
    left: &RationalInterval,
    right: &RationalInterval,
) -> Result<RationalInterval, RealAlgebraicError> {
    match operation {
        BinaryOperation::Add => {
            RationalInterval::new(&left.lower + &right.lower, &left.upper + &right.upper)
        }
        BinaryOperation::Subtract => {
            RationalInterval::new(&left.lower - &right.upper, &left.upper - &right.lower)
        }
        BinaryOperation::Multiply => {
            let products = [
                &left.lower * &right.lower,
                &left.lower * &right.upper,
                &left.upper * &right.lower,
                &left.upper * &right.upper,
            ];
            let lower = products.iter().min().expect("four products exist").clone();
            let upper = products.iter().max().expect("four products exist").clone();
            RationalInterval::new(lower, upper)
        }
        BinaryOperation::Divide => {
            if right.lower <= BigRational::zero() && BigRational::zero() <= right.upper {
                return Err(RealAlgebraicError::InvariantViolation(
                    "division interval still contains zero",
                ));
            }
            let reciprocal = RationalInterval::new(
                BigRational::one() / &right.upper,
                BigRational::one() / &right.lower,
            )?;
            arithmetic_interval(BinaryOperation::Multiply, left, &reciprocal)
        }
    }
}

pub(super) fn exact_rational_value(value: &RealAlgebraic) -> Option<BigRational> {
    let mut constant = BigRational::zero();
    let mut linear = BigRational::zero();
    for (exponents, coefficient) in value.polynomial.terms() {
        let degree = exponents.first().copied().unwrap_or(0);
        match degree {
            0 => constant = coefficient.clone(),
            1 => linear = coefficient.clone(),
            _ => return None,
        }
    }
    if linear.is_zero() {
        return None;
    }
    Some(-constant / linear)
}

pub(super) fn is_integer_value(
    value: &RealAlgebraic,
    limits: RealAlgebraicLimits,
) -> Result<bool, RealAlgebraicError> {
    if let Some(rational) = exact_rational_value(value) {
        return Ok(rational.is_integer());
    }
    let mut context = AlgebraicContext::new(limits);
    let polynomial = UniPoly::from_polynomial(&value.polynomial, &mut context)?;
    let sturm = sturm_sequence(&polynomial, &mut context)?;
    let mut interval = value.interval.clone();
    while &interval.upper - &interval.lower > BigRational::one() {
        interval = refine_interval(&polynomial, &sturm, &interval, &mut context)?;
    }
    let candidate = BigRational::from_integer(interval.lower.floor().to_integer() + BigInt::one());
    if candidate < interval.upper {
        return Ok(polynomial.evaluate(&candidate, &mut context)?.is_zero());
    }
    Ok(false)
}

pub(super) fn pow_integer_value(
    value: &RealAlgebraic,
    exponent: i64,
    limits: RealAlgebraicLimits,
) -> Result<RealAlgebraic, RealAlgebraicError> {
    if exponent == 0 {
        return RealAlgebraic::from_rational_with_limits(BigRational::one(), limits);
    }
    if exponent < 0 && value.is_zero() {
        return Err(RealAlgebraicError::DivisionByZero);
    }
    let magnitude =
        u32::try_from(exponent.unsigned_abs()).map_err(|_| RealAlgebraicError::ResourceLimit {
            resource: RealAlgebraicResource::Degree,
            limit: limits.max_degree as u64,
        })?;
    if let Some(rational) = exact_rational_value(value) {
        let mut context = AlgebraicContext::new(limits);
        let base = if exponent < 0 {
            BigRational::one() / rational
        } else {
            rational
        };
        let powered = rational_power(&base, magnitude as usize, &mut context)?;
        return RealAlgebraic::from_rational_with_limits(powered, limits);
    }
    let positive = pow_positive_u32(value, magnitude, limits)?;
    if exponent < 0 {
        RealAlgebraic::from_rational_with_limits(BigRational::one(), limits)?
            .divide_with_limits(&positive, limits)
    } else {
        Ok(positive)
    }
}

pub(super) fn nth_root_value(
    value: &RealAlgebraic,
    degree: u32,
    limits: RealAlgebraicLimits,
) -> Result<Option<RealAlgebraic>, RealAlgebraicError> {
    if degree == 0 {
        return Err(RealAlgebraicError::InvalidIsolatingInterval);
    }
    if degree == 1 {
        return Ok(Some(value.clone()));
    }
    match value.compare_rational_with_limits(&BigRational::zero(), limits)? {
        Ordering::Equal => Ok(Some(RealAlgebraic::from_rational_with_limits(
            BigRational::zero(),
            limits,
        )?)),
        Ordering::Less if degree.is_multiple_of(2) => Ok(None),
        Ordering::Less => {
            let root = positive_nth_root(&value.negate_with_limits(limits)?, degree, limits)?;
            Ok(Some(root.negate_with_limits(limits)?))
        }
        Ordering::Greater => positive_nth_root(value, degree, limits).map(Some),
    }
}

pub(super) fn rational_power_value(
    value: &RealAlgebraic,
    exponent: &BigRational,
    limits: RealAlgebraicLimits,
) -> Result<Option<RealAlgebraic>, RealAlgebraicError> {
    match value.compare_rational_with_limits(&BigRational::zero(), limits)? {
        Ordering::Equal => {
            if exponent.is_positive() {
                Ok(Some(RealAlgebraic::from_rational_with_limits(
                    BigRational::zero(),
                    limits,
                )?))
            } else {
                Ok(None)
            }
        }
        Ordering::Less if !exponent.denom().bit(0) => Ok(None),
        Ordering::Less => {
            let pos = value.negate_with_limits(limits)?;
            let mag = positive_rational_power(&pos, exponent, limits)?;
            if exponent.numer().bit(0) {
                Ok(Some(mag.negate_with_limits(limits)?))
            } else {
                Ok(Some(mag))
            }
        }
        Ordering::Greater => positive_rational_power(value, exponent, limits).map(Some),
    }
}

fn pow_positive_u32(
    value: &RealAlgebraic,
    mut exponent: u32,
    limits: RealAlgebraicLimits,
) -> Result<RealAlgebraic, RealAlgebraicError> {
    if exponent == 1 {
        return Ok(value.clone());
    }
    let mut result = RealAlgebraic::from_rational_with_limits(BigRational::one(), limits)?;
    let mut base = value.clone();
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = result.multiply_with_limits(&base, limits)?;
        }
        exponent >>= 1;
        if exponent > 0 {
            base = base.multiply_with_limits(&base, limits)?;
        }
    }
    Ok(result)
}

fn positive_rational_power(
    value: &RealAlgebraic,
    exponent: &BigRational,
    limits: RealAlgebraicLimits,
) -> Result<RealAlgebraic, RealAlgebraicError> {
    if exponent.is_zero() {
        return RealAlgebraic::from_rational_with_limits(BigRational::one(), limits);
    }
    let numer_i64 = exponent
        .numer()
        .to_i64()
        .ok_or(RealAlgebraicError::ResourceLimit {
            resource: RealAlgebraicResource::Degree,
            limit: limits.max_degree as u64,
        })?;
    let denom_u32 = exponent
        .denom()
        .to_u32()
        .ok_or(RealAlgebraicError::ResourceLimit {
            resource: RealAlgebraicResource::Degree,
            limit: limits.max_degree as u64,
        })?;
    let powered = pow_integer_value(value, numer_i64, limits)?;
    if denom_u32 == 1 {
        return Ok(powered);
    }
    positive_nth_root(&powered, denom_u32, limits)
}

fn positive_nth_root(
    value: &RealAlgebraic,
    degree: u32,
    limits: RealAlgebraicLimits,
) -> Result<RealAlgebraic, RealAlgebraicError> {
    let mut context = AlgebraicContext::new(limits);
    let poly = UniPoly::from_polynomial(&value.polynomial, &mut context)?;
    let poly_deg = poly.degree().ok_or(RealAlgebraicError::ZeroPolynomial)?;
    let root_deg = poly_deg
        .checked_mul(degree as usize)
        .ok_or_else(|| context.resource_error(RealAlgebraicResource::Degree))?;
    context.check_degree(root_deg)?;
    let mut substituted = vec![BigRational::zero(); root_deg + 1];
    for (power, coeff) in poly.coefficients.iter().enumerate() {
        substituted[power * (degree as usize)] = coeff.clone();
    }
    let q_poly = UniPoly::new(substituted);
    context.check_polynomial(&q_poly)?;
    let candidates = real_roots_with_limits(&q_poly.to_polynomial(Symbol::new("x")), limits)?;
    let self_sturm = sturm_sequence(&poly, &mut context)?;
    let mut self_interval = value.interval.clone();
    while self_interval.lower <= BigRational::zero() {
        self_interval = refine_interval(&poly, &self_sturm, &self_interval, &mut context)?;
    }
    for candidate in candidates {
        if candidate.compare_rational(&BigRational::zero(), &mut context)? != Ordering::Greater {
            continue;
        }
        let cand_poly = UniPoly::from_polynomial(&candidate.polynomial, &mut context)?;
        let cand_sturm = sturm_sequence(&cand_poly, &mut context)?;
        let mut cand_interval = candidate.interval.clone();
        loop {
            while cand_interval.lower <= BigRational::zero() {
                cand_interval =
                    refine_interval(&cand_poly, &cand_sturm, &cand_interval, &mut context)?;
            }
            let lo_pow = rational_power(&cand_interval.lower, degree as usize, &mut context)?;
            let hi_pow = rational_power(&cand_interval.upper, degree as usize, &mut context)?;
            if hi_pow <= self_interval.lower || lo_pow >= self_interval.upper {
                break;
            }
            if lo_pow >= self_interval.lower && hi_pow <= self_interval.upper {
                return Ok(candidate);
            }
            cand_interval = refine_interval(&cand_poly, &cand_sturm, &cand_interval, &mut context)?;
        }
    }
    Err(RealAlgebraicError::InvariantViolation(
        "positive nth root missing from substituted polynomial",
    ))
}
