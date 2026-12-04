//! Exact arithmetic on real-algebraic values by elimination and interval enclosures.

use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::math::{GroebnerBasis, GroebnerLimits};
use crate::polynomial::Monomial;
use crate::{Polynomial, Symbol};

use super::univariate::{AlgebraicContext, UniPoly};
use super::{RationalInterval, RealAlgebraicError};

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
