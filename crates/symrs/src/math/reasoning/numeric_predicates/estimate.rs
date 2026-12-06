use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};

use crate::{Expr, ExprView};

use super::{
    MAX_COEFFICIENT_BITS, MAX_EXPRESSION_DEPTH, MAX_EXPRESSION_NODES, MAX_INTEGER_POWER,
    MAX_POLYNOMIAL_TERMS, MAX_TOTAL_DEGREE,
};

#[derive(Clone, Copy)]
pub(super) struct RationalFunctionEstimate {
    numerator_terms: usize,
    denominator_terms: usize,
    numerator_degree: usize,
    denominator_degree: usize,
    numerator_bits: u64,
    denominator_bits: u64,
}

impl RationalFunctionEstimate {
    fn zero() -> Self {
        Self {
            numerator_terms: 0,
            denominator_terms: 1,
            numerator_degree: 0,
            denominator_degree: 0,
            numerator_bits: 0,
            denominator_bits: 1,
        }
    }

    fn one() -> Self {
        Self {
            numerator_terms: 1,
            denominator_terms: 1,
            numerator_degree: 0,
            denominator_degree: 0,
            numerator_bits: 1,
            denominator_bits: 1,
        }
    }

    fn rational(value: &BigRational) -> Option<Self> {
        let bits = value.numer().bits().max(value.denom().bits());
        (bits <= MAX_COEFFICIENT_BITS).then_some(Self {
            numerator_terms: 1,
            denominator_terms: 1,
            numerator_degree: 0,
            denominator_degree: 0,
            numerator_bits: bits,
            denominator_bits: 1,
        })
    }

    fn symbol() -> Self {
        Self {
            numerator_terms: 1,
            denominator_terms: 1,
            numerator_degree: 1,
            denominator_degree: 0,
            numerator_bits: 1,
            denominator_bits: 1,
        }
    }

    fn within_limits(self) -> Option<Self> {
        (self.numerator_terms <= MAX_POLYNOMIAL_TERMS
            && self.denominator_terms <= MAX_POLYNOMIAL_TERMS
            && self.numerator_degree <= MAX_TOTAL_DEGREE
            && self.denominator_degree <= MAX_TOTAL_DEGREE
            && self.numerator_bits <= MAX_COEFFICIENT_BITS
            && self.denominator_bits <= MAX_COEFFICIENT_BITS)
            .then_some(self)
    }
}

pub(super) fn estimate_expression(expression: &Expr) -> Option<RationalFunctionEstimate> {
    if expression.node_count() > MAX_EXPRESSION_NODES {
        return None;
    }
    let mut visited = 0;
    estimate_value(expression, 0, &mut visited)
}

pub(super) fn estimate_difference(left: &Expr, right: &Expr) -> Option<RationalFunctionEstimate> {
    if left == right {
        return Some(RationalFunctionEstimate::zero());
    }
    if left.node_count().saturating_add(right.node_count()) > MAX_EXPRESSION_NODES {
        return None;
    }
    let mut visited = 0;
    let left = estimate_value(left, 0, &mut visited)?;
    let right = estimate_value(right, 0, &mut visited)?;
    add_estimates(left, right)
}

fn estimate_value(
    expression: &Expr,
    depth: usize,
    visited: &mut usize,
) -> Option<RationalFunctionEstimate> {
    *visited = visited.checked_add(1)?;
    if *visited > MAX_EXPRESSION_NODES || depth > MAX_EXPRESSION_DEPTH {
        return None;
    }
    match expression.view() {
        ExprView::Rational(value) => RationalFunctionEstimate::rational(value),
        ExprView::Symbol(_) => Some(RationalFunctionEstimate::symbol()),
        ExprView::Add(terms) => {
            let mut result = RationalFunctionEstimate::zero();
            for term in terms {
                result = add_estimates(result, estimate_value(term, depth + 1, visited)?)?;
            }
            Some(result)
        }
        ExprView::Mul(factors) => {
            let mut result = RationalFunctionEstimate::one();
            for factor in factors {
                result = multiply_estimates(result, estimate_value(factor, depth + 1, visited)?)?;
            }
            Some(result)
        }
        ExprView::Pow { base, exponent } => {
            let reciprocal = exponent.is_negative();
            let exponent = exponent.abs().to_usize()?;
            if exponent > MAX_INTEGER_POWER {
                return None;
            }
            power_estimate(
                estimate_value(base, depth + 1, visited)?,
                exponent,
                reciprocal,
            )
        }
        ExprView::RationalPow { .. } => None,
        ExprView::Function { .. } => None,
    }
}

fn add_estimates(
    left: RationalFunctionEstimate,
    right: RationalFunctionEstimate,
) -> Option<RationalFunctionEstimate> {
    let left_numerator_terms = bounded_product(left.numerator_terms, right.denominator_terms)?;
    let right_numerator_terms = bounded_product(right.numerator_terms, left.denominator_terms)?;
    let numerator_terms = bounded_sum(left_numerator_terms, right_numerator_terms)?;
    let denominator_terms = bounded_product(left.denominator_terms, right.denominator_terms)?;
    let numerator_degree = bounded_degree(left.numerator_degree, right.denominator_degree)?.max(
        bounded_degree(right.numerator_degree, left.denominator_degree)?,
    );
    let denominator_degree = bounded_degree(left.denominator_degree, right.denominator_degree)?;
    let left_numerator_bits = bounded_bits_sum(left.numerator_bits, right.denominator_bits)?;
    let right_numerator_bits = bounded_bits_sum(right.numerator_bits, left.denominator_bits)?;
    let numerator_bits = bounded_bits_sum(
        left_numerator_bits.max(right_numerator_bits),
        ceil_log2(numerator_terms),
    )?;
    let denominator_bits = bounded_bits_sum(left.denominator_bits, right.denominator_bits)?;
    let denominator_bits = bounded_bits_sum(denominator_bits, ceil_log2(denominator_terms))?;
    RationalFunctionEstimate {
        numerator_terms,
        denominator_terms,
        numerator_degree,
        denominator_degree,
        numerator_bits,
        denominator_bits,
    }
    .within_limits()
}

fn multiply_estimates(
    left: RationalFunctionEstimate,
    right: RationalFunctionEstimate,
) -> Option<RationalFunctionEstimate> {
    let numerator_terms = bounded_product(left.numerator_terms, right.numerator_terms)?;
    let denominator_terms = bounded_product(left.denominator_terms, right.denominator_terms)?;
    let numerator_degree = bounded_degree(left.numerator_degree, right.numerator_degree)?;
    let denominator_degree = bounded_degree(left.denominator_degree, right.denominator_degree)?;
    let numerator_bits = bounded_bits_sum(left.numerator_bits, right.numerator_bits)?;
    let numerator_bits = bounded_bits_sum(numerator_bits, ceil_log2(numerator_terms))?;
    let denominator_bits = bounded_bits_sum(left.denominator_bits, right.denominator_bits)?;
    let denominator_bits = bounded_bits_sum(denominator_bits, ceil_log2(denominator_terms))?;
    RationalFunctionEstimate {
        numerator_terms,
        denominator_terms,
        numerator_degree,
        denominator_degree,
        numerator_bits,
        denominator_bits,
    }
    .within_limits()
}

fn power_estimate(
    value: RationalFunctionEstimate,
    exponent: usize,
    reciprocal: bool,
) -> Option<RationalFunctionEstimate> {
    if exponent == 0 {
        return Some(RationalFunctionEstimate::one());
    }
    let (
        numerator_terms,
        denominator_terms,
        numerator_degree,
        denominator_degree,
        numerator_bits,
        denominator_bits,
    ) = if reciprocal {
        (
            value.denominator_terms,
            value.numerator_terms,
            value.denominator_degree,
            value.numerator_degree,
            value.denominator_bits,
            value.numerator_bits,
        )
    } else {
        (
            value.numerator_terms,
            value.denominator_terms,
            value.numerator_degree,
            value.denominator_degree,
            value.numerator_bits,
            value.denominator_bits,
        )
    };
    let numerator_terms = bounded_power_terms(numerator_terms, exponent)?;
    let denominator_terms = bounded_power_terms(denominator_terms, exponent)?;
    let numerator_degree = bounded_degree_times(numerator_degree, exponent)?;
    let denominator_degree = bounded_degree_times(denominator_degree, exponent)?;
    let numerator_bits = bounded_bits_times(numerator_bits, exponent)?;
    let numerator_bits = bounded_bits_sum(numerator_bits, ceil_log2(numerator_terms))?;
    let denominator_bits = bounded_bits_times(denominator_bits, exponent)?;
    let denominator_bits = bounded_bits_sum(denominator_bits, ceil_log2(denominator_terms))?;
    RationalFunctionEstimate {
        numerator_terms,
        denominator_terms,
        numerator_degree,
        denominator_degree,
        numerator_bits,
        denominator_bits,
    }
    .within_limits()
}

fn bounded_sum(left: usize, right: usize) -> Option<usize> {
    let value = left.checked_add(right)?;
    (value <= MAX_POLYNOMIAL_TERMS).then_some(value)
}

fn bounded_product(left: usize, right: usize) -> Option<usize> {
    let value = left.checked_mul(right)?;
    (value <= MAX_POLYNOMIAL_TERMS).then_some(value)
}

fn bounded_degree(left: usize, right: usize) -> Option<usize> {
    let value = left.checked_add(right)?;
    (value <= MAX_TOTAL_DEGREE).then_some(value)
}

fn bounded_degree_times(degree: usize, exponent: usize) -> Option<usize> {
    let value = degree.checked_mul(exponent)?;
    (value <= MAX_TOTAL_DEGREE).then_some(value)
}

fn bounded_bits_sum(left: u64, right: u64) -> Option<u64> {
    let value = left.checked_add(right)?;
    (value <= MAX_COEFFICIENT_BITS).then_some(value)
}

fn bounded_bits_times(bits: u64, exponent: usize) -> Option<u64> {
    let exponent = u64::try_from(exponent).ok()?;
    let value = bits.checked_mul(exponent)?;
    (value <= MAX_COEFFICIENT_BITS).then_some(value)
}

fn bounded_power_terms(terms: usize, exponent: usize) -> Option<usize> {
    if exponent == 0 {
        return Some(1);
    }
    if terms == 0 {
        return Some(0);
    }
    let n = terms.checked_add(exponent - 1)?;
    let mut k = exponent.min(terms - 1);
    k = k.min(n - k);
    let mut result = 1_usize;
    for index in 1..=k {
        let multiplier = n - k + index;
        result = result.checked_mul(multiplier)? / index;
        if result > MAX_POLYNOMIAL_TERMS {
            return None;
        }
    }
    Some(result)
}

fn ceil_log2(value: usize) -> u64 {
    if value <= 1 {
        0
    } else {
        u64::from(usize::BITS - (value - 1).leading_zeros())
    }
}
