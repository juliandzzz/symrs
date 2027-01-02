//! Validate exact summation inputs before expanding expressions in Q(k).

use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use super::{Result, SummationError};
use crate::{Expr, ExprView, Polynomial, RationalFunction, Symbol, UniPolynomial, check_cancelled};

/// Optional limits for converting expressions into exact summands and indices.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SumInputLimits {
    max_nodes: usize,
    max_depth: usize,
    pub(super) max_index_bits: u64,
}

impl Default for SumInputLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl SumInputLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_nodes: usize::MAX,
            max_depth: usize::MAX,
            max_index_bits: u64::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_nodes(mut self, value: usize) -> Self {
        self.max_nodes = value;
        self
    }

    #[must_use]
    pub const fn with_max_depth(mut self, value: usize) -> Self {
        self.max_depth = value;
        self
    }

    #[must_use]
    pub const fn with_max_index_bits(mut self, value: u64) -> Self {
        self.max_index_bits = value;
        self
    }
}

pub(super) fn rational_geometric_term(
    expression: &Expr,
    k: &Symbol,
    limits: SumInputLimits,
) -> Result<(RationalFunction, BigRational)> {
    let factors = match expression.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(expression),
    };
    if factors.len() > limits.max_nodes {
        return Err(SummationError::NodeLimit);
    }
    let mut geometric = BigRational::one();
    let mut rational = Vec::new();
    for factor in factors {
        check_cancelled()?;
        if let Some((base, exponent)) = geometric_factor(factor, k)? {
            let exponent = i32::try_from(exponent).map_err(|_| SummationError::ExponentRange)?;
            geometric *= base.pow(exponent);
        } else {
            rational.push(factor.clone());
        }
    }
    Ok((
        bounded_rational(&Expr::mul(rational), k, limits)?,
        geometric,
    ))
}

fn geometric_factor(expression: &Expr, k: &Symbol) -> Result<Option<(BigRational, i64)>> {
    let mut current = expression;
    let mut outer_power = 1_i64;
    while let ExprView::Pow { base, exponent } = current.view() {
        check_cancelled()?;
        let Some(power) = exponent.to_i64() else {
            return Ok(None);
        };
        outer_power = outer_power
            .checked_mul(power)
            .ok_or(SummationError::ExponentRange)?;
        current = base;
    }
    let ExprView::Function {
        function,
        args: [base, exponent],
    } = current.view()
    else {
        return Ok(None);
    };
    if !matches!(function.name(), "real_power" | "Power" | "pow") {
        return Ok(None);
    }
    let Some(base) = base.as_rational().filter(|base| base.is_positive()) else {
        return Ok(None);
    };
    let Some(slope) = linear_exponent(exponent, k)? else {
        return Ok(None);
    };
    let exponent = slope
        .checked_mul(outer_power)
        .ok_or(SummationError::ExponentRange)?;
    Ok(Some((base.clone(), exponent)))
}

fn linear_exponent(expression: &Expr, k: &Symbol) -> Result<Option<i64>> {
    let Ok(polynomial) = Polynomial::from_expr(expression) else {
        return Ok(None);
    };
    let Ok(dense) = UniPolynomial::from_polynomial(&polynomial, k, 1) else {
        return Ok(None);
    };
    match dense.degree() {
        None | Some(0) => Ok(Some(0)),
        Some(1) => {
            if !dense.coefficient(0).is_zero() || !dense.coefficient(1).is_integer() {
                return Ok(None);
            }
            let slope = dense
                .coefficient(1)
                .to_integer()
                .to_i64()
                .ok_or(SummationError::ExponentRange)?;
            Ok(Some(slope))
        }
        Some(_) => Ok(None),
    }
}

pub(super) fn bounded_rational(
    expression: &Expr,
    k: &Symbol,
    limits: SumInputLimits,
) -> Result<RationalFunction> {
    let mut nodes_left = limits.max_nodes;
    let mut stack = vec![(expression, limits.max_depth, 1_u64)];
    let mut degree = 0_usize;
    let mut bits = 0_u64;
    // Each power repeats the work of its base; count degrees and coefficient
    // bits with multiplicity before conversion can expand the rational function.
    while let Some((node, depth, multiplicity)) = stack.pop() {
        check_cancelled()?;
        let child_depth = depth.checked_sub(1).ok_or(SummationError::Traversal)?;
        nodes_left = nodes_left.checked_sub(1).ok_or(SummationError::Traversal)?;
        let node_bits = match node.view() {
            ExprView::Rational(value) => value
                .numer()
                .bits()
                .checked_add(value.denom().bits())
                .ok_or(SummationError::CoefficientBits)?,
            ExprView::Symbol(symbol) if symbol == k => {
                let powers = usize::try_from(multiplicity).map_err(|_| SummationError::Degree)?;
                degree = degree.checked_add(powers).ok_or(SummationError::Degree)?;
                1
            }
            ExprView::Add(children) | ExprView::Mul(children) => {
                if children.len() > nodes_left {
                    return Err(SummationError::Traversal);
                }
                for child in children.iter().rev() {
                    check_cancelled()?;
                    stack.push((child, child_depth, multiplicity));
                }
                if matches!(node.view(), ExprView::Add(_)) {
                    u64::try_from(children.len()).map_err(|_| SummationError::CoefficientBits)?
                } else {
                    0
                }
            }
            ExprView::Pow { base, exponent } => {
                let power = exponent.abs().to_u32().ok_or(SummationError::PowerDegree)?;
                let repetitions = multiplicity
                    .checked_mul(u64::from(power))
                    .ok_or(SummationError::Degree)?;
                stack.push((base, child_depth, repetitions));
                0
            }
            _ => return Err(SummationError::UnsupportedExpression(k.name().to_owned())),
        };
        bits = node_bits
            .checked_mul(multiplicity)
            .and_then(|next| bits.checked_add(next))
            .ok_or(SummationError::CoefficientBits)?;
    }
    Ok(RationalFunction::from_expr_algebraic(expression)?)
}
