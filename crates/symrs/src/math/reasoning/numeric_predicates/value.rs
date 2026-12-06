use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};

use crate::math::rational_function::RationalFunction;
use crate::{Expr, ExprView};

use super::estimate::{estimate_difference, estimate_expression};
use super::{MAX_COEFFICIENT_BITS, MAX_EXPRESSION_DEPTH, MAX_EXPRESSION_NODES, MAX_INTEGER_POWER};

pub(super) fn exact_rational_value(expression: &Expr) -> Option<BigRational> {
    if let Some(value) = expression.as_rational() {
        return Some(value.clone());
    }
    let _estimate = estimate_expression(expression)?;
    RationalFunction::from_expr_algebraic(expression)
        .ok()?
        .as_rational()
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct ExactGaussianRational {
    real: BigRational,
    imaginary: BigRational,
}

impl ExactGaussianRational {
    fn zero() -> Self {
        Self {
            real: BigRational::zero(),
            imaginary: BigRational::zero(),
        }
    }

    fn one() -> Self {
        Self {
            real: BigRational::one(),
            imaginary: BigRational::zero(),
        }
    }

    fn rational(value: BigRational) -> Self {
        Self {
            real: value,
            imaginary: BigRational::zero(),
        }
    }

    fn imaginary_unit() -> Self {
        Self {
            real: BigRational::zero(),
            imaginary: BigRational::one(),
        }
    }

    fn add(&self, other: &Self) -> Option<Self> {
        if !self.within_coefficient_budget()
            || !other.within_coefficient_budget()
            || self
                .coefficient_bits()
                .saturating_add(other.coefficient_bits())
                .saturating_add(1)
                > MAX_COEFFICIENT_BITS
        {
            return None;
        }
        let result = Self {
            real: &self.real + &other.real,
            imaginary: &self.imaginary + &other.imaginary,
        };
        result.within_coefficient_budget().then_some(result)
    }

    fn multiply(&self, other: &Self) -> Option<Self> {
        if !self.within_coefficient_budget()
            || !other.within_coefficient_budget()
            || self
                .coefficient_bits()
                .saturating_add(other.coefficient_bits())
                .saturating_add(2)
                > MAX_COEFFICIENT_BITS
        {
            return None;
        }
        let result = Self {
            real: &self.real * &other.real - &self.imaginary * &other.imaginary,
            imaginary: &self.real * &other.imaginary + &self.imaginary * &other.real,
        };
        result.within_coefficient_budget().then_some(result)
    }

    fn reciprocal(&self) -> Option<Self> {
        if self.coefficient_bits().saturating_mul(2).saturating_add(2) > MAX_COEFFICIENT_BITS {
            return None;
        }
        let norm = &self.real * &self.real + &self.imaginary * &self.imaginary;
        if norm.is_zero() {
            return None;
        }
        let result = Self {
            real: &self.real / &norm,
            imaginary: -(&self.imaginary / &norm),
        };
        result.within_coefficient_budget().then_some(result)
    }

    fn coefficient_bits(&self) -> u64 {
        rational_coefficient_bits(&self.real)
            .saturating_add(rational_coefficient_bits(&self.imaginary))
    }

    fn within_coefficient_budget(&self) -> bool {
        self.coefficient_bits() <= MAX_COEFFICIENT_BITS
    }
}

fn rational_coefficient_bits(value: &BigRational) -> u64 {
    value.numer().bits().saturating_add(value.denom().bits())
}

pub(super) fn exact_gaussian_rational_value(expression: &Expr) -> Option<ExactGaussianRational> {
    if !expression.domain_conditions().is_empty() || expression.node_count() > MAX_EXPRESSION_NODES
    {
        return None;
    }
    exact_gaussian_rational_value_bounded(expression, 0)
}

fn exact_gaussian_rational_value_bounded(
    expression: &Expr,
    depth: usize,
) -> Option<ExactGaussianRational> {
    if depth > MAX_EXPRESSION_DEPTH {
        return None;
    }
    match expression.view() {
        ExprView::Rational(value) => Some(ExactGaussianRational::rational(value.clone())),
        ExprView::Add(terms) => terms
            .iter()
            .try_fold(ExactGaussianRational::zero(), |sum, term| {
                sum.add(&exact_gaussian_rational_value_bounded(term, depth + 1)?)
            }),
        ExprView::Mul(factors) => {
            factors
                .iter()
                .try_fold(ExactGaussianRational::one(), |product, factor| {
                    product.multiply(&exact_gaussian_rational_value_bounded(factor, depth + 1)?)
                })
        }
        ExprView::Pow { base, exponent } => {
            let exponent = exponent.to_i32()?;
            let power = exponent.unsigned_abs() as usize;
            if power > MAX_INTEGER_POWER {
                return None;
            }
            let mut factor = exact_gaussian_rational_value_bounded(base, depth + 1)?;
            if exponent.is_negative() {
                factor = factor.reciprocal()?;
            }
            let mut result = ExactGaussianRational::one();
            let mut remaining = power;
            while remaining > 0 {
                if remaining & 1 == 1 {
                    result = result.multiply(&factor)?;
                }
                remaining >>= 1;
                if remaining > 0 {
                    factor = factor.multiply(&factor)?;
                }
            }
            Some(result)
        }
        ExprView::Function { function, args } if function.name() == "I" && args.is_empty() => {
            Some(ExactGaussianRational::imaginary_unit())
        }
        ExprView::Symbol(_) | ExprView::RationalPow { .. } | ExprView::Function { .. } => None,
    }
}

pub(super) fn exact_difference_value(left: &Expr, right: &Expr) -> Option<BigRational> {
    if let (Some(left), Some(right)) = (exact_rational_value(left), exact_rational_value(right)) {
        return Some(left - right);
    }
    let _estimate = estimate_difference(left, right)?;
    let left = RationalFunction::from_expr_algebraic(left).ok()?;
    let right = RationalFunction::from_expr_algebraic(right).ok()?;
    left.sub(&right).ok()?.as_rational()
}

pub(super) fn same_rational_function_value(left: &Expr, right: &Expr) -> Option<bool> {
    if left == right {
        return Some(true);
    }
    let _estimate = estimate_difference(left, right)?;
    let left = RationalFunction::from_expr_algebraic(left).ok()?;
    let right = RationalFunction::from_expr_algebraic(right).ok()?;
    Some(left == right)
}
