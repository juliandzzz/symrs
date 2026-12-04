//! Exact distributional calculus on the real line.

mod piecewise;
mod regularity;
mod transforms;

use std::slice;

use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use thiserror::Error;

use crate::math::analysis::calculus::{DifferentiationError, differentiate};
use crate::math::analysis::integral_transforms::{dirac_delta, heaviside};
use crate::{
    ElementarySimplifyError, Expr, ExprError, ExprView, PiecewiseError, PolynomialUtilityOutcome,
    RealAlgebraicError, Symbol, coefficient_in_variable, polynomial_q_in_degree_at_most,
};

pub use piecewise::{PiecewiseDerivative, piecewise_distributional_derivative};
pub use transforms::{
    BoundarySide, KramersKronigInput, hilbert_transform, kramers_kronig,
    principal_value_reciprocal, sokhotski_plemelj,
};

use regularity::{Region, check_work, evaluate_trace, validate_domain, validate_smooth_value};

/// Largest requested derivative or Dirac delta order supported by this module.
pub const MAX_DISTRIBUTION_ORDER: usize = 16;

/// Rejection of an input outside the exact distributional calculus.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum DistributionError {
    /// A derivative order exceeds the documented bound.
    #[error("distribution derivative order {order} exceeds {MAX_DISTRIBUTION_ORDER}")]
    OrderLimit {
        /// Requested or generated order.
        order: usize,
    },
    /// The order encoded by a Dirac delta head is not a nonnegative integer.
    #[error("DiracDelta derivative order must be a nonnegative integer")]
    InvalidDeltaOrder,
    /// An argument requiring a unique simple real zero is not rational affine.
    #[error("expected an unrestricted rational affine argument with nonzero slope")]
    InvalidAffineArgument,
    /// The needed ordinary smoothness or domain could not be established.
    #[error("cannot certify smoothness and definedness on the required real region")]
    NotSmooth,
    /// The predicate does not belong to the supported comparison grammar.
    #[error("unsupported piecewise condition in branch {branch}")]
    UnsupportedPiecewiseCondition {
        /// Zero-based index in the ordered input.
        branch: usize,
    },
    /// No branch covers an open interval of the real line.
    #[error("the ordered piecewise function leaves an open interval uncovered")]
    UncoveredPiecewiseInterval,
    /// A singular term is not a supported distributional derivative input.
    #[error("unsupported distributional expression or product")]
    UnsupportedDistribution,
    /// The requested Hilbert transform is outside the supported exact table.
    #[error("input is outside the exact Hilbert transform table")]
    UnsupportedHilbertInput,
    /// A fixed expression-size bound was exceeded.
    #[error("distributional expression exceeds the {limit}-node limit")]
    ExpressionLimit {
        /// Largest accepted DAG size.
        limit: usize,
    },
    /// The resolved partition exceeds the exact Piecewise branch budget.
    #[error(transparent)]
    Piecewise(#[from] PiecewiseError),
    /// Ordinary differentiation of a regular term failed.
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    /// A checked expression operation failed.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// Exact normalization of a boundary value failed.
    #[error(transparent)]
    Simplification(#[from] ElementarySimplifyError),
    /// Exact root certification for a regularity condition failed.
    #[error(transparent)]
    RealAlgebraic(#[from] RealAlgebraicError),
}

/// Differentiates a finite linear combination of smooth functions, affine
/// `Heaviside`, `abs`, and `DiracDelta(u[, n])` on the real line. Free
/// parameters are real. Singular terms may have factors independent of `x`.
/// `DiracDelta(u, n)` differentiates in its argument; the result uses unit
/// slope and incorporates the affine scaling into its coefficient.
/// The first derivative of `abs` uses `sign(u) = 2 Heaviside(u) - 1`.
/// Order zero returns the input unchanged.
///
/// # Errors
/// Rejects unsupported products, malformed distribution heads, uncertified
/// real-line domains, and orders above [`MAX_DISTRIBUTION_ORDER`].
pub fn distributional_derivative(
    expression: &Expr,
    variable: &Symbol,
    order: usize,
) -> Result<Expr, DistributionError> {
    check_order(order)?;
    check_work(expression)?;
    if order == 0 {
        return Ok(expression.clone());
    }
    validate_domain(expression, variable, Region::WHOLE_LINE)?;
    let derivative = addends(expression)
        .iter()
        .map(|term| derivative_term(term, variable, order))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Expr::add(derivative).with_conditions(expression.domain_conditions().iter().cloned()))
}

/// Expresses `δ⁽ⁿ⁾(a x + b)` in the unit-slope basis at `-b/a`, with the
/// coefficient `1/(|a| aⁿ)`. Differentiation is with respect to the argument.
///
/// # Errors
/// Rejects guarded or non-rational-affine arguments, zero slope, or an order
/// above [`MAX_DISTRIBUTION_ORDER`].
pub fn dirac_delta_derivative(
    argument: &Expr,
    variable: &Symbol,
    order: usize,
) -> Result<Expr, DistributionError> {
    check_order(order)?;
    let affine = Affine::parse(argument, variable)?;
    Ok(rational(affine.delta_weight(order)) * delta(affine.shift(variable), order))
}

/// Evaluates the action of `δ⁽ⁿ⁾(a x + b)` on a test expression smooth near
/// `c = -b/a`: `(-1)ⁿ f⁽ⁿ⁾(c) / (|a| aⁿ)`.
///
/// # Errors
/// Rejects invalid affine arguments, excessive orders, and expressions not
/// certified smooth at the support. No global decay condition is needed for
/// a distribution supported at a single point.
pub fn sift_dirac_delta_derivative(
    multiplier: &Expr,
    argument: &Expr,
    variable: &Symbol,
    order: usize,
) -> Result<Expr, DistributionError> {
    check_order(order)?;
    let affine = Affine::parse(argument, variable)?;
    check_work(multiplier)?;
    validate_smooth_value(multiplier)?;
    validate_domain(multiplier, variable, Region::At(&affine.center))?;
    let jet = regular_derivative(multiplier, variable, order)?;
    let trace = evaluate_trace(&jet, variable, &affine.center)?;
    let weight = affine.delta_weight(order);
    Ok(rational(if order.is_multiple_of(2) {
        weight
    } else {
        -weight
    }) * trace)
}

fn derivative_term(
    term: &Expr,
    variable: &Symbol,
    order: usize,
) -> Result<Expr, DistributionError> {
    let factors = match term.view() {
        ExprView::Mul(factors) => factors,
        _ => slice::from_ref(term),
    };
    let mut special = factors.iter().filter_map(|factor| match factor.view() {
        ExprView::Function { function, args }
            if matches!(function.name(), "Heaviside" | "abs" | "Abs" | "DiracDelta") =>
        {
            Some((factor, function.name(), args))
        }
        _ => None,
    });
    let Some((head, name, args)) = special.next() else {
        validate_smooth_value(term)?;
        return regular_derivative(term, variable, order);
    };
    if special.next().is_some() {
        return Err(DistributionError::UnsupportedDistribution);
    }
    let coefficient = Expr::mul(factors.iter().filter(|factor| *factor != head).cloned());
    if coefficient.contains_symbol(variable) {
        return Err(DistributionError::UnsupportedDistribution);
    }
    validate_smooth_value(&coefficient)?;
    let value = match (name, args) {
        ("Heaviside", [arg]) => {
            let affine = Affine::parse(arg, variable)?;
            rational(affine.slope.signum()) * delta(affine.shift(variable), order - 1)
        }
        ("abs" | "Abs", [arg]) => {
            let affine = Affine::parse(arg, variable)?;
            let magnitude = rational(affine.slope.abs());
            if order == 1 {
                2 * &magnitude * heaviside(affine.shift(variable)) - magnitude
            } else {
                2 * magnitude * delta(affine.shift(variable), order - 2)
            }
        }
        ("DiracDelta", [arg] | [arg, _]) => {
            let affine = Affine::parse(arg, variable)?;
            let prior_order = match args.get(1) {
                Some(value) => {
                    let n = value
                        .as_rational()
                        .filter(|n| n.is_integer() && !n.is_negative())
                        .ok_or(DistributionError::InvalidDeltaOrder)?;
                    let n = n
                        .to_usize()
                        .ok_or(DistributionError::OrderLimit { order: usize::MAX })?;
                    check_order(n)?;
                    n
                }
                None => 0,
            };
            check_order(prior_order + order)?;
            rational(affine.delta_weight(prior_order))
                * delta(affine.shift(variable), prior_order + order)
        }
        _ => return Err(DistributionError::UnsupportedDistribution),
    };
    Ok(Expr::add(
        addends(&value).iter().map(|term| &coefficient * term),
    ))
}

fn regular_derivative(
    expression: &Expr,
    variable: &Symbol,
    order: usize,
) -> Result<Expr, DistributionError> {
    let mut result = expression.clone();
    for _ in 0..order {
        result = differentiate(&result, variable)?;
        check_work(&result)?;
    }
    Ok(result)
}

fn check_order(order: usize) -> Result<(), DistributionError> {
    if order > MAX_DISTRIBUTION_ORDER {
        return Err(DistributionError::OrderLimit { order });
    }
    Ok(())
}

fn delta(argument: Expr, order: usize) -> Expr {
    if order == 0 {
        dirac_delta(argument)
    } else {
        Expr::apply("DiracDelta", [argument, Expr::integer(order)])
    }
}

struct Affine {
    slope: BigRational,
    center: BigRational,
}

impl Affine {
    fn parse(argument: &Expr, variable: &Symbol) -> Result<Self, DistributionError> {
        check_work(argument)?;
        let [intercept, slope] = rational_coefficients(argument, variable)
            .filter(|[_, slope]: &[BigRational; 2]| !slope.is_zero())
            .ok_or(DistributionError::InvalidAffineArgument)?;
        let center = -intercept / &slope;
        Ok(Self { slope, center })
    }

    fn shift(&self, variable: &Symbol) -> Expr {
        shift(variable, &self.center)
    }

    fn delta_weight(&self, order: usize) -> BigRational {
        self.slope.pow(-(order as i32)) / self.slope.abs()
    }
}

fn shift(variable: &Symbol, center: &BigRational) -> Expr {
    Expr::from(variable) - rational(center.clone())
}

fn rational(value: BigRational) -> Expr {
    Expr::from_normalized_rational(value)
}

fn rational_coefficients<const N: usize>(
    expression: &Expr,
    variable: &Symbol,
) -> Option<[BigRational; N]> {
    if !expression.domain_conditions().is_empty() {
        return None;
    }
    let coefficients: [Expr; N] = coefficients(expression, variable)?;
    let mut values = std::array::from_fn(|_| BigRational::zero());
    for (value, coefficient) in values.iter_mut().zip(coefficients) {
        *value = coefficient.as_rational()?.clone();
    }
    Some(values)
}

fn coefficients<const N: usize>(expression: &Expr, variable: &Symbol) -> Option<[Expr; N]> {
    if polynomial_q_in_degree_at_most(expression, variable, (N - 1) as u32)
        != PolynomialUtilityOutcome::Value(true)
    {
        return None;
    }
    let mut values = std::array::from_fn(|_| Expr::integer(0));
    for (n, value) in values.iter_mut().enumerate() {
        let PolynomialUtilityOutcome::Value(coefficient) =
            coefficient_in_variable(expression, variable, n as u32)
        else {
            return None;
        };
        *value = coefficient;
    }
    Some(values)
}

fn addends(expression: &Expr) -> &[Expr] {
    match expression.view() {
        ExprView::Add(terms) => terms,
        _ => slice::from_ref(expression),
    }
}

#[cfg(test)]
mod tests;
