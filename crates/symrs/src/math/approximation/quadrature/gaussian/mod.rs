//! Gaussian quadrature rules for classical measures and prescribed endpoints.

mod matrix;
mod measure;

use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use symrs_algebra::high_precision::{BinaryPrecision, HighPrecisionReal};

use crate::{Expr, ExprError};

pub use measure::{GaussianFamily, GaussianRuleError, RadauEndpoint};
use measure::{Measure, exact, integer, rational};

/// A quadrature rule with exact symbolic nodes and weights.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExactGaussianRule {
    degree: usize,
    points: Vec<(Expr, Expr)>,
}

impl ExactGaussianRule {
    /// The highest polynomial degree integrated exactly by this rule.
    pub const fn degree_of_exactness(&self) -> usize {
        self.degree
    }

    /// The `(node, weight)` pairs in ascending node order.
    pub fn nodes_and_weights(&self) -> &[(Expr, Expr)] {
        &self.points
    }
}

/// A rounded approximation to a Gaussian quadrature rule.
#[derive(Clone, Debug, PartialEq)]
pub struct NumericalGaussianRule<T> {
    degree: usize,
    points: Vec<(T, T)>,
}

impl<T> NumericalGaussianRule<T> {
    /// The degree of exactness of the mathematical rule before rounding.
    pub const fn degree_of_exactness(&self) -> usize {
        self.degree
    }

    /// The `(node, weight)` pairs in ascending node order.
    pub fn nodes_and_weights(&self) -> &[(T, T)] {
        &self.points
    }
}

/// Constructs an exact rule for order one or two, or order three for a symmetric measure
/// with symmetric endpoint constraints. Some Jacobi weights contain symbolic Gamma factors.
///
/// # Errors
/// Rejects invalid orders or parameters, unsupported exact orders, or rejected expression terms.
/// Jacobi parameter numerators and denominators must each fit in 256 bits,
/// and `alpha + beta + 1` must be at most 16384.
pub fn gaussian_rule_exact(
    family: &GaussianFamily,
    order: usize,
) -> Result<ExactGaussianRule, GaussianRuleError> {
    let measure = Measure::new(family, order)?;
    let symmetric_three = order == 3 && measure.is_symmetric();
    if order > 2 && !symmetric_three {
        return Err(GaussianRuleError::UnsupportedExactOrder { order });
    }

    let mass = measure.exact_mass()?;
    let coefficients = measure.coefficients();
    let [(d0, _), rest @ ..] = coefficients.as_slice() else {
        unreachable!("validated order is positive");
    };
    let points = match rest {
        [] => vec![(exact(d0.clone()), mass)],
        [(d1, b1)] => exact_two(d0, d1, b1, mass)?,
        [(_, b1), (_, b2)] if symmetric_three => {
            let sum = b1 + b2;
            let radius = sqrt(sum.clone())?;
            let outer = Expr::mul([mass.clone(), exact(b1 / (integer(2) * &sum))]);
            let middle = Expr::mul([mass, exact(b2 / sum)]);
            vec![
                (negate(radius.clone()), outer.clone()),
                (Expr::integer(0), middle),
                (radius, outer),
            ]
        }
        _ => unreachable!("unsupported exact order rejected above"),
    };
    Ok(ExactGaussianRule {
        degree: measure.degree(),
        points,
    })
}

/// Constructs a numerical rule with the requested fixed binary fractional precision.
///
/// The Golub–Welsch tridiagonal eigenproblem and weights use working guard bits
/// where the backend permits. The result is not certified or necessarily correctly rounded.
///
/// # Errors
/// Rejects orders outside `1..=128` (`2..=128` for Lobatto), invalid Jacobi exponents
/// or components larger than 256 bits, insufficient output precision, and numeric limits.
pub fn gaussian_rule(
    family: &GaussianFamily,
    order: usize,
    precision: BinaryPrecision,
) -> Result<NumericalGaussianRule<HighPrecisionReal>, GaussianRuleError> {
    numerical_rule(family, order, precision, |node, weight| {
        Ok((
            node.with_precision(precision)?,
            HighPrecisionReal::from_rational(&weight, precision)?,
        ))
    })
}

/// Constructs a numerical rule in binary64, using extended precision for intermediate work.
///
/// # Errors
/// Rejects the same invalid orders and parameters as [`gaussian_rule`], numeric limits,
/// or a result that cannot represent distinct nodes and positive weights in binary64.
pub fn gaussian_rule_f64(
    family: &GaussianFamily,
    order: usize,
) -> Result<NumericalGaussianRule<f64>, GaussianRuleError> {
    let precision = BinaryPrecision::new(f64::MANTISSA_DIGITS)?;
    numerical_rule(family, order, precision, |node, weight| {
        let finite = |value: Option<f64>| {
            value
                .filter(|x| x.is_finite())
                .ok_or(GaussianRuleError::InsufficientPrecision)
        };
        Ok((finite(node.to_f64())?, finite(weight.to_f64())?))
    })
}

fn numerical_rule<T: Ordinate>(
    family: &GaussianFamily,
    order: usize,
    precision: BinaryPrecision,
    convert: impl Fn(HighPrecisionReal, BigRational) -> Result<(T, T), GaussianRuleError>,
) -> Result<NumericalGaussianRule<T>, GaussianRuleError> {
    let measure = Measure::new(family, order)?;
    let points = matrix::golub_welsch(&measure, precision)?
        .into_iter()
        .map(|(node, weight)| convert(node, weight))
        .collect::<Result<Vec<_>, _>>()?;
    let (left, right) = measure.support();
    for (index, (node, weight)) in points.iter().enumerate() {
        if weight.compare_integer(0) != Ordering::Greater
            || (index > 0 && node.compare(&points[index - 1].0) != Ordering::Greater)
            || (measure.fixed_node(index).is_none()
                && (left.is_some_and(|x| node.compare_integer(x) != Ordering::Greater)
                    || right.is_some_and(|x| node.compare_integer(x) != Ordering::Less)))
        {
            return Err(GaussianRuleError::InsufficientPrecision);
        }
    }
    Ok(NumericalGaussianRule {
        degree: measure.degree(),
        points,
    })
}

// Check the public representation only after rounding, with binary64 using numerical ordering.
trait Ordinate {
    fn compare(&self, other: &Self) -> Ordering;
    fn compare_integer(&self, other: i32) -> Ordering;
}

impl Ordinate for f64 {
    fn compare(&self, other: &Self) -> Ordering {
        self.partial_cmp(other)
            .expect("converted ordinates are finite")
    }

    fn compare_integer(&self, other: i32) -> Ordering {
        self.compare(&f64::from(other))
    }
}

impl Ordinate for HighPrecisionReal {
    fn compare(&self, other: &Self) -> Ordering {
        self.compare(other)
            .expect("output ordinates have the same precision")
    }

    fn compare_integer(&self, other: i32) -> Ordering {
        self.to_rational().cmp(&integer(other))
    }
}

fn exact_two(
    d0: &BigRational,
    d1: &BigRational,
    b1: &BigRational,
    mass: Expr,
) -> Result<Vec<(Expr, Expr)>, GaussianRuleError> {
    let mean = (d0 + d1) / integer(2);
    let delta = (d0 - d1) / integer(2);
    let squared_radius = &delta * &delta + b1;
    let radius = sqrt(squared_radius.clone())?;
    let shift = if delta.is_zero() {
        Expr::integer(0)
    } else {
        Expr::mul([exact(delta), sqrt(squared_radius.recip())?])
    };
    let half_mass = Expr::mul([mass, exact(rational(1, 2))]);
    Ok(vec![
        (
            Expr::add([exact(mean.clone()), negate(radius.clone())]),
            Expr::mul([
                half_mass.clone(),
                Expr::add([Expr::integer(1), negate(shift.clone())]),
            ]),
        ),
        (
            Expr::add([exact(mean), radius]),
            Expr::mul([half_mass, Expr::add([Expr::integer(1), shift])]),
        ),
    ])
}

fn sqrt(value: BigRational) -> Result<Expr, ExprError> {
    Expr::pow_rational(exact(value), rational(1, 2))
}

fn negate(value: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), value])
}

#[cfg(test)]
mod tests;
