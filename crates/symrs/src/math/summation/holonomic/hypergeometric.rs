//! Exact shift quotients for hypergeometric terms.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};
use thiserror::Error;

use crate::math::rational_function::{RationalFunction, RationalFunctionError};
use crate::math::summation::gosper::shift_rational_function;
use crate::math::univariate::{PolynomialConversionError, UniPolynomial};
use crate::{Expr, ExprView, Polynomial, Symbol};

use super::support::HolonomicLimits;

/// Failure to express an expression as a hypergeometric term in one index.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum HypergeometricTermError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// The expression is not a product of rational, geometric, or gamma factors.
    #[error("expression is not a supported hypergeometric term in {0}")]
    Unsupported(String),
    /// A zero term has no forward shift quotient.
    #[error("a hypergeometric term must not be identically zero")]
    ZeroTerm,
    /// A constant gamma or factorial factor is undefined everywhere.
    #[error("a hypergeometric factor has a gamma pole")]
    GammaPole,
    /// A shift quotient needs a coefficient resource larger than the configured limit.
    #[error("{resource} needs {actual}, exceeding the limit {maximum}")]
    ResourceLimit {
        resource: &'static str,
        actual: usize,
        maximum: usize,
    },
    /// Exact rational-function arithmetic failed.
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    /// A polynomial coefficient conversion failed.
    #[error("cannot convert univariate polynomial: {0:?}")]
    PolynomialConversion(PolynomialConversionError),
}

impl From<PolynomialConversionError> for HypergeometricTermError {
    fn from(error: PolynomialConversionError) -> Self {
        Self::PolynomialConversion(error)
    }
}

/// Computes the exact forward quotient `T(k+1)/T(k)` of a hypergeometric term.
///
/// Supported factors are rational functions of the index, integer powers,
/// positive rational geometric powers, gamma factors with positive integer
/// linear argument slope, and products of those factors. Additional symbols
/// are treated as coefficient-field parameters.
pub fn hypergeometric_shift_quotient(
    expression: &Expr,
    index: &Symbol,
    limits: HolonomicLimits,
) -> Result<RationalFunction, HypergeometricTermError> {
    term_ratio(expression, index, limits)
}

fn term_ratio(
    expression: &Expr,
    index: &Symbol,
    limits: HolonomicLimits,
) -> Result<RationalFunction, HypergeometricTermError> {
    crate::check_cancelled()?;
    if let Ok(value) = RationalFunction::from_expr_algebraic(expression) {
        if value.is_zero() {
            return Err(HypergeometricTermError::ZeroTerm);
        }
        return rational_ratio(&value, index);
    }
    match expression.view() {
        ExprView::Mul(factors) => {
            let mut ratio = RationalFunction::one();
            for factor in factors {
                ratio = ratio.mul(&term_ratio(factor, index, limits)?)?;
            }
            Ok(ratio)
        }
        ExprView::Pow { base, exponent } => {
            let exponent = exponent
                .to_i64()
                .ok_or(HypergeometricTermError::ResourceLimit {
                    resource: "integer exponent",
                    actual: exponent.bits() as usize,
                    maximum: 63,
                })?;
            let ratio = term_ratio(base, index, limits)?;
            power_ratio(ratio, exponent, limits)
        }
        ExprView::Function { function, args } => match (function.name(), args) {
            ("gamma", [argument]) => gamma_ratio(argument, index, limits),
            ("factorial" | "Factorial", [argument]) => {
                let shifted = Expr::add([argument.clone(), Expr::integer(1)]);
                gamma_ratio(&shifted, index, limits)
            }
            ("real_power" | "Power" | "pow", [base, exponent]) => {
                geometric_ratio(base, exponent, index, limits)
            }
            _ => Err(HypergeometricTermError::Unsupported(
                index.name().to_owned(),
            )),
        },
        _ => Err(HypergeometricTermError::Unsupported(
            index.name().to_owned(),
        )),
    }
}

fn rational_ratio(
    value: &RationalFunction,
    index: &Symbol,
) -> Result<RationalFunction, HypergeometricTermError> {
    let shifted = shift_rational_function(value, index, 1)?;
    Ok(shifted.div(value)?)
}

fn power_ratio(
    mut ratio: RationalFunction,
    exponent: i64,
    limits: HolonomicLimits,
) -> Result<RationalFunction, HypergeometricTermError> {
    let magnitude = exponent.unsigned_abs();
    let magnitude =
        usize::try_from(magnitude).map_err(|_| HypergeometricTermError::ResourceLimit {
            resource: "integer exponent",
            actual: usize::MAX,
            maximum: limits.degree(),
        })?;
    limits
        .check_degree(magnitude)
        .map_err(|_| HypergeometricTermError::ResourceLimit {
            resource: "integer exponent",
            actual: magnitude,
            maximum: limits.degree(),
        })?;
    let power = u32::try_from(magnitude).map_err(|_| HypergeometricTermError::ResourceLimit {
        resource: "integer exponent",
        actual: magnitude,
        maximum: u32::MAX as usize,
    })?;
    ratio = ratio.pow(power)?;
    if exponent.is_negative() {
        ratio = ratio.reciprocal()?;
    }
    Ok(ratio)
}

fn gamma_ratio(
    argument: &Expr,
    index: &Symbol,
    limits: HolonomicLimits,
) -> Result<RationalFunction, HypergeometricTermError> {
    let polynomial = Polynomial::from_expr(argument)
        .map_err(|_| HypergeometricTermError::Unsupported(index.name().to_owned()))?;
    let dense = UniPolynomial::from_polynomial(&polynomial, index, 1)?;
    if dense.degree() <= Some(0) {
        let constant = dense.coefficient(0);
        if constant.is_integer() && !constant.is_positive() {
            return Err(HypergeometricTermError::GammaPole);
        }
        return Ok(RationalFunction::one());
    }
    let slope = dense.coefficient(1);
    if !slope.is_positive() || !slope.is_integer() {
        return Err(HypergeometricTermError::Unsupported(
            index.name().to_owned(),
        ));
    }
    let count = slope
        .to_integer()
        .to_usize()
        .ok_or(HypergeometricTermError::ResourceLimit {
            resource: "gamma argument slope",
            actual: usize::MAX,
            maximum: limits.degree(),
        })?;
    limits
        .check_degree(count)
        .map_err(|_| HypergeometricTermError::ResourceLimit {
            resource: "gamma argument slope",
            actual: count,
            maximum: limits.degree(),
        })?;
    let mut ratio = RationalFunction::one();
    let variable = RationalFunction::variable(index.clone());
    let leading = RationalFunction::from_rational(slope.clone());
    let constant = RationalFunction::from_rational(dense.coefficient(0).clone());
    for offset in 0..count {
        crate::check_cancelled()?;
        let factor =
            leading
                .mul(&variable)?
                .add(&constant)?
                .add(&RationalFunction::from_rational(BigRational::from_integer(
                    BigInt::from(offset),
                )))?;
        ratio = ratio.mul(&factor)?;
    }
    Ok(ratio)
}

fn geometric_ratio(
    base: &Expr,
    exponent: &Expr,
    index: &Symbol,
    limits: HolonomicLimits,
) -> Result<RationalFunction, HypergeometricTermError> {
    let base = base
        .as_rational()
        .filter(|value| value.is_positive())
        .ok_or(HypergeometricTermError::Unsupported(
            index.name().to_owned(),
        ))?;
    let polynomial = Polynomial::from_expr(exponent)
        .map_err(|_| HypergeometricTermError::Unsupported(index.name().to_owned()))?;
    let dense = UniPolynomial::from_polynomial(&polynomial, index, 1)?;
    let slope = match dense.degree() {
        None | Some(0) => return Ok(RationalFunction::one()),
        Some(1) => dense.coefficient(1),
        Some(_) => {
            return Err(HypergeometricTermError::Unsupported(
                index.name().to_owned(),
            ));
        }
    };
    if !slope.is_integer() {
        return Err(HypergeometricTermError::Unsupported(
            index.name().to_owned(),
        ));
    }
    let exponent = slope
        .to_integer()
        .to_i64()
        .ok_or(HypergeometricTermError::ResourceLimit {
            resource: "geometric exponent",
            actual: usize::MAX,
            maximum: limits.degree(),
        })?;
    let magnitude = usize::try_from(exponent.unsigned_abs()).unwrap_or(usize::MAX);
    limits
        .check_degree(magnitude)
        .map_err(|_| HypergeometricTermError::ResourceLimit {
            resource: "geometric exponent",
            actual: magnitude,
            maximum: limits.degree(),
        })?;
    let value =
        rational_integer_power(base, exponent).ok_or(HypergeometricTermError::ResourceLimit {
            resource: "geometric exponent",
            actual: exponent.unsigned_abs() as usize,
            maximum: limits.degree(),
        })?;
    Ok(RationalFunction::from_rational(value))
}

fn rational_integer_power(base: &BigRational, exponent: i64) -> Option<BigRational> {
    let magnitude = exponent.unsigned_abs().try_into().ok()?;
    let powered = base.pow(magnitude);
    Some(if exponent.is_negative() {
        BigRational::new(powered.denom().clone(), powered.numer().clone())
    } else {
        powered
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use num_rational::BigRational;

    use crate::Symbol;
    use crate::math::gamma;

    use super::{Expr, HolonomicLimits, HypergeometricTermError, hypergeometric_shift_quotient};

    #[test]
    fn constant_gamma_and_factorial_poles_have_no_shift_quotient() {
        let k = Symbol::new("k");
        let ratio = |head, n: i32| {
            hypergeometric_shift_quotient(
                &Expr::apply(head, [Expr::integer(n)]),
                &k,
                HolonomicLimits::default(),
            )
        };
        for (head, n) in [
            ("gamma", 0),
            ("gamma", -1),
            ("factorial", -1),
            ("Factorial", -2),
        ] {
            assert!(matches!(
                ratio(head, n),
                Err(HypergeometricTermError::GammaPole)
            ));
        }
        assert!(ratio("gamma", 1).unwrap().is_one());
        assert!(ratio("factorial", 0).unwrap().is_one());
    }

    #[test]
    fn gamma_term_has_a_rational_forward_quotient() {
        let k = Symbol::new("k");
        let term = Expr::mul([
            Expr::symbol(k.name()),
            gamma(&Expr::add([Expr::symbol(k.name()), Expr::integer(1)])).unwrap(),
        ]);
        let ratio = hypergeometric_shift_quotient(&term, &k, HolonomicLimits::default()).unwrap();
        for index in 1..5 {
            let value = ratio
                .evaluate(&HashMap::from([(
                    k.clone(),
                    BigRational::from_integer(index.into()),
                )]))
                .unwrap();
            let expected = BigRational::new(((index + 1) * (index + 1)).into(), index.into());
            assert_eq!(value, expected);
        }
        assert!(matches!(
            hypergeometric_shift_quotient(
                &Expr::apply("sin", [Expr::symbol(k.name())]),
                &k,
                HolonomicLimits::default()
            ),
            Err(HypergeometricTermError::Unsupported(_))
        ));
    }
}
