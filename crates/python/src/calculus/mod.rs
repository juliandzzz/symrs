//! Exact calculus, transforms, integration, and summation bindings.

mod advanced;
mod integral_transforms;
mod integrate;
mod local_expansions;
mod pi_interval;
mod steps;
mod summation;

use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use pyo3::prelude::*;
use symrs::math::puiseux_power_series;
use symrs::{
    Expr, ExprView, Symbol, differentiate, rational_taylor_series_at_point, substitute,
    taylor_series,
};

use crate::support::symrs_error;

pub(crate) use steps::{PyStepOverview, integrate_with_overview};

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyStepOverview>()?;
    integrate::register(module)?;
    summation::register(module)?;
    integral_transforms::register(module)?;
    local_expansions::register(module)?;
    advanced::register(module)
}

/// Expands `expression` in powers of `variable - point` through `order`.
pub(crate) fn series_at_point(
    expression: &Expr,
    variable: &Symbol,
    point: &BigRational,
    order: usize,
) -> PyResult<Expr> {
    if point.is_zero() {
        let power_base = match expression.view() {
            ExprView::RationalPow { base, .. } => Some(base),
            ExprView::Function {
                function,
                args: [base, exponent],
            } if function.name() == "real_power"
                && exponent
                    .as_rational()
                    .is_some_and(|value| !value.is_integer()) =>
            {
                Some(base)
            }
            _ => None,
        };
        if let Some(base) = power_base
            && evaluate_at_zero(base, variable)?
                .as_rational()
                .is_some_and(Zero::is_zero)
        {
            return puiseux_power_series(expression, variable, order).map_err(symrs_error);
        }
        if let Ok(series) = taylor_series(expression, variable, order) {
            return Ok(series.to_expr());
        }
    } else if let Ok(series) = rational_taylor_series_at_point(expression, variable, point, order) {
        return Ok(coefficient_series(series.coefficients(), variable, point));
    }
    derivative_series(expression, variable, point, order)
}

fn shift_expression(variable: &Symbol, point: &BigRational) -> Expr {
    let symbol = Expr::symbol(variable.name());
    if point.is_zero() {
        symbol
    } else {
        Expr::add([symbol, Expr::from_normalized_rational(-point.clone())])
    }
}

fn coefficient_series(
    coefficients: &[BigRational],
    variable: &Symbol,
    point: &BigRational,
) -> Expr {
    let shift = shift_expression(variable, point);
    let mut terms = Vec::new();
    let mut power = Expr::integer(1);
    for coefficient in coefficients {
        if !coefficient.is_zero() {
            terms.push(Expr::mul([
                Expr::from_normalized_rational(coefficient.clone()),
                power.clone(),
            ]));
        }
        power *= &shift;
    }
    Expr::add(terms)
}

fn derivative_series(
    expression: &Expr,
    variable: &Symbol,
    point: &BigRational,
    order: usize,
) -> PyResult<Expr> {
    let symbol = Expr::symbol(variable.name());
    let translated = if point.is_zero() {
        expression.clone()
    } else {
        let local = Expr::add([
            symbol.clone(),
            Expr::from_normalized_rational(point.clone()),
        ]);
        substitute(expression, &HashMap::from([(symbol, local)])).map_err(symrs_error)?
    };
    let shift = shift_expression(variable, point);
    let mut terms = Vec::new();
    let mut current = translated;
    let mut factorial = BigInt::one();
    let mut power = Expr::integer(1);
    for degree in 0..=order {
        if degree > 0 {
            factorial *= BigInt::from(degree);
            current = differentiate(&current, variable).map_err(symrs_error)?;
        }
        let value = evaluate_at_zero(&current, variable)?;
        if !value.as_rational().is_some_and(BigRational::is_zero) {
            terms.push(Expr::mul([
                value,
                Expr::from_normalized_rational(BigRational::new(BigInt::one(), factorial.clone())),
                power.clone(),
            ]));
        }
        power *= &shift;
    }
    Ok(Expr::add(terms))
}

fn evaluate_at_zero(expression: &Expr, variable: &Symbol) -> PyResult<Expr> {
    match expression.view() {
        ExprView::Rational(_) => Ok(expression.clone()),
        ExprView::Symbol(symbol) if symbol == variable => Ok(Expr::integer(0)),
        ExprView::Symbol(_) => Ok(expression.clone()),
        ExprView::Add(terms) => {
            let evaluated = terms
                .iter()
                .map(|term| evaluate_at_zero(term, variable))
                .collect::<PyResult<Vec<_>>>()?;
            Ok(Expr::add(evaluated))
        }
        ExprView::Mul(factors) => {
            let evaluated = factors
                .iter()
                .map(|factor| evaluate_at_zero(factor, variable))
                .collect::<PyResult<Vec<_>>>()?;
            Ok(Expr::mul(evaluated))
        }
        ExprView::Pow { base, exponent } => {
            Expr::pow(evaluate_at_zero(base, variable)?, exponent.clone()).map_err(symrs_error)
        }
        ExprView::RationalPow { base, exponent } => {
            Expr::pow_rational(evaluate_at_zero(base, variable)?, exponent.clone())
                .map_err(symrs_error)
        }
        ExprView::Function { function, args } => {
            let evaluated = args
                .iter()
                .map(|argument| evaluate_at_zero(argument, variable))
                .collect::<PyResult<Vec<_>>>()?;
            Ok(fold_function(function.name(), evaluated))
        }
    }
}

fn fold_function(name: &str, args: Vec<Expr>) -> Expr {
    let Some(value) = args.first().and_then(Expr::as_rational) else {
        return Expr::apply(name, args);
    };
    let zero = value.is_zero();
    let one = value.is_one();
    let folded = match name {
        "exp" | "cos" | "cosh" if zero => Some(Expr::integer(1)),
        "sin" | "sinh" | "tan" | "tanh" | "ArcTan" | "ArcSin" | "ArcSinh" | "ArcTanh"
        | "log_abs"
            if zero =>
        {
            Some(Expr::integer(0))
        }
        "log" | "log_abs" if one => Some(Expr::integer(0)),
        "sqrt" if one => Some(Expr::integer(1)),
        _ => None,
    };
    folded.unwrap_or_else(|| Expr::apply(name, args))
}
