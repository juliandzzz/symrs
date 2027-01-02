//! Exact calculus, transforms, integration, and summation bindings.

mod advanced;
mod integral_transforms;
mod integrate;
mod limit_result;
mod local_expansions;
mod risch;
mod steps;
mod summation;

use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::Zero;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs::math::multivariate_series::multivariate_taylor;
use symrs::math::{
    LaurentError, LimitLimits, limit_at_with_assumptions, puiseux_power_series, puiseux_series_at,
    rational_taylor_series_at_point, symbolic_laurent_series, symbolic_taylor_series,
};
use symrs::{
    Expr, GeneralLimitOutcome, LimitDirection, LimitTarget, LimitValue, Symbol, substitute,
    taylor_series,
};

use crate::core::PyExpr;
use crate::core::assumptions::{
    parameter_assumptions, simplify_conditions_with_assumptions, strip_symbol_declarations,
};
use crate::support::symrs_error;

pub(crate) use integrate::primitive;
pub(crate) use limit_result::{PyComplexLimitResult, PyLimitResult, PyPiecewiseLimitResult};
pub(crate) use steps::{PyStepOverview, integrate_with_overview};

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyStepOverview>()?;
    module.add_class::<PyLimitResult>()?;
    module.add_class::<PyPiecewiseLimitResult>()?;
    module.add_class::<PyComplexLimitResult>()?;
    integrate::register(module)?;
    summation::register(module)?;
    integral_transforms::register(module)?;
    local_expansions::register(module)?;
    risch::register(module)?;
    advanced::register(module)
}

pub(crate) fn bind_limit_at(
    py: Python<'_>,
    expression: &Expr,
    variable: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    direction: LimitDirection,
) -> PyResult<PyLimitResult> {
    let variable = PyExpr::coerce_symbol(variable)?;
    let mut target = PyExpr::limit_target(target)?;
    let mut parameter_source = expression.clone();
    match &mut target {
        LimitTarget::AtRational {
            direction: side, ..
        } => *side = direction,
        LimitTarget::AtExpression {
            point,
            direction: side,
        } => {
            *side = direction;
            parameter_source =
                parameter_source.with_conditions(point.domain_conditions().iter().cloned());
            *point = strip_symbol_declarations(point);
        }
        _ if direction != LimitDirection::Both => {
            return Err(PyValueError::new_err(
                "a one-sided limit requires a finite target",
            ));
        }
        _ => {}
    }
    let assumptions = parameter_assumptions(&parameter_source, &variable)?;
    let expression = strip_symbol_declarations(expression);
    let mut outcome = py
        .detach(|| {
            limit_at_with_assumptions(
                &expression,
                &variable,
                target,
                LimitLimits::default(),
                &assumptions,
            )
        })
        .map_err(symrs_error)?;
    if let GeneralLimitOutcome::Certified(result) = &mut outcome
        && let LimitValue::Finite(value) = &mut result.value
    {
        *value = simplify_conditions_with_assumptions(value.clone(), Some(&assumptions));
    }
    PyLimitResult::from_outcome(outcome)
}

pub(crate) fn bind_piecewise_limit_at(
    py: Python<'_>,
    expression: &Expr,
    variable: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    direction: LimitDirection,
) -> PyResult<PyPiecewiseLimitResult> {
    let variable = PyExpr::coerce_symbol(variable)?;
    let mut target = PyExpr::limit_target(target)?;
    let mut parameter_source = expression.clone();
    match &mut target {
        LimitTarget::AtRational {
            direction: side, ..
        } => *side = direction,
        LimitTarget::AtExpression {
            point,
            direction: side,
        } => {
            *side = direction;
            parameter_source =
                parameter_source.with_conditions(point.domain_conditions().iter().cloned());
            *point = strip_symbol_declarations(point);
        }
        _ if direction != LimitDirection::Both => {
            return Err(PyValueError::new_err(
                "a one-sided limit requires a finite target",
            ));
        }
        _ => {}
    }
    let assumptions = parameter_assumptions(&parameter_source, &variable)?;
    let expression = strip_symbol_declarations(expression);
    let outcome = py
        .detach(|| {
            symrs::math::piecewise_limit_at_with_assumptions(
                &expression,
                &variable,
                target,
                LimitLimits::default(),
                &assumptions,
            )
        })
        .map_err(symrs_error)?;
    PyPiecewiseLimitResult::from_outcome(outcome)
}

/// Expands `expression` in powers of `variable - point` through `order`.
pub(crate) fn series_at_point(
    expression: &Expr,
    variable: &Symbol,
    point: &BigRational,
    order: usize,
) -> PyResult<Expr> {
    let assumptions = parameter_assumptions(expression, variable)?;
    let expression = &strip_symbol_declarations(expression);
    let result = if point.is_zero() {
        if let Ok(series) = taylor_series(expression, variable, order) {
            Some(series.to_expr())
        } else {
            None
        }
    } else if let Ok(series) = rational_taylor_series_at_point(expression, variable, point, order) {
        Some(coefficient_series(series.coefficients(), variable, point))
    } else {
        None
    };
    let result = match result {
        Some(series) => series,
        None => {
            let symbol = Expr::symbol(variable.name());
            let translated = if point.is_zero() {
                expression.clone()
            } else {
                let local = Expr::add([
                    symbol.clone(),
                    Expr::from_normalized_rational(point.clone()),
                ]);
                substitute(expression, &HashMap::from([(symbol.clone(), local)]))
                    .map_err(symrs_error)?
            };
            match puiseux_power_series(&translated, variable, order) {
                Ok(series) if point.is_zero() => series,
                Ok(series) => substitute(
                    &series,
                    &HashMap::from([(symbol, shift_expression(variable, point))]),
                )
                .map_err(symrs_error)?,
                Err(
                    LaurentError::ExpectedRationalPower
                    | LaurentError::UnsupportedSymbol { .. }
                    | LaurentError::UnsupportedFunction { .. }
                    | LaurentError::UncertifiedDomainCondition { .. }
                    | LaurentError::UnsupportedDomainPredicate { .. }
                    | LaurentError::NonRationalPowerCoefficient
                    | LaurentError::Taylor(_),
                ) => multivariate_taylor(
                    expression,
                    &[(
                        variable.clone(),
                        Expr::from_normalized_rational(point.clone()),
                    )],
                    order,
                )
                .map(|series| series.to_expr())
                .map_err(symrs_error)?,
                Err(error) => return Err(symrs_error(error)),
            }
        }
    };
    Ok(simplify_conditions_with_assumptions(
        result,
        Some(&assumptions),
    ))
}

/// Expands `expression` in powers of `variable - center` for symbolic or algebraic centers.
pub(crate) fn series_at_expr(
    expression: &Expr,
    variable: &Symbol,
    center: &Expr,
    order: usize,
) -> PyResult<Expr> {
    let assumptions = parameter_assumptions(expression, variable)?;
    let expression = &strip_symbol_declarations(expression);
    let result = match symbolic_taylor_series(expression, variable, center, order) {
        Ok(series) => series.to_expr(),
        Err(_) => match symbolic_laurent_series(expression, variable, center, order) {
            Ok(series) => series.to_expr(),
            Err(_) => puiseux_series_at(expression, variable, center, order)
                .map(|series| series.to_expr())
                .map_err(symrs_error)?,
        },
    };
    Ok(simplify_conditions_with_assumptions(
        result,
        Some(&assumptions),
    ))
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
