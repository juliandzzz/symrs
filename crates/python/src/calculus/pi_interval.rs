use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use pyo3::exceptions::{PyNotImplementedError, PyOverflowError};
use pyo3::prelude::*;
use symrs::{
    DefiniteIntegralUnsupported, ElementarySimplifyError, ExactConstant, Expr, ExprView, Symbol,
    differentiate, simplify_elementary, substitute,
};
use symrs_integrate::{IntegrateOptions, IntegrateOutcome, IntegrateStop};

use crate::support::symrs_error;

pub(super) fn integrate_pi_interval(
    integrand: &Expr,
    variable: &Symbol,
    lower: &Expr,
    upper: &Expr,
) -> PyResult<Expr> {
    let pi = Expr::exact_constant(ExactConstant::Pi);
    let lower_multiple = pi_multiple(lower, &pi).ok_or_else(unsupported_bounds)?;
    let upper_multiple = pi_multiple(upper, &pi).ok_or_else(unsupported_bounds)?;
    if lower_multiple >= upper_multiple {
        return Err(symrs_error(DefiniteIntegralUnsupported::InvalidInterval));
    }

    let primitive = verified_primitive(integrand, variable)?;
    let variable = Expr::symbol(variable.name());
    let at = |bound: &Expr| {
        substitute(
            &primitive,
            &HashMap::from([(variable.clone(), bound.clone())]),
        )
        .map_err(symrs_error)
    };
    let difference = Expr::add([at(upper)?, Expr::mul([Expr::integer(-1), at(lower)?])]);
    simplify_elementary(&difference).map_err(|error| match error {
        ElementarySimplifyError::ResourceLimit { .. } => {
            PyOverflowError::new_err(error.to_string())
        }
        ElementarySimplifyError::Unsupported(_) => {
            PyNotImplementedError::new_err(error.to_string())
        }
    })
}

fn pi_multiple(bound: &Expr, pi: &Expr) -> Option<BigRational> {
    if bound.as_rational().is_some_and(Zero::is_zero) {
        return Some(BigRational::zero());
    }
    if bound == pi {
        return Some(BigRational::one());
    }
    if let ExprView::Mul([coefficient, constant]) = bound.view()
        && constant == pi
    {
        return coefficient.as_rational().cloned();
    }
    None
}

fn unsupported_bounds() -> PyErr {
    PyNotImplementedError::new_err(
        "definite integration requires two rational bounds or two rational multiples of pi",
    )
}

fn verified_primitive(integrand: &Expr, variable: &Symbol) -> PyResult<Expr> {
    let result = symrs_integrate::integrate(integrand, variable, &IntegrateOptions::default())
        .map_err(symrs_error)?;
    let IntegrateOutcome::Solved(primitive) = result.outcome() else {
        return match result.stop() {
            Some(
                stop @ (IntegrateStop::DepthLimit
                | IntegrateStop::NodeLimit
                | IntegrateStop::StepLimit
                | IntegrateStop::MatchLimit),
            ) => Err(PyOverflowError::new_err(format!(
                "integration work limit: {stop:?}"
            ))),
            _ => Err(unsupported_primitive()),
        };
    };
    // The primitive must be smooth over the whole real axis, not only where
    // the rule engine happened to derive it.
    if !globally_smooth(primitive, variable)
        || differentiate(primitive, variable).map_err(symrs_error)? != *integrand
    {
        return Err(unsupported_primitive());
    }
    Ok(primitive.clone())
}

fn globally_smooth(primitive: &Expr, variable: &Symbol) -> bool {
    primitive.subexprs().all(|node| {
        node.domain_conditions().is_empty()
            && match node.view() {
                ExprView::Rational(_) | ExprView::Add(_) | ExprView::Mul(_) => true,
                ExprView::Symbol(symbol) => symbol == variable,
                ExprView::Pow { exponent, .. } => !exponent.is_negative(),
                ExprView::Function {
                    function,
                    args: [_],
                } => matches!(function.name(), "sin" | "cos"),
                ExprView::Function { function, args: [] } => {
                    function.name() == ExactConstant::Pi.name()
                }
                _ => false,
            }
    })
}

fn unsupported_primitive() -> PyErr {
    PyNotImplementedError::new_err(
        "integration with pi bounds requires a verified globally smooth trigonometric-polynomial primitive",
    )
}
