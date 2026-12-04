//! Formal asymptotic expansions and perturbation methods over exact expressions.
//!
//! Local expansions do not certify global hypotheses such as contour deformation,
//! absence of other contributing saddles, or existence of a smooth slow manifold.
//! The individual methods state the hypotheses required of their inputs.

pub mod borel;
pub mod integrals;
pub mod matched;
pub mod multiple_scales;
pub mod perturbation;
pub mod quantization;
pub mod slow_manifold;
pub mod wkb;

use std::collections::HashMap;

use num_bigint::BigInt;
use symrs_core::{DomainCondition, Expr, Symbol, substitute};
use thiserror::Error;

use crate::math::{
    Assumptions, PredicateDecision, REAL_POSITIVE_DOMAIN_PREDICATE, differentiate,
    is_exact_nonreal_gaussian, is_exact_positive, simplify_elementary, simplify_full,
};

/// Errors at an asymptotic construction or certification boundary.
#[derive(Debug, Error)]
pub enum AsymptoticsError {
    #[error("invalid asymptotics input: {0}")]
    InvalidInput(&'static str),
    #[error("unsupported asymptotic construction: {0}")]
    Unsupported(&'static str),
    #[error("degenerate asymptotic model: {0}")]
    Degenerate(&'static str),
    #[error("could not verify asymptotics hypothesis: {0}")]
    Unverified(&'static str),
    #[error("could not obtain a certified exact integral")]
    IntegrationFailed,
    #[error("requested order {order} exceeds the maximum {maximum}")]
    OrderTooLarge { order: usize, maximum: usize },
    #[error(transparent)]
    Expression(#[from] symrs_core::ExprError),
    #[error(transparent)]
    Differentiation(#[from] crate::math::DifferentiationError),
    #[error(transparent)]
    Simplification(#[from] crate::math::ElementarySimplifyError),
    #[error(transparent)]
    Matrix(#[from] crate::math::SymbolicMatrixError),
}

/// The result of a symbolic asymptotic construction.
pub type Result<T> = std::result::Result<T, AsymptoticsError>;

fn check_order(order: usize, maximum: usize) -> Result<()> {
    if order > maximum {
        return Err(AsymptoticsError::OrderTooLarge { order, maximum });
    }
    Ok(())
}

fn normalize(expr: &Expr) -> Expr {
    simplify_full(expr, None)
}

fn at(expr: &Expr, var: &Symbol, point: &Expr) -> Result<Expr> {
    let value = substitute(
        expr,
        &HashMap::from([(Expr::from(var.clone()), point.clone())]),
    )?;
    let value = normalize(&simplify_elementary(&value)?);
    let assumptions = Assumptions::new();
    if value
        .domain_conditions()
        .iter()
        .any(|condition| assumptions.decide_domain_condition(condition) == PredicateDecision::False)
    {
        return Err(AsymptoticsError::InvalidInput(
            "expression is undefined at the expansion point",
        ));
    }
    Ok(value)
}

fn derivative(expr: &Expr, var: &Symbol) -> Result<Expr> {
    Ok(normalize(&differentiate(expr, var)?))
}

fn jet(expr: &Expr, var: &Symbol, point: &Expr, order: usize) -> Result<Vec<Expr>> {
    let mut current = expr.clone();
    let mut coefficients = Vec::with_capacity(order + 1);
    for n in 0..=order {
        coefficients.push(Expr::mul([
            at(&current, var, point)?,
            Expr::pow(factorial(n), -1)?,
        ]));
        if n < order {
            current = derivative(&current, var)?;
        }
    }
    Ok(coefficients)
}

fn factorial(n: usize) -> Expr {
    Expr::integer((2..=n).map(BigInt::from).product::<BigInt>())
}

fn rational(n: i64, d: i64) -> Expr {
    Expr::rational(n, d).expect("asymptotic rational has nonzero denominator")
}

fn positive_parameter(value: &Expr) -> Result<Expr> {
    match is_exact_positive(value) {
        PredicateDecision::True => Ok(value.clone()),
        PredicateDecision::Unknown if !is_exact_nonreal_gaussian(value) => Ok(value
            .with_domain_condition(DomainCondition::predicate(
                REAL_POSITIVE_DOMAIN_PREDICATE,
                [value.clone()],
            ))),
        _ => Err(AsymptoticsError::InvalidInput(
            "expected a positive real parameter",
        )),
    }
}

#[cfg(test)]
mod tests;
