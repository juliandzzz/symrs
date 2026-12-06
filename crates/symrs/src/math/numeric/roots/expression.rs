//! Source-expression inspection and degree estimation for the root finder.
#![allow(clippy::mutable_key_type)] // Expr's cached hash is derived and ignored by equality.

use std::collections::{BTreeSet, HashSet};

use num_traits::{Signed, ToPrimitive, Zero};

use crate::{DomainCondition, Expr, ExprView, Symbol};

use super::{
    MAX_NUMERICAL_ROOT_DEGREE, MAX_NUMERICAL_ROOT_EXPRESSION_DEPTH,
    MAX_NUMERICAL_ROOT_EXPRESSION_NODES, NumericalRootError, NumericalRootResource,
};

pub(super) fn inspect_expression(
    expression: &Expr,
) -> Result<BTreeSet<Symbol>, NumericalRootError> {
    let mut symbols = BTreeSet::new();
    let mut visited = HashSet::new();
    let mut count = 0;
    inspect_expression_inner(expression, 0, &mut visited, &mut symbols, &mut count)?;
    Ok(symbols)
}

fn inspect_expression_inner(
    expression: &Expr,
    depth: usize,
    visited: &mut HashSet<Expr>,
    symbols: &mut BTreeSet<Symbol>,
    count: &mut usize,
) -> Result<(), NumericalRootError> {
    if depth > MAX_NUMERICAL_ROOT_EXPRESSION_DEPTH {
        return Err(NumericalRootError::ResourceLimit {
            resource: NumericalRootResource::ExpressionDepth,
            limit: MAX_NUMERICAL_ROOT_EXPRESSION_DEPTH,
        });
    }
    if !visited.insert(expression.clone()) {
        return Ok(());
    }
    *count += 1;
    if *count > MAX_NUMERICAL_ROOT_EXPRESSION_NODES {
        return Err(NumericalRootError::ResourceLimit {
            resource: NumericalRootResource::ExpressionNodes,
            limit: MAX_NUMERICAL_ROOT_EXPRESSION_NODES,
        });
    }
    match expression.view() {
        ExprView::Rational(_) => {}
        ExprView::Symbol(symbol) => {
            symbols.insert(symbol.clone());
        }
        ExprView::Add(terms) => {
            for term in terms {
                inspect_expression_inner(term, depth + 1, visited, symbols, count)?;
            }
        }
        ExprView::Mul(factors) => {
            for factor in factors {
                inspect_expression_inner(factor, depth + 1, visited, symbols, count)?;
            }
        }
        ExprView::Pow { base, .. } => {
            inspect_expression_inner(base, depth + 1, visited, symbols, count)?;
        }
        ExprView::RationalPow { base, .. } => {
            inspect_expression_inner(base, depth + 1, visited, symbols, count)?;
        }
        ExprView::Function { args, .. } => {
            for argument in args {
                inspect_expression_inner(argument, depth + 1, visited, symbols, count)?;
            }
        }
    }
    for condition in expression.domain_conditions() {
        match condition {
            DomainCondition::NonZero(argument) => {
                inspect_expression_inner(argument, depth + 1, visited, symbols, count)?;
            }
            DomainCondition::Predicate { args, .. } => {
                for argument in args.iter() {
                    inspect_expression_inner(argument, depth + 1, visited, symbols, count)?;
                }
            }
        }
    }
    Ok(())
}

pub(super) fn estimate_degree(
    expression: &Expr,
    variable: &Symbol,
    depth: usize,
) -> Result<usize, NumericalRootError> {
    if depth > MAX_NUMERICAL_ROOT_EXPRESSION_DEPTH {
        return Err(NumericalRootError::ResourceLimit {
            resource: NumericalRootResource::ExpressionDepth,
            limit: MAX_NUMERICAL_ROOT_EXPRESSION_DEPTH,
        });
    }
    let degree = match expression.view() {
        ExprView::Rational(_) => 0,
        ExprView::Symbol(symbol) => usize::from(symbol == variable),
        ExprView::Add(terms) => {
            let mut degree = 0;
            for term in terms {
                degree = degree.max(estimate_degree(term, variable, depth + 1)?);
            }
            degree
        }
        ExprView::Mul(factors) => {
            let mut degree = 0_usize;
            for factor in factors {
                degree = degree.saturating_add(estimate_degree(factor, variable, depth + 1)?);
                check_degree_limit(degree)?;
            }
            degree
        }
        ExprView::Pow { base, exponent } => {
            if exponent.is_negative() {
                return Err(NumericalRootError::UnsupportedExpression);
            }
            let base_degree = estimate_degree(base, variable, depth + 1)?;
            if base_degree == 0 || exponent.is_zero() {
                0
            } else {
                let exponent = exponent
                    .to_usize()
                    .ok_or(NumericalRootError::ResourceLimit {
                        resource: NumericalRootResource::PolynomialDegree,
                        limit: MAX_NUMERICAL_ROOT_DEGREE,
                    })?;
                base_degree.saturating_mul(exponent)
            }
        }
        ExprView::RationalPow { .. } => return Err(NumericalRootError::UnsupportedExpression),
        ExprView::Function { .. } => return Err(NumericalRootError::UnsupportedExpression),
    };
    check_degree_limit(degree)?;
    Ok(degree)
}

fn check_degree_limit(degree: usize) -> Result<(), NumericalRootError> {
    if degree > MAX_NUMERICAL_ROOT_DEGREE {
        return Err(NumericalRootError::ResourceLimit {
            resource: NumericalRootResource::PolynomialDegree,
            limit: MAX_NUMERICAL_ROOT_DEGREE,
        });
    }
    Ok(())
}
