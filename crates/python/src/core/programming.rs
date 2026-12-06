//! Composes Python callbacks with the kernel's expression operations.

use std::collections::{HashMap, HashSet};

use num_traits::{Signed, Zero};
use pyo3::prelude::*;
use symrs::{DifferentiationError, Expr, ExprView, Symbol, differentiate, substitute};

use super::PyExpr;
use super::symbols::{self, Hook};
use crate::support::symrs_error;

pub(crate) use super::scoped_substitution::FORMAL_DERIVATIVE_HEAD;

type PartialDerivative<'a> = dyn Fn(&Py<PyAny>, &Expr, usize) -> PyResult<Expr> + 'a;

pub(super) fn normalize(py: Python<'_>, expression: &Expr) -> PyResult<Expr> {
    let canonical = symbols::canonicalize(expression)?;
    rewrite_nodes(&canonical, |node| {
        if !matches!(node.view(), ExprView::Function { .. }) {
            return Ok(None);
        }
        let Some(callback) = Hook::Normalize.get(py, node) else {
            return Ok(None);
        };
        invoke_normalization(py, &callback, node).map(Some)
    })
}

pub(super) fn normalize_application(
    py: Python<'_>,
    expression: &Expr,
    head: &str,
) -> PyResult<Expr> {
    let canonical = symbols::canonicalize(expression)?;
    let Some(callback) = Hook::Normalize.get(py, expression) else {
        return Ok(canonical);
    };
    let transformed = value_frontier(&canonical, |node| match node.view() {
        ExprView::Function { function, .. } if function.name() == head => {
            invoke_normalization(py, &callback, node).map(Some)
        }
        _ => Ok(None),
    })?;
    substitute(&canonical, &transformed.into_iter().collect()).map_err(symrs_error)
}

fn invoke_normalization(py: Python<'_>, callback: &Py<PyAny>, node: &Expr) -> PyResult<Expr> {
    let result = callback
        .bind(py)
        .call1((PyExpr::from_expr(node.clone()),))?;
    PyExpr::coerce_expr(&result)
}

pub(crate) fn derivative(
    py: Python<'_>,
    expression: &Expr,
    variable: &Symbol,
    invoke: &PartialDerivative<'_>,
) -> PyResult<Expr> {
    let mut memo = HashMap::new();
    derivative_inner(py, expression, variable, &mut memo, invoke)
}

pub(crate) fn series_source(
    py: Python<'_>,
    expression: &Expr,
    requested_order: usize,
    invoke: impl Fn(&Py<PyAny>, &[Expr]) -> PyResult<(usize, Expr)>,
) -> PyResult<(Expr, usize)> {
    let mut order = requested_order;
    let expression = rewrite_nodes(expression, |node| {
        let ExprView::Function { args, .. } = node.view() else {
            return Ok(None);
        };
        let Some(callback) = Hook::Series.get(py, node) else {
            return Ok(None);
        };
        let (available, value) = invoke(&callback, args)?;
        order = order.min(available);
        Ok(Some(value))
    })?;
    Ok((expression, order))
}

pub(crate) fn rewrite_nodes(
    expression: &Expr,
    mut rewrite: impl FnMut(&Expr) -> PyResult<Option<Expr>>,
) -> PyResult<Expr> {
    rewrite_node(expression, &mut rewrite, &mut HashMap::new())
}

pub(super) fn value_frontier<T>(
    expression: &Expr,
    mut select: impl FnMut(&Expr) -> PyResult<Option<T>>,
) -> PyResult<Vec<(Expr, T)>> {
    let mut pending = vec![expression];
    let mut seen = HashSet::new();
    let mut selected = Vec::new();
    while let Some(node) = pending.pop() {
        if !seen.insert(node) {
            continue;
        }
        if let Some(value) = select(node)? {
            selected.push((node.clone(), value));
        } else {
            pending.extend(children(node).iter().rev());
        }
    }
    Ok(selected)
}

pub(super) fn placeholder_prefix(occupied: &[&str]) -> String {
    let mut prefix = "CasPyPlaceholder".to_owned();
    while occupied.iter().any(|text| text.contains(&prefix)) {
        prefix.push('X');
    }
    prefix
}

fn derivative_inner(
    py: Python<'_>,
    expression: &Expr,
    variable: &Symbol,
    memo: &mut HashMap<Expr, Expr>,
    invoke: &PartialDerivative<'_>,
) -> PyResult<Expr> {
    if let Some(value) = memo.get(expression) {
        return Ok(value.clone());
    }
    let custom = value_frontier(expression, |node| {
        Ok(matches!(node.view(), ExprView::Function { .. })
            .then(|| Hook::Derivative.get(py, node))
            .flatten())
    })?;
    let result = if custom.is_empty() {
        differentiate_or_formal(expression, variable)?
    } else {
        chain_derivative(py, expression, variable, memo, invoke, custom)?
    };
    memo.insert(expression.clone(), result.clone());
    Ok(result)
}

fn differentiate_or_formal(expression: &Expr, variable: &Symbol) -> PyResult<Expr> {
    match differentiate(expression, variable) {
        Ok(value) => Ok(value),
        Err(DifferentiationError::UnsupportedFunction { .. }) => {
            if !expression.contains_symbol(variable) {
                return Ok(Expr::integer(0)
                    .with_conditions(expression.domain_conditions().iter().cloned()));
            }
            let variable_expr = Expr::symbol(variable.name());
            if let ExprView::Function {
                function,
                args: [applied, previous_var, order],
            } = expression.view()
                && function.name() == FORMAL_DERIVATIVE_HEAD
                && previous_var == &variable_expr
                && let Some(order) = order.as_rational().filter(|value| value.is_integer())
                && order.is_positive()
            {
                return Ok(Expr::apply(
                    FORMAL_DERIVATIVE_HEAD,
                    [
                        applied.clone(),
                        variable_expr,
                        Expr::integer(order.to_integer() + 1),
                    ],
                )
                .with_conditions(expression.domain_conditions().iter().cloned()));
            }
            Ok(Expr::apply(
                FORMAL_DERIVATIVE_HEAD,
                [expression.clone(), variable_expr, Expr::integer(1)],
            ))
        }
        Err(error) => Err(symrs_error(error)),
    }
}

fn chain_derivative(
    py: Python<'_>,
    expression: &Expr,
    variable: &Symbol,
    memo: &mut HashMap<Expr, Expr>,
    invoke: &PartialDerivative<'_>,
    custom: Vec<(Expr, Py<PyAny>)>,
) -> PyResult<Expr> {
    if let [(node, callback)] = custom.as_slice()
        && node == expression
    {
        return custom_derivative(py, node, callback, variable, memo, invoke);
    }
    let prefix = placeholder_prefix(&[&expression.to_string()]);
    let placeholder = |index| Expr::symbol(format!("{prefix}{index}"));
    let masked = substitute(
        expression,
        &custom
            .iter()
            .enumerate()
            .map(|(index, (node, _))| (node.clone(), placeholder(index)))
            .collect(),
    )
    .map_err(symrs_error)?;
    let restore = custom
        .iter()
        .enumerate()
        .map(|(index, (node, _))| (placeholder(index), node.clone()))
        .collect();
    let mut terms = vec![differentiate(&masked, variable).map_err(symrs_error)?];
    for (index, (node, callback)) in custom.iter().enumerate() {
        let slot = placeholder(index);
        let partial = differentiate(&masked, slot.as_symbol().expect("placeholder is a symbol"))
            .map_err(symrs_error)?;
        let inner = custom_derivative(py, node, callback, variable, memo, invoke)?;
        // Restore only the derivative of the masked expression, not a user's result.
        terms.push(Expr::mul([
            substitute(&partial, &restore).map_err(symrs_error)?,
            inner,
        ]));
    }
    terms[0] = substitute(&terms[0], &restore).map_err(symrs_error)?;
    Ok(Expr::add(terms))
}

fn custom_derivative(
    py: Python<'_>,
    node: &Expr,
    callback: &Py<PyAny>,
    variable: &Symbol,
    memo: &mut HashMap<Expr, Expr>,
    invoke: &PartialDerivative<'_>,
) -> PyResult<Expr> {
    let ExprView::Function { args, .. } = node.view() else {
        unreachable!("custom derivative nodes are function applications");
    };
    let mut terms = Vec::new();
    for (index, argument) in args.iter().enumerate() {
        if !argument.contains_symbol(variable) {
            terms.push(
                Expr::integer(0).with_conditions(argument.domain_conditions().iter().cloned()),
            );
            continue;
        }
        let inner = derivative_inner(py, argument, variable, memo, invoke)?;
        if inner.as_rational().is_some_and(Zero::is_zero) {
            terms.push(inner);
            continue;
        }
        let partial = invoke(callback, node, index)?;
        terms.push(Expr::mul([partial, inner]));
    }
    Ok(Expr::add(terms).with_conditions(node.domain_conditions().iter().cloned()))
}

fn rewrite_node(
    node: &Expr,
    rewrite: &mut impl FnMut(&Expr) -> PyResult<Option<Expr>>,
    memo: &mut HashMap<Expr, Expr>,
) -> PyResult<Expr> {
    if let Some(value) = memo.get(node) {
        return Ok(value.clone());
    }
    let mut replacements = HashMap::new();
    for child in children(node) {
        let updated = rewrite_node(child, rewrite, memo)?;
        if updated != *child {
            replacements.insert(child.clone(), updated);
        }
    }
    let rebuilt = if replacements.is_empty() {
        node.clone()
    } else {
        substitute(node, &replacements).map_err(symrs_error)?
    };
    let result = rewrite(&rebuilt)?.map_or(rebuilt.clone(), |value| {
        value.with_conditions(rebuilt.domain_conditions().iter().cloned())
    });
    memo.insert(node.clone(), result.clone());
    Ok(result)
}

fn children(node: &Expr) -> &[Expr] {
    match node.view() {
        ExprView::Add(children)
        | ExprView::Mul(children)
        | ExprView::Function { args: children, .. } => children,
        ExprView::Pow { base, .. } | ExprView::RationalPow { base, .. } => {
            std::slice::from_ref(base)
        }
        ExprView::Rational(_) | ExprView::Symbol(_) => &[],
    }
}

#[cfg(test)]
mod tests {
    use super::super::scoped_substitution::{
        deferred_substitution, free_symbols_after_substitution,
    };
    use super::*;

    #[test]
    fn unknown_derivative_is_evaluated_after_differentiating() {
        let x = Expr::symbol("x");
        let fx = Expr::apply("f", [x.clone()]);
        let derivative = differentiate_or_formal(&fx, x.as_symbol().unwrap()).unwrap();
        assert_eq!(
            derivative,
            Expr::apply(FORMAL_DERIVATIVE_HEAD, [fx, x.clone(), Expr::integer(1)])
        );
        let point = PyExpr::substitute_expression(
            &derivative,
            &HashMap::from([(x.clone(), Expr::integer(0))]),
        )
        .unwrap();
        assert_eq!(
            point,
            Expr::apply(
                "Derivative",
                [Expr::integer(1), Expr::symbol("f"), Expr::integer(0)]
            )
        );
        assert!(!point.contains_symbol(x.as_symbol().unwrap()));
    }

    #[test]
    fn a_deferred_point_is_bound_across_later_substitutions() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let body = Expr::apply("f", [x.clone(), y.clone()]);
        let derivative = differentiate_or_formal(&body, x.as_symbol().unwrap()).unwrap();
        let evaluated = PyExpr::substitute_expression(
            &derivative,
            &HashMap::from([(x.clone(), Expr::integer(0))]),
        )
        .unwrap();
        assert!(deferred_substitution(&evaluated).is_some());
        assert_eq!(
            free_symbols_after_substitution(&evaluated),
            [y.as_symbol().unwrap().clone()].into()
        );
        let unchanged =
            PyExpr::substitute_expression(&evaluated, &HashMap::from([(x, Expr::integer(3))]))
                .unwrap();
        assert_eq!(unchanged, evaluated);
    }

    #[test]
    fn ordinary_applications_support_simultaneous_exact_node_replacement() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let sin = Expr::apply("sin", [x]);
        let source = sin.clone() + Expr::integer(1);
        let result = PyExpr::substitute_expression(
            &source,
            &HashMap::from([(sin, y.clone()), (y.clone(), Expr::integer(0))]),
        )
        .unwrap();
        assert_eq!(result, y + Expr::integer(1));
    }
}
