//! Composes Python callbacks with the kernel's expression operations.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use num_traits::Zero;
use pyo3::prelude::*;
use symrs::{Expr, ExprView, Symbol, differentiate, substitute};

use super::PyExpr;
use super::scoped_substitution::differentiate_or_formal;
use super::symbols::{self, Hook};
use crate::support::symrs_error;

type PartialDerivative<'a> = dyn Fn(&Py<PyAny>, &Expr, usize) -> PyResult<Expr> + 'a;

pub(super) fn normalize(py: Python<'_>, expression: &Expr) -> PyResult<Expr> {
    let (canonical, has_normalizers) = symbols::canonicalize(expression)?;
    if !has_normalizers {
        return Ok(canonical);
    }
    rewrite_nodes(&canonical, |node| {
        if !matches!(node.view(), ExprView::Function { .. }) {
            return Ok(None);
        }
        let Some(callback) = Hook::Normalize.get(node) else {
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
    let (canonical, has_normalizers) = symbols::canonicalize(expression)?;
    if !has_normalizers {
        return Ok(canonical);
    }
    let Some(callback) = Hook::Normalize.get(expression) else {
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
    expression: &Expr,
    variable: &Symbol,
    invoke: &PartialDerivative<'_>,
) -> PyResult<Expr> {
    if !expression.has_function() || !Hook::Derivative.any_registered() {
        return differentiate_or_formal(expression, variable).map_err(symrs_error);
    }
    let mut memo = HashMap::new();
    derivative_inner(expression, variable, &mut memo, invoke)
}

pub(crate) fn series_source(
    expression: &Expr,
    requested_order: usize,
    invoke: impl Fn(&Py<PyAny>, &[Expr]) -> PyResult<(usize, Expr)>,
) -> PyResult<(Expr, usize)> {
    if !expression.has_function() || !Hook::Series.any_registered() {
        return Ok((expression.clone(), requested_order));
    }
    let mut order = requested_order;
    let expression = rewrite_nodes(expression, |node| {
        let ExprView::Function { args, .. } = node.view() else {
            return Ok(None);
        };
        let Some(callback) = Hook::Series.get(node) else {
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
    // Hooks run once even for separately allocated but structurally equal nodes.
    // Expr hashes are cached per DAG node and equality checks pointer identity first.
    Ok(rewrite_node(expression, &mut rewrite, &mut HashMap::new())?
        .unwrap_or_else(|| expression.clone()))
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
            pending.extend(node.children().iter().rev());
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
            .then(|| Hook::Derivative.get(node))
            .flatten())
    })?;
    let result = if custom.is_empty() {
        differentiate_or_formal(expression, variable).map_err(symrs_error)?
    } else {
        chain_derivative(expression, variable, memo, invoke, custom)?
    };
    memo.insert(expression.clone(), result.clone());
    Ok(result)
}

fn chain_derivative(
    expression: &Expr,
    variable: &Symbol,
    memo: &mut HashMap<Expr, Expr>,
    invoke: &PartialDerivative<'_>,
    custom: Vec<(Expr, Arc<Py<PyAny>>)>,
) -> PyResult<Expr> {
    if let [(node, callback)] = custom.as_slice()
        && node == expression
    {
        return custom_derivative(node, callback, variable, memo, invoke);
    }
    let mut occupied = expression
        .free_symbols_iter()
        .map(Symbol::name)
        .collect::<Vec<_>>();
    occupied.push(variable.name());
    let prefix = placeholder_prefix(&occupied);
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
        let inner = custom_derivative(node, callback, variable, memo, invoke)?;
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
        let inner = derivative_inner(argument, variable, memo, invoke)?;
        if inner.as_rational().is_some_and(Zero::is_zero) {
            terms.push(inner);
            continue;
        }
        let partial = invoke(callback, node, index)?;
        terms.push(Expr::mul([partial, inner]));
    }
    Ok(Expr::add(terms).with_conditions(node.domain_conditions().iter().cloned()))
}

fn rewrite_node<'a>(
    node: &'a Expr,
    rewrite: &mut impl FnMut(&Expr) -> PyResult<Option<Expr>>,
    memo: &mut HashMap<&'a Expr, Option<Expr>>,
) -> PyResult<Option<Expr>> {
    if let Some(value) = memo.get(node) {
        return Ok(value.clone());
    }
    let mut replacements = HashMap::new();
    for child in node.children() {
        if let Some(updated) = rewrite_node(child, rewrite, memo)?
            && updated != *child
        {
            replacements.insert(child.clone(), updated);
        }
    }
    let rebuilt = if replacements.is_empty() {
        None
    } else {
        Some(substitute(node, &replacements).map_err(symrs_error)?)
    };
    let current = rebuilt.as_ref().unwrap_or(node);
    let result = match rewrite(current)? {
        Some(value) => Some(value.with_conditions(current.domain_conditions().iter().cloned())),
        None => rebuilt,
    };
    memo.insert(node, result.clone());
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::types::PyDict;
    use symrs::{DomainCondition, ExactConstant};

    fn register_symbol(
        py: Python<'_>,
        name: &str,
        flags: &Bound<'_, PyDict>,
        aliases: Vec<&str>,
        hooks: &Bound<'_, PyDict>,
    ) -> PyResult<()> {
        let module = PyModule::new(py, "normalization_tests")?;
        symbols::register(&module)?;
        module.getattr("_register_symbol")?.call1((
            name,
            flags,
            aliases,
            Vec::<String>::new(),
            py.None(),
            hooks,
        ))?;
        Ok(())
    }

    #[test]
    fn normalization_preserves_a_thirty_layer_shared_dag() -> PyResult<()> {
        Python::initialize();
        Python::attach(|py| {
            let empty = PyDict::new(py);
            register_symbol(py, "dag_plain_x", &empty, vec![], &empty)?;
            let mut dag = Expr::symbol("dag_plain_x");
            for _ in 0..30 {
                dag = Expr::add([
                    Expr::apply("sin", [dag.clone()]),
                    Expr::pow(dag, 2).unwrap(),
                ]);
            }
            assert_eq!(dag.node_count(), 91);
            assert!(normalize(py, &dag)?.shares_value_node(&dag));
            let call = Expr::apply("sin", [dag.clone()]);
            let result = normalize_application(py, &call, "sin")?;
            assert!(result.shares_value_node(&call));
            assert!(result.children()[0].shares_value_node(&dag));

            let mut visits = 0;
            let unchanged = rewrite_nodes(&dag, |_| {
                visits += 1;
                Ok(None)
            })?;
            assert!(unchanged.shares_value_node(&dag));
            assert_eq!(visits, 91);
            Ok(())
        })
    }

    #[test]
    fn builtins_stay_symbolic_until_simplification() -> PyResult<()> {
        Python::initialize();
        Python::attach(|py| {
            for argument in [Expr::integer(0), Expr::exact_constant(ExactConstant::Pi)] {
                let call = Expr::apply("sin", [argument]);
                let result = normalize_application(py, &call, "sin")?;
                assert!(result.shares_value_node(&call));
                assert!(symrs::simplify_elementary(&result).unwrap().is_zero());
            }
            let x = Expr::symbol("x");
            let guard = Expr::apply("positive", [x.clone()]);
            let conditional = Expr::apply("If", [guard.clone(), x.clone(), Expr::integer(0)]);
            let piecewise = Expr::apply("Piecewise", [conditional, guard, Expr::arctanh(x)]);
            assert!(!piecewise.domain_conditions().is_empty());
            assert!(normalize(py, &piecewise)?.shares_value_node(&piecewise));
            Ok(())
        })
    }

    #[test]
    fn registered_normalization_is_bottom_up_only_for_parsed_expressions() -> PyResult<()> {
        Python::initialize();
        Python::attach(|py| {
            let name = "dag_normalize_first";
            let alias = "dag_normalize_alias";
            let flags = PyDict::new(py);
            flags.set_item("symmetric", true)?;
            let hooks = PyDict::new(py);
            let first = py.import("operator")?.getattr("itemgetter")?.call1((0,))?;
            hooks.set_item("normalization", first)?;
            register_symbol(py, name, &flags, vec![alias], &hooks)?;

            let inner = Expr::apply(alias, [Expr::integer(3), Expr::integer(2)]);
            let guard = DomainCondition::NonZero(Expr::symbol("dag_guard"));
            let outer = Expr::apply(name, [inner]).with_domain_condition(guard.clone());
            let sorted = Expr::apply(name, [Expr::integer(2), Expr::integer(3)]);
            assert_eq!(
                normalize_application(py, &outer, name)?,
                sorted.with_domain_condition(guard.clone())
            );
            assert_eq!(
                normalize(py, &outer)?,
                Expr::integer(2).with_domain_condition(guard)
            );
            Ok(())
        })
    }
}
