//! Lexical scopes of formal derivatives and deferred point substitutions.

#![allow(clippy::mutable_key_type)] // Expr keys have only a derived hash cache.

use std::collections::HashMap;

use symrs::{Expr, ExprView, Symbol};

pub(crate) const FORMAL_DERIVATIVE_HEAD: &str = "FormalDerivative";

/// Formal differentiation binds its variable before any point replacement.
pub(super) fn scope_derivative_substitution(
    expr: &Expr,
    replacements: &HashMap<Expr, Expr>,
) -> Option<Expr> {
    let ExprView::Function { function, args } = expr.view() else {
        return None;
    };
    if function.name() != FORMAL_DERIVATIVE_HEAD && deferred_substitution(expr).is_none() {
        return None;
    }
    let mut matched = std::collections::BTreeMap::new();
    visit_scoped_values(expr, &mut Vec::new(), &mut |node| {
        if node == expr {
            return true;
        }
        let exact = replacements.get_key_value(node);
        let matched_key = exact.or_else(|| {
            (!node.domain_conditions().is_empty())
                .then(|| node.without_conditions())
                .and_then(|bare| replacements.get_key_value(&bare))
        });
        if let Some((key, value)) = matched_key {
            matched.insert(key.clone(), value.clone());
            false
        } else {
            true
        }
    });
    if matched.is_empty() {
        return Some(expr.without_conditions());
    }
    if function.name() == FORMAL_DERIVATIVE_HEAD
        && let [applied, variable, order] = args
        && variable.as_symbol().is_some()
        && matched.len() == 1
        && let Some(point) = matched.get(variable)
        && let ExprView::Function {
            function: applied,
            args: [argument],
        } = applied.view()
        && argument == variable
    {
        return Some(Expr::apply(
            "Derivative",
            [order.clone(), Expr::symbol(applied.name()), point.clone()],
        ));
    }
    let (keys, values): (Vec<_>, Vec<_>) = matched.into_iter().unzip();
    Some(Expr::apply(
        "Subs",
        [
            expr.without_conditions(),
            Expr::apply("List", keys),
            Expr::apply("List", values),
        ],
    ))
}

pub(super) fn free_symbols_after_substitution(expr: &Expr) -> std::collections::BTreeSet<Symbol> {
    if !expr
        .subexprs()
        .any(|node| deferred_substitution(node).is_some() || derivative_point(node).is_some())
    {
        return symrs::free_symbols(expr);
    }
    let mut symbols = std::collections::BTreeSet::new();
    visit_scoped_values(expr, &mut Vec::new(), &mut |node| {
        if let Some(symbol) = node.as_symbol() {
            symbols.insert(symbol.clone());
        }
        true
    });
    // The traversal already rewrites aggregate domain conditions on the outermost value.
    for guard in expr.domain_conditions() {
        let operands: &[Expr] = match guard {
            symrs::DomainCondition::NonZero(argument) => std::slice::from_ref(argument),
            symrs::DomainCondition::Predicate { args, .. } => args,
        };
        symbols.extend(operands.iter().flat_map(symrs::free_symbols));
    }
    symbols
}

fn visit_scoped_values<'a>(
    node: &'a Expr,
    bound: &mut Vec<&'a Expr>,
    visit: &mut impl FnMut(&'a Expr) -> bool,
) {
    if bound.iter().any(|key| {
        **key == *node || (key.domain_conditions().is_empty() && **key == node.without_conditions())
    }) || !visit(node)
    {
        return;
    }
    if let Some((body, keys, values)) = deferred_substitution(node) {
        let depth = bound.len();
        bound.extend(keys);
        visit_scoped_values(body, bound, visit);
        bound.truncate(depth);
        for value in values {
            visit_scoped_values(value, bound, visit);
        }
    } else if let Some(point) = derivative_point(node) {
        visit_scoped_values(point, bound, visit);
    } else {
        for child in node.children() {
            visit_scoped_values(child, bound, visit);
        }
    }
}

pub(super) fn deferred_substitution(node: &Expr) -> Option<(&Expr, &[Expr], &[Expr])> {
    let ExprView::Function {
        function,
        args: [body, keys, values],
    } = node.view()
    else {
        return None;
    };
    if function.name() != "Subs" {
        return None;
    }
    let ExprView::Function {
        function: keys_head,
        args: keys,
    } = keys.view()
    else {
        return None;
    };
    let ExprView::Function {
        function: values_head,
        args: values,
    } = values.view()
    else {
        return None;
    };
    (keys_head.name() == "List" && values_head.name() == "List" && keys.len() == values.len())
        .then_some((body, keys, values))
}

fn derivative_point(node: &Expr) -> Option<&Expr> {
    match node.view() {
        ExprView::Function {
            function,
            args: [_, label, point],
        } if function.name() == "Derivative" && label.as_symbol().is_some() => Some(point),
        _ => None,
    }
}
