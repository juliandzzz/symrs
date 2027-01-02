//! Lexical scopes of formal derivatives and deferred point substitutions.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use num_traits::Signed;

use crate::math::DifferentiationError;
use crate::{Expr, ExprView, Symbol, differentiate};

/// Head for an unevaluated derivative with an explicit variable and order.
pub const FORMAL_DERIVATIVE_HEAD: &str = "FormalDerivative";

/// Differentiate normally, keeping unsupported applications as formal derivatives.
pub fn differentiate_or_formal(
    expression: &Expr,
    variable: &Symbol,
) -> Result<Expr, DifferentiationError> {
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
        Err(error) => Err(error),
    }
}

/// Formal differentiation binds its variable before any point replacement.
pub fn scope_derivative_substitution(
    expr: &Expr,
    replacements: &HashMap<Expr, Expr>,
) -> Option<Expr> {
    let ExprView::Function { function, args } = expr.view() else {
        return None;
    };
    if function.name() != FORMAL_DERIVATIVE_HEAD && deferred_substitution(expr).is_none() {
        return None;
    }
    let mut matched = BTreeMap::new();
    visit_scoped_values(expr, &mut Vec::new(), &mut HashSet::new(), &mut |node| {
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

/// Collect free symbols without exposing names bound by a deferred substitution.
pub fn free_symbols_after_substitution(expr: &Expr) -> BTreeSet<Symbol> {
    if !expr
        .subexprs()
        .any(|node| deferred_substitution(node).is_some() || derivative_point(node).is_some())
    {
        return crate::free_symbols(expr);
    }
    let mut symbols = BTreeSet::new();
    visit_scoped_values(expr, &mut Vec::new(), &mut HashSet::new(), &mut |node| {
        if let Some(symbol) = node.as_symbol() {
            symbols.insert(symbol.clone());
        }
        true
    });
    // The traversal already rewrites aggregate domain conditions on the outermost value.
    for guard in expr.domain_conditions() {
        let operands: &[Expr] = match guard {
            crate::DomainCondition::NonZero(argument) => std::slice::from_ref(argument),
            crate::DomainCondition::Predicate { args, .. } => args,
        };
        symbols.extend(operands.iter().flat_map(crate::free_symbols));
    }
    symbols
}

fn visit_scoped_values<'a>(
    node: &'a Expr,
    bound: &mut Vec<&'a Expr>,
    seen: &mut HashSet<&'a Expr>,
    visit: &mut impl FnMut(&'a Expr) -> bool,
) {
    if !seen.insert(node)
        || bound.iter().any(|key| {
            **key == *node
                || (key.domain_conditions().is_empty() && **key == node.without_conditions())
        })
        || !visit(node)
    {
        return;
    }
    if let Some((body, keys, values)) = deferred_substitution(node) {
        let depth = bound.len();
        bound.extend(keys);
        // A shared node in the body and in a point value has different bindings.
        visit_scoped_values(body, bound, &mut HashSet::new(), visit);
        bound.truncate(depth);
        for value in values {
            visit_scoped_values(value, bound, seen, visit);
        }
    } else if let Some(point) = derivative_point(node) {
        visit_scoped_values(point, bound, seen, visit);
    } else {
        for child in node.children() {
            visit_scoped_values(child, bound, seen, visit);
        }
    }
}

fn deferred_substitution(node: &Expr) -> Option<(&Expr, &[Expr], &[Expr])> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ExprError, traversal::substitute_applications};

    fn substitute(
        expression: &Expr,
        replacements: &HashMap<Expr, Expr>,
    ) -> Result<Expr, ExprError> {
        substitute_applications(
            expression,
            replacements,
            scope_derivative_substitution,
            |name, args| Ok(Expr::apply(name, args)),
        )
    }

    #[test]
    fn a_shared_subtree_can_be_bound_in_the_body_and_free_at_the_point() {
        let x = Expr::symbol("x");
        let mut shared = x.clone();
        for _ in 0..30 {
            shared = Expr::apply("f", [shared.clone(), shared]);
        }
        let scoped = Expr::apply(
            "Subs",
            [
                shared.clone(),
                Expr::apply("List", [x.clone()]),
                Expr::apply("List", [shared]),
            ],
        );
        assert_eq!(
            free_symbols_after_substitution(&scoped),
            [Symbol::new("x")].into()
        );
        let changed = substitute(&scoped, &HashMap::from([(x, Expr::integer(2))])).unwrap();
        assert!(free_symbols_after_substitution(&changed).is_empty());
    }

    #[test]
    fn unknown_derivative_is_evaluated_after_differentiating() {
        let x = Expr::symbol("x");
        let fx = Expr::apply("f", [x.clone()]);
        let derivative = differentiate_or_formal(&fx, x.as_symbol().unwrap()).unwrap();
        assert_eq!(
            derivative,
            Expr::apply(FORMAL_DERIVATIVE_HEAD, [fx, x.clone(), Expr::integer(1)])
        );
        let point =
            substitute(&derivative, &HashMap::from([(x.clone(), Expr::integer(0))])).unwrap();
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
        let evaluated =
            substitute(&derivative, &HashMap::from([(x.clone(), Expr::integer(0))])).unwrap();
        assert!(deferred_substitution(&evaluated).is_some());
        assert_eq!(
            free_symbols_after_substitution(&evaluated),
            [y.as_symbol().unwrap().clone()].into()
        );
        let unchanged = substitute(&evaluated, &HashMap::from([(x, Expr::integer(3))])).unwrap();
        assert_eq!(unchanged, evaluated);
    }

    #[test]
    fn ordinary_applications_support_simultaneous_exact_node_replacement() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let sin = Expr::apply("sin", [x]);
        let source = sin.clone() + Expr::integer(1);
        let result = substitute(
            &source,
            &HashMap::from([(sin, y.clone()), (y.clone(), Expr::integer(0))]),
        )
        .unwrap();
        assert_eq!(result, y + Expr::integer(1));
    }
}
