use std::collections::HashMap;

use symrs_core::{Expr, ExprView, Symbol};

use super::super::polynomial;
use super::expression::{calculus_head, unchecked};

pub(in crate::rubi_runtime) fn function_of_log(expr: &Expr, x: &Symbol) -> Option<[Expr; 3]> {
    let source = unchecked(expr);
    let mut matched = None;
    collect_log(&source, x, &mut matched)?;
    let (argument, degree) = matched?;
    let variable = Expr::symbol(x.name());
    #[allow(clippy::mutable_key_type)] // Expr has an immutable value and a derived hash cache.
    let replacements = HashMap::from([
        (Expr::apply("log", [argument.clone()]), variable.clone()),
        (Expr::apply("Log", [argument.clone()]), variable),
    ]);
    let function = symrs_core::substitute(&source, &replacements).ok()?;
    // Original guards constrain the old variable, not the new logarithmic coordinate.
    let argument = argument.with_conditions(expr.domain_conditions().iter().cloned());
    Some([function, argument, degree])
}

fn collect_log<'a>(
    expr: &'a Expr,
    x: &Symbol,
    matched: &mut Option<(&'a Expr, Expr)>,
) -> Option<()> {
    if expr.as_symbol() == Some(x) || calculus_head(expr) {
        return None;
    }
    if let ExprView::Function {
        function,
        args: [argument],
    } = expr.view()
        && matches!(function.name(), "Log" | "log")
    {
        if matched
            .as_ref()
            .is_some_and(|(previous, _)| *previous == argument)
        {
            return Some(());
        }
        if let Some(degree) = polynomial::monomial_degree(argument, x) {
            if matched.is_some() {
                return None;
            }
            *matched = Some((argument, degree));
            return Some(());
        }
    }
    expr.children()
        .iter()
        .try_for_each(|child| collect_log(child, x, matched))
}
