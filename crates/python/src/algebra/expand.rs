//! Generic distributive expansion for non-polynomial expressions.

use symrs::{Expr, Polynomial, SymbolRegistry, Transformer};

/// Expands an expression with the polynomial fast path when applicable.
pub(crate) fn expand_expression(expression: &Expr) -> Expr {
    if expression.domain_conditions().is_empty()
        && let Ok(polynomial) = Polynomial::from_expr(expression)
    {
        return polynomial.to_expr();
    }
    Transformer::expand()
        .apply(expression, &SymbolRegistry::default())
        .unwrap_or_else(|_| expression.clone())
}
