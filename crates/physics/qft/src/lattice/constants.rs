//! Discharge guards implied by exact built-in mathematical constants.

use symrs_core::{DomainCondition, Expr, ExprStructure, ExprView};

pub(super) fn discharge_pi_guard(expression: Expr) -> Expr {
    // Canonical powers can reintroduce guards; π is strictly positive.
    let pi = symrs::pi();
    let proven = [
        DomainCondition::NonZero(pi.clone()),
        DomainCondition::predicate(symrs::math::REAL_NONNEGATIVE_DOMAIN_PREDICATE, [pi]),
    ];
    if !expression
        .domain_conditions()
        .iter()
        .any(|guard| proven.contains(guard))
    {
        return expression;
    }
    let conditions = expression
        .domain_conditions()
        .iter()
        .filter(|condition| !proven.contains(condition))
        .cloned()
        .collect();
    let structure = match expression.view() {
        ExprView::Rational(r) => ExprStructure::Rational(r.clone()),
        ExprView::Symbol(symbol) => ExprStructure::Symbol(symbol.clone()),
        ExprView::Add(terms) => ExprStructure::Add(terms.to_vec()),
        ExprView::Mul(factors) => ExprStructure::Mul(factors.to_vec()),
        ExprView::Pow { base, exponent } => ExprStructure::Pow {
            base: base.clone(),
            exponent: exponent.clone(),
        },
        ExprView::RationalPow { base, exponent } => ExprStructure::RationalPow {
            base: base.clone(),
            exponent: exponent.clone(),
        },
        ExprView::Function { function, args } => ExprStructure::Function {
            function: function.clone(),
            args: args.to_vec(),
        },
    };
    Expr::from_structure(structure, conditions)
        .expect("discharging an exact positive constant guard preserves the expression structure")
}
