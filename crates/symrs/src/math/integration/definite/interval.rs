//! Exact integration on real intervals with symbol declarations and signed infinities.

use std::collections::HashMap;

use num_traits::Signed;
use symrs_core::{
    Cancelled, DomainCondition, ExactConstant, Expr, ExprError, ExprView, Symbol, check_cancelled,
    substitute,
};
use thiserror::Error;

use super::periodic::pi_multiple;
use super::{
    DefiniteIntegralBound, DefiniteIntegralError, DefiniteIntegralUnsupported,
    definite_integral_with_bounds,
};
use crate::math::cert::integrate_formal;
use crate::math::declarations::{
    DeclarationError, kernel_assumptions, strip_symbol_declarations_for, symbol_declarations,
};
use crate::math::{REAL_NONNEGATIVE_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE};
use crate::simplify_elementary;

/// Failure to certify a real integral using the declarations on its input expressions.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum IntervalError {
    #[error("definite integration requires real bounds and parameters")]
    NonReal,
    #[error("integration variable declarations do not certify a continuous real domain")]
    DiscontinuousDomain,
    #[error("definite integration requires two rational bounds or two rational multiples of pi")]
    IncompatiblePiBounds,
    #[error(
        "integration with pi bounds requires a verified globally smooth trigonometric-polynomial primitive"
    )]
    UnverifiedPrimitive,
    #[error(transparent)]
    Declaration(#[from] DeclarationError),
    #[error(transparent)]
    Definite(#[from] DefiniteIntegralError),
    #[error(transparent)]
    Endpoint(#[from] ExprError),
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
}

/// Interpret variable declarations as interval guards, and parameter declarations as facts.
/// Rational multiples of π require a globally smooth, exactly verified primitive.
pub fn integrate_interval(
    expr: &Expr,
    var: &Symbol,
    lower: DefiniteIntegralBound<'_>,
    upper: DefiniteIntegralBound<'_>,
) -> Result<Expr, IntervalError> {
    use DefiniteIntegralBound::Finite;
    let endpoints = [lower, upper].into_iter().filter_map(|bound| match bound {
        Finite(value) => Some(value),
        _ => None,
    });
    if endpoints
        .clone()
        .any(|endpoint| endpoint.contains_symbol(var))
    {
        return Err(
            DefiniteIntegralError::from(DefiniteIntegralUnsupported::VariableInBound).into(),
        );
    }
    let expressions = std::iter::once(expr).chain(endpoints.clone());
    let declarations = symbol_declarations(expressions.map(Expr::domain_conditions))?;
    if declarations
        .values()
        .any(|flags| flags.get("real") == Some(&false))
    {
        return Err(IntervalError::NonReal);
    }
    let mut guards = Vec::new();
    if let Some(flags) = declarations.get(var.name()) {
        for (name, truth) in flags {
            check_cancelled()?;
            guards.extend(variable_condition(var, name, *truth)?);
        }
    }
    let expr = strip_symbol_declarations_for(expr, var).with_conditions(guards);
    if let (Finite(lo), Finite(hi)) = (lower, upper) {
        let [a, b] = [lo, hi].map(Expr::without_conditions);
        let pi = Expr::exact_constant(ExactConstant::Pi);
        for node in a.subexprs().chain(b.subexprs()) {
            check_cancelled()?;
            if node == &pi {
                let value = integrate_pi_interval(&expr, var, &a, &b)?;
                return Ok(value.with_conditions(
                    lo.domain_conditions()
                        .iter()
                        .chain(hi.domain_conditions())
                        .cloned(),
                ));
            }
        }
    }
    let assumptions = kernel_assumptions(None, std::iter::once(&expr).chain(endpoints))?;
    Ok(definite_integral_with_bounds(
        &expr,
        var,
        lower,
        upper,
        &assumptions,
    )?)
}

fn variable_condition(
    var: &Symbol,
    name: &str,
    holds: bool,
) -> Result<Option<DomainCondition>, IntervalError> {
    let variable = Expr::symbol(var.name());
    let predicate = match (name, holds) {
        ("real", true) => return Ok(None),
        ("positive", true) | ("nonpositive", false) => REAL_POSITIVE_DOMAIN_PREDICATE,
        ("nonnegative", true) | ("negative", false) => REAL_NONNEGATIVE_DOMAIN_PREDICATE,
        ("negative", true) | ("nonnegative", false) => "real.negative",
        ("nonpositive", true) | ("positive", false) => "real.nonpositive",
        ("nonzero", true) => return Ok(Some(DomainCondition::NonZero(variable))),
        _ => return Err(IntervalError::DiscontinuousDomain),
    };
    Ok(Some(DomainCondition::predicate(predicate, [variable])))
}

fn integrate_pi_interval(
    integrand: &Expr,
    variable: &Symbol,
    lower: &Expr,
    upper: &Expr,
) -> Result<Expr, IntervalError> {
    let multiple = |bound| {
        pi_multiple(DefiniteIntegralBound::Finite(bound)).ok_or(IntervalError::IncompatiblePiBounds)
    };
    let lower_multiple = multiple(lower)?;
    let upper_multiple = multiple(upper)?;
    if lower_multiple >= upper_multiple {
        return Err(
            DefiniteIntegralError::from(DefiniteIntegralUnsupported::InvalidInterval).into(),
        );
    }
    let primitive = verified_primitive(integrand, variable)?;
    let variable = Expr::symbol(variable.name());
    let at = |bound: &Expr| {
        substitute(
            &primitive,
            &HashMap::from([(variable.clone(), bound.clone())]),
        )
    };
    let difference = Expr::add([at(upper)?, Expr::mul([Expr::integer(-1), at(lower)?])]);
    Ok(simplify_elementary(&difference).map_err(DefiniteIntegralError::from)?)
}

fn verified_primitive(integrand: &Expr, variable: &Symbol) -> Result<Expr, IntervalError> {
    let Ok(primitive) = integrate_formal(integrand, variable) else {
        symrs_core::check_cancelled_now()?;
        return Err(IntervalError::UnverifiedPrimitive);
    };
    // A differential identity alone does not justify crossing a chart boundary.
    for node in primitive.expression().subexprs() {
        check_cancelled()?;
        if !node.domain_conditions().is_empty() || !smooth_node(node, variable) {
            return Err(IntervalError::UnverifiedPrimitive);
        }
    }
    Ok(primitive.into_expression())
}

fn smooth_node(node: &Expr, variable: &Symbol) -> bool {
    match node.view() {
        ExprView::Rational(_) | ExprView::Add(_) | ExprView::Mul(_) => true,
        ExprView::Symbol(symbol) => symbol == variable,
        ExprView::Pow { exponent, .. } => !exponent.is_negative(),
        ExprView::Function {
            function,
            args: [_],
        } => matches!(function.name(), "sin" | "cos"),
        ExprView::Function { function, args: [] } => function.name() == ExactConstant::Pi.name(),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{SYMBOL_ASSUMPTION_DOMAIN_PREDICATE, SymbolAssumptionKind};
    use crate::{pi, sin};
    use DefiniteIntegralBound::Finite;

    #[test]
    fn semicircle_uses_the_declared_or_signed_radius_and_preserves_guards() {
        use crate::math::declarations::declared_symbol;
        let var = Symbol::new("x");
        let x = Expr::from(&var);
        let positive = declared_symbol("r", [(SymbolAssumptionKind::Positive, true)]).unwrap();
        let unknown = Expr::symbol("r");
        let half_pi = Expr::rational(1, 2).unwrap() * pi();
        for (r, area) in [
            (&positive, &half_pi * positive.pow_i64(2).unwrap()),
            (&unknown, &half_pi * &unknown * crate::abs(&unknown)),
        ] {
            let base = r.pow_i64(2).unwrap() - x.pow_i64(2).unwrap();
            for source in [
                crate::sqrt(&base),
                Expr::pow_rational(
                    base.clone(),
                    num_rational::BigRational::new(1.into(), 2.into()),
                )
                .unwrap(),
            ] {
                let value = integrate_interval(&source, &var, Finite(&-r), Finite(r)).unwrap();
                assert_eq!(value, area);
            }
        }
    }

    #[test]
    fn semicircle_does_not_discharge_unrelated_holes() {
        let var = Symbol::new("x");
        let x = Expr::from(&var);
        let r = Expr::symbol("r");
        let source = crate::sqrt(r.pow_i64(2).unwrap() - x.pow_i64(2).unwrap())
            .with_domain_condition(DomainCondition::NonZero(x));
        assert!(integrate_interval(&source, &var, Finite(&-&r), Finite(&r)).is_err());
    }

    #[test]
    fn pi_interval_retains_endpoint_guards() {
        let guard = DomainCondition::NonZero(Expr::symbol("a"));
        let upper = pi().with_domain_condition(guard.clone());
        let value = integrate_interval(
            &sin(Expr::symbol("x")),
            &Symbol::new("x"),
            Finite(&Expr::integer(0)),
            Finite(&upper),
        )
        .unwrap();
        assert_eq!(value.without_conditions(), Expr::integer(2));
        assert!(value.domain_conditions().contains(&guard));
    }

    #[test]
    fn pi_interval_rejects_mixed_bounds_and_singular_primitives() {
        let x = Expr::symbol("x");
        let evaluate = |expr: &Expr, lower: &Expr| {
            integrate_interval(expr, &Symbol::new("x"), Finite(lower), Finite(&pi()))
        };
        assert!(matches!(
            evaluate(&x, &Expr::integer(1)),
            Err(IntervalError::IncompatiblePiBounds)
        ));
        assert!(matches!(
            evaluate(&Expr::pow(x, -1).unwrap(), &Expr::integer(0)),
            Err(IntervalError::UnverifiedPrimitive)
        ));
    }

    #[test]
    fn integer_declaration_does_not_certify_an_interval() {
        let x = Expr::symbol("x");
        let input = x.with_domain_condition(DomainCondition::predicate(
            SYMBOL_ASSUMPTION_DOMAIN_PREDICATE,
            [
                x.clone(),
                Expr::integer(SymbolAssumptionKind::Integer.encode(true)),
            ],
        ));
        let result = integrate_interval(
            &input,
            &Symbol::new("x"),
            Finite(&Expr::integer(0)),
            Finite(&Expr::integer(1)),
        );
        assert!(matches!(result, Err(IntervalError::DiscontinuousDomain)));
    }
}
