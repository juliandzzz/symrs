//! Rational cancellation with one real square-root generator.

use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Signed;

use super::protect_nonrational_atoms;
use crate::math::RationalFunctionError;
use crate::{
    DomainCondition, Expr, ExprView, PolynomialError, RationalFunction, Symbol, substitute,
};

/// Cancel a rational expression with one symbolic half-power base. Returns
/// `None` outside this fragment; the caller can still treat its atoms formally.
/// The original root branch and source domain are retained.
pub fn cancel_quadratic_radicals(expression: &Expr) -> Result<Option<Expr>, RationalFunctionError> {
    let value = expression.without_conditions();
    if !value.subexprs().any(|e| half_power(e).is_some()) {
        return Ok(None);
    }
    let (protected, mut restore) = protect_nonrational_atoms(&value);
    let mut powers = restore
        .iter()
        .filter_map(|(name, atom)| {
            let (base, power) = half_power(atom)?;
            Some((name, base, power))
        })
        .collect::<Vec<_>>();
    powers.sort_unstable_by_key(|&(name, _, _)| name);
    let Some(&(generator, base, _)) = powers.first() else {
        return Ok(None);
    };
    if base.subexprs().any(|e| {
        matches!(
            e.view(),
            ExprView::RationalPow { .. } | ExprView::Function { .. }
        )
    }) {
        return Ok(None);
    }

    // Protection has already moved negative exponents to reciprocals. Give
    // every remaining A^(p/2) the same generator S, with integer exponent p.
    let mut replacements = HashMap::new();
    for (name, arg, power) in powers {
        if arg != base {
            return Ok(None);
        }
        replacements.insert(name.clone(), Expr::pow(generator.clone(), power.clone())?);
    }
    replacements.extend(affine_coordinate(expression, base, generator)?);
    let lifted = substitute(&protected, &replacements)?;
    let fraction = RationalFunction::cancel_expr_algebraic(&lifted)?.without_conditions();
    let reduced = reduce_squares(fraction, generator, base)?;
    let root = Expr::pow_rational(base.clone(), BigRational::new(1.into(), 2.into()))?;
    restore.insert(generator.clone(), root);
    let result = substitute(&reduced, &restore)?;
    Ok(Some(result.with_conditions(
        expression.domain_conditions().iter().cloned(),
    )))
}

fn half_power(expr: &Expr) -> Option<(&Expr, &BigInt)> {
    if let ExprView::RationalPow { base, exponent } = expr.view()
        && exponent.denom() == &2.into()
        && base.as_rational().is_none()
    {
        return Some((base, exponent.numer()));
    }
    None
}

// For S² = u y + b, the change y = (S² - b)/u makes S an independent
// variable. This exposes factors that reducing numerator and denominator
// separately modulo S² - A would obscure. Require u to be a unit on the
// source domain: otherwise the substitution could introduce a new pole.
fn affine_coordinate(
    source: &Expr,
    base: &Expr,
    root: &Expr,
) -> Result<Option<(Expr, Expr)>, RationalFunctionError> {
    let terms = match base.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(base),
    };
    for term in terms {
        crate::check_cancelled().map_err(PolynomialError::from)?;
        let factors = match term.view() {
            ExprView::Mul(factors) => factors,
            _ => std::slice::from_ref(term),
        };
        for parameter in factors {
            let Some(symbol) = parameter.as_symbol() else {
                continue;
            };
            if terms.iter().any(|t| t != term && t.contains_symbol(symbol)) {
                continue;
            }
            let slope = Expr::mul(factors.iter().filter(|&x| x != parameter).cloned());
            if slope.contains_symbol(symbol) || !is_unit(&slope, source) {
                continue;
            }
            let intercept = Expr::add(terms.iter().filter(|&t| t != term).cloned());
            let value = (Expr::pow(root.clone(), 2)? - intercept).div(&slope)?;
            return Ok(Some((parameter.clone(), value)));
        }
    }
    Ok(None)
}

fn is_unit(value: &Expr, source: &Expr) -> bool {
    match value.view() {
        ExprView::Rational(_) => !value.is_zero(),
        ExprView::Mul(factors) => factors.iter().all(|f| is_unit(f, source)),
        ExprView::Pow { base, exponent } => exponent.is_negative() || is_unit(base, source),
        ExprView::Symbol(symbol) => {
            source.domain_conditions().iter().any(|guard| {
                matches!(guard, DomainCondition::NonZero(arg) if has_factor(arg, symbol))
            }) || source.without_conditions().subexprs().any(|e| {
                matches!(e.view(), ExprView::Pow {base, exponent} if exponent.is_negative() && has_factor(base, symbol))
            })
        }
        _ => false,
    }
}

fn has_factor(expr: &Expr, symbol: &Symbol) -> bool {
    match expr.view() {
        ExprView::Symbol(s) => s == symbol,
        ExprView::Mul(factors) => factors.iter().any(|f| has_factor(f, symbol)),
        ExprView::Pow { base, .. } => has_factor(base, symbol),
        _ => false,
    }
}

// Reduce powers in polynomial sums after cancellation, including those from
// the coordinate change. Leave isolated monomial powers compact (e.g. S^-3).
fn reduce_squares(fraction: Expr, root: &Expr, base: &Expr) -> Result<Expr, RationalFunctionError> {
    let mut reductions = HashMap::new();
    for sum in fraction
        .subexprs()
        .filter(|e| matches!(e.view(), ExprView::Add(_)))
    {
        for node in sum.subexprs() {
            if let ExprView::Pow {
                base: arg,
                exponent,
            } = node.view()
                && arg == root
                && exponent > &1.into()
            {
                let whole = Expr::pow(base.clone(), exponent >> 1usize)?;
                let replacement = if exponent.bit(0) {
                    Expr::mul([whole, root.clone()])
                } else {
                    whole
                };
                reductions.insert(node.clone(), replacement);
            }
        }
    }
    if reductions.is_empty() {
        return Ok(fraction);
    }
    let remainder = substitute(&fraction, &reductions)?;
    Ok(RationalFunction::cancel_expr_algebraic(&remainder)?.without_conditions())
}
