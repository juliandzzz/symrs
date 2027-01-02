//! The certificate replays exactly these local rules, without calling the dispatcher.

mod chain;
mod inverse;
#[cfg(test)]
mod tests;
mod trigonometric;

use std::collections::HashMap;

use num_bigint::BigInt;
use symrs_core::check_cancelled;

use crate::{Expr, ExprView, Polynomial, Symbol};
use chain::constant;

const CONSTANT: u64 = 1;
const SUM: u64 = 1 << 1;
const PRODUCT: u64 = 1 << 2;
const CHAIN: u64 = 1 << 3;
const POLYNOMIAL: u64 = 1 << 4;

pub(super) fn derive(integrand: &Expr, variable: &Symbol) -> Option<Expr> {
    solve(integrand, variable, &mut HashMap::new())
}

// Both metadata queries read cached DAG headers. A Bloom hit only enables
// candidates: it never licenses dividing by a variable-dependent expression.
fn candidates(expr: &Expr, variable: &Symbol) -> u64 {
    if !expr.may_contain_symbol(variable) {
        return CONSTANT;
    }
    let direct = match expr.view() {
        ExprView::Rational(_) => CONSTANT,
        ExprView::Symbol(symbol) if symbol != variable => CONSTANT,
        ExprView::Add(_) => SUM,
        ExprView::Mul(_) => PRODUCT,
        ExprView::Function { args: [_], .. }
        | ExprView::Symbol(_)
        | ExprView::Pow { .. }
        | ExprView::RationalPow { .. } => CHAIN,
        ExprView::Function { .. } => 0,
    };
    if expr.is_unguarded_polynomial() && matches!(direct, PRODUCT | CHAIN) {
        direct | POLYNOMIAL
    } else {
        direct
    }
}

fn solve(expr: &Expr, variable: &Symbol, sums: &mut HashMap<usize, Expr>) -> Option<Expr> {
    check_cancelled().ok()?;
    let mask = candidates(expr, variable);
    let primitive = match mask & !POLYNOMIAL {
        CONSTANT => Some(Expr::mul([constant(expr, variable)?, Expr::from(variable)])),
        SUM => {
            let shared = expr.shared_node_id();
            if let Some(value) = shared.and_then(|id| sums.get(&id)) {
                return Some(value.clone());
            }
            let terms = expr
                .children()
                .iter()
                .map(|term| solve(term, variable, sums))
                .collect::<Option<Vec<_>>>()?;
            let sum = Expr::add(terms);
            if let Some(id) = shared {
                sums.insert(id, sum.clone());
            }
            Some(sum)
        }
        PRODUCT => product(expr.children(), variable, sums),
        CHAIN => chain::apply(expr, std::iter::empty(), variable),
        _ => None,
    };
    if primitive.is_some() {
        return primitive;
    }
    if mask & POLYNOMIAL != 0 {
        return polynomial(expr, variable);
    }
    if !expr.domain_conditions().is_empty() {
        let value = expr.without_conditions();
        if value.is_unguarded_polynomial() {
            return polynomial(&value, variable);
        }
    }
    match expr.view() {
        ExprView::Pow { .. } => trigonometric::integrate(std::slice::from_ref(expr), variable),
        ExprView::Mul(factors) => trigonometric::integrate(factors, variable),
        _ => None,
    }
}

fn product(factors: &[Expr], variable: &Symbol, sums: &mut HashMap<usize, Expr>) -> Option<Expr> {
    let mut active = factors
        .iter()
        .enumerate()
        .filter(|(_, factor)| candidates(factor, variable) != CONSTANT);
    let (index, first) = active.next()?;
    let others = |i| factors[..i].iter().chain(&factors[i + 1..]);
    if active.next().is_none() {
        // Match before pulling out constants: a·exp(ax) needs no a ≠ 0 guard.
        if candidates(first, variable) & CHAIN != 0
            && let Some(value) = chain::apply(first, others(index), variable)
        {
            return Some(value);
        }
        let primitive = solve(first, variable, sums)?;
        let mut scaled = Vec::with_capacity(factors.len());
        scaled.push(primitive);
        for factor in others(index) {
            check_cancelled().ok()?;
            scaled.push(constant(factor, variable)?);
        }
        return Some(Expr::mul(scaled));
    }
    for (i, factor) in factors.iter().enumerate() {
        check_cancelled().ok()?;
        if candidates(factor, variable) & CHAIN != 0
            && let Some(result) = chain::apply(factor, others(i), variable)
        {
            return Some(result);
        }
    }
    None
}

fn polynomial(expr: &Expr, variable: &Symbol) -> Option<Expr> {
    check_cancelled().ok()?;
    let polynomial = Polynomial::from_expr(expr).ok()?;
    let axis = polynomial.variables().iter().position(|v| v == variable);
    // F = x sum c_m m/(1 + deg_x m). Keep x outside so even a maximal
    // sparse exponent need not be incremented in the polynomial ring.
    let mut coefficients = Vec::with_capacity(polynomial.term_count());
    for (powers, coefficient) in &polynomial {
        check_cancelled().ok()?;
        let degree = axis.map_or(0, |i| powers[i]);
        coefficients.push(coefficient / BigInt::from(u64::from(degree) + 1));
    }
    let quotient = Expr::from_polynomial_terms(
        polynomial.variables(),
        polynomial
            .terms()
            .map(|(powers, _)| powers)
            .zip(&coefficients),
    );
    Some(Expr::mul([Expr::from(variable), quotient]))
}
