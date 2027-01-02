//! Conservative affine entailment. Refute each polarity independently; a
//! feasible integer relaxation is not itself a proof of either polarity.

mod affine;

use std::cmp::Ordering;
use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::Zero;
use symrs_core::check_cancelled;

use super::{LocalFacts, Predicate};
use crate::math::PredicateDecision;
use crate::{Expr, ExprView, Polynomial, Symbol};

pub(super) fn decide(ctx: &LocalFacts, query: &Predicate) -> PredicateDecision {
    solve(ctx, query).unwrap_or(PredicateDecision::Unknown)
}

fn solve(ctx: &LocalFacts, query: &Predicate) -> Option<PredicateDecision> {
    check_cancelled().ok()?;
    if ctx.is_empty() {
        return None;
    }
    let (difference, accepted) = query.comparison()?;
    let variables: Vec<_> = difference.free_symbols_iter().cloned().collect();
    // A chain extension with a fresh endpoint needs neither expansion nor
    // traversal of the old chain.
    if variables.is_empty() || variables.iter().any(|v| ctx.mentioning(v).next().is_none()) {
        return None;
    }
    let mut columns = HashMap::new();
    let goal = Form::new(ctx, &mut columns, &difference, accepted)?;
    let mut facts = Vec::new();
    for (predicate, truth) in ctx.connected(&variables)? {
        check_cancelled().ok()?;
        let comparison = match predicate {
            Predicate::PositiveInteger(x) if truth => Predicate::positive(x.clone()).comparison(),
            _ => predicate.comparison(),
        };
        let Some((difference, accepted)) = comparison else {
            continue;
        };
        // Unsupported premises may be dropped, never unsupported queries.
        if let Some(form) = Form::new(ctx, &mut columns, &difference, accepted) {
            facts.push((form, truth));
        }
    }
    let mut integral = vec![false; columns.len().checked_add(1)?];
    for (index, domain) in columns.into_values() {
        integral[index] = !matches!(domain, Domain::Real);
    }
    let yes = possible(&integral, &facts, &goal, true)?;
    let no = possible(&integral, &facts, &goal, false)?;
    Some(match (yes, no) {
        (true, false) => PredicateDecision::True,
        (false, true) => PredicateDecision::False,
        _ => PredicateDecision::Unknown,
    })
}

fn possible(integral: &[bool], facts: &[(Form, bool)], goal: &Form, truth: bool) -> Option<bool> {
    let mut rows = Vec::new();
    let mut exclusions = Vec::new();
    let premises = facts.iter().map(|(form, holds)| (form, *holds));
    for (form, holds) in premises.chain([(goal, truth)]) {
        check_cancelled().ok()?;
        let accepts = |order| form.accepted.contains(&order) == holds;
        let strict = !accepts(Ordering::Equal);
        let upper = Bound {
            form,
            reverse: false,
            strict,
        };
        let lower = Bound {
            form,
            reverse: true,
            strict,
        };
        match (accepts(Ordering::Less), accepts(Ordering::Greater)) {
            (true, false) => rows.push(upper),
            (false, true) => rows.push(lower),
            (false, false) => rows.extend([upper, lower]),
            (true, true) => exclusions.push([upper, lower]),
        }
    }
    if exclusions.is_empty() {
        return affine::feasible(integral, &rows);
    }
    // A convex set lies in a finite union of hyperplanes only if one covers
    // it. Testing each exclusion separately avoids exponential sign splits.
    // On a lattice this remains a necessary condition, not a witness test.
    for alternatives in exclusions {
        let mut possible = false;
        for bound in alternatives {
            rows.push(bound);
            possible = affine::feasible(integral, &rows)?;
            rows.pop();
            if possible {
                break;
            }
        }
        if !possible {
            return Some(false);
        }
    }
    Some(true)
}

struct Bound<'a> {
    form: &'a Form,
    reverse: bool,
    strict: bool,
}

struct Form {
    terms: Vec<(usize, BigRational)>,
    accepted: &'static [Ordering],
    bound: BigRational,
}

impl Form {
    fn new(
        ctx: &LocalFacts,
        columns: &mut HashMap<Symbol, (usize, Domain)>,
        difference: &Expr,
        accepted: &'static [Ordering],
    ) -> Option<Self> {
        // Reject nonlinear products and powers *before* expanding polynomial
        // support. Totality and rational coefficients are checked by the kernel.
        for node in difference.subexprs() {
            check_cancelled().ok()?;
            match node.view() {
                ExprView::Rational(_) | ExprView::Symbol(_) | ExprView::Add(_) => {}
                ExprView::Mul(factors)
                    if factors
                        .iter()
                        .filter(|x| x.as_rational().is_none())
                        .nth(1)
                        .is_none() => {}
                _ => return None,
            }
        }
        let poly = Polynomial::from_expr(difference).ok()?;
        let mut terms = Vec::new();
        let mut bound = BigRational::zero();
        for (powers, coefficient) in poly.terms() {
            check_cancelled().ok()?;
            let Some(position) = powers.iter().position(|&power| power != 0) else {
                bound -= coefficient;
                continue;
            };
            let variable = &poly.variables()[position];
            // Index zero denotes the constant origin in the order graph.
            let next = columns.len().checked_add(1)?;
            let (index, domain) = *columns
                .entry(variable.clone())
                .or_insert_with(|| (next, Domain::of(ctx, variable)));
            // Substitute 2k + r for parity facts before deriving lattice cuts.
            let weight = match domain {
                Domain::Real | Domain::Integer => coefficient.clone(),
                Domain::Even => coefficient + coefficient,
                Domain::Odd => {
                    bound -= coefficient;
                    coefficient + coefficient
                }
            };
            terms.push((index, weight));
        }
        Some(Self {
            terms,
            accepted,
            bound,
        })
    }
}

#[derive(Clone, Copy)]
enum Domain {
    Real,
    Integer,
    Even,
    Odd,
}

impl Domain {
    fn of(ctx: &LocalFacts, symbol: &Symbol) -> Self {
        let x = Expr::symbol(symbol.name());
        if ctx.decide_local(&Predicate::Integer(x.clone())) != PredicateDecision::True {
            return Self::Real;
        }
        if ctx.decide_local(&Predicate::Even(x.clone())) == PredicateDecision::True {
            Self::Even
        } else if ctx.decide_local(&Predicate::Odd(x)) == PredicateDecision::True {
            Self::Odd
        } else {
            Self::Integer
        }
    }
}

#[cfg(test)]
mod tests;
