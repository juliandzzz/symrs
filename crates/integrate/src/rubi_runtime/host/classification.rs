use num_traits::{Signed, ToPrimitive};
use symrs_core::{Expr, ExprView, Symbol};

use crate::rubi_runtime::{algebra, polynomial, predicates as existing};
use crate::rule::algebraic;

use super::super::transform::atom;

pub(super) fn rational_degrees(u: &Expr, x: &Symbol) -> Option<[usize; 2]> {
    if polynomial::polynomial_q(u, x) {
        return Some([polynomial::expon(u, x)?, 0]);
    }
    match u.view() {
        ExprView::Pow { base, exponent } => {
            let k = exponent.magnitude().to_usize()?;
            let [p, q] = rational_degrees(base, x)?;
            let result = [p.checked_mul(k)?, q.checked_mul(k)?];
            Some(if exponent.is_negative() {
                [result[1], result[0]]
            } else {
                result
            })
        }
        ExprView::Mul(factors) => factors.iter().try_fold([0usize, 0usize], |[p, q], factor| {
            let [r, s] = rational_degrees(factor, x)?;
            Some([p.checked_add(r)?, q.checked_add(s)?])
        }),
        ExprView::Add(terms) => {
            let combined = algebra::try_together(u)?;
            if !existing::sum_q(&combined) && combined != *u {
                return rational_degrees(&combined, x);
            }
            terms.iter().try_fold([0usize, 0usize], |[p, q], term| {
                let [r, s] = rational_degrees(term, x)?;
                Some([p.checked_add(s)?.max(q.checked_add(r)?), q.checked_add(s)?])
            })
        }
        _ => Some([0, 0]),
    }
}

pub(super) fn quotient_of_linears(u: &Expr, x: &Symbol) -> Option<[Expr; 4]> {
    if existing::free_of_symbol(u, x) || polynomial::linear_q(u, x) {
        return Some([
            polynomial::coeff(u, x, 0),
            polynomial::coeff(u, x, 1),
            Expr::integer(1),
            Expr::integer(0),
        ]);
    }
    match u.view() {
        ExprView::Add(terms) => {
            let mut nonfree = terms
                .iter()
                .filter(|term| !existing::free_of_symbol(term, x));
            let v = nonfree.next()?;
            if nonfree.next().is_some() {
                return None;
            }
            let f = additive_part(u, x, true);
            let [a, b, c, d] = quotient_of_linears(v, x)?;
            Some([
                Expr::add([a, Expr::mul([f.clone(), c.clone()])]),
                Expr::add([b, Expr::mul([f, d.clone()])]),
                c,
                d,
            ])
        }
        ExprView::Pow { base, exponent } if exponent.to_i64() == Some(-1) => {
            let [a, b, c, d] = quotient_of_linears(base, x)?;
            Some([c, d, a, b])
        }
        ExprView::Mul(factors) => {
            let coefficient = algebra::free_factors(u, x);
            let mut nonfree = factors
                .iter()
                .filter(|factor| !existing::free_of_symbol(factor, x));
            let first = nonfree.next()?;
            let [a, b, c, d] = match nonfree.next() {
                None => quotient_of_linears(first, x)?,
                Some(second) if nonfree.next().is_none() => {
                    let [a, b, c, d] = quotient_of_linears(first, x)?;
                    let [e, f, g, h] = quotient_of_linears(second, x)?;
                    if existing::eq_q(&d, &Expr::integer(0))
                        && existing::eq_q(&f, &Expr::integer(0))
                    {
                        [
                            Expr::mul([a, e.clone()]),
                            Expr::mul([b, e]),
                            Expr::mul([c.clone(), g]),
                            Expr::mul([c, h]),
                        ]
                    } else if existing::eq_q(&b, &Expr::integer(0))
                        && existing::eq_q(&h, &Expr::integer(0))
                    {
                        [
                            Expr::mul([a.clone(), e]),
                            Expr::mul([a, f]),
                            Expr::mul([c, g.clone()]),
                            Expr::mul([d, g]),
                        ]
                    } else {
                        return None;
                    }
                }
                _ => return None,
            };
            Some([
                Expr::mul([coefficient.clone(), a]),
                Expr::mul([coefficient, b]),
                c,
                d,
            ])
        }
        _ => None,
    }
}

pub(super) fn generalized_degree(
    u: &Expr,
    x: &Symbol,
    count: usize,
    match_only: bool,
) -> Option<Expr> {
    let (sum, offset) = match u.view() {
        ExprView::Mul(factors) if !match_only => {
            let mut sum = None;
            let mut offset = Expr::integer(0);
            for factor in factors.iter().filter(|v| !existing::free_of_symbol(v, x)) {
                if existing::sum_q(factor) {
                    if sum.replace(factor).is_some() {
                        return None;
                    }
                } else {
                    offset += polynomial::direct_power(factor, x)?;
                }
            }
            (sum?, offset)
        }
        _ => (u, Expr::integer(0)),
    };
    let ExprView::Add(terms) = sum.view() else {
        return None;
    };
    if terms.len() != count {
        return None;
    }
    let mut powers = terms
        .iter()
        .map(|term| {
            let power = if existing::free_of_symbol(term, x) && !match_only {
                Expr::integer(0)
            } else {
                monomial_power(term, x)?
            };
            let shifted = Expr::add([offset.clone(), power]);
            existing::ne_q(&shifted, &Expr::integer(0)).then_some(shifted)
        })
        .collect::<Option<Vec<_>>>()?;
    if count == 2 {
        if match_only {
            return Some(difference(&powers[1], &powers[0]));
        }
        let diff = difference(&powers[1], &powers[0]);
        if existing::pos_q(&diff) {
            return Some(diff);
        }
        let diff = difference(&powers[0], &powers[1]);
        return existing::pos_q(&diff).then_some(diff);
    }
    for _ in 0..3 {
        if existing::eq_q(
            &difference(&powers[1], &powers[0]),
            &difference(&powers[2], &powers[1]),
        ) {
            let diff = difference(&powers[1], &powers[0]);
            return Some(if existing::neg_q(&diff) {
                Expr::mul([Expr::integer(-1), diff])
            } else {
                diff
            });
        }
        powers.rotate_left(1);
    }
    None
}

pub(super) fn polynomial_inner(v: &Expr, x: &Symbol) -> Expr {
    let nonfree = additive_part(v, x, false);
    algebra::nonfree_factors(&nonfree, x)
}

pub(super) fn polynomial_in(u: &Expr, v: &Expr, x: &Symbol) -> bool {
    if same(u, v) == Some(true) {
        return true;
    }
    if atom(u) {
        return u.as_symbol() != Some(x);
    }
    if let Some((base, power)) = polynomial::power_parts(u) {
        if let Some((other_base, other_power)) = polynomial::power_parts(v)
            && same(base, other_base) == Some(true)
        {
            let Some(reciprocal) = Expr::pow(other_power, -1).ok() else {
                return false;
            };
            return existing::igt_q(
                &algebra::together(&Expr::mul([power, reciprocal])),
                &Expr::integer(0),
            );
        }
        return existing::igt_q(&power, &Expr::integer(0)) && polynomial_in(base, v, x);
    }
    match u.view() {
        ExprView::Add(terms) | ExprView::Mul(terms) => {
            terms.iter().all(|term| polynomial_in(term, v, x))
        }
        _ => false,
    }
}

pub(super) fn additive_part(u: &Expr, x: &Symbol, free: bool) -> Expr {
    match u.view() {
        ExprView::Add(terms) => Expr::add(
            terms
                .iter()
                .filter(|term| existing::free_of_symbol(term, x) == free)
                .cloned(),
        ),
        _ if existing::free_of_symbol(u, x) == free => u.clone(),
        _ => Expr::integer(0),
    }
}

pub(super) fn monomial_power(u: &Expr, x: &Symbol) -> Option<Expr> {
    polynomial::direct_power(&algebra::nonfree_factors(u, x), x)
}

fn difference(a: &Expr, b: &Expr) -> Expr {
    Expr::add([a.clone(), Expr::mul([Expr::integer(-1), b.clone()])])
}

fn same(a: &Expr, b: &Expr) -> Option<bool> {
    Some(algebraic(a).ok()? == algebraic(b).ok()?)
}
