use std::collections::{HashMap, HashSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use crate::{Expr, ExprView, Polynomial, RationalFunction, Symbol, substitute};

mod algebraic_apart;
pub mod bounded_rewrite;
pub mod branch_aware_simplify;
pub mod complex_simplification;
pub mod full_simplification;
pub mod goal_simplification;
pub mod guarded_cancellation;
pub mod inverse_hyperbolic;
pub mod log_simplification;
mod power_normalization;
pub mod radical_simplification;
pub mod sympy_simplify;
pub mod trig_identity;

fn rewrite_bottom_up(expression: &Expr, mut rewrite: impl FnMut(&Expr) -> Option<Expr>) -> Expr {
    let mut rewritten = HashMap::<&Expr, Expr>::new();
    let mut pending = vec![(expression, false)];
    while let Some((source, children_ready)) = pending.pop() {
        if rewritten.contains_key(source) {
            continue;
        }
        if !children_ready {
            pending.push((source, true));
            pending.extend(source.children().iter().map(|child| (child, false)));
            continue;
        }

        let child = |original: &Expr| rewritten[original].clone();
        let rebuilt = if source
            .children()
            .iter()
            .any(|original| original != &rewritten[original])
        {
            match source.view() {
                ExprView::Add(terms) => Expr::add(terms.iter().map(child)),
                ExprView::Mul(factors) => Expr::mul(factors.iter().map(child)),
                ExprView::Pow { base, exponent } => {
                    let Ok(power) = Expr::pow(child(base), exponent.clone()) else {
                        // A semantically zero denominator can become literal zero during rewriting.
                        rewritten.insert(source, source.clone());
                        continue;
                    };
                    power
                }
                ExprView::RationalPow { base, exponent } => {
                    let Ok(power) = Expr::pow_rational(child(base), exponent.clone()) else {
                        // A previously symbolic real power can become explicitly undefined.
                        rewritten.insert(source, source.clone());
                        continue;
                    };
                    power
                }
                ExprView::Function { function, args } => {
                    Expr::apply(function.name(), args.iter().map(child))
                }
                ExprView::Rational(_) | ExprView::Symbol(_) => {
                    unreachable!("leaf has no changed children")
                }
            }
            .with_conditions(source.domain_conditions().iter().cloned())
        } else {
            source.clone()
        };
        let replacement = rewrite(&rebuilt)
            .map(|value| value.with_conditions(rebuilt.domain_conditions().iter().cloned()))
            .unwrap_or(rebuilt);
        rewritten.insert(source, replacement);
    }
    rewritten.remove(expression).expect("source was traversed")
}

/// Replaces opaque non-rational subexpressions with fresh symbols so
/// `RationalFunction::from_expr_algebraic` can combine and cancel fractions.
pub(super) fn protect_nonrational_atoms(expression: &Expr) -> (Expr, HashMap<Expr, Expr>) {
    let mut reserved: HashSet<Symbol> = expression.free_symbols_iter().cloned().collect();
    let mut next_id = 0usize;
    let mut atom_to_sym: HashMap<Expr, Expr> = HashMap::new();
    let mut restore: HashMap<Expr, Expr> = HashMap::new();
    let mut protect = |node: &Expr| -> Expr {
        let key = node.without_conditions();
        if let Some(sym) = atom_to_sym.get(&key) {
            return sym.clone();
        }
        let symbol = loop {
            let candidate = Symbol::new(format!("__symrs_atom_{next_id}"));
            next_id += 1;
            if reserved.insert(candidate.clone()) {
                break candidate;
            }
        };
        let sym_expr = Expr::symbol(symbol.name());
        atom_to_sym.insert(key, sym_expr.clone());
        restore.insert(sym_expr.clone(), node.clone());
        sym_expr
    };
    fn walk(node: &Expr, protect: &mut impl FnMut(&Expr) -> Expr) -> Expr {
        match node.view() {
            ExprView::Rational(_) | ExprView::Symbol(_) => node.without_conditions(),
            ExprView::Add(terms) => Expr::add(terms.iter().map(|t| walk(t, protect))),
            ExprView::Mul(factors) => Expr::mul(factors.iter().map(|f| walk(f, protect))),
            ExprView::Pow { base, exponent } => {
                let inner = walk(base, protect);
                Expr::pow(inner, exponent.clone()).unwrap_or_else(|_| protect(node))
            }
            ExprView::RationalPow { base, exponent } if exponent.is_negative() => {
                if let Ok(positive) = Expr::pow_rational(base.clone(), -exponent.clone())
                    && let Ok(inv) = Expr::pow(protect(&positive), -1)
                {
                    inv
                } else {
                    protect(node)
                }
            }
            ExprView::RationalPow { .. } | ExprView::Function { .. } => protect(node),
        }
    }
    let protected = walk(expression, &mut protect);
    (protected, restore)
}

/// Combines a rational expression (possibly containing opaque atoms) into a
/// single reduced fraction, restoring atoms afterwards.
pub(super) fn rational_combine_atoms(expression: &Expr) -> Option<Expr> {
    if expression.node_count() > 256 {
        return None;
    }
    let (protected, restore) = protect_nonrational_atoms(expression);
    let rational = RationalFunction::from_expr_algebraic(&protected).ok()?;
    let combined = rational.to_expr().ok()?;
    let restored = if restore.is_empty() {
        combined
    } else {
        substitute(&combined, &restore).ok()?
    };
    Some(restored.with_conditions(expression.domain_conditions().iter().cloned()))
}

/// Factors rational and monomial content out of a polynomial, returning
/// `(rational_content, [(symbol, exponent)], primitive_part_expr)`.
pub(super) fn factor_monomial_content(
    poly: &Polynomial,
) -> (BigRational, Vec<(Symbol, u32)>, Expr) {
    if poly.is_zero() {
        return (BigRational::zero(), Vec::new(), Expr::integer(0));
    }
    let vars = poly.variables();
    let mut min_exps = vec![u32::MAX; vars.len()];
    let mut num_gcd = BigInt::zero();
    let mut den_lcm = BigInt::one();
    let mut first_sign: Option<bool> = None;
    for (exps, coeff) in poly.terms() {
        if first_sign.is_none() {
            first_sign = Some(coeff.is_negative());
        }
        for (slot, &exp) in min_exps.iter_mut().zip(exps.iter()) {
            if exp < *slot {
                *slot = exp;
            }
        }
        num_gcd = bigint_gcd(num_gcd, coeff.numer().abs());
        den_lcm = bigint_lcm(den_lcm, coeff.denom().clone());
    }
    if num_gcd.is_zero() {
        num_gcd = BigInt::one();
    }
    let mut content = BigRational::new(num_gcd, den_lcm);
    if first_sign == Some(true) {
        content = -content;
    }
    let monomial: Vec<(Symbol, u32)> = vars
        .iter()
        .zip(min_exps.iter())
        .filter(|&(_, &exp)| exp > 0 && exp != u32::MAX)
        .map(|(sym, &exp)| (sym.clone(), exp))
        .collect();
    let inv_content = content.recip();
    let mut prim_terms = Vec::new();
    for (exps, coeff) in poly.terms() {
        let scaled = coeff * &inv_content;
        let mut factors = vec![Expr::from_normalized_rational(scaled)];
        for ((sym, &exp), &min_exp) in vars.iter().zip(exps.iter()).zip(min_exps.iter()) {
            let rem = exp - min_exp;
            if rem > 0 {
                factors.push(
                    Expr::pow(Expr::symbol(sym.name()), BigInt::from(rem))
                        .expect("nonnegative symbol power is defined"),
                );
            }
        }
        prim_terms.push(Expr::mul(factors));
    }
    (content, monomial, Expr::add(prim_terms))
}

fn bigint_gcd(mut a: BigInt, mut b: BigInt) -> BigInt {
    while !b.is_zero() {
        let r = a % &b;
        a = b;
        b = r;
    }
    a.abs()
}

fn bigint_lcm(a: BigInt, b: BigInt) -> BigInt {
    if a.is_zero() || b.is_zero() {
        return BigInt::zero();
    }
    let g = bigint_gcd(a.clone(), b.clone());
    (a / g * b).abs()
}
