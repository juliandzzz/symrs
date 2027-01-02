use std::collections::{HashMap, HashSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use crate::{Expr, ExprView, Polynomial, Symbol, substitute};

pub mod aegraph;
pub mod bounded_rewrite;
pub mod branch_aware_simplify;
pub mod complex_simplification;
pub mod field_bridge;
pub mod full_simplification;
pub mod goal_simplification;
pub mod guarded_cancellation;
pub mod inverse_hyperbolic;
pub mod log_simplification;
pub mod polynomial;
pub mod radical_simplification;
pub mod targeted;
pub mod trig_identity;

use field_bridge::quadratic;
pub use field_bridge::{BridgeError, BridgeOptions, ExprFieldBridge, together_expr};

/// Applies elementary and rational canonical simplification.
pub fn simplify_expression(expression: &Expr, assumptions: &crate::Assumptions) -> Expr {
    let elementary = crate::simplify_elementary(expression).unwrap_or_else(|_| expression.clone());
    let combined = crate::simplification::combine_fractional_powers(&elementary, Some(assumptions));
    let rational = match crate::simplification::simplify(
        &combined,
        &[],
        crate::simplification::SimplifyGoal::RationalCanonical,
        crate::simplification::SimplifyLimits::default(),
    ) {
        Ok(result) => result.target().clone(),
        Err(_) => combined,
    };
    let powers = crate::simplification::combine_fractional_powers(&rational, Some(assumptions));
    let combined_logs = crate::simplification::logcombine(&powers, Some(assumptions));
    crate::math::simplify_reciprocal_logs(&combined_logs, assumptions)
}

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

        let Some(rebuilt) = rebuild_with_children(source, |child| &rewritten[child]) else {
            rewritten.insert(source, source.clone());
            continue;
        };
        let replacement = rewrite(&rebuilt)
            .map(|value| value.with_conditions(rebuilt.domain_conditions().iter().cloned()))
            .unwrap_or(rebuilt);
        rewritten.insert(source, replacement);
    }
    rewritten.remove(expression).expect("source was traversed")
}

// A rewrite can expose a zero denominator or an invalid real root. Keep the
// previous representative when the new children cannot form a defined value.
fn rebuild_with_children<'a>(source: &Expr, child: impl Fn(&Expr) -> &'a Expr) -> Option<Expr> {
    if source.children().iter().all(|arg| arg == child(arg)) {
        return Some(source.clone());
    }
    let rebuilt = match source.view() {
        ExprView::Add(terms) => Expr::add(terms.iter().map(&child).cloned()),
        ExprView::Mul(factors) => Expr::mul(factors.iter().map(&child).cloned()),
        ExprView::Pow { base, exponent } => {
            Expr::pow(child(base).clone(), exponent.clone()).ok()?
        }
        ExprView::RationalPow { base, exponent } => {
            Expr::pow_rational(child(base).clone(), exponent.clone()).ok()?
        }
        ExprView::Function { function, args } => {
            Expr::apply(function.name(), args.iter().map(&child).cloned())
        }
        ExprView::Rational(_) | ExprView::Symbol(_) => unreachable!("leaf has no changed children"),
    };
    Some(rebuilt.with_conditions(source.domain_conditions().iter().cloned()))
}

/// One simultaneous substitution in each direction. A later source symbol
/// can itself be the name of an earlier atom, so it gets its own fresh name.
#[derive(Clone, Debug, Default)]
struct AtomTable {
    occupied: HashSet<Symbol>,
    names: HashMap<Expr, Expr>,
    originals: HashMap<Expr, Expr>,
    next: usize,
}

impl AtomTable {
    fn reserve(&mut self, symbols: impl IntoIterator<Item = Symbol>) {
        self.occupied.extend(symbols);
    }

    fn encode_symbol(&mut self, node: &Expr) -> Expr {
        if self.originals.contains_key(node) {
            self.intern(node)
        } else {
            node.clone()
        }
    }

    fn protect(
        &mut self,
        expr: &Expr,
        allow_opaque_atoms: bool,
        select: impl Fn(&Expr) -> bool,
    ) -> Result<Expr, BridgeError> {
        // Substitute only the current selections, not atoms from previous inputs.
        let mut replacements = HashMap::new();
        for node in expr.subexprs() {
            crate::check_cancelled()?;
            let key = match node.view() {
                ExprView::RationalPow { .. } | ExprView::Function { .. } => {
                    if !allow_opaque_atoms {
                        return Err(BridgeError::OpaqueAtom(node.clone()));
                    }
                    let value = node.without_conditions();
                    if !select(&value) {
                        continue;
                    }
                    value
                }
                ExprView::Symbol(_) => {
                    let symbol = node.without_conditions();
                    if !self.originals.contains_key(&symbol) {
                        continue;
                    }
                    symbol
                }
                _ => continue,
            };
            // Substitution transports the guards of each occurrence separately.
            let name = self.intern(&key);
            replacements.insert(key, name);
        }
        Ok(substitute(expr, &replacements)?)
    }

    fn restore(&self, formal: &Expr) -> Result<Expr, crate::ExprError> {
        substitute(formal, &self.originals)
    }

    fn intern(&mut self, node: &Expr) -> Expr {
        let key = node.without_conditions();
        if let Some(name) = self.names.get(&key) {
            return name.clone();
        }
        let symbol = loop {
            let candidate = Symbol::new(format!("__symrs_atom_{}", self.next));
            self.next += 1;
            if self.occupied.insert(candidate.clone()) {
                break candidate;
            }
        };
        let name = Expr::symbol(symbol.name());
        self.names.insert(key, name.clone());
        self.originals.insert(name.clone(), node.clone());
        name
    }

    fn opaque(&mut self, node: &Expr) -> Expr {
        if let ExprView::RationalPow { base, exponent } = node.view()
            && exponent.is_negative()
            && let Ok(positive) = Expr::pow_rational(base.clone(), -exponent.clone())
        {
            return Expr::pow(self.intern(&positive), -1).expect("a formal symbol is invertible");
        }
        self.intern(node)
    }
}

/// Rebuild just the rational skeleton. Never descend into opaque applications.
fn map_rational<E>(
    expression: &Expr,
    mut leaf: impl FnMut(&Expr) -> Result<Expr, E>,
) -> Result<Expr, E> {
    let mut mapped = HashMap::<usize, Expr>::new();
    let mut stack = vec![(expression, false)];
    while let Some((node, ready)) = stack.pop() {
        let id = node.value_node_id();
        if mapped.contains_key(&id) {
            continue;
        }
        if !ready
            && matches!(
                node.view(),
                ExprView::Add(_) | ExprView::Mul(_) | ExprView::Pow { .. }
            )
        {
            stack.push((node, true));
            stack.extend(node.children().iter().rev().map(|child| (child, false)));
            continue;
        }
        let child = |e: &Expr| mapped[&e.value_node_id()].clone();
        let value = match node.view() {
            ExprView::Rational(_) => node.without_conditions(),
            ExprView::Add(args) => Expr::add(args.iter().map(child)),
            ExprView::Mul(args) => Expr::mul(args.iter().map(child)),
            ExprView::Pow { base, exponent } => match Expr::pow(child(base), exponent.clone()) {
                Ok(power) => power,
                Err(_) => leaf(node)?,
            },
            _ => leaf(node)?,
        };
        mapped.insert(id, value);
    }
    Ok(mapped
        .remove(&expression.value_node_id())
        .expect("mapped the root"))
}

/// Local formalization for rewrites which operate on the unexpanded expression.
pub(super) fn protect_nonrational_atoms(expression: &Expr) -> (Expr, HashMap<Expr, Expr>) {
    let mut table = AtomTable::default();
    table.reserve(expression.free_symbols_iter().cloned());
    let Ok(value) = map_rational::<std::convert::Infallible>(expression, |node| {
        Ok(if node.as_symbol().is_some() {
            node.without_conditions()
        } else {
            table.opaque(node)
        })
    });
    (value, table.originals)
}

/// Combines a rational expression (possibly containing opaque atoms) into a
/// single reduced fraction, restoring atoms afterwards.
pub(super) fn rational_combine_atoms(expression: &Expr) -> Option<Expr> {
    together_expr(expression, BridgeOptions::default()).ok()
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atom_protection_preserves_shared_arithmetic_and_fresh_names() {
        let reserved = Expr::symbol("__symrs_atom_0");
        let atom = Expr::apply("sin", [reserved.clone()]);
        for depth in [10, 20, 40] {
            let input = (0..depth).fold(Expr::add([atom.clone(), reserved.clone()]), |x, _| {
                Expr::add([Expr::pow(x.clone(), 2).unwrap(), Expr::pow(x, 3).unwrap()])
            });
            let (protected, restore) = protect_nonrational_atoms(&input);
            assert_eq!(restore.len(), 1);
            assert_eq!(restore.get(&Expr::symbol("__symrs_atom_1")), Some(&atom));
            assert_eq!(protected.node_count(), 3 * depth + 3);
            assert!(substitute(&protected, &restore).unwrap() == input);
        }
    }
}
