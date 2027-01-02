//! Radical reduction and domain-aware normalization of powers.

mod higher;
mod norm;
pub(super) mod power_normalization;
mod presentation;
mod quadratic;

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use symrs_core::DomainCondition;

use crate::math::{
    PredicateDecision, RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
    REAL_NONNEGATIVE_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE,
    REAL_RATIONAL_POWER_DOMAIN_PREDICATE, real_power,
};
use crate::transform::{TransformLimits, rational_cancellation_with_limits};
use crate::{Assumptions, Expr, ExprView, Predicate, RationalFunction};

use super::{protect_nonrational_atoms, rewrite_bottom_up};
use power_normalization::normalize_powers;
use presentation::is_negative;

/// Inverts sums and products of real radicals in their exact root quotient.
/// Keeps the original domain, refusing zero norms and parameter-dependent
/// conjugate poles that cannot be excluded.
#[must_use]
pub fn radsimp(expr: &Expr) -> Expr {
    let result = rewrite_bottom_up(expr, norm::rationalize);
    if result == *expr {
        return result;
    }
    // Rebuilding products reattaches guards on intermediate norms. Keep only
    // source domain guards that are not already unconditionally provable
    // (such as `nonzero(sqrt(2) + sqrt(3))`).
    discharge_constant_conditions(
        result
            .without_conditions()
            .with_conditions(expr.domain_conditions().iter().cloned()),
    )
}

/// Drops domain guards whose operands contain no free symbols and are
/// certified true by exact sign or `RealBall` interval reasoning.
pub fn discharge_constant_conditions(expr: Expr) -> Expr {
    let conditions = expr.domain_conditions();
    if conditions.is_empty() {
        return expr;
    }
    let facts = Assumptions::new();
    let retained: Vec<_> = conditions
        .iter()
        .filter(|condition| !condition_unconditionally_holds(condition, &facts))
        .cloned()
        .collect();
    if retained.len() == conditions.len() {
        expr
    } else {
        expr.without_conditions().with_conditions(retained)
    }
}

fn constant_ball(bare: &Expr) -> Option<symrs_algebra::ball::RealBall> {
    if bare.free_symbols_iter().next().is_some() {
        return None;
    }
    presentation::enclosure(bare, 128)
}

pub(crate) fn condition_unconditionally_holds(
    condition: &DomainCondition,
    facts: &Assumptions,
) -> bool {
    match condition {
        DomainCondition::NonZero(operand) => {
            let bare = operand.without_conditions();
            if bare.free_symbols_iter().next().is_some() {
                return false;
            }
            facts.decide(&Predicate::not_equal(bare.clone(), Expr::integer(0)))
                == PredicateDecision::True
                || constant_ball(&bare).is_some_and(|ball| !ball.contains_zero())
        }
        DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
            ("real.positive" | REAL_POSITIVE_DOMAIN_PREDICATE, [operand]) => {
                let bare = operand.without_conditions();
                if bare.free_symbols_iter().next().is_some() {
                    return false;
                }
                facts.decide(&Predicate::positive(bare.clone())) == PredicateDecision::True
                    || constant_ball(&bare).is_some_and(|ball| ball.is_strictly_positive())
            }
            (
                REAL_NONNEGATIVE_DOMAIN_PREDICATE | RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
                [operand],
            ) => {
                let bare = operand.without_conditions();
                if bare.free_symbols_iter().next().is_some() {
                    return false;
                }
                facts.decide(&Predicate::nonnegative(bare.clone())) == PredicateDecision::True
                    || constant_ball(&bare)
                        .is_some_and(|ball| ball.is_strictly_positive() || ball.is_exact_zero())
            }
            (REAL_RATIONAL_POWER_DOMAIN_PREDICATE, [base, exponent]) => {
                let bare = base.without_conditions();
                if bare.free_symbols_iter().next().is_some() {
                    return false;
                }
                if facts.decide(&Predicate::positive(bare.clone())) == PredicateDecision::True
                    || constant_ball(&bare).is_some_and(|ball| ball.is_strictly_positive())
                {
                    return true;
                }
                let Some(power) = exponent.as_rational() else {
                    return false;
                };
                if power.denom().is_odd() {
                    if power.is_positive() {
                        return constant_ball(&bare).is_some();
                    }
                    return power.is_negative()
                        && constant_ball(&bare).is_some_and(|ball| !ball.contains_zero());
                }
                power.is_positive()
                    && (facts.decide(&Predicate::nonnegative(bare.clone()))
                        == PredicateDecision::True
                        || constant_ball(&bare).is_some_and(|ball| {
                            ball.is_strictly_positive() || ball.is_exact_zero()
                        }))
            }
            _ => false,
        },
    }
}

/// Lowers real radical depth when an exact power identity and an
/// independent real interval enclosure certify the replacement.
#[must_use]
pub fn sqrtdenest(expr: &Expr) -> Expr {
    let result = rewrite_bottom_up(expr, |node| {
        let candidate = denest_node(node)
            .or_else(|| quadratic::denest(node))
            .or_else(|| higher::denest(node))?;
        presentation::accept(node, candidate)
    });
    if result == *expr {
        result
    } else {
        discharge_constant_conditions(result)
    }
}
/// Collapses nested exact powers and combines sums sharing a fractional-power base.
///
/// Integer outer powers `(B^p)^k -> B^(p*k)` preserve all real domain conditions on `B`.
/// Nested rational powers `(B^p)^q -> B^(p*q)` collapse only when `assumptions` establishes
/// nonnegativity/positivity of `B`. Additive terms whose exponents on the same base differ
/// by integers factor out the lowest fractional exponent and simplify the remaining sum.
#[must_use]
pub fn combine_fractional_powers(expr: &Expr, assumptions: Option<&Assumptions>) -> Expr {
    if !has_power_rewrite_candidate(expr) {
        return expr.clone();
    }
    let empty = Assumptions::new();
    let facts = assumptions.unwrap_or(&empty);
    let normalized = normalize_powers(expr, facts, false);
    let factored_frac = rewrite_bottom_up(&normalized, factor_fractional_power_sum);
    let factored = rewrite_bottom_up(&factored_frac, factor_symbolic_power_sum);
    if factored == normalized {
        normalized
    } else {
        normalize_powers(&factored, facts, false)
    }
}

fn has_power_rewrite_candidate(expr: &Expr) -> bool {
    // `subexprs` visits each stored node once, including powers under opaque heads.
    expr.subexprs().any(|node| match node.view() {
        ExprView::RationalPow { .. } => true,
        ExprView::Function { function, .. } => matches!(
            function.name(),
            "real_power" | "principal_power" | "Power" | "pow" | "sqrt" | "Sqrt" | "root" | "Root"
        ),
        // Even integral powers can collapse nested powers or pull a scalar out
        // of a reciprocal product (including the even-power negative-base case).
        ExprView::Pow { base, .. } => match base.view() {
            ExprView::Pow { .. } => true,
            ExprView::Mul(factors) => factors.iter().any(|f| f.as_rational().is_some()),
            _ => false,
        },
        _ => false,
    })
}

fn denest_node(expr: &Expr) -> Option<Expr> {
    let (outer, radicand) = square_root(expr)?;
    let ExprView::Add([first, second]) = radicand.view() else {
        return None;
    };
    let (a, term) = if let Some(a) = first.as_rational() {
        (a, second)
    } else {
        (second.as_rational()?, first)
    };
    let (b, c) = scaled_root(term)?;

    if let Some(root) = SquareRoot::RationalPower.build(c.clone()).as_rational() {
        let value = a + b * root;
        return (!value.is_negative()).then(|| outer.build(value));
    }

    let discriminant = a * a - &b * &b * c;
    if a.is_negative() || discriminant.is_negative() {
        return None;
    }
    let delta = SquareRoot::RationalPower.build(discriminant);
    let delta = delta.as_rational()?;
    // 0 <= delta <= a, so u >= v >= 0. The sign of b fixes the cross term
    // of (sqrt(u) +/- sqrt(v))^2, and even the difference is nonnegative.
    let upper = outer.build((a + delta) * half());
    let lower = outer.build((a - delta) * half());
    let signed_lower = if b.is_negative() {
        scale(&lower, -BigRational::one())
    } else {
        lower
    };
    Some(Expr::add([upper, signed_lower]))
}

fn scaled_root(term: &Expr) -> Option<(BigRational, &BigRational)> {
    let (coefficient, root) = match term.view() {
        ExprView::Mul([coefficient, root]) => (coefficient.as_rational()?.clone(), root),
        _ => (BigRational::one(), term),
    };
    let (_, radicand) = square_root(root)?;
    let c = radicand.as_rational()?;
    (!c.is_negative()).then_some((coefficient, c))
}

#[derive(Clone, Copy)]
pub(super) enum SquareRoot<'a> {
    Function(&'a str),
    RationalPower,
}

impl SquareRoot<'_> {
    fn build(self, value: BigRational) -> Expr {
        let radicand = Expr::from_normalized_rational(value);
        let root = Expr::pow_rational(radicand.clone(), half())
            .expect("the exact radicand was proved nonnegative");
        match self {
            Self::Function(name) if root.as_rational().is_none() => Expr::apply(name, [radicand]),
            _ => root,
        }
    }
}

pub(super) fn square_root(expr: &Expr) -> Option<(SquareRoot<'_>, &Expr)> {
    match expr.view() {
        ExprView::Function {
            function,
            args: [radicand],
        } if matches!(function.name(), "sqrt" | "Sqrt") => {
            Some((SquareRoot::Function(function.name()), radicand))
        }
        ExprView::RationalPow { base, exponent } if exponent == &half() => {
            Some((SquareRoot::RationalPower, base))
        }
        _ => None,
    }
}

fn scale(value: &Expr, coefficient: BigRational) -> Expr {
    Expr::mul([Expr::from_normalized_rational(coefficient), value.clone()])
}

fn half() -> BigRational {
    BigRational::new(1.into(), 2.into())
}

fn build_rational_or_int_power(base: Expr, exponent: BigRational) -> Option<Expr> {
    if exponent.denom().is_one() {
        Expr::pow(base, exponent.numer().clone()).ok()
    } else {
        Expr::pow_rational(base, exponent).ok()
    }
}

fn rational_floor(value: &BigRational) -> BigInt {
    let (numer, denom) = (value.numer(), value.denom());
    let quotient = numer / denom;
    let remainder = numer % denom;
    if remainder.is_negative() {
        quotient - 1
    } else {
        quotient
    }
}

fn fractional_part(value: &BigRational) -> BigRational {
    value - BigRational::from_integer(rational_floor(value))
}

struct TermFactors {
    base_exponents: BTreeMap<Expr, (Expr, BigRational)>,
    scalar: BigRational,
}

fn decompose_term_factors(term: &Expr) -> TermFactors {
    let mut base_exponents = BTreeMap::<Expr, (Expr, BigRational)>::new();
    let mut scalar = BigRational::one();
    let mut stack = vec![term.clone()];
    while let Some(item) = stack.pop() {
        match item.view() {
            ExprView::Rational(value) => scalar *= value,
            ExprView::Mul(factors) => stack.extend(factors.iter().cloned()),
            ExprView::Pow { base, exponent } => {
                insert_factor(
                    &mut base_exponents,
                    base,
                    BigRational::from_integer(exponent.clone()),
                );
            }
            ExprView::RationalPow { base, exponent } => {
                insert_factor(&mut base_exponents, base, exponent.clone());
            }
            _ => {
                if let Some((_, radicand)) = square_root(&item) {
                    insert_factor(&mut base_exponents, radicand, half());
                } else {
                    insert_factor(&mut base_exponents, &item, BigRational::one());
                }
            }
        }
    }
    TermFactors {
        base_exponents,
        scalar,
    }
}

fn insert_factor(
    map: &mut BTreeMap<Expr, (Expr, BigRational)>,
    base: &Expr,
    exponent: BigRational,
) {
    let key = base.without_conditions();
    match map.entry(key) {
        std::collections::btree_map::Entry::Vacant(slot) => {
            slot.insert((base.clone(), exponent));
        }
        std::collections::btree_map::Entry::Occupied(mut slot) => {
            slot.get_mut().1 += exponent;
        }
    }
}

fn factor_fractional_power_sum(node: &Expr) -> Option<Expr> {
    let ExprView::Add(terms) = node.view() else {
        return None;
    };
    if terms.len() < 2 || node.node_count() > 1024 {
        return None;
    }
    let mut current = node.clone();
    let mut changed = false;
    for _ in 0..4 {
        let Some(next) = factor_one_fractional_base(&current) else {
            break;
        };
        current = next;
        changed = true;
    }
    changed.then_some(current)
}

fn factor_one_fractional_base(node: &Expr) -> Option<Expr> {
    let ExprView::Add(terms) = node.view() else {
        return None;
    };
    if terms.len() < 2 {
        return None;
    }
    let decomposed: Vec<TermFactors> = terms.iter().map(decompose_term_factors).collect();
    let mut counts = BTreeMap::<(Expr, BigRational), usize>::new();
    for item in &decomposed {
        for (base_key, (_, exp)) in &item.base_exponents {
            if !exp.denom().is_one() {
                *counts
                    .entry((base_key.clone(), fractional_part(exp)))
                    .or_insert(0) += 1;
            }
        }
    }
    let ((target_key, target_frac), best_count) = counts
        .into_iter()
        .max_by(|(k1, c1), (k2, c2)| c1.cmp(c2).then_with(|| k2.cmp(k1)))?;
    if best_count < 2 {
        return None;
    }
    let mut matching_indices = Vec::new();
    let mut rest_terms = Vec::new();
    let mut min_exponent: Option<BigRational> = None;
    let mut original_base: Option<Expr> = None;
    for (index, item) in decomposed.iter().enumerate() {
        if let Some((base, exp)) = item.base_exponents.get(&target_key)
            && !exp.denom().is_one()
            && fractional_part(exp) == target_frac
        {
            matching_indices.push(index);
            if min_exponent.as_ref().is_none_or(|best| exp < best) {
                min_exponent = Some(exp.clone());
            }
            if original_base.is_none() {
                original_base = Some(base.clone());
            }
        } else {
            rest_terms.push(terms[index].clone());
        }
    }
    let min_exp = min_exponent?;
    let target_base = original_base?;
    let mut inner_terms = Vec::with_capacity(matching_indices.len());
    for index in matching_indices {
        let item = &decomposed[index];
        let mut factors = Vec::new();
        if !item.scalar.is_one() {
            factors.push(Expr::from_normalized_rational(item.scalar.clone()));
        }
        for (base_key, (base, exp)) in &item.base_exponents {
            let adjusted = if base_key == &target_key {
                exp - &min_exp
            } else {
                exp.clone()
            };
            if adjusted.is_zero() {
                continue;
            }
            factors.push(build_rational_or_int_power(base.clone(), adjusted)?);
        }
        inner_terms.push(Expr::mul(factors));
    }
    let inner_sum = simplify_inner_sum(&Expr::add(inner_terms));
    let factored = if inner_sum.is_zero() {
        Expr::integer(0)
    } else {
        let common_power = build_rational_or_int_power(target_base, min_exp)?;
        Expr::mul([inner_sum, common_power])
    };
    let candidate = if rest_terms.is_empty() {
        factored
    } else {
        rest_terms.push(factored);
        Expr::add(rest_terms)
    }
    .with_conditions(node.domain_conditions().iter().cloned());
    let old_add_terms = terms.len();
    let new_add_terms = match candidate.view() {
        ExprView::Add(new_terms) => new_terms.len(),
        _ => 1,
    };
    (candidate != *node
        && (candidate.node_count() < node.node_count() || new_add_terms < old_add_terms))
        .then_some(candidate)
}

fn simplify_inner_sum(expr: &Expr) -> Expr {
    let expanded = expand_small_products(expr);
    let best = if expanded.node_count() <= expr.node_count() {
        expanded
    } else {
        expr.clone()
    };
    if let Ok(cancelled) = rational_cancellation_with_limits(&best, TransformLimits::default())
        && cancelled.target().node_count() < best.node_count()
    {
        return cancelled.target().clone();
    }
    best
}

fn expand_small_products(expr: &Expr) -> Expr {
    if expr.node_count() > 256 {
        return expr.clone();
    }
    match expr.view() {
        ExprView::Add(terms) => Expr::add(terms.iter().map(expand_small_products))
            .with_conditions(expr.domain_conditions().iter().cloned()),
        ExprView::Mul(factors) => {
            let mut expanded_terms = vec![Expr::integer(1)];
            for factor in factors {
                let factor = expand_small_products(factor);
                let pieces: Vec<Expr> = match factor.view() {
                    ExprView::Add(terms) => terms.to_vec(),
                    _ => vec![factor],
                };
                if expanded_terms.len().saturating_mul(pieces.len()) > 64 {
                    return expr.clone();
                }
                let mut next = Vec::with_capacity(expanded_terms.len() * pieces.len());
                for left in &expanded_terms {
                    for right in &pieces {
                        next.push(Expr::mul([left.clone(), right.clone()]));
                    }
                }
                expanded_terms = next;
            }
            Expr::add(expanded_terms).with_conditions(expr.domain_conditions().iter().cloned())
        }
        _ => expr.clone(),
    }
}

const MAX_SYMBOLIC_EXPONENT_SHIFT: i64 = 16;

struct SymbolicTermFactors {
    real_powers: BTreeMap<Expr, (Expr, Expr)>,
    other_factors: Vec<Expr>,
}

fn decompose_symbolic_term_factors(term: &Expr) -> SymbolicTermFactors {
    let mut real_powers = BTreeMap::<Expr, (Expr, Expr)>::new();
    let mut other_factors = Vec::new();
    let mut stack = vec![term.clone()];
    while let Some(item) = stack.pop() {
        match item.view() {
            ExprView::Mul(factors) => stack.extend(factors.iter().cloned()),
            ExprView::Function {
                function,
                args: [base, exponent],
            } if function.name() == "real_power" && exponent.as_rational().is_none() => {
                let key = base.without_conditions();
                match real_powers.entry(key) {
                    std::collections::btree_map::Entry::Vacant(slot) => {
                        slot.insert((base.clone(), exponent.without_conditions()));
                    }
                    std::collections::btree_map::Entry::Occupied(mut slot) => {
                        let combined =
                            Expr::add([slot.get().1.clone(), exponent.without_conditions()]);
                        slot.get_mut().1 = crate::expand(&combined).unwrap_or(combined);
                    }
                }
            }
            _ => other_factors.push(item),
        }
    }
    SymbolicTermFactors {
        real_powers,
        other_factors,
    }
}

fn exact_integer_difference(left: &Expr, right: &Expr) -> Option<i64> {
    if left == right {
        return Some(0);
    }
    if left.node_count() > 128 || right.node_count() > 128 {
        return None;
    }
    let diff = Expr::add([left.clone(), Expr::mul([Expr::integer(-1), right.clone()])]);
    let (protected, _) = protect_nonrational_atoms(&diff);
    let rational = RationalFunction::from_expr_algebraic(&protected).ok()?;
    let value = rational.as_rational()?;
    if !value.is_integer() {
        return None;
    }
    let shift = value.numer().try_into().ok()?;
    (-MAX_SYMBOLIC_EXPONENT_SHIFT..=MAX_SYMBOLIC_EXPONENT_SHIFT)
        .contains(&shift)
        .then_some(shift)
}

fn factor_symbolic_power_sum(node: &Expr) -> Option<Expr> {
    let ExprView::Add(terms) = node.view() else {
        return None;
    };
    if terms.len() < 2 || node.node_count() > 1024 {
        return None;
    }
    let mut current = node.clone();
    let mut changed = false;
    for _ in 0..4 {
        let Some(next) = factor_one_symbolic_base(&current) else {
            break;
        };
        current = next;
        changed = true;
    }
    changed.then_some(current)
}

struct SymbolicBaseGroup {
    base_key: Expr,
    target_base: Expr,
    offsets: Vec<(usize, i64)>,
    min_exp: Expr,
}

fn factor_one_symbolic_base(node: &Expr) -> Option<Expr> {
    let ExprView::Add(terms) = node.view() else {
        return None;
    };
    if terms.len() < 2 {
        return None;
    }
    let decomposed: Vec<SymbolicTermFactors> =
        terms.iter().map(decompose_symbolic_term_factors).collect();
    let mut by_base = BTreeMap::<Expr, Vec<(usize, Expr, Expr)>>::new();
    for (index, item) in decomposed.iter().enumerate() {
        for (base_key, (base, exp)) in &item.real_powers {
            by_base
                .entry(base_key.clone())
                .or_default()
                .push((index, base.clone(), exp.clone()));
        }
    }
    let mut best_group: Option<SymbolicBaseGroup> = None;
    for (base_key, entries) in by_base {
        if entries.len() < 2 {
            continue;
        }
        let mut visited = vec![false; entries.len()];
        for start in 0..entries.len() {
            if visited[start] {
                continue;
            }
            visited[start] = true;
            let anchor_exp = &entries[start].2;
            let mut class = vec![(entries[start].0, 0i64, entries[start].2.clone())];
            for next in (start + 1)..entries.len() {
                if visited[next] {
                    continue;
                }
                if let Some(shift) = exact_integer_difference(&entries[next].2, anchor_exp) {
                    visited[next] = true;
                    class.push((entries[next].0, shift, entries[next].2.clone()));
                }
            }
            if class.len() < 2 {
                continue;
            }
            let min_pos = class
                .iter()
                .enumerate()
                .min_by_key(|(_, (_, shift, _))| *shift)?
                .0;
            let min_shift = class[min_pos].1;
            let min_exp = class[min_pos].2.clone();
            let offsets: Vec<(usize, i64)> = class
                .into_iter()
                .map(|(idx, shift, _)| (idx, shift - min_shift))
                .collect();
            let has_shift = offsets.iter().any(|(_, offset)| *offset > 0);
            let better = match &best_group {
                None => true,
                Some(current) => {
                    let current_has_shift = current.offsets.iter().any(|(_, offset)| *offset > 0);
                    (has_shift, offsets.len()) > (current_has_shift, current.offsets.len())
                }
            };
            if better {
                best_group = Some(SymbolicBaseGroup {
                    base_key: base_key.clone(),
                    target_base: entries[start].1.clone(),
                    offsets,
                    min_exp,
                });
            }
        }
    }
    let SymbolicBaseGroup {
        base_key: target_key,
        target_base,
        offsets: matching,
        min_exp,
    } = best_group?;
    let match_map: BTreeMap<usize, i64> = matching.into_iter().collect();
    let mut rest_terms = Vec::new();
    let mut inner_terms = Vec::with_capacity(match_map.len());
    for (index, item) in decomposed.iter().enumerate() {
        let Some(&offset) = match_map.get(&index) else {
            rest_terms.push(terms[index].clone());
            continue;
        };
        let mut factors = item.other_factors.clone();
        for (base_key, (base, exp)) in &item.real_powers {
            if base_key == &target_key {
                if offset > 0 {
                    factors.push(Expr::pow(base.clone(), BigInt::from(offset)).ok()?);
                }
            } else {
                factors.push(real_power(base.clone(), exp.clone()));
            }
        }
        inner_terms.push(Expr::mul(factors));
    }
    let inner_sum = simplify_inner_sum(&Expr::add(inner_terms));
    let inner_sum = factor_symbolic_power_sum(&inner_sum).unwrap_or(inner_sum);
    let factored = if inner_sum.is_zero() {
        Expr::integer(0)
    } else {
        Expr::mul([inner_sum, real_power(target_base, min_exp)])
    };
    let candidate = if rest_terms.is_empty() {
        factored
    } else {
        rest_terms.push(factored);
        Expr::add(rest_terms)
    }
    .with_conditions(node.domain_conditions().iter().cloned());
    let old_add_terms = terms.len();
    let new_add_terms = match candidate.view() {
        ExprView::Add(new_terms) => new_terms.len(),
        _ => 1,
    };
    (candidate != *node
        && (candidate.node_count() < node.node_count() || new_add_terms < old_add_terms))
        .then_some(candidate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DomainCondition;

    fn sqrt(value: i32) -> Expr {
        Expr::apply("sqrt", [Expr::integer(value)])
    }

    fn reciprocal(value: Expr) -> Expr {
        Expr::pow(value, -1).expect("the test denominator is not literal zero")
    }

    #[test]
    fn polynomial_quotients_share_the_input_dag_but_integral_nesting_still_collapses() {
        let x = Expr::symbol("x");
        let cube = Expr::pow(x.clone(), 3).unwrap();
        let denominator = Expr::add([cube.clone(), Expr::integer(1)]);
        let source = Expr::mul([cube.clone(), reciprocal(denominator)]);
        assert!(combine_fractional_powers(&source, None).shares_value_node(&source));
        let sixth = Expr::pow(x.clone(), 6).unwrap();
        for inner in [cube.clone(), -cube] {
            let nested = Expr::pow(inner, 2).unwrap();
            assert_eq!(combine_fractional_powers(&nested, None), sixth);
        }
        let inverse = reciprocal(Expr::mul([Expr::integer(2), x.clone()]));
        let normalized = combine_fractional_powers(&inverse, None);
        assert_eq!(
            normalized.without_conditions(),
            Expr::mul([Expr::rational(1, 2).unwrap(), reciprocal(x)]).without_conditions()
        );
        for guard in inverse.domain_conditions() {
            assert!(normalized.domain_conditions().contains(guard));
        }
    }

    #[test]
    fn power_scan_keeps_named_roots_symbolic_shifts_and_legacy_heads() {
        let [x, a] = ["x", "a"].map(Expr::symbol);
        for head in ["sqrt", "Sqrt"] {
            let nested = Expr::pow(Expr::apply(head, [x.clone()]), 2).unwrap();
            assert_eq!(combine_fractional_powers(&nested, None), x);
        }
        for head in ["pow", "Power", "principal_power"] {
            let power = Expr::apply(head, [x.clone(), Expr::integer(2)]);
            assert_eq!(
                combine_fractional_powers(&power, None),
                Expr::pow(x.clone(), 2).unwrap()
            );
        }
        let low = real_power(x.clone(), a.clone());
        let high = real_power(x.clone(), Expr::add([a, Expr::integer(1)]));
        let sum = Expr::add([low.clone(), high]);
        let combined = combine_fractional_powers(&sum, None);
        let expected = Expr::mul([low, Expr::add([x, Expr::integer(1)])]);
        assert_eq!(combined.without_conditions(), expected.without_conditions());
        for guard in sum.domain_conditions() {
            assert!(combined.domain_conditions().contains(guard));
        }
    }

    #[test]
    fn rationalizes_scaled_roots_and_exact_inverse_half_powers() {
        let root = sqrt(3);
        let source = reciprocal(Expr::mul([Expr::integer(-2), root.clone()]));
        let result = radsimp(&source);
        assert_eq!(result, Expr::mul([Expr::rational(-1, 6).unwrap(), root]));
        assert_eq!(radsimp(&result), result);

        let three = Expr::integer(3);
        let source = Expr::pow_rational(three.clone(), -half()).unwrap();
        let expected = Expr::mul([
            Expr::rational(1, 3).unwrap(),
            Expr::pow_rational(three, half()).unwrap(),
        ]);
        assert_eq!(radsimp(&source), expected);
    }

    #[test]
    fn rationalizes_binomial_conjugates_and_discharges_provable_guards() {
        let root = sqrt(2);
        let denominator = Expr::add([Expr::integer(1), root.clone()]);
        let source = Expr::pow(denominator, -2).unwrap();
        let expected = Expr::pow(Expr::add([Expr::integer(-1), root.clone()]), 2).unwrap();
        assert_eq!(radsimp(&source), expected);

        let other_root = Expr::pow_rational(Expr::integer(3), half()).unwrap();
        let denominator = Expr::add([root.clone(), other_root.clone()]);
        let source = reciprocal(denominator);
        let expected = Expr::add([
            Expr::mul([Expr::integer(-1), root.clone()]),
            other_root.clone(),
        ]);
        assert_eq!(radsimp(&source), expected);

        // Genuine symbolic guards are still preserved while provable constant guards drop.
        let x = Expr::symbol("x");
        let guarded = source.with_domain_condition(DomainCondition::NonZero(x.clone()));
        assert_eq!(
            radsimp(&guarded),
            expected.with_domain_condition(DomainCondition::NonZero(x))
        );
    }

    #[test]
    fn leaves_zero_norm_and_unproved_denominators_unchanged() {
        for denominator in [
            Expr::add([Expr::integer(2), sqrt(4)]),
            Expr::add([Expr::symbol("x"), sqrt(2)]),
            sqrt(0),
            sqrt(-2),
            Expr::apply("sqrt", [Expr::symbol("x")]),
        ] {
            let source = reciprocal(denominator);
            assert_eq!(radsimp(&source), source);
        }
    }

    #[test]
    fn denests_principal_roots_for_both_cross_term_signs() {
        let positive = Expr::apply(
            "sqrt",
            [Expr::add([
                Expr::integer(5),
                Expr::mul([Expr::integer(2), sqrt(6)]),
            ])],
        );
        assert_eq!(sqrtdenest(&positive), Expr::add([sqrt(2), sqrt(3)]));

        let negative = Expr::apply(
            "Sqrt",
            [Expr::add([
                Expr::integer(7),
                Expr::mul([Expr::integer(-4), sqrt(3)]),
            ])],
        );
        assert_eq!(
            sqrtdenest(&negative),
            Expr::add([
                Expr::integer(2),
                Expr::mul([Expr::integer(-1), Expr::apply("Sqrt", [Expr::integer(3)])]),
            ])
        );
    }

    #[test]
    fn denests_exact_rational_powers_inside_other_heads_with_original_guards() {
        let root = Expr::pow_rational(Expr::integer(6), half()).unwrap();
        let source = Expr::apply(
            "f",
            [Expr::pow_rational(
                Expr::add([
                    Expr::rational(5, 4).unwrap(),
                    Expr::mul([Expr::rational(1, 2).unwrap(), root]),
                ]),
                half(),
            )
            .unwrap()],
        );
        let expected = Expr::apply(
            "f",
            [Expr::add([
                Expr::pow_rational(Expr::rational(3, 4).unwrap(), half()).unwrap(),
                Expr::pow_rational(Expr::rational(1, 2).unwrap(), half()).unwrap(),
            ])],
        );
        assert_eq!(sqrtdenest(&source), expected);
    }

    #[test]
    fn collapses_an_exact_inner_square_even_without_a_square_discriminant() {
        let source = Expr::apply("sqrt", [Expr::add([Expr::integer(3), sqrt(4)])]);
        assert_eq!(sqrtdenest(&source), sqrt(5));
        let source = Expr::apply("sqrt", [Expr::add([Expr::integer(-1), sqrt(1)])]);
        assert_eq!(sqrtdenest(&source), Expr::integer(0));
    }

    #[test]
    fn leaves_denesting_unchanged_when_the_real_branch_or_exactness_fails() {
        for radicand in [
            Expr::add([Expr::integer(-7), Expr::mul([Expr::integer(4), sqrt(3)])]),
            Expr::add([Expr::integer(3), Expr::mul([Expr::integer(2), sqrt(-4)])]),
            Expr::add([Expr::integer(1), sqrt(2)]),
            Expr::add([Expr::integer(2), sqrt(2)]),
            Expr::add([Expr::symbol("x"), sqrt(2)]),
        ] {
            let source = Expr::apply("sqrt", [radicand]);
            assert_eq!(sqrtdenest(&source), source);
        }
    }

    #[test]
    fn combines_nested_powers_and_common_fractional_power_sums() {
        let x = Expr::symbol("x");
        let d = Expr::symbol("D");
        let d2 = Expr::pow(d.clone(), 2).unwrap();
        let inv_d2 = Expr::pow(d2.clone(), -1).unwrap();
        let base = Expr::add([
            Expr::integer(1),
            Expr::mul([
                Expr::integer(-1),
                Expr::pow(x.clone(), 2).unwrap(),
                inv_d2.clone(),
            ]),
        ]);
        let term1 = Expr::mul([
            d2.clone(),
            Expr::pow(x, 2).unwrap(),
            Expr::pow(d2.clone(), -2).unwrap(),
            Expr::pow_rational(base.clone(), BigRational::new((-3).into(), 2.into())).unwrap(),
        ]);
        let term2 = Expr::mul([
            d2,
            inv_d2,
            Expr::pow_rational(base, BigRational::new((-1).into(), 2.into())).unwrap(),
        ]);
        let sum = Expr::add([term1, term2]);
        let combined = combine_fractional_powers(&sum, None);
        assert_eq!(
            combined.without_conditions().to_string(),
            "(1 - D^-2*x^2)^(-3/2)"
        );

        let a = Expr::symbol("a");
        let b = Expr::symbol("b");
        let z = Expr::symbol("z");
        let rad_base = Expr::add([
            Expr::mul([Expr::integer(2), z.clone()]),
            Expr::pow(a.clone(), 2).unwrap(),
            Expr::pow(b.clone(), 2).unwrap(),
        ]);
        let sqrt_b = Expr::pow_rational(rad_base.clone(), half()).unwrap();
        let expr2 = Expr::add([
            Expr::mul([
                Expr::integer(-1),
                Expr::add([z.clone(), Expr::pow(a, 2).unwrap()]),
                Expr::pow(sqrt_b.clone(), -2).unwrap(),
                Expr::pow_rational(rad_base, BigRational::new((-1).into(), 2.into())).unwrap(),
            ]),
            Expr::pow(sqrt_b, -1).unwrap(),
        ]);
        let combined2 = combine_fractional_powers(&expr2, None);
        assert_eq!(
            combined2.without_conditions().to_string(),
            "(z + b^2)*(2*z + a^2 + b^2)^(-3/2)"
        );
    }
}
