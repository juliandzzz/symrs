//! Canonical power algebra on the source's real domain.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_algebra::ntheory::factor_int;

use crate::math::{REAL_POSITIVE_DOMAIN_PREDICATE, REAL_POWER_DOMAIN_PREDICATE, real_power};
use crate::{
    Assumptions, DomainCondition, Expr, ExprView, Predicate, PredicateDecision, RationalFunction,
    substitute,
};

use super::complex_simplification::complex_im;
use super::{factor_monomial_content, protect_nonrational_atoms, rewrite_bottom_up};

pub(super) fn normalize_powers(expression: &Expr, assumptions: &Assumptions, force: bool) -> Expr {
    let domain = PowerDomain {
        assumptions,
        conditions: expression.domain_conditions(),
        force,
    };
    rewrite_bottom_up(expression, |node| domain.normalize_node(node))
}

pub(super) fn merge_equal_exponents(
    expression: &Expr,
    assumptions: &Assumptions,
    force: bool,
) -> Expr {
    let domain = PowerDomain {
        assumptions,
        conditions: expression.domain_conditions(),
        force,
    };
    rewrite_bottom_up(expression, |node| domain.merge_equal_exponents(node))
}

/// Normalizes radicands inside fractional powers into canonical rational
/// fractions and extracts provably positive integral factors.
pub(super) fn normalize_radicands(expression: &Expr, assumptions: &Assumptions) -> Expr {
    let domain = PowerDomain {
        assumptions,
        conditions: expression.domain_conditions(),
        force: false,
    };
    rewrite_bottom_up(expression, |node| domain.normalize_radicand_node(node))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Branch {
    ExactReal,
    PositiveReal,
    Principal,
    Legacy,
}

struct Power<'a> {
    base: &'a Expr,
    exponent: Expr,
    branch: Branch,
}

impl<'a> Power<'a> {
    fn view(node: &'a Expr) -> Option<Self> {
        let (base, exponent, branch) = match node.view() {
            ExprView::Pow { base, exponent } => {
                (base, Expr::integer(exponent.clone()), Branch::ExactReal)
            }
            ExprView::RationalPow { base, exponent } => (
                base,
                Expr::from_normalized_rational(exponent.clone()),
                Branch::ExactReal,
            ),
            ExprView::Function {
                function,
                args: [base, exponent],
            } => {
                let branch = match function.name() {
                    "real_power" => Branch::PositiveReal,
                    "principal_power" => Branch::Principal,
                    "Power" | "pow" => Branch::Legacy,
                    _ => return None,
                };
                (base, exponent.clone(), branch)
            }
            ExprView::Function {
                function,
                args: [base],
            } if matches!(function.name(), "sqrt" | "Sqrt") => {
                (base, Expr::rational(1, 2).unwrap(), Branch::Principal)
            }
            _ => return None,
        };
        Some(Self {
            base,
            exponent,
            branch,
        })
    }

    fn positive_exponent(&self) -> bool {
        self.exponent.as_rational().is_some_and(Signed::is_positive)
    }
}

struct PowerDomain<'a> {
    assumptions: &'a Assumptions,
    conditions: &'a [DomainCondition],
    force: bool,
}

impl PowerDomain<'_> {
    fn normalize_node(&self, node: &Expr) -> Option<Expr> {
        if let ExprView::Mul(factors) = node.view() {
            return self.merge_same_base(factors);
        }
        if let ExprView::Pow { base, exponent } = node.view()
            && exponent.is_negative()
            && let ExprView::Mul(factors) = base.view()
        {
            let mut constant = BigRational::one();
            let mut symbolic = Vec::with_capacity(factors.len());
            for factor in factors {
                if let Some(value) = factor.as_rational() {
                    constant *= value;
                } else {
                    symbolic.push(factor.clone());
                }
            }
            if constant != BigRational::one()
                && !constant.is_zero()
                && !symbolic.is_empty()
                && let Ok(const_pow) =
                    Expr::pow(Expr::from_normalized_rational(constant), exponent.clone())
                && let Ok(sym_pow) = Expr::pow(Expr::mul(symbolic), exponent.clone())
            {
                let product = Expr::mul([const_pow, sym_pow]);
                let normalized = rewrite_bottom_up(&product, |inner| self.normalize_node(inner));
                return Some(normalized);
            }
        }
        let power = Power::view(node)?;
        if let Some(result) = self.collapse_nested(&power) {
            return Some(result);
        }
        let base = power.base;
        if let Some(exponent) = power.exponent.as_rational() {
            if matches!(power.branch, Branch::Legacy | Branch::Principal) && exponent.is_integer() {
                return Expr::pow(base.clone(), exponent.to_integer()).ok();
            }
            if !matches!(power.branch, Branch::ExactReal | Branch::PositiveReal)
                && !self.proves_sign(base, false)
            {
                return None;
            }
            if let Some(result) = self.extract_integral_powers(base, exponent) {
                return Some(result);
            }
            return (power.branch != Branch::ExactReal)
                .then(|| build_real_power(base.clone(), power.exponent))
                .flatten();
        }
        (matches!(power.branch, Branch::Principal | Branch::Legacy)
            && self.proves_sign(base, false)
            && self.proves_real(&power.exponent))
        .then(|| real_power(base.clone(), power.exponent))
    }

    fn collapse_nested(&self, outer: &Power<'_>) -> Option<Expr> {
        let integer = outer.exponent.as_rational().filter(|exp| exp.is_integer());
        let inner = match outer.base.view() {
            ExprView::Mul([coefficient, inner])
                if integer.is_some_and(|exp| (exp.numer() % 2u8).is_zero())
                    && coefficient
                        .as_rational()
                        .is_some_and(|c| *c == -BigRational::one()) =>
            {
                Power::view(inner)?
            }
            _ => Power::view(outer.base)?,
        };
        let combined = Expr::mul([outer.exponent.clone(), inner.exponent.clone()]);
        let integer_outer = integer.is_some() && outer.branch != Branch::PositiveReal;
        let preserves_inner_branch =
            integer_outer && matches!(inner.branch, Branch::ExactReal | Branch::PositiveReal);
        if preserves_inner_branch {
            return build_real_power(inner.base.clone(), combined);
        }
        if integer_outer
            && inner.branch == Branch::Principal
            && !self.proves_sign(inner.base, false)
        {
            if combined.as_rational().is_some_and(BigRational::is_integer) {
                return build_real_power(inner.base.clone(), combined);
            }
            return Some(Expr::apply(
                "principal_power",
                [inner.base.clone(), combined],
            ));
        }
        let zero_allowed = inner.positive_exponent() && outer.positive_exponent();
        let guard = self.require_sign(inner.base, zero_allowed)?;
        if combined.as_rational().is_none()
            && (inner.branch == Branch::Principal && !self.proves_real(&inner.exponent)
                || outer.branch == Branch::Principal && !self.proves_real(&outer.exponent))
        {
            return None;
        }
        Some(build_real_power(inner.base.clone(), combined)?.with_conditions(guard))
    }

    fn normalize_radicand_node(&self, node: &Expr) -> Option<Expr> {
        let power = Power::view(node)?;
        let exponent = power.exponent.as_rational()?;
        if exponent.is_integer() || power.base.node_count() > 256 {
            return None;
        }
        let combined = canonical_radicand_product(power.base)?;
        let rebuilt = if power.branch == Branch::Principal && !self.proves_sign(power.base, false) {
            if *exponent == BigRational::new(1.into(), 2.into()) {
                Expr::apply("sqrt", [combined])
            } else {
                Expr::apply("principal_power", [combined, power.exponent.clone()])
            }
        } else {
            Expr::pow_rational(combined, exponent.clone()).ok()?
        };
        let mut current = rebuilt;
        for _ in 0..2 {
            let next = rewrite_bottom_up(&current, |inner| self.normalize_node(inner));
            if next == current {
                break;
            }
            current = next;
        }
        (current != *node).then_some(current)
    }

    fn extract_integral_powers(&self, base: &Expr, exponent: &BigRational) -> Option<Expr> {
        if exponent.is_integer() {
            return None;
        }
        let factors = match base.view() {
            ExprView::Mul(factors) => factors,
            ExprView::Pow { .. } | ExprView::Rational(_) => std::slice::from_ref(base),
            _ => return None,
        };
        let denom = exponent.denom();
        let numer = exponent.numer();
        let mut outside = Vec::new();
        let mut inside = Vec::new();
        for factor in factors {
            if let ExprView::Pow {
                base: factor_base,
                exponent: inner,
            } = factor.view()
                && self.proves_sign(factor_base, false)
            {
                let quotient = inner / denom;
                let remainder = inner % denom;
                if !quotient.is_zero() {
                    let out_exp = &quotient * numer;
                    outside.push(Expr::pow(factor_base.clone(), out_exp).ok()?);
                    if !remainder.is_zero() {
                        inside.push(Expr::pow(factor_base.clone(), remainder).ok()?);
                    }
                    continue;
                }
            }
            if let ExprView::Rational(value) = factor.view()
                && value.is_positive()
                && let Some((out_rat, in_rat)) = extract_rational_root_factors(value, exponent)
            {
                outside.push(Expr::from_normalized_rational(out_rat));
                if !in_rat.is_one() {
                    inside.push(Expr::from_normalized_rational(in_rat));
                }
                continue;
            }
            inside.push(factor.clone());
        }
        if outside.is_empty() {
            return None;
        }
        if !inside.is_empty() {
            let inner = Expr::mul(inside);
            let tail = Expr::pow_rational(inner, exponent.clone()).ok()?;
            let tail = self.normalize_node(&tail).unwrap_or(tail);
            outside.push(tail);
        }
        Some(Expr::mul(outside))
    }

    #[allow(clippy::mutable_key_type)]
    fn merge_same_base(&self, factors: &[Expr]) -> Option<Expr> {
        if !factors.iter().any(|factor| {
            matches!(factor.view(),
            ExprView::Function { function, args: [_, exponent] }
                if matches!(function.name(), "real_power" | "principal_power" | "Power" | "pow")
                    && exponent.as_rational().is_none())
        }) {
            return None;
        }
        let mut groups = BTreeMap::<_, Vec<_>>::new();
        let mut symbolic_bases = Vec::new();
        let mut plain_factors = Vec::new();
        for factor in factors {
            let power = Power::view(factor).filter(|power| {
                matches!(power.branch, Branch::ExactReal | Branch::PositiveReal)
                    || (self.proves_sign(power.base, false) && self.proves_real(&power.exponent))
            });
            match power {
                Some(power) => {
                    let symbolic = power.exponent.as_rational().is_none();
                    let key = power.base.without_conditions();
                    if symbolic && !symbolic_bases.contains(&key) {
                        symbolic_bases.push(key.clone());
                    }
                    groups
                        .entry(key)
                        .or_default()
                        .push((factor, power.exponent, symbolic));
                }
                None => plain_factors.push(factor),
            }
        }
        let mut scalar_factors = Vec::new();
        for factor in plain_factors {
            let key = factor.without_conditions();
            if groups.contains_key(&key) {
                groups
                    .entry(key)
                    .or_default()
                    .push((factor, Expr::integer(1), false));
                continue;
            }
            if let Some((matched_base, ratio)) = symbolic_bases.iter().find_map(|base| {
                rational_constant_ratio(&key, base).map(|ratio| (base.clone(), ratio))
            }) {
                if !ratio.is_one() {
                    scalar_factors.push(Expr::from_normalized_rational(ratio));
                }
                groups
                    .entry(matched_base)
                    .or_default()
                    .push((factor, Expr::integer(1), false));
                continue;
            }
            groups
                .entry(key)
                .or_default()
                .push((factor, Expr::integer(1), false));
        }
        let mut changed = false;
        let mut result = scalar_factors;
        for (base, group) in groups {
            if group.len() > 1 && group.iter().any(|(_, _, symbolic)| *symbolic) {
                let combined = Expr::add(group.into_iter().map(|(_, exponent, _)| exponent));
                result.push(build_real_power(base, combined)?);
                changed = true;
            } else {
                result.extend(group.into_iter().map(|(factor, _, _)| factor.clone()));
            }
        }
        changed.then(|| Expr::mul(result))
    }

    #[allow(clippy::mutable_key_type)]
    fn merge_equal_exponents(&self, node: &Expr) -> Option<Expr> {
        let ExprView::Mul(factors) = node.view() else {
            return None;
        };
        let mut groups = BTreeMap::<_, Vec<_>>::new();
        let mut combined = Vec::new();
        for factor in factors {
            let Some(power) = Power::view(factor) else {
                combined.push(factor.clone());
                continue;
            };
            let integer = power
                .exponent
                .as_rational()
                .is_some_and(BigRational::is_integer);
            let guard = if integer && power.branch == Branch::ExactReal {
                Some(None)
            } else {
                self.require_sign(power.base, power.positive_exponent())
            };
            if let Some(guard) = guard
                && (matches!(power.branch, Branch::ExactReal | Branch::PositiveReal)
                    || self.proves_real(&power.exponent))
            {
                groups
                    .entry(power.exponent)
                    .or_default()
                    .push((power.base, factor, guard));
            } else {
                combined.push(factor.clone());
            }
        }
        for (exponent, group) in groups {
            if group.len() == 1 {
                combined.push(group[0].1.clone());
            } else {
                let base = Expr::mul(group.iter().map(|(base, ..)| (*base).clone()));
                combined.push(
                    build_real_power(base, exponent)?
                        .with_conditions(group.into_iter().filter_map(|(_, _, guard)| guard)),
                );
            }
        }
        (combined.len() < factors.len()).then(|| Expr::mul(combined))
    }

    fn proves_real(&self, value: &Expr) -> bool {
        let value = value.without_conditions();
        value.as_rational().is_some()
            || self.conditions.iter().any(|condition| {
                matches!(condition, DomainCondition::Predicate { name, args }
                    if name.as_ref() == REAL_POWER_DOMAIN_PREDICATE
                        && args.get(1).is_some_and(|exp| exp.without_conditions() == value))
            })
            || complex_im(&value, Some(self.assumptions))
                .as_rational()
                .is_some_and(Zero::is_zero)
    }

    fn has_nonreal_symbol(&self, base: &Expr) -> bool {
        self.conditions.iter().any(|condition| {
            matches!(condition, DomainCondition::Predicate { name, args }
                if name.as_ref() == "symrs.symbol_assumption"
                    && args.len() == 2
                    && args[1].as_rational().is_some_and(Zero::is_zero)
                    && args[0].as_symbol().is_some_and(|sym| base.contains_symbol(sym)))
        })
    }

    fn proves_sign(&self, base: &Expr, zero_allowed: bool) -> bool {
        let base = base.without_conditions();
        if self.has_nonreal_symbol(&base) {
            return false;
        }
        let predicate = if zero_allowed {
            Predicate::nonnegative(base.clone())
        } else {
            Predicate::positive(base.clone())
        };
        self.assumptions.decide(&predicate) == PredicateDecision::True
            || self.conditions.iter().any(|condition| {
                matches!(condition, DomainCondition::Predicate { name, args }
                    if matches!(name.as_ref(), "real.positive" | REAL_POSITIVE_DOMAIN_PREDICATE
                        | REAL_POWER_DOMAIN_PREDICATE)
                        && args.first().is_some_and(|arg| arg.without_conditions() == base))
            })
    }

    fn require_sign(&self, base: &Expr, zero_allowed: bool) -> Option<Option<DomainCondition>> {
        if self.proves_sign(base, zero_allowed) {
            return Some(None);
        }
        let base = base.without_conditions();
        (self.force
            && self.assumptions.decide(&Predicate::positive(base.clone()))
                == PredicateDecision::Unknown)
            .then(|| {
                Some(DomainCondition::predicate(
                    REAL_POSITIVE_DOMAIN_PREDICATE,
                    [base],
                ))
            })
    }
}

fn build_real_power(base: Expr, exponent: Expr) -> Option<Expr> {
    let exponent = crate::expand(&exponent).unwrap_or(exponent);
    let exponent_conditions = exponent.domain_conditions().to_vec();
    let exponent_body = exponent.without_conditions();
    if let Some(value) = exponent_body.as_rational() {
        return Some(
            Expr::pow_rational(base, value.clone())
                .ok()?
                .with_conditions(exponent_conditions),
        );
    }
    Some(real_power(base, exponent_body).with_conditions(exponent_conditions))
}

fn rational_constant_ratio(numerator: &Expr, denominator: &Expr) -> Option<BigRational> {
    if numerator.node_count() > 128 || denominator.node_count() > 128 {
        return None;
    }
    let quotient = Expr::mul([numerator.clone(), Expr::pow(denominator.clone(), -1).ok()?]);
    let (protected, _) = protect_nonrational_atoms(&quotient);
    let rational = RationalFunction::from_expr_algebraic(&protected).ok()?;
    let value = rational.as_rational()?;
    (!value.is_zero()).then_some(value)
}

fn extract_rational_root_factors(
    value: &BigRational,
    exponent: &BigRational,
) -> Option<(BigRational, BigRational)> {
    let q = exponent.denom().to_u32()?;
    let p = exponent.numer().to_i32()?;
    if q < 2 || p.unsigned_abs() > 512 {
        return None;
    }
    let (out_n, in_n) = extract_bigint_qth_power(value.numer(), q);
    let (out_d, in_d) = extract_bigint_qth_power(value.denom(), q);
    if out_n.is_one() && out_d.is_one() {
        return None;
    }
    let extracted = BigRational::new(out_n, out_d);
    let outside = extracted.pow(p);
    Some((outside, BigRational::new(in_n, in_d)))
}

fn extract_bigint_qth_power(value: &BigInt, q: u32) -> (BigInt, BigInt) {
    debug_assert!(value.is_positive());
    if value.is_one() || u64::from(q) >= value.bits() {
        return (BigInt::one(), value.clone());
    }
    let root = value.nth_root(q);
    if root.pow(q) == *value {
        return (root, BigInt::one());
    }
    // shortcut: factor only small non-perfect powers until bounded integer factoring is available.
    if value.bits() > u64::from(u32::BITS) {
        return (BigInt::one(), value.clone());
    }
    let mut outside = BigInt::one();
    let mut inside = BigInt::one();
    for (prime, multiplicity) in factor_int(value.magnitude()) {
        let prime = BigInt::from(prime);
        outside *= prime.pow(multiplicity / q);
        inside *= prime.pow(multiplicity % q);
    }
    (outside, inside)
}

fn canonical_radicand_product(base: &Expr) -> Option<Expr> {
    let (protected, restore) = protect_nonrational_atoms(base);
    let rational = RationalFunction::from_expr_algebraic(&protected).ok()?;
    if rational.numerator().is_zero() {
        return Some(Expr::integer(0));
    }
    let (num_c, num_mon, num_prim) = factor_monomial_content(rational.numerator());
    let (den_c, den_mon, den_prim) = factor_monomial_content(rational.denominator());
    let scalar = num_c / den_c;
    let mut factors = Vec::new();
    if !scalar.is_one() {
        factors.push(Expr::from_normalized_rational(scalar));
    }
    for (sym, exp) in num_mon {
        factors.push(Expr::pow(Expr::symbol(sym.name()), BigInt::from(exp)).ok()?);
    }
    if !num_prim.as_rational().is_some_and(One::is_one) {
        factors.push(num_prim);
    }
    for (sym, exp) in den_mon {
        factors.push(Expr::pow(Expr::symbol(sym.name()), -BigInt::from(exp)).ok()?);
    }
    if !den_prim.as_rational().is_some_and(One::is_one) {
        factors.push(Expr::pow(den_prim, -1).ok()?);
    }
    let product = if factors.is_empty() {
        Expr::integer(1)
    } else {
        Expr::mul(factors)
    };
    let restored = if restore.is_empty() {
        product
    } else {
        substitute(&product, &restore).ok()?
    };
    Some(restored)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::sympy_simplify::powdenest;
    use crate::{differentiate, simplify_full};

    #[test]
    fn named_integer_powers_normalize_without_a_positive_base_assumption() {
        let guard = DomainCondition::NonZero(Expr::symbol("u"));
        for head in ["Power", "pow", "principal_power"] {
            let power = Expr::apply(head, [Expr::integer(-2), Expr::integer(-3)])
                .with_domain_condition(guard.clone());
            let expected = Expr::rational(-1, 8)
                .unwrap()
                .with_domain_condition(guard.clone());
            assert_eq!(
                normalize_powers(&power, &Assumptions::new(), false),
                expected
            );
        }
    }

    #[test]
    fn positive_real_and_principal_heads_share_exact_power_form() {
        let mass = Expr::symbol("M");
        let rho = Expr::symbol("rho");
        let radicand = Expr::mul([Expr::rational(1, 2).unwrap(), rho.clone()]);
        let half = Expr::rational(1, 2).unwrap();
        let base = Expr::mul([radicand.clone(), Expr::pow(mass.clone(), 2).unwrap()]);
        let expected = Expr::mul([
            mass.clone(),
            build_real_power(radicand, half.clone()).unwrap(),
        ]);
        let mut facts = Assumptions::new();
        for parameter in [mass, rho] {
            facts.assume(Predicate::positive(parameter), true).unwrap();
        }
        for head in ["real_power", "principal_power"] {
            let actual = Expr::apply(head, [base.clone(), half.clone()]);
            let difference = Expr::add([actual, -&expected]);
            assert_eq!(
                simplify_full(&difference, Some(&facts)).as_rational(),
                Some(&BigRational::zero())
            );
            assert_eq!(
                powdenest(&difference, &facts, false).as_rational(),
                Some(&BigRational::zero())
            );
        }
        let complex = Expr::apply(
            "principal_power",
            [Expr::integer(-8), Expr::rational(1, 3).unwrap()],
        );
        assert_eq!(normalize_powers(&complex, &facts, false), complex);
    }

    #[test]
    fn same_base_symbolic_exponents_merge_and_retain_source_guards() {
        let u = Expr::symbol("u");
        let a = Expr::symbol("a");
        let p = real_power(u.clone(), a.clone());
        let inverse = real_power(u.clone(), -&a);
        let product = Expr::mul([p.clone(), inverse.clone()]);
        let shifted = real_power(u.clone(), Expr::add([a.clone(), Expr::integer(-1)]));
        let sum = Expr::add([Expr::mul([u.clone(), shifted]), -&p]);
        let nested = Expr::add([
            real_power(Expr::pow(u, 2).unwrap(), -&a),
            -&Expr::pow(inverse, 2).unwrap(),
        ]);
        let facts = Assumptions::new();
        let result = powdenest(&product, &facts, false);
        assert!(result.as_rational().is_some_and(One::is_one));
        assert!(
            product
                .domain_conditions()
                .iter()
                .all(|guard| result.domain_conditions().contains(guard))
        );
        for expression in [sum, nested] {
            assert!(
                powdenest(&expression, &facts, false)
                    .as_rational()
                    .is_some_and(Zero::is_zero)
            );
            assert!(
                simplify_full(&expression, None)
                    .as_rational()
                    .is_some_and(Zero::is_zero)
            );
        }
    }

    #[test]
    fn derivative_and_named_rational_power_cancel_exactly() {
        let x = Expr::symbol("x");
        let d = Expr::symbol("D");
        let radicand = Expr::add([
            Expr::integer(1),
            -Expr::mul([
                Expr::pow(x.clone(), 2).unwrap(),
                Expr::pow(d.clone(), -2).unwrap(),
            ]),
        ]);
        let phi = Expr::mul([
            Expr::pow(d, 2).unwrap(),
            Expr::add([
                Expr::integer(1),
                -build_real_power(radicand.clone(), Expr::rational(1, 2).unwrap()).unwrap(),
            ]),
        ]);
        let variable = x.as_symbol().unwrap();
        let first = differentiate(&phi, variable).unwrap();
        let second = simplify_full(&differentiate(&first, variable).unwrap(), None);
        let expected = real_power(radicand, Expr::rational(-3, 2).unwrap());
        assert!(
            simplify_full(&Expr::add([second, -expected]), None)
                .as_rational()
                .is_some_and(Zero::is_zero)
        );
    }
}
