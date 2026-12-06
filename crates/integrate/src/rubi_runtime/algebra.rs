//! Algebraic expression utilities for compiled RUBI rules.

use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs::{PredicateDecision, integer_gcd, integer_lcm, is_exact_negative, is_exact_positive};
use symrs_core::{Expr, ExprView, Symbol};

use super::polynomial::expanded_polynomial;
use super::predicates::{free_of_symbol, normalize};

/// Select the top-level factors independent of `x`.
pub fn free_factors(expr: &Expr, x: &Symbol) -> Expr {
    Expr::mul(
        factors(expr)
            .iter()
            .filter(|term| free_of_symbol(term, x))
            .cloned(),
    )
}

/// Select the top-level factors depending on `x`.
pub fn nonfree_factors(expr: &Expr, x: &Symbol) -> Expr {
    Expr::mul(
        factors(expr)
            .iter()
            .filter(|term| !free_of_symbol(term, x))
            .cloned(),
    )
}

/// Remove common multiplicative content independent of `x`.
pub fn remove_content(expr: &Expr, x: &Symbol) -> Expr {
    split_content(expr, x).1
}

/// Factor rational coefficient GCDs out of sums in products and power bases.
pub fn factor_numeric_gcd(expr: &Expr) -> Expr {
    match expr.view() {
        ExprView::Add(terms) => {
            let (content, primitive) = sum_content(terms, None);
            Expr::mul([content, primitive])
        }
        ExprView::Mul(factors) => Expr::mul(factors.iter().map(factor_numeric_gcd)),
        ExprView::Pow { base, exponent } => {
            Expr::pow(factor_numeric_gcd(base), exponent.clone()).unwrap_or_else(|_| expr.clone())
        }
        ExprView::RationalPow { base, exponent } => {
            Expr::pow_rational(factor_numeric_gcd(base), exponent.clone())
                .unwrap_or_else(|_| expr.clone())
        }
        _ => expr.clone(),
    }
    .with_conditions(expr.domain_conditions().iter().cloned())
}

/// Return an exact real `n`th root, or `None` for an invalid index or radicand.
pub fn rt(expr: &Expr, n: i64) -> Option<Expr> {
    if n == 0 {
        return None;
    }
    let normalized = normalize(expr);
    let base = compact_rational(&normalized);
    if n % 2 == 0 && is_exact_negative(&base) == PredicateDecision::True {
        return None;
    }
    let reciprocal = BigRational::new(1.into(), n.into());
    Some(
        root_value(&base, &reciprocal, n % 2 != 0)?
            .with_conditions(expr.domain_conditions().iter().cloned()),
    )
}

/// Expand into additive terms in `x`, leaving independent coefficients intact.
pub fn expand_to_sum(expr: &Expr, x: &Symbol) -> Expr {
    expanded_polynomial(expr, x).unwrap_or_else(|| {
        let mut fuel = 512;
        match expansion_terms(expr, x, &mut fuel, 0) {
            Some(terms) => {
                Expr::add(terms).with_conditions(expr.domain_conditions().iter().cloned())
            }
            None => expr.clone(),
        }
    })
}

/// Expand sums and split rational integrands into exact partial fractions in `x`.
pub fn expand_integrand(expr: &Expr, x: &Symbol) -> Expr {
    if let Some(expanded) = expanded_polynomial(expr, x) {
        return expanded;
    }
    if let Some(expanded) = rational::partial_fractions(expr, x) {
        return expanded.with_conditions(expr.domain_conditions().iter().cloned());
    }
    expand_to_sum(expr, x)
}

/// Prefer a compact equivalent integrand, collecting polynomial terms in `x`.
pub fn simplify_integrand(expr: &Expr, x: &Symbol) -> Expr {
    let simplified = simp(expr, x);
    if let Some(expanded) = expanded_polynomial(&simplified, x)
        && expanded.node_count() < simplified.node_count()
    {
        return expanded;
    }
    simplified
}

/// Apply exact elementary and rational simplifications without forcing expansion.
pub fn simp(expr: &Expr, x: &Symbol) -> Expr {
    let elementary = normalize(expr);
    let simplified = compact_rational(&elementary);
    let factored = factor_numeric_gcd(&simplified);
    if factored.node_count() > simplified.node_count() && free_of_symbol(&simplified, x) {
        simplified
    } else {
        factored
    }
}

/// Remove additive constants and simplify logarithms up to interval-local constants.
pub fn simplify_antiderivative(expr: &Expr, x: &Symbol) -> Expr {
    if free_of_symbol(expr, x) {
        return Expr::integer(0);
    }
    match expr.view() {
        ExprView::Add(terms) => {
            Expr::add(terms.iter().map(|term| simplify_antiderivative(term, x)))
        }
        ExprView::Mul(_) => {
            let constant = free_factors(expr, x);
            if is_one(&constant) {
                return expr.clone();
            }
            let variable = nonfree_factors(expr, x);
            Expr::mul([constant, simplify_antiderivative(&variable, x)])
        }
        ExprView::Function {
            function,
            args: [argument],
        } if matches!(function.name(), "log" | "Log" | "log_abs") => {
            simplify_log(function.name(), argument, x)
        }
        _ => expr.clone(),
    }
    .with_conditions(expr.domain_conditions().iter().cloned())
}

pub(super) fn together(expr: &Expr) -> Expr {
    try_together(expr).unwrap_or_else(|| expr.clone())
}

pub(super) fn try_together(expr: &Expr) -> Option<Expr> {
    Some(rational::canonical(expr)?.with_conditions(expr.domain_conditions().iter().cloned()))
}

pub(super) fn discriminant(expr: &Expr, x: &Symbol) -> Option<Expr> {
    rational::discriminant(expr, x)
}

fn root_value(base: &Expr, reciprocal: &BigRational, odd_index: bool) -> Option<Expr> {
    match base.view() {
        ExprView::Pow { base, exponent }
            if odd_index || is_exact_positive(base) == PredicateDecision::True =>
        {
            Expr::pow_rational(
                base.clone(),
                BigRational::from_integer(exponent.clone()) * reciprocal,
            )
            .ok()
        }
        ExprView::RationalPow { base, exponent }
            if is_exact_positive(base) == PredicateDecision::True =>
        {
            Expr::pow_rational(base.clone(), exponent * reciprocal).ok()
        }
        ExprView::Mul(factors) => {
            let (positive, other): (Vec<_>, Vec<_>) = factors
                .iter()
                .partition(|factor| is_exact_positive(factor) == PredicateDecision::True);
            if positive.is_empty() {
                return Expr::pow_rational(base.clone(), reciprocal.clone()).ok();
            }
            let mut roots = positive
                .into_iter()
                .map(|factor| root_value(factor, reciprocal, odd_index))
                .collect::<Option<Vec<_>>>()?;
            if !other.is_empty() {
                let rest = Expr::mul(other.into_iter().cloned());
                roots.push(Expr::pow_rational(rest, reciprocal.clone()).ok()?);
            }
            Some(Expr::mul(roots))
        }
        _ => Expr::pow_rational(base.clone(), reciprocal.clone()).ok(),
    }
}

fn compact_rational(expr: &Expr) -> Expr {
    if matches!(expr.view(), ExprView::Rational(_) | ExprView::Symbol(_)) {
        return expr.clone();
    }
    let combined = together(expr);
    if combined.node_count() < expr.node_count() {
        combined
    } else {
        expr.clone()
    }
}

fn split_content(expr: &Expr, x: &Symbol) -> (Expr, Expr) {
    let independent = free_factors(expr, x);
    let dependent = nonfree_factors(expr, x);
    let combined = together(&dependent);
    let extra = free_factors(&combined, x);
    let remainder = if is_one(&extra) {
        dependent
    } else {
        nonfree_factors(&combined, x)
    };
    if let ExprView::Add(terms) = remainder.view() {
        let (content, primitive) = sum_content(terms, Some(x));
        (Expr::mul([independent, extra, content]), primitive)
    } else {
        (Expr::mul([independent, extra]), remainder)
    }
}

fn sum_content(terms: &[Expr], x: Option<&Symbol>) -> (Expr, Expr) {
    let leading = numeric_coefficient(&terms[0]);
    let mut gcd = terms
        .iter()
        .skip(1)
        .map(numeric_coefficient)
        .fold(leading.abs(), |a, b| {
            BigRational::new(
                integer_gcd(a.numer(), b.numer()),
                integer_lcm(a.denom(), b.denom()),
            )
        });
    if x.is_some() && leading.is_negative() {
        gcd = -gcd;
    }
    let common = x.map_or_else(Vec::new, |x| shared_powers(terms, x));
    let content = Expr::mul(
        std::iter::once(Expr::from_normalized_rational(gcd.clone())).chain(
            common
                .iter()
                .map(|(base, exponent)| exact_power(base, exponent.clone())),
        ),
    );
    let primitive = Expr::add(
        terms
            .iter()
            .map(|term| divide_term_by_content(term, &gcd, &common)),
    );

    (content, primitive)
}

fn divide_term_by_content(term: &Expr, gcd: &BigRational, common: &[(Expr, BigRational)]) -> Expr {
    let coefficient = Expr::from_normalized_rational(numeric_coefficient(term) / gcd);
    Expr::mul(
        std::iter::once(coefficient).chain(factors(term).iter().filter_map(|factor| {
            if factor.as_rational().is_some() {
                return None;
            }
            let (base, exponent) = power_parts(factor);
            match common.iter().find(|(candidate, _)| candidate == base) {
                Some((_, divisor)) => {
                    let difference = exponent - divisor;
                    (!difference.is_zero()).then(|| exact_power(base, difference))
                }
                None => Some(factor.clone()),
            }
        })),
    )
}

fn shared_powers(terms: &[Expr], x: &Symbol) -> Vec<(Expr, BigRational)> {
    let mut common = factors(&terms[0])
        .iter()
        .filter(|factor| factor.as_rational().is_none() && free_of_symbol(factor, x))
        .map(|factor| {
            let (base, exponent) = power_parts(factor);
            (base.clone(), exponent)
        })
        .collect::<Vec<_>>();
    for term in &terms[1..] {
        common.retain_mut(|(base, exponent)| {
            let Some(power) = factors(term).iter().find_map(|factor| {
                let (candidate, power) = power_parts(factor);
                (candidate == base).then_some(power)
            }) else {
                return false;
            };
            if power < *exponent {
                *exponent = power;
            }
            true
        });
        if common.is_empty() {
            break;
        }
    }
    common
}

fn exact_power(base: &Expr, exponent: BigRational) -> Expr {
    Expr::pow_rational(base.clone(), exponent)
        .expect("the common exponent is defined on the source domain")
}

fn power_parts(expr: &Expr) -> (&Expr, BigRational) {
    match expr.view() {
        ExprView::Pow { base, exponent } => (base, BigRational::from_integer(exponent.clone())),
        ExprView::RationalPow { base, exponent } => (base, exponent.clone()),
        _ => (expr, BigRational::one()),
    }
}

fn numeric_coefficient(expr: &Expr) -> BigRational {
    factors(expr)
        .iter()
        .find_map(Expr::as_rational)
        .cloned()
        .unwrap_or_else(BigRational::one)
}

fn factors(expr: &Expr) -> &[Expr] {
    match expr.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(expr),
    }
}

fn is_one(expr: &Expr) -> bool {
    expr.as_rational().is_some_and(One::is_one)
}

fn expansion_terms(expr: &Expr, x: &Symbol, fuel: &mut usize, depth: usize) -> Option<Vec<Expr>> {
    const MAX_TERMS: usize = 128;
    *fuel = fuel.checked_sub(1)?;
    if depth > 64 {
        return None;
    }
    if free_of_symbol(expr, x) {
        return Some(vec![expr.clone()]);
    }
    match expr.view() {
        ExprView::Add(terms) => {
            let mut result = Vec::new();
            for term in terms {
                result.extend(expansion_terms(term, x, fuel, depth + 1)?);
                if result.len() > MAX_TERMS {
                    return None;
                }
            }
            Some(result)
        }
        ExprView::Mul(factors) => {
            let mut result = vec![Expr::integer(1)];
            for factor in factors {
                let right = expansion_terms(factor, x, fuel, depth + 1)?;
                result = distribute(&result, &right, MAX_TERMS)?;
            }
            Some(result)
        }
        ExprView::Pow { base, exponent } if exponent.is_positive() => {
            let base = expansion_terms(base, x, fuel, depth + 1)?;
            if base.len() == 1 {
                return Some(vec![
                    Expr::pow(base.into_iter().next()?, exponent.clone()).ok()?,
                ]);
            }
            let power = exponent.to_u32()?;
            let mut result = vec![Expr::integer(1)];
            for _ in 0..power {
                result = distribute(&result, &base, MAX_TERMS)?;
            }
            Some(result)
        }
        _ => Some(vec![expr.clone()]),
    }
}

fn distribute(left: &[Expr], right: &[Expr], limit: usize) -> Option<Vec<Expr>> {
    if left.len() * right.len() > limit {
        return None;
    }
    Some(
        left.iter()
            .flat_map(|a| right.iter().map(move |b| Expr::mul([a.clone(), b.clone()])))
            .collect(),
    )
}

fn simplify_log(head: &str, argument: &Expr, x: &Symbol) -> Expr {
    let (constant, primitive) = split_content(argument, x);
    let (base, exponent) = power_parts(&primitive);
    let preserves_sign = !(exponent.numer() % 2u8).is_zero() && !(exponent.denom() % 2u8).is_zero();
    let head = if !preserves_sign || is_exact_positive(&constant) != PredicateDecision::True {
        "log_abs"
    } else {
        head
    };
    if exponent.is_one() {
        Expr::apply(head, [primitive])
    } else {
        Expr::mul([
            Expr::from_normalized_rational(exponent),
            simplify_log(head, base, x),
        ])
    }
}

mod rational {
    use std::collections::{BTreeSet, HashMap};

    use symrs::multivariate_factorization::{
        MultivariateFactorizationOutcome, factor_multivariate_polynomial,
    };
    use symrs::{
        ParametricPolynomial, Polynomial, RationalFunction, TransformLimits,
        propose_rational_cancellation_with_limits,
    };
    use symrs_core::{Expr, ExprView, Symbol, free_symbols, substitute};

    use crate::rule::algebraic;

    use super::super::polynomial;
    use super::super::predicates::free_of_symbol;

    const LIMITS: TransformLimits = TransformLimits {
        max_expression_nodes: 512,
        max_polynomial_terms: 128,
        max_total_degree: 64,
        max_power_exponent: 32,
        max_coefficient_bits: 4096,
    };

    pub(super) fn canonical(expr: &Expr) -> Option<Expr> {
        let source = algebraic(expr).ok()?;
        let mut kernels = Kernels::new(&source, None);
        let encoded = kernels.encode(&source, None, 0)?;
        let target = propose_rational_cancellation_with_limits(&encoded, LIMITS).ok()?;
        kernels.restore(target.target())
    }

    pub(super) fn discriminant(expr: &Expr, x: &Symbol) -> Option<Expr> {
        let source = algebraic(expr).ok()?;
        let mut kernels = Kernels::new(&source, Some(x));
        let encoded = kernels.encode(&source, Some(x), 0)?;
        if !polynomial::polynomial_q(&encoded, x) {
            return None;
        }
        let target = propose_rational_cancellation_with_limits(&encoded, LIMITS).ok()?;
        let ratio = RationalFunction::from_expr_algebraic(target.target()).ok()?;
        let numerator = ratio.numerator();
        let result = symrs::discriminant(numerator, x).ok()?.to_expr();
        let value = if let Ok(index) = numerator.variables().binary_search(x) {
            // A coefficient denominator is independent of x; the discriminant has weight 2n−2.
            let degree = numerator.terms().map(|(powers, _)| powers[index]).max()?;
            let exponent = -2 * i64::from(degree.saturating_sub(1));
            Expr::mul([
                result,
                Expr::pow(ratio.denominator().to_expr(), exponent).ok()?,
            ])
        } else {
            result
        };
        Some(
            kernels
                .restore(&value)?
                .with_conditions(expr.domain_conditions().iter().cloned()),
        )
    }

    pub(super) fn partial_fractions(expr: &Expr, x: &Symbol) -> Option<Expr> {
        let source = algebraic(expr).ok()?;
        let mut kernels = Kernels::new(&source, Some(x));
        let mut rational = Vec::new();
        let mut other = Vec::new();
        let factors = match source.view() {
            ExprView::Mul(factors) => factors,
            _ => std::slice::from_ref(&source),
        };
        for factor in factors {
            if let Some(encoded) = kernels.encode(factor, Some(x), 0) {
                rational.push(encoded);
            } else {
                other.push(factor.clone());
            }
        }
        let encoded = Expr::mul(rational);
        if free_of_symbol(&encoded, x) {
            return None;
        }
        let target = propose_rational_cancellation_with_limits(&encoded, LIMITS).ok()?;
        let ratio = RationalFunction::from_expr_algebraic(target.target()).ok()?;
        let numerator = ParametricPolynomial::from_expr(&ratio.numerator().to_expr(), x).ok()?;
        let denominator =
            ParametricPolynomial::from_expr(&ratio.denominator().to_expr(), x).ok()?;
        let (quotient, remainder) = numerator.div_rem(&denominator).ok()?;
        let mut terms = Vec::new();
        if !quotient.is_zero() {
            terms.push(quotient.to_expr().ok()?);
        }
        if !remainder.is_zero() {
            let mut fractions = decompose(&remainder, &denominator, ratio.denominator(), x)
                .or_else(|| {
                    Some(vec![fraction(
                        remainder.to_expr().ok()?,
                        denominator.to_expr().ok()?,
                        1,
                    )?])
                })?;
            if terms.is_empty() && fractions.len() == 1 {
                return None;
            }
            terms.append(&mut fractions);
        }
        let other = Expr::mul(other);
        let sum = kernels.restore(&Expr::add(terms))?;
        Some(match sum.view() {
            ExprView::Add(terms) => Expr::add(
                terms
                    .iter()
                    .map(|term| Expr::mul([term.clone(), other.clone()])),
            ),
            _ => Expr::mul([sum, other]),
        })
    }

    fn decompose(
        numerator: &ParametricPolynomial,
        denominator: &ParametricPolynomial,
        sparse_denominator: &Polynomial,
        x: &Symbol,
    ) -> Option<Vec<Expr>> {
        let MultivariateFactorizationOutcome::Complete(factorization) =
            factor_multivariate_polynomial(sparse_denominator).ok()?
        else {
            return None;
        };
        let mut terms = Vec::new();
        for factor in factorization.factors() {
            let base = factor.polynomial().to_expr();
            let f = ParametricPolynomial::from_expr(&base, x).ok()?;
            if f.degree() == Some(0) {
                continue;
            }
            let mut power = ParametricPolynomial::one(x.clone());
            for _ in 0..factor.multiplicity() {
                power = power.mul(&f).ok()?;
            }
            // CRT: the numerator at f^m is N*(D/f^m)^(-1) modulo f^m.
            let complementary = denominator.exact_quotient(&power).ok()?;
            let inverse = inverse_mod(&complementary, &power)?;
            let (_, mut local) = numerator.mul(&inverse).ok()?.div_rem(&power).ok()?;
            for k in (1..=factor.multiplicity()).rev() {
                let (remaining, digit) = local.div_rem(&f).ok()?;
                if !digit.is_zero() {
                    terms.push(fraction(digit.to_expr().ok()?, base.clone(), k)?);
                }
                local = remaining;
            }
        }
        Some(terms)
    }

    fn inverse_mod(
        value: &ParametricPolynomial,
        modulus: &ParametricPolynomial,
    ) -> Option<ParametricPolynomial> {
        let mut left = modulus.clone();
        let mut right = value.div_rem(modulus).ok()?.1;
        let mut left_coeff = ParametricPolynomial::zero(modulus.variable().clone());
        let mut right_coeff = ParametricPolynomial::one(modulus.variable().clone());
        while !right.is_zero() {
            let (quotient, remainder) = left.div_rem(&right).ok()?;
            let coefficient = left_coeff.sub(&quotient.mul(&right_coeff).ok()?).ok()?;
            (left, right) = (right, remainder);
            (left_coeff, right_coeff) = (right_coeff, coefficient);
        }
        if left.degree() != Some(0) {
            return None;
        }
        left_coeff
            .scale_by(&left.coefficient(0).reciprocal().ok()?)
            .ok()
    }

    fn fraction(numerator: Expr, base: Expr, power: u32) -> Option<Expr> {
        Some(Expr::mul([
            numerator,
            Expr::pow(base, -i64::from(power)).ok()?,
        ]))
    }

    struct Kernels {
        occupied: BTreeSet<Symbol>,
        originals: HashMap<Expr, Expr>,
        next: usize,
        fuel: usize,
    }

    impl Kernels {
        fn new(source: &Expr, x: Option<&Symbol>) -> Self {
            let mut occupied = free_symbols(source);
            occupied.extend(x.cloned());
            Self {
                occupied,
                originals: HashMap::new(),
                next: 0,
                fuel: LIMITS.max_expression_nodes,
            }
        }

        fn encode(&mut self, expr: &Expr, x: Option<&Symbol>, depth: usize) -> Option<Expr> {
            self.fuel = self.fuel.checked_sub(1)?;
            if depth > 64 {
                return None;
            }
            match expr.view() {
                ExprView::Rational(_) | ExprView::Symbol(_) => Some(expr.clone()),
                ExprView::Add(terms) | ExprView::Mul(terms) => {
                    let encoded = terms
                        .iter()
                        .map(|term| self.encode(term, x, depth + 1))
                        .collect::<Option<Vec<_>>>()?;
                    if matches!(expr.view(), ExprView::Add(_)) {
                        Some(Expr::add(encoded))
                    } else {
                        Some(Expr::mul(encoded))
                    }
                }
                ExprView::Pow { base, exponent } => {
                    Expr::pow(self.encode(base, x, depth + 1)?, exponent.clone()).ok()
                }
                ExprView::RationalPow { .. } | ExprView::Function { .. } => {
                    if x.is_some_and(|x| !free_of_symbol(expr, x)) {
                        return None;
                    }
                    Some(self.intern(expr))
                }
            }
        }

        fn intern(&mut self, expr: &Expr) -> Expr {
            if let Some((symbol, _)) = self.originals.iter().find(|(_, value)| *value == expr) {
                return symbol.clone();
            }
            loop {
                let name = format!("rubi_runtime_kernel_{}", self.next);
                self.next += 1;
                if self.occupied.insert(Symbol::new(&name)) {
                    let symbol = Expr::symbol(name);
                    self.originals.insert(symbol.clone(), expr.clone());
                    return symbol;
                }
            }
        }

        fn restore(&self, encoded: &Expr) -> Option<Expr> {
            let encoded = algebraic(encoded).ok()?;
            if self.originals.is_empty() {
                Some(encoded)
            } else {
                algebraic(&substitute(&encoded, &self.originals).ok()?).ok()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use symrs::{RationalFunction, differentiate};

    use super::*;

    #[test]
    fn separates_content_without_creating_a_nonzero_guard() {
        let x = Expr::symbol("x");
        let a = Expr::symbol("a");
        let variable = x.as_symbol().unwrap();
        let square = Expr::pow(x.clone(), 2).unwrap();
        let expr = Expr::add([
            Expr::mul([
                Expr::integer(2),
                Expr::pow(a.clone(), 2).unwrap(),
                x.clone(),
            ]),
            Expr::mul([
                Expr::integer(6),
                Expr::pow(a.clone(), 3).unwrap(),
                square.clone(),
            ]),
        ]);
        assert_eq!(
            remove_content(&expr, variable),
            Expr::add([x.clone(), Expr::mul([Expr::integer(3), a.clone(), square])]),
        );
        let term = Expr::mul([Expr::integer(3), a.clone(), x.clone()]);
        assert_eq!(
            free_factors(&term, variable),
            Expr::mul([Expr::integer(3), a])
        );
        assert_eq!(nonfree_factors(&term, variable), x);
    }

    #[test]
    fn numeric_content_uses_rational_gcd_inside_powers() {
        let x = Expr::symbol("x");
        let sum = Expr::add([
            Expr::rational(8, 15).unwrap(),
            Expr::mul([Expr::rational(4, 9).unwrap(), x.clone()]),
        ]);
        let square = Expr::pow(sum, 2).unwrap();
        let expected = Expr::mul([
            Expr::rational(4, 45).unwrap(),
            Expr::add([Expr::integer(6), Expr::mul([Expr::integer(5), x])]),
        ]);
        assert_eq!(factor_numeric_gcd(&square), Expr::pow(expected, 2).unwrap());
    }

    #[test]
    fn real_roots_extract_only_branch_safe_factors() {
        let x = Expr::symbol("x");
        let half = BigRational::new(1.into(), 2.into());
        assert_eq!(rt(&Expr::integer(-8), 3), Some(Expr::integer(-2)));
        assert_eq!(rt(&Expr::integer(0), 2), Some(Expr::integer(0)));
        assert!(rt(&Expr::integer(0), -2).is_none());
        assert!(rt(&Expr::integer(-8), 2).is_none());
        assert!(rt(&x, 0).is_none());
        assert_eq!(
            rt(&Expr::mul([Expr::integer(4), x.clone()]), 2),
            Some(Expr::mul([
                Expr::integer(2),
                Expr::pow_rational(x.clone(), half.clone()).unwrap(),
            ])),
        );
        let square = Expr::pow(x.clone(), 2).unwrap();
        assert_eq!(
            rt(&square, 2),
            Some(Expr::pow_rational(square, half).unwrap())
        );
        assert_eq!(rt(&Expr::pow(x.clone(), 3).unwrap(), 3), Some(x));
    }

    #[test]
    fn expansion_keeps_symbolic_coefficients_and_nonintegral_powers_intact() {
        let x = Expr::symbol("x");
        let variable = x.as_symbol().unwrap();
        let sin = Expr::apply("sin", [x.clone()]);
        let radical = Expr::pow_rational(x.clone(), BigRational::new(1.into(), 2.into())).unwrap();
        let expr = Expr::mul([radical.clone(), Expr::add([Expr::integer(1), sin.clone()])]);
        assert_eq!(
            expand_to_sum(&expr, variable),
            Expr::add([radical.clone(), Expr::mul([radical, sin]),])
        );
        let a = Expr::apply("sin", [Expr::symbol("a")]);
        let expr = Expr::pow(Expr::add([a.clone(), x.clone()]), 2).unwrap();
        assert_eq!(
            expand_to_sum(&expr, variable),
            Expr::add([
                Expr::pow(a.clone(), 2).unwrap(),
                Expr::mul([Expr::integer(2), a, x.clone()]),
                Expr::pow(x.clone(), 2).unwrap(),
            ])
        );
    }

    #[test]
    fn partial_fractions_split_repeated_and_irreducible_factors_over_parameters() {
        let x = Expr::symbol("x");
        let variable = x.as_symbol().unwrap();
        let linear = Expr::add([x.clone(), Expr::symbol("a")]);
        let quadratic = Expr::add([Expr::pow(x.clone(), 2).unwrap(), Expr::integer(1)]);
        let expr = Expr::mul([
            Expr::add([Expr::pow(x.clone(), 5).unwrap(), x.clone()]),
            Expr::pow(linear.clone(), -2).unwrap(),
            Expr::pow(quadratic.clone(), -1).unwrap(),
        ]);
        let expanded = expand_integrand(&expr, variable);
        let ExprView::Add(terms) = expanded.view() else {
            panic!("expected a partial fraction sum")
        };
        for (base, exponent) in [(&linear, -1), (&linear, -2), (&quadratic, -1)] {
            assert!(terms.iter().flat_map(factors).any(|factor|
                matches!(factor.view(), ExprView::Pow { base: candidate, exponent: e } if candidate == base && e.to_i64() == Some(exponent))
            ), "missing {base}^{exponent} in {expanded}");
        }
        assert!(
            RationalFunction::from_expr_algebraic(&difference(&expr, &expanded))
                .unwrap()
                .is_zero()
        );
    }

    #[test]
    fn together_cancels_with_opaque_kernels_without_symbol_capture() {
        let x = Expr::symbol("x");
        let reserved = Expr::symbol("rubi_runtime_kernel_0");
        let sine = Expr::apply("sin", [x.clone()]);
        let expr = Expr::mul([
            Expr::add([
                Expr::mul([reserved.clone(), sine.clone()]),
                Expr::pow(sine.clone(), 2).unwrap(),
            ]),
            Expr::pow(sine.clone(), -1).unwrap(),
        ]);
        assert_eq!(
            together(&expr),
            Expr::add([reserved, sine]).with_conditions(expr.domain_conditions().iter().cloned()),
        );
    }

    #[test]
    fn antiderivative_simplification_preserves_derivative_on_the_source_domain() {
        let x = Expr::symbol("x");
        let variable = x.as_symbol().unwrap();
        let expr = Expr::add([
            Expr::integer(42),
            Expr::apply("log", [Expr::mul([Expr::integer(2), x.clone()])]),
            Expr::apply("log", [Expr::pow(x.clone(), 2).unwrap()]),
        ]);
        let result = simplify_antiderivative(&expr, variable);
        let expected = Expr::add([
            Expr::apply("log", [x.clone()]),
            Expr::mul([Expr::integer(2), Expr::apply("log_abs", [x.clone()])]),
        ]);
        assert_eq!(result, expected);
        assert!(
            RationalFunction::from_expr_algebraic(&difference(
                &differentiate(&expr, variable).unwrap(),
                &differentiate(&result, variable).unwrap(),
            ))
            .unwrap()
            .is_zero()
        );
        let negative = Expr::apply("log", [Expr::mul([Expr::integer(-1), x.clone()])]);
        assert_eq!(
            simplify_antiderivative(&negative, variable),
            Expr::apply("log_abs", [x.clone()])
        );
    }

    fn difference(a: &Expr, b: &Expr) -> Expr {
        Expr::add([a.clone(), Expr::mul([Expr::integer(-1), b.clone()])])
    }
}
