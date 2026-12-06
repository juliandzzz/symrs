use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};

use num_traits::{Signed, ToPrimitive, Zero};
use symrs::{TransformLimits, rational_cancellation_with_limits};
use symrs_core::{Expr, ExprView, Symbol};

use super::predicates::{eq_q, free_of_symbol};

pub fn poly_q(expr: &Expr, x: &Symbol, degree: Option<usize>) -> bool {
    match degree {
        None => polynomial_q(expr, x) || together_terms(expr, x).is_some(),
        Some(degree) => expon(expr, x) == Some(degree),
    }
}

pub fn polynomial_q(expr: &Expr, x: &Symbol) -> bool {
    match expr.view() {
        ExprView::Rational(_) | ExprView::Symbol(_) => true,
        ExprView::Add(terms) | ExprView::Mul(terms) => {
            terms.iter().all(|term| polynomial_q(term, x))
        }
        ExprView::Pow { base, exponent } if exponent.is_positive() => polynomial_q(base, x),
        _ => free_of_symbol(expr, x),
    }
}

pub fn linear_q(expr: &Expr, x: &Symbol) -> bool {
    all_values(expr, &|expr| poly_q(expr, x, Some(1)))
}

pub fn linear_match_q(expr: &Expr, x: &Symbol) -> bool {
    all_values(expr, &|expr| affine_match(expr, x))
}

pub fn quadratic_q(expr: &Expr, x: &Symbol) -> bool {
    all_values(expr, &|expr| {
        together_terms(expr, x).is_some_and(|terms| terms.degree() == Some(2) && terms.0.len() > 1)
    })
}

pub fn quadratic_match_q(expr: &Expr, x: &Symbol) -> bool {
    all_values(expr, &|expr| {
        matched_powers(expr, x).is_some_and(|powers| {
            let one = Expr::integer(1);
            let two = Expr::integer(2);
            match powers.as_slice() {
                [p] => p == &two,
                [p, q] => (p == &one && q == &two) || (p == &two && q == &one),
                _ => false,
            }
        })
    })
}

pub fn binomial_q(expr: &Expr, x: &Symbol) -> bool {
    all_values(expr, &|expr| binomial_degree(expr, x).is_some())
}

pub fn binomial_match_q(expr: &Expr, x: &Symbol) -> bool {
    all_values(expr, &|expr| {
        matched_powers(expr, x).is_some_and(|powers| powers.len() == 1)
    })
}

pub fn binomial_degree(expr: &Expr, x: &Symbol) -> Option<Expr> {
    if let Some(terms) = polynomial_terms(expr, x) {
        let degree = terms.degree()?;
        return (degree > 0 && terms.0.keys().filter(|&&key| key != 0).count() == 1)
            .then(|| Expr::integer(degree));
    }
    let powers = generalized_powers(expr, x)?;
    if let [degree] = powers.as_slice() {
        Some(degree.clone())
    } else {
        None
    }
}

pub(super) fn monomial_degree(expr: &Expr, x: &Symbol) -> Option<Expr> {
    let mut terms = Terms::<Expr>::expand(expr, x)?.0.into_keys();
    let degree = terms.next()?;
    (terms.next().is_none() && !eq_q(&degree, &Expr::integer(0))).then_some(degree)
}

pub(super) fn affine_match(expr: &Expr, x: &Symbol) -> bool {
    matched_powers(expr, x).as_deref() == Some(&[Expr::integer(1)])
}

pub fn trinomial_q(expr: &Expr, x: &Symbol) -> bool {
    all_values(expr, &|expr| {
        !quadratic_q(expr, x)
            && !matches!(expr.view(), ExprView::Pow { base, exponent }
                if exponent.to_u8() == Some(2) && binomial_q(base, x))
            && generalized_powers(expr, x).is_some_and(|powers| twice_powers(&powers))
    })
}

pub fn trinomial_match_q(expr: &Expr, x: &Symbol) -> bool {
    all_values(expr, &|expr| {
        matched_powers(expr, x).is_some_and(|powers| twice_powers(&powers))
    })
}

pub fn rational_function_q(expr: &Expr, x: &Symbol) -> bool {
    match expr.view() {
        ExprView::Rational(_) | ExprView::Symbol(_) => true,
        ExprView::Add(terms) | ExprView::Mul(terms) => {
            terms.iter().all(|term| rational_function_q(term, x))
        }
        ExprView::Pow { base, .. } => rational_function_q(base, x),
        _ => free_of_symbol(expr, x),
    }
}

pub fn piecewise_linear_q(expr: &Expr, x: &Symbol) -> bool {
    if linear_q(expr, x) {
        return true;
    }
    let ExprView::Function {
        function,
        args: [argument],
    } = expr.view()
    else {
        return false;
    };
    if matches!(function.name(), "Log" | "log") {
        return dependent_factor(argument, x).is_some_and(|factor| {
            if let ExprView::Function {
                function,
                args: [exponent],
            } = factor.view()
                && matches!(function.name(), "Exp" | "exp")
            {
                return linear_q(exponent, x);
            }
            power_parts(factor)
                .is_some_and(|(base, exponent)| free_of_symbol(base, x) && linear_q(&exponent, x))
        });
    }
    let ExprView::Function {
        function: inner,
        args: [argument],
    } = argument.view()
    else {
        return false;
    };
    matches!(
        (function.name(), inner.name()),
        ("ArcTan" | "ArcCot", "Tan" | "Cot" | "tan" | "cot")
            | ("ArcTanh" | "ArcCoth", "Tanh" | "Coth" | "tanh" | "coth")
    ) && linear_q(argument, x)
}

pub fn expon(expr: &Expr, x: &Symbol) -> Option<usize> {
    together_terms(expr, x)?.degree()
}

pub fn expon_min(expr: &Expr, x: &Symbol) -> Option<usize> {
    together_terms(expr, x)?
        .0
        .first_key_value()
        .map(|(&degree, _)| degree)
}

pub fn coeff(expr: &Expr, x: &Symbol, degree: usize) -> Expr {
    let coefficient = together_terms(expr, x).and_then(|mut terms| terms.0.remove(&degree));
    coefficient_or_zero(expr, coefficient)
}

pub(super) fn poly_in_form_q(expr: &Expr, form: &Expr, x: &Symbol, degree: Option<usize>) -> bool {
    if let Some(symbol) = form.as_symbol() {
        return poly_q(expr, symbol, degree);
    }
    form_degrees(expr, form, x, true)
        .is_some_and(|degrees| degree.is_none_or(|degree| degrees.last() == Some(&degree)))
}

pub(super) fn expon_in_form(expr: &Expr, form: &Expr, x: &Symbol, lowest: bool) -> Option<usize> {
    if let Some(symbol) = form.as_symbol() {
        return if lowest {
            expon_min(expr, symbol)
        } else {
            expon(expr, symbol)
        };
    }
    let degrees = exponents_in_form(expr, form, x)?;
    if lowest {
        degrees.first().copied()
    } else {
        degrees.last().copied()
    }
}

pub(super) fn coeff_in_form(expr: &Expr, form: &Expr, x: &Symbol, degree: usize) -> Expr {
    if let Some(symbol) = form.as_symbol() {
        return coeff(expr, symbol, degree);
    }
    let coefficient = form_power(form, x).and_then(|step| {
        if let Some(order) = as_degree(&step) {
            let power = order.checked_mul(degree)?;
            return together_terms(expr, x)?.0.remove(&power);
        }
        let target = Expr::mul([step, Expr::integer(degree)]);
        let terms = Terms::<Expr>::expand(expr, x)?;
        let coefficients = terms
            .0
            .into_iter()
            .filter_map(|(exponent, value)| eq_q(&exponent, &target).then_some(value));
        Some(Expr::add(coefficients))
    });
    coefficient_or_zero(expr, coefficient)
}

pub(super) fn exponents_in_form(expr: &Expr, form: &Expr, x: &Symbol) -> Option<Vec<usize>> {
    if let Some(symbol) = form.as_symbol() {
        return Some(together_terms(expr, symbol)?.0.into_keys().collect());
    }
    form_degrees(expr, form, x, false)
}

pub fn polynomial_quotient(p: &Expr, q: &Expr, x: &Symbol) -> Option<Expr> {
    let (quotient, _) = polynomial_division(p, q, x)?;
    Some(quotient)
}

pub fn polynomial_remainder(p: &Expr, q: &Expr, x: &Symbol) -> Option<Expr> {
    let (_, remainder) = polynomial_division(p, q, x)?;
    Some(remainder)
}

pub(super) fn expanded_polynomial(expr: &Expr, x: &Symbol) -> Option<Expr> {
    Some(
        polynomial_terms(expr, x)?
            .into_expr(x)
            .with_conditions(guards(expr)),
    )
}

pub fn numerator(expr: &Expr) -> Expr {
    fraction_component(expr, false, false)
}

pub fn denominator(expr: &Expr) -> Expr {
    fraction_component(expr, true, false)
}

pub fn smart_numerator(expr: &Expr) -> Expr {
    fraction_component(expr, false, true)
}

pub fn smart_denominator(expr: &Expr) -> Expr {
    fraction_component(expr, true, true)
}

fn all_values(expr: &Expr, predicate: &impl Fn(&Expr) -> bool) -> bool {
    match expr.view() {
        ExprView::Function { function, args } if function.name() == "List" => {
            args.iter().all(|item| all_values(item, predicate))
        }
        _ => predicate(expr),
    }
}

fn matched_powers(expr: &Expr, x: &Symbol) -> Option<Vec<Expr>> {
    let terms = match expr.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(expr),
    };
    terms
        .iter()
        .filter(|term| !free_of_symbol(term, x))
        .map(|term| direct_power(dependent_factor(term, x)?, x))
        .collect()
}

pub(super) fn dependent_factor<'a>(expr: &'a Expr, x: &Symbol) -> Option<&'a Expr> {
    let factors = match expr.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(expr),
    };
    let mut dependent = factors.iter().filter(|factor| !free_of_symbol(factor, x));
    let factor = dependent.next()?;
    dependent.next().is_none().then_some(factor)
}

fn generalized_powers(expr: &Expr, x: &Symbol) -> Option<Vec<Expr>> {
    let terms = Terms::<Expr>::expand(expr, x)?;
    let zero = Expr::integer(0);
    Some(
        terms
            .0
            .into_keys()
            .filter(|degree| !eq_q(degree, &zero))
            .collect(),
    )
}

fn twice_powers(powers: &[Expr]) -> bool {
    let [m, n] = powers else { return false };
    let twice = |power: &Expr| Expr::mul([Expr::integer(2), power.clone()]);
    eq_q(m, &twice(n)) || eq_q(n, &twice(m))
}

pub(super) fn direct_power(expr: &Expr, x: &Symbol) -> Option<Expr> {
    if expr.as_symbol() == Some(x) {
        return Some(Expr::integer(1));
    }
    let (base, exponent) = power_parts(expr)?;
    (base.as_symbol() == Some(x) && free_of_symbol(&exponent, x)).then_some(exponent)
}

pub(super) fn power_parts(expr: &Expr) -> Option<(&Expr, Expr)> {
    match expr.view() {
        ExprView::Pow { base, exponent } => Some((base, Expr::integer(exponent.clone()))),
        ExprView::RationalPow { base, exponent } => {
            Some((base, Expr::from_normalized_rational(exponent.clone())))
        }
        ExprView::Function {
            function,
            args: [base, exponent],
        } if matches!(function.name(), "Power" | "real_power") => Some((base, exponent.clone())),
        _ => None,
    }
}

fn form_power(form: &Expr, x: &Symbol) -> Option<Expr> {
    let step = direct_power(form, x)?;
    (!eq_q(&step, &Expr::integer(0))).then_some(step)
}

fn form_degrees(expr: &Expr, form: &Expr, x: &Symbol, strict: bool) -> Option<Vec<usize>> {
    let step = form_power(form, x)?;
    let mut degrees = BTreeSet::new();
    let mut insert = |degree: Option<usize>| {
        degrees.insert(if strict { degree? } else { degree.unwrap_or(0) });
        Some(())
    };
    if let Some(step) = as_degree(&step) {
        for power in together_terms(expr, x)?.0.into_keys() {
            insert(power.is_multiple_of(step).then_some(power / step))?;
        }
    } else {
        for power in Terms::<Expr>::expand(expr, x)?.0.into_keys() {
            insert(form_degree(&power, &step))?;
        }
    }
    Some(degrees.into_iter().collect())
}

fn form_degree(power: &Expr, step: &Expr) -> Option<usize> {
    if as_degree(power) == Some(0) {
        return Some(0);
    }
    if let (Some(power), Some(step)) = (power.as_rational(), step.as_rational()) {
        return as_degree(&Expr::from_normalized_rational(power / step));
    }
    let inverse = Expr::pow(step.clone(), -1).ok()?;
    let ratio = Expr::mul([power.clone(), inverse]);
    as_degree(&ratio).or_else(|| {
        let reduced = rational_cancellation_with_limits(&ratio, TransformLimits::default()).ok()?;
        as_degree(reduced.target())
    })
}

fn as_degree(expr: &Expr) -> Option<usize> {
    let value = expr.as_rational()?;
    value
        .is_integer()
        .then(|| value.numer().to_usize())
        .flatten()
}

fn coefficient_or_zero(source: &Expr, coefficient: Option<Expr>) -> Expr {
    coefficient
        .unwrap_or_else(|| Expr::integer(0))
        .with_conditions(guards(source))
}

fn fraction_component(expr: &Expr, denominator: bool, smart: bool) -> Expr {
    let one = || Expr::integer(1);
    match expr.view() {
        ExprView::Rational(value) => Expr::integer(
            if denominator {
                value.denom()
            } else {
                value.numer()
            }
            .clone(),
        ),
        ExprView::Mul(factors) => Expr::mul(
            factors
                .iter()
                .map(|factor| fraction_component(factor, denominator, smart)),
        ),
        ExprView::Pow { base, exponent } if exponent.is_negative() => {
            let positive = Expr::pow(base.clone(), -exponent).expect("positive integer power");
            if smart {
                fraction_component(&positive, !denominator, true)
            } else if denominator {
                positive
            } else {
                one()
            }
        }
        ExprView::RationalPow { base, exponent } if exponent.is_negative() => {
            let positive =
                Expr::pow_rational(base.clone(), -exponent).expect("same real root branch");
            if smart {
                fraction_component(&positive, !denominator, true)
            } else if denominator {
                positive
            } else {
                one()
            }
        }
        _ if denominator => one(),
        _ => expr.clone(),
    }
}

fn guards(expr: &Expr) -> impl Iterator<Item = symrs_core::DomainCondition> + '_ {
    expr.domain_conditions().iter().cloned()
}

fn coefficient_is_zero(coefficient: &Expr, zero: &Expr) -> bool {
    match coefficient.view() {
        ExprView::Rational(value) => value.is_zero(),
        ExprView::Symbol(_) => false,
        _ => eq_q(coefficient, zero),
    }
}

fn multiply_coefficients(left: &Expr, right: &Expr) -> Option<Expr> {
    let bits = rational_factor_bits(left).saturating_add(rational_factor_bits(right));
    (bits <= MAX_COEFFICIENT_BITS).then(|| Expr::mul([left.clone(), right.clone()]))
}

fn rational_factor_bits(expr: &Expr) -> u64 {
    let rational = match expr.view() {
        ExprView::Mul(factors) => factors.iter().find_map(Expr::as_rational),
        _ => expr.as_rational(),
    };
    rational.map_or(0, |value| value.numer().bits().max(value.denom().bits()))
}

fn polynomial_terms(expr: &Expr, x: &Symbol) -> Option<Terms<usize>> {
    Terms::expand(expr, x)
}

fn together_terms(expr: &Expr, x: &Symbol) -> Option<Terms<usize>> {
    if polynomial_q(expr, x) {
        return polynomial_terms(expr, x);
    }
    let mut budget = Budget::default();
    let (numerator, mut denominator) = rational_terms(expr, x, &mut budget, 0)?;
    denominator.prune_zero();
    let (quotient, remainder) = numerator.div_rem(&denominator, &mut budget)?;
    remainder.0.is_empty().then_some(quotient)
}

pub(super) fn polynomial_division(p: &Expr, q: &Expr, x: &Symbol) -> Option<(Expr, Expr)> {
    let (quotient, remainder) =
        polynomial_terms(p, x)?.div_rem(&polynomial_terms(q, x)?, &mut Budget::default())?;
    let quotient = quotient
        .into_expr(x)
        .with_conditions(guards(p).chain(guards(q)));
    let remainder = remainder.into_expr(x).with_conditions(guards(&quotient));
    Some((quotient, remainder))
}

// Limit coefficient work, not the degree of a sparse monomial.
const MAX_STEPS: usize = 32_768;
const MAX_DEPTH: usize = 128;
const MAX_COEFFICIENT_BITS: u64 = 16_384;

struct Budget(usize);

impl Default for Budget {
    fn default() -> Self {
        Self(MAX_STEPS)
    }
}

impl Budget {
    fn spend(&mut self, cost: usize) -> Option<()> {
        self.0 = self.0.checked_sub(cost)?;
        Some(())
    }
}

trait Degree: Clone + Ord {
    fn zero() -> Self;
    fn direct(expr: &Expr, x: &Symbol) -> Option<Self>;
    fn add(&self, other: &Self) -> Option<Self>;
}

impl Degree for usize {
    fn zero() -> Self {
        0
    }

    fn direct(expr: &Expr, x: &Symbol) -> Option<Self> {
        (expr.as_symbol() == Some(x)).then_some(1)
    }

    fn add(&self, other: &Self) -> Option<Self> {
        self.checked_add(*other)
    }
}

impl Degree for Expr {
    fn zero() -> Self {
        Expr::integer(0)
    }

    fn direct(expr: &Expr, x: &Symbol) -> Option<Self> {
        direct_power(expr, x)
    }

    fn add(&self, other: &Self) -> Option<Self> {
        Some(Expr::add([self.clone(), other.clone()]))
    }
}

struct Terms<D>(BTreeMap<D, Expr>);

impl<D: Degree> Terms<D> {
    fn expand(expr: &Expr, x: &Symbol) -> Option<Self> {
        let mut terms = Self::parse(expr, x, &mut Budget::default(), 0)?;
        terms.prune_zero();
        Some(terms)
    }

    fn parse(expr: &Expr, x: &Symbol, budget: &mut Budget, depth: usize) -> Option<Self> {
        budget.spend(1)?;
        if depth == MAX_DEPTH {
            return None;
        }
        if let Some(degree) = D::direct(expr, x) {
            return Some(Self::term(degree, Expr::integer(1)));
        }
        if free_of_symbol(expr, x) {
            return Some(Self::term(D::zero(), expr.clone()));
        }
        let mut parse = |child| Self::parse(child, x, budget, depth + 1);
        match expr.view() {
            ExprView::Add(terms) => {
                let mut sum = Self(BTreeMap::new());
                for term in terms {
                    sum.add(parse(term)?);
                }
                Some(sum)
            }
            ExprView::Mul(factors) => {
                let mut product = Self::one();
                for factor in factors {
                    let factor = Self::parse(factor, x, budget, depth + 1)?;
                    product = product.mul(&factor, budget)?;
                }
                Some(product)
            }
            ExprView::Pow { base, exponent } => parse(base)?.pow(exponent.to_usize()?, budget),
            _ => None,
        }
    }

    fn one() -> Self {
        Self::term(D::zero(), Expr::integer(1))
    }

    fn term(degree: D, coefficient: Expr) -> Self {
        if coefficient.as_rational().is_some_and(Zero::is_zero) {
            Self(BTreeMap::new())
        } else {
            Self(BTreeMap::from([(degree, coefficient)]))
        }
    }

    fn insert(&mut self, degree: D, value: Expr) {
        match self.0.entry(degree) {
            Entry::Vacant(entry) => {
                if !value.as_rational().is_some_and(Zero::is_zero) {
                    entry.insert(value);
                }
            }
            Entry::Occupied(mut entry) => {
                let value = Expr::add([entry.get().clone(), value]);
                if value.as_rational().is_some_and(Zero::is_zero) {
                    entry.remove();
                } else {
                    entry.insert(value);
                }
            }
        }
    }

    fn prune_zero(&mut self) {
        let zero = Expr::integer(0);
        self.0
            .retain(|_, coefficient| !coefficient_is_zero(coefficient, &zero));
    }

    fn add(&mut self, other: Self) {
        for (degree, value) in other.0 {
            self.insert(degree, value);
        }
    }

    fn mul(&self, other: &Self, budget: &mut Budget) -> Option<Self> {
        budget.spend(self.0.len().checked_mul(other.0.len())?)?;
        let mut result = Self(BTreeMap::new());
        for (m, a) in &self.0 {
            for (n, b) in &other.0 {
                result.insert(m.add(n)?, multiply_coefficients(a, b)?);
            }
        }
        Some(result)
    }

    fn pow(mut self, mut exponent: usize, budget: &mut Budget) -> Option<Self> {
        let mut power = Self::one();
        while exponent > 0 {
            if exponent & 1 == 1 {
                power = power.mul(&self, budget)?;
            }
            exponent >>= 1;
            if exponent > 0 {
                self = self.mul(&self, budget)?;
            }
        }
        Some(power)
    }
}

impl Terms<usize> {
    fn degree(&self) -> Option<usize> {
        self.0.last_key_value().map(|(&degree, _)| degree)
    }

    fn into_expr(self, x: &Symbol) -> Expr {
        let x = Expr::symbol(x.name());
        Expr::add(self.0.into_iter().map(|(degree, coefficient)| {
            if degree == 0 {
                coefficient
            } else {
                let power = Expr::pow(x.clone(), degree).expect("positive polynomial degree");
                Expr::mul([coefficient, power])
            }
        }))
    }

    fn div_rem(mut self, divisor: &Self, budget: &mut Budget) -> Option<(Self, Self)> {
        let (&degree, leading) = divisor.0.last_key_value()?;
        let inverse = Expr::pow(leading.clone(), -1).ok()?;
        let mut quotient = Self(BTreeMap::new());
        let zero = Expr::integer(0);
        while let Some(current) = self.degree().filter(|&current| current >= degree) {
            budget.spend(divisor.0.len())?;
            let (_, coefficient) = self.0.pop_last()?;
            if coefficient_is_zero(&coefficient, &zero) {
                continue;
            }
            let shift = current - degree;
            let factor = multiply_coefficients(&coefficient, &inverse)?;
            quotient.insert(shift, factor.clone());
            for (&power, value) in divisor.0.range(..degree) {
                self.insert(
                    power + shift,
                    Expr::mul([Expr::integer(-1), multiply_coefficients(&factor, value)?]),
                );
            }
        }
        self.prune_zero();
        Some((quotient, self))
    }
}

fn rational_terms(
    expr: &Expr,
    x: &Symbol,
    budget: &mut Budget,
    depth: usize,
) -> Option<(Terms<usize>, Terms<usize>)> {
    if depth == MAX_DEPTH {
        return None;
    }
    if polynomial_q(expr, x) {
        let mut terms = Terms::parse(expr, x, budget, depth)?;
        terms.prune_zero();
        return Some((terms, Terms::one()));
    }
    budget.spend(1)?;
    match expr.view() {
        ExprView::Add(terms) => {
            let (mut num, mut den) = (Terms(BTreeMap::new()), Terms::one());
            for term in terms {
                let (next_num, next_den) = rational_terms(term, x, budget, depth + 1)?;
                let mut sum = num.mul(&next_den, budget)?;
                sum.add(next_num.mul(&den, budget)?);
                num = sum;
                den = den.mul(&next_den, budget)?;
            }
            Some((num, den))
        }
        ExprView::Mul(factors) => {
            let (mut num, mut den) = (Terms::one(), Terms::one());
            for factor in factors {
                let (next_num, next_den) = rational_terms(factor, x, budget, depth + 1)?;
                num = num.mul(&next_num, budget)?;
                den = den.mul(&next_den, budget)?;
            }
            Some((num, den))
        }
        ExprView::Pow { base, exponent } => {
            let (num, den) = rational_terms(base, x, budget, depth + 1)?;
            let magnitude = exponent.abs().to_usize()?;
            let (num, den) = if exponent.is_negative() {
                (den, num)
            } else {
                (num, den)
            };
            Some((num.pow(magnitude, budget)?, den.pow(magnitude, budget)?))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational;
    use symrs_core::DomainCondition;

    use super::*;

    #[test]
    fn expansion_collects_arbitrary_constants_and_sparse_degrees() {
        let x = Expr::symbol("x");
        let variable = x.as_symbol().unwrap();
        let c = Expr::apply("cos", [Expr::symbol("a")]);
        let shifted = Expr::add([x.clone(), c.clone()]);
        let square = Expr::pow(shifted, 2).unwrap();
        assert_eq!(
            coeff(&square, variable, 1),
            Expr::mul([Expr::integer(2), c])
        );
        let spare = Expr::pow(x.clone(), 1_000_000).unwrap();
        assert_eq!(expon(&spare, variable), Some(1_000_000));
        assert_eq!(expon_min(&spare, variable), Some(1_000_000));
        assert_eq!(coeff(&spare, variable, 1), Expr::integer(0));
        assert!(poly_q(&Expr::integer(0), variable, None));
        assert!(!poly_q(&Expr::integer(0), variable, Some(0)));
    }

    #[test]
    fn exact_rational_cancellation_does_not_make_builtin_polynomial_q_true() {
        let x = Symbol::new("x");
        let c = Expr::apply("sin", [Expr::symbol("a")]);
        let difference = Expr::add([Expr::symbol("x"), Expr::mul([Expr::integer(-1), c.clone()])]);
        let p = Expr::add([
            Expr::pow(Expr::symbol("x"), 2).unwrap(),
            Expr::mul([Expr::integer(-1), Expr::pow(c.clone(), 2).unwrap()]),
        ]);
        let ratio = Expr::mul([p, Expr::pow(difference.clone(), -1).unwrap()]);
        assert!(rational_function_q(&ratio, &x));
        assert!(!polynomial_q(&ratio, &x));
        assert!(poly_q(&ratio, &x, Some(1)));
        assert!(!poly_q(&ratio, &x, Some(2)));
        assert_eq!(
            coeff(&ratio, &x, 0),
            c.with_domain_condition(DomainCondition::NonZero(difference))
        );
    }

    #[test]
    fn match_predicates_do_not_algebraically_expand_source() {
        let x = Symbol::new("x");
        let x2 = Expr::pow(Expr::symbol("x"), 2).unwrap();
        let shifted = Expr::add([Expr::integer(1), Expr::symbol("x")]);
        let factored_linear = Expr::mul([Expr::symbol("a"), shifted.clone()]);
        assert!(linear_q(&factored_linear, &x));
        assert!(!linear_match_q(&factored_linear, &x));
        assert!(linear_match_q(
            &expanded_polynomial(&factored_linear, &x).unwrap(),
            &x
        ));
        let square = Expr::pow(shifted, 2).unwrap();
        assert!(quadratic_q(&square, &x));
        assert!(!quadratic_match_q(&square, &x));
        assert!(!quadratic_q(&x2, &x));
        assert!(quadratic_match_q(&x2, &x));
        assert!(binomial_q(&x2, &x));
        assert!(binomial_match_q(&x2, &x));
        let binomial = Expr::add([Expr::integer(1), x2.clone()]);
        assert!(!trinomial_q(&Expr::pow(binomial, 2).unwrap(), &x));
        let trinomial = Expr::add([
            Expr::integer(1),
            x2,
            Expr::pow(Expr::symbol("x"), 4).unwrap(),
        ]);
        assert!(trinomial_q(&trinomial, &x));
        assert!(trinomial_match_q(&trinomial, &x));
        let quadratic = expanded_polynomial(&square, &x).unwrap();
        assert!(!trinomial_q(&quadratic, &x));
        assert!(trinomial_match_q(&quadratic, &x));
    }

    #[test]
    fn form_selection_supports_power_steps_and_independent_symbols() {
        let x = Symbol::new("x");
        let x_expr = Expr::symbol("x");
        let x2 = Expr::pow(x_expr.clone(), 2).unwrap();
        let x3 = Expr::pow(x_expr.clone(), 3).unwrap();
        let x4 = Expr::pow(x_expr.clone(), 4).unwrap();
        let expression = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(3), x4])]);
        assert!(poly_in_form_q(&expression, &x2, &x, Some(2)));
        assert_eq!(exponents_in_form(&expression, &x2, &x), Some(vec![0, 2]));
        let mixed = Expr::add([x3, expression]);
        assert!(!poly_in_form_q(&mixed, &x2, &x, None));
        assert_eq!(expon_in_form(&mixed, &x2, &x, false), Some(2));
        assert_eq!(coeff_in_form(&mixed, &x2, &x, 2), Expr::integer(3));
        let a = Expr::symbol("a");
        assert!(poly_in_form_q(&a, &a, &x, Some(1)));
        assert_eq!(coeff_in_form(&a, &a, &x, 1), Expr::integer(1));
    }

    #[test]
    fn symbolic_exponents_classify_or_reduce_relative_to_the_form() {
        let x = Symbol::new("x");
        let n = Expr::symbol("n");
        let powered = Expr::apply("Power", [Expr::symbol("x"), n.clone()]);
        let doubled_exponent = Expr::mul([Expr::integer(2), n.clone()]);
        let doubled = Expr::apply("Power", [Expr::symbol("x"), doubled_exponent]);
        assert_eq!(binomial_degree(&powered, &x), Some(n));
        assert!(binomial_match_q(&powered, &x));
        assert!(!rational_function_q(&powered, &x));
        let expression = Expr::add([powered.clone(), doubled]);
        assert!(trinomial_q(&expression, &x));
        assert!(trinomial_match_q(&expression, &x));
        assert!(poly_in_form_q(&expression, &powered, &x, Some(2)));
        assert_eq!(
            exponents_in_form(&expression, &powered, &x),
            Some(vec![1, 2])
        );
    }

    #[test]
    fn euclidean_division_uses_exact_symbolic_coefficients() {
        let x = Symbol::new("x");
        let p = Expr::add([Expr::pow(Expr::symbol("x"), 2).unwrap(), Expr::integer(1)]);
        let c = Expr::apply("cos", [Expr::symbol("a")]);
        let q = Expr::add([Expr::symbol("x"), c.clone()]);
        let expected_quotient =
            Expr::add([Expr::symbol("x"), Expr::mul([Expr::integer(-1), c.clone()])]);
        let expected_remainder = Expr::add([Expr::integer(1), Expr::pow(c, 2).unwrap()]);
        assert_eq!(polynomial_quotient(&p, &q, &x), Some(expected_quotient));
        assert_eq!(polynomial_remainder(&p, &q, &x), Some(expected_remainder));
        assert_eq!(polynomial_quotient(&p, &Expr::integer(0), &x), None);
    }

    #[test]
    fn fraction_components_keep_sums_and_separate_negative_powers() {
        let x = Expr::symbol("x");
        let reciprocal = Expr::pow(x.clone(), -1).unwrap();
        let scaled = Expr::mul([Expr::rational(-2, 3).unwrap(), reciprocal.clone()]);
        assert_eq!(numerator(&scaled), Expr::integer(-2));
        assert_eq!(
            denominator(&scaled),
            Expr::mul([Expr::integer(3), x.clone()])
        );
        assert_eq!(
            denominator(&Expr::add([scaled, Expr::integer(1)])),
            Expr::integer(1)
        );
        let half = BigRational::new(1.into(), 2.into());
        let reciprocal_root = Expr::pow_rational(x.clone(), -half.clone()).unwrap();
        assert_eq!(smart_numerator(&reciprocal_root), Expr::integer(1));
        assert_eq!(
            smart_denominator(&reciprocal_root),
            Expr::pow_rational(x, half).unwrap()
        );
    }

    #[test]
    fn piecewise_linearity_recognizes_only_the_rubi_compositions() {
        let x = Symbol::new("x");
        let affine = Expr::add([Expr::integer(3), Expr::symbol("x")]);
        let log_exp = Expr::apply(
            "log",
            [Expr::mul([
                Expr::integer(2),
                Expr::apply("exp", [affine.clone()]),
            ])],
        );
        assert!(piecewise_linear_q(&log_exp, &x));
        assert!(piecewise_linear_q(
            &Expr::arctan(Expr::apply("cot", [affine.clone()])),
            &x
        ));
        assert!(!piecewise_linear_q(
            &Expr::arctan(Expr::apply("sin", [affine])),
            &x
        ));
    }
}
