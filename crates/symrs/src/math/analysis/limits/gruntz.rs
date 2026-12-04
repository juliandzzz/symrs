use std::cmp::Ordering::{self, Equal, Greater, Less};
use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational as Q;
use num_traits::{One, Signed, Zero};

use crate::math::{
    MAX_DOMAIN_REASONING_CONDITIONS, MAX_DOMAIN_REASONING_STEPS, MAX_TAYLOR_SERIES_POWER_EXPONENT,
    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_NONNEGATIVE_DOMAIN_PREDICATE,
    REAL_POSITIVE_DOMAIN_PREDICATE, REAL_POWER_DOMAIN_PREDICATE,
    REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
};
use crate::{DomainCondition, Expr, ExprView, Symbol};

const MAX_EXPANSION_DEPTH: usize = 64;

pub(super) enum Proof {
    Limit {
        value: Value,
        leading_term: Option<Expr>,
        remainder_order: Option<Expr>,
        expanded_through: usize,
        checked_domain_conditions: Vec<DomainCondition>,
        used_singular_scale: bool,
    },
    NoApproach(DomainCondition),
}

pub(super) enum Value {
    Finite(Expr),
    PositiveInfinity,
    NegativeInfinity,
}

#[derive(Clone, Copy)]
pub(super) enum Failure {
    Unsupported,
    Unknown,
    NeedMoreTerms,
    ResourceLimit,
    OutsideDomain,
}

type Result<T> = std::result::Result<T, Failure>;

pub(super) fn analyze(
    expression: &Expr,
    variable: &Symbol,
    local_sign: i8,
    max_order: usize,
    work: usize,
    conditions: &[DomainCondition],
) -> Result<Proof> {
    let mut has_supported_head = false;
    expression.visit_unique(|node| {
        if let ExprView::Function { function, .. } = node.view() {
            has_supported_head |= matches!(function.name(), "exp" | "log" | "real_power");
        }
    });
    if !has_supported_head {
        return Err(Failure::Unsupported);
    }

    let mut evaluator = Evaluator {
        variable,
        local_sign,
        order: 0,
        used_singular_scale: false,
        work,
    };
    loop {
        match evaluator.prove(expression, conditions) {
            Err(Failure::NeedMoreTerms) if evaluator.order < max_order => {
                evaluator.order = (2 * evaluator.order).max(1).min(max_order);
            }
            result => return result,
        }
    }
}

// Scales are ordered by eventual dominance for t = 1/|h| -> +infinity.
// shortcut: the fastest class is exp(P(t)) for finite sums P of positive powers.
// Nested exp and iterated log growth require a richer scale basis.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ExponentialPhase(BTreeMap<Q, Q>);

impl ExponentialPhase {
    fn insert(&mut self, degree: Q, coefficient: Q) {
        let coefficient = match self.0.remove(&degree) {
            Some(previous) => previous + coefficient,
            None => coefficient,
        };
        if !coefficient.is_zero() {
            self.0.insert(degree, coefficient);
        }
    }
}

impl PartialOrd for ExponentialPhase {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ExponentialPhase {
    fn cmp(&self, other: &Self) -> Ordering {
        let mut left = self.0.iter().rev();
        let mut right = other.0.iter().rev();
        let zero = Q::zero();
        loop {
            let order = match (left.next(), right.next()) {
                (None, None) => return Equal,
                (Some((_, coefficient)), None) => return coefficient.cmp(&zero),
                (None, Some((_, coefficient))) => return zero.cmp(coefficient),
                (Some((a, x)), Some((b, y))) => match a.cmp(b) {
                    Greater => return x.cmp(&zero),
                    Less => return zero.cmp(y),
                    Equal => x.cmp(y),
                },
            };
            if order != Equal {
                return order;
            }
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Scale {
    exponential: ExponentialPhase,
    power: Q,
    logarithm: Q,
}

impl Scale {
    fn power(power: Q) -> Self {
        Self {
            power,
            ..Self::default()
        }
    }

    fn logarithm() -> Self {
        Self {
            logarithm: Q::one(),
            ..Self::default()
        }
    }

    fn product(&self, other: &Self) -> Self {
        let mut exponential = self.exponential.clone();
        for (degree, coefficient) in &other.exponential.0 {
            exponential.insert(degree.clone(), coefficient.clone());
        }
        Self {
            exponential,
            power: &self.power + &other.power,
            logarithm: &self.logarithm + &other.logarithm,
        }
    }

    fn raised(&self, exponent: &Q) -> Self {
        Self {
            exponential: ExponentialPhase(
                self.exponential
                    .0
                    .iter()
                    .filter_map(|(degree, coefficient)| {
                        let value = coefficient * exponent;
                        (!value.is_zero()).then(|| (degree.clone(), value))
                    })
                    .collect(),
            ),
            power: &self.power * exponent,
            logarithm: &self.logarithm * exponent,
        }
    }

    fn expression(&self, t: &Expr) -> Expr {
        let mut factors = Vec::new();
        if !self.exponential.0.is_empty() {
            let phase = self.exponential.0.iter().map(|(degree, coefficient)| {
                Expr::mul([
                    Expr::from_normalized_rational(coefficient.clone()),
                    Expr::pow_rational(t.clone(), degree.clone())
                        .expect("asymptotic parameter is positive"),
                ])
            });
            factors.push(Expr::apply("exp", [Expr::add(phase)]));
        }
        for (base, exponent) in [
            (t.clone(), &self.power),
            (Expr::apply("log", [t.clone()]), &self.logarithm),
        ] {
            if !exponent.is_zero() {
                factors.push(
                    Expr::pow_rational(base, exponent.clone())
                        .expect("asymptotic scale bases are positive"),
                );
            }
        }
        Expr::mul(factors)
    }
}

// Known terms strictly dominate the optional O(scale) remainder. An absent
// remainder means that the represented finite sum is exact.
#[derive(Default)]
struct Jet {
    terms: BTreeMap<Scale, Expr>,
    remainder: Option<Scale>,
}

impl Jet {
    fn term(scale: Scale, coefficient: Expr) -> Self {
        let mut result = Self::default();
        result.insert(scale, coefficient);
        result
    }

    fn constant(coefficient: Expr) -> Self {
        Self::term(Scale::default(), coefficient)
    }

    fn extent(&self) -> Option<&Scale> {
        self.terms
            .last_key_value()
            .map(|(scale, _)| scale)
            .or(self.remainder.as_ref())
    }

    fn leading(&self) -> Result<Option<(&Scale, &Expr)>> {
        match self.terms.last_key_value() {
            None if self.remainder.is_some() => Err(Failure::NeedMoreTerms),
            term => Ok(term),
        }
    }

    fn sign(&self) -> Result<Ordering> {
        match self.leading()? {
            Some((_, coefficient)) => nonzero_sign(coefficient),
            None => Ok(Equal),
        }
    }

    fn truncate(&mut self, bound: Scale) {
        if self.remainder.as_ref().is_none_or(|old| &bound > old) {
            self.terms.retain(|scale, _| scale > &bound);
            self.remainder = Some(bound);
        }
    }

    fn insert(&mut self, scale: Scale, coefficient: Expr) {
        if self.remainder.as_ref().is_some_and(|bound| &scale <= bound) || is_zero(&coefficient) {
            return;
        }
        let coefficient = match self.terms.remove(&scale) {
            Some(previous) => Expr::add([previous, coefficient]),
            None => coefficient,
        };
        if !is_zero(&coefficient) {
            self.terms.insert(scale, coefficient);
        }
    }
}

struct Evaluator<'a> {
    variable: &'a Symbol,
    local_sign: i8,
    order: usize,
    used_singular_scale: bool,
    work: usize,
}

impl Evaluator<'_> {
    fn prove(&mut self, expression: &Expr, conditions: &[DomainCondition]) -> Result<Proof> {
        let mut pending = conditions.iter().cloned().collect::<BTreeSet<_>>();
        let mut checked = BTreeSet::new();
        let mut unresolved = None;
        while let Some(condition) = pending.pop_first() {
            if checked.contains(&condition) {
                continue;
            }
            if checked.len() >= MAX_DOMAIN_REASONING_STEPS {
                return Err(Failure::ResourceLimit);
            }
            let args = match &condition {
                DomainCondition::NonZero(argument) => std::slice::from_ref(argument),
                DomainCondition::Predicate { args, .. } => args.as_ref(),
            };
            for arg in args {
                pending.extend(
                    arg.domain_conditions()
                        .iter()
                        .filter(|c| !checked.contains(*c))
                        .cloned(),
                );
            }
            checked.insert(condition.clone());
            if pending.len() + checked.len() > MAX_DOMAIN_REASONING_CONDITIONS {
                return Err(Failure::ResourceLimit);
            }
            match self.condition_holds(&condition) {
                Ok(true) => {}
                Ok(false) | Err(Failure::OutsideDomain) => return Ok(Proof::NoApproach(condition)),
                Err(Failure::NeedMoreTerms) if unresolved.is_none() => {
                    unresolved = Some(Failure::NeedMoreTerms);
                }
                Err(Failure::Unknown) if !matches!(unresolved, Some(Failure::Unsupported)) => {
                    unresolved = Some(Failure::Unknown);
                }
                Err(Failure::Unknown | Failure::NeedMoreTerms) => {}
                Err(Failure::Unsupported) => unresolved = Some(Failure::Unsupported),
                Err(Failure::ResourceLimit) => return Err(Failure::ResourceLimit),
            }
        }

        if let Some(failure) = unresolved {
            return Err(failure);
        }
        let jet = self.expand(expression, 0)?;
        let one = Scale::default();
        let leading = jet.terms.last_key_value();
        let value = match leading {
            Some((scale, coefficient)) if scale > &one => match nonzero_sign(coefficient)? {
                Greater => Value::PositiveInfinity,
                Less => Value::NegativeInfinity,
                Equal => unreachable!("zero coefficients are omitted"),
            },
            Some((scale, coefficient)) if scale == &one => Value::Finite(coefficient.clone()),
            _ if jet.extent().is_none_or(|scale| scale < &one) => Value::Finite(Expr::integer(0)),
            _ => return Err(Failure::NeedMoreTerms),
        };
        let t = Expr::symbol(self.variable.name());
        Ok(Proof::Limit {
            value,
            leading_term: leading
                .map(|(scale, coefficient)| Expr::mul([coefficient.clone(), scale.expression(&t)])),
            remainder_order: jet
                .terms
                .keys()
                .rev()
                .nth(1)
                .or(jet.remainder.as_ref())
                .map(|scale| scale.expression(&t)),
            expanded_through: self.order,
            checked_domain_conditions: checked.into_iter().collect(),
            used_singular_scale: self.used_singular_scale,
        })
    }

    fn condition_holds(&mut self, condition: &DomainCondition) -> Result<bool> {
        match condition {
            DomainCondition::NonZero(argument) => Ok(self.expand(argument, 0)?.sign()? != Equal),
            DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
                (REAL_POSITIVE_DOMAIN_PREDICATE, [base]) => {
                    Ok(self.expand(base, 0)?.sign()? == Greater)
                }
                (REAL_POWER_DOMAIN_PREDICATE, [base, exponent]) => {
                    self.expand(exponent, 0)?;
                    Ok(self.expand(base, 0)?.sign()? == Greater)
                }
                (
                    REAL_NONNEGATIVE_DOMAIN_PREDICATE | RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
                    [base],
                ) => Ok(self.expand(base, 0)?.sign()? != Less),
                (REAL_RATIONAL_POWER_DOMAIN_PREDICATE, [base, exponent]) => {
                    let exponent = exponent.as_rational().ok_or(Failure::Unsupported)?;
                    Ok(power_in_domain(self.expand(base, 0)?.sign()?, exponent))
                }
                _ => Err(Failure::Unsupported),
            },
        }
    }

    fn spend(&mut self, cost: usize) -> Result<()> {
        self.work = self.work.checked_sub(cost).ok_or(Failure::ResourceLimit)?;
        Ok(())
    }

    fn expand(&mut self, expression: &Expr, depth: usize) -> Result<Jet> {
        if depth == MAX_EXPANSION_DEPTH {
            return Err(Failure::ResourceLimit);
        }
        self.spend(1)?;
        let next = depth + 1;
        match expression.view() {
            ExprView::Rational(coefficient) => Ok(Jet::constant(Expr::from_normalized_rational(
                coefficient.clone(),
            ))),
            ExprView::Symbol(symbol) if symbol == self.variable => Ok(Jet::term(
                Scale::power(-Q::one()),
                Expr::integer(self.local_sign),
            )),
            ExprView::Add(terms) => {
                let mut sum = Jet::default();
                for term in terms {
                    let term = self.expand(term, next)?;
                    self.add(&mut sum, term)?;
                }
                Ok(sum)
            }
            ExprView::Mul(factors) => {
                let mut product = Jet::constant(Expr::integer(1));
                for factor in factors {
                    let factor = self.expand(factor, next)?;
                    product = self.multiply(&product, &factor)?;
                }
                Ok(product)
            }
            ExprView::Pow { base, exponent } => {
                let base = self.expand(base, next)?;
                self.power(base, &Q::from_integer(exponent.clone()))
            }
            ExprView::RationalPow { base, exponent } => {
                let base = self.expand(base, next)?;
                self.power(base, exponent)
            }
            ExprView::Function { function, args } => match (function.name(), args) {
                ("exp", [argument]) => {
                    let argument = self.expand(argument, next)?;
                    self.exp(argument)
                }
                ("log", [argument]) => {
                    let argument = self.expand(argument, next)?;
                    self.log(argument)
                }
                ("real_power", [base, exponent]) => {
                    let base = self.expand(base, next)?;
                    let log = self.log(base)?;
                    let exponent = self.expand(exponent, next)?;
                    let argument = self.multiply(&log, &exponent)?;
                    self.exp(argument)
                }
                _ => Err(Failure::Unsupported),
            },
            ExprView::Symbol(_) => Err(Failure::Unsupported),
        }
    }

    fn add(&mut self, sum: &mut Jet, other: Jet) -> Result<()> {
        if let Some(remainder) = other.remainder {
            sum.truncate(remainder);
        }
        for (scale, coefficient) in other.terms {
            self.spend(coefficient.node_count())?;
            sum.insert(scale, coefficient);
        }
        Ok(())
    }

    fn multiply(&mut self, left: &Jet, right: &Jet) -> Result<Jet> {
        let mut product = Jet::default();
        let (Some(left_extent), Some(right_extent)) = (left.extent(), right.extent()) else {
            return Ok(product);
        };
        if let Some(remainder) = &left.remainder {
            product.truncate(remainder.product(right_extent));
        }
        if let Some(remainder) = &right.remainder {
            product.truncate(remainder.product(left_extent));
        }
        for (left_scale, left_coefficient) in &left.terms {
            for (right_scale, right_coefficient) in &right.terms {
                self.spend(
                    left_coefficient.node_count()
                        + right_coefficient.node_count()
                        + left_scale.exponential.0.len()
                        + right_scale.exponential.0.len(),
                )?;
                product.insert(
                    left_scale.product(right_scale),
                    Expr::mul([left_coefficient.clone(), right_coefficient.clone()]),
                );
            }
        }
        Ok(product)
    }

    fn relative_tail(&mut self, tail: &Jet, scale: &Scale, coefficient: &Expr) -> Result<Jet> {
        let inverse = -Q::one();
        self.multiply(
            tail,
            &Jet::term(
                scale.raised(&inverse),
                coefficient_power(coefficient, &inverse),
            ),
        )
    }

    fn power(&mut self, mut base: Jet, exponent: &Q) -> Result<Jet> {
        if exponent.numer().abs() > BigInt::from(MAX_TAYLOR_SERIES_POWER_EXPONENT) {
            return Err(Failure::ResourceLimit);
        }
        let sign = base.sign()?;
        if sign == Equal {
            return if exponent.is_positive() {
                Ok(base)
            } else {
                Err(Failure::OutsideDomain)
            };
        };
        if !power_in_domain(sign, exponent) {
            return Err(Failure::OutsideDomain);
        }
        let (scale, coefficient) = base
            .terms
            .pop_last()
            .expect("nonzero base has a leading term");
        let relative = self.relative_tail(&base, &scale, &coefficient)?;
        let factor = Jet::term(
            scale.raised(exponent),
            coefficient_power(&coefficient, exponent),
        );
        let series = self.taylor(&relative, Taylor::Binomial(exponent))?;
        self.multiply(&factor, &series)
    }

    fn exp(&mut self, mut argument: Jet) -> Result<Jet> {
        let one = Scale::default();
        if argument
            .remainder
            .as_ref()
            .is_some_and(|bound| bound >= &one)
        {
            return Err(Failure::NeedMoreTerms);
        }
        let significant = argument.terms.split_off(&one);
        let mut scale = Scale::default();
        let mut coefficient = Expr::integer(1);
        for (growth, value) in significant {
            if growth == one {
                coefficient = constant_exp(value);
            } else if growth.exponential.0.is_empty()
                && growth.power.is_positive()
                && growth.logarithm.is_zero()
            {
                let coefficient = value.as_rational().ok_or(Failure::Unsupported)?.clone();
                scale.exponential.insert(growth.power, coefficient);
            } else if growth == Scale::logarithm() {
                scale.power = value.as_rational().ok_or(Failure::Unsupported)?.clone();
            } else {
                return Err(Failure::Unsupported);
            }
        }
        self.used_singular_scale |= scale != one;
        let series = self.taylor(&argument, Taylor::Exp)?;
        self.multiply(&Jet::term(scale, coefficient), &series)
    }

    fn log(&mut self, mut argument: Jet) -> Result<Jet> {
        if argument.sign()? != Greater {
            return Err(Failure::OutsideDomain);
        }
        let (scale, coefficient) = argument
            .terms
            .pop_last()
            .expect("positive argument has a leading term");
        self.used_singular_scale |= scale != Scale::default();
        if !scale.logarithm.is_zero() {
            return Err(Failure::Unsupported);
        }
        let relative = self.relative_tail(&argument, &scale, &coefficient)?;
        let mut series = self.taylor(&relative, Taylor::Log1p)?;
        for (degree, coefficient) in scale.exponential.0 {
            series.insert(
                Scale::power(degree),
                Expr::from_normalized_rational(coefficient),
            );
        }
        series.insert(
            Scale::logarithm(),
            Expr::from_normalized_rational(scale.power),
        );
        series.insert(Scale::default(), constant_log(coefficient));
        Ok(series)
    }

    fn taylor(&mut self, correction: &Jet, function: Taylor<'_>) -> Result<Jet> {
        let mut coefficient = Q::one();
        let unit = || Jet::constant(Expr::integer(1));
        let mut series = if matches!(function, Taylor::Log1p) {
            Jet::default()
        } else {
            unit()
        };
        let Some(extent) = correction.extent() else {
            return Ok(series);
        };
        assert!(
            extent < &Scale::default(),
            "analytic correction must vanish"
        );
        let mut power = unit();
        for k in 1..=self.order + 1 {
            let n = Q::from_integer(k.into());
            coefficient = match function {
                Taylor::Exp => coefficient / &n,
                Taylor::Log1p => {
                    Q::from_integer(if k % 2 == 0 { (-1).into() } else { 1.into() }) / &n
                }
                Taylor::Binomial(exponent) => coefficient * (exponent + (Q::one() - &n)) / &n,
            };
            if coefficient.is_zero() {
                break;
            }
            if k > self.order {
                // It is cheaper to prune before multiplying by another correction.
                series.truncate(extent.raised(&n));
                break;
            }
            power = self.multiply(&power, correction)?;
            let term = self.multiply(
                &power,
                &Jet::constant(Expr::from_normalized_rational(coefficient.clone())),
            )?;
            self.add(&mut series, term)?;
        }
        Ok(series)
    }
}

enum Taylor<'a> {
    Exp,
    Log1p,
    Binomial(&'a Q),
}

fn is_zero(coefficient: &Expr) -> bool {
    coefficient.as_rational().is_some_and(Zero::is_zero)
}

fn odd(integer: &BigInt) -> bool {
    !(integer % 2u8).is_zero()
}

fn power_in_domain(sign: Ordering, exponent: &Q) -> bool {
    match sign {
        Greater => true,
        Equal => exponent.is_positive(),
        Less => odd(exponent.denom()),
    }
}

fn constant_exp(argument: Expr) -> Expr {
    if is_zero(&argument) {
        Expr::integer(1)
    } else {
        match argument.view() {
            ExprView::Function {
                function,
                args: [inner],
            } if function.name() == "log" => inner.clone(),
            _ => Expr::apply("exp", [argument]),
        }
    }
}

fn constant_log(argument: Expr) -> Expr {
    if argument.as_rational().is_some_and(One::is_one) {
        Expr::integer(0)
    } else {
        match argument.view() {
            ExprView::Function {
                function,
                args: [inner],
            } if function.name() == "exp" => inner.clone(),
            _ => Expr::apply("log", [argument]),
        }
    }
}

fn coefficient_power(coefficient: &Expr, exponent: &Q) -> Expr {
    if let ExprView::Function {
        function,
        args: [argument],
    } = coefficient.view()
        && function.name() == "exp"
    {
        return constant_exp(Expr::mul([
            Expr::from_normalized_rational(exponent.clone()),
            argument.clone(),
        ]));
    }
    Expr::pow_rational(coefficient.clone(), exponent.clone())
        .expect("coefficient power domain was proved")
}

fn nonzero_sign(coefficient: &Expr) -> Result<Ordering> {
    match coefficient_sign(coefficient)? {
        Equal => Err(Failure::Unknown),
        sign => Ok(sign),
    }
}

fn coefficient_sign(coefficient: &Expr) -> Result<Ordering> {
    match coefficient.view() {
        ExprView::Rational(value) => Ok(value.cmp(&Q::zero())),
        ExprView::Function { function, .. } if function.name() == "exp" => Ok(Greater),
        ExprView::Function {
            function,
            args: [argument],
        } if function.name() == "log" => argument
            .as_rational()
            .map(|value| value.cmp(&Q::one()))
            .ok_or(Failure::Unknown),
        ExprView::Mul(factors) => {
            let mut sign = Greater;
            for factor in factors {
                match coefficient_sign(factor)? {
                    Greater => {}
                    Less => sign = sign.reverse(),
                    Equal => return Ok(Equal),
                }
            }
            Ok(sign)
        }
        ExprView::Add(terms) => {
            let mut sign = Equal;
            for term in terms {
                let next = coefficient_sign(term)?;
                if sign == Equal {
                    sign = next;
                } else if next != Equal && next != sign {
                    return Err(Failure::Unknown);
                }
            }
            Ok(sign)
        }
        ExprView::Pow { base, exponent } => powered_sign(base, exponent),
        ExprView::RationalPow { base, exponent } => powered_sign(base, exponent.numer()),
        _ => unreachable!("only exact real constants enter the coefficient algebra"),
    }
}

fn powered_sign(base: &Expr, exponent: &BigInt) -> Result<Ordering> {
    Ok(match coefficient_sign(base)? {
        Less if !odd(exponent) => Greater,
        sign => sign,
    })
}
