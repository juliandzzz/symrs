//! Exact continuity proofs on open real domains at rational targets.

use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed};

use crate::math::{
    MAX_DOMAIN_REASONING_CONDITIONS, MAX_TAYLOR_SERIES_POWER_EXPONENT,
    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE,
    REAL_POWER_DOMAIN_PREDICATE, REAL_RATIONAL_POWER_DOMAIN_PREDICATE, is_exact_negative,
    is_exact_positive,
};
use crate::{DomainCondition, Expr, ExprView, PredicateDecision, Symbol};

use super::domain::expression_domain_conditions;
use super::{
    LimitCertificateEvidence, LimitTarget, RationalContinuityDomainCheck, RationalContinuityHead,
};

pub(super) fn certify_rational_continuity(
    expression: &Expr,
    variable: &Symbol,
    target: &LimitTarget,
) -> Option<(Expr, LimitCertificateEvidence)> {
    let LimitTarget::AtRational { point, .. } = target else {
        return None;
    };
    let conditions = expression_domain_conditions(expression);
    if conditions.len() > MAX_DOMAIN_REASONING_CONDITIONS {
        return None;
    }

    let mut continuity = Continuity {
        variable,
        point: Expr::from_normalized_rational(point.clone()),
        values: HashMap::new(),
    };
    let value = continuity.value(expression)?;
    for condition in &conditions {
        continuity.check(condition)?;
    }
    let evidence = continuity
        .elementary_evidence(expression)
        .unwrap_or_else(
            || LimitCertificateEvidence::CompositionContinuityAtRationalPoint {
                expression: expression.clone(),
                variable: variable.clone(),
                checked_domain_conditions: conditions.into_iter().collect(),
            },
        );
    Some((value, evidence))
}

struct Continuity<'a> {
    variable: &'a Symbol,
    point: Expr,
    values: HashMap<Expr, Expr>,
}

impl Continuity<'_> {
    fn value(&mut self, expression: &Expr) -> Option<Expr> {
        if let Some(value) = self.values.get(expression) {
            return Some(value.clone());
        }
        let value = match expression.view() {
            ExprView::Rational(rational) => Expr::from_normalized_rational(rational.clone()),
            ExprView::Symbol(symbol) if symbol == self.variable => self.point.clone(),
            ExprView::Add(terms) => Expr::add(self.values(terms)?),
            ExprView::Mul(factors) => Expr::mul(self.values(factors)?),
            ExprView::Pow { base, exponent } => {
                let base = self.value(base)?;
                if !bounded_power(exponent) || (!exponent.is_positive() && !nonzero(&base)) {
                    return None;
                }
                Expr::pow(base, exponent.clone()).expect("integer power has a proved real domain")
            }
            ExprView::RationalPow { base, exponent } => self.rational_power(base, exponent)?,
            ExprView::Function { function, args } => self.function(function.name(), args)?,
            ExprView::Symbol(_) => return None,
        };
        // Exact sign reasoning must not use a generated guard as evidence for itself.
        let value = value.without_conditions();
        self.values.insert(expression.clone(), value.clone());
        Some(value)
    }

    fn values(&mut self, expressions: &[Expr]) -> Option<Vec<Expr>> {
        expressions
            .iter()
            .map(|expression| self.value(expression))
            .collect()
    }

    fn rational_power(&mut self, base: &Expr, exponent: &BigRational) -> Option<Expr> {
        if !bounded_power(exponent.numer()) {
            return None;
        }
        let base = self.value(base)?;
        positive(&base).then(|| {
            Expr::pow_rational(base, exponent.clone())
                .expect("strictly positive base has a real rational power")
        })
    }

    fn function(&mut self, name: &str, args: &[Expr]) -> Option<Expr> {
        let argument = match (name, args) {
            ("exp" | "sin" | "cos" | "log", [argument]) => self.value(argument)?,
            ("sqrt" | "Sqrt", [base]) => {
                return self.rational_power(base, &BigRational::new(1.into(), 2.into()));
            }
            ("real_power", [base, exponent]) => {
                return self.rational_power(base, exponent.as_rational()?);
            }
            _ => return None,
        };
        match name {
            "log" if !positive(&argument) => None,
            "log" if argument.as_rational().is_some_and(One::is_one) => Some(Expr::integer(0)),
            "sin" if argument.is_zero() => Some(Expr::integer(0)),
            "exp" | "cos" if argument.is_zero() => Some(Expr::integer(1)),
            _ => Some(Expr::apply(name, [argument])),
        }
    }

    fn check(&mut self, condition: &DomainCondition) -> Option<()> {
        // Only strict pointwise facts transfer through continuity to an open neighborhood.
        let valid = match condition {
            DomainCondition::NonZero(argument) => nonzero(&self.value(argument)?),
            DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
                (
                    REAL_POSITIVE_DOMAIN_PREDICATE | RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
                    [base],
                ) => positive(&self.value(base)?),
                (
                    REAL_POWER_DOMAIN_PREDICATE | REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
                    [base, exponent],
                ) if exponent.as_rational().is_some() => positive(&self.value(base)?),
                _ => false,
            },
        };
        valid.then_some(())
    }

    fn elementary_evidence(&self, expression: &Expr) -> Option<LimitCertificateEvidence> {
        if !expression.domain_conditions().is_empty() {
            return None;
        }
        let ExprView::Function {
            function,
            args: [argument],
        } = expression.view()
        else {
            return None;
        };
        if !matches!(argument.view(), ExprView::Symbol(_) | ExprView::Rational(_)) {
            return None;
        }
        let value = self.values.get(argument)?.as_rational()?.clone();
        let (head, domain_check) = match function.name() {
            "exp" => (
                RationalContinuityHead::Exponential,
                RationalContinuityDomainCheck::ExponentialArgumentIsReal { value },
            ),
            "log" => (
                RationalContinuityHead::NaturalLogarithm,
                RationalContinuityDomainCheck::LogarithmArgumentIsStrictlyPositive { value },
            ),
            _ => return None,
        };
        Some(LimitCertificateEvidence::ContinuityAtRationalPoint {
            head,
            argument: argument.clone(),
            domain_check,
        })
    }
}

fn bounded_power(exponent: &BigInt) -> bool {
    exponent.abs() <= BigInt::from(MAX_TAYLOR_SERIES_POWER_EXPONENT)
}

fn positive(value: &Expr) -> bool {
    is_exact_positive(value) == PredicateDecision::True
}

fn nonzero(value: &Expr) -> bool {
    positive(value) || is_exact_negative(value) == PredicateDecision::True
}
