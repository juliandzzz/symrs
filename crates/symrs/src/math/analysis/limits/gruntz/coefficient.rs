//! Real coefficient arithmetic and the conditions on fixed parameters.

use std::cmp::Ordering::{self, Equal, Greater, Less};
use std::collections::BTreeSet;

use num_bigint::BigInt;
use num_rational::BigRational as Q;
use num_traits::{One, Signed, Zero};

use crate::math::{REAL_NONNEGATIVE_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE};
use crate::{
    AssumptionError, Assumptions, DomainCondition, Expr, ExprView, Predicate, PredicateDecision,
    Symbol,
};

use super::{Failure, Result};

pub(super) struct Coefficients {
    facts: Assumptions,
    guards: BTreeSet<DomainCondition>,
}

impl Coefficients {
    pub(super) fn new(
        variable: &Symbol,
        assumptions: &Assumptions,
        conditions: &[DomainCondition],
    ) -> Result<std::result::Result<Self, DomainCondition>> {
        let mut facts = Assumptions::new();
        for (predicate, truth) in assumptions.facts() {
            if predicate
                .operands()
                .iter()
                .all(|operand| !operand.contains_symbol(variable))
            {
                facts
                    .assume(predicate.clone(), truth)
                    .expect("a subset of consistent parameter facts remains consistent");
            }
        }
        let mut context = Self {
            facts,
            guards: BTreeSet::new(),
        };
        for condition in conditions {
            if let DomainCondition::NonZero(argument) = condition {
                if let Err(failure) = context.require_nonzero(argument, variable) {
                    return invalid_domain(failure, condition);
                }
            } else if let Some(predicate) = parameter_predicate(condition, variable) {
                if let Err(failure) = context.add_fact(predicate) {
                    return invalid_domain(failure, condition);
                }
                context.guards.insert(condition.clone());
            }
        }
        Ok(Ok(context))
    }

    pub(super) fn implies(&self, condition: &DomainCondition) -> bool {
        self.guards.contains(condition)
            || self.facts.decide_domain_condition(condition) == PredicateDecision::True
    }

    pub(super) fn restrict(&self, value: Expr) -> Expr {
        value.with_conditions(
            self.guards
                .iter()
                .filter(|condition| match condition {
                    DomainCondition::NonZero(arg) => arg.free_symbols_iter().next().is_some(),
                    DomainCondition::Predicate { args, .. } => args
                        .iter()
                        .any(|arg| arg.free_symbols_iter().next().is_some()),
                })
                .cloned(),
        )
    }

    pub(super) fn nonzero(&self, coefficient: &Expr) -> Result<bool> {
        let coefficient = coefficient.without_conditions();
        if self
            .facts
            .decide(&Predicate::not_equal(coefficient.clone(), Expr::integer(0)))
            == PredicateDecision::True
        {
            return Ok(true);
        }
        Ok(self.sign(&coefficient)? != Equal)
    }

    pub(super) fn sign(&self, coefficient: &Expr) -> Result<Ordering> {
        if let Some(value) = coefficient.as_rational() {
            return Ok(value.cmp(&Q::zero()));
        }
        let coefficient = coefficient.without_conditions();
        for (predicate, sign) in [
            (Predicate::positive(coefficient.clone()), Greater),
            (Predicate::negative(coefficient.clone()), Less),
            (
                Predicate::equal(coefficient.clone(), Expr::integer(0)),
                Equal,
            ),
        ] {
            if self.facts.decide(&predicate) == PredicateDecision::True {
                return Ok(sign);
            }
        }
        match coefficient.view() {
            ExprView::Function {
                function,
                args: [argument],
            } if function.name() == "log" => argument
                .as_rational()
                .map(|value| value.cmp(&Q::one()))
                .ok_or(Failure::Unknown),
            _ => Err(Failure::Unknown),
        }
    }

    fn require_nonzero(
        &mut self,
        argument: &Expr,
        variable: &Symbol,
    ) -> std::result::Result<(), AssumptionError> {
        if !argument.contains_symbol(variable) {
            let argument = argument.without_conditions();
            self.add_fact(Predicate::not_equal(argument.clone(), Expr::integer(0)))?;
            self.guards.insert(DomainCondition::NonZero(argument));
        }
        match argument.view() {
            ExprView::Mul(factors) => {
                for factor in factors {
                    self.require_nonzero(factor, variable)?;
                }
            }
            ExprView::Pow { base, .. } => self.require_nonzero(base, variable)?,
            _ => {}
        }
        Ok(())
    }

    fn add_fact(&mut self, predicate: Predicate) -> std::result::Result<(), AssumptionError> {
        if self.facts.decide(&predicate) != PredicateDecision::True {
            self.facts.assume(predicate, true)?;
        }
        Ok(())
    }
}

fn parameter_predicate(condition: &DomainCondition, variable: &Symbol) -> Option<Predicate> {
    let DomainCondition::Predicate { name, args } = condition else {
        return None;
    };
    let [argument] = args.as_ref() else {
        return None;
    };
    if argument.contains_symbol(variable) {
        return None;
    }
    let argument = argument.without_conditions();
    Some(match name.as_ref() {
        "real.positive" | REAL_POSITIVE_DOMAIN_PREDICATE => Predicate::positive(argument),
        REAL_NONNEGATIVE_DOMAIN_PREDICATE => Predicate::nonnegative(argument),
        "real.negative" => Predicate::negative(argument),
        "real.nonpositive" => Predicate::nonpositive(argument),
        "real.zero" => Predicate::equal(argument, Expr::integer(0)),
        "real.nonzero" => Predicate::not_equal(argument, Expr::integer(0)),
        _ => return None,
    })
}

fn invalid_domain(
    error: AssumptionError,
    condition: &DomainCondition,
) -> Result<std::result::Result<Coefficients, DomainCondition>> {
    match error {
        AssumptionError::Contradiction { .. } => Ok(Err(condition.clone())),
        AssumptionError::ResourceLimit { .. } => Err(Failure::ResourceLimit),
    }
}

pub(super) fn is_zero(coefficient: &Expr) -> bool {
    coefficient.as_rational().is_some_and(Zero::is_zero)
}

fn odd(integer: &BigInt) -> bool {
    !(integer % 2u8).is_zero()
}

pub(super) fn power_in_domain(sign: Ordering, exponent: &Q) -> bool {
    match sign {
        Greater => true,
        Equal => exponent.is_positive(),
        Less => odd(exponent.denom()),
    }
}

pub(super) fn constant_exp(argument: Expr) -> Expr {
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

pub(super) fn constant_log(argument: Expr) -> Expr {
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

pub(super) fn coefficient_power(coefficient: &Expr, exponent: &Q) -> Expr {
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
