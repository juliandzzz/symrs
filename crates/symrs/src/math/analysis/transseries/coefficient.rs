//! Real coefficient arithmetic and the conditions on fixed parameters.

use std::cmp::Ordering::{self, Equal, Greater, Less};
use std::collections::BTreeSet;

use num_bigint::BigInt;
use num_rational::BigRational as Q;
use num_traits::{One, Signed, Zero};

use crate::math::{
    AssumptionError, PredicateDecision, REAL_NONNEGATIVE_DOMAIN_PREDICATE,
    REAL_POSITIVE_DOMAIN_PREDICATE,
};
use crate::{Assumptions, DomainCondition, Expr, ExprView, Predicate, Symbol};

use super::{Failure, Result};

/// Parameter facts can be reused after changing the approach coordinate.
pub(in crate::math::analysis) fn parameter_facts(
    variable: &Symbol,
    assumptions: &Assumptions,
) -> Assumptions {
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
    facts
}

pub(in crate::math::analysis) struct Coefficients {
    facts: Assumptions,
    guards: BTreeSet<DomainCondition>,
}

impl Coefficients {
    pub(in crate::math::analysis) fn new(
        variable: &Symbol,
        assumptions: &Assumptions,
        conditions: &[DomainCondition],
    ) -> Result<std::result::Result<Self, DomainCondition>> {
        let facts = parameter_facts(variable, assumptions);
        let mut context = Self {
            facts,
            guards: BTreeSet::new(),
        };
        for condition in conditions {
            if let DomainCondition::NonZero(argument) = condition {
                if context.require_nonzero(argument, variable).is_err() {
                    return Ok(Err(condition.clone()));
                }
            } else if let Some(predicate) = parameter_predicate(condition, variable) {
                if context.add_fact(predicate).is_err() {
                    return Ok(Err(condition.clone()));
                }
                context.guards.insert(condition.clone());
            }
        }
        Ok(Ok(context))
    }

    pub(in crate::math::analysis) fn implies(&self, condition: &DomainCondition) -> bool {
        self.guards.contains(condition)
            || self.facts.decide_domain_condition(condition) == PredicateDecision::True
    }

    pub(in crate::math::analysis) fn restrict(&self, value: Expr) -> Expr {
        let value = if value.domain_conditions().is_empty() {
            value
        } else {
            let conditions = crate::math::remove_redundant_conditions(value.domain_conditions());
            value.without_conditions().with_conditions(conditions)
        };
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

    pub(in crate::math::analysis) fn nonzero(&self, coefficient: &Expr) -> Result<bool> {
        if let Some(q) = coefficient.as_rational() {
            return Ok(!q.is_zero());
        }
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

    pub(in crate::math::analysis) fn sign(&self, coefficient: &Expr) -> Result<Ordering> {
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

pub(in crate::math::analysis) fn is_zero(coefficient: &Expr) -> bool {
    coefficient.as_rational().is_some_and(Zero::is_zero)
}

fn odd(integer: &BigInt) -> bool {
    !(integer % 2u8).is_zero()
}

pub(in crate::math::analysis) fn power_in_domain(sign: Ordering, exponent: &Q) -> bool {
    match sign {
        Greater => true,
        Equal => exponent.is_positive(),
        Less => odd(exponent.denom()),
    }
}

pub(in crate::math::analysis) fn constant_exp(argument: Expr) -> Expr {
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

pub(in crate::math::analysis) fn constant_log(argument: Expr) -> Expr {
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

pub(in crate::math::analysis) fn coefficient_power(coefficient: &Expr, exponent: &Q) -> Expr {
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
