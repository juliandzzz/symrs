//! Compile source restrictions as additional shared roots, even for value
//! expressions that simplify away (notably x / x).

use crate::math::{
    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_ARCCOSH_DOMAIN_PREDICATE,
    REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE, REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE,
    REAL_POSITIVE_DOMAIN_PREDICATE, REAL_POWER_DOMAIN_PREDICATE,
    REAL_RATIONAL_POWER_DOMAIN_PREDICATE, SYMBOL_ASSUMPTION_DOMAIN_PREDICATE, SymbolAssumptionKind,
    decode_symbol_assumption_code,
};
use crate::{DomainCondition, Expr};
use num_traits::{Signed, ToPrimitive};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug)]
pub(super) enum Guard {
    Sign(SymbolAssumptionKind, bool),
    AtLeastOne,
    Inside,
    Outside,
}

pub(super) fn append(expressions: &mut Vec<Expr>) -> Result<Vec<Guard>, String> {
    let conditions: BTreeSet<_> = expressions
        .iter()
        .flat_map(Expr::domain_conditions)
        .cloned()
        .collect();
    let mut guards = Vec::with_capacity(conditions.len());
    for condition in &conditions {
        let (guard, value) = match condition {
            DomainCondition::NonZero(x) => (Guard::Sign(SymbolAssumptionKind::NonZero, true), x),
            DomainCondition::Predicate { name, args } => parse(name, args)?,
        };
        expressions.push(value.clone());
        guards.push(guard);
    }
    Ok(guards)
}

fn parse<'a>(name: &str, args: &'a [Expr]) -> Result<(Guard, &'a Expr), String> {
    use SymbolAssumptionKind::*;
    let positive = Guard::Sign(Positive, true);
    Ok(match (name, args) {
        (REAL_POSITIVE_DOMAIN_PREDICATE, [x]) | (REAL_POWER_DOMAIN_PREDICATE, [x, _]) => {
            (positive, x)
        }
        (RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, [x]) => (Guard::Sign(NonNegative, true), x),
        (REAL_ARCCOSH_DOMAIN_PREDICATE, [x]) => (Guard::AtLeastOne, x),
        (REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE, [x]) => (Guard::Inside, x),
        (REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE, [x]) => (Guard::Outside, x),
        (REAL_RATIONAL_POWER_DOMAIN_PREDICATE, [x, e]) => {
            let e = e.as_rational().ok_or("expected exact rational exponent")?;
            let kind = match (e.denom().bit(0), e.is_positive()) {
                (true, true) => Real,
                (true, false) => NonZero,
                (false, true) => NonNegative,
                (false, false) => Positive,
            };
            (Guard::Sign(kind, true), x)
        }
        (SYMBOL_ASSUMPTION_DOMAIN_PREDICATE, [x, code]) => {
            let (kind, truth) = code
                .as_rational()
                .filter(|r| r.is_integer())
                .and_then(|r| r.to_usize())
                .and_then(decode_symbol_assumption_code)
                .ok_or("invalid stage assumption")?;
            (Guard::Sign(kind, truth), x)
        }
        _ => return Err(format!("unsupported stage predicate {name}")),
    })
}

impl Guard {
    pub(super) fn accepts(self, x: f64) -> bool {
        use SymbolAssumptionKind::*;
        match self {
            Self::Sign(kind, truth) => {
                truth
                    == match kind {
                        Real => true,
                        Positive => x > 0.0,
                        Negative => x < 0.0,
                        NonPositive => x <= 0.0,
                        NonNegative => x >= 0.0,
                        NonZero => x != 0.0,
                        Integer => x.trunc() == x,
                    }
            }
            Self::AtLeastOne => x >= 1.0,
            Self::Inside => x.abs() < 1.0,
            Self::Outside => x.abs() > 1.0,
        }
    }
}
