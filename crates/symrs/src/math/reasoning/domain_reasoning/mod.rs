//! Sound, bounded implications over the existing scalar domain conditions.
//!
//! This module proves only exact local consequences; every unsupported or
//! over-budget query is declined rather than guessed.

use std::collections::BTreeSet;

use crate::DomainCondition;

mod reasoner;
mod trig;

use reasoner::{StepBudget, elimination_priority, implies_condition_with_budget};

/// Maximum number of assumptions accepted by one implication query.
pub const MAX_DOMAIN_REASONING_CONDITIONS: usize = 64;

/// Maximum charged inference and expression visits in one query or reduction.
pub const MAX_DOMAIN_REASONING_STEPS: usize = 512;

const MAX_DOMAIN_REASONING_DEPTH: usize = 64;

/// Result of the bounded domain-condition implication procedure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DomainImplication {
    /// The conclusion follows from the assumptions under the documented rules.
    Implied,
    /// The conclusion was not proved; this includes unsupported and over-budget cases.
    Unknown,
}

/// Tests whether assumptions prove a domain-condition conclusion.
///
/// Supported implications include exact rational facts, exact reuse of a
/// predicate, rational-power domain consequences for the same base,
/// RealPositive(x) implying NonZero(x), nonzero products and nonzero integer
/// powers, the four exact signed cos/sin quarter-shift forms, and exact rational
/// amplitude/phase identities for RealNonnegative and real rational-power
/// base requirements. Phase data must be exact rational and nonnegative transfer
/// requires a positive scalar multiple; all other cases are Unknown.
pub fn implies_condition(
    assumptions: &[DomainCondition],
    conclusion: &DomainCondition,
) -> DomainImplication {
    implies_condition_with_budget(assumptions, conclusion, &mut StepBudget::new())
}

/// Removes conditions that are proved by the other retained conditions.
///
/// The output is structurally sorted and duplicate-free. If more than
/// MAX_DOMAIN_REASONING_CONDITIONS conditions are supplied, they are returned
/// unchanged; if the shared step budget is exhausted, remaining conditions
/// are retained. Thus resource limits can only reduce simplification.
pub fn remove_redundant_conditions(conditions: &[DomainCondition]) -> Vec<DomainCondition> {
    if conditions.len() > MAX_DOMAIN_REASONING_CONDITIONS {
        return conditions.to_vec();
    }

    let mut retained = conditions.iter().cloned().collect::<BTreeSet<_>>();
    let mut candidates = retained.iter().cloned().collect::<Vec<_>>();
    candidates.sort_by_key(elimination_priority);
    let mut budget = StepBudget::new();

    for candidate in candidates {
        if budget.remaining == 0 {
            break;
        }
        if !retained.contains(&candidate) {
            continue;
        }
        let assumptions = retained
            .iter()
            .filter(|condition| *condition != &candidate)
            .cloned()
            .collect::<Vec<_>>();
        if implies_condition_with_budget(&assumptions, &candidate, &mut budget)
            == DomainImplication::Implied
        {
            retained.remove(&candidate);
        }
    }

    retained.into_iter().collect()
}

#[cfg(test)]
mod tests;
