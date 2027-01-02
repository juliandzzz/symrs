//! Bounded bidirectional search for a common reduct, modulo alpha equivalence.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ops::ControlFlow;

use crate::{Budget, LogicError, LogicLimits};

use super::binding::{AlphaToken, alpha_key};
use super::reduction::{LambdaRules, LambdaStep, contraction, visit_redexes};
use super::syntax::LambdaTerm;

/// The outcome of a bounded common-reduct search.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Joinability {
    /// Both paths end at terms alpha-equivalent to `common_reduct`.
    Joined {
        common_reduct: LambdaTerm,
        left: Vec<LambdaStep>,
        right: Vec<LambdaStep>,
    },
    /// No witness was found within the contraction bound. This is not a
    /// proof of nonjoinability.
    NotFoundWithinBound,
}

/// Explores all contextual reductions up to `max_contractions` from each
/// input, including redexes under abstractions and under arguments. The
/// endpoints are compared modulo alpha equivalence, even at bound zero.
///
/// # Errors
/// Returns a limit error if the resource budget runs out before a witness or
/// completion of the bounded search.
pub fn joinability(
    left: &LambdaTerm,
    right: &LambdaTerm,
    rules: LambdaRules,
    max_contractions: usize,
    limits: &LogicLimits,
) -> Result<Joinability, LogicError> {
    let budget = &mut Budget::new(limits);
    left.check(budget)?;
    right.check(budget)?;
    let left_key = alpha_key(left, budget)?;
    let right_key = alpha_key(right, budget)?;
    if left_key == right_key {
        return Ok(Joinability::Joined {
            common_reduct: left.clone(),
            left: vec![],
            right: vec![],
        });
    }

    let mut left = Search::new(left.clone(), left_key);
    let mut right = Search::new(right.clone(), right_key);
    while left.has_work(max_contractions) || right.has_work(max_contractions) {
        if let Some((l, r)) = left.expand(&right, rules, max_contractions, budget)? {
            return left.witness(&right, l, r, budget);
        }
        if let Some((r, l)) = right.expand(&left, rules, max_contractions, budget)? {
            return left.witness(&right, l, r, budget);
        }
    }
    Ok(Joinability::NotFoundWithinBound)
}

struct Search {
    pending: usize,
    seen: HashMap<Vec<AlphaToken>, usize>,
    states: Vec<State>,
}

struct State {
    term: LambdaTerm,
    distance: usize,
    previous: Option<(usize, LambdaStep)>,
}

impl Search {
    fn new(term: LambdaTerm, key: Vec<AlphaToken>) -> Self {
        Self {
            pending: 0,
            seen: HashMap::from([(key, 0)]),
            states: vec![State {
                term,
                distance: 0,
                previous: None,
            }],
        }
    }

    fn has_work(&self, max_contractions: usize) -> bool {
        self.states
            .get(self.pending)
            .is_some_and(|state| state.distance < max_contractions)
    }

    fn expand(
        &mut self,
        other: &Self,
        rules: LambdaRules,
        max_contractions: usize,
        budget: &mut Budget,
    ) -> Result<Option<(usize, usize)>, LogicError> {
        if !self.has_work(max_contractions) {
            return Ok(None);
        }
        let parent = self.pending;
        self.pending += 1;
        let distance = self.states[parent].distance + 1;
        let term = self.states[parent].term.clone();
        let result = visit_redexes(
            &term,
            rules,
            &mut Vec::new(),
            budget,
            &mut |rule, position, budget| {
                let step = contraction(&term, rule, position, budget)?;
                let key = alpha_key(&step.result, budget)?;
                let partner = other.seen.get(&key).copied();
                let Entry::Vacant(slot) = self.seen.entry(key) else {
                    return Ok(ControlFlow::Continue(()));
                };
                let id = self.states.len();
                budget.nodes(id.saturating_add(1))?;
                slot.insert(id);
                self.states.push(State {
                    term: step.result.clone(),
                    distance,
                    previous: Some((parent, step)),
                });
                Ok(match partner {
                    Some(partner) => ControlFlow::Break((id, partner)),
                    None => ControlFlow::Continue(()),
                })
            },
        )?;
        Ok(result.break_value())
    }

    fn path(&self, mut id: usize, budget: &mut Budget) -> Result<Vec<LambdaStep>, LogicError> {
        let mut path = Vec::new();
        while let Some((parent, step)) = &self.states[id].previous {
            budget.tick()?;
            budget.charge(step.position.len())?;
            path.push(step.clone());
            id = *parent;
        }
        path.reverse();
        Ok(path)
    }

    fn witness(
        &self,
        right: &Self,
        left_id: usize,
        right_id: usize,
        budget: &mut Budget,
    ) -> Result<Joinability, LogicError> {
        Ok(Joinability::Joined {
            common_reduct: self.states[left_id].term.clone(),
            left: self.path(left_id, budget)?,
            right: right.path(right_id, budget)?,
        })
    }
}
