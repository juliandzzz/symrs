//! Bounded Knuth–Bendix completion under an exact reduction order.

use std::collections::VecDeque;
use std::ops::ControlFlow;

use super::{ReductionOrder, Rule, Signature, Term, equal, normalize_with, visit_overlaps};
use crate::{Budget, LogicError, LogicLimits};

/// The result of completing a finite set of equations under a fixed order.
#[derive(Debug)]
#[non_exhaustive]
pub enum CompletionOutcome {
    /// A terminating, confluent, interreduced system presenting the input equations.
    Convergent(Vec<Rule>),
    /// Completion could not make further progress. The two sides of this remaining
    /// equation are in normal form under the current rules and incomparable under
    /// the supplied order. This does not rule out a different completion strategy.
    Unorientable { left: Term, right: Term },
}

/// Attempts deterministic Knuth–Bendix completion under `order`.
///
/// Among orientable critical pairs, the pair with the fewest combined symbols
/// after normalization is selected first, with ties broken by traversal order.
///
/// A convergent result is certified by decreasing rules and a full scan of their
/// critical pairs, each of which reduces to a common term. The inference steps
/// preserve the equational theory of the input.
///
/// # Errors
///
/// Returns [`LogicError::InvalidInput`] for an inconsistent signature or an
/// order inadmissible on that signature, and [`LogicError::LimitExceeded`] when
/// resource limits prevent completion.
pub fn complete(
    equations: &[(Term, Term)],
    order: &ReductionOrder,
    limits: &LogicLimits,
) -> Result<CompletionOutcome, LogicError> {
    let mut budget = Budget::new(limits);
    budget.nodes(equations.len())?;
    let mut signature = Signature::default();
    for (left, right) in equations {
        signature.check(left, &mut budget)?;
        signature.check(right, &mut budget)?;
    }
    order.validate_signature(&signature, &mut budget)?;
    Completion {
        rules: Vec::new(),
        pending: VecDeque::new(),
        order,
        budget,
    }
    .run(equations)
}

struct Completion<'a> {
    rules: Vec<Rule>,
    pending: VecDeque<(Term, Term)>,
    order: &'a ReductionOrder,
    budget: Budget,
}

impl Completion<'_> {
    fn run(mut self, equations: &[(Term, Term)]) -> Result<CompletionOutcome, LogicError> {
        for (left, right) in equations {
            self.process_equation(left, right)?;
        }
        let overlap = loop {
            self.retry_pending()?;
            match self.select_overlap()? {
                Simplified::Oriented(rule) => self.adjoin(rule)?,
                Simplified::Joined => break None,
                Simplified::Unorientable(left, right) => break Some((left, right)),
            }
        };
        Ok(match self.pending.pop_front().or(overlap) {
            Some((left, right)) => CompletionOutcome::Unorientable { left, right },
            None => CompletionOutcome::Convergent(self.rules),
        })
    }

    fn retry_pending(&mut self) -> Result<(), LogicError> {
        loop {
            let mut changed = false;
            for _ in 0..self.pending.len() {
                let (left, right) = self
                    .pending
                    .pop_front()
                    .expect("one obligation per iteration");
                changed |= self.process_equation(&left, &right)?;
            }
            if !changed {
                return Ok(());
            }
        }
    }

    fn process_equation(&mut self, left: &Term, right: &Term) -> Result<bool, LogicError> {
        match simplify(left, right, &self.rules, self.order, &mut self.budget)? {
            Simplified::Joined => Ok(false),
            Simplified::Unorientable(left, right) => {
                self.defer(left, right)?;
                Ok(false)
            }
            Simplified::Oriented(rule) => {
                self.adjoin(rule)?;
                Ok(true)
            }
        }
    }

    fn select_overlap(&mut self) -> Result<Simplified, LogicError> {
        let mut next = Simplified::Joined;
        let mut smallest = None;
        let _ = visit_overlaps(&self.rules, &mut self.budget, |pair, budget| {
            let simplified = simplify(&pair.left, &pair.right, &self.rules, self.order, budget)?;
            match simplified {
                Simplified::Oriented(ref rule) => {
                    let size =
                        symbol_count(rule.lhs(), budget)? + symbol_count(rule.rhs(), budget)?;
                    if smallest.is_none_or(|previous| size < previous) {
                        smallest = Some(size);
                        next = simplified;
                    }
                }
                Simplified::Unorientable(..) if matches!(next, Simplified::Joined) => {
                    budget.tick()?;
                    next = simplified;
                }
                _ => {}
            }
            Ok(ControlFlow::Continue(()))
        })?;
        Ok(next)
    }

    fn adjoin(&mut self, rule: Rule) -> Result<(), LogicError> {
        self.budget.nodes(self.rules.len() + 1)?;
        self.budget.tick()?;
        self.rules.push(rule);
        let mut index = 0;
        while let Some(rule) = self.rules.get(index) {
            let lhs = normalize_with(rule.lhs(), &self.rules, Some(index), &mut self.budget)?;
            if equal(rule.lhs(), &lhs, &mut self.budget)? {
                let rhs = normalize_with(rule.rhs(), &self.rules, Some(index), &mut self.budget)?;
                self.rules[index].rhs = rhs;
                index += 1;
            } else {
                // Collapse retains the old rule as an equation; it is not redundant.
                let original = self.rules.swap_remove(index);
                self.defer(lhs, original.rhs)?;
            }
        }
        Ok(())
    }

    fn defer(&mut self, left: Term, right: Term) -> Result<(), LogicError> {
        self.budget.nodes(self.pending.len() + 1)?;
        self.budget.tick()?;
        self.pending.push_back((left, right));
        Ok(())
    }
}

enum Simplified {
    Joined,
    Oriented(Rule),
    Unorientable(Term, Term),
}

fn simplify(
    left: &Term,
    right: &Term,
    rules: &[Rule],
    order: &ReductionOrder,
    budget: &mut Budget,
) -> Result<Simplified, LogicError> {
    let left = normalize_with(left, rules, None, budget)?;
    let right = normalize_with(right, rules, None, budget)?;
    if equal(&left, &right, budget)? {
        Ok(Simplified::Joined)
    } else if order.greater_with(&left, &right, budget)? {
        Ok(Simplified::Oriented(Rule {
            lhs: left,
            rhs: right,
        }))
    } else if order.greater_with(&right, &left, budget)? {
        Ok(Simplified::Oriented(Rule {
            lhs: right,
            rhs: left,
        }))
    } else {
        Ok(Simplified::Unorientable(left, right))
    }
}

fn symbol_count(term: &Term, budget: &mut Budget) -> Result<usize, LogicError> {
    budget.tick()?;
    match term {
        Term::Var(_) => Ok(1),
        Term::App(_, args) => args
            .iter()
            .try_fold(1, |count, arg| Ok(count + symbol_count(arg, budget)?)),
    }
}

#[cfg(test)]
mod tests;
