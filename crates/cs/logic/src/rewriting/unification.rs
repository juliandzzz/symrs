use std::{
    collections::{BTreeMap, HashSet},
    ops::ControlFlow,
    ptr,
};

use thiserror::Error;

use crate::{Budget, LogicError, LogicLimits};

use super::term::{Substitution, SubstitutionMode, Term, instantiate, walk};

/// A decisive unification conflict, or a failure to complete within the limits.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum UnificationError {
    #[error("occurs check failed for variable {variable:?}")]
    OccursCheck { variable: String },
    #[error("cannot unify {left:?}/{left_arity} with {right:?}/{right_arity}")]
    SymbolConflict {
        left: String,
        left_arity: usize,
        right: String,
        right_arity: usize,
    },
    #[error(transparent)]
    Logic(#[from] LogicError),
}

/// Computes an idempotent most-general unifier of `left` and `right`.
/// Variables of the same name are shared between the two terms. Head names
/// and arities must agree wherever two applications are equated.
pub fn unify(
    left: &Term,
    right: &Term,
    limits: &LogicLimits,
) -> Result<Substitution, UnificationError> {
    let mut budget = Budget::new(limits);
    for term in [left, right] {
        let _ = walk(term, &mut budget, |_, _, _| {
            Ok(ControlFlow::<()>::Continue(()))
        })?;
    }
    let unifier = unify_with(left, right, &mut budget)?;
    let mut result = BTreeMap::new();
    for (&variable, &term) in &unifier.bindings {
        budget.charge(variable.len())?;
        result.insert(variable.to_owned(), unifier.apply(term, &mut budget)?);
    }
    Ok(result)
}

#[derive(Default)]
pub(super) struct Unifier<'a> {
    bindings: BTreeMap<&'a str, &'a Term>,
}

impl<'a> Unifier<'a> {
    pub(super) fn apply(&self, term: &Term, budget: &mut Budget) -> Result<Term, LogicError> {
        instantiate(
            term,
            &|variable| self.bindings.get(variable).copied(),
            SubstitutionMode::Transitive,
            budget,
        )
    }

    fn root(&self, mut term: &'a Term, budget: &mut Budget) -> Result<&'a Term, LogicError> {
        while let Term::Var(variable) = term {
            budget.tick()?;
            budget.charge(variable.len())?;
            let Some(&next) = self.bindings.get(variable.as_str()) else {
                break;
            };
            term = next;
        }
        Ok(term)
    }

    fn contains(
        &self,
        variable: &str,
        mut pending: Vec<&'a Term>,
        budget: &mut Budget,
    ) -> Result<bool, LogicError> {
        let mut visited = HashSet::new();
        while let Some(term) = pending.pop() {
            budget.tick()?;
            let term = self.root(term, budget)?;
            let key = ptr::from_ref(term);
            if visited.contains(&key) {
                continue;
            }
            budget.nodes(visited.len() + 1)?;
            visited.insert(key);
            match term {
                Term::Var(name) if variable == name => return Ok(true),
                Term::Var(_) => {}
                Term::App(_, args) => {
                    budget.nodes(pending.len().saturating_add(args.len()))?;
                    budget.charge(args.len())?;
                    pending.extend(args.iter().rev());
                }
            }
        }
        Ok(false)
    }
}

pub(super) fn unify_with<'a>(
    left: &'a Term,
    right: &'a Term,
    budget: &mut Budget,
) -> Result<Unifier<'a>, UnificationError> {
    let mut unifier = Unifier::default();
    let mut equations = vec![(left, right)];
    while let Some((left, right)) = equations.pop() {
        budget.tick()?;
        let left = unifier.root(left, budget)?;
        let right = unifier.root(right, budget)?;
        if ptr::eq(left, right) {
            continue;
        }
        match (left, right) {
            (Term::Var(x), Term::Var(y)) if x == y => {}
            (Term::Var(variable), term) | (term, Term::Var(variable)) => {
                // Lazy elimination: later equations dereference this binding, and
                // the occurs check follows all earlier eliminations.
                if unifier.contains(variable, vec![term], budget)? {
                    return Err(UnificationError::OccursCheck {
                        variable: variable.clone(),
                    });
                }
                budget.nodes(unifier.bindings.len() + 1)?;
                unifier.bindings.insert(variable, term);
            }
            (Term::App(f, lhs), Term::App(g, rhs)) => {
                budget.charge(f.len())?;
                budget.charge(g.len())?;
                if f != g || lhs.len() != rhs.len() {
                    return Err(UnificationError::SymbolConflict {
                        left: f.clone(),
                        left_arity: lhs.len(),
                        right: g.clone(),
                        right_arity: rhs.len(),
                    });
                }
                budget.nodes(equations.len().saturating_add(lhs.len()))?;
                budget.charge(lhs.len())?;
                equations.extend(lhs.iter().zip(rhs).rev());
            }
        }
    }
    Ok(unifier)
}
