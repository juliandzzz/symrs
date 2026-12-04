//! First-order rewriting over finite ranked signatures, with exact
//! unification, termination and confluence checks, and bounded completion.

use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    ops::ControlFlow,
};

use crate::{Budget, LogicError, LogicLimits};

mod completion;
mod order;
mod term;
mod unification;

pub use completion::{CompletionOutcome, complete};
pub use order::ReductionOrder;
pub use term::{Position, Substitution, Term, positions, replace_at, substitute};
pub use unification::{UnificationError, unify};

use term::{Signature, SubstitutionMode, copy, equal, instantiate, rename, replace, walk};
use unification::unify_with;

/// A rewrite rule with a nonvariable left side and no extra right-side variables.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Rule {
    lhs: Term,
    rhs: Term,
}

impl Rule {
    /// Constructs a rule, also checking that each application symbol has one arity.
    pub fn new(lhs: &Term, rhs: &Term, limits: &LogicLimits) -> Result<Self, LogicError> {
        let mut budget = Budget::new(limits);
        let mut signature = Signature::default();
        signature.check(lhs, &mut budget)?;
        signature.check(rhs, &mut budget)?;
        if matches!(lhs, Term::Var(_)) {
            return Err(LogicError::InvalidInput(
                "variable left side of rewrite rule".into(),
            ));
        }

        let mut lhs_vars = BTreeSet::new();
        let _ = walk(lhs, &mut budget, |term, _, _| {
            if let Term::Var(name) = term {
                lhs_vars.insert(name.as_str());
            }
            Ok(ControlFlow::<()>::Continue(()))
        })?;
        let _ = walk(rhs, &mut budget, |term, _, _| {
            if let Term::Var(name) = term
                && !lhs_vars.contains(name.as_str())
            {
                return Err(LogicError::InvalidInput(format!(
                    "extra right-side variable {name:?}"
                )));
            }
            Ok(ControlFlow::<()>::Continue(()))
        })?;

        Ok(Self {
            lhs: copy(lhs, &mut budget)?,
            rhs: copy(rhs, &mut budget)?,
        })
    }

    pub fn lhs(&self) -> &Term {
        &self.lhs
    }

    pub fn rhs(&self) -> &Term {
        &self.rhs
    }
}

/// One critical peak. `left` is the outer reduct, and `right` is the inner
/// reduct at `position` in the outer left side. Rule indices are zero-based.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CriticalPair {
    pub outer_rule: usize,
    pub inner_rule: usize,
    pub position: Position,
    pub left: Term,
    pub right: Term,
}

/// Exact confluence verdict on a terminating rewrite system.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Confluence {
    Confluent,
    /// Two distinct normal forms descending from the same critical peak.
    NonConfluent {
        pair: Box<CriticalPair>,
        left_normal_form: Term,
        right_normal_form: Term,
    },
}

/// Matches `pattern` to `subject` by binding variables only in the pattern.
/// Subject variables are rigid, and repeated pattern variables must agree.
pub fn match_term(
    pattern: &Term,
    subject: &Term,
    limits: &LogicLimits,
) -> Result<Option<Substitution>, LogicError> {
    let mut budget = Budget::new(limits);
    for term in [pattern, subject] {
        let _ = walk(term, &mut budget, |_, _, _| {
            Ok(ControlFlow::<()>::Continue(()))
        })?;
    }
    let Some(bindings) = match_with(pattern, subject, &mut budget)? else {
        return Ok(None);
    };
    let mut result = BTreeMap::new();
    for (name, value) in bindings {
        budget.charge(name.len())?;
        result.insert(name.to_owned(), copy(value, &mut budget)?);
    }
    Ok(Some(result))
}

/// Applies one rule at a specified position. `None` is a valid position
/// at which the rule does not match; an invalid position is an error.
pub fn rewrite_at(
    term: &Term,
    position: &[usize],
    rule: &Rule,
    limits: &LogicLimits,
) -> Result<Option<Term>, LogicError> {
    let mut budget = Budget::new(limits);
    let mut signature = rules_signature(std::slice::from_ref(rule), &mut budget)?;
    signature.check(term, &mut budget)?;
    budget.depth(position.len().saturating_add(1))?;
    budget.charge(position.len())?;
    let redex = term
        .subterm(position)
        .ok_or_else(|| LogicError::InvalidInput("invalid term position".into()))?;
    rewrite_root(redex, rule, &mut budget)?
        .map(|replacement| replace(term, position, &replacement, &mut budget))
        .transpose()
}

/// Reduces by leftmost-outermost position and then rule order, to a normal form.
/// On exhaustion, returns a limit error rather than a partial normal form.
pub fn normalize(term: &Term, rules: &[Rule], limits: &LogicLimits) -> Result<Term, LogicError> {
    let mut budget = Budget::new(limits);
    rules_signature(rules, &mut budget)?.check(term, &mut budget)?;
    normalize_with(term, rules, None, &mut budget)
}

/// Enumerates all ordered nonvariable overlaps, with the two rule copies
/// renamed apart. Only the tautological root overlap of a rule with itself
/// is omitted; proper self-overlaps and overlaps at repeated positions remain.
pub fn critical_pairs(
    rules: &[Rule],
    limits: &LogicLimits,
) -> Result<Vec<CriticalPair>, LogicError> {
    let mut budget = Budget::new(limits);
    rules_signature(rules, &mut budget)?;
    let mut pairs = Vec::new();
    let _ = visit_overlaps(rules, &mut budget, |pair, budget| {
        budget.nodes(pairs.len() + 1)?;
        pairs.push(pair);
        Ok(ControlFlow::Continue(()))
    })?;
    Ok(pairs)
}

/// Checks confluence after certifying that every rule decreases the supplied
/// reduction order. A failure to establish termination is not nonconfluence.
pub fn check_confluence(
    rules: &[Rule],
    order: &ReductionOrder,
    limits: &LogicLimits,
) -> Result<Confluence, LogicError> {
    let mut budget = Budget::new(limits);
    if !order.certifies_termination_with(rules, &mut budget)? {
        return Err(LogicError::InvalidInput(
            "reduction order does not orient every rule".into(),
        ));
    }
    confluence_with(rules, &mut budget)
}

/// Checks confluence under the caller’s premise that `rules` terminate.
/// Use [`check_confluence`] to check that premise against a reduction order.
pub fn check_confluence_assuming_termination(
    rules: &[Rule],
    limits: &LogicLimits,
) -> Result<Confluence, LogicError> {
    let mut budget = Budget::new(limits);
    rules_signature(rules, &mut budget)?;
    confluence_with(rules, &mut budget)
}

fn confluence_with(rules: &[Rule], budget: &mut Budget) -> Result<Confluence, LogicError> {
    let mut result = Confluence::Confluent;
    let _ = visit_overlaps(rules, budget, |pair, budget| {
        if equal(&pair.left, &pair.right, budget)? {
            return Ok(ControlFlow::Continue(()));
        }
        let left_normal_form = normalize_with(&pair.left, rules, None, budget)?;
        let right_normal_form = normalize_with(&pair.right, rules, None, budget)?;
        if equal(&left_normal_form, &right_normal_form, budget)? {
            Ok(ControlFlow::Continue(()))
        } else {
            result = Confluence::NonConfluent {
                pair: Box::new(pair),
                left_normal_form,
                right_normal_form,
            };
            Ok(ControlFlow::Break(()))
        }
    })?;
    // Equal normal forms witness joinability for every critical pair. Distinct
    // normal forms refute confluence even if that particular pair is joinable.
    Ok(result)
}

fn rules_signature(rules: &[Rule], budget: &mut Budget) -> Result<Signature, LogicError> {
    budget.nodes(rules.len())?;
    let mut signature = Signature::default();
    for rule in rules {
        signature.check(&rule.lhs, budget)?;
        signature.check(&rule.rhs, budget)?;
    }
    Ok(signature)
}

fn normalize_with(
    term: &Term,
    rules: &[Rule],
    skip: Option<usize>,
    budget: &mut Budget,
) -> Result<Term, LogicError> {
    let mut current = Cow::Borrowed(term);
    loop {
        let next = walk(current.as_ref(), budget, |redex, path, budget| {
            for (index, rule) in rules.iter().enumerate() {
                if Some(index) != skip
                    && let Some(replacement) = rewrite_root(redex, rule, budget)?
                {
                    return Ok(ControlFlow::Break(replace(
                        &current,
                        path,
                        &replacement,
                        budget,
                    )?));
                }
            }
            Ok(ControlFlow::Continue(()))
        })?;
        match next {
            ControlFlow::Break(term) => current = Cow::Owned(term),
            ControlFlow::Continue(()) => {
                return match current {
                    Cow::Borrowed(term) => copy(term, budget),
                    Cow::Owned(term) => Ok(term),
                };
            }
        }
    }
}

fn rewrite_root(
    redex: &Term,
    rule: &Rule,
    budget: &mut Budget,
) -> Result<Option<Term>, LogicError> {
    let Some(bindings) = match_with(&rule.lhs, redex, budget)? else {
        return Ok(None);
    };
    Ok(Some(instantiate(
        &rule.rhs,
        &|name| bindings.get(name).copied(),
        SubstitutionMode::Simultaneous,
        budget,
    )?))
}

fn match_with<'a>(
    pattern: &'a Term,
    subject: &'a Term,
    budget: &mut Budget,
) -> Result<Option<BTreeMap<&'a str, &'a Term>>, LogicError> {
    fn at<'a>(
        pattern: &'a Term,
        subject: &'a Term,
        bindings: &mut BTreeMap<&'a str, &'a Term>,
        budget: &mut Budget,
    ) -> Result<bool, LogicError> {
        budget.tick()?;
        match (pattern, subject) {
            (Term::Var(name), _) => {
                budget.charge(name.len())?;
                if let Some(previous) = bindings.get(name.as_str()) {
                    return equal(previous, subject, budget);
                }
                budget.nodes(bindings.len() + 1)?;
                bindings.insert(name, subject);
                Ok(true)
            }
            (Term::App(f, lhs), Term::App(g, rhs)) if lhs.len() == rhs.len() => {
                budget.charge(f.len().min(g.len()))?;
                if f != g {
                    return Ok(false);
                }
                for (left, right) in lhs.iter().zip(rhs) {
                    if !at(left, right, bindings, budget)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    let mut bindings = BTreeMap::new();
    Ok(at(pattern, subject, &mut bindings, budget)?.then_some(bindings))
}

fn visit_overlaps(
    rules: &[Rule],
    budget: &mut Budget,
    mut visitor: impl FnMut(CriticalPair, &mut Budget) -> Result<ControlFlow<()>, LogicError>,
) -> Result<ControlFlow<()>, LogicError> {
    let mut by_head = BTreeMap::<&str, Vec<(usize, Rule)>>::new();
    budget.nodes(rules.len())?;
    for (index, rule) in rules.iter().enumerate() {
        let Term::App(head, _) = &rule.lhs else {
            unreachable!("a rewrite rule has a nonvariable left side");
        };
        budget.tick()?;
        let inner = Rule {
            lhs: rename(&rule.lhs, "inner:", budget)?,
            rhs: rename(&rule.rhs, "inner:", budget)?,
        };
        by_head.entry(head).or_default().push((index, inner));
    }
    for (outer_rule, outer) in rules.iter().enumerate() {
        let outer_lhs = rename(&outer.lhs, "outer:", budget)?;
        let outer_rhs = rename(&outer.rhs, "outer:", budget)?;
        let flow = walk(&outer_lhs, budget, |subterm, position, budget| {
            let Term::App(head, _) = subterm else {
                return Ok(ControlFlow::Continue(()));
            };
            let Some(candidates) = by_head.get(head.as_str()) else {
                return Ok(ControlFlow::Continue(()));
            };
            for (inner_rule, inner) in candidates {
                budget.tick()?;
                if outer_rule == *inner_rule && position.is_empty() {
                    continue;
                }
                let unifier = match unify_with(subterm, &inner.lhs, budget) {
                    Ok(unifier) => unifier,
                    Err(UnificationError::Logic(error)) => return Err(error),
                    Err(
                        UnificationError::OccursCheck { .. }
                        | UnificationError::SymbolConflict { .. },
                    ) => continue,
                };
                let replacement = replace(&outer_lhs, position, &inner.rhs, budget)?;
                let left = unifier.apply(&outer_rhs, budget)?;
                let right = unifier.apply(&replacement, budget)?;
                budget.charge(position.len())?;
                let flow = visitor(
                    CriticalPair {
                        outer_rule,
                        inner_rule: *inner_rule,
                        position: position.to_vec(),
                        left,
                        right,
                    },
                    budget,
                )?;
                if flow.is_break() {
                    return Ok(flow);
                }
            }
            Ok(ControlFlow::Continue(()))
        })?;
        if flow.is_break() {
            return Ok(flow);
        }
    }
    Ok(ControlFlow::Continue(()))
}

#[cfg(test)]
mod tests;
