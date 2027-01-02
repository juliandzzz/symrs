//! Scope-sensitive operations on named syntax.

use std::collections::HashSet;
use std::sync::Arc;

use crate::{Budget, LogicError, LogicLimits};

use super::syntax::{LambdaNode, LambdaTerm};

/// Replaces the free occurrences of `variable` without capturing any free
/// variables of `replacement`. Conflicting binders may be renamed.
///
/// # Errors
/// Returns a limit error if traversal or the resulting term exceeds the supplied limits.
pub fn substitute(
    term: &LambdaTerm,
    variable: &str,
    replacement: &LambdaTerm,
    limits: &LogicLimits,
) -> Result<LambdaTerm, LogicError> {
    let budget = &mut Budget::new(limits);
    term.check(budget)?;
    replacement.check(budget)?;
    substitute_with(term, variable, replacement, budget)
}

/// Tests alpha equivalence by comparing de Bruijn indices for bound variables
/// and exact names for free variables.
///
/// # Errors
/// Returns a limit error if the terms or comparison exceed the supplied limits.
pub fn alpha_equivalent(
    left: &LambdaTerm,
    right: &LambdaTerm,
    limits: &LogicLimits,
) -> Result<bool, LogicError> {
    let budget = &mut Budget::new(limits);
    left.check(budget)?;
    right.check(budget)?;
    Ok(alpha_key(left, budget)? == alpha_key(right, budget)?)
}

pub(super) fn substitute_with(
    term: &LambdaTerm,
    variable: &str,
    replacement: &LambdaTerm,
    budget: &mut Budget,
) -> Result<LambdaTerm, LogicError> {
    if !occurs_free(term, variable, budget)? {
        return Ok(term.clone());
    }
    let mut free = HashSet::new();
    collect_free(replacement, &mut Vec::new(), &mut free, budget)?;
    let mut substitution = Substitution {
        term,
        variable,
        replacement,
        free,
        used: None,
        fresh: 0,
    };
    substitution.rewrite(term, &mut Vec::new(), true, budget)
}

pub(super) fn occurs_free(
    term: &LambdaTerm,
    name: &str,
    budget: &mut Budget,
) -> Result<bool, LogicError> {
    budget.tick()?;
    match term.node() {
        LambdaNode::Var(found) => Ok(found.as_ref() == name),
        LambdaNode::Abs(parameter, body) => {
            Ok(parameter.as_ref() != name && occurs_free(body, name, budget)?)
        }
        LambdaNode::App(function, argument) => {
            Ok(occurs_free(function, name, budget)? || occurs_free(argument, name, budget)?)
        }
    }
}

#[derive(Eq, Hash, PartialEq)]
pub(super) enum AlphaToken {
    Bound(usize),
    Free(Arc<str>),
    Abs,
    App,
}

pub(super) fn alpha_key(
    term: &LambdaTerm,
    budget: &mut Budget,
) -> Result<Vec<AlphaToken>, LogicError> {
    let mut result = Vec::new();
    encode_alpha(term, &mut Vec::new(), &mut result, budget)?;
    Ok(result)
}

struct Substitution<'a> {
    term: &'a LambdaTerm,
    variable: &'a str,
    replacement: &'a LambdaTerm,
    free: HashSet<&'a str>,
    used: Option<HashSet<&'a str>>,
    fresh: usize,
}

impl Substitution<'_> {
    fn rewrite<'a>(
        &mut self,
        term: &'a LambdaTerm,
        binders: &mut Vec<(&'a str, Option<Arc<str>>)>,
        active: bool,
        budget: &mut Budget,
    ) -> Result<LambdaTerm, LogicError> {
        budget.tick()?;
        match term.node() {
            LambdaNode::Var(name) => {
                if active && name.as_ref() == self.variable {
                    return Ok(self.replacement.clone());
                }
                budget.charge(binders.len())?;
                let binder = binders
                    .iter()
                    .rfind(|(parameter, _)| *parameter == name.as_ref());
                Ok(match binder {
                    Some((_, Some(renamed))) => LambdaTerm::var(Arc::clone(renamed)),
                    _ => term.clone(),
                })
            }
            LambdaNode::Abs(parameter, body) => {
                let active = active && parameter.as_ref() != self.variable;
                let renamed = if active
                    && self.free.contains(parameter.as_ref())
                    && occurs_free(body, self.variable, budget)?
                {
                    Some(self.fresh_name(budget)?)
                } else {
                    None
                };
                binders.push((parameter, renamed.clone()));
                let next_body = self.rewrite(body, binders, active, budget)?;
                binders.pop();
                if renamed.is_none() && body.same_node(&next_body) {
                    Ok(term.clone())
                } else {
                    LambdaTerm::abstract_with(
                        renamed.unwrap_or_else(|| Arc::clone(parameter)),
                        next_body,
                        budget,
                    )
                }
            }
            LambdaNode::App(function, argument) => {
                let next_function = self.rewrite(function, binders, active, budget)?;
                let next_argument = self.rewrite(argument, binders, active, budget)?;
                if function.same_node(&next_function) && argument.same_node(&next_argument) {
                    Ok(term.clone())
                } else {
                    LambdaTerm::apply_with(next_function, next_argument, budget)
                }
            }
        }
    }

    fn fresh_name(&mut self, budget: &mut Budget) -> Result<Arc<str>, LogicError> {
        let used = match &mut self.used {
            Some(used) => used,
            slot @ None => {
                let mut names = HashSet::new();
                collect_names(self.term, &mut names, budget)?;
                slot.insert(names)
            }
        };
        loop {
            budget.tick()?;
            let candidate = format!("v{}", self.fresh);
            self.fresh += 1;
            if !used.contains(candidate.as_str()) && !self.free.contains(candidate.as_str()) {
                return Ok(Arc::from(candidate));
            }
        }
    }
}

fn collect_free<'a>(
    term: &'a LambdaTerm,
    binders: &mut Vec<&'a str>,
    names: &mut HashSet<&'a str>,
    budget: &mut Budget,
) -> Result<(), LogicError> {
    budget.tick()?;
    match term.node() {
        LambdaNode::Var(name) => {
            budget.charge(binders.len())?;
            if !binders.contains(&name.as_ref()) {
                names.insert(name);
            }
        }
        LambdaNode::Abs(name, body) => {
            binders.push(name);
            collect_free(body, binders, names, budget)?;
            binders.pop();
        }
        LambdaNode::App(function, argument) => {
            collect_free(function, binders, names, budget)?;
            collect_free(argument, binders, names, budget)?;
        }
    }
    Ok(())
}

fn collect_names<'a>(
    term: &'a LambdaTerm,
    names: &mut HashSet<&'a str>,
    budget: &mut Budget,
) -> Result<(), LogicError> {
    budget.tick()?;
    match term.node() {
        LambdaNode::Var(name) => {
            names.insert(name);
        }
        LambdaNode::Abs(name, body) => {
            names.insert(name);
            collect_names(body, names, budget)?;
        }
        LambdaNode::App(function, argument) => {
            collect_names(function, names, budget)?;
            collect_names(argument, names, budget)?;
        }
    }
    Ok(())
}

fn encode_alpha<'a>(
    term: &'a LambdaTerm,
    binders: &mut Vec<&'a str>,
    result: &mut Vec<AlphaToken>,
    budget: &mut Budget,
) -> Result<(), LogicError> {
    budget.tick()?;
    match term.node() {
        LambdaNode::Var(name) => {
            budget.charge(binders.len())?;
            result.push(
                match binders
                    .iter()
                    .rev()
                    .position(|bound| *bound == name.as_ref())
                {
                    Some(index) => AlphaToken::Bound(index),
                    None => AlphaToken::Free(Arc::clone(name)),
                },
            );
        }
        LambdaNode::Abs(parameter, body) => {
            result.push(AlphaToken::Abs);
            binders.push(parameter);
            encode_alpha(body, binders, result, budget)?;
            binders.pop();
        }
        LambdaNode::App(function, argument) => {
            result.push(AlphaToken::App);
            encode_alpha(function, binders, result, budget)?;
            encode_alpha(argument, binders, result, budget)?;
        }
    }
    Ok(())
}
