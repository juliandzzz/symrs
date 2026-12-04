use std::{collections::BTreeMap, ops::ControlFlow};

use crate::{Budget, LogicError, LogicLimits};

/// A first-order term over named variables and ordered applications.
/// A constant is an application with no arguments.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Term {
    Var(String),
    App(String, Vec<Term>),
}

/// Finite simultaneous substitution, indexed by variable name.
pub type Substitution = BTreeMap<String, Term>;

/// Zero-based child indices from the root (the empty path).
pub type Position = Vec<usize>;

impl Term {
    /// Returns the subterm at `position`, or `None` for an invalid path.
    pub fn subterm(&self, position: &[usize]) -> Option<&Self> {
        position.iter().try_fold(self, |term, &index| match term {
            Self::App(_, args) => args.get(index),
            Self::Var(_) => None,
        })
    }
}

/// Lists all positions, including variables, in left-to-right preorder.
pub fn positions(term: &Term, limits: &LogicLimits) -> Result<Vec<Position>, LogicError> {
    let mut budget = Budget::new(limits);
    let mut positions = Vec::new();
    let _ = walk(term, &mut budget, |_, position, budget| {
        budget.charge(position.len())?;
        positions.push(position.to_vec());
        Ok(ControlFlow::<()>::Continue(()))
    })?;
    Ok(positions)
}

/// Replaces the subterm at `position`, leaving the rest unchanged.
pub fn replace_at(
    term: &Term,
    position: &[usize],
    replacement: &Term,
    limits: &LogicLimits,
) -> Result<Term, LogicError> {
    let mut budget = Budget::new(limits);
    budget.depth(position.len().saturating_add(1))?;
    budget.charge(position.len())?;
    if term.subterm(position).is_none() {
        return Err(LogicError::InvalidInput("invalid term position".into()));
    }
    replace(term, position, replacement, &mut budget)
}

/// Applies a simultaneous substitution without substituting inside its images.
pub fn substitute(
    term: &Term,
    substitution: &Substitution,
    limits: &LogicLimits,
) -> Result<Term, LogicError> {
    instantiate(
        term,
        &|name| substitution.get(name),
        SubstitutionMode::Simultaneous,
        &mut Budget::new(limits),
    )
}

#[derive(Default)]
pub(super) struct Signature {
    arities: BTreeMap<String, usize>,
}

impl Signature {
    pub(super) fn check(&mut self, term: &Term, budget: &mut Budget) -> Result<(), LogicError> {
        let _ = walk(term, budget, |term, _, budget| {
            if let Term::App(symbol, args) = term {
                if let Some(&arity) = self.arities.get(symbol) {
                    if arity != args.len() {
                        return Err(LogicError::InvalidInput(format!(
                            "inconsistent arity for symbol {symbol:?}: {arity} and {}",
                            args.len(),
                        )));
                    }
                } else {
                    budget.nodes(self.arities.len() + 1)?;
                    self.arities.insert(symbol.clone(), args.len());
                }
            }
            Ok(ControlFlow::<()>::Continue(()))
        })?;
        Ok(())
    }

    pub(super) fn arities(&self) -> &BTreeMap<String, usize> {
        &self.arities
    }
}

pub(super) fn walk<'a, B>(
    term: &'a Term,
    budget: &mut Budget,
    mut visit: impl FnMut(&'a Term, &[usize], &mut Budget) -> Result<ControlFlow<B>, LogicError>,
) -> Result<ControlFlow<B>, LogicError> {
    fn at<'a, B>(
        term: &'a Term,
        path: &mut Position,
        nodes: &mut usize,
        budget: &mut Budget,
        visit: &mut impl FnMut(&'a Term, &[usize], &mut Budget) -> Result<ControlFlow<B>, LogicError>,
    ) -> Result<ControlFlow<B>, LogicError> {
        budget.depth(path.len() + 1)?;
        *nodes += 1;
        budget.nodes(*nodes)?;
        budget.tick()?;
        let name = match term {
            Term::Var(name) | Term::App(name, _) => name,
        };
        budget.charge(name.len())?;
        if let stop @ ControlFlow::Break(_) = visit(term, path, budget)? {
            return Ok(stop);
        }
        if let Term::App(_, args) = term {
            for (index, child) in args.iter().enumerate() {
                path.push(index);
                let flow = at(child, path, nodes, budget, visit)?;
                path.pop();
                if flow.is_break() {
                    return Ok(flow);
                }
            }
        }
        Ok(ControlFlow::Continue(()))
    }

    at(term, &mut Vec::new(), &mut 0, budget, &mut visit)
}

pub(super) fn equal(left: &Term, right: &Term, budget: &mut Budget) -> Result<bool, LogicError> {
    budget.tick()?;
    if std::ptr::eq(left, right) {
        return Ok(true);
    }
    match (left, right) {
        (Term::Var(x), Term::Var(y)) => {
            budget.charge(x.len().min(y.len()))?;
            Ok(x == y)
        }
        (Term::App(f, left), Term::App(g, right)) if left.len() == right.len() => {
            budget.charge(f.len().min(g.len()))?;
            if f != g {
                return Ok(false);
            }
            for (x, y) in left.iter().zip(right) {
                if !equal(x, y, budget)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}

pub(super) fn copy(term: &Term, budget: &mut Budget) -> Result<Term, LogicError> {
    build(term, Edit::Copy, budget)
}

pub(super) fn replace(
    term: &Term,
    position: &[usize],
    replacement: &Term,
    budget: &mut Budget,
) -> Result<Term, LogicError> {
    build(term, Edit::Replace(position, replacement), budget)
}

pub(super) fn rename(term: &Term, prefix: &str, budget: &mut Budget) -> Result<Term, LogicError> {
    build(term, Edit::Rename(prefix), budget)
}

#[derive(Clone, Copy)]
pub(super) enum SubstitutionMode {
    Simultaneous,
    Transitive,
}

pub(super) fn instantiate<'a>(
    term: &'a Term,
    binding: &dyn Fn(&str) -> Option<&'a Term>,
    mode: SubstitutionMode,
    budget: &mut Budget,
) -> Result<Term, LogicError> {
    build(term, Edit::Substitute(binding, mode), budget)
}

#[derive(Clone, Copy)]
enum Edit<'term, 'edit> {
    Copy,
    Rename(&'edit str),
    Replace(&'edit [usize], &'term Term),
    Substitute(&'edit dyn Fn(&str) -> Option<&'term Term>, SubstitutionMode),
}

fn build<'a>(term: &'a Term, edit: Edit<'a, '_>, budget: &mut Budget) -> Result<Term, LogicError> {
    fn at<'a>(
        mut term: &'a Term,
        mut edit: Edit<'a, '_>,
        nodes: &mut usize,
        depth: usize,
        budget: &mut Budget,
    ) -> Result<Term, LogicError> {
        budget.depth(depth)?;
        budget.tick()?;
        *nodes += 1;
        budget.nodes(*nodes)?;
        if let Edit::Replace([], new) = edit {
            term = new;
            edit = Edit::Copy;
        }
        if let Edit::Substitute(binding, mode) = edit {
            while let Term::Var(name) = term {
                budget.charge(name.len())?;
                let Some(image) = binding(name) else { break };
                budget.tick()?;
                term = image;
                if matches!(mode, SubstitutionMode::Simultaneous) {
                    edit = Edit::Copy;
                    break;
                }
            }
        }
        Ok(match term {
            Term::Var(name) => {
                budget.charge(name.len())?;
                if let Edit::Rename(prefix) = edit {
                    budget.charge(prefix.len())?;
                    Term::Var(format!("{prefix}{name}"))
                } else {
                    Term::Var(name.clone())
                }
            }
            Term::App(name, args) => {
                budget.charge(name.len())?;
                budget.nodes(nodes.saturating_add(args.len()))?;
                budget.charge(args.len())?;
                let mut children = Vec::with_capacity(args.len());
                for (index, child) in args.iter().enumerate() {
                    let child_edit = match edit {
                        Edit::Replace([i, path @ ..], new) if index == *i => {
                            Edit::Replace(path, new)
                        }
                        Edit::Replace(..) => Edit::Copy,
                        other => other,
                    };
                    children.push(at(child, child_edit, nodes, depth + 1, budget)?);
                }
                Term::App(name.clone(), children)
            }
        })
    }

    at(term, edit, &mut 0, 1, budget)
}
