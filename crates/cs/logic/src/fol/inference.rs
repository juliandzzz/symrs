//! Binary resolution, factoring, equality resolution and basic paramodulation.
use super::{FolAtom, FolClause, FolError, FolLiteral, FolSubstitution, FolTerm, spend};
use crate::{
    LogicLimits,
    rewriting::{Term, UnificationError, unify},
};
use std::collections::BTreeSet;

pub fn unify_terms(
    left: &FolTerm,
    right: &FolTerm,
    limits: &LogicLimits,
) -> Result<FolSubstitution, UnificationError> {
    unify(&rewriting(left), &rewriting(right), limits).map(from_substitution)
}
pub fn resolve_clauses(
    left: &FolClause,
    right: &FolClause,
    limits: &LogicLimits,
) -> Result<Vec<FolClause>, FolError> {
    Inference::new(*limits, limits.max_steps).resolve(left, right)
}
pub fn factor_clause(clause: &FolClause, limits: &LogicLimits) -> Result<Vec<FolClause>, FolError> {
    Inference::new(*limits, limits.max_steps).factor(clause)
}
/// Rewrites any one non-variable position of the target using a positive source equality.
pub fn paramodulate(
    source: &FolClause,
    target: &FolClause,
    limits: &LogicLimits,
) -> Result<Vec<FolClause>, FolError> {
    Inference::new(*limits, limits.max_steps).paramodulate(source, target)
}
pub(super) struct Inference {
    logic: LogicLimits,
    inferences: symrs_core::WorkGuard,
}
impl Inference {
    pub(super) const fn new(logic: LogicLimits, max_inferences: usize) -> Self {
        Self {
            logic,
            inferences: symrs_core::WorkGuard::with_limit(Some(max_inferences)),
        }
    }
    pub(super) fn resolve(
        &mut self,
        left: &FolClause,
        right: &FolClause,
    ) -> Result<Vec<FolClause>, FolError> {
        let right = right.disjoint_from(left);
        let mut results = BTreeSet::new();
        for l in left.literals() {
            for r in right.literals() {
                self.charge()?;
                if l.is_positive() == r.is_positive() {
                    continue;
                }
                for sigma in self.atom_unifiers(l.atom(), r.atom())? {
                    insert(
                        &mut results,
                        without(left, l).chain(without(&right, r)),
                        &sigma,
                    );
                }
            }
        }
        Ok(results.into_iter().collect())
    }
    pub(super) fn factor(&mut self, clause: &FolClause) -> Result<Vec<FolClause>, FolError> {
        let mut results = BTreeSet::new();
        for (i, l) in clause.literals().iter().enumerate() {
            for r in clause.literals().iter().skip(i + 1) {
                self.charge()?;
                if l.is_positive() != r.is_positive() {
                    continue;
                }
                for sigma in self.atom_unifiers(l.atom(), r.atom())? {
                    insert(&mut results, without(clause, r), &sigma);
                }
            }
        }
        Ok(results.into_iter().collect())
    }
    pub(super) fn equality_resolution(
        &mut self,
        clause: &FolClause,
    ) -> Result<Vec<FolClause>, FolError> {
        let mut results = BTreeSet::new();
        for l in clause.literals() {
            if !l.is_positive()
                && let FolAtom::Eq(a, b) = l.atom()
            {
                self.charge()?;
                if let Some(sigma) = optional_unifier(unify_terms(a, b, &self.logic))? {
                    insert(&mut results, without(clause, l), &sigma);
                }
            }
        }
        Ok(results.into_iter().collect())
    }
    pub(super) fn paramodulate(
        &mut self,
        source: &FolClause,
        target: &FolClause,
    ) -> Result<Vec<FolClause>, FolError> {
        let target = target.disjoint_from(source);
        let mut results = BTreeSet::new();
        for equality in source.literals() {
            let FolAtom::Eq(a, b) = equality.atom() else {
                continue;
            };
            if !equality.is_positive() || a == b {
                continue;
            }
            for (pattern, replacement) in [(a, b), (b, a)] {
                if matches!(pattern, FolTerm::Var(_)) {
                    continue;
                }
                for lit in target.literals() {
                    for (i, term) in lit.atom().terms().into_iter().enumerate() {
                        for (rewritten, sigma) in self.rewrite_term(term, pattern, replacement)? {
                            let changed = FolLiteral::new(
                                lit.is_positive(),
                                replace_argument(lit.atom(), i, rewritten),
                            );
                            insert(
                                &mut results,
                                without(source, equality)
                                    .chain(without(&target, lit))
                                    .chain([&changed]),
                                &sigma,
                            );
                        }
                    }
                }
            }
        }
        Ok(results.into_iter().collect())
    }
    fn atom_unifiers(
        &self,
        left: &FolAtom,
        right: &FolAtom,
    ) -> Result<Vec<FolSubstitution>, FolError> {
        let mut substitutions = Vec::new();
        match (left, right) {
            (FolAtom::Pred(p, a), FolAtom::Pred(q, b)) if p == q && a.len() == b.len() => {
                substitutions.extend(self.unify_arguments(a.iter(), b.iter())?);
            }
            (FolAtom::Eq(a, b), FolAtom::Eq(c, d)) => {
                substitutions.extend(self.unify_arguments([a, b], [c, d])?);
                if c != d {
                    substitutions.extend(self.unify_arguments([a, b], [d, c])?);
                }
            }
            _ => {}
        }
        Ok(substitutions)
    }
    fn unify_arguments<'a>(
        &self,
        left: impl IntoIterator<Item = &'a FolTerm>,
        right: impl IntoIterator<Item = &'a FolTerm>,
    ) -> Result<Option<FolSubstitution>, FolError> {
        let l = Term::App(
            "__arguments".into(),
            left.into_iter().map(rewriting).collect(),
        );
        let r = Term::App(
            "__arguments".into(),
            right.into_iter().map(rewriting).collect(),
        );
        optional_unifier(unify(&l, &r, &self.logic).map(from_substitution))
    }
    fn rewrite_term(
        &mut self,
        target: &FolTerm,
        pattern: &FolTerm,
        replacement: &FolTerm,
    ) -> Result<Vec<(FolTerm, FolSubstitution)>, FolError> {
        let FolTerm::Func(name, args) = target else {
            return Ok(Vec::new());
        };
        self.charge()?;
        let mut candidates = Vec::new();
        if let Some(sigma) = optional_unifier(unify_terms(pattern, target, &self.logic))? {
            candidates.push((replacement.clone(), sigma));
        }
        for (i, child) in args.iter().enumerate() {
            for (changed, sigma) in self.rewrite_term(child, pattern, replacement)? {
                let mut args = args.clone();
                args[i] = changed;
                candidates.push((FolTerm::Func(name.clone(), args), sigma));
            }
        }
        Ok(candidates)
    }
    fn charge(&mut self) -> Result<(), FolError> {
        spend(&mut self.inferences, 1, "inferences")
    }
}
fn rewriting(t: &FolTerm) -> Term {
    match t {
        FolTerm::Var(n) => Term::Var(n.clone()),
        FolTerm::Func(n, args) => Term::App(n.clone(), args.iter().map(rewriting).collect()),
    }
}
fn from_substitution(sigma: crate::rewriting::Substitution) -> FolSubstitution {
    fn convert(t: Term) -> FolTerm {
        match t {
            Term::Var(n) => FolTerm::Var(n),
            Term::App(n, args) => FolTerm::Func(n, args.into_iter().map(convert).collect()),
        }
    }
    sigma
        .into_iter()
        .map(|(name, t)| (name, convert(t)))
        .collect()
}
fn optional_unifier(
    unifier: Result<FolSubstitution, UnificationError>,
) -> Result<Option<FolSubstitution>, FolError> {
    match unifier {
        Ok(sigma) => Ok(Some(sigma)),
        Err(UnificationError::Logic(error)) => Err(error.into()),
        Err(UnificationError::OccursCheck { .. } | UnificationError::SymbolConflict { .. }) => {
            Ok(None)
        }
    }
}
fn replace_argument(atom: &FolAtom, index: usize, changed: FolTerm) -> FolAtom {
    match atom {
        FolAtom::Pred(name, args) => {
            let mut args = args.clone();
            args[index] = changed;
            FolAtom::Pred(name.clone(), args)
        }
        FolAtom::Eq(_, b) if index == 0 => FolAtom::Eq(changed, b.clone()),
        FolAtom::Eq(a, _) => FolAtom::Eq(a.clone(), changed),
    }
}
fn without<'a>(
    clause: &'a FolClause,
    deleted: &'a FolLiteral,
) -> impl Iterator<Item = &'a FolLiteral> {
    clause.literals().iter().filter(move |lit| *lit != deleted)
}
fn insert<'a>(
    results: &mut BTreeSet<FolClause>,
    remaining: impl Iterator<Item = &'a FolLiteral>,
    sigma: &FolSubstitution,
) {
    let clause = FolClause::new(remaining.map(|l| l.substitute(sigma)));
    if !clause.is_tautology() {
        results.insert(clause.normalize_variables());
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn occurs_check_and_standardization_apart() {
        let x = FolTerm::Var("x".into());
        let fx = FolTerm::Func("f".into(), vec![x.clone()]);
        assert!(matches!(
            unify_terms(&x, &fx, &Default::default()),
            Err(UnificationError::OccursCheck { .. })
        ));
        let unit = |sign, term| {
            FolClause::new([FolLiteral::new(sign, FolAtom::Pred("p".into(), vec![term]))])
        };
        assert!(
            resolve_clauses(&unit(true, x), &unit(false, fx), &Default::default()).unwrap()[0]
                .is_empty()
        );
    }
    #[test]
    fn factoring_unifies_two_literals_of_the_same_sign() {
        let literal =
            |name| FolLiteral::new(true, FolAtom::Pred("p".into(), vec![FolTerm::Var(name)]));
        let clause = FolClause::new([literal("x".into()), literal("y".into())]);
        assert_eq!(
            factor_clause(&clause, &Default::default()).unwrap()[0]
                .literals()
                .len(),
            1
        );
    }
}
