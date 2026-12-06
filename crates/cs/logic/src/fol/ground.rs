//! Ground-literal consistency modulo equality congruence.
use super::{FolAtom, FolLiteral, FolTerm};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Default)]
pub(super) struct GroundFacts(BTreeSet<FolLiteral>);
impl GroundFacts {
    /// Adds a fact and reports contradiction, including equality consequences.
    pub(super) fn insert_and_close(&mut self, literal: FolLiteral) -> bool {
        if self.0.contains(&literal.complement()) {
            return true;
        }
        if !self.0.insert(literal) {
            return false;
        }
        if !self.0.iter().any(|l| matches!(l.atom(), FolAtom::Eq(..))) {
            return false;
        }
        let mut classes = Congruence::new(&self.0);
        let mut predicates = BTreeMap::new();
        for literal in &self.0 {
            match literal.atom() {
                FolAtom::Eq(a, b)
                    if !literal.is_positive() && classes.class(a) == classes.class(b) =>
                {
                    return true;
                }
                FolAtom::Eq(..) => {}
                FolAtom::Pred(name, args) => {
                    let canonical = (
                        name.as_str(),
                        args.iter().map(|t| classes.class(t)).collect::<Vec<_>>(),
                    );
                    if predicates
                        .insert(canonical, literal.is_positive())
                        .is_some_and(|sign| sign != literal.is_positive())
                    {
                        return true;
                    }
                }
            }
        }
        false
    }
}
struct Congruence<'a> {
    terms: BTreeMap<&'a FolTerm, usize>,
    parents: Vec<usize>,
}
impl<'a> Congruence<'a> {
    fn new(literals: &'a BTreeSet<FolLiteral>) -> Self {
        let mut terms = BTreeSet::new();
        for lit in literals {
            for term in lit.atom().terms() {
                subterms(term, &mut terms);
            }
        }
        let mut congruence = Self {
            parents: (0..terms.len()).collect(),
            terms: terms.into_iter().enumerate().map(|(i, t)| (t, i)).collect(),
        };
        for lit in literals {
            if lit.is_positive()
                && let FolAtom::Eq(a, b) = lit.atom()
            {
                congruence.join(congruence.terms[a], congruence.terms[b]);
            }
        }
        while congruence.merge_congruent() {}
        congruence
    }
    fn class(&mut self, term: &FolTerm) -> usize {
        self.root(self.terms[term])
    }
    fn root(&mut self, mut id: usize) -> usize {
        while self.parents[id] != id {
            self.parents[id] = self.parents[self.parents[id]];
            id = self.parents[id];
        }
        id
    }
    fn join(&mut self, a: usize, b: usize) -> bool {
        let a = self.root(a);
        let b = self.root(b);
        self.parents[b] = a;
        a != b
    }
    fn merge_congruent(&mut self) -> bool {
        let mut applications = BTreeMap::new();
        let mut matches = Vec::new();
        let roots: Vec<_> = (0..self.parents.len()).map(|i| self.root(i)).collect();
        for (term, &id) in &self.terms {
            if let FolTerm::Func(name, args) = *term {
                let signature = (
                    name.as_str(),
                    args.iter()
                        .map(|arg| roots[self.terms[arg]])
                        .collect::<Vec<_>>(),
                );
                if let Some(other) = applications.insert(signature, id) {
                    matches.push((id, other));
                }
            }
        }
        let mut changed = false;
        for (a, b) in matches.drain(..) {
            changed |= self.join(a, b);
        }
        changed
    }
}
fn subterms<'a>(term: &'a FolTerm, result: &mut BTreeSet<&'a FolTerm>) {
    if result.insert(term)
        && let FolTerm::Func(_, args) = term
    {
        for arg in args {
            subterms(arg, result);
        }
    }
}
