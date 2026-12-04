//! Bounded finite slices of the Herbrand universe and ground clause expansion.
use super::{FolClause, FolError, FolTerm, spend, syntax::FreshSymbols};
use std::collections::BTreeSet;
#[derive(Clone, Copy, Debug)]
pub struct HerbrandLimits {
    max_depth: usize,
    max_terms: usize,
    max_instances: usize,
}
impl Default for HerbrandLimits {
    fn default() -> Self {
        Self {
            max_depth: 2,
            max_terms: 2_000,
            max_instances: 50_000,
        }
    }
}
impl HerbrandLimits {
    #[must_use]
    pub const fn with_max_depth(mut self, max: usize) -> Self {
        self.max_depth = max;
        self
    }
    #[must_use]
    pub const fn with_max_terms(mut self, max: usize) -> Self {
        self.max_terms = max;
        self
    }
    #[must_use]
    pub const fn with_max_instances(mut self, max: usize) -> Self {
        self.max_instances = max;
        self
    }
}
pub fn herbrand_universe(
    clauses: &[FolClause],
    limits: HerbrandLimits,
) -> Result<BTreeSet<FolTerm>, FolError> {
    let mut signature = BTreeSet::new();
    for clause in clauses {
        for literal in clause.literals() {
            for t in literal.atom().terms() {
                t.collect_functions(&mut signature);
            }
        }
    }
    universe(&signature, limits)
}
pub fn herbrand_expansion(
    clauses: &[FolClause],
    limits: HerbrandLimits,
) -> Result<BTreeSet<FolClause>, FolError> {
    let terms: Vec<_> = herbrand_universe(clauses, limits)?.into_iter().collect();
    let mut budget = limits.max_instances;
    let mut result = BTreeSet::new();
    for clause in clauses {
        let variables: Vec<_> = clause.variables().into_iter().collect();
        combinations(terms.len(), variables.len(), |choices| {
            spend(&mut budget, 1, "Herbrand instances")?;
            let sigma = variables
                .iter()
                .cloned()
                .zip(choices.iter().map(|&i| terms[i].clone()))
                .collect();
            result.insert(clause.substitute(&sigma));
            Ok(())
        })?;
    }
    Ok(result)
}
pub(super) fn universe(
    signature: &BTreeSet<(String, usize)>,
    limits: HerbrandLimits,
) -> Result<BTreeSet<FolTerm>, FolError> {
    let mut all: BTreeSet<_> = signature
        .iter()
        .filter(|(_, arity)| *arity == 0)
        .map(|(name, _)| FolTerm::constant(name))
        .collect();
    if all.is_empty() {
        let mut names = FreshSymbols::new(
            "__herbrand",
            signature.iter().map(|(n, _)| n.clone()).collect(),
        );
        all.insert(FolTerm::constant(names.next()));
    }
    let mut budget = limits.max_terms;
    spend(&mut budget, all.len(), "Herbrand terms")?;
    let mut old_count = 0;
    let mut terms: Vec<_> = all.iter().cloned().collect();
    for _ in 0..limits.max_depth {
        let mut layer = Vec::new();
        for (name, arity) in signature.iter().filter(|(_, arity)| *arity > 0) {
            combinations(terms.len(), *arity, |indices| {
                if indices.iter().all(|&i| i < old_count) {
                    return Ok(());
                }
                spend(&mut budget, 1, "Herbrand terms")?;
                layer.push(FolTerm::Func(
                    name.clone(),
                    indices.iter().map(|&i| terms[i].clone()).collect(),
                ));
                Ok(())
            })?;
        }
        if layer.is_empty() {
            break;
        }
        old_count = terms.len();
        terms.extend(layer);
    }
    all.extend(terms);
    Ok(all)
}
fn combinations(
    alphabet: usize,
    width: usize,
    mut visit: impl FnMut(&[usize]) -> Result<(), FolError>,
) -> Result<(), FolError> {
    if width > 0 && alphabet == 0 {
        return Ok(());
    }
    let mut tuple = vec![0; width];
    loop {
        visit(&tuple)?;
        let Some(i) = tuple.iter().rposition(|&x| x + 1 < alphabet) else {
            return Ok(());
        };
        tuple[i] += 1;
        tuple[i + 1..].fill(0);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::fol::{FolAtom, FolLiteral};
    #[test]
    fn herbrand_universe_and_expansion_bound_depth() {
        let x = FolTerm::Var("x".into());
        let f = |arg| FolTerm::Func("f".into(), vec![arg]);
        let a = FolTerm::constant("a");
        let clause = FolClause::new([FolLiteral::new(
            true,
            FolAtom::Pred("p".into(), vec![x.clone(), f(x), a.clone()]),
        )]);
        let clauses = [clause];
        let limits = HerbrandLimits::default().with_max_depth(2);
        assert_eq!(
            herbrand_universe(&clauses, limits).unwrap(),
            BTreeSet::from([a.clone(), f(a.clone()), f(f(a))])
        );
        assert_eq!(herbrand_expansion(&clauses, limits).unwrap().len(), 3);
        assert_eq!(
            herbrand_universe(&clauses, limits.with_max_terms(2)),
            Err(FolError::Limit("Herbrand terms"))
        );
    }
}
