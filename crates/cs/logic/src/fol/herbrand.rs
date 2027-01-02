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
        Self::unbounded()
    }
}

impl HerbrandLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_depth: usize::MAX,
            max_terms: usize::MAX,
            max_instances: usize::MAX,
        }
    }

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
/// Generates successive layers until saturation or the requested depth.
/// For infinite signatures use a depth bound, a term limit or a timeout.
pub fn herbrand_universe(
    clauses: &[FolClause],
    limits: HerbrandLimits,
) -> Result<BTreeSet<FolTerm>, FolError> {
    TermLayers::from_clauses(clauses, limits).into_universe()
}
/// Instantiates clauses over the generated universe. Infinite universes require
/// a depth bound, a resource limit or cancellation to terminate.
pub fn herbrand_expansion(
    clauses: &[FolClause],
    limits: HerbrandLimits,
) -> Result<BTreeSet<FolClause>, FolError> {
    TermLayers::from_clauses(clauses, limits).expand(clauses)
}

/// Terms stay in insertion order so each universal can retain a cursor across
/// layer changes. Seeds may already include terms from deeper layers.
#[derive(Clone)]
pub(super) struct TermLayers {
    signature: BTreeSet<(String, usize)>,
    terms: Vec<(FolTerm, usize)>,
    depth: Option<usize>,
    limits: HerbrandLimits,
}

impl TermLayers {
    pub(super) fn new(
        signature: BTreeSet<(String, usize)>,
        terms: Vec<(FolTerm, usize)>,
        limits: HerbrandLimits,
    ) -> Self {
        Self {
            signature,
            terms,
            depth: None,
            limits,
        }
    }

    fn from_clauses(clauses: &[FolClause], limits: HerbrandLimits) -> Self {
        let mut signature = BTreeSet::new();
        for clause in clauses {
            for literal in clause.literals() {
                for t in literal.atom().terms() {
                    t.collect_functions(&mut signature);
                }
            }
        }
        if !signature.iter().any(|(_, arity)| *arity == 0) {
            let mut names = FreshSymbols::new(
                "__herbrand",
                signature.iter().map(|(n, _)| n.clone()).collect(),
            );
            signature.insert((names.next(), 0));
        }
        TermLayers::new(signature, Vec::new(), limits)
    }

    fn into_universe(mut self) -> Result<BTreeSet<FolTerm>, FolError> {
        while self.advance()? {}
        Ok(self.terms.into_iter().map(|(term, _)| term).collect())
    }

    fn expand(mut self, clauses: &[FolClause]) -> Result<BTreeSet<FolClause>, FolError> {
        let mut budget = symrs_core::WorkGuard::with_limit(Some(self.limits.max_instances));
        let mut result = BTreeSet::new();
        let clauses: Vec<_> = clauses
            .iter()
            .map(|clause| (clause, clause.variables().into_iter().collect::<Vec<_>>()))
            .collect();
        let mut previous = 0;
        while self.advance()? {
            for (clause, variables) in &clauses {
                combinations(self.terms.len(), variables.len(), |choices| {
                    if previous != 0 && choices.iter().all(|&i| i < previous) {
                        return Ok(());
                    }
                    spend(&mut budget, 1, "Herbrand instances")?;
                    let sigma = variables
                        .iter()
                        .cloned()
                        .zip(choices.iter().map(|&i| self.terms[i].0.clone()))
                        .collect();
                    result.insert(clause.substitute(&sigma));
                    Ok(())
                })?;
            }
            previous = self.terms.len();
        }
        Ok(result)
    }

    pub(super) fn add_constant(&mut self, name: String) {
        self.signature.insert((name, 0));
        // New delta witnesses can create missing terms at every depth.
        self.depth = None;
    }

    pub(super) fn get(&self, index: usize) -> Option<&FolTerm> {
        self.terms.get(index).map(|(term, _)| term)
    }

    /// Append the next nonempty depth layer, charging only genuinely new terms.
    pub(super) fn advance(&mut self) -> Result<bool, FolError> {
        while self.depth.is_none_or(|depth| depth < self.limits.max_depth) {
            let depth = self.depth.map_or(0, |d| d + 1);
            let known: BTreeSet<_> = self
                .terms
                .iter()
                .filter(|(_, d)| *d == depth)
                .map(|(term, _)| term)
                .collect();
            let mut budget =
                symrs_core::WorkGuard::with_limit(Some(self.limits.max_terms - self.terms.len()));
            let mut layer = Vec::new();
            let mut add = |term: FolTerm| -> Result<(), FolError> {
                if !known.contains(&term) {
                    spend(&mut budget, 1, "Herbrand terms")?;
                    layer.push((term, depth));
                }
                Ok(())
            };
            if depth == 0 {
                for (name, _) in self.signature.iter().filter(|(_, arity)| *arity == 0) {
                    add(FolTerm::constant(name))?;
                }
            } else {
                let children: Vec<_> = self.terms.iter().filter(|(_, d)| *d < depth).collect();
                for (name, arity) in self.signature.iter().filter(|(_, arity)| *arity > 0) {
                    combinations(children.len(), *arity, |indices| {
                        if indices.iter().any(|&i| children[i].1 == depth - 1) {
                            add(FolTerm::Func(
                                name.clone(),
                                indices.iter().map(|&i| children[i].0.clone()).collect(),
                            ))?;
                        }
                        Ok(())
                    })?;
                }
            }
            self.depth = Some(depth);
            if !layer.is_empty() {
                self.terms.extend(layer);
                return Ok(true);
            }
            if known.is_empty() {
                break;
            }
        }
        Ok(false)
    }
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
        symrs_core::check_cancelled()?;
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
        let generated = herbrand_universe(&clauses, limits.with_max_depth(5)).unwrap();
        assert_eq!(generated.len(), 6);
        assert!(generated.contains(&f(f(f(a.clone())))));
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

    #[test]
    fn expansion_charges_each_substitution_once_across_layers() {
        let a = FolTerm::constant("a");
        let x = FolTerm::Var("x".into());
        let y = FolTerm::Var("y".into());
        let clause =
            |args| FolClause::new([FolLiteral::new(true, FolAtom::Pred("p".into(), args))]);
        let clauses = [
            clause(vec![a]),
            clause(vec![x, FolTerm::Func("f".into(), vec![y])]),
        ];
        let limits = HerbrandLimits::default()
            .with_max_depth(2)
            .with_max_instances(10);
        assert_eq!(herbrand_expansion(&clauses, limits).unwrap().len(), 10);
        assert_eq!(
            herbrand_expansion(&clauses, limits.with_max_instances(9)),
            Err(FolError::Limit("Herbrand instances"))
        );
        // No depth-one terms should be attempted if the initial instances exhaust the budget.
        assert_eq!(
            herbrand_expansion(&clauses, limits.with_max_terms(1).with_max_instances(1)),
            Err(FolError::Limit("Herbrand instances"))
        );
    }

    #[test]
    fn fresh_constants_reopen_shallow_layers_without_recharging_old_terms() {
        let limits = HerbrandLimits::default()
            .with_max_terms(6)
            .with_max_depth(1);
        let mut layers = TermLayers::new(
            BTreeSet::from([("a".into(), 0), ("f".into(), 2)]),
            vec![],
            limits,
        );
        assert!(layers.advance().unwrap());
        assert!(layers.advance().unwrap());
        assert!(!layers.advance().unwrap());
        layers.add_constant("b".into());
        assert!(layers.advance().unwrap());
        assert_eq!(layers.get(2), Some(&FolTerm::constant("b")));
        assert!(layers.advance().unwrap());
        assert!(layers.get(5).is_some());
        assert!(!layers.advance().unwrap());
    }
}
