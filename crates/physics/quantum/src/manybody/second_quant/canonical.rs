//! Kronecker constraint elimination and signed alpha-normal forms for monomials.

use super::{
    Delta, Index, IndexLabel, LadderKind, OrbitalSpace, SqContext, SqError, SqTerm, Statistics,
};
use std::collections::{BTreeMap, BTreeSet};
use symrs::math::combinatorics::canonical::ColorPartition;

pub(in crate::manybody) fn canonical(
    source: &SqTerm,
    statistics: Statistics,
    budget: &mut SqContext,
) -> Result<Option<(SqTerm, bool)>, SqError> {
    let mut term = budget.resolve_term(source)?;
    if !eliminate_deltas(&mut term) {
        return Ok(None);
    }
    let dummies = DummyIndices::new(&term);
    if dummies.ids.is_empty() {
        return Ok(order(&mut term, Some(statistics)).map(|negative| (term, negative)));
    }
    let mut cells = ColorPartition::new(dummies.ids.keys().map(|index| index.space));
    cells.refine(|colors, _| {
        dummies
            .ids
            .keys()
            .map(|&focus| {
                budget.step()?;
                Ok::<_, SqError>(dummies.profile(&term, focus, colors))
            })
            .collect()
    })?;
    cells.signed_minimum(|labels| {
        budget.step()?;
        let mut candidate = term.clone();
        dummies.relabel(&mut candidate, labels, None);
        Ok(order(&mut candidate, Some(statistics)).map(|negative| (candidate, negative)))
    })
}

/// Dense vertex IDs and labels use the same ordering for incidence profiles
/// and for the final signed permutation of a term.
struct DummyIndices<'a> {
    ids: BTreeMap<&'a Index, usize>,
}

impl<'a> DummyIndices<'a> {
    fn new(term: &'a SqTerm) -> Self {
        let mut ids: BTreeMap<_, _> = term
            .indices()
            .filter(|i| i.is_dummy())
            .map(|i| (i, 0))
            .collect();
        for (i, id) in ids.values_mut().enumerate() {
            *id = i;
        }
        Self { ids }
    }

    fn profile(&self, term: &SqTerm, focus: &Index, colors: &[usize]) -> SqTerm {
        let mut neighborhood = term.neighborhood(focus);
        self.relabel(&mut neighborhood, colors, Some(focus));
        order(&mut neighborhood, None);
        neighborhood
    }

    fn relabel(&self, term: &mut SqTerm, labels: &[usize], focus: Option<&Index>) {
        term.map_indices(|i| match self.ids.get(i) {
            Some(&id) => Index::generated(
                i.space,
                if Some(i) == focus {
                    usize::MAX
                } else {
                    labels[id]
                },
            ),
            None => i.clone(),
        });
    }
}

fn eliminate_deltas(term: &mut SqTerm) -> bool {
    if term.deltas.is_empty() {
        return true;
    }
    let used = term.factor_indices().cloned().collect::<BTreeSet<_>>();
    let mut fresh = term
        .indices()
        .filter_map(|i| match i.label {
            IndexLabel::Generated(id) => Some(id + 1),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    let mut relations = BTreeMap::<Index, Vec<(Index, OrbitalSpace)>>::new();
    for delta in std::mem::take(&mut term.deltas) {
        relations
            .entry(delta.left.clone())
            .or_default()
            .push((delta.right.clone(), delta.space));
        relations
            .entry(delta.right)
            .or_default()
            .push((delta.left, delta.space));
    }
    let mut replace = BTreeMap::new();
    let mut residual = Vec::new();
    while let Some(seed) = relations.keys().next().cloned() {
        let Some((component, space)) = component(seed, &mut relations) else {
            return false;
        };
        let external: Vec<_> = component.iter().filter(|i| !i.is_dummy()).collect();
        let concrete: BTreeSet<_> = external
            .iter()
            .filter_map(|i| {
                if let IndexLabel::Concrete(id) = i.label {
                    Some(id)
                } else {
                    None
                }
            })
            .collect();
        if concrete.len() > 1 {
            return false;
        }
        if let Some(&anchor) = external.iter().min_by_key(|i| {
            (
                !matches!(i.label, IndexLabel::Concrete(_)),
                i.space != space,
                *i,
            )
        }) {
            residual.extend(
                external
                    .into_iter()
                    .filter(|&i| i != anchor && !same_concrete(i, anchor))
                    .map(|i| Delta::equality(anchor.clone(), i.clone())),
            );
            if anchor.space != space {
                residual.push(Delta::restricted(anchor.clone(), anchor.clone(), space));
            }
            replace.extend(component.iter().map(|i| (i.clone(), anchor.clone())));
        } else {
            let anchor = Index::generated(space, fresh);
            fresh += 1;
            if component.is_disjoint(&used) {
                // A disconnected summed equality is the dimension of its subspace.
                residual.push(Delta::equality(anchor.clone(), anchor.clone()));
            }
            replace.extend(component.into_iter().map(|i| (i, anchor.clone())));
        }
    }
    term.map_indices(|i| replace.get(i).unwrap_or(i).clone());
    term.deltas = residual;
    true
}

fn component(
    seed: Index,
    relations: &mut BTreeMap<Index, Vec<(Index, OrbitalSpace)>>,
) -> Option<(BTreeSet<Index>, OrbitalSpace)> {
    let mut component = BTreeSet::new();
    let mut space = OrbitalSpace::General;
    let mut pending = vec![seed];
    while let Some(index) = pending.pop() {
        if let Some(neighbors) = relations.remove(&index) {
            space = space.intersection(index.space)?;
            component.insert(index);
            for (neighbor, constraint) in neighbors {
                space = space.intersection(constraint)?;
                pending.push(neighbor);
            }
        }
    }
    Some((component, space))
}

fn same_concrete(left: &Index, right: &Index) -> bool {
    matches!((&left.label, &right.label), (IndexLabel::Concrete(p), IndexLabel::Concrete(q)) if p == q)
}

// Without statistics we normalize only the unsigned incidence structure,
// whose temporary labels deliberately identify distinct dummy indices.
fn order(term: &mut SqTerm, statistics: Option<Statistics>) -> Option<bool> {
    let mut negative = false;
    for tensor in &mut term.tensors {
        negative ^= tensor.order_alternating(statistics.is_some())?;
    }
    term.tensors.sort_unstable();
    term.deltas.sort_unstable();
    for block in &mut term.blocks {
        negative ^= block.order_word(statistics == Some(Statistics::Fermionic))?;
    }
    Some(negative)
}

impl super::Tensor {
    fn order_alternating(&mut self, reject_repeated: bool) -> Option<bool> {
        let mut negative = false;
        for group in &self.alternating {
            for right in 1..group.len() {
                for pair in group[..=right].windows(2).rev() {
                    match self.indices[pair[0]].cmp(&self.indices[pair[1]]) {
                        std::cmp::Ordering::Greater => {
                            self.indices.swap(pair[0], pair[1]);
                            negative = !negative;
                        }
                        std::cmp::Ordering::Equal if reject_repeated => return None,
                        _ => break,
                    }
                }
            }
        }
        Some(negative)
    }
}

impl super::OperatorBlock {
    fn order_word(&mut self, fermionic: bool) -> Option<bool> {
        let mut negative = false;
        let Some(vacuum) = self.vacuum else {
            return Some(false);
        };
        let role = |op: &super::Ladder| match op.quasi_kind(vacuum) {
            Some(LadderKind::Create) => 0,
            None => 1,
            Some(LadderKind::Annihilate) => 2,
        };
        for right in 1..self.word.len() {
            for left in (0..right).rev() {
                let a = &self.word[left];
                let b = &self.word[left + 1];
                match (role(a), a).cmp(&(role(b), b)) {
                    std::cmp::Ordering::Greater => {
                        self.word.swap(left, left + 1);
                        negative ^= fermionic;
                    }
                    std::cmp::Ordering::Equal if fermionic => {
                        return None;
                    }
                    _ => break,
                }
            }
        }
        Some(negative)
    }
}
