//! Kronecker constraint elimination and signed alpha-normal forms for monomials.

use super::{
    Delta, Index, IndexLabel, LadderKind, OrbitalSpace, SqBudget, SqError, SqTerm, Statistics,
};
use std::collections::{BTreeMap, BTreeSet};

pub(in crate::manybody) fn canonical(
    source: &SqTerm,
    statistics: Statistics,
    budget: &mut SqBudget,
) -> Result<Option<(SqTerm, bool)>, SqError> {
    budget.check_term(source)?;
    let mut term = source.with_resolved_concrete_spaces()?;
    if !eliminate_deltas(&mut term) {
        return Ok(None);
    }
    let dummies = term
        .indices()
        .filter(|i| i.is_dummy())
        .cloned()
        .collect::<BTreeSet<_>>();
    if dummies.is_empty() {
        return Ok(order(&mut term, Some(statistics)).map(|negative| (term, negative)));
    }
    let groups = refine(&term, dummies, budget)?;
    minimize(&term, groups, statistics, budget)
}

fn eliminate_deltas(term: &mut SqTerm) -> bool {
    if term.deltas.is_empty() {
        return true;
    }
    let used = term
        .tensors
        .iter()
        .flat_map(|t| &t.indices)
        .chain(
            term.blocks
                .iter()
                .flat_map(|block| block.word.iter().map(|op| &op.index)),
        )
        .cloned()
        .collect::<BTreeSet<_>>();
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

fn refine(
    term: &SqTerm,
    dummies: BTreeSet<Index>,
    budget: &mut SqBudget,
) -> Result<Vec<Vec<Index>>, SqError> {
    let mut colors: BTreeMap<_, _> = dummies
        .into_iter()
        .map(|i| {
            let space = i.space;
            (i, space as usize)
        })
        .collect();
    let mut old_count = colors.values().collect::<BTreeSet<_>>().len();
    loop {
        let mut partition = BTreeMap::<_, Vec<Index>>::new();
        for (focus, &color) in &colors {
            budget.step()?;
            let mut neighborhood = SqTerm::new(
                term.tensors
                    .iter()
                    .filter(|t| t.indices.contains(focus))
                    .cloned(),
                term.deltas
                    .iter()
                    .filter(|d| &d.left == focus || &d.right == focus)
                    .cloned(),
                term.blocks.iter().cloned(),
            );
            neighborhood.map_indices(|i| match colors.get(i) {
                Some(&c) => Index::generated(i.space, if i == focus { usize::MAX } else { c }),
                None => i.clone(),
            });
            order(&mut neighborhood, None);
            partition
                .entry((color, neighborhood))
                .or_default()
                .push(focus.clone());
        }
        let groups: Vec<_> = partition.into_values().collect();
        if groups.len() == old_count || groups.len() == colors.len() {
            return Ok(groups);
        }
        old_count = groups.len();
        for (color, group) in groups.into_iter().enumerate() {
            for i in group {
                colors.insert(i, color);
            }
        }
    }
}

fn minimize(
    term: &SqTerm,
    mut groups: Vec<Vec<Index>>,
    statistics: Statistics,
    budget: &mut SqBudget,
) -> Result<Option<(SqTerm, bool)>, SqError> {
    let mut best: Option<(SqTerm, bool)> = None;
    loop {
        budget.step()?;
        let labels: BTreeMap<_, _> = groups
            .iter()
            .flatten()
            .enumerate()
            .map(|(id, i)| (i, Index::generated(i.space, id)))
            .collect();
        let mut candidate = term.clone();
        candidate.map_indices(|i| labels.get(i).cloned().unwrap_or_else(|| i.clone()));
        let Some(negative) = order(&mut candidate, Some(statistics)) else {
            return Ok(None);
        };
        match &best {
            Some((key, sign)) if &candidate == key && negative != *sign => return Ok(None),
            Some((key, _)) if &candidate >= key => {}
            _ => best = Some((candidate, negative)),
        }
        if !groups.iter_mut().rev().any(|group| next_permutation(group)) {
            return Ok(best);
        }
    }
}

fn next_permutation<T: Ord>(group: &mut [T]) -> bool {
    let Some(pivot) = group.windows(2).rposition(|pair| pair[0] < pair[1]) else {
        group.reverse();
        return false;
    };
    let successor = group
        .iter()
        .rposition(|value| &group[pivot] < value)
        .expect("ascent exists");
    group.swap(pivot, successor);
    group[pivot + 1..].reverse();
    true
}

// Without statistics we normalize only the unsigned incidence structure,
// whose temporary labels deliberately identify distinct dummy indices.
fn order(term: &mut SqTerm, statistics: Option<Statistics>) -> Option<bool> {
    let mut negative = false;
    for tensor in &mut term.tensors {
        for group in &tensor.alternating {
            for right in 1..group.len() {
                for pair in group[..=right].windows(2).rev() {
                    match tensor.indices[pair[0]].cmp(&tensor.indices[pair[1]]) {
                        std::cmp::Ordering::Greater => {
                            tensor.indices.swap(pair[0], pair[1]);
                            negative = !negative;
                        }
                        std::cmp::Ordering::Equal if statistics.is_some() => return None,
                        _ => break,
                    }
                }
            }
        }
    }
    term.tensors.sort_unstable();
    term.deltas.sort_unstable();
    for block in &mut term.blocks {
        let Some(vacuum) = block.vacuum else {
            continue;
        };
        let role = |op: &super::Ladder| match op.quasi_kind(vacuum) {
            Some(LadderKind::Create) => 0,
            None => 1,
            Some(LadderKind::Annihilate) => 2,
        };
        for right in 1..block.word.len() {
            for left in (0..right).rev() {
                let a = &block.word[left];
                let b = &block.word[left + 1];
                match (role(a), a).cmp(&(role(b), b)) {
                    std::cmp::Ordering::Greater => {
                        block.word.swap(left, left + 1);
                        negative ^= statistics == Some(Statistics::Fermionic);
                    }
                    std::cmp::Ordering::Equal if statistics == Some(Statistics::Fermionic) => {
                        return None;
                    }
                    _ => break,
                }
            }
        }
    }
    Some(negative)
}
