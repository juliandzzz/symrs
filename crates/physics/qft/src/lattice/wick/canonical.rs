//! Exact signed canonicalization under renaming of scoped bound indices.

use std::collections::BTreeMap;

use super::{WickError, WickIndex, network::Factor};

pub(super) type Network = Vec<Factor<WickIndex<usize>>>;

/// Return the normalized network and its tensor sign, or zero when an odd symmetry
/// fixes the canonical network. Graph vertex labels and free indices are pinned.
pub(super) fn canonicalize(
    factors: &Network,
    count: usize,
    remaining: &mut usize,
) -> Result<Option<(Network, i8)>, WickError> {
    if count == 0 {
        return Ok(label(factors, &[]));
    }
    let cells = refine(factors, count);
    let candidates = super::factorial_product(cells.iter().map(Vec::len), *remaining)
        .ok_or(WickError::CanonicalLimit)?;
    *remaining -= candidates;
    let mut best: Option<(Network, i8)> = None;
    let ends = cells
        .iter()
        .scan(0, |end, cell| {
            *end += cell.len();
            Some(std::iter::repeat_n(*end, cell.len()))
        })
        .flatten()
        .collect::<Vec<_>>();
    let mut order = cells.into_iter().flatten().collect::<Vec<_>>();
    let mut mapping = vec![0; count];
    enumerate(&mut order, &ends, &mut mapping, 0, &mut |mapping| {
        let Some((candidate, sign)) = label(factors, mapping) else {
            return;
        };
        match &mut best {
            Some((old, old_sign)) if *old == candidate => {
                if *old_sign != sign {
                    *old_sign = 0;
                }
            }
            Some((old, _)) if *old < candidate => {}
            _ => best = Some((candidate, sign)),
        }
    });
    Ok(best.filter(|(_, sign)| *sign != 0))
}

fn label(factors: &Network, mapping: &[usize]) -> Option<(Network, i8)> {
    let mut sign = 1;
    let mut key = Vec::with_capacity(factors.len());
    for factor in factors {
        let mut factor = factor.map(|_, index| rename(index, |id| mapping[id]));
        sign *= factor.canonical_slots();
        if sign == 0 {
            return None;
        }
        key.push(factor);
    }
    key.sort_unstable();
    Some((key, sign))
}

fn rename<T>(index: &WickIndex<usize>, dummy: impl FnOnce(usize) -> T) -> WickIndex<T> {
    match index {
        WickIndex::Fixed(number) => WickIndex::Fixed(*number),
        WickIndex::Free(name) => WickIndex::Free(name.clone()),
        WickIndex::Dummy(id) => WickIndex::Dummy(dummy(*id)),
    }
}

// Refine each dummy by its incident factors with that dummy marked and all
// other dummies represented by their current class. Only equal stable classes
// can be permuted without changing this invariant.
fn refine(factors: &Network, count: usize) -> Vec<Vec<usize>> {
    let mut colors = vec![0; count];
    loop {
        let mut neighborhoods = vec![Vec::new(); count];
        for factor in factors {
            let mut ids = Vec::with_capacity(4);
            factor.map(|_, index| {
                if let WickIndex::Dummy(id) = index {
                    ids.push(*id);
                }
            });
            ids.sort_unstable();
            ids.dedup();
            for id in ids {
                let mut marked = factor.map(|_, index| rename(index, |j| (colors[j], id == j)));
                marked.canonical_slots();
                neighborhoods[id].push(marked);
            }
        }
        let mut classes = BTreeMap::new();
        for (id, mut neighbors) in neighborhoods.into_iter().enumerate() {
            neighbors.sort_unstable();
            classes
                .entry((colors[id], neighbors))
                .or_insert_with(Vec::new)
                .push(id);
        }
        let cells = classes.into_values().collect::<Vec<_>>();
        let mut refined = vec![0; count];
        for (class, members) in cells.iter().enumerate() {
            for &id in members {
                refined[id] = class;
            }
        }
        if refined == colors {
            return cells;
        }
        colors = refined;
    }
}

fn enumerate(
    cells: &mut [usize],
    ends: &[usize],
    mapping: &mut [usize],
    position: usize,
    visit: &mut impl FnMut(&[usize]),
) {
    if position == cells.len() {
        visit(mapping);
        return;
    }
    for choice in position..ends[position] {
        cells.swap(choice, position);
        mapping[cells[position]] = position;
        enumerate(cells, ends, mapping, position + 1, visit);
        cells.swap(choice, position);
    }
}
