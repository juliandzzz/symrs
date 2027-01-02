//! Exact signed canonicalization under renaming of scoped bound indices.

use symrs::math::combinatorics::canonical::ColorPartition;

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
    let mut cells = ColorPartition::new(std::iter::repeat_n((), count));
    cells.refine(|colors, _| {
        symrs_core::check_cancelled()?;
        Ok::<_, WickError>(profiles(factors, colors))
    })?;
    let candidates = super::factorial_product(cells.cell_sizes(), *remaining)
        .ok_or(WickError::CanonicalLimit)?;
    *remaining -= candidates;
    cells.signed_minimum(|mapping| {
        symrs_core::check_cancelled()?;
        Ok(label(factors, mapping))
    })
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
type MarkedFactor = Factor<WickIndex<(usize, bool)>>;
fn profiles(factors: &Network, colors: &[usize]) -> Vec<Vec<MarkedFactor>> {
    let mut neighborhoods = vec![Vec::new(); colors.len()];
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
    for neighbors in &mut neighborhoods {
        neighbors.sort_unstable();
    }
    neighborhoods
}
