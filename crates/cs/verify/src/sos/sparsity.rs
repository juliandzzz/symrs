//! Term-sparse inner approximations and exact sign symmetries of weighted Gram cones.

use std::collections::hash_map::Entry;
use std::collections::{BTreeSet, HashMap};

use num_traits::Signed;
use symrs_algebra::linear::FieldError;
use symrs_algebra::linear::online_basis::{BitBasis, PivotDirection};
use symrs_core::graph::DirectedGraph;

use crate::polynomial::Work;

use super::basis::{Terms, add_powers};
use super::{Result, SosError};

pub(super) struct Multiplier {
    pub basis: Vec<Vec<u32>>,
    pub factor: Terms,
}

pub(super) type Blocks = Vec<Vec<usize>>;

/// Gram decomposition strategy for scalar SOS and weighted Putinar problems.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SosSparsity {
    /// Try chordal cliques, then extended components, then full sign-symmetry blocks.
    #[default]
    Auto,
    /// Complete the initial term graph by minimum-degree chordal elimination.
    Chordal,
    /// Fill each connected component of the initial term graph.
    Components,
    /// Use one Gram block per nonempty multiplier basis.
    Dense,
}

impl SosSparsity {
    /// At the second step, `columns` also contains all products of the
    /// preceding cliques (including fill edges), not just free multipliers.
    pub(super) fn blocks(
        self,
        target: &Terms,
        columns: &[Terms],
        multipliers: &[Multiplier],
        limit: usize,
        work: &mut Work,
    ) -> Result<Vec<Blocks>> {
        self.blocks_with_hermitian_pairs(target, columns, multipliers, &[], limit, work)
    }

    pub(super) fn blocks_with_hermitian_pairs(
        self,
        target: &Terms,
        columns: &[Terms],
        multipliers: &[Multiplier],
        hermitian_pairs: &[(usize, usize)],
        limit: usize,
        work: &mut Work,
    ) -> Result<Vec<Blocks>> {
        if self == Self::Dense {
            let mut remaining = limit;
            return multipliers
                .iter()
                .map(|m| {
                    let n = m.basis.len();
                    remaining = remaining
                        .checked_sub(super::gram_columns(n)?)
                        .ok_or(SosError::ColumnLimit(limit))?;
                    Ok(if n == 0 {
                        Vec::new()
                    } else {
                        vec![(0..n).collect()]
                    })
                })
                .collect();
        }
        let mut support = BTreeSet::new();
        for column in std::iter::once(target).chain(columns) {
            work.charge(column.len())?;
            support.extend(column.keys().cloned());
        }
        for m in multipliers {
            work.charge(m.basis.len().saturating_mul(m.factor.len()))?;
            for p in &m.basis {
                let diagonal = add_powers(p, p);
                support.extend(m.factor.keys().map(|q| add_powers(&diagonal, q)));
            }
        }
        let mut total_edges = 0usize;
        let mut graphs = Vec::with_capacity(multipliers.len());
        let classes = sign_blocks(target, columns, multipliers, work)?;
        for (m, groups) in multipliers.iter().zip(classes) {
            let n = m.basis.len();
            let mut graph = vec![BTreeSet::new(); n];
            total_edges = total_edges.saturating_add(n);
            if total_edges > limit {
                return Err(SosError::ColumnLimit(limit));
            }
            for (_, i, j) in pairs(&groups) {
                work.charge(m.factor.len().max(1))?;
                let sum = add_powers(&m.basis[i], &m.basis[j]);
                if m.factor
                    .keys()
                    .any(|q| support.contains(&add_powers(&sum, q)))
                {
                    total_edges = total_edges
                        .checked_add(1)
                        .ok_or(SosError::ColumnLimit(limit))?;
                    if total_edges > limit {
                        return Err(SosError::ColumnLimit(limit));
                    }
                    graph[i].insert(j);
                    graph[j].insert(i);
                }
            }
            graphs.push(graph);
        }
        if matches!(self, Self::Auto | Self::Chordal) {
            add_cancelling_edges(
                multipliers,
                &mut graphs,
                hermitian_pairs,
                total_edges,
                limit,
                work,
            )?;
        }
        let mut remaining = limit;
        let mut groups = Vec::with_capacity(graphs.len());
        for graph in graphs {
            let blocks = match self {
                Self::Auto | Self::Chordal => {
                    symrs_core::graph::chordal_fill(graph, |n| {
                        work.charge(n).map_err(SosError::from)
                    })?
                    .cliques
                }
                Self::Components => {
                    DirectedGraph::new(&graph)
                        .strongly_connected_components()?
                        .groups
                }
                Self::Dense => unreachable!("dense blocks bypass the term graph"),
            };
            for block in &blocks {
                let n = block.len();
                remaining = remaining
                    .checked_sub(super::gram_columns(n)?)
                    .ok_or(SosError::ColumnLimit(limit))?;
            }
            groups.push(blocks);
        }
        Ok(groups)
    }
}

/// Sign flips fixing every coefficient monomial form the orthogonal complement
/// of their exponent span over GF(2). Averaging a Gram matrix over these flips
/// preserves PSD and the identity, and kills entries between different cosets.
/// This is the full cone for the given bases, unlike a term-graph relaxation.
pub(super) fn sign_blocks(
    target: &Terms,
    columns: &[Terms],
    multipliers: &[Multiplier],
    work: &mut Work,
) -> Result<Vec<Blocks>> {
    let arity = multipliers
        .iter()
        .find_map(|m| m.basis.first())
        .map_or(0, Vec::len);
    let mut span = BitBasis::new(arity, PivotDirection::Descending);
    let supports = std::iter::once(target)
        .chain(columns)
        .chain(multipliers.iter().map(|m| &m.factor));
    for powers in supports.flat_map(Terms::keys) {
        if span.rank() == arity {
            break;
        }
        work.charge(arity)?;
        span.insert(parity(powers), Vec::new())
            .map_err(parity_error)?;
    }
    // The support maps to zero. Extend its basis on demand, tagging each
    // independent coset by a fresh bit in the preimage maintained by BitBasis.
    let rank = span.rank();
    let mut groups = Vec::with_capacity(multipliers.len());
    for multiplier in multipliers {
        let mut positions = HashMap::new();
        let mut classes = Blocks::new();
        for (i, powers) in multiplier.basis.iter().enumerate() {
            work.charge(arity.max(1))?;
            let column = parity(powers);
            let key = if let Some(key) = span.solve(column.clone()).map_err(parity_error)? {
                key
            } else {
                let bit = span.rank() - rank;
                let mut key = vec![0; bit / 64 + 1];
                key[bit / 64] = 1 << (bit % 64);
                span.insert(column, key.clone()).map_err(parity_error)?;
                key
            };
            let index = *positions.entry(key).or_insert_with(|| {
                classes.push(Vec::new());
                classes.len() - 1
            });
            classes[index].push(i);
        }
        groups.push(classes);
    }
    Ok(groups)
}

fn parity(powers: &[u32]) -> Vec<u64> {
    powers
        .chunks(64)
        .map(|chunk| {
            chunk
                .iter()
                .enumerate()
                .fold(0, |word, (i, &power)| word | (u64::from(power & 1) << i))
        })
        .collect()
}

fn parity_error(error: FieldError<std::convert::Infallible>) -> SosError {
    match error {
        FieldError::Cancelled(e) => e.into(),
        FieldError::Shape(_) => SosError::AllocationLimit,
        FieldError::NonUnit => unreachable!("binary bases pivot on set bits"),
        FieldError::Arithmetic(e) => match e {},
    }
}

fn pairs(groups: &Blocks) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
    groups.iter().enumerate().flat_map(|(class, group)| {
        group
            .iter()
            .enumerate()
            .flat_map(move |(offset, &i)| group[..offset].iter().map(move |&j| (class, i, j)))
    })
}

enum PairSlot {
    One(usize, usize, usize, usize),
    Many(Vec<(usize, usize, usize, usize)>),
}

/// Restore edges for non-adjacent same-component basis pairs whose shifted
/// monomial product cancels against another component's pair or a paired
/// Hermitian realification coordinate pair `(u_k, v_k)`.
fn add_cancelling_edges(
    multipliers: &[Multiplier],
    graphs: &mut [Vec<BTreeSet<usize>>],
    hermitian_pairs: &[(usize, usize)],
    mut total_edges: usize,
    limit: usize,
    work: &mut Work,
) -> Result<()> {
    let mut collisions: HashMap<Vec<u32>, PairSlot> = HashMap::new();
    for (m_idx, (m, graph)) in multipliers.iter().zip(graphs.iter()).enumerate() {
        let groups = DirectedGraph::new(graph)
            .strongly_connected_components()?
            .groups;
        for (comp, i, j) in pairs(&groups) {
            work.charge(m.factor.len().max(1))?;
            if graph[i].contains(&j) {
                continue;
            }
            let sum = add_powers(&m.basis[i], &m.basis[j]);
            for q in m.factor.keys() {
                let product = add_powers(&sum, q);
                match collisions.entry(product) {
                    Entry::Vacant(slot) => {
                        slot.insert(PairSlot::One(m_idx, comp, i, j));
                    }
                    Entry::Occupied(mut slot) => match slot.get_mut() {
                        PairSlot::One(pm, pc, pi, pj) => {
                            *slot.get_mut() =
                                PairSlot::Many(vec![(*pm, *pc, *pi, *pj), (m_idx, comp, i, j)]);
                        }
                        PairSlot::Many(pairs) => pairs.push((m_idx, comp, i, j)),
                    },
                }
            }
        }
    }
    for (product, slot) in collisions {
        symrs_core::check_cancelled()?;
        let PairSlot::Many(pairs) = slot else {
            continue;
        };
        let (first_m, first_c, _, _) = pairs[0];
        let cross_component = pairs
            .iter()
            .any(|&(m, c, _, _)| m != first_m || c != first_c);
        let hermitian_skew = !hermitian_pairs.is_empty()
            && hermitian_pairs.iter().any(|&(u, v)| {
                product.get(u).copied() == Some(1) && product.get(v).copied() == Some(1)
            });
        if !cross_component && !hermitian_skew {
            continue;
        }
        for (m_idx, _, i, j) in pairs {
            if graphs[m_idx][i].insert(j) {
                graphs[m_idx][j].insert(i);
                total_edges = total_edges
                    .checked_add(1)
                    .ok_or(SosError::ColumnLimit(limit))?;
                if total_edges > limit {
                    return Err(SosError::ColumnLimit(limit));
                }
            }
        }
    }
    Ok(())
}

/// If all factors have nonnegative coefficients, a missing monomial with no
/// off-diagonal source forces every contributing PSD diagonal to zero. Its
/// entire row then vanishes, which can expose another forced diagonal.
pub(super) fn prune_diagonals(
    target: &Terms,
    multipliers: &mut [Multiplier],
    work: &mut Work,
) -> Result<()> {
    if multipliers
        .iter()
        .any(|m| m.factor.values().any(Signed::is_negative))
    {
        return Ok(());
    }
    loop {
        let mut missing = BTreeSet::new();
        for m in multipliers.iter() {
            let n = m.basis.len();
            work.charge((super::gram_columns(n)?).saturating_mul(m.factor.len()))?;
            for p in &m.basis {
                let diagonal = add_powers(p, p);
                for weight in m.factor.keys() {
                    let powers = add_powers(&diagonal, weight);
                    if !target.contains_key(&powers) {
                        missing.insert(powers);
                    }
                }
            }
        }
        for m in multipliers.iter() {
            for (i, p) in m.basis.iter().enumerate() {
                symrs_core::check_cancelled()?;
                for q in &m.basis[..i] {
                    let sum = add_powers(p, q);
                    for weight in m.factor.keys() {
                        missing.remove(&add_powers(&sum, weight));
                    }
                }
            }
        }
        if missing.is_empty() {
            return Ok(());
        }
        for m in multipliers.iter_mut() {
            m.basis.retain(|p| {
                let diagonal = add_powers(p, p);
                !m.factor
                    .keys()
                    .any(|weight| missing.contains(&add_powers(&diagonal, weight)))
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sos::{SosOptions, decompose_sos};
    use crate::test_support::{n, p, pow, v};
    use symrs::Expr;

    #[test]
    fn sign_characters_include_generators_and_unrestricted_columns() {
        for width in [13, 69, 135] {
            let powers = |indices: &[usize]| {
                let mut row = vec![0; width];
                for &i in indices {
                    row[i] += 1;
                }
                row
            };
            let term = |indices: &[usize]| Terms::from([(powers(indices), num_traits::One::one())]);
            let basis: Vec<_> = (0..width)
                .map(|i| powers(&[i]))
                .chain([powers(&[])])
                .collect();
            let (middle, last) = (width / 2, width - 1);
            let target = term(&[0, middle]);
            let multipliers = [
                Multiplier {
                    basis: basis.clone(),
                    factor: term(&[]),
                },
                Multiplier {
                    basis,
                    factor: term(&[middle, last]),
                },
            ];
            let options = SosOptions::unbounded();
            // The product x0*x_last is absent, but its character vanishes
            // in the span of the target and the second multiplier.
            for columns in [vec![], vec![term(&[last])]] {
                let mut connected = vec![0, middle, last];
                if !columns.is_empty() {
                    connected.push(width);
                }
                let groups =
                    sign_blocks(&target, &columns, &multipliers, &mut options.work()).unwrap();
                for blocks in groups {
                    assert_eq!(blocks[0], connected);
                    assert_eq!(blocks.len(), width + 2 - connected.len());
                    assert!(blocks[1..].iter().all(|block| block.len() == 1));
                }
            }
        }
    }

    #[test]
    fn auto_fallback_does_not_allocate_cross_character_entries() {
        for (width, linked) in [(25, false), (68, true), (99, false)] {
            let axes: Vec<_> = (0..width).map(|i| v(&format!("q{i}"))).collect();
            let mut terms: Vec<_> = axes.iter().map(|x| pow(x.clone(), 2)).collect();
            if linked {
                for i in [width / 2, width - 1] {
                    terms.push(Expr::mul([axes[0].clone(), axes[i].clone()]));
                }
            }
            let options = SosOptions::new(width + if linked { 3 } else { 0 }, 80, 65_536);
            let sum = Expr::add(terms);
            let target = p(sum.clone());
            let proof = decompose_sos(&target, options).unwrap().unwrap();
            assert!(proof.verify(&target).unwrap());
            // Neither sparse attempt can certify a negative form. The last
            // attempt must still fit the exact symmetry-reduced column budget.
            let negative = p(Expr::mul([n(-1), sum]));
            assert!(decompose_sos(&negative, options).unwrap().is_none());
            assert!(matches!(
                decompose_sos(&negative, options.with_sparsity(SosSparsity::Dense)),
                Err(SosError::ColumnLimit(_))
            ));
        }
    }
}
