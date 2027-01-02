mod triangulation;

use num_bigint::BigInt;

use super::CellularChains;
use crate::{Result, TopologyError};

/// An edge traversal in the indicated direction relative to its stored orientation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OrientedEdge {
    /// Index among the 1-cells.
    pub edge: usize,
    /// Whether to traverse from target to source.
    pub reversed: bool,
}

/// A CW presentation by cellular chains, optionally specifying its attaching
/// maps through degree two.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CwComplex {
    chains: CellularChains,
    attaching: Option<AttachingWords>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct AttachingWords {
    edges: Vec<[usize; 2]>,
    words: Vec<Vec<OrientedEdge>>,
}

type TwoSkeleton<'a> = (usize, &'a [[usize; 2]], &'a [Vec<OrientedEdge>]);

impl CwComplex {
    /// Records incidence data without specifying homotopy classes of attaching maps.
    #[must_use]
    pub fn new(chains: CellularChains) -> Self {
        Self {
            chains,
            attaching: None,
        }
    }

    /// Records source–target pairs for all edges and closed edge walks for all
    /// 2-cells. Their integral incidences must agree with the given boundaries.
    /// An empty walk attaches constantly at the first vertex.
    ///
    /// # Errors
    /// Rejects missing/extra records, absent endpoints, a walk that does not
    /// close, and endpoint or walk incidences that disagree with the chains.
    pub fn with_attaching_words(
        chains: CellularChains,
        edges: Vec<[usize; 2]>,
        words: Vec<Vec<OrientedEdge>>,
    ) -> Result<Self> {
        let counts = chains.cell_counts();
        let vertex_count = counts.first().copied().unwrap_or(0);
        if edges.len() != counts.get(1).copied().unwrap_or(0)
            || words.len() != counts.get(2).copied().unwrap_or(0)
        {
            return Err(TopologyError::IncompatibleDimensions);
        }
        if let Some(boundary) = chains.try_boundary(1)? {
            for (col, &[from, to]) in edges.iter().enumerate() {
                for index in [from, to] {
                    if index >= vertex_count {
                        return Err(TopologyError::InvalidCell { degree: 0, index });
                    }
                }
                for row in 0..vertex_count {
                    let incidence = i32::from(row == to) - i32::from(row == from);
                    if boundary[(row, col)] != BigInt::from(incidence) {
                        return Err(TopologyError::InvalidCell {
                            degree: 1,
                            index: col,
                        });
                    }
                }
            }
        }
        if let Some(boundary) = chains.try_boundary(2)? {
            for (cell, word) in words.iter().enumerate() {
                let counts = walk_incidence(&edges, word, vertex_count, cell)?;
                if counts
                    .iter()
                    .enumerate()
                    .any(|(row, x)| x != &boundary[(row, cell)])
                {
                    return Err(TopologyError::InvalidAttachingMap { cell });
                }
            }
        }
        Ok(Self {
            chains,
            attaching: Some(AttachingWords { edges, words }),
        })
    }

    /// The chain complex of this CW presentation.
    #[must_use]
    pub fn cellular_chains(&self) -> &CellularChains {
        &self.chains
    }

    /// The 1-cell endpoints `[source, target]`, in cell-index order, when known.
    #[must_use]
    pub fn edges(&self) -> Option<&[[usize; 2]]> {
        Some(&self.attaching.as_ref()?.edges)
    }

    /// The oriented attaching walks for the 2-cells, in cell-index order, when known.
    #[must_use]
    pub fn attaching_words(&self) -> Option<&[Vec<OrientedEdge>]> {
        Some(&self.attaching.as_ref()?.words)
    }

    pub(crate) fn two_skeleton(&self) -> Result<TwoSkeleton<'_>> {
        let counts = self.chains.cell_counts();
        let vertices = counts.first().copied().unwrap_or(0);
        if let Some(attaching) = &self.attaching {
            Ok((vertices, &attaching.edges, &attaching.words))
        } else if counts.iter().skip(1).take(2).all(|&count| count == 0) {
            Ok((vertices, &[], &[]))
        } else {
            Err(TopologyError::MissingAttachingData)
        }
    }
}

fn walk_incidence(
    edges: &[[usize; 2]],
    word: &[OrientedEdge],
    vertex_count: usize,
    cell: usize,
) -> Result<Vec<BigInt>> {
    let invalid = TopologyError::InvalidAttachingMap { cell };
    let mut counts = vec![BigInt::ZERO; edges.len()];
    let mut start = None;
    let mut end = None;
    for &OrientedEdge { edge, reversed } in word {
        let Some(&[from, to]) = edges.get(edge) else {
            return Err(invalid);
        };
        let (from, to) = if reversed { (to, from) } else { (from, to) };
        if end.is_some_and(|last| last != from) {
            return Err(invalid);
        }
        start.get_or_insert(from);
        end = Some(to);
        counts[edge] += if reversed { -1 } else { 1 };
    }
    if start != end || vertex_count == 0 {
        return Err(invalid);
    }
    Ok(counts)
}
