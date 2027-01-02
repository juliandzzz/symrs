use super::CellularChains;
use super::chains::{alternating_faces, boundary_from_incidence};
use crate::{Result, TopologyError};

/// A finite Δ-complex, allowing distinct simplices with the same vertices and
/// identifications among faces of one simplex.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DeltaComplex {
    faces: Vec<Vec<Vec<usize>>>,
    chains: CellularChains,
}

impl DeltaComplex {
    /// `faces[k - 1][s][i]` is the index of the face obtained by omitting the
    /// `i`th vertex of the `s`th `k`-simplex. The ordered face maps must satisfy
    /// the simplicial identities (no degeneracy maps are needed).
    ///
    /// # Errors
    /// Rejects missing or extra face indices, absent faces, and face maps
    /// violating the simplicial identities. Boundary matrices must fit in memory.
    pub fn new(vertex_count: usize, faces: Vec<Vec<Vec<usize>>>) -> Result<Self> {
        let mut cell_counts = vec![vertex_count];
        let mut boundaries = Vec::with_capacity(faces.len());
        for (i, cells) in faces.iter().enumerate() {
            let degree = i + 1;
            let lower_count = cell_counts[i];
            for (index, cell) in cells.iter().enumerate() {
                if cell.len() != degree + 1 {
                    return Err(TopologyError::InvalidCell { degree, index });
                }
                for &face in cell {
                    if face >= lower_count {
                        return Err(TopologyError::InvalidCell {
                            degree: degree - 1,
                            index: face,
                        });
                    }
                }
                if i > 0 && !compatible_faces(cell, &faces[i - 1]) {
                    return Err(TopologyError::InvalidCell { degree, index });
                }
            }
            boundaries.push(boundary_from_incidence(lower_count, cells.len(), |col| {
                alternating_faces(cells[col].iter().copied())
            })?);
            cell_counts.push(cells.len());
        }
        let chains = CellularChains::from_sparse(cell_counts, boundaries)?;
        Ok(Self { faces, chains })
    }

    /// The ordered list of codimension-one face indices per cell of this degree.
    #[must_use]
    pub fn faces(&self, degree: usize) -> &[Vec<usize>] {
        degree
            .checked_sub(1)
            .and_then(|i| self.faces.get(i))
            .map_or(&[], Vec::as_slice)
    }

    /// The oriented chains in degree-wise input order.
    #[must_use]
    pub fn cellular_chains(&self) -> &CellularChains {
        &self.chains
    }
}

fn compatible_faces(cell: &[usize], lower_faces: &[Vec<usize>]) -> bool {
    (0..cell.len()).all(|j| (0..j).all(|i| lower_faces[cell[j]][i] == lower_faces[cell[i]][j - 1]))
}
