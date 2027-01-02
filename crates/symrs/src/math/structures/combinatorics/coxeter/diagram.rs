use std::collections::VecDeque;

use thiserror::Error;

const MAX_RANK: usize = 256;

/// Invalid input or a computation outside the supported resource domain.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum CoxeterError {
    /// The active cancellation scope interrupted the computation.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    #[error("row {row} has {actual} entries, expected {expected}")]
    MatrixShape {
        row: usize,
        actual: usize,
        expected: usize,
    },
    #[error("invalid Coxeter matrix entry at ({row}, {column})")]
    CoxeterEntry { row: usize, column: usize },
    #[error("invalid Cartan matrix entry at ({row}, {column})")]
    CartanEntry { row: usize, column: usize },
    #[error("rank {rank} is invalid for this Coxeter family (minimum {minimum})")]
    InvalidRank { rank: usize, minimum: usize },
    #[error("finite dihedral exponent must be at least 2, got {0}")]
    InvalidDihedralExponent(usize),
    #[error("generator index {index} is out of bounds for rank {rank}")]
    GeneratorIndex { index: usize, rank: usize },
    #[error("element belongs to a different Coxeter system")]
    DifferentSystem,
    #[error("the common cyclotomic order exceeds {maximum}")]
    CyclotomicOrderLimit { maximum: usize },
    #[error("this operation requires a finite Coxeter group")]
    RequiresFiniteGroup,
    #[error("Coxeter expansion exceeded the configured limit of {maximum} elements")]
    ElementLimitExceeded { maximum: usize },
    #[error("Coxeter matrix rank exceeds {maximum}")]
    RankLimitExceeded { maximum: usize },
}

/// A symmetric Coxeter matrix: diagonal entries are 1, off-diagonal entries
/// are at least 2 or are 0 to denote infinite order.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct CoxeterMatrix(Vec<Vec<usize>>);

/// Named finite Coxeter diagrams and the affine A family.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum CoxeterType {
    A(usize),
    B(usize),
    D(usize),
    E6,
    E7,
    E8,
    F4,
    H3,
    H4,
    I2(usize),
    AffineA(usize),
}

impl CoxeterMatrix {
    /// Validate a matrix in the zero-means-infinity convention.
    pub fn new(rows: Vec<Vec<usize>>) -> Result<Self, CoxeterError> {
        check_shape(&rows)?;
        for (i, row) in rows.iter().enumerate() {
            if row[i] != 1 {
                return Err(CoxeterError::CoxeterEntry { row: i, column: i });
            }
            for j in 0..i {
                if row[j] == 1 || row[j] != rows[j][i] {
                    return Err(CoxeterError::CoxeterEntry { row: i, column: j });
                }
            }
        }
        Ok(Self(rows))
    }

    /// Obtain the associated Coxeter matrix of a generalized integral Cartan matrix.
    /// Opposite entries with product 0, 1, 2, or 3 give orders 2, 3, 4, or 6;
    /// product at least 4 specifies infinite order.
    pub fn from_cartan(rows: &[impl AsRef<[i64]>]) -> Result<Self, CoxeterError> {
        check_shape(rows)?;
        let mut matrix = diagram(rows.len(), []);
        for (i, row) in rows.iter().enumerate() {
            let row = row.as_ref();
            if row[i] != 2 {
                return Err(CoxeterError::CartanEntry { row: i, column: i });
            }
            for j in 0..i {
                let (a, b) = (row[j], rows[j].as_ref()[i]);
                if a > 0 || b > 0 || (a == 0) != (b == 0) {
                    return Err(CoxeterError::CartanEntry { row: i, column: j });
                }
                let m = match i128::from(a) * i128::from(b) {
                    0 => 2,
                    1 => 3,
                    2 => 4,
                    3 => 6,
                    _ => 0,
                };
                matrix.0[i][j] = m;
                matrix.0[j][i] = m;
            }
        }
        Ok(matrix)
    }

    /// The standard numbering is a chain for A, B, F, H and I, with the
    /// exceptional edge first in B and H. D branches at `rank - 3`; E
    /// appends its short arm to generator 2 of the remaining chain.
    pub fn of_type(kind: CoxeterType) -> Result<Self, CoxeterError> {
        use CoxeterType::*;
        match kind {
            A(rank) | B(rank) | D(rank) => check_rank(rank)?,
            AffineA(rank) => check_rank(rank.saturating_add(1))?,
            _ => {}
        }
        Ok(match kind {
            A(rank) => path(rank, 3),
            B(rank) => {
                require_rank(rank, 1)?;
                path(rank, 4)
            }
            D(rank) => {
                require_rank(rank, 4)?;
                let mut matrix = path(rank - 1, 3);
                matrix.add_leaf(rank - 3, 3);
                matrix
            }
            E6 | E7 | E8 => {
                let rank = match kind {
                    E6 => 6,
                    E7 => 7,
                    _ => 8,
                };
                let mut matrix = path(rank - 1, 3);
                matrix.add_leaf(2, 3);
                matrix
            }
            F4 => diagram(4, [(0, 1, 3), (1, 2, 4), (2, 3, 3)]),
            H3 => path(3, 5),
            H4 => path(4, 5),
            I2(m) => {
                if m < 2 {
                    return Err(CoxeterError::InvalidDihedralExponent(m));
                }
                path(2, m)
            }
            AffineA(rank) => {
                require_rank(rank, 1)?;
                if rank == 1 {
                    path(2, 0)
                } else {
                    diagram(
                        rank + 1,
                        (0..rank).map(|i| (i, i + 1, 3)).chain([(rank, 0, 3)]),
                    )
                }
            }
        })
    }

    /// The rank (number of generators).
    pub fn rank(&self) -> usize {
        self.0.len()
    }

    /// Matrix entries indexed by zero-based generator indices.
    pub fn rows(&self) -> &[Vec<usize>] {
        &self.0
    }

    pub(super) fn finite_exponents(&self) -> Option<Vec<usize>> {
        let neighbors = self.diagram_edges();
        let mut exponents = Vec::new();
        for component in connected_components(&neighbors) {
            exponents.extend(irreducible_exponents(&neighbors, &component)?);
        }
        Some(exponents)
    }

    pub(super) fn components(&self) -> Vec<Vec<usize>> {
        connected_components(&self.diagram_edges())
    }

    fn diagram_edges(&self) -> Vec<Vec<(usize, usize)>> {
        self.0
            .iter()
            .enumerate()
            .map(|(i, row)| {
                row.iter()
                    .enumerate()
                    .filter_map(|(j, &m)| (i != j && m != 2).then_some((j, m)))
                    .collect()
            })
            .collect()
    }

    fn add_leaf(&mut self, parent: usize, m: usize) {
        let rank = self.rank();
        for (i, row) in self.0.iter_mut().enumerate() {
            row.push(if i == parent { m } else { 2 });
        }
        let mut leaf = vec![2; rank + 1];
        leaf[parent] = m;
        leaf[rank] = 1;
        self.0.push(leaf);
    }
}

fn check_shape<T>(rows: &[impl AsRef<[T]>]) -> Result<(), CoxeterError> {
    check_rank(rows.len())?;
    for (row, entries) in rows.iter().enumerate() {
        let actual = entries.as_ref().len();
        if actual != rows.len() {
            return Err(CoxeterError::MatrixShape {
                row,
                actual,
                expected: rows.len(),
            });
        }
    }
    Ok(())
}

fn check_rank(rank: usize) -> Result<(), CoxeterError> {
    if rank <= MAX_RANK {
        Ok(())
    } else {
        Err(CoxeterError::RankLimitExceeded { maximum: MAX_RANK })
    }
}

fn require_rank(rank: usize, minimum: usize) -> Result<(), CoxeterError> {
    if rank < minimum {
        Err(CoxeterError::InvalidRank { rank, minimum })
    } else {
        Ok(())
    }
}

fn path(rank: usize, first: usize) -> CoxeterMatrix {
    diagram(
        rank,
        (1..rank).map(|i| (i - 1, i, if i == 1 { first } else { 3 })),
    )
}

fn diagram(rank: usize, edges: impl IntoIterator<Item = (usize, usize, usize)>) -> CoxeterMatrix {
    let mut rows = vec![vec![2; rank]; rank];
    for (i, row) in rows.iter_mut().enumerate() {
        row[i] = 1;
    }
    for (i, j, m) in edges {
        rows[i][j] = m;
        rows[j][i] = m;
    }
    CoxeterMatrix(rows)
}

fn connected_components(neighbors: &[Vec<(usize, usize)>]) -> Vec<Vec<usize>> {
    let mut visited = vec![false; neighbors.len()];
    let mut components = Vec::new();
    for i in 0..neighbors.len() {
        if !visited[i] {
            components.push(connected_component(neighbors, &mut visited, i));
        }
    }
    components
}

fn connected_component(
    neighbors: &[Vec<(usize, usize)>],
    visited: &mut [bool],
    start: usize,
) -> Vec<usize> {
    let mut queue = VecDeque::from([start]);
    visited[start] = true;
    let mut component = Vec::new();
    while let Some(i) = queue.pop_front() {
        component.push(i);
        for &(j, _) in &neighbors[i] {
            if !std::mem::replace(&mut visited[j], true) {
                queue.push_back(j);
            }
        }
    }
    component
}

fn irreducible_exponents(
    neighbors: &[Vec<(usize, usize)>],
    component: &[usize],
) -> Option<Vec<usize>> {
    let rank = component.len();
    if rank == 1 {
        return Some(vec![1]);
    }
    if rank == 2 {
        let m = neighbors[component[0]][0].1;
        return (m != 0).then(|| vec![1, m - 1]);
    }
    let degree_sum: usize = component.iter().map(|&i| neighbors[i].len()).sum();
    if degree_sum / 2 != rank - 1 || component.iter().any(|&i| neighbors[i].len() > 3) {
        return None;
    }

    let branches: Vec<_> = component
        .iter()
        .copied()
        .filter(|&i| neighbors[i].len() == 3)
        .collect();
    let labeled_edges: Vec<_> = component
        .iter()
        .flat_map(|&i| {
            neighbors[i]
                .iter()
                .filter_map(move |&(j, m)| (i < j && m != 3).then_some((i, j, m)))
        })
        .collect();
    match (branches.as_slice(), labeled_edges.as_slice()) {
        ([], []) => Some((1..=rank).collect()),
        ([], &[(i, j, m)]) => {
            let at_end = neighbors[i].len() == 1 || neighbors[j].len() == 1;
            match (m, rank, at_end) {
                (4, _, true) => Some((0..rank).map(|k| 2 * k + 1).collect()),
                (4, 4, false) => Some(vec![1, 5, 7, 11]),
                (5, 3, true) => Some(vec![1, 5, 9]),
                (5, 4, true) => Some(vec![1, 11, 19, 29]),
                _ => None,
            }
        }
        (&[center], []) => simply_laced_branch(neighbors, center, rank),
        _ => None,
    }
}

fn simply_laced_branch(
    neighbors: &[Vec<(usize, usize)>],
    center: usize,
    rank: usize,
) -> Option<Vec<usize>> {
    let mut arms = neighbors[center]
        .iter()
        .map(|&(mut tip, _)| {
            let mut previous = center;
            let mut length = 1;
            while let Some(&(next, _)) = neighbors[tip].iter().find(|&&(j, _)| j != previous) {
                (previous, tip) = (tip, next);
                length += 1;
            }
            length
        })
        .collect::<Vec<_>>();
    arms.sort_unstable();
    match arms.as_slice() {
        [1, 1, _] => Some((0..rank - 1).map(|k| 2 * k + 1).chain([rank - 1]).collect()),
        [1, 2, 2] => Some(vec![1, 4, 5, 7, 8, 11]),
        [1, 2, 3] => Some(vec![1, 5, 7, 9, 11, 13, 17]),
        [1, 2, 4] => Some(vec![1, 7, 11, 13, 17, 19, 23, 29]),
        _ => None,
    }
}
