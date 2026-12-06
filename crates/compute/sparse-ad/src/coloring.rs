//! Deterministic distance-two bipartite and symmetric star colorings.

use std::collections::BTreeMap;

use thiserror::Error;

/// Maximum number of rows or columns of a sparse pattern.
pub const MAX_DIMENSION: usize = 100_000;
/// Maximum number of stored structural entries.
pub const MAX_NONZEROS: usize = 1_000_000;

/// Invalid or out-of-budget compressed sparse structure.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum SparsityError {
    #[error("shape {rows} by {cols} exceeds the sparse dimension limit {MAX_DIMENSION}")]
    Dimension { rows: usize, cols: usize },
    #[error("{nonzeros} structural entries exceed the sparse limit {MAX_NONZEROS}")]
    Nonzeros { nonzeros: usize },
    #[error("CSR offsets must start at zero, be nondecreasing, and end at the entry count")]
    InvalidOffsets,
    #[error("column {column} in row {row} is outside the column dimension")]
    ColumnOutOfBounds { row: usize, column: usize },
    #[error("CSR columns in row {row} must be strictly increasing")]
    UnsortedColumns { row: usize },
}

/// A canonical compressed sparse row pattern with sorted, distinct columns.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SparsityPattern {
    cols: usize,
    row_offsets: Vec<usize>,
    column_indices: Vec<usize>,
}

/// Maximum charged combinatorial and expression work per public sparse operation.
pub const MAX_WORK: usize = 8_000_000;

/// A deterministic zero-based assignment with no unused colors.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Coloring {
    colors: Vec<usize>,
    count: usize,
}

impl Coloring {
    /// Color of each vertex, in input order.
    pub fn colors(&self) -> &[usize] {
        &self.colors
    }

    /// Number of colors used.
    pub fn color_count(&self) -> usize {
        self.count
    }
}

/// A sparse operation exceeded its work budget.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
#[error("sparse operation exceeded {MAX_WORK} work units")]
pub struct WorkLimit;

/// A symmetric coloring could not be constructed.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum StarColoringError {
    #[error("star coloring requires a symmetric sparsity pattern")]
    NotSymmetric,
    #[error(transparent)]
    Budget(#[from] WorkLimit),
}

impl SparsityPattern {
    /// Validates and takes ownership of explicit CSR coordinates.
    ///
    /// # Errors
    /// Rejects dimensions or entry counts above the limits, invalid offsets,
    /// out-of-range columns, and duplicate or unsorted columns.
    pub fn from_csr(
        rows: usize,
        cols: usize,
        row_offsets: Vec<usize>,
        column_indices: Vec<usize>,
    ) -> Result<Self, SparsityError> {
        Self::check_dimensions(rows, cols)?;
        Self::check_nonzeros(column_indices.len())?;
        if row_offsets.len() != rows + 1
            || row_offsets[0] != 0
            || row_offsets[rows] != column_indices.len()
            || row_offsets.windows(2).any(|p| p[0] > p[1])
        {
            return Err(SparsityError::InvalidOffsets);
        }
        for (row, p) in row_offsets.windows(2).enumerate() {
            let columns = &column_indices[p[0]..p[1]];
            if let Some(&column) = columns.iter().find(|&&column| column >= cols) {
                return Err(SparsityError::ColumnOutOfBounds { row, column });
            }
            if columns.windows(2).any(|p| p[0] >= p[1]) {
                return Err(SparsityError::UnsortedColumns { row });
            }
        }
        Ok(Self {
            cols,
            row_offsets,
            column_indices,
        })
    }

    pub fn rows(&self) -> usize {
        self.row_offsets.len() - 1
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn row_offsets(&self) -> &[usize] {
        &self.row_offsets
    }

    pub fn column_indices(&self) -> &[usize] {
        &self.column_indices
    }

    /// Returns the transpose in CSR. Its row offsets and column indices are the
    /// original pattern's CSC column offsets and row indices, respectively.
    #[must_use]
    pub fn transpose(&self) -> Self {
        let mut row_offsets = vec![0; self.cols + 1];
        for &column in &self.column_indices {
            row_offsets[column + 1] += 1;
        }
        for i in 0..self.cols {
            row_offsets[i + 1] += row_offsets[i];
        }
        let mut next = row_offsets.clone();
        let mut column_indices = vec![0; self.column_indices.len()];
        for row in 0..self.rows() {
            for &column in self.row(row) {
                column_indices[next[column]] = row;
                next[column] += 1;
            }
        }
        Self {
            cols: self.rows(),
            row_offsets,
            column_indices,
        }
    }

    pub(crate) fn row(&self, row: usize) -> &[usize] {
        &self.column_indices[self.row_offsets[row]..self.row_offsets[row + 1]]
    }

    pub(crate) fn check_dimensions(rows: usize, cols: usize) -> Result<(), SparsityError> {
        if rows > MAX_DIMENSION || cols > MAX_DIMENSION {
            return Err(SparsityError::Dimension { rows, cols });
        }
        Ok(())
    }

    pub(crate) fn check_nonzeros(nonzeros: usize) -> Result<(), SparsityError> {
        if nonzeros > MAX_NONZEROS {
            return Err(SparsityError::Nonzeros { nonzeros });
        }
        Ok(())
    }

    pub(crate) fn from_sorted_rows(
        cols: usize,
        rows: impl IntoIterator<Item = impl IntoIterator<Item = usize>>,
    ) -> Self {
        let mut row_offsets = vec![0];
        let mut column_indices = Vec::new();
        for row in rows {
            column_indices.extend(row);
            row_offsets.push(column_indices.len());
        }
        Self {
            cols,
            row_offsets,
            column_indices,
        }
    }

    /// Colors columns so that every row has at most one entry per color.
    ///
    /// # Errors
    /// Returns a work-limit error if the conflict search exceeds the budget.
    pub fn color_columns(&self) -> Result<Coloring, WorkLimit> {
        self.color_columns_with_budget(&mut WorkBudget::new())
    }

    /// Colors the off-diagonal graph properly with no bichromatic four-vertex path.
    ///
    /// # Errors
    /// Returns an error for asymmetric patterns or exhausted work.
    pub fn star_color(&self) -> Result<Coloring, StarColoringError> {
        if self.rows() != self.cols() || *self != self.transpose() {
            return Err(StarColoringError::NotSymmetric);
        }
        Ok(self.star_color_symmetric(&mut WorkBudget::new())?)
    }

    pub(super) fn color_columns_with_budget(
        &self,
        work: &mut WorkBudget,
    ) -> Result<Coloring, WorkLimit> {
        work.charge(self.rows() + self.cols() + self.column_indices().len())?;
        let transpose = self.transpose();
        greedy(self.cols(), work, |vertex, colors, forbidden, work| {
            for &row in transpose.row(vertex) {
                let columns = self.row(row);
                work.charge(columns.len())?;
                for &column in columns {
                    if colors[column] != UNCOLORED {
                        forbidden[colors[column]] = vertex;
                    }
                }
            }
            Ok(())
        })
    }

    // The AD Hessian pattern is symmetric by construction.
    pub(super) fn star_color_symmetric(
        &self,
        work: &mut WorkBudget,
    ) -> Result<Coloring, WorkLimit> {
        greedy(self.rows(), work, |vertex, colors, forbidden, work| {
            let mut counts = BTreeMap::<usize, usize>::new();
            work.charge(self.row(vertex).len())?;
            for &a in self.row(vertex) {
                let color_a = colors[a];
                if color_a != UNCOLORED {
                    forbidden[color_a] = vertex;
                    *counts.entry(color_a).or_default() += 1;
                }
            }
            for &a in self.row(vertex) {
                let color_a = colors[a];
                if color_a == UNCOLORED {
                    continue;
                }
                work.charge(self.row(a).len())?;
                for &b in self.row(a) {
                    let color_b = colors[b];
                    if b == a || color_b == UNCOLORED {
                        continue;
                    }
                    // New vertex is interior (c–a–v–a') or an endpoint (v–a–b–c).
                    if counts[&color_a] > 1 {
                        forbidden[color_b] = vertex;
                    } else if forbidden[color_b] != vertex {
                        for &c in self.row(b) {
                            work.charge(1)?;
                            if c != a && colors[c] == color_a {
                                forbidden[color_b] = vertex;
                                break;
                            }
                        }
                    }
                }
            }
            Ok(())
        })
    }
}

/// Colors columns so that every row has at most one entry per color.
///
/// # Errors
/// Returns a work-limit error if the conflict search exceeds the budget.
pub fn color_columns(pattern: &SparsityPattern) -> Result<Coloring, WorkLimit> {
    pattern.color_columns()
}

/// Colors rows so that every column has at most one entry per color.
///
/// # Errors
/// Returns a work-limit error if the conflict search exceeds the budget.
pub fn color_rows(pattern: &SparsityPattern) -> Result<Coloring, WorkLimit> {
    pattern.transpose().color_columns()
}

/// Colors the off-diagonal graph properly with no bichromatic four-vertex path.
/// Diagonals do not create adjacency edges.
///
/// # Errors
/// Returns an error for asymmetric patterns or exhausted work.
pub fn star_color_hessian(pattern: &SparsityPattern) -> Result<Coloring, StarColoringError> {
    pattern.star_color()
}

const UNCOLORED: usize = usize::MAX;

fn greedy(
    vertices: usize,
    work: &mut WorkBudget,
    mut forbid: impl FnMut(usize, &[usize], &mut [usize], &mut WorkBudget) -> Result<(), WorkLimit>,
) -> Result<Coloring, WorkLimit> {
    work.charge(vertices)?;
    let mut colors = vec![UNCOLORED; vertices];
    let mut forbidden = vec![UNCOLORED; vertices];
    let mut count = 0;
    for vertex in 0..vertices {
        forbid(vertex, &colors, &mut forbidden, work)?;
        let mut color = 0;
        while forbidden[color] == vertex {
            work.charge(1)?;
            color += 1;
        }
        colors[vertex] = color;
        count = count.max(color + 1);
    }
    Ok(Coloring { colors, count })
}

pub(super) struct WorkBudget {
    remaining: usize,
}

impl WorkBudget {
    pub(super) fn new() -> Self {
        Self {
            remaining: MAX_WORK,
        }
    }

    pub(super) fn charge(&mut self, units: usize) -> Result<(), WorkLimit> {
        self.remaining = self.remaining.checked_sub(units).ok_or(WorkLimit)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_csr_and_transposes_rectangular_patterns() {
        let pattern =
            SparsityPattern::from_csr(4, 3, vec![0, 2, 2, 3, 4], vec![0, 2, 1, 0]).unwrap();
        let transpose = pattern.transpose();
        assert_eq!(transpose.row_offsets(), &[0, 2, 3, 4]);
        assert_eq!(transpose.column_indices(), &[0, 3, 2, 0]);
        assert_eq!(transpose.transpose(), pattern);
        assert_eq!(pattern.rows(), 4);
        assert_eq!(pattern.cols(), 3);
        assert!(matches!(
            SparsityPattern::from_csr(1, 1, vec![1, 1], vec![0]),
            Err(SparsityError::InvalidOffsets)
        ));
        assert!(matches!(
            SparsityPattern::from_csr(3, 1, vec![0, 2, 1, 2], vec![0, 0]),
            Err(SparsityError::InvalidOffsets)
        ));
        assert!(matches!(
            SparsityPattern::from_csr(1, 1, vec![0, 1], vec![1]),
            Err(SparsityError::ColumnOutOfBounds { row: 0, column: 1 })
        ));
        assert!(matches!(
            SparsityPattern::from_csr(1, 1, vec![0, 2], vec![0, 0]),
            Err(SparsityError::UnsortedColumns { row: 0 })
        ));
        assert!(matches!(
            SparsityPattern::from_csr(1, 2, vec![0, 2], vec![1, 0]),
            Err(SparsityError::UnsortedColumns { row: 0 })
        ));
        assert!(matches!(
            SparsityPattern::from_csr(0, MAX_DIMENSION + 1, vec![0], vec![]),
            Err(SparsityError::Dimension { .. })
        ));
        assert!(matches!(
            star_color_hessian(&pattern),
            Err(StarColoringError::NotSymmetric)
        ));
    }

    #[test]
    fn row_and_column_colors_are_deterministic_and_independent() {
        let pattern =
            SparsityPattern::from_sorted_rows(5, [[0, 1], [1, 2], [2, 3], [3, 4], [0, 4]]);
        let columns = pattern.color_columns().unwrap();
        let rows = color_rows(&pattern).unwrap();
        assert_eq!(columns.colors(), &[0, 1, 0, 1, 2]);
        assert_eq!(rows.colors(), columns.colors());
        assert_eq!(columns.color_count(), 3);
        assert_eq!(color_columns(&pattern).unwrap(), columns);
        assert_matching_colors(&pattern, &columns);
        assert_matching_colors(&pattern.transpose(), &rows);
    }

    #[test]
    fn star_colors_certify_direct_recovery_on_every_five_vertex_graph() {
        let n = 5;
        let edges: Vec<_> = (0..n)
            .flat_map(|u| ((u + 1)..n).map(move |v| (u, v)))
            .collect();
        for mask in 0..(1 << edges.len()) {
            let mut rows = vec![vec![]; n];
            for (index, &(u, v)) in edges.iter().enumerate() {
                if (mask >> index) & 1 == 1 {
                    rows[u].push(v);
                    rows[v].push(u);
                }
            }
            let pattern = SparsityPattern::from_sorted_rows(n, rows);
            let coloring = pattern.star_color().unwrap();
            let colors = coloring.colors();
            for (u, v) in edges
                .iter()
                .copied()
                .filter(|(u, v)| pattern.row(*u).contains(v))
            {
                assert_ne!(colors[u], colors[v], "mask {mask}, edge ({u}, {v})");
                let u_count = pattern
                    .row(u)
                    .iter()
                    .filter(|&&w| colors[w] == colors[v])
                    .count();
                let v_count = pattern
                    .row(v)
                    .iter()
                    .filter(|&&w| colors[w] == colors[u])
                    .count();
                assert!(u_count == 1 || v_count == 1, "mask {mask}, edge ({u}, {v})");
            }
        }
    }

    #[test]
    fn conflict_search_is_work_bounded() {
        let pattern = SparsityPattern::from_sorted_rows(3_000, std::iter::once(0..3_000));
        assert_eq!(color_columns(&pattern), Err(WorkLimit));
        assert_eq!(pattern.star_color(), Err(StarColoringError::NotSymmetric));
    }

    fn assert_matching_colors(pattern: &SparsityPattern, coloring: &Coloring) {
        for row in 0..pattern.rows() {
            let colors = pattern
                .row(row)
                .iter()
                .map(|&col| coloring.colors()[col])
                .collect::<std::collections::BTreeSet<_>>();
            assert_eq!(colors.len(), pattern.row(row).len());
        }
    }
}
