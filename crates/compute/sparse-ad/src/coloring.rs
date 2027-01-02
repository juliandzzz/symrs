//! Deterministic distance-two bipartite and symmetric star colorings.

use std::collections::BTreeMap;

use symrs_core::{BudgetExceeded, Cancelled, WorkGuard, check_cancelled};
use thiserror::Error;

/// Both CSR and its transpose must admit a `Vec<usize>` of dimension + 1 offsets.
pub const MAX_DIMENSION: usize = MAX_NONZEROS - 1;
/// Largest representable column-index buffer, in entries (Rust allocation layout).
pub const MAX_NONZEROS: usize = isize::MAX as usize / size_of::<usize>();

/// Invalid or out-of-budget compressed sparse structure.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum SparsityError {
    #[error("cannot allocate compressed sparse storage")]
    Allocation,
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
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

/// Limits for one operation, including all its coloring and symbolic phases.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SparseAdLimits {
    pub max_work: usize,
    pub max_expression_depth: usize,
}

impl Default for SparseAdLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl SparseAdLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_work: usize::MAX,
            max_expression_depth: usize::MAX,
        }
    }

    pub(super) fn work_guard(self) -> WorkGuard {
        WorkGuard::with_limit((self.max_work != usize::MAX).then_some(self.max_work))
    }

    #[must_use]
    pub const fn with_max_work(mut self, value: usize) -> Self {
        self.max_work = value;
        self
    }

    #[must_use]
    pub const fn with_max_expression_depth(mut self, value: usize) -> Self {
        self.max_expression_depth = value;
        self
    }
}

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

/// The unique compressed value to read for a structural Jacobian entry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JacobianSeed {
    /// Read this row of `J * v`, where `v` seeds the columns of this color.
    Forward(usize),
    /// Read this column of `wᵀ * J`, where `w` seeds the rows of this color.
    Reverse(usize),
}

/// Direct recovery plan for a rectangular Jacobian. No symmetry is assumed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JacobianColoring {
    seeds: Vec<JacobianSeed>,
    forward: usize,
    reverse: usize,
}

impl JacobianColoring {
    /// Recovery directions in CSR order. In each forward color seed the distinct
    /// columns marked with it; in each reverse color seed the distinct rows.
    pub fn seeds(&self) -> &[JacobianSeed] {
        &self.seeds
    }

    pub fn forward_color_count(&self) -> usize {
        self.forward
    }

    pub fn reverse_color_count(&self) -> usize {
        self.reverse
    }

    /// Number of unit directions, not a bound on symbolic expression size.
    pub fn color_count(&self) -> usize {
        self.forward + self.reverse
    }
}

/// A symmetric coloring could not be constructed.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum StarColoringError {
    #[error("star coloring requires a symmetric sparsity pattern")]
    NotSymmetric,
    #[error(transparent)]
    Budget(#[from] BudgetExceeded),
}

impl SparsityPattern {
    /// Validates and takes ownership of explicit CSR coordinates.
    ///
    /// # Errors
    /// Rejects unrepresentable layouts, cancellation, invalid offsets,
    /// out-of-range columns, and duplicate or unsorted columns.
    pub fn from_csr(
        rows: usize,
        cols: usize,
        row_offsets: Vec<usize>,
        column_indices: Vec<usize>,
    ) -> Result<Self, SparsityError> {
        check_cancelled()?;
        Self::check_dimensions(rows, cols)?;
        Self::check_nonzeros(column_indices.len())?;
        if row_offsets.len() != rows + 1
            || row_offsets[0] != 0
            || row_offsets[rows] != column_indices.len()
        {
            return Err(SparsityError::InvalidOffsets);
        }
        for pair in row_offsets.windows(2) {
            check_cancelled()?;
            if pair[0] > pair[1] {
                return Err(SparsityError::InvalidOffsets);
            }
        }
        for (row, p) in row_offsets.windows(2).enumerate() {
            check_cancelled()?;
            let columns = &column_indices[p[0]..p[1]];
            let mut previous = None;
            for &column in columns {
                check_cancelled()?;
                if column >= cols {
                    return Err(SparsityError::ColumnOutOfBounds { row, column });
                }
                if previous.is_some_and(|last| last >= column) {
                    return Err(SparsityError::UnsortedColumns { row });
                }
                previous = Some(column);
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
    /// Returns an error on cancellation or if the CSR buffers cannot be allocated.
    pub fn transpose(&self) -> Result<Self, BudgetExceeded> {
        check_cancelled()?;
        let mut row_offsets = filled(self.cols + 1, 0).map_err(|_| BudgetExceeded::Overflow)?;
        for &column in &self.column_indices {
            check_cancelled()?;
            row_offsets[column + 1] += 1;
        }
        for i in 0..self.cols {
            check_cancelled()?;
            row_offsets[i + 1] += row_offsets[i];
        }
        // Consume offsets as end cursors, then shift the starts back one slot.
        let mut column_indices =
            filled(self.column_indices.len(), 0).map_err(|_| BudgetExceeded::Overflow)?;
        for row in (0..self.rows()).rev() {
            check_cancelled()?;
            for &column in self.row(row) {
                check_cancelled()?;
                row_offsets[column + 1] -= 1;
                column_indices[row_offsets[column + 1]] = row;
            }
        }
        row_offsets.rotate_left(1);
        row_offsets[self.cols] = column_indices.len();
        Ok(Self {
            cols: self.rows(),
            row_offsets,
            column_indices,
        })
    }

    pub(crate) fn row(&self, row: usize) -> &[usize] {
        &self.column_indices[self.row_offsets[row]..self.row_offsets[row + 1]]
    }

    /// Compile validated COO coordinates to canonical CSR and one destination
    /// per source entry. Counts and coordinates come from the already-checked
    /// stage or element layout. Repeated coordinates share a destination.
    pub(crate) fn scatter_slots(
        rows: usize,
        cols: usize,
        count: usize,
        entries: impl Iterator<Item = (usize, usize)>,
    ) -> Result<(Self, Vec<usize>), SparsityError> {
        SparsityPattern::check_dimensions(rows, cols)?;
        let mut offsets = filled(rows + 1, 0)?;
        if count == 0 {
            return Ok((Self::from_csr(rows, cols, offsets, Vec::new())?, Vec::new()));
        }

        // Column buckets visit every row in increasing column order without a
        // comparison sort (including rows shared by the entire horizon).
        let buckets = ColumnBuckets::new(cols, count, entries)?;
        let mut cursor = filled(rows, usize::MAX)?;
        buckets.visit(|r, c, _| {
            if cursor[r] != c {
                offsets[r + 1] += 1;
                cursor[r] = c;
            }
        })?;
        for r in 0..rows {
            check_cancelled()?;
            offsets[r + 1] += offsets[r];
            cursor[r] = offsets[r];
        }

        let mut columns = filled(offsets[rows], 0)?;
        let mut destinations = filled(count, 0)?;
        buckets.visit(|r, c, src| {
            if cursor[r] == offsets[r] || columns[cursor[r] - 1] != c {
                columns[cursor[r]] = c;
                cursor[r] += 1;
            }
            destinations[src] = cursor[r] - 1;
        })?;
        let pattern = SparsityPattern::from_csr(rows, cols, offsets, columns)?;
        Ok((pattern, destinations))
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
    /// Returns an error if the conflict search is cancelled or exceeds its work budget.
    pub fn color_columns(&self) -> Result<Coloring, BudgetExceeded> {
        self.color_columns_with_limits(SparseAdLimits::default())
    }

    /// Colors columns with a caller-provided conflict search budget.
    pub fn color_columns_with_limits(
        &self,
        limits: SparseAdLimits,
    ) -> Result<Coloring, BudgetExceeded> {
        let mut work = limits.work_guard();
        work.charge(self.rows() + self.cols() + self.column_indices.len())?;
        self.color_subset(&self.transpose()?, &mut work, |_, _| true)
    }

    /// Selects the fewest directions among greedy forward, reverse and
    /// bipartite star colorings. This is not a globally optimal coloring.
    ///
    /// # Errors
    /// Returns an error on cancellation or work counter overflow.
    pub fn color_jacobian(&self) -> Result<JacobianColoring, BudgetExceeded> {
        self.color_jacobian_with_limits(SparseAdLimits::default())
    }

    /// Like [`Self::color_jacobian`], with an explicit work budget.
    pub fn color_jacobian_with_limits(
        &self,
        limits: SparseAdLimits,
    ) -> Result<JacobianColoring, BudgetExceeded> {
        self.color_jacobian_with_budget(&mut limits.work_guard())
    }

    pub(super) fn color_jacobian_with_budget(
        &self,
        work: &mut WorkGuard,
    ) -> Result<JacobianColoring, BudgetExceeded> {
        work.charge(self.rows() + self.cols() + self.column_indices.len())?;
        let transpose = self.transpose()?;
        let mut candidates = Vec::new();
        for (transposed, pattern) in [(false, self), (true, &transpose)] {
            candidates.push(RowSplit::one_sided(pattern, transposed));
            if let Some(split) = RowSplit::mixed(pattern, transposed, work)? {
                candidates.push(split);
            }
        }
        // A wide row is a clique for a pure forward sweep. When the bound
        // loses, do not even enumerate its pairwise column conflicts.
        candidates.sort_by_key(|split| split.lower_bound);
        let mut best: Option<JacobianColoring> = None;
        for split in candidates {
            if best
                .as_ref()
                .is_some_and(|plan| plan.color_count() <= split.lower_bound)
            {
                break;
            }
            let plan = split.color(self, &transpose, work)?;
            if best
                .as_ref()
                .is_none_or(|old| plan.color_count() < old.color_count())
            {
                best = Some(plan);
            }
        }
        Ok(best.expect("both one-sided plans are candidates"))
    }

    pub(super) fn reverse_jacobian_with_budget(
        &self,
        work: &mut WorkGuard,
    ) -> Result<JacobianColoring, BudgetExceeded> {
        work.charge(self.rows() + self.cols() + self.column_indices.len())?;
        let transpose = self.transpose()?;
        RowSplit::one_sided(&transpose, true).color(self, &transpose, work)
    }

    /// Colors the off-diagonal graph properly with no bichromatic four-vertex path.
    ///
    /// # Errors
    /// Returns an error for asymmetric patterns, cancellation or exhausted work.
    pub fn star_color(&self) -> Result<Coloring, StarColoringError> {
        self.star_color_with_limits(SparseAdLimits::default())
    }

    /// Computes a symmetric star coloring with a caller-provided search budget.
    pub fn star_color_with_limits(
        &self,
        limits: SparseAdLimits,
    ) -> Result<Coloring, StarColoringError> {
        if self.rows() != self.cols() || *self != self.transpose()? {
            return Err(StarColoringError::NotSymmetric);
        }
        Ok(self.star_color_symmetric(&mut limits.work_guard())?)
    }

    fn color_subset(
        &self,
        transpose: &Self,
        work: &mut WorkGuard,
        include: impl Fn(usize, usize) -> bool,
    ) -> Result<Coloring, BudgetExceeded> {
        // One fully included row forces first-fit to assign each column its
        // index. This holds for both stand-alone and projected colorings.
        for row in 0..self.rows() {
            work.tick()?;
            if self.row(row).len() == self.cols() {
                work.charge(self.cols())?;
                if self.row(row).iter().all(|&column| include(row, column)) {
                    return Ok(Coloring {
                        colors: (0..self.cols()).collect(),
                        count: self.cols(),
                    });
                }
            }
        }
        greedy(self.cols(), work, |vertex, colors, forbidden, work| {
            for &row in transpose.row(vertex) {
                if !include(row, vertex) {
                    continue;
                }
                let columns = self.row(row);
                work.charge(columns.len())?;
                for &column in columns {
                    if colors[column] != UNCOLORED && include(row, column) {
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
        work: &mut WorkGuard,
    ) -> Result<Coloring, BudgetExceeded> {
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
                            work.tick()?;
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
/// Returns an error if the conflict search is cancelled or exceeds its work budget.
pub fn color_columns(pattern: &SparsityPattern) -> Result<Coloring, BudgetExceeded> {
    color_columns_with_limits(pattern, SparseAdLimits::default())
}

/// Like [`color_columns`], with an explicit work budget.
pub fn color_columns_with_limits(
    pattern: &SparsityPattern,
    limits: SparseAdLimits,
) -> Result<Coloring, BudgetExceeded> {
    pattern.color_columns_with_limits(limits)
}

/// Colors rows so that every column has at most one entry per color.
///
/// # Errors
/// Returns an error if the conflict search is cancelled or exceeds its work budget.
pub fn color_rows(pattern: &SparsityPattern) -> Result<Coloring, BudgetExceeded> {
    color_rows_with_limits(pattern, SparseAdLimits::default())
}

/// Like [`color_rows`], with an explicit work budget.
pub fn color_rows_with_limits(
    pattern: &SparsityPattern,
    limits: SparseAdLimits,
) -> Result<Coloring, BudgetExceeded> {
    pattern.transpose()?.color_columns_with_limits(limits)
}

/// Colors the off-diagonal graph properly with no bichromatic four-vertex path.
/// Diagonals do not create adjacency edges.
///
/// # Errors
/// Returns an error for asymmetric patterns, cancellation or exhausted work.
pub fn star_color_hessian(pattern: &SparsityPattern) -> Result<Coloring, StarColoringError> {
    star_color_hessian_with_limits(pattern, SparseAdLimits::default())
}

/// Like [`star_color_hessian`], with an explicit work budget.
pub fn star_color_hessian_with_limits(
    pattern: &SparsityPattern,
    limits: SparseAdLimits,
) -> Result<Coloring, StarColoringError> {
    pattern.star_color_with_limits(limits)
}

// In the chosen orientation, wide rows get reverse colors and only the
// remaining rows constrain column colors. Thus every edge has a singleton
// at one end: each (row color, column color) subgraph is a star forest.
struct RowSplit {
    transposed: bool,
    width: usize,
    lower_bound: usize,
}

impl RowSplit {
    fn one_sided(pattern: &SparsityPattern, transposed: bool) -> Self {
        let width = pattern
            .row_offsets
            .windows(2)
            .map(|p| p[1] - p[0])
            .max()
            .unwrap_or(0);
        Self {
            transposed,
            width,
            lower_bound: width,
        }
    }

    // The widest remaining row and the largest number of removed rows
    // meeting any column give independent clique bounds on the two palettes.
    // Sweep each incidence once, coloring only the most promising cut.
    fn mixed(
        pattern: &SparsityPattern,
        transposed: bool,
        work: &mut WorkGuard,
    ) -> Result<Option<Self>, BudgetExceeded> {
        let mut by_degree = BTreeMap::<usize, Vec<usize>>::new();
        for row in 0..pattern.rows() {
            work.tick()?;
            let degree = pattern.row(row).len();
            if degree != 0 {
                by_degree.entry(degree).or_default().push(row);
            }
        }
        if by_degree.len() < 2 {
            return Ok(None);
        }
        let mut groups = by_degree.into_iter().rev().peekable();
        let mut counts = filled(pattern.cols(), 0usize).map_err(|_| BudgetExceeded::Overflow)?;
        let mut overlap = 0;
        let mut best: Option<Self> = None;
        while let Some((_, rows)) = groups.next() {
            let Some(&(width, _)) = groups.peek() else {
                break;
            };
            for row in rows {
                for &column in pattern.row(row) {
                    work.tick()?;
                    counts[column] += 1;
                    overlap = overlap.max(counts[column]);
                }
            }
            let lower_bound = width + overlap;
            if best
                .as_ref()
                .is_none_or(|split| lower_bound < split.lower_bound)
            {
                best = Some(Self {
                    transposed,
                    width,
                    lower_bound,
                });
            }
        }
        Ok(best)
    }

    fn color(
        &self,
        original: &SparsityPattern,
        transpose: &SparsityPattern,
        work: &mut WorkGuard,
    ) -> Result<JacobianColoring, BudgetExceeded> {
        let (pattern, dual) = if self.transposed {
            (transpose, original)
        } else {
            (original, transpose)
        };
        let wide = |row| pattern.row(row).len() > self.width;
        let columns = if self.width == 0 {
            Coloring {
                colors: Vec::new(),
                count: 0,
            }
        } else {
            pattern.color_subset(dual, work, |r, _| !wide(r))?
        };
        let rows = if self.lower_bound > self.width {
            dual.color_subset(pattern, work, |_, r| wide(r))?
        } else {
            Coloring {
                colors: Vec::new(),
                count: 0,
            }
        };
        let mut seeds = Vec::new();
        seeds
            .try_reserve_exact(original.column_indices.len())
            .map_err(|_| BudgetExceeded::Overflow)?;
        for row in 0..original.rows() {
            work.charge(1 + original.row(row).len())?;
            for &column in original.row(row) {
                seeds.push(if self.transposed {
                    if wide(column) {
                        JacobianSeed::Forward(rows.colors[column])
                    } else {
                        JacobianSeed::Reverse(columns.colors[row])
                    }
                } else if wide(row) {
                    JacobianSeed::Reverse(rows.colors[row])
                } else {
                    JacobianSeed::Forward(columns.colors[column])
                });
            }
        }
        let (forward, reverse) = if self.transposed {
            (rows.count, columns.count)
        } else {
            (columns.count, rows.count)
        };
        Ok(JacobianColoring {
            seeds,
            forward,
            reverse,
        })
    }
}

struct ColumnBuckets {
    heads: Vec<usize>,
    links: Vec<(usize, usize)>,
}

impl ColumnBuckets {
    fn new(
        cols: usize,
        count: usize,
        entries: impl Iterator<Item = (usize, usize)>,
    ) -> Result<Self, SparsityError> {
        let mut heads = filled(cols, usize::MAX)?;
        let mut links = Vec::new();
        links
            .try_reserve_exact(count)
            .map_err(|_| SparsityError::Allocation)?;
        for (r, c) in entries {
            check_cancelled()?;
            let prev = std::mem::replace(&mut heads[c], links.len());
            links.push((r, prev));
        }
        Ok(Self { heads, links })
    }

    fn visit(&self, mut f: impl FnMut(usize, usize, usize)) -> Result<(), SparsityError> {
        for (c, &head) in self.heads.iter().enumerate() {
            check_cancelled()?;
            let mut slot = head;
            while slot != usize::MAX {
                check_cancelled()?;
                let (r, prev) = self.links[slot];
                f(r, c, slot);
                slot = prev;
            }
        }
        Ok(())
    }
}

const UNCOLORED: usize = usize::MAX;

pub(crate) fn filled<T: Clone>(len: usize, value: T) -> Result<Vec<T>, SparsityError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| SparsityError::Allocation)?;
    values.resize(len, value);
    Ok(values)
}

fn greedy(
    vertices: usize,
    work: &mut WorkGuard,
    mut forbid: impl FnMut(usize, &[usize], &mut [usize], &mut WorkGuard) -> Result<(), BudgetExceeded>,
) -> Result<Coloring, BudgetExceeded> {
    work.charge(vertices)?;
    let mut colors = filled(vertices, UNCOLORED).map_err(|_| BudgetExceeded::Overflow)?;
    let mut forbidden = filled(vertices, UNCOLORED).map_err(|_| BudgetExceeded::Overflow)?;
    let mut count = 0;
    for vertex in 0..vertices {
        check_cancelled()?;
        forbid(vertex, &colors, &mut forbidden, work)?;
        let mut color = 0;
        while forbidden[color] == vertex {
            work.tick()?;
            color += 1;
        }
        colors[vertex] = color;
        count = count.max(color + 1);
    }
    Ok(Coloring { colors, count })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn million_entry_patterns_are_cancellable_and_not_truncated() {
        let rows = 100_001;
        let pattern = SparsityPattern::from_csr(
            rows,
            rows,
            (0..=rows).map(|row| row * 10).collect(),
            (0..rows).flat_map(|_| 0..10).collect(),
        )
        .unwrap();
        assert_eq!(pattern.transpose().unwrap().transpose().unwrap(), pattern);
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        symrs_core::with_cancellation(&token, || {
            assert!(matches!(
                pattern.transpose(),
                Err(BudgetExceeded::Cancelled(_))
            ));
            assert!(matches!(
                SparsityPattern::from_csr(0, 0, vec![0], vec![]),
                Err(SparsityError::Cancelled(_))
            ));
        });
    }

    #[test]
    fn validates_csr_and_transposes_rectangular_patterns() {
        let pattern =
            SparsityPattern::from_csr(4, 3, vec![0, 2, 2, 3, 4], vec![0, 2, 1, 0]).unwrap();
        let transpose = pattern.transpose().unwrap();
        assert_eq!(transpose.row_offsets(), &[0, 2, 3, 4]);
        assert_eq!(transpose.column_indices(), &[0, 3, 2, 0]);
        assert_eq!(transpose.transpose().unwrap(), pattern);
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
        assert_matching_colors(&pattern.transpose().unwrap(), &rows);
    }

    #[test]
    fn every_small_rectangular_plan_recovers_from_singleton_seed_slots() {
        for mask in 0u32..1 << 12 {
            let pattern = SparsityPattern::from_sorted_rows(
                4,
                (0..3).map(|row| (0..4).filter(move |&col| mask & (1 << (4 * row + col)) != 0)),
            );
            for p in [&pattern, &pattern.transpose().unwrap()] {
                let plan = p.color_jacobian().unwrap();
                assert!(plan.color_count() <= p.color_columns().unwrap().color_count());
                assert!(plan.color_count() <= color_rows(p).unwrap().color_count());
                let mut columns = vec![vec![false; p.cols()]; plan.forward_color_count()];
                let mut rows = vec![vec![false; p.rows()]; plan.reverse_color_count()];
                for row in 0..p.rows() {
                    for slot in p.row_offsets()[row]..p.row_offsets()[row + 1] {
                        let col = p.column_indices()[slot];
                        match plan.seeds()[slot] {
                            JacobianSeed::Forward(c) => columns[c][col] = true,
                            JacobianSeed::Reverse(c) => rows[c][row] = true,
                        }
                    }
                }
                assert!(columns.iter().chain(&rows).all(|seed| seed.contains(&true)));
                let dual = p.transpose().unwrap();
                for row in 0..p.rows() {
                    for slot in p.row_offsets()[row]..p.row_offsets()[row + 1] {
                        let col = p.column_indices()[slot];
                        let contributors = match plan.seeds()[slot] {
                            JacobianSeed::Forward(c) => {
                                p.row(row).iter().filter(|&&j| columns[c][j]).count()
                            }
                            JacobianSeed::Reverse(c) => {
                                dual.row(col).iter().filter(|&&i| rows[c][i]).count()
                            }
                        };
                        assert_eq!(contributors, 1, "{mask:x}, ({row},{col})");
                    }
                }
            }
        }
    }

    #[test]
    fn border_cliques_are_pruned_before_conflict_search() {
        for n in [2_503, 10_007, 40_009] {
            let pattern = SparsityPattern::from_sorted_rows(
                n,
                (0..n).map(|i| {
                    if i == n / 2 {
                        (0..n).collect::<Vec<_>>()
                    } else {
                        vec![i.min(n / 2), i.max(n / 2)]
                    }
                }),
            );
            let limits = SparseAdLimits::unbounded().with_max_work(100 * n);
            let plan = pattern.color_jacobian_with_limits(limits).unwrap();
            let columns = pattern.color_columns_with_limits(limits).unwrap();
            assert_eq!(columns.color_count(), n);
            assert!(columns.colors().iter().copied().eq(0..n));
            assert_eq!(plan.color_count(), 3);
            assert!(plan.forward_color_count() > 0 && plan.reverse_color_count() > 0);
            assert_eq!(plan.seeds().len(), 3 * n - 2);
            assert_eq!(
                pattern.color_jacobian_with_limits(limits.with_max_work(0)),
                Err(BudgetExceeded::Exhausted { limit: 0 })
            );
            let token = symrs_core::CancellationToken::new();
            token.cancel();
            assert!(matches!(
                symrs_core::with_cancellation(&token, || pattern
                    .color_jacobian_with_limits(limits.with_max_work(0))),
                Err(BudgetExceeded::Cancelled(_))
            ));
        }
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
        let full = SparsityPattern::from_sorted_rows(3_000, std::iter::once(0..3_000));
        let linear = SparseAdLimits::unbounded().with_max_work(12_000);
        let columns = color_columns_with_limits(&full, linear).unwrap();
        assert_eq!(columns.color_count(), 3_000);
        assert!(columns.colors().iter().copied().eq(0..3_000));
        assert_eq!(
            color_rows_with_limits(&full.transpose().unwrap(), linear).unwrap(),
            columns
        );
        assert!(matches!(
            color_columns_with_limits(&full, linear.with_max_work(0)),
            Err(BudgetExceeded::Exhausted { limit: 0 })
        ));

        // Two overlapping cliques, neither spanning the entire pattern.
        let pattern = SparsityPattern::from_sorted_rows(3_001, [0..3_000, 1..3_001]);
        let limits = SparseAdLimits::default().with_max_work(8_000_000);
        assert_eq!(
            color_columns_with_limits(&pattern, limits),
            Err(BudgetExceeded::Exhausted { limit: 8_000_000 })
        );
        assert_eq!(
            color_rows_with_limits(&pattern.transpose().unwrap(), limits),
            Err(BudgetExceeded::Exhausted { limit: 8_000_000 })
        );
        let symmetric = SparsityPattern::from_sorted_rows(2, [[1], [0]]);
        assert_eq!(
            star_color_hessian_with_limits(&symmetric, limits.with_max_work(0)),
            Err(StarColoringError::Budget(BudgetExceeded::Exhausted {
                limit: 0
            }))
        );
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
