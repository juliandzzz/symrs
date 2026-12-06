use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::linear::normal_forms::{DenseMatrix, MatrixShapeError};
use thiserror::Error;

use super::scalar::{Tropical, orient};

/// Bounds the order of the finite matrix algorithms and each product dimension.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TropicalMatrixLimits {
    max_dimension: usize,
}

impl Default for TropicalMatrixLimits {
    fn default() -> Self {
        Self { max_dimension: 64 }
    }
}

impl TropicalMatrixLimits {
    #[must_use]
    pub const fn with_max_dimension(mut self, max_dimension: usize) -> Self {
        self.max_dimension = max_dimension;
        self
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Error)]
pub enum TropicalMatrixError {
    #[error(transparent)]
    Shape(#[from] MatrixShapeError),
    #[error("tropical matrix requires a positive dimension limit")]
    ZeroDimensionLimit,
    #[error("tropical matrix shape {rows} × {cols} exceeds dimension limit {limit}")]
    DimensionLimit {
        rows: usize,
        cols: usize,
        limit: usize,
    },
    #[error("tropical matrix operation requires a square matrix, got {rows} × {cols}")]
    NonSquare { rows: usize, cols: usize },
}

/// A dense min-plus or max-plus matrix, with row-major semiring entries.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TropicalMatrix<const MAX: bool> {
    entries: DenseMatrix<Tropical<MAX>>,
}

impl<const MAX: bool> TropicalMatrix<MAX> {
    pub fn new(
        rows: usize,
        cols: usize,
        entries: Vec<Tropical<MAX>>,
        limits: TropicalMatrixLimits,
    ) -> Result<Self, TropicalMatrixError> {
        let limit = limits.max_dimension;
        if limit == 0 {
            return Err(TropicalMatrixError::ZeroDimensionLimit);
        }
        if rows > limit || cols > limit {
            return Err(TropicalMatrixError::DimensionLimit { rows, cols, limit });
        }
        Ok(Self {
            entries: DenseMatrix::new(rows, cols, entries)?,
        })
    }

    #[must_use]
    pub const fn as_dense(&self) -> &DenseMatrix<Tropical<MAX>> {
        &self.entries
    }

    pub fn multiply(&self, rhs: &Self) -> Result<Self, TropicalMatrixError> {
        Ok(Self {
            entries: self.entries.multiply(&rhs.entries)?,
        })
    }

    fn minimization_weights(
        &self,
    ) -> Result<DenseMatrix<Option<BigRational>>, TropicalMatrixError> {
        let rows = self.entries.rows();
        let cols = self.entries.cols();
        if rows != cols {
            return Err(TropicalMatrixError::NonSquare { rows, cols });
        }
        Ok(DenseMatrix::from_fn(rows, cols, |i, j| {
            self.entries[(i, j)].as_finite().cloned().map(orient::<MAX>)
        })?)
    }

    /// Finds an optimal assignment by the Hungarian primal-dual algorithm.
    /// Infinity entries forbid assignments; `None` means no perfect matching exists.
    pub fn optimal_assignment(&self) -> Result<Option<TropicalAssignment>, TropicalMatrixError> {
        let weights = self.minimization_weights()?;
        let n = weights.rows();
        let mut column_rows = vec![0; n + 1];
        let mut row_price = vec![BigRational::zero(); n + 1];
        let mut column_price = row_price.clone();
        for row in 1..=n {
            column_rows[0] = row;
            if !augment(
                &weights,
                &mut column_rows,
                &mut row_price,
                &mut column_price,
            ) {
                return Ok(None);
            }
        }
        let mut columns = vec![0; n];
        for (column, row) in column_rows.into_iter().skip(1).enumerate() {
            columns[row - 1] = column;
        }
        let value = row_price
            .into_iter()
            .chain(column_price.into_iter().skip(1))
            .sum();
        Ok(Some(TropicalAssignment {
            columns,
            value: orient::<MAX>(value),
        }))
    }

    /// The optimum permutation weight, or the additive identity if no permutation is finite.
    pub fn permanent(&self) -> Result<Tropical<MAX>, TropicalMatrixError> {
        Ok(self
            .optimal_assignment()?
            .map_or(Tropical::Infinity, |a| Tropical::Finite(a.value)))
    }

    /// The sign-free tropical determinant, equal to the tropical permanent.
    pub fn determinant(&self) -> Result<Tropical<MAX>, TropicalMatrixError> {
        self.permanent()
    }

    /// Karp’s extremal directed cycle mean; `None` indicates an acyclic graph.
    pub fn cycle_mean(&self) -> Result<Option<BigRational>, TropicalMatrixError> {
        let weights = self.minimization_weights()?;
        let vertices: Vec<_> = (0..weights.rows()).collect();
        Ok(karp(&weights, &vertices).map(orient::<MAX>))
    }

    /// All finite eigenvalues, ordered from the extremal cycle mean inward.
    /// Unreachable coordinates in a generator have tropical weight `Infinity`.
    pub fn eigenspaces(&self) -> Result<Vec<TropicalEigenspace<MAX>>, TropicalMatrixError> {
        let weights = self.minimization_weights()?;
        let reach = reachability(&weights);
        let components = cyclic_components(&weights, &reach);
        let mut critical = BTreeMap::<_, Vec<_>>::new();
        for (root, mean) in &components {
            // A finite entry forces every predecessor to be finite; none may have a better cycle.
            if !components
                .iter()
                .any(|(pred, other)| reach[*pred][*root] && other < mean)
            {
                critical.entry(mean.clone()).or_default().push(*root);
            }
        }
        critical
            .into_iter()
            .map(|(mean, roots)| {
                let scope: Vec<_> = (0..weights.rows())
                    .filter(|&i| roots.iter().any(|&root| reach[i][root]))
                    .collect();
                critical_columns::<MAX>(&weights, &scope, &mean).map(|generators| {
                    TropicalEigenspace {
                        eigenvalue: orient::<MAX>(mean),
                        generators,
                    }
                })
            })
            .collect()
    }
}

/// One optimal perfect matching of matrix rows to columns.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TropicalAssignment {
    pub columns: Vec<usize>,
    pub value: BigRational,
}

fn augment(
    weights: &DenseMatrix<Option<BigRational>>,
    column_rows: &mut [usize],
    row_price: &mut [BigRational],
    column_price: &mut [BigRational],
) -> bool {
    let n = weights.rows();
    let mut used = vec![false; n + 1];
    let mut slack = vec![None; n + 1];
    let mut previous = vec![0; n + 1];
    let mut column = 0;
    while column_rows[column] != 0 {
        used[column] = true;
        let row = column_rows[column];
        for j in (1..=n).filter(|&j| !used[j]) {
            if let Some(weight) = &weights[(row - 1, j - 1)] {
                let reduced = weight - &row_price[row] - &column_price[j];
                if slack[j].as_ref().is_none_or(|old| &reduced < old) {
                    slack[j] = Some(reduced);
                    previous[j] = column;
                }
            }
        }
        let choice = (1..=n)
            .filter(|&j| !used[j])
            .filter_map(|j| slack[j].as_ref().map(|d| (j, d)))
            .min_by(|(_, a), (_, b)| a.cmp(b));
        let Some((next, delta)) = choice else {
            return false;
        };
        let delta = delta.clone();
        for j in 0..=n {
            if used[j] {
                row_price[column_rows[j]] += &delta;
                column_price[j] -= &delta;
            } else if let Some(value) = &mut slack[j] {
                *value -= &delta;
            }
        }
        column = next;
    }
    while column != 0 {
        let parent = previous[column];
        column_rows[column] = column_rows[parent];
        column = parent;
    }
    true
}

/// A finite tropical eigenvalue and generators of its nontrivial eigenvectors.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TropicalEigenspace<const MAX: bool> {
    pub eigenvalue: BigRational,
    pub generators: Vec<Vec<Tropical<MAX>>>,
}

fn karp(weights: &DenseMatrix<Option<BigRational>>, vertices: &[usize]) -> Option<BigRational> {
    let n = vertices.len();
    let mut layers = vec![vec![None; n]; n + 1];
    layers[0].fill(Some(BigRational::zero()));
    for length in 1..=n {
        let (before, after) = layers.split_at_mut(length);
        for (i, &from) in vertices.iter().enumerate() {
            if let Some(prefix) = &before[length - 1][i] {
                for (j, &to) in vertices.iter().enumerate() {
                    if let Some(edge) = &weights[(from, to)] {
                        minimize(&mut after[0][j], prefix + edge);
                    }
                }
            }
        }
    }
    let lengths: Vec<_> = (1..=n).rev().map(BigInt::from).collect();
    (0..n)
        .filter_map(|v| {
            let final_cost = layers[n][v].as_ref()?;
            layers[..n]
                .iter()
                .zip(&lengths)
                .filter_map(|(layer, length)| {
                    layer[v].as_ref().map(|cost| (final_cost - cost) / length)
                })
                .max()
        })
        .min()
}

fn reachability(weights: &DenseMatrix<Option<BigRational>>) -> Vec<Vec<bool>> {
    let n = weights.rows();
    (0..n)
        .map(|origin| {
            let mut reached = vec![false; n];
            let mut pending = vec![origin];
            reached[origin] = true;
            while let Some(from) = pending.pop() {
                for (to, known) in reached.iter_mut().enumerate() {
                    if !*known && weights[(from, to)].is_some() {
                        *known = true;
                        pending.push(to);
                    }
                }
            }
            reached
        })
        .collect()
}

fn cyclic_components(
    weights: &DenseMatrix<Option<BigRational>>,
    reach: &[Vec<bool>],
) -> Vec<(usize, BigRational)> {
    let n = weights.rows();
    let mut known = vec![false; n];
    let mut components = Vec::new();
    for root in 0..n {
        if known[root] {
            continue;
        }
        let component: Vec<_> = (root..n)
            .filter(|&v| reach[root][v] && reach[v][root])
            .collect();
        for &v in &component {
            known[v] = true;
        }
        if let Some(mean) = karp(weights, &component) {
            components.push((root, mean));
        }
    }
    components
}

fn critical_columns<const MAX: bool>(
    weights: &DenseMatrix<Option<BigRational>>,
    scope: &[usize],
    mean: &BigRational,
) -> Result<Vec<Vec<Tropical<MAX>>>, TropicalMatrixError> {
    let n = scope.len();
    let normalized = DenseMatrix::from_fn(n, n, |i, j| {
        weights[(scope[i], scope[j])]
            .as_ref()
            .map(|weight| weight - mean)
    })?;
    let distance = shortest_paths(&normalized);
    let mut generators = Vec::new();
    for j in 0..n {
        let critical = (0..n).any(|k| {
            normalized[(j, k)]
                .as_ref()
                .zip(distance[(k, j)].as_ref())
                .is_some_and(|(edge, path)| (edge + path).is_zero())
        });
        if critical {
            let mut column = vec![Tropical::Infinity; weights.rows()];
            for (i, &v) in scope.iter().enumerate() {
                if let Some(value) = &distance[(i, j)] {
                    column[v] = Tropical::Finite(orient::<MAX>(value.clone()));
                }
            }
            generators.push(column);
        }
    }
    Ok(generators)
}

fn shortest_paths(weights: &DenseMatrix<Option<BigRational>>) -> DenseMatrix<Option<BigRational>> {
    let n = weights.rows();
    let mut distance = weights.clone();
    for i in 0..n {
        distance[(i, i)] = Some(BigRational::zero());
    }
    for k in 0..n {
        for i in 0..n {
            for j in 0..n {
                if let (Some(a), Some(b)) = (&distance[(i, k)], &distance[(k, j)]) {
                    let through = a + b;
                    minimize(&mut distance[(i, j)], through);
                }
            }
        }
    }
    distance
}

fn minimize(value: &mut Option<BigRational>, candidate: BigRational) {
    if value.as_ref().is_none_or(|old| &candidate < old) {
        *value = Some(candidate);
    }
}
