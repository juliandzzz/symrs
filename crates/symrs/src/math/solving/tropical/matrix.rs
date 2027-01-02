use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_algebra::linear::normal_forms::{DenseMatrix, MatrixShapeError};
use symrs_core::graph::{AssignmentError, AssignmentWeight, DirectedGraph, WeightedGraph};
use thiserror::Error;

use super::scalar::{Tropical, orient};

/// Bounds the order of the finite matrix algorithms and each product dimension.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TropicalMatrixLimits {
    max_dimension: usize,
}

impl Default for TropicalMatrixLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl TropicalMatrixLimits {
    /// Removes work limits; representation and allocation checks still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_dimension: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_dimension(mut self, max_dimension: usize) -> Self {
        self.max_dimension = max_dimension;
        self
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Error)]
pub enum TropicalMatrixError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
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
    #[error("an improving cycle prevents a finite Kleene star")]
    ImprovingCycle,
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
        symrs_core::check_cancelled()?;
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
        symrs_core::check_cancelled()?;
        Ok(Self {
            entries: self.entries.multiply(&rhs.entries)?,
        })
    }

    fn minimization_weights(
        &self,
    ) -> Result<DenseMatrix<Option<BigRational>>, TropicalMatrixError> {
        symrs_core::check_cancelled()?;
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
        let graph = WeightedGraph::new(n, |i: usize, j: usize| weights[(i, j)].clone().map(Cost));
        let matching = graph.minimum_assignment().map_err(|error| match error {
            AssignmentError::Cancelled(e) => TropicalMatrixError::Cancelled(e),
            AssignmentError::SizeOverflow => {
                MatrixShapeError::SizeOverflow { rows: n, cols: n }.into()
            }
            AssignmentError::InvalidCost => unreachable!("rational arithmetic is exact"),
        })?;
        let Some(rows) = matching else {
            return Ok(None);
        };
        let mut columns = vec![0; n];
        let mut value = BigRational::zero();
        for (column, row) in rows.into_iter().enumerate() {
            columns[row] = column;
            value += weights[(row, column)]
                .as_ref()
                .expect("only finite edges are matched");
        }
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
        Ok(karp(&weights, &vertices)?.map(orient::<MAX>))
    }

    /// Best path weights over all finite paths, including empty paths.
    /// An improving cycle makes the star unbounded in the chosen semiring.
    pub fn kleene_star(&self) -> Result<Self, TropicalMatrixError> {
        let distance = shortest_paths(self.minimization_weights()?)?;
        let n = distance.rows();
        let entries = distance
            .into_entries()
            .into_iter()
            .map(|weight| {
                weight.map_or(Tropical::Infinity, |value| {
                    Tropical::Finite(orient::<MAX>(value))
                })
            })
            .collect();
        Ok(Self {
            entries: DenseMatrix::new(n, n, entries)?,
        })
    }

    /// All finite eigenvalues, ordered from the extremal cycle mean inward.
    /// Unreachable coordinates in a generator have tropical weight `Infinity`.
    pub fn eigenspaces(&self) -> Result<Vec<TropicalEigenspace<MAX>>, TropicalMatrixError> {
        let weights = self.minimization_weights()?;
        let mut edges: Vec<Vec<_>> = Vec::with_capacity(weights.rows());
        for row in 0..weights.rows() {
            symrs_core::check_cancelled()?;
            edges.push(
                (0..weights.cols())
                    .filter(|&j| weights[(row, j)].is_some())
                    .collect(),
            );
        }
        let graph = DirectedGraph::new(&edges);
        let reach = graph.reachability()?;
        let mut components = Vec::new();
        for vertices in graph.strongly_connected_components()?.groups {
            if let Some(mean) = karp(&weights, &vertices)? {
                components.push((vertices[0], mean));
            }
        }
        let mut critical = BTreeMap::<_, Vec<_>>::new();
        for (root, mean) in &components {
            symrs_core::check_cancelled()?;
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
                symrs_core::check_cancelled()?;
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

#[derive(Clone, Default, PartialEq, PartialOrd)]
struct Cost(BigRational);

impl AssignmentWeight for Cost {
    fn checked_sum(&self, rhs: &Self) -> Option<Self> {
        Some(Self(&self.0 + &rhs.0))
    }

    fn checked_difference(&self, rhs: &Self) -> Option<Self> {
        Some(Self(&self.0 - &rhs.0))
    }
}

/// A finite tropical eigenvalue and generators of its nontrivial eigenvectors.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TropicalEigenspace<const MAX: bool> {
    pub eigenvalue: BigRational,
    pub generators: Vec<Vec<Tropical<MAX>>>,
}

fn karp(
    weights: &DenseMatrix<Option<BigRational>>,
    vertices: &[usize],
) -> Result<Option<BigRational>, symrs_core::Cancelled> {
    let n = vertices.len();
    let mut layers = vec![vec![None; n]; n + 1];
    layers[0].fill(Some(BigRational::zero()));
    for length in 1..=n {
        let (before, after) = layers.split_at_mut(length);
        for (i, &from) in vertices.iter().enumerate() {
            symrs_core::check_cancelled()?;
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
    Ok((0..n)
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
        .min())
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
    let distance = shortest_paths(normalized.clone())?;
    let mut generators = Vec::new();
    for j in 0..n {
        symrs_core::check_cancelled()?;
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

fn shortest_paths(
    mut distance: DenseMatrix<Option<BigRational>>,
) -> Result<DenseMatrix<Option<BigRational>>, TropicalMatrixError> {
    let n = distance.rows();
    for i in 0..n {
        symrs_core::check_cancelled()?;
        minimize(&mut distance[(i, i)], BigRational::zero());
    }
    for k in 0..n {
        // Each cycle is visible on the diagonal of its last vertex in pivot order.
        if distance[(k, k)].as_ref().is_some_and(Signed::is_negative) {
            return Err(TropicalMatrixError::ImprovingCycle);
        }
        for i in 0..n {
            symrs_core::check_cancelled()?;
            for j in 0..n {
                if let (Some(a), Some(b)) = (&distance[(i, k)], &distance[(k, j)]) {
                    let through = a + b;
                    minimize(&mut distance[(i, j)], through);
                }
            }
        }
    }
    Ok(distance)
}

fn minimize(value: &mut Option<BigRational>, candidate: BigRational) {
    if value.as_ref().is_none_or(|old| &candidate < old) {
        *value = Some(candidate);
    }
}
