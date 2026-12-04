use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::linear::normal_forms::DenseMatrix;

use super::matrix::{TropicalMatrix, TropicalMatrixError};
use super::scalar::{Tropical, orient};

/// A finite tropical eigenvalue and generators of its nontrivial eigenvectors.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TropicalEigenspace<const MAX: bool> {
    pub eigenvalue: BigRational,
    pub generators: Vec<Vec<Tropical<MAX>>>,
}

impl<const MAX: bool> TropicalMatrix<MAX> {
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
