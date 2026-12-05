//! Exact polynomial filters on loopless, undirected rational weighted graphs.
//!
//! For the combinatorial Laplacian `L`, a relabeling by a permutation matrix `U`
//! replaces `L` by `ULUᵀ`. Thus `p(ULUᵀ)Ux = Up(L)x`: filtering commutes
//! with simultaneous relabeling of the graph and signal.
//!
//! ```
//! use num_rational::BigRational;
//! use symrs_ml::equivariance::graph::WeightedGraph;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let q = |n: i64, d: i64| BigRational::new(n.into(), d.into());
//! let graph = WeightedGraph::from_edges(3, &[(0, 1, q(1, 1))])?;
//! let coefficients = [q(1, 1), q(-1, 2)];
//! let filter = graph.certify_oversmoothing(&coefficients, q(0, 1))?;
//! let x = [q(1, 1), q(3, 1), q(9, 1)];
//! assert_eq!(filter.apply_repeated(&x, 1)?, [q(2, 1), q(2, 1), q(9, 1)]);
//! # Ok(())
//! # }
//! ```

use num_rational::BigRational;
use num_traits::{One, Pow, Signed, Zero};
use thiserror::Error;

/// A finite graph with nonnegative rational edge weights.
#[derive(Clone, Debug)]
pub struct WeightedGraph {
    neighbors: Vec<Vec<(usize, BigRational)>>,
    components: Vec<Vec<usize>>,
}

/// A fixed graph and polynomial filter with a verified contraction radius `ρ`.
///
/// Write `P` for orthogonal projection onto the kernel of `L`. For every signal
/// `x` and each nonnegative integer `k`,
/// `||p(L)^k x - Px||₂² ≤ ρ^(2k) ||x - Px||₂²`, with the factor at `k = 0` equal
/// to one. The limit `Px` averages each positive-weight connected component
/// independently, so it is the global mean projection only on a connected graph.
#[derive(Debug)]
pub struct CertifiedSmoothing<'a> {
    graph: &'a WeightedGraph,
    coefficients: &'a [BigRational],
    rho: BigRational,
}

/// Invalid graph or filter data, or a failed contraction claim.
#[derive(Clone, Debug, Eq, PartialEq, Error)]
pub enum GraphError {
    /// An endpoint is not a vertex of the graph.
    #[error("edge {edge} references vertex {vertex}, outside 0..{vertices}")]
    EdgeEndpoint {
        edge: usize,
        vertex: usize,
        vertices: usize,
    },
    /// Self-loops are outside the loopless graph model.
    #[error("edge {edge} is a self-loop at vertex {vertex}")]
    SelfLoop { edge: usize, vertex: usize },
    /// An edge weight is negative or has a zero denominator.
    #[error("edge {edge} must have a nonnegative rational weight")]
    EdgeWeight { edge: usize },
    /// The vertex adjacency table cannot be reserved.
    #[error("cannot reserve adjacency for {vertices} vertices")]
    VertexCount { vertices: usize },
    /// The signal has the wrong number of entries.
    #[error("expected {expected} signal entries, got {actual}")]
    SignalLength { expected: usize, actual: usize },
    /// A signal entry has a zero denominator.
    #[error("signal entry {vertex} has a zero denominator")]
    SignalEntry { vertex: usize },
    /// A polynomial coefficient has a zero denominator.
    #[error("filter coefficient {degree} has a zero denominator")]
    Coefficient { degree: usize },
    /// The filter does not fix the Laplacian kernel.
    #[error("oversmoothing requires p(0) = 1")]
    NonUnitConstant,
    /// The proposed radius is not a rational in `[0, 1)`.
    #[error("the contraction radius must be rational and satisfy 0 <= rho < 1")]
    ContractionRadius,
    /// The proposed radius does not bound the filter on the kernel complement.
    #[error("the filter exceeds the claimed contraction radius on the Laplacian kernel complement")]
    NotContractive,
}

impl WeightedGraph {
    /// Construct a graph on `0..vertex_count` from `(u, v, weight)` triples.
    ///
    /// Each triple contributes its weight once to the undirected pair `{u,v}`.
    /// Repeated pairs therefore add weights, even if supplied in reverse order.
    /// Zero weights do not create adjacency; isolated vertices and the empty
    /// graph are allowed.
    ///
    /// # Errors
    ///
    /// Returns an error for an out-of-range endpoint, a self-loop, a negative
    /// or zero-denominator weight, or an unreservable vertex adjacency table.
    pub fn from_edges(
        vertex_count: usize,
        edges: &[(usize, usize, BigRational)],
    ) -> Result<Self, GraphError> {
        let mut neighbors = Vec::new();
        neighbors
            .try_reserve_exact(vertex_count)
            .map_err(|_| GraphError::VertexCount {
                vertices: vertex_count,
            })?;
        neighbors.resize_with(vertex_count, Vec::new);
        for (edge, (u, v, weight)) in edges.iter().enumerate() {
            for &vertex in [u, v] {
                if vertex >= vertex_count {
                    return Err(GraphError::EdgeEndpoint {
                        edge,
                        vertex,
                        vertices: vertex_count,
                    });
                }
            }
            if u == v {
                return Err(GraphError::SelfLoop { edge, vertex: *u });
            }
            if weight.denom().is_zero() || weight.is_negative() {
                return Err(GraphError::EdgeWeight { edge });
            }
            if !weight.is_zero() {
                let weight = weight.reduced();
                neighbors[*u].push((*v, weight.clone()));
                neighbors[*v].push((*u, weight));
            }
        }
        let components = connected_components(&neighbors);
        Ok(Self {
            neighbors,
            components,
        })
    }

    /// Number of vertices (and expected length of a vertex signal).
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.neighbors.len()
    }

    /// Apply `p(L)` to `signal` by Horner evaluation, without forming `p(L)`.
    ///
    /// Coefficients are ordered `[c₀, c₁, …]` in ascending powers of `L`.
    /// Empty and all-zero coefficient slices yield the zero signal. A constant
    /// polynomial scales the input by that constant. A degree-`d` polynomial
    /// at a vertex depends only on input values within `d` positive-weight
    /// edges of that vertex. Each application of `L` accesses only the vertex
    /// itself and its immediate neighbors, giving the radius bound by induction.
    ///
    /// # Errors
    ///
    /// Returns an error unless the signal has one entry per vertex and all
    /// signal entries and coefficients have nonzero denominators.
    pub fn apply_filter(
        &self,
        coefficients: &[BigRational],
        signal: &[BigRational],
    ) -> Result<Vec<BigRational>, GraphError> {
        self.validate_signal(signal)?;
        validate_coefficients(coefficients)?;
        Ok(self.eval_polynomial(coefficients, signal))
    }

    /// Orthogonally project onto `ker(L)` by exact componentwise averaging.
    ///
    /// A signal lies in `ker(L)` exactly when it is constant on each
    /// positive-weight connected component. This follows from the quadratic
    /// form `xᵀLx = Σ_{(u,v)} w_uv (x_u - x_v)^2`, summing over undirected edges.
    /// An isolated vertex retains its value.
    ///
    /// # Errors
    ///
    /// Returns an error unless the signal has one rational entry per vertex.
    pub fn project_onto_kernel(
        &self,
        signal: &[BigRational],
    ) -> Result<Vec<BigRational>, GraphError> {
        self.validate_signal(signal)?;
        Ok(self.project(signal))
    }

    /// Certify that repeated applications of a fixed filter converge to `Px`.
    ///
    /// With `p(0) = 1`, the real symmetric operator `p(L)` fixes `ker(L)` and
    /// preserves its orthogonal complement. On that complement we check that
    /// the two quadratic forms `ρI + p(L)` and `ρI - p(L)` are positive
    /// semidefinite by exact rational Schur complements. This bounds every
    /// eigenvalue on the complement in `[-ρ, ρ]` and yields the squared
    /// Euclidean error bound of [`CertifiedSmoothing`]. The test is vacuous
    /// on a graph with no positive-weight edges.
    ///
    /// The check forms dense rational matrices on each component's mean-zero
    /// subspace; ordinary filtering does not form those matrices.
    ///
    /// # Errors
    ///
    /// Returns an error for a zero-denominator coefficient, `p(0) ≠ 1`, a
    /// radius outside the rational interval `[0, 1)`, or a failed bound.
    pub fn certify_oversmoothing<'a>(
        &'a self,
        coefficients: &'a [BigRational],
        rho: BigRational,
    ) -> Result<CertifiedSmoothing<'a>, GraphError> {
        validate_coefficients(coefficients)?;
        if !coefficients.first().is_some_and(One::is_one) {
            return Err(GraphError::NonUnitConstant);
        }
        if rho.denom().is_zero() {
            return Err(GraphError::ContractionRadius);
        }
        let rho = rho.reduced();
        if rho.is_negative() || rho >= BigRational::one() {
            return Err(GraphError::ContractionRadius);
        }
        if !self.contracts_on_kernel_complement(coefficients, &rho) {
            return Err(GraphError::NotContractive);
        }
        Ok(CertifiedSmoothing {
            graph: self,
            coefficients,
            rho,
        })
    }
}

impl CertifiedSmoothing<'_> {
    /// The verified radius `ρ` controlling contraction on `ker(L)ᵖᵉʳᵖ`.
    #[must_use]
    pub fn contraction_radius(&self) -> &BigRational {
        &self.rho
    }

    /// Apply the certified filter `steps` times; zero steps return the input.
    ///
    /// # Errors
    ///
    /// Returns an error unless the signal has one rational entry per vertex.
    pub fn apply_repeated(
        &self,
        signal: &[BigRational],
        steps: usize,
    ) -> Result<Vec<BigRational>, GraphError> {
        self.graph.validate_signal(signal)?;
        let mut result = signal.to_vec();
        for _ in 0..steps {
            result = self.graph.eval_polynomial(self.coefficients, &result);
        }
        Ok(result)
    }

    /// Compute `ρ^(2 steps) ||signal - P signal||₂²` without applying the filter.
    ///
    /// # Errors
    ///
    /// Returns an error unless the signal has one rational entry per vertex.
    pub fn squared_error_bound(
        &self,
        signal: &[BigRational],
        steps: usize,
    ) -> Result<BigRational, GraphError> {
        self.graph.validate_signal(signal)?;
        let initial_error = signal
            .iter()
            .zip(self.graph.project(signal))
            .map(|(value, mean)| {
                let residual = value - mean;
                &residual * &residual
            })
            .sum::<BigRational>();
        Ok(Pow::pow(&self.rho * &self.rho, steps) * initial_error)
    }
}

impl WeightedGraph {
    fn validate_signal(&self, signal: &[BigRational]) -> Result<(), GraphError> {
        if signal.len() != self.vertex_count() {
            return Err(GraphError::SignalLength {
                expected: self.vertex_count(),
                actual: signal.len(),
            });
        }
        if let Some(vertex) = signal.iter().position(|value| value.denom().is_zero()) {
            return Err(GraphError::SignalEntry { vertex });
        }
        Ok(())
    }

    fn eval_polynomial(
        &self,
        coefficients: &[BigRational],
        signal: &[BigRational],
    ) -> Vec<BigRational> {
        let Some(degree) = coefficients.iter().rposition(|c| !c.is_zero()) else {
            return vec![BigRational::zero(); self.vertex_count()];
        };
        let mut result: Vec<_> = signal
            .iter()
            .map(|value| &coefficients[degree] * value)
            .collect();
        for coefficient in coefficients[..degree].iter().rev() {
            result = self.apply_laplacian(&result);
            if !coefficient.is_zero() {
                for (entry, value) in result.iter_mut().zip(signal) {
                    *entry += coefficient * value;
                }
            }
        }
        result
    }

    fn apply_laplacian(&self, signal: &[BigRational]) -> Vec<BigRational> {
        self.neighbors
            .iter()
            .zip(signal)
            .map(|(row, value)| {
                row.iter()
                    .map(|(neighbor, weight)| weight * (value - &signal[*neighbor]))
                    .sum()
            })
            .collect()
    }

    fn project(&self, signal: &[BigRational]) -> Vec<BigRational> {
        let mut result = vec![BigRational::zero(); self.vertex_count()];
        for component in &self.components {
            let sum: BigRational = component.iter().map(|&vertex| &signal[vertex]).sum();
            let mean = sum / BigRational::from_integer(component.len().into());
            for &vertex in component {
                result[vertex] = mean.clone();
            }
        }
        result
    }

    fn contracts_on_kernel_complement(
        &self,
        coefficients: &[BigRational],
        rho: &BigRational,
    ) -> bool {
        let mut direction = vec![BigRational::zero(); self.vertex_count()];
        let twice_rho = rho + rho;
        for component in &self.components {
            let (&anchor, others) = component.split_last().expect("components are nonempty");
            // The component contrasts e_v - e_anchor form a mean-zero basis
            // with Gram entries 2 on the diagonal and 1 off the diagonal.
            direction[anchor] = -BigRational::one();
            let mut lower_slack = Vec::with_capacity(others.len());
            let mut upper_slack = Vec::with_capacity(others.len());
            for (i, &vertex) in others.iter().enumerate() {
                direction[vertex].set_one();
                let filtered = self.eval_polynomial(coefficients, &direction);
                direction[vertex].set_zero();

                let (lower_row, upper_row) = others[i..]
                    .iter()
                    .map(|&other| {
                        let gram = if other == vertex { &twice_rho } else { rho };
                        let response = &filtered[other] - &filtered[anchor];
                        (gram + &response, gram - response)
                    })
                    .unzip();
                lower_slack.push(lower_row);
                upper_slack.push(upper_row);
            }
            direction[anchor].set_zero();
            if !positive_semidefinite(lower_slack) || !positive_semidefinite(upper_slack) {
                return false;
            }
        }
        true
    }
}

fn validate_coefficients(coefficients: &[BigRational]) -> Result<(), GraphError> {
    if let Some(degree) = coefficients
        .iter()
        .position(|value| value.denom().is_zero())
    {
        return Err(GraphError::Coefficient { degree });
    }
    Ok(())
}

fn connected_components(adjacency: &[Vec<(usize, BigRational)>]) -> Vec<Vec<usize>> {
    let mut components = Vec::new();
    let mut visited = vec![false; adjacency.len()];
    let mut pending = Vec::new();
    for start in 0..adjacency.len() {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        pending.push(start);
        let mut component = Vec::new();
        while let Some(vertex) = pending.pop() {
            component.push(vertex);
            for &(neighbor, _) in &adjacency[vertex] {
                if !visited[neighbor] {
                    visited[neighbor] = true;
                    pending.push(neighbor);
                }
            }
        }
        components.push(component);
    }
    components
}

// An upper-triangular row starts at its diagonal. A positive pivot reduces PSD
// to its Schur complement; a zero diagonal in a PSD matrix forces its row to zero.
fn positive_semidefinite(mut upper_triangle: Vec<Vec<BigRational>>) -> bool {
    for pivot in 0..upper_triangle.len() {
        let (processed, trailing) = upper_triangle.split_at_mut(pivot + 1);
        let (diagonal, cross) = processed[pivot]
            .split_first()
            .expect("each row has a diagonal");
        if diagonal.is_negative() {
            return false;
        }
        if diagonal.is_zero() {
            if cross.iter().any(|entry| !entry.is_zero()) {
                return false;
            }
            continue;
        }
        for (i, row) in trailing.iter_mut().enumerate() {
            let scale = &cross[i] / diagonal;
            for (entry, value) in row.iter_mut().zip(&cross[i..]) {
                *entry -= &scale * value;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighted_polynomial_uses_ascending_coefficients_and_is_local() {
        let graph = WeightedGraph::from_edges(5, &weighted_path()).unwrap();
        let filter = [q(1, 1), q(-1, 2), q(1, 4), q(0, 1)];
        let signal = [q(1, 1), q(3, 1), q(-2, 1), q(4, 1), q(0, 1)];
        let expected = [q(0, 1), q(25, 2), q(-14, 1), q(9, 1), q(-3, 2)];
        assert_eq!(graph.apply_filter(&filter, &signal).unwrap(), expected);

        let mut changed = signal;
        changed[3] = q(-9, 1);
        changed[4] = q(101, 2);
        let changed = graph.apply_filter(&filter, &changed).unwrap();
        assert_eq!(changed[0], expected[0]);
        assert_ne!(changed[1], expected[1]);
    }

    #[test]
    fn filter_and_kernel_projection_commute_with_vertex_relabeling() {
        let order = [4, 2, 0, 5, 1, 3];
        let edges = weighted_path();
        let relabeled_edges = edges
            .clone()
            .map(|(u, v, weight)| (order[u], order[v], weight));
        let graph = WeightedGraph::from_edges(order.len(), &edges).unwrap();
        let relabeled = WeightedGraph::from_edges(order.len(), &relabeled_edges).unwrap();
        let filter = [q(-2, 3), q(3, 2), q(1, 5), q(-4, 7)];
        let signal = [q(3, 2), q(-7, 1), q(1, 1), q(5, 3), q(2, 1), q(11, 1)];
        let permute = |values: &[BigRational]| {
            let mut permuted = vec![BigRational::zero(); order.len()];
            for (old, &new) in order.iter().enumerate() {
                permuted[new] = values[old].clone();
            }
            permuted
        };
        let permuted_signal = permute(&signal);
        let original = graph.apply_filter(&filter, &signal).unwrap();
        assert_eq!(
            relabeled.apply_filter(&filter, &permuted_signal).unwrap(),
            permute(&original)
        );
        let projection = graph.project_onto_kernel(&signal).unwrap();
        assert_eq!(
            relabeled.project_onto_kernel(&permuted_signal).unwrap(),
            permute(&projection)
        );
    }

    #[test]
    fn constant_polynomials_scale_and_zero_polynomials_annihilate() {
        let graph = WeightedGraph::from_edges(2, &[(0, 1, q(5, 3))]).unwrap();
        let signal = [q(2, 3), q(-4, 3)];
        assert_eq!(
            graph.apply_filter(&[q(3, 2), q(0, 1)], &signal).unwrap(),
            [q(1, 1), q(-2, 1)]
        );
        assert_eq!(
            graph.apply_filter(&[], &signal).unwrap(),
            [q(0, 1), q(0, 1)]
        );
        assert_eq!(
            graph.apply_filter(&[q(0, 1), q(0, 1)], &signal).unwrap(),
            [q(0, 1), q(0, 1)]
        );
    }

    #[test]
    fn disconnected_oversmoothing_preserves_component_means_with_exact_decay() {
        let graph =
            WeightedGraph::from_edges(5, &[(0, 1, q(3, 2)), (2, 3, q(1, 2)), (1, 2, q(0, 1))])
                .unwrap();
        let filter = [q(1, 1), q(-1, 2)];
        let certificate = graph.certify_oversmoothing(&filter, q(1, 2)).unwrap();
        let signal = [q(1, 1), q(5, 1), q(0, 1), q(2, 1), q(8, 1)];
        let projection = graph.project_onto_kernel(&signal).unwrap();
        assert_eq!(projection, [q(3, 1), q(3, 1), q(1, 1), q(1, 1), q(8, 1)]);
        assert_eq!(
            graph.apply_filter(&filter, &projection).unwrap(),
            projection
        );
        assert_eq!(certificate.contraction_radius(), &q(1, 2));
        assert_eq!(certificate.apply_repeated(&signal, 0).unwrap(), signal);
        assert_eq!(
            certificate.apply_repeated(&signal, 1).unwrap(),
            [q(4, 1), q(2, 1), q(1, 2), q(3, 2), q(8, 1)]
        );

        for (steps, bound) in [q(10, 1), q(5, 2), q(5, 8), q(5, 32)]
            .into_iter()
            .enumerate()
        {
            let iterated = certificate.apply_repeated(&signal, steps).unwrap();
            let squared_distance = iterated
                .iter()
                .zip(&projection)
                .map(|(value, mean)| (value - mean).pow(2))
                .sum::<BigRational>();
            assert_eq!(squared_distance, bound);
            assert_eq!(
                certificate.squared_error_bound(&signal, steps).unwrap(),
                bound
            );
        }
    }

    #[test]
    fn exact_psd_certificate_accepts_and_rejects_rational_bounds_on_irrational_modes() {
        // The positive Laplacian eigenvalues are 3 ± √3, so max |p(λ)| = (1 + √3)/4.
        let graph = WeightedGraph::from_edges(3, &[(0, 1, q(1, 1)), (1, 2, q(2, 1))]).unwrap();
        let filter = [q(1, 1), q(-1, 4)];
        assert!(graph.certify_oversmoothing(&filter, q(7, 10)).is_ok());
        for rho in [q(2, 3), q(5, 8)] {
            // At rho = 5/8 the first upper slack has zero diagonal but nonzero off-diagonal.
            assert_eq!(
                graph.certify_oversmoothing(&filter, rho).unwrap_err(),
                GraphError::NotContractive
            );
        }
    }

    #[test]
    fn certificate_rejects_a_negative_mode_below_minus_rho() {
        let graph = WeightedGraph::from_edges(2, &[(0, 1, q(3, 2))]).unwrap();
        let filter = [q(1, 1), q(-1, 2)];
        assert_eq!(
            graph.certify_oversmoothing(&filter, q(1, 4)).unwrap_err(),
            GraphError::NotContractive
        );
        assert!(graph.certify_oversmoothing(&filter, q(1, 2)).is_ok());
    }

    #[test]
    fn zero_radius_certificate_gives_the_projection_in_one_step() {
        let graph = WeightedGraph::from_edges(2, &[(0, 1, q(1, 1))]).unwrap();
        let filter = [q(1, 1), q(0, 1), q(-1, 4)];
        let certificate = graph.certify_oversmoothing(&filter, q(0, 1)).unwrap();
        let signal = [q(1, 1), q(-1, 1)];
        assert_eq!(
            certificate.squared_error_bound(&signal, 0).unwrap(),
            q(2, 1)
        );
        assert_eq!(
            certificate.squared_error_bound(&signal, 1).unwrap(),
            q(0, 1)
        );
        assert_eq!(
            certificate.apply_repeated(&signal, 1).unwrap(),
            [q(0, 1), q(0, 1)]
        );
    }

    #[test]
    fn graphs_without_adjacency_have_no_modes_to_contract() {
        let empty = WeightedGraph::from_edges(0, &[]).unwrap();
        let edgeless = WeightedGraph::from_edges(2, &[(0, 1, q(0, 1))]).unwrap();
        let filter = [q(1, 1), q(7, 2)];
        let x = [q(3, 1), q(-1, 1)];
        assert_eq!(empty.vertex_count(), 0);
        assert_eq!(edgeless.vertex_count(), 2);
        for (graph, signal) in [(&empty, &x[..0]), (&edgeless, &x[..])] {
            let certificate = graph.certify_oversmoothing(&filter, q(0, 1)).unwrap();
            assert_eq!(graph.project_onto_kernel(signal).unwrap(), signal);
            assert_eq!(certificate.apply_repeated(signal, 3).unwrap(), signal);
            assert_eq!(certificate.squared_error_bound(signal, 3).unwrap(), q(0, 1));
        }
    }

    #[test]
    fn invalid_edge_data_and_unrepresentable_order_are_rejected() {
        assert_eq!(
            WeightedGraph::from_edges(2, &[(0, 2, q(1, 1))]).unwrap_err(),
            GraphError::EdgeEndpoint {
                edge: 0,
                vertex: 2,
                vertices: 2
            },
        );
        assert_eq!(
            WeightedGraph::from_edges(2, &[(1, 1, q(0, 1))]).unwrap_err(),
            GraphError::SelfLoop { edge: 0, vertex: 1 },
        );
        for weight in [q(-1, 3), raw_q(1, 0)] {
            assert_eq!(
                WeightedGraph::from_edges(2, &[(0, 1, weight)]).unwrap_err(),
                GraphError::EdgeWeight { edge: 0 }
            );
        }
        assert_eq!(
            WeightedGraph::from_edges(usize::MAX, &[]).unwrap_err(),
            GraphError::VertexCount {
                vertices: usize::MAX
            },
        );
    }

    #[test]
    fn invalid_signal_dimensions_and_zero_denominators_are_rejected() {
        let graph = WeightedGraph::from_edges(2, &[(0, 1, q(1, 1))]).unwrap();
        let filter = [q(1, 1), q(-1, 2)];
        let certificate = graph.certify_oversmoothing(&filter, q(0, 1)).unwrap();
        let x = [q(9, 1), q(7, 1)];
        let length_error = GraphError::SignalLength {
            expected: 2,
            actual: 1,
        };
        assert_eq!(graph.apply_filter(&[], &x[..1]).unwrap_err(), length_error);
        assert_eq!(
            graph.project_onto_kernel(&x[..1]).unwrap_err(),
            length_error
        );
        assert_eq!(
            certificate.apply_repeated(&x[..1], 0).unwrap_err(),
            length_error
        );
        assert_eq!(
            certificate.squared_error_bound(&x[..1], 0).unwrap_err(),
            length_error
        );
        assert_eq!(
            graph
                .apply_filter(&[], &[q(1, 1), raw_q(0, 0)])
                .unwrap_err(),
            GraphError::SignalEntry { vertex: 1 }
        );
        let invalid = [q(1, 1), raw_q(0, 0)];
        assert_eq!(
            graph.apply_filter(&invalid, &x).unwrap_err(),
            GraphError::Coefficient { degree: 1 }
        );
        assert_eq!(
            graph.certify_oversmoothing(&invalid, q(0, 1)).unwrap_err(),
            GraphError::Coefficient { degree: 1 }
        );
    }

    #[test]
    fn certificate_requires_unit_constant_and_a_strict_radius() {
        let graph = WeightedGraph::from_edges(2, &[(0, 1, q(1, 1))]).unwrap();
        for filter in [&[][..], &[q(0, 1), q(-1, 3)], &[q(-1, 1)]] {
            assert_eq!(
                graph.certify_oversmoothing(filter, q(1, 2)).unwrap_err(),
                GraphError::NonUnitConstant
            );
        }
        let filter = [q(1, 1), q(-1, 2)];
        for rho in [q(-1, 2), q(1, 1), q(2, 1), raw_q(0, 0)] {
            assert_eq!(
                graph.certify_oversmoothing(&filter, rho).unwrap_err(),
                GraphError::ContractionRadius
            );
        }
        assert_eq!(
            graph
                .certify_oversmoothing(&[q(1, 1)], q(3, 4))
                .unwrap_err(),
            GraphError::NotContractive
        );
    }

    #[test]
    fn noncanonical_rationals_are_interpreted_by_value() {
        let graph = WeightedGraph::from_edges(2, &[(0, 1, raw_q(-2, -2))]).unwrap();
        let filter = [raw_q(-3, -3), raw_q(2, -4)];
        let certificate = graph.certify_oversmoothing(&filter, raw_q(-1, -2)).unwrap();
        let signal = [raw_q(-2, -2), raw_q(6, 2)];
        assert_eq!(certificate.contraction_radius(), &q(1, 2));
        assert_eq!(
            certificate.apply_repeated(&signal, 1).unwrap(),
            [q(2, 1), q(2, 1)]
        );
    }

    fn weighted_path() -> [(usize, usize, BigRational); 6] {
        [
            (0, 1, q(1, 6)),
            (1, 0, q(1, 3)),
            (1, 2, q(2, 1)),
            (2, 3, q(1, 1)),
            (3, 4, q(1, 1)),
            (0, 4, q(0, 1)),
        ]
    }

    fn q(n: i64, d: i64) -> BigRational {
        BigRational::new(n.into(), d.into())
    }

    fn raw_q(n: i64, d: i64) -> BigRational {
        BigRational::new_raw(n.into(), d.into())
    }
}
