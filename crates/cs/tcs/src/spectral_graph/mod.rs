//! Exact algebraic, electrical, and spectral invariants of undirected multigraphs.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::linear::{dense_modular, normal_forms::DenseMatrix};
use symrs_algebra::{RationalFunction, RationalFunctionMatrix, UniPolynomial};
use symrs_core::Symbol;

use crate::{TcsError, TcsLimits};

mod graph_polynomials;
mod ramanujan;

pub use graph_polynomials::*;
pub use ramanujan::RamanujanCertificate;

/// An edge list on vertices `0..order` with exact rational weights.
/// Parallel edges, loops, and zero-weight edges retain their identities.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightedGraph {
    order: usize,
    edges: Vec<(usize, usize, BigRational)>,
}

/// A claimed effective resistance and a potential at every vertex for unit current
/// injected at the source and removed at the sink. Potentials are in vertex order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResistanceCertificate {
    pub resistance: BigRational,
    pub potentials: Vec<BigRational>,
}

impl WeightedGraph {
    /// Constructs a graph, retaining the supplied order and orientation of the edges.
    /// Edges are interpreted as undirected, and weights may be signed.
    ///
    /// # Errors
    /// Returns [`TcsError::InvalidInput`] for an out-of-range endpoint or a zero
    /// denominator in a raw rational weight.
    pub fn new(
        order: usize,
        mut edges: Vec<(usize, usize, BigRational)>,
    ) -> Result<Self, TcsError> {
        for (u, v, weight) in &mut edges {
            if *u >= order || *v >= order {
                return Err(TcsError::InvalidInput("edge endpoint out of range"));
            }
            if weight.denom().is_zero() {
                return Err(TcsError::InvalidInput("edge weight has a zero denominator"));
            }
            let (numerator, denominator) = std::mem::take(weight).into_raw();
            *weight = BigRational::new(numerator, denominator);
        }
        Ok(Self { order, edges })
    }

    /// Number of vertices, including isolated vertices.
    pub fn order(&self) -> usize {
        self.order
    }

    /// The individual undirected edges in input order.
    pub fn edges(&self) -> &[(usize, usize, BigRational)] {
        &self.edges
    }

    /// Weighted adjacency matrix. A loop of weight `w` contributes `2w` on the diagonal.
    ///
    /// # Errors
    /// Returns [`TcsError::LimitExceeded`] if the matrix or its construction exceeds the limits.
    pub fn adjacency(&self, limits: TcsLimits) -> Result<Vec<Vec<BigRational>>, TcsError> {
        self.require_square_matrix(self.order, limits)?;
        require_graph_work(
            limits,
            &[self.order.checked_pow(2), self.edges.len().checked_mul(2)],
        )?;
        Ok(self.build_adjacency())
    }

    /// Weighted degrees (the adjacency row sums), counting each loop twice.
    ///
    /// # Errors
    /// Returns [`TcsError::LimitExceeded`] if the vector or its construction exceeds the limits.
    pub fn degrees(&self, limits: TcsLimits) -> Result<Vec<BigRational>, TcsError> {
        limits.require_states(self.order)?;
        require_graph_work(limits, &[Some(self.order), self.edges.len().checked_mul(2)])?;
        Ok(self.build_degrees())
    }

    /// Diagonal matrix of the weighted degrees, counting each loop twice.
    ///
    /// # Errors
    /// Returns [`TcsError::LimitExceeded`] if the matrix or its construction exceeds the limits.
    pub fn degree_matrix(&self, limits: TcsLimits) -> Result<Vec<Vec<BigRational>>, TcsError> {
        self.require_square_matrix(self.order, limits)?;
        require_graph_work(
            limits,
            &[
                self.order.checked_pow(2),
                Some(self.order),
                self.edges.len().checked_mul(2),
            ],
        )?;
        let mut matrix = zero_square(self.order);
        for (i, degree) in self.build_degrees().into_iter().enumerate() {
            matrix[i][i] = degree;
        }
        Ok(matrix)
    }

    /// Combinatorial Laplacian `D − A`. The contributions of loops cancel.
    ///
    /// # Errors
    /// Returns [`TcsError::LimitExceeded`] if the matrix or its construction exceeds the limits.
    pub fn laplacian(&self, limits: TcsLimits) -> Result<Vec<Vec<BigRational>>, TcsError> {
        self.require_square_matrix(self.order, limits)?;
        require_graph_work(
            limits,
            &[self.order.checked_pow(2), self.edges.len().checked_mul(4)],
        )?;
        Ok(self.laplacian_minor(self.order, Some))
    }

    /// Sum over spanning trees of the product of their edge weights, via a
    /// Laplacian cofactor and certified modular elimination.
    ///
    /// The empty graph has zero spanning trees. The one-vertex graph has one,
    /// given by the empty product; loops never enter a spanning tree.
    ///
    /// # Errors
    /// Returns an error if the cofactor exceeds the limits or exact elimination fails.
    pub fn spanning_tree_weight(&self, limits: TcsLimits) -> Result<BigRational, TcsError> {
        if self.order <= 1 {
            return Ok(BigRational::from_integer(self.order.into()));
        }
        let size = self.order - 1;
        self.require_square_matrix(size, limits)?;
        require_graph_work(
            limits,
            &[
                size.checked_pow(2),
                size.checked_pow(3),
                self.edges.len().checked_mul(4),
            ],
        )?;
        rational_determinant(self.laplacian_minor(size, |v| (v < size).then_some(v)))
    }

    /// Effective resistance for nonnegative edge conductances. Zero-weight edges
    /// and loops carry no current. The two-terminal resistance at one vertex is zero.
    ///
    /// # Errors
    /// Returns an error for invalid terminals, negative conductances, distinct
    /// terminals with no positive-weight path (infinite resistance), or exceeded limits.
    pub fn effective_resistance(
        &self,
        source: usize,
        sink: usize,
        limits: TcsLimits,
    ) -> Result<BigRational, TcsError> {
        Ok(self
            .resistance_certificate(source, sink, limits)?
            .resistance)
    }

    /// Expected round-trip time in the walk with transition matrix `D⁻¹A`,
    /// equal to resistance times the total weighted degree of the terminals' component.
    /// The hitting time from a vertex to itself is zero, including at isolated vertices.
    ///
    /// # Errors
    /// Returns an error for invalid terminals, negative conductances, distinct
    /// terminals with no positive-weight path (infinite commute time), or exceeded limits.
    pub fn commute_time(
        &self,
        source: usize,
        sink: usize,
        limits: TcsLimits,
    ) -> Result<BigRational, TcsError> {
        let (certificate, volume) = self.solve_electrical(source, sink, limits)?;
        Ok(certificate.resistance * volume)
    }

    /// Returns the exact resistance and a potential vector grounded at `sink`
    /// and zero on components not containing `source`.
    ///
    /// # Errors
    /// Returns the same domain and resource errors as [`Self::effective_resistance`].
    pub fn resistance_certificate(
        &self,
        source: usize,
        sink: usize,
        limits: TcsLimits,
    ) -> Result<ResistanceCertificate, TcsError> {
        self.solve_electrical(source, sink, limits)
            .map(|(certificate, _)| certificate)
    }

    /// Checks the voltage drop and Kirchhoff equations directly, without solving
    /// a matrix system. Constant potential shifts on any component are immaterial.
    /// Invalid certificate data is rejected with `Ok(false)`.
    ///
    /// # Errors
    /// Returns an error for invalid terminals, negative conductances, or exceeded limits.
    pub fn verify_resistance_certificate(
        &self,
        source: usize,
        sink: usize,
        certificate: &ResistanceCertificate,
        limits: TcsLimits,
    ) -> Result<bool, TcsError> {
        self.check_terminals(source, sink)?;
        limits.require_states(self.order)?;
        require_graph_work(
            limits,
            &[self.order.checked_mul(3), self.edges.len().checked_mul(5)],
        )?;
        self.require_conductances()?;
        let potentials = &certificate.potentials;
        if potentials.len() != self.order
            || certificate.resistance.denom().is_zero()
            || potentials
                .iter()
                .any(|potential| potential.denom().is_zero())
            || certificate.resistance != &potentials[source] - &potentials[sink]
        {
            return Ok(false);
        }
        let mut current = vec![BigRational::zero(); self.order];
        for (u, v, w) in &self.edges {
            if u != v {
                let flow = w * (&potentials[*u] - &potentials[*v]);
                current[*u] += &flow;
                current[*v] -= flow;
            }
        }
        current[source] -= BigRational::one();
        current[sink] += BigRational::one();
        Ok(current.iter().all(Zero::is_zero))
    }

    fn solve_electrical(
        &self,
        source: usize,
        sink: usize,
        limits: TcsLimits,
    ) -> Result<(ResistanceCertificate, BigRational), TcsError> {
        self.check_terminals(source, sink)?;
        limits.require_states(self.order)?;
        require_graph_work(limits, &[Some(self.order), Some(self.edges.len())])?;
        self.require_conductances()?;
        if source == sink {
            return Ok((
                ResistanceCertificate {
                    resistance: BigRational::zero(),
                    potentials: vec![BigRational::zero(); self.order],
                },
                BigRational::zero(),
            ));
        }
        let component_work = self.component_work(limits)?;
        let component = self.color_positive_component(source);
        if component.colors[sink].is_none() {
            return Err(TcsError::Unsupported(
                "distinct terminals are in disconnected components",
            ));
        }
        let size = component
            .colors
            .iter()
            .filter(|color| color.is_some())
            .count()
            - 1;
        self.require_square_matrix(size, limits)?;
        require_graph_work(
            limits,
            &[
                Some(component_work),
                self.order.checked_mul(4),
                self.edges.len().checked_mul(6),
                size.checked_pow(2).and_then(|n| n.checked_mul(3)),
                size.checked_pow(3),
            ],
        )?;
        let potentials = self.grounded_potentials(source, sink, &component.colors, size)?;
        let resistance = potentials[source].clone();
        let edge_weight: BigRational = self
            .edges
            .iter()
            .filter(|(u, _, _)| component.colors[*u].is_some())
            .map(|(_, _, weight)| weight)
            .sum();
        Ok((
            ResistanceCertificate {
                resistance,
                potentials,
            },
            &edge_weight + &edge_weight,
        ))
    }

    fn grounded_potentials(
        &self,
        source: usize,
        sink: usize,
        colors: &[Option<bool>],
        size: usize,
    ) -> Result<Vec<BigRational>, TcsError> {
        let active = |vertex: usize| vertex != sink && colors[vertex].is_some();
        let mut indices = 0..size;
        let local: Vec<_> = (0..self.order)
            .map(|vertex| if active(vertex) { indices.next() } else { None })
            .collect();
        let matrix = rational_matrix(self.laplacian_minor(size, |v| local[v]))?;
        let rhs = DenseMatrix::from_fn(size, 1, |row, _| {
            BigRational::from_integer((Some(row) == local[source]).into())
        })
        .map_err(|_| EXACT_MATRIX_FAILURE)?;
        let solution = dense_modular::solve_rational(&matrix, &rhs)?.ok_or(EXACT_MATRIX_FAILURE)?;
        Ok(local
            .into_iter()
            .map(|index| index.map_or_else(BigRational::zero, |row| solution[(row, 0)].clone()))
            .collect())
    }

    fn check_terminals(&self, source: usize, sink: usize) -> Result<(), TcsError> {
        if source >= self.order || sink >= self.order {
            return Err(TcsError::InvalidInput("terminal vertex out of range"));
        }
        Ok(())
    }

    fn require_conductances(&self) -> Result<(), TcsError> {
        if self.edges.iter().any(|(_, _, w)| w.is_negative()) {
            return Err(TcsError::Unsupported(
                "electrical graph requires nonnegative conductances",
            ));
        }
        Ok(())
    }

    /// Nonbacktracking matrix `B[arc, next]` on two arcs per edge.
    /// Arc `2e` follows edge `e` as supplied, and arc `2e + 1` is its reverse.
    /// For loops these are distinct arcs; for parallel edges only the reverse
    /// arc of the same edge is forbidden.
    ///
    /// # Errors
    /// Returns an error for non-unit weights or if the matrix exceeds the limits.
    pub fn hashimoto_matrix(&self, limits: TcsLimits) -> Result<Vec<Vec<u8>>, TcsError> {
        let size = checked_size(self.edges.len().checked_mul(2))?;
        limits.require_states(size)?;
        limits.require_matrix(size, size)?;
        require_graph_work(limits, &[size.checked_pow(2), Some(size)])?;
        self.require_unit_weights()?;
        let arcs: Vec<_> = self
            .edges
            .iter()
            .flat_map(|&(u, v, _)| [(u, v), (v, u)])
            .collect();
        Ok(arcs
            .iter()
            .enumerate()
            .map(|(i, &(_, head))| {
                arcs.iter()
                    .enumerate()
                    .map(|(j, &(tail, _))| u8::from(head == tail && j != (i ^ 1)))
                    .collect()
            })
            .collect())
    }

    /// Reciprocal Ihara zeta polynomial `det(I − uB)` for a unit-weight graph.
    /// Uses the Ihara–Bass identity on the vertex matrix. If `m < n`, the
    /// factor `(1 − u²)^(n−m)` is divided out exactly, including for forests
    /// and graphs with isolated vertices.
    ///
    /// # Errors
    /// Returns an error for non-unit weights, exceeded limits, or failure of exact elimination.
    pub fn ihara_zeta_inverse(&self, limits: TcsLimits) -> Result<UniPolynomial, TcsError> {
        let n = self.order;
        let m = self.edges.len();
        if m == 0 {
            return Ok(UniPolynomial::one());
        }
        let determinant_degree = checked_size(n.checked_mul(2))?;
        let correction_power = m.abs_diff(n);
        let correction_terms = polynomial_length(correction_power)?;
        let output_terms = polynomial_length(m)?;
        let intermediate_terms = polynomial_length(determinant_degree)?;
        limits.require_states(intermediate_terms.max(correction_terms).max(output_terms))?;
        self.require_square_matrix(n, limits)?;
        require_graph_work(
            limits,
            &[
                n.checked_pow(3)
                    .and_then(|d| d.checked_mul(intermediate_terms.checked_pow(2)?)),
                correction_terms.checked_pow(2),
                correction_terms.checked_mul(intermediate_terms),
                Some(output_terms),
            ],
        )?;
        self.require_unit_weights()?;
        let determinant = self.bass_determinant(determinant_degree)?;
        match m.cmp(&n) {
            std::cmp::Ordering::Equal => Ok(determinant),
            std::cmp::Ordering::Greater => {
                Ok(determinant * bass_factor(correction_power, correction_terms))
            }
            std::cmp::Ordering::Less => determinant
                .exact_quotient(&bass_factor(correction_power, correction_terms))
                .ok_or(TcsError::Unsupported(
                    "Ihara–Bass factor did not divide exactly",
                )),
        }
    }

    fn bass_determinant(&self, maximum_degree: usize) -> Result<UniPolynomial, TcsError> {
        let variable = Symbol::new("u");
        let degrees = self.build_degrees();
        let rows = self
            .build_adjacency()
            .into_iter()
            .enumerate()
            .map(|(i, row)| {
                row.into_iter()
                    .enumerate()
                    .map(|(j, entry)| {
                        let coefficients = if i == j {
                            [BigRational::one(), -entry, &degrees[i] - BigRational::one()]
                        } else {
                            [BigRational::zero(), -entry, BigRational::zero()]
                        };
                        let polynomial =
                            UniPolynomial::from_coefficients(coefficients).to_polynomial(&variable);
                        RationalFunction::from_polynomial(polynomial)
                    })
                    .collect()
            })
            .collect();
        let determinant = RationalFunctionMatrix::from_rows(rows)
            .and_then(|matrix| matrix.determinant())
            .map_err(|error| match error {
                symrs_algebra::RationalFunctionMatrixError::Cancelled(e) => e.into(),
                _ => EXACT_MATRIX_FAILURE,
            })?;
        let polynomial = determinant
            .to_polynomial()
            .map_err(|_| EXACT_MATRIX_FAILURE)?;
        UniPolynomial::from_polynomial(&polynomial, &variable, maximum_degree)
            .map_err(|_| EXACT_MATRIX_FAILURE)
    }

    fn build_adjacency(&self) -> Vec<Vec<BigRational>> {
        let mut matrix = zero_square(self.order);
        for (u, v, w) in &self.edges {
            matrix[*u][*v] += w;
            matrix[*v][*u] += w;
        }
        matrix
    }

    fn build_degrees(&self) -> Vec<BigRational> {
        let mut degrees = vec![BigRational::zero(); self.order];
        for (u, v, w) in &self.edges {
            degrees[*u] += w;
            degrees[*v] += w;
        }
        degrees
    }

    fn laplacian_minor(
        &self,
        size: usize,
        local: impl Fn(usize) -> Option<usize>,
    ) -> Vec<Vec<BigRational>> {
        let mut matrix = zero_square(size);
        for (u, v, w) in &self.edges {
            if u == v {
                continue;
            }
            let (i, j) = (local(*u), local(*v));
            if let Some(i) = i {
                matrix[i][i] += w;
            }
            if let Some(j) = j {
                matrix[j][j] += w;
            }
            if let (Some(i), Some(j)) = (i, j) {
                matrix[i][j] -= w;
                matrix[j][i] -= w;
            }
        }
        matrix
    }

    fn require_square_matrix(&self, size: usize, limits: TcsLimits) -> Result<(), TcsError> {
        limits.require_states(self.order)?;
        limits.require_matrix(size, size)
    }

    fn require_unit_weights(&self) -> Result<(), TcsError> {
        if self.edges.iter().any(|(_, _, w)| !w.is_one()) {
            return Err(TcsError::Unsupported(
                "spectral invariant requires unit edge weights",
            ));
        }
        Ok(())
    }

    fn component_work(&self, limits: TcsLimits) -> Result<usize, TcsError> {
        let arcs = checked_size(self.edges.len().checked_mul(2))?;
        limits.require_states(self.order.max(arcs))?;
        let work = checked_size(
            self.order
                .checked_mul(4)
                .and_then(|n| n.checked_add(arcs.checked_mul(3)?)),
        )?;
        limits.require_work(work)?;
        Ok(work)
    }

    fn color_positive_component(&self, start: usize) -> ColoredComponent {
        let mut neighbors = vec![Vec::new(); self.order];
        for (u, v, w) in &self.edges {
            if !w.is_zero() {
                neighbors[*u].push(*v);
                neighbors[*v].push(*u);
            }
        }
        let mut colors = vec![None; self.order];
        colors[start] = Some(false);
        let mut stack = vec![(start, false)];
        let mut bipartite = true;
        while let Some((u, color)) = stack.pop() {
            for &v in &neighbors[u] {
                match colors[v] {
                    Some(neighbor) => bipartite &= color != neighbor,
                    None => {
                        colors[v] = Some(!color);
                        stack.push((v, !color));
                    }
                }
            }
        }
        ColoredComponent { colors, bipartite }
    }
}

struct ColoredComponent {
    colors: Vec<Option<bool>>,
    bipartite: bool,
}

const EXACT_MATRIX_FAILURE: TcsError =
    TcsError::Unsupported("exact graph matrix computation failed");

fn rational_determinant(matrix: Vec<Vec<BigRational>>) -> Result<BigRational, TcsError> {
    dense_modular::determinant_rational(&rational_matrix(matrix)?)?.ok_or(EXACT_MATRIX_FAILURE)
}

fn rational_matrix(matrix: Vec<Vec<BigRational>>) -> Result<DenseMatrix<BigRational>, TcsError> {
    let n = matrix.len();
    DenseMatrix::new(n, n, matrix.into_iter().flatten().collect()).map_err(|_| EXACT_MATRIX_FAILURE)
}

fn zero_square(size: usize) -> Vec<Vec<BigRational>> {
    vec![vec![BigRational::zero(); size]; size]
}

fn require_graph_work(limits: TcsLimits, terms: &[Option<usize>]) -> Result<(), TcsError> {
    let work = terms
        .iter()
        .try_fold(0usize, |total, &term| total.checked_add(term?));
    limits.require_work(checked_size(work)?)
}

fn checked_size(size: Option<usize>) -> Result<usize, TcsError> {
    size.ok_or(TcsError::LimitExceeded("graph size or work overflow"))
}

fn polynomial_length(half_degree: usize) -> Result<usize, TcsError> {
    checked_size(
        half_degree
            .checked_mul(2)
            .and_then(|degree| degree.checked_add(1)),
    )
}

fn bass_factor(power: usize, terms: usize) -> UniPolynomial {
    let mut coefficients = vec![BigRational::zero(); terms];
    let mut binomial = BigInt::one();
    for j in 0..=power {
        let signed = if j % 2 == 0 {
            binomial.clone()
        } else {
            -&binomial
        };
        coefficients[2 * j] = BigRational::from_integer(signed);
        if j != power {
            binomial *= BigInt::from(power - j);
            binomial /= BigInt::from(j + 1);
        }
    }
    UniPolynomial::from_coefficients(coefficients)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighted_matrices_distinguish_loop_degree_from_laplacian() {
        let graph = WeightedGraph::new(
            3,
            vec![
                (0, 1, rational(1, 2)),
                (1, 0, rational(3, 2)),
                (1, 2, rational(3, 4)),
                (0, 2, integer(4)),
                (1, 1, rational(2, 3)),
            ],
        )
        .unwrap();
        let limits = TcsLimits::default();
        assert_eq!(
            graph.adjacency(limits).unwrap(),
            vec![
                integers([0, 2, 4]),
                vec![integer(2), rational(4, 3), rational(3, 4)],
                vec![integer(4), rational(3, 4), integer(0)],
            ]
        );
        assert_eq!(
            graph.degrees(limits).unwrap(),
            vec![integer(6), rational(49, 12), rational(19, 4)]
        );
        assert_eq!(
            graph.degree_matrix(limits).unwrap(),
            vec![
                integers([6, 0, 0]),
                vec![integer(0), rational(49, 12), integer(0)],
                vec![integer(0), integer(0), rational(19, 4)],
            ]
        );
        assert_eq!(
            graph.laplacian(limits).unwrap(),
            vec![
                integers([6, -2, -4]),
                vec![integer(-2), rational(11, 4), rational(-3, 4)],
                vec![integer(-4), rational(-3, 4), rational(19, 4)],
            ]
        );
        // Select any two different sides of the triangle; the parallel side has total weight 2.
        assert_eq!(graph.spanning_tree_weight(limits).unwrap(), rational(25, 2));
    }

    #[test]
    fn matrix_tree_propagates_timeout() {
        let graph = unit_graph(3, &[(0, 1), (1, 2), (2, 0)]);
        let answer = symrs_core::with_timeout(std::time::Duration::ZERO, || {
            graph.spanning_tree_weight(TcsLimits::default())
        });
        assert_eq!(
            answer,
            Err(TcsError::Cancelled(symrs_core::Cancelled::timeout()))
        );
    }

    #[test]
    fn matrix_tree_handles_signed_pivot_and_degenerate_graphs() {
        let limits = TcsLimits::default();
        let signed = WeightedGraph::new(
            3,
            vec![(0, 1, integer(1)), (0, 2, integer(-1)), (1, 2, integer(1))],
        )
        .unwrap();
        assert_eq!(signed.spanning_tree_weight(limits).unwrap(), integer(-1));
        assert!(matches!(
            signed.effective_resistance(0, 1, limits),
            Err(TcsError::Unsupported(_))
        ));
        assert_eq!(
            unit_graph(3, &[(0, 1)])
                .spanning_tree_weight(limits)
                .unwrap(),
            integer(0)
        );
        assert_eq!(
            unit_graph(1, &[(0, 0)])
                .spanning_tree_weight(limits)
                .unwrap(),
            integer(1)
        );
        assert_eq!(
            unit_graph(0, &[]).spanning_tree_weight(limits).unwrap(),
            integer(0)
        );
    }

    #[test]
    fn conductance_preserves_component_volume_and_rejects_bad_witnesses() {
        let graph = WeightedGraph::new(
            5,
            vec![
                (0, 1, rational(1, 2)),
                (0, 1, rational(3, 2)),
                (1, 2, rational(1, 3)),
                (1, 1, rational(7, 3)),
                (3, 4, integer(50)),
                (2, 3, integer(0)),
            ],
        )
        .unwrap();
        let limits = TcsLimits::default();
        let certificate = graph.resistance_certificate(0, 2, limits).unwrap();
        // Resistance is 1/2 + 3 in series; the loop adds to volume, not resistance.
        assert_eq!(certificate.resistance, rational(7, 2));
        assert_eq!(
            certificate.potentials,
            vec![
                rational(7, 2),
                integer(3),
                integer(0),
                integer(0),
                integer(0)
            ]
        );
        assert_eq!(
            graph.effective_resistance(2, 0, limits).unwrap(),
            rational(7, 2)
        );
        assert_eq!(graph.commute_time(0, 2, limits).unwrap(), rational(98, 3));
        assert!(
            graph
                .verify_resistance_certificate(0, 2, &certificate, limits)
                .unwrap()
        );
        assert!(matches!(
            graph.commute_time(0, 3, limits),
            Err(TcsError::Unsupported(_))
        ));
        assert_eq!(graph.commute_time(3, 3, limits).unwrap(), integer(0));

        let mut shifted = certificate.clone();
        for potential in &mut shifted.potentials {
            *potential += integer(11);
        }
        assert!(
            graph
                .verify_resistance_certificate(0, 2, &shifted, limits)
                .unwrap()
        );
        shifted.potentials[1] += integer(1);
        assert!(
            !graph
                .verify_resistance_certificate(0, 2, &shifted, limits)
                .unwrap()
        );
        let bad_value = ResistanceCertificate {
            resistance: integer(2),
            ..certificate
        };
        assert!(
            !graph
                .verify_resistance_certificate(0, 2, &bad_value, limits)
                .unwrap()
        );
        let corrupt = ResistanceCertificate {
            resistance: BigRational::new_raw(0.into(), 0.into()),
            ..bad_value
        };
        assert!(
            !graph
                .verify_resistance_certificate(0, 2, &corrupt, limits)
                .unwrap()
        );
    }

    #[test]
    fn hashimoto_arcs_and_bass_polynomial_handle_loops_and_parallel_edges() {
        let graph = unit_graph(2, &[(0, 0), (0, 1), (1, 0)]);
        let limits = TcsLimits::default();
        assert_eq!(
            graph.hashimoto_matrix(limits).unwrap(),
            vec![
                vec![1, 0, 1, 0, 0, 1],
                vec![0, 1, 1, 0, 0, 1],
                vec![0, 0, 0, 0, 1, 0],
                vec![1, 1, 0, 0, 0, 1],
                vec![1, 1, 1, 0, 0, 0],
                vec![0, 0, 0, 1, 0, 0],
            ]
        );
        // Expansion of det(I − uB) from this explicit six-arc matrix.
        assert_eq!(
            graph.ihara_zeta_inverse(limits).unwrap().coefficients(),
            integers([1, -2, -1, 0, 3, 2, -3])
        );
    }

    #[test]
    fn bass_removes_negative_exponent_without_changing_cyclic_components() {
        let limits = TcsLimits::default();
        let triangle_with_isolate = unit_graph(4, &[(0, 1), (1, 2), (2, 0)]);
        // The arc matrix has two directed 3-cycles; the isolate adds no arcs.
        assert_eq!(
            triangle_with_isolate
                .ihara_zeta_inverse(limits)
                .unwrap()
                .coefficients(),
            integers([1, 0, 0, -2, 0, 0, 1])
        );
        let forest = unit_graph(4, &[(0, 1), (1, 2)]);
        assert_eq!(
            forest.ihara_zeta_inverse(limits).unwrap().coefficients(),
            integers([1])
        );
        assert_eq!(
            unit_graph(0, &[])
                .ihara_zeta_inverse(limits)
                .unwrap()
                .coefficients(),
            integers([1])
        );
    }

    #[test]
    fn ramanujan_accepts_exact_bound_and_rejects_strict_failure() {
        let limits = TcsLimits::default();
        // Looping every vertex of C_n □ K₂ gives 5-regular adjacency eigenvalues
        // 2 + 2 cos(2πk/n) ± 1. The largest nontrivial one equals 4 at n = 6
        // and exceeds 4 at n = 7; all eigenvalues for n = 6 are at least −1.
        assert!(looped_prism(6).is_ramanujan(limits).unwrap());
        assert!(!looped_prism(7).is_ramanujan(limits).unwrap());
        let bipartite = unit_graph(
            6,
            &(0..3)
                .flat_map(|u| (3..6).map(move |v| (u, v)))
                .collect::<Vec<_>>(),
        );
        assert!(bipartite.is_ramanujan(limits).unwrap()); // K₃,₃: ±3 are both trivial.
        assert!(
            unit_graph(4, &[(0, 1), (1, 2), (2, 3), (3, 0)])
                .is_ramanujan(limits)
                .unwrap()
        );
        assert!(unit_graph(2, &[(0, 1)]).is_ramanujan(limits).unwrap());
        assert!(matches!(
            unit_graph(4, &[(0, 1), (2, 3)]).is_ramanujan(limits),
            Err(TcsError::Unsupported(_))
        ));
    }

    #[test]
    fn ramanujan_polynomial_witness_is_checked_by_independent_determinants() {
        use symrs_algebra::UniPolynomial;

        let limits = TcsLimits::default();
        let k4 = unit_graph(4, &[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]);
        let certificate = k4.ramanujan_certificate(limits).unwrap();
        // K₄ has spectrum 3, −1, −1, −1, so the deflated polynomial is (x+7)³.
        assert_eq!(
            certificate.nontrivial_characteristic.coefficients(),
            integers([343, 147, 21, 1])
        );
        assert!(certificate.is_ramanujan);
        assert!(
            k4.verify_ramanujan_certificate(&certificate, limits)
                .unwrap()
        );
        let wrong_spectrum = RamanujanCertificate {
            nontrivial_characteristic: UniPolynomial::from_coefficients(integers([
                344, 147, 21, 1,
            ])),
            is_ramanujan: true,
        };
        assert!(
            !k4.verify_ramanujan_certificate(&wrong_spectrum, limits)
                .unwrap()
        );
        let wrong_decision = RamanujanCertificate {
            is_ramanujan: false,
            ..certificate
        };
        assert!(
            !k4.verify_ramanujan_certificate(&wrong_decision, limits)
                .unwrap()
        );

        let endpoint = looped_prism(6).ramanujan_certificate(limits).unwrap();
        assert_eq!(
            endpoint.nontrivial_characteristic.coefficient(0),
            integer(0)
        );
        assert!(endpoint.is_ramanujan);

        let counterexample = looped_prism(7);
        let certificate = counterexample.ramanujan_certificate(limits).unwrap();
        assert!(!certificate.is_ramanujan);
        assert!(
            counterexample
                .verify_ramanujan_certificate(&certificate, limits)
                .unwrap()
        );
    }

    #[test]
    fn public_boundaries_reject_invalid_domains_and_oversized_work() {
        let limits = TcsLimits::default();
        assert!(matches!(
            WeightedGraph::new(2, vec![(0, 2, integer(1))]),
            Err(TcsError::InvalidInput(_))
        ));
        assert!(matches!(
            WeightedGraph::new(1, vec![(0, 0, BigRational::new_raw(1.into(), 0.into()))]),
            Err(TcsError::InvalidInput(_))
        ));
        let weighted = WeightedGraph::new(
            2,
            vec![(0, 1, BigRational::new_raw((-2).into(), (-4).into()))],
        )
        .unwrap();
        assert_eq!(weighted.edges()[0].2, rational(1, 2));
        assert!(matches!(
            weighted.hashimoto_matrix(limits),
            Err(TcsError::Unsupported(_))
        ));
        assert!(matches!(
            weighted.ihara_zeta_inverse(limits),
            Err(TcsError::Unsupported(_))
        ));
        assert!(matches!(
            weighted.is_ramanujan(limits),
            Err(TcsError::Unsupported(_))
        ));
        let permissive = TcsLimits {
            max_states: usize::MAX,
            max_matrix_entries: usize::MAX,
            max_work: usize::MAX,
        };
        let huge = unit_graph(usize::MAX, &[(0, 0)]);
        assert!(matches!(
            huge.adjacency(permissive),
            Err(TcsError::LimitExceeded(_))
        ));
        assert!(matches!(
            huge.ihara_zeta_inverse(permissive),
            Err(TcsError::LimitExceeded(_))
        ));
        let zero_work = TcsLimits {
            max_work: 0,
            ..limits
        };
        assert!(matches!(
            weighted.laplacian(zero_work),
            Err(TcsError::LimitExceeded(_))
        ));
        assert!(matches!(
            looped_prism(6).is_ramanujan(zero_work),
            Err(TcsError::LimitExceeded(_))
        ));
    }

    fn looped_prism(ring_size: usize) -> WeightedGraph {
        let mut edges = Vec::new();
        for u in 0..ring_size {
            let v = (u + 1) % ring_size;
            edges.extend([
                (u, v),
                (u + ring_size, v + ring_size),
                (u, u + ring_size),
                (u, u),
                (u + ring_size, u + ring_size),
            ]);
        }
        unit_graph(ring_size * 2, &edges)
    }

    fn unit_graph(order: usize, edges: &[(usize, usize)]) -> WeightedGraph {
        WeightedGraph::new(
            order,
            edges.iter().map(|&(u, v)| (u, v, integer(1))).collect(),
        )
        .unwrap()
    }

    fn integers<const N: usize>(values: [i64; N]) -> Vec<BigRational> {
        values.into_iter().map(integer).collect()
    }

    fn integer(value: i64) -> BigRational {
        BigRational::from_integer(value.into())
    }

    fn rational(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }
}
