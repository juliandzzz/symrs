//! Exact sparse Levin–Wen operators on the vertex-admissible string-net basis.

use std::collections::{BTreeMap, btree_map::Entry};
use std::sync::OnceLock;

use num_traits::ToPrimitive;
use symrs_core::Expr;

use crate::topological_order::error::{Result, TopologicalOrderError, TopologicalOrderLimits};
use crate::topological_order::fusion::{FusionCategory, expr_conj, expr_is_zero, expr_simplify};

use super::basis::{admissible_states, vertex_allows};
use super::graph::{TrivalentGraph, invalid_graph};
use super::plaquette::Plaquette;

/// The Levin–Wen lattice Hamiltonian for a unitary multiplicity-free fusion category.
#[derive(Debug)]
pub struct StringNetModel {
    category: FusionCategory,
    graph: TrivalentGraph,
    states: Vec<Vec<usize>>,
    dimensions: Vec<Expr>,
    plaquettes: Vec<PlaquetteOperators>,
}

impl StringNetModel {
    /// Certifies the associator and enumerates all admissible edge labelings.
    pub fn new(
        category: &FusionCategory,
        graph: TrivalentGraph,
        limits: TopologicalOrderLimits,
    ) -> Result<Self> {
        Self::with_boundary(category, graph, &[], limits)
    }

    /// Fixes zero or more dangling legs by `(edge_index, label_index)` before enumerating.
    pub fn with_boundary(
        category: &FusionCategory,
        graph: TrivalentGraph,
        boundary: &[(usize, usize)],
        limits: TopologicalOrderLimits,
    ) -> Result<Self> {
        if category.ring().rank() > limits.max_rank {
            return Err(TopologicalOrderError::LimitExceeded {
                resource: "max_rank",
                limit: limits.max_rank,
            });
        }
        if !category.verify_pentagon()?.is_valid() || !category.verify_unitarity()?.is_valid() {
            return Err(TopologicalOrderError::InvalidFSymbol {
                detail: "the string-net model requires a coherent unitary associator".into(),
            });
        }
        let states = admissible_states(category.ring(), &graph, boundary, limits.max_hilbert_dim)?;
        let dimensions = category.ring().quantum_dimensions()?;
        for (a, dim) in dimensions.iter().enumerate() {
            let phase = dim * category.f_symbol(a, category.ring().dual(a), a, a, 0, 0);
            if !expr_is_zero(&(&phase * expr_conj(&phase) - Expr::integer(1))) {
                return Err(TopologicalOrderError::InvalidFSymbol {
                    detail: format!("object {a} fails the unitary spherical snake normalization"),
                });
            }
        }
        let plaquettes = (0..graph.plaquettes().len())
            .map(|_| PlaquetteOperators::default())
            .collect();
        Ok(Self {
            category: category.clone(),
            graph,
            states,
            dimensions,
            plaquettes,
        })
    }

    pub const fn graph(&self) -> &TrivalentGraph {
        &self.graph
    }

    pub const fn category(&self) -> &FusionCategory {
        &self.category
    }

    /// Labelings in lexicographic edge order after fixed boundary labels are imposed.
    pub fn admissible_states(&self) -> &[Vec<usize>] {
        &self.states
    }

    /// Vertex projector restricted to the admissible basis (hence the identity).
    pub fn vertex_projector(&self, vertex: usize) -> Result<ExactOperator> {
        self.check_vertex(vertex)?;
        Ok(ExactOperator::identity(self.states.len()))
    }

    /// Vertex projector on a supplied list of edge labelings, which need not be admissible.
    pub fn vertex_projector_on(
        &self,
        vertex: usize,
        states: &[Vec<usize>],
    ) -> Result<ExactOperator> {
        self.check_vertex(vertex)?;
        let ring = self.category.ring();
        let mut matrix = ExactOperator::zero(states.len());
        for (i, state) in states.iter().enumerate() {
            if state.len() != self.graph.edge_count() {
                return Err(invalid_graph(format!(
                    "labeling {i} has the wrong number of edges"
                )));
            }
            if let Some(&index) = state.iter().find(|&&label| label >= ring.rank()) {
                return Err(TopologicalOrderError::InvalidObjectIndex {
                    index,
                    rank: ring.rank(),
                });
            }
            if vertex_allows(ring, self.graph.vertices()[vertex], state) {
                matrix.columns[i].insert(i, Expr::integer(1));
            }
        }
        Ok(matrix)
    }

    /// Inserts the simple loop `s` around the given face and recouples it into the lattice.
    pub fn plaquette_operator_s(&self, plaquette: usize, s: usize) -> Result<ExactOperator> {
        let rank = self.category.ring().rank();
        if s >= rank {
            return Err(TopologicalOrderError::InvalidObjectIndex { index: s, rank });
        }
        Ok(self.loop_operators(plaquette)?[s].clone())
    }

    /// Computes `Σ_s d_s B_p^s / Σ_s d_s²` on the admissible basis.
    pub fn plaquette_projector(&self, plaquette: usize) -> Result<ExactOperator> {
        Ok(self.projector(plaquette)?.clone())
    }

    /// Checks the fusion-ring representation at a face, without numerical tolerances.
    pub fn verify_plaquette_fusion_algebra(&self, plaquette: usize) -> Result<bool> {
        let loops = self.loop_operators(plaquette)?;
        let ring = self.category.ring();
        for (r, a) in loops.iter().enumerate() {
            for (s, b) in loops.iter().enumerate() {
                let mut expected = ExactOperator::zero(self.states.len());
                for (t, multiplicity) in ring.fuse(r, s) {
                    expected.add_scaled(&loops[t], &Expr::integer(multiplicity));
                }
                if !a.multiply(b)?.equals(&expected) {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// Checks idempotence and self-adjointness, exactly.
    pub fn verify_projector(&self, plaquette: usize) -> Result<bool> {
        let projector = self.projector(plaquette)?;
        Ok(projector.multiply(projector)?.equals(projector)
            && projector.adjoint().equals(projector))
    }

    /// Checks that two face projectors commute.
    pub fn verify_commutation(&self, p1: usize, p2: usize) -> Result<bool> {
        let (a, b) = (self.projector(p1)?, self.projector(p2)?);
        Ok(a.multiply(b)?.equals(&b.multiply(a)?))
    }

    /// Checks commutation with a vertex projector on the admissible basis.
    pub fn verify_vertex_plaquette_commutation(
        &self,
        vertex: usize,
        plaquette: usize,
    ) -> Result<bool> {
        let (a, b) = (self.vertex_projector(vertex)?, self.projector(plaquette)?);
        Ok(a.multiply(b)?.equals(&b.multiply(&a)?))
    }

    /// Multiplies the face projectors in graph order, on the vertex-admissible sector.
    pub fn ground_state_projector(&self) -> Result<ExactOperator> {
        let mut ground = ExactOperator::identity(self.states.len());
        for face in 0..self.plaquettes.len() {
            ground = ground.multiply(self.projector(face)?)?;
        }
        Ok(ground)
    }

    /// Converts the exact ground-space projector trace to a nonnegative integer.
    pub fn ground_state_degeneracy(&self) -> Result<usize> {
        let trace = self.ground_state_projector()?.trace();
        if let Some(trace) = trace.as_rational()
            && trace.is_integer()
            && let Some(n) = trace.to_integer().to_usize()
        {
            return Ok(n);
        }
        Err(TopologicalOrderError::AlgebraFailure {
            detail: format!(
                "ground-state trace is not a representable nonnegative integer: {trace}"
            ),
        })
    }

    /// The exact Hamiltonian `−|V| I − Σ_p B_p` on the admissible basis.
    pub fn hamiltonian(&self) -> Result<ExactOperator> {
        let mut h = ExactOperator::diagonal(
            self.states.len(),
            -Expr::integer(self.graph.vertices().len()),
        );
        for face in 0..self.plaquettes.len() {
            h.add_scaled(self.projector(face)?, &Expr::integer(-1));
        }
        Ok(h)
    }

    fn check_vertex(&self, vertex: usize) -> Result<()> {
        if vertex >= self.graph.vertices().len() {
            return Err(invalid_graph(format!("no vertex with index {vertex}")));
        }
        Ok(())
    }

    fn cached_plaquette(&self, face: usize) -> Result<&PlaquetteOperators> {
        self.plaquettes
            .get(face)
            .ok_or_else(|| invalid_graph(format!("no plaquette with index {face}")))
    }

    fn loop_operators(&self, face: usize) -> Result<&[ExactOperator]> {
        let cache = self.cached_plaquette(face)?;
        Ok(cache.loops.get_or_init(|| self.compute_loops(face)))
    }

    fn projector(&self, face: usize) -> Result<&ExactOperator> {
        let cache = self.cached_plaquette(face)?;
        let loops = cache.loops.get_or_init(|| self.compute_loops(face));
        Ok(cache.projector.get_or_init(|| {
            let dimension_squared = self
                .dimensions
                .iter()
                .fold(Expr::integer(0), |sum, d| sum + d * d);
            let weight = Expr::pow(expr_simplify(&dimension_squared), -1)
                .expect("the sum of squared positive quantum dimensions is positive")
                .without_conditions();
            let mut projector = ExactOperator::zero(self.states.len());
            for (operator, d) in loops.iter().zip(&self.dimensions) {
                projector.add_scaled(operator, &expr_simplify(&(d * &weight)));
            }
            projector
        }))
    }

    fn compute_loops(&self, face: usize) -> Vec<ExactOperator> {
        let face = Plaquette::new(&self.graph, &self.graph.plaquettes()[face]);
        let mut blocks = BTreeMap::<Vec<usize>, Vec<usize>>::new();
        for (i, state) in self.states.iter().enumerate() {
            let complement = state
                .iter()
                .enumerate()
                .filter_map(|(edge, &label)| {
                    face.boundary_edges()
                        .binary_search(&edge)
                        .is_err()
                        .then_some(label)
                })
                .collect();
            blocks.entry(complement).or_default().push(i);
        }
        let dim = self.states.len();
        (0..self.category.ring().rank())
            .map(|label| {
                if label == self.category.ring().vacuum() {
                    return ExactOperator::identity(dim);
                }
                let mut operator = ExactOperator::zero(dim);
                for block in blocks.values() {
                    for &column in block {
                        for &row in block {
                            let coefficient = face.matrix_element(
                                &self.category,
                                &self.dimensions,
                                &self.states[column],
                                &self.states[row],
                                label,
                            );
                            add_coefficient(&mut operator.columns[column], row, coefficient);
                        }
                    }
                }
                operator
            })
            .collect()
    }
}

#[derive(Debug, Default)]
struct PlaquetteOperators {
    loops: OnceLock<Vec<ExactOperator>>,
    projector: OnceLock<ExactOperator>,
}

/// A square exact symbolic operator, in column order with only nonzero entries stored.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExactOperator {
    columns: Vec<BTreeMap<usize, Expr>>,
}

impl ExactOperator {
    pub fn identity(dimension: usize) -> Self {
        Self::diagonal(dimension, Expr::integer(1))
    }

    pub fn zero(dimension: usize) -> Self {
        Self {
            columns: vec![BTreeMap::new(); dimension],
        }
    }

    pub const fn dimension(&self) -> usize {
        self.columns.len()
    }

    /// Entry in the given row and column; returns `None` for out-of-range indices.
    pub fn entry(&self, row: usize, column: usize) -> Option<Expr> {
        (row < self.dimension() && column < self.dimension()).then(|| {
            self.columns[column]
                .get(&row)
                .cloned()
                .unwrap_or_else(|| Expr::integer(0))
        })
    }

    /// Nonzero entries as `(row, column, value)`.
    pub fn entries(&self) -> impl Iterator<Item = (usize, usize, &Expr)> {
        self.columns
            .iter()
            .enumerate()
            .flat_map(|(column, rows)| rows.iter().map(move |(&row, value)| (row, column, value)))
    }

    pub fn trace(&self) -> Expr {
        let trace = self
            .columns
            .iter()
            .enumerate()
            .filter_map(|(i, column)| column.get(&i))
            .fold(Expr::integer(0), |sum, value| sum + value);
        expr_simplify(&trace)
    }

    /// Exact composition, with the right-hand operand acting first.
    pub fn multiply(&self, right: &Self) -> Result<Self> {
        if self.dimension() != right.dimension() {
            return Err(TopologicalOrderError::InvalidParameter {
                detail: "operator dimensions do not match".into(),
            });
        }
        if self.is_identity() {
            return Ok(right.clone());
        }
        if right.is_identity() {
            return Ok(self.clone());
        }
        let mut product = Self::zero(self.dimension());
        for (column, rows) in product.columns.iter_mut().zip(&right.columns) {
            // Reduce a complete sparse dot product once, not every partial sum.
            let mut terms = BTreeMap::<usize, Vec<Expr>>::new();
            for (&middle, b) in rows {
                for (&row, a) in &self.columns[middle] {
                    terms.entry(row).or_default().push(a * b);
                }
            }
            for (row, entries) in terms {
                add_coefficient(column, row, Expr::add(entries));
            }
        }
        Ok(product)
    }

    pub fn adjoint(&self) -> Self {
        let mut adjoint = Self::zero(self.dimension());
        for (row, column, value) in self.entries() {
            adjoint.columns[row].insert(column, expr_conj(value));
        }
        adjoint
    }

    /// Equality by exact symbolic zero testing rather than expression syntax.
    pub fn equals(&self, other: &Self) -> bool {
        self.dimension() == other.dimension()
            && self.entries().all(|(row, col, a)| {
                other.columns[col]
                    .get(&row)
                    .is_some_and(|b| a == b || expr_is_zero(&(a - b)))
            })
            && self
                .columns
                .iter()
                .zip(&other.columns)
                .all(|(a, b)| a.len() == b.len())
    }

    fn is_identity(&self) -> bool {
        let one = Expr::integer(1);
        self.columns
            .iter()
            .enumerate()
            .all(|(i, column)| column.len() == 1 && column.get(&i) == Some(&one))
    }

    fn diagonal(dimension: usize, value: Expr) -> Self {
        let mut operator = Self::zero(dimension);
        if !expr_is_zero(&value) {
            for (i, column) in operator.columns.iter_mut().enumerate() {
                column.insert(i, value.clone());
            }
        }
        operator
    }

    fn add_scaled(&mut self, other: &Self, factor: &Expr) {
        for (row, column, value) in other.entries() {
            add_coefficient(&mut self.columns[column], row, value * factor);
        }
    }
}

fn add_coefficient(column: &mut BTreeMap<usize, Expr>, row: usize, term: Expr) {
    match column.entry(row) {
        Entry::Occupied(mut entry) => {
            let sum = expr_simplify(&(entry.get() + term));
            if expr_is_zero(&sum) {
                entry.remove();
            } else {
                entry.insert(sum);
            }
        }
        Entry::Vacant(entry) => {
            let term = expr_simplify(&term);
            if !expr_is_zero(&term) {
                entry.insert(term);
            }
        }
    }
}
