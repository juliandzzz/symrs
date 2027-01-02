//! Exact half-edge Feynman graphs, integral momentum routing, and graph polynomials.
//!
//! Internal edges are undirected pairs of half-edges; their stored orientation
//! only sets the sign of the edge momentum. External half-edges carry fixed
//! labels and incoming momenta. Mass labels denote squared masses throughout.

mod canonical;
mod constructors;
mod dot;
mod integral;
pub mod renormalization;
mod routing;
mod symanzik;
mod topology;

pub use canonical::CanonicalGraph;
pub use integral::GraphIbpError;
pub use routing::{MomentumRouting, RoutedEdge};
pub use symanzik::SymanzikPolynomials;
pub use topology::{EdgeId, ExternalLeg, FeynmanGraph, InternalEdge, VertexId};

use num_bigint::BigUint;
use symrs_algebra::{PolynomialError, RationalFunctionError};
use symrs_core::{Expr, Symbol};
use thiserror::Error;

/// Invalid graph input or a failed conversion into an exact algebraic representation.
#[derive(Debug, Error)]
pub enum GraphError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("vertex {0} does not exist in this graph")]
    UnknownVertex(usize),
    #[error("internal edge {0} does not exist in this graph")]
    UnknownEdge(usize),
    #[error("the external momentum label {0:?} is already in use")]
    DuplicateExternalMomentum(String),
    #[error("momentum routing requires a nonempty connected graph")]
    DisconnectedRouting,
    #[error("cannot convert the mass squared on edge {edge} to a rational function: {source}")]
    PropagatorMass {
        edge: usize,
        source: RationalFunctionError,
    },
    #[error("kinematic expression uses reserved Schwinger parameter {}", .0.name())]
    ParameterCollision(Symbol),
    #[error("cannot form the rational Symanzik expression: {0}")]
    RationalSymanzik(#[from] RationalFunctionError),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error("invalid DOT syntax at line {line}, column {column}: {message}")]
    DotSyntax {
        line: usize,
        column: usize,
        message: String,
    },
    #[error("invalid DOT graph at line {line}, column {column}: {message}")]
    DotGraph {
        line: usize,
        column: usize,
        message: String,
    },
}

impl FeynmanGraph {
    /// Canonicalizes each connected component by ordered color refinement and
    /// individualization of unresolved vertices. Search depth is at most the
    /// vertex count; worst-case time is exponential, with no inexact cutoff.
    pub fn canonical(&self) -> CanonicalGraph {
        self.canonical_key()
    }

    /// Returns the vertex- and edge-ID-independent certificate.
    pub fn canonical_key(&self) -> CanonicalGraph {
        self.canonical_with_order().0
    }

    pub(crate) fn canonical_with_order(&self) -> (CanonicalGraph, BigUint) {
        canonical::canonicalize(self.topology())
    }

    pub fn is_isomorphic(&self, other: &Self) -> bool {
        self.vertex_count() == other.vertex_count()
            && self.internal_edge_count() == other.internal_edge_count()
            && self.external_leg_count() == other.external_leg_count()
            && self.canonical() == other.canonical()
    }

    /// Order of the half-edge automorphism group fixing each external leg.
    ///
    /// # Panics
    ///
    /// Panics if the exact order does not fit in `u64`. Use
    /// [`Self::automorphism_count`] for arbitrary symmetric multigraphs.
    pub fn symmetry_factor(&self) -> u64 {
        u64::try_from(self.automorphism_count()).expect("graph automorphism count exceeds u64")
    }

    /// Exact automorphism group order without a machine integer limit.
    pub fn automorphism_count(&self) -> BigUint {
        self.canonical_with_order().1
    }

    /// Routes a nonempty connected graph. A deterministic spanning tree is
    /// grown from the first vertex, visiting incident edges in reverse insertion
    /// order. Chords define loop momenta in increasing edge-ID order.
    pub fn route_momenta(&self) -> Result<MomentumRouting, GraphError> {
        MomentumRouting::from_topology(self.topology())
    }

    /// Checks the signed balance of each independent momentum at every vertex.
    pub fn conserves_momentum(&self, routing: &MomentumRouting) -> bool {
        routing.conserves_momentum(self.topology())
    }

    /// Computes `U = sum_T product_(e not in T) x_e` over spanning trees and
    /// `F = U sum_e m_e^2 x_e - sum_(T_2) P(T_2)^2 product_(e not in T_2) x_e`
    /// over spanning two-forests (Bogner–Weinzierl, 2010). The minus sign is
    /// for the Minkowski `(+,-,-,-)` metric and IBP denominators `q^2 - m^2`.
    ///
    /// All external momenta are incoming and sum to zero. `cut_invariant`
    /// supplies the square of the sum of incoming momenta on one side of a
    /// cut whenever both sides have at least two legs. It receives the smaller
    /// side (ties by lowest momentum label), sorted by label. The empty and
    /// single-leg cases use zero and the declared external square, respectively.
    /// Masses and invariants must be polynomials in symbols other than the
    /// reserved Schwinger parameter names `x1` through `xE`.
    pub fn symanzik(
        &self,
        cut_invariant: impl Fn(&[&ExternalLeg]) -> Expr,
    ) -> Result<SymanzikPolynomials, GraphError> {
        SymanzikPolynomials::from_topology(self.topology(), cut_invariant)
    }
}
