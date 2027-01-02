//! Exact invariants of oriented links in planar diagrams or braid closure.

mod braid;
mod diagram;
mod khovanov;
mod polynomial;
mod skein;

pub use braid::BraidWord;
pub use diagram::{CrossingSign, LinkDiagram, PdCrossing};
pub use khovanov::KhovanovComplex;
pub use polynomial::LaurentPolynomial;

use crate::{Result, TopologyError};

/// Bounds the explicit search and matrix storage used by exact link invariants.
#[derive(Clone, Copy, Debug)]
pub struct KnotsLimits {
    max_crossings: usize,
    max_skein_nodes: usize,
    max_polynomial_terms: usize,
    max_khovanov_generators: usize,
    max_matrix_entries: usize,
    max_artin_letters: usize,
}

impl Default for KnotsLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl KnotsLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_crossings: usize::MAX,
            max_skein_nodes: usize::MAX,
            max_polynomial_terms: usize::MAX,
            max_khovanov_generators: usize::MAX,
            max_matrix_entries: usize::MAX,
            max_artin_letters: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_crossings(mut self, count: usize) -> Self {
        self.max_crossings = count;
        self
    }

    #[must_use]
    pub const fn with_max_skein_nodes(mut self, count: usize) -> Self {
        self.max_skein_nodes = count;
        self
    }

    #[must_use]
    pub const fn with_max_polynomial_terms(mut self, count: usize) -> Self {
        self.max_polynomial_terms = count;
        self
    }

    #[must_use]
    pub const fn with_max_khovanov_generators(mut self, count: usize) -> Self {
        self.max_khovanov_generators = count;
        self
    }

    /// Bounds total stored nonzero Khovanov incidences and each residual dense
    /// Smith matrix, including basis transforms. An explicitly requested dense
    /// differential is a separate, lazily allocated view.
    #[must_use]
    pub const fn with_max_matrix_entries(mut self, count: usize) -> Self {
        self.max_matrix_entries = count;
        self
    }

    #[must_use]
    pub const fn with_max_artin_letters(mut self, count: usize) -> Self {
        self.max_artin_letters = count;
        self
    }
}

fn check_limit(resource: &'static str, count: usize, limit: usize) -> Result<()> {
    if count > limit {
        return Err(TopologyError::KnotLimit { resource, limit });
    }
    Ok(())
}

#[cfg(test)]
mod tests;
