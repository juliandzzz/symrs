//! Bounded formal scalar symbol calculus on a real cotangent chart.

mod classical;
mod jets;

pub use classical::ClassicalSymbol;

use std::collections::BTreeSet;

use thiserror::Error;

use crate::math::solving::real_geometry::{CadLimits, GeometryError};
use crate::{
    AssumptionError, Assumptions, DifferentiationError, Expr, ExprError, Predicate, Symbol,
};

/// Quantization with the phase convention `D_x = -i ∂_x`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Quantization {
    KohnNirenberg,
    Weyl,
}

/// Independent real position and frequency coordinates, paired by index.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PhaseSpace {
    pairs: Vec<(Symbol, Symbol)>,
}

impl PhaseSpace {
    /// Constructs a nonempty chart; all variables across all pairs must be distinct.
    pub fn new(pairs: Vec<(Symbol, Symbol)>) -> Result<Self, PseudodiffError> {
        if pairs.is_empty() || pairs.len() > 32 {
            return Err(PseudodiffError::InvalidChart);
        }
        let variables: BTreeSet<_> = pairs.iter().flat_map(|(x, xi)| [x, xi]).collect();
        if variables.len() != 2 * pairs.len() {
            return Err(PseudodiffError::InvalidChart);
        }
        Ok(Self { pairs })
    }

    pub fn pairs(&self) -> &[(Symbol, Symbol)] {
        &self.pairs
    }
}

/// Work limits for bounded symbol operations.
#[derive(Clone, Copy, Debug, Default)]
pub struct PseudodiffLimits {
    max_order: Option<usize>,
    max_terms: Option<usize>,
    ellipticity: CadLimits,
}

impl PseudodiffLimits {
    /// Sets the maximum total differentiation order (default 8, hard ceiling 64).
    #[must_use]
    pub const fn with_max_order(mut self, maximum: usize) -> Self {
        self.max_order = Some(maximum);
        self
    }

    /// Sets the cumulative jet and grading work limit (default 65,536).
    #[must_use]
    pub const fn with_max_terms(mut self, maximum: usize) -> Self {
        self.max_terms = Some(maximum);
        self
    }

    #[must_use]
    pub const fn with_ellipticity_limits(mut self, limits: CadLimits) -> Self {
        self.ellipticity = limits;
        self
    }
}

#[derive(Debug, Error)]
pub enum PseudodiffError {
    #[error("a phase chart requires 1–32 disjoint position/frequency pairs")]
    InvalidChart,
    #[error("symbol expansion order {order} exceeds limit {limit}")]
    OrderLimit { order: usize, limit: usize },
    #[error("symbol expansion work limit exceeded")]
    WorkLimit,
    #[error("expression is not a finite sum of supported integer-homogeneous fiber terms: {0}")]
    UnsupportedGrading(Expr),
    #[error("homogeneous order is too large to represent")]
    DegreeOverflow,
    #[error(
        "ellipticity certification requires rational real and imaginary parts and nonzero guards"
    )]
    UnsupportedEllipticity,
    #[error("the principal symbol is not elliptic on the requested domain")]
    NotElliptic,
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Assumptions(#[from] AssumptionError),
    #[error(transparent)]
    RealGeometry(#[from] GeometryError),
}

struct Work {
    remaining: usize,
}

impl Work {
    fn new(order: usize, limits: PseudodiffLimits) -> Result<Self, PseudodiffError> {
        let limit = limits.max_order.unwrap_or(8).min(64);
        if order > limit {
            return Err(PseudodiffError::OrderLimit { order, limit });
        }
        Ok(Self {
            remaining: limits.max_terms.unwrap_or(65_536),
        })
    }

    fn charge(&mut self) -> Result<(), PseudodiffError> {
        self.remaining = self
            .remaining
            .checked_sub(1)
            .ok_or(PseudodiffError::WorkLimit)?;
        Ok(())
    }
}

fn real_assumptions<'a>(
    symbols: impl IntoIterator<Item = &'a Symbol>,
) -> Result<Assumptions, PseudodiffError> {
    let mut assumptions = Assumptions::new();
    for symbol in symbols {
        let variable = Expr::symbol(symbol.name());
        let real_part = Expr::apply("Re", [variable.clone()]);
        assumptions.assume(Predicate::equal(variable, real_part), true)?;
    }
    Ok(assumptions)
}

#[cfg(test)]
mod tests;
