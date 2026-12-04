//! Exact finite-rank Fredholm equations and symbolic Volterra equations.

mod fredholm;
mod volterra;

#[cfg(test)]
mod tests;

use std::collections::HashMap;

use num_rational::BigRational;
use thiserror::Error;

use crate::{
    DefiniteIntegralDivergence, DefiniteIntegralOutcome, DefiniteIntegralResourceLimit,
    DefiniteIntegralUnsupported, DifferentiationError, Expr, ExprError, RationalFunctionError,
    Symbol, SymbolicMatrixError, definite_integral, substitute,
};

pub use fredholm::{FredholmKernel, FredholmSolution};
pub use volterra::{
    VolterraConvolution, VolterraKind, VolterraOdeReduction, volterra_neumann_resolvent,
};

/// An integral-equation operation over the supported exact symbolic domains.
pub type Result<T> = std::result::Result<T, IntegralEquationError>;

/// An invalid input, unsupported exact computation, or exhausted work bound.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum IntegralEquationError {
    #[error("integral-equation coordinates must be distinct")]
    RepeatedCoordinate,
    #[error("{context} must be independent of {variable}")]
    CoordinateConflict {
        context: &'static str,
        variable: Symbol,
    },
    #[error("Fredholm integration bounds must be strictly increasing")]
    InvalidInterval,
    #[error("kernel has more than {maximum} separated terms")]
    FredholmRankLimit { maximum: usize },
    #[error("requested {requested} Neumann terms, exceeding the limit of {maximum}")]
    NeumannLimit { requested: usize, maximum: usize },
    #[error("proper integration is unsupported: {0:?}")]
    IntegrationUnsupported(DefiniteIntegralUnsupported),
    #[error("proper integral diverges: {0:?}")]
    IntegrationDivergent(DefiniteIntegralDivergence),
    #[error("integration or transform exhausted a work bound: {0:?}")]
    WorkLimit(DefiniteIntegralResourceLimit),
    #[error("exact forward Laplace transform is unsupported: {0:?}")]
    ForwardLaplaceUnsupported(DefiniteIntegralUnsupported),
    #[error("exact inverse Laplace transform is unavailable for this rational function")]
    InverseLaplaceUnavailable,
    #[error("Laplace rational function exceeds the degree limit of {maximum}")]
    TransformDegreeLimit { maximum: usize },
    #[error("a zero kernel does not determine a first-kind solution")]
    DegenerateConvolution,
    #[error("first-kind forcing does not admit a classical solution at the origin")]
    IncompatibleOrigin,
    #[error("no resolvent exists at a Fredholm characteristic value")]
    SingularFredholm,
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
}

/// Maximum number of terms in a requested finite Neumann expansion (16 by default).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NeumannLimits {
    max_terms: Option<usize>,
}

impl NeumannLimits {
    /// Sets the maximum number of iterated kernels (the original kernel counts as one).
    #[must_use]
    pub const fn with_max_terms(mut self, max_terms: usize) -> Self {
        self.max_terms = Some(max_terms);
        self
    }

    fn check(self, requested: usize) -> Result<()> {
        let maximum = self.max_terms.unwrap_or(16);
        if requested > maximum {
            return Err(IntegralEquationError::NeumannLimit { requested, maximum });
        }
        Ok(())
    }
}

fn distinct(first: &Symbol, second: &Symbol) -> Result<()> {
    if first == second {
        return Err(IntegralEquationError::RepeatedCoordinate);
    }
    Ok(())
}

fn independent(expr: &Expr, coordinate: &Symbol, context: &'static str) -> Result<()> {
    if expr.contains_symbol(coordinate) {
        return Err(IntegralEquationError::CoordinateConflict {
            context,
            variable: coordinate.clone(),
        });
    }
    Ok(())
}

fn integral(expr: &Expr, variable: &Symbol, bounds: &(BigRational, BigRational)) -> Result<Expr> {
    match definite_integral(expr, variable, bounds.0.clone(), bounds.1.clone()) {
        DefiniteIntegralOutcome::Finite(value) => Ok(value.value().clone()),
        DefiniteIntegralOutcome::Unsupported(reason) => {
            Err(IntegralEquationError::IntegrationUnsupported(reason))
        }
        DefiniteIntegralOutcome::Divergent(reason) => {
            Err(IntegralEquationError::IntegrationDivergent(reason))
        }
        DefiniteIntegralOutcome::ResourceLimit(reason) => {
            Err(IntegralEquationError::WorkLimit(reason))
        }
    }
}

fn replace_coordinate(expr: &Expr, coordinate: &Symbol, replacement: Expr) -> Result<Expr> {
    Ok(substitute(
        expr,
        &HashMap::from([(Expr::symbol(coordinate.name()), replacement)]),
    )?)
}
