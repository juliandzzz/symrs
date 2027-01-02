//! Exact scalar linear recurrences on integer indices.

mod constant;
mod rational;

use std::collections::BTreeSet;
use symrs_core::{Expr, ExprError, Symbol};
use thiserror::Error;

pub use constant::{LinearRecurrenceSolution, rsolve_linear_constant};
pub use rational::{FirstOrderRecurrenceSolution, rsolve_first_order_rational};

// Both the exact answer size and the work of a product recurrence can grow with |n|.
const MAX_INDEX_MAGNITUDE: u64 = 16_384;

fn check_index(magnitude: u64) -> Result<(), RecurrenceSolveError> {
    if magnitude > MAX_INDEX_MAGNITUDE {
        return Err(RecurrenceSolveError::IndexLimit(MAX_INDEX_MAGNITUDE));
    }
    Ok(())
}

/// Failure to construct or evaluate an exact recurrence solution.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum RecurrenceSolveError {
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    #[error(transparent)]
    Gamma(#[from] crate::math::GammaError),
    #[error("a recurrence needs at least two coefficients and a nonzero leading coefficient")]
    InvalidOrder,
    #[error("constant recurrence coefficients must be unguarded rational numbers")]
    NonRationalCoefficient,
    #[error("unsupported forcing; expected a sum of polynomials times exponentials")]
    UnsupportedForcing,
    #[error("characteristic roots could not be separated exactly: {0}")]
    Characteristic(#[source] crate::math::higher_order_ode::HigherOrderOdeError),
    #[error("initial values at the given indices are inconsistent")]
    InconsistentInitialConditions,
    #[error("could not establish consistency of symbolic initial values at the given indices")]
    UndecidableInitialConditions,
    #[error("initial values must be independent of the recurrence index")]
    IndexDependentInitialValue,
    #[error("negative indices require a nonzero coefficient at shift zero")]
    NegativeIndex,
    #[error("recurrence input exceeds the exact polynomial degree limit of {0}")]
    DegreeLimit(usize),
    #[error("recurrence index magnitude exceeds the limit of {0}")]
    IndexLimit(u64),
    #[error("augmented recurrence initial system exceeds the matrix limits")]
    InitialSystemLimit,
    #[error("the rational recurrence cannot propagate at index {0}")]
    SingularIndex(u64),
    #[error("first-order rational coefficients must belong to Q(n) with rational nonzero guards")]
    UnsupportedRationalInput,
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    RationalFunction(#[from] crate::math::RationalFunctionError),
    #[error(transparent)]
    InitialSystem(#[from] crate::math::SymbolicMatrixError),
    #[error(transparent)]
    Gosper(#[from] crate::math::GosperError),
}

fn fresh_symbols(mut occupied: BTreeSet<Symbol>, prefix: &str) -> impl Iterator<Item = Symbol> {
    (1..).filter_map(move |index| {
        let symbol = Symbol::new(format!("{prefix}{index}"));
        occupied.insert(symbol.clone()).then_some(symbol)
    })
}

fn scale(factor: &num_rational::BigRational, expression: Expr) -> Expr {
    Expr::mul([Expr::from_normalized_rational(factor.clone()), expression])
}
