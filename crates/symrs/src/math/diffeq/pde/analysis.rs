//! Exact symbolic residual normalization and PDE diagnostics.

use crate::math::DifferentiationError;
use crate::{Expr, ExprError, SymbolRegistry, Transformer};
use num_traits::Zero;
use thiserror::Error;

/// Node budget of the specialized two-variable exponential transport solver.
pub const MAX_PDE_EXPRESSION_NODES: usize = 2_048;

/// Rational input budget of the specialized exponential transport solver.
pub const MAX_PDE_RATIONAL_BITS: u64 = 4_096;

/// Failure to construct or certify a symbolic PDE operation.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum PdeAnalysisError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(transparent)]
    Variational(#[from] super::super::variational::VariationalError),
    #[error(transparent)]
    DifferentialAlgebra(#[from] super::super::diff_algebra::DiffAlgebraError),
    #[error("PDE coordinate symbols must be distinct")]
    InvalidCoordinates,
    #[error("expression contains jet coordinates outside the specified order")]
    InvalidJetOrder,
    #[error("the equation must be explicit in its chosen principal derivative")]
    NotSolved,
    #[error("symbolic PDE computation exceeded its resource bound")]
    ResourceLimit,
    #[error("unsupported equation or ansatz: {0}")]
    Unsupported(&'static str),
    #[error("the constructed expression failed exact verification: {0}")]
    VerificationFailed(&'static str),
    #[error(transparent)]
    Rewrite(#[from] symrs_core::RewriteError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Polynomial(#[from] crate::PolynomialError),
    #[error(transparent)]
    SparseSystem(#[from] crate::math::SparseMatrixError),
    #[error(transparent)]
    RationalFunction(#[from] crate::math::RationalFunctionError),
    #[error(transparent)]
    ElementarySimplification(#[from] crate::math::ElementarySimplifyError),
}

pub(super) fn zero(expression: &Expr) -> bool {
    expression.as_rational().is_some_and(Zero::is_zero)
}

pub(super) fn neg(expression: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), expression])
}

pub(super) fn normal_form(expression: Expr) -> Result<Expr, PdeAnalysisError> {
    symrs_core::check_cancelled()?;
    if zero(&expression) {
        return Ok(expression);
    }
    let expanded = Transformer::expand().apply(&expression, &SymbolRegistry::new())?;
    Ok(if zero(&expanded) {
        expanded
    } else {
        crate::simplify_full(&expanded, None)
    })
}

pub(super) fn elementary_normal_form(expression: Expr) -> Result<Expr, PdeAnalysisError> {
    symrs_core::check_cancelled()?;
    normal_form(crate::simplify_elementary(&expression)?)
}
