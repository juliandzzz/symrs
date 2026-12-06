//! Shared work bounds and exact residual normalization.

#![allow(clippy::mutable_key_type)] // Expr keys have only a derived hash cache.

use std::collections::HashMap;

use crate::{SymbolRegistry, Transformer};
use num_traits::ToPrimitive;

use crate::{DifferentiationError, Expr, ExprError, ExprView};
use num_traits::Zero;
use thiserror::Error;

/// Maximum total number of distinct input nodes inspected per PDE call.
pub const MAX_PDE_EXPRESSION_NODES: usize = 2_048;

/// Maximum numerator or denominator bit length of exact rational input parameters.
pub const MAX_PDE_RATIONAL_BITS: u64 = 4_096;

/// Failure to construct or certify a symbolic PDE operation.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum PdeAnalysisError {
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
    SparseSystem(#[from] crate::SparseMatrixError),
    #[error(transparent)]
    RationalFunction(#[from] crate::RationalFunctionError),
    #[error(transparent)]
    ElementarySimplification(#[from] crate::ElementarySimplifyError),
}

pub(super) fn bounded(expressions: &[&Expr]) -> Result<(), PdeAnalysisError> {
    let nodes = expressions.iter().fold(0usize, |n, expression| {
        n.saturating_add(expression.node_count())
    });
    if nodes > MAX_PDE_EXPRESSION_NODES {
        return Err(PdeAnalysisError::ResourceLimit);
    }
    let mut oversized = false;
    for expression in expressions {
        expression.visit_unique(|node| {
            oversized |= match node.view() {
                ExprView::Rational(r) => {
                    r.numer().bits().max(r.denom().bits()) > MAX_PDE_RATIONAL_BITS
                }
                ExprView::Pow { exponent, .. } => exponent.bits() > 10,
                ExprView::RationalPow { exponent, .. } => {
                    exponent.numer().bits().max(exponent.denom().bits()) > MAX_PDE_RATIONAL_BITS
                }
                _ => false,
            };
        });
    }
    if oversized {
        return Err(PdeAnalysisError::ResourceLimit);
    }
    Ok(())
}

pub(super) fn zero(expression: &Expr) -> bool {
    expression.as_rational().is_some_and(Zero::is_zero)
}

pub(super) fn neg(expression: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), expression])
}

const MAX_EXPANSION_WORK: u64 = 65_536;
const MAX_EXPANSION_TERMS: u64 = 4_096;
const MAX_EXPRESSION_DEPTH: usize = 96;

pub(super) fn normal_form(expression: Expr) -> Result<Expr, PdeAnalysisError> {
    bounded(&[&expression])?;
    if zero(&expression) {
        return Ok(expression);
    }
    let mut budget = MAX_EXPANSION_WORK;
    expansion_terms(&expression, &mut HashMap::new(), &mut budget, 0)?;
    let expanded = Transformer::expand().apply(&expression, &SymbolRegistry::new())?;
    bounded(&[&expanded])?;
    Ok(if zero(&expanded) {
        expanded
    } else {
        crate::simplify_full(&expanded, None)
    })
}

pub(super) fn elementary_normal_form(expression: Expr) -> Result<Expr, PdeAnalysisError> {
    bounded(&[&expression])?;
    normal_form(crate::simplify_elementary(&expression)?)
}

fn expansion_terms(
    expression: &Expr,
    memo: &mut HashMap<Expr, u64>,
    budget: &mut u64,
    depth: usize,
) -> Result<u64, PdeAnalysisError> {
    if depth > MAX_EXPRESSION_DEPTH {
        return Err(PdeAnalysisError::ResourceLimit);
    }
    if let Some(&size) = memo.get(expression) {
        return Ok(size);
    }
    let mut children = expression
        .children()
        .iter()
        .map(|child| expansion_terms(child, memo, budget, depth + 1));
    let terms = match expression.view() {
        ExprView::Add(_) => children.try_fold(0_u64, |n, child| {
            Ok::<_, PdeAnalysisError>(n.saturating_add(child?))
        })?,
        ExprView::Mul(_) => children.try_fold(1_u64, |n, child| {
            Ok::<_, PdeAnalysisError>(n.saturating_mul(child?))
        })?,
        ExprView::Pow { base, exponent } => {
            let size = expansion_terms(base, memo, budget, depth + 1)?;
            let positive = exponent.to_u32().unwrap_or(0);
            let terms = size.saturating_pow(positive);
            *budget = budget
                .checked_sub(terms.saturating_mul(u64::from(positive)))
                .ok_or(PdeAnalysisError::ResourceLimit)?;
            terms
        }
        _ => {
            for child in children {
                child?;
            }
            1
        }
    };
    if terms > MAX_EXPANSION_TERMS {
        return Err(PdeAnalysisError::ResourceLimit);
    }
    *budget = budget
        .checked_sub(terms)
        .ok_or(PdeAnalysisError::ResourceLimit)?;
    memo.insert(expression.clone(), terms);
    Ok(terms)
}
