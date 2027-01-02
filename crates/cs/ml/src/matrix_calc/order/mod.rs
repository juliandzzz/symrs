//! Structural Loewner certificates over real, shape-checked matrix expressions.
//!
//! Certificates hold on the common domain of the expressions and under the
//! supplied order assumptions and matrix attributes. Failure to find a proof
//! does not imply the inequality is false.

mod inference;
mod operator;
pub mod spectral;

#[cfg(test)]
mod tests;

pub use operator::{JensenDirection, MonotoneDirection, OperatorFunction};

use std::sync::Arc;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use super::MatrixExpr;
use inference::Search;

/// The rule at a node of a structural order proof.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OrderRule {
    Assumption,
    Reflexivity,
    ExactConstant,
    DeclaredPositiveDefinite,
    DeclaredPositiveSemidefinite,
    OrthonormalColumns,
    InverseOnDomain,
    OrthogonalProjector,
    Sum,
    Gram,
    Congruence,
    Transpose,
    PositiveScale,
    TensorProduct,
    SchurProduct,
    BlockDiagonal,
    SchurComplement,
    PositivePower,
    PowerComposition,
    OperatorMonotone,
    OperatorAntitone,
    OperatorConvex,
    OperatorConcave,
    DomainRestriction,
}

/// A read-only proof DAG. Premises justify the rule in the same assumption context.
#[derive(Clone, Debug)]
pub struct OrderCertificate(Arc<ProofStep>);

#[derive(Debug)]
struct ProofStep {
    rule: OrderRule,
    premises: Vec<OrderCertificate>,
}

impl OrderCertificate {
    pub fn rule(&self) -> OrderRule {
        self.0.rule
    }

    pub fn premises(&self) -> &[Self] {
        &self.0.premises
    }

    fn new(rule: OrderRule, premises: impl IntoIterator<Item = Self>) -> Self {
        Self(Arc::new(ProofStep {
            rule,
            premises: premises.into_iter().collect(),
        }))
    }
}

/// Proves that an expression is symmetric positive semidefinite.
pub fn prove_psd(expression: &MatrixExpr) -> Result<Option<OrderCertificate>, symrs::Cancelled> {
    Search::run(&[], |search| search.positive(expression, false))
}

/// Proves that an expression is symmetric positive definite.
pub fn prove_pd(expression: &MatrixExpr) -> Result<Option<OrderCertificate>, symrs::Cancelled> {
    Search::run(&[], |search| search.positive(expression, true))
}

/// Proves that `upper - lower` is symmetric positive semidefinite.
/// Each supplied pair is an assumption in the same (lower, upper) orientation.
pub fn prove_loewner(
    lower: &MatrixExpr,
    upper: &MatrixExpr,
    assumptions: &[(MatrixExpr, MatrixExpr)],
) -> Result<Option<OrderCertificate>, symrs::Cancelled> {
    Search::run(assumptions, |search| search.difference(lower, upper, false))
}

/// Applies an operator-monotonicity theorem after proving its domain and input order.
pub fn prove_operator_order(
    function: &OperatorFunction,
    lower: &MatrixExpr,
    upper: &MatrixExpr,
    assumptions: &[(MatrixExpr, MatrixExpr)],
) -> Result<Option<(MonotoneDirection, OrderCertificate)>, symrs::Cancelled> {
    Search::run(assumptions, |search| {
        let (direction, strict) = function.monotonicity()?;
        let ordered = search.difference(lower, upper, false)?;
        let lower_domain = search.positive(lower, strict)?;
        let rule = match direction {
            MonotoneDirection::Increasing => OrderRule::OperatorMonotone,
            MonotoneDirection::Decreasing => OrderRule::OperatorAntitone,
        };
        Some((
            direction,
            OrderCertificate::new(rule, [ordered, lower_domain]),
        ))
    })
}

/// Proves the spectral operator Jensen bound for the exact weight `t` in `[0, 1]`.
pub fn prove_operator_jensen(
    function: &OperatorFunction,
    a: &MatrixExpr,
    b: &MatrixExpr,
    weight: &BigRational,
) -> Result<Option<(JensenDirection, OrderCertificate)>, symrs::Cancelled> {
    Search::run(&[], |search| {
        if a.shape() != b.shape()
            || weight.denom().is_zero()
            || weight.is_negative()
            || weight > &BigRational::one()
        {
            return None;
        }
        let (direction, strict) = function.jensen()?;
        let domains = [search.positive(a, strict)?, search.positive(b, strict)?];
        let rule = match direction {
            JensenDirection::Convex => OrderRule::OperatorConvex,
            JensenDirection::Concave => OrderRule::OperatorConcave,
        };
        Some((direction, OrderCertificate::new(rule, domains)))
    })
}
