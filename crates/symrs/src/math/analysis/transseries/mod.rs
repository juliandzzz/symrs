//! Exact finite log-exp transseries at positive infinity.

pub(super) mod coefficient;
pub(super) mod evaluator;
pub(super) mod jet;
mod scale;

pub use scale::Transmonomial;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Failure {
    Unsupported,
    Unknown,
    NeedMoreTerms,
    ResourceLimit,
    OutsideDomain,
}

pub(super) type Result<T, E = Failure> = std::result::Result<T, E>;

use std::cmp::Ordering;
use std::collections::HashMap;

use crate::{Assumptions, DomainCondition, Expr, Symbol};
use coefficient::Coefficients;
use evaluator::Evaluator;
use jet::Jet;

/// A finite section of a Dulac series at positive infinity.
///
/// Each phase is a rational linear combination of strictly large monomials.
/// Coefficients are exact expressions independent of the variable. All retained
/// terms dominate the optional big-O remainder. The defining expression is kept
/// so that composition, cancellation, and differentiation never treat a discarded
/// tail as exact zero.
#[derive(Clone, Debug)]
pub struct Transseries {
    variable: Symbol,
    source: Expr,
    order: usize,
    jet: Jet,
}

/// Failure to construct a finite ordered section.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum TransseriesError {
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    #[error("expression is not in the supported log-exp class")]
    Unsupported,
    #[error("cannot establish the sign of a leading coefficient")]
    UnknownSign,
    #[error("more correction terms are needed to determine this scale")]
    InsufficientOrder,
    #[error("expansion exceeds representable work or storage")]
    ResourceLimit,
    #[error("expression is outside its eventual real domain")]
    OutsideDomain,
    #[error("transseries must have the same variable")]
    DifferentVariables,
}

impl Transseries {
    /// Expand with Taylor corrections through `order` at each analytic node.
    /// This is a formal expansion on the source domain; use `limit_at` to
    /// certify that the domain permits an approach.
    pub fn expand(
        source: &Expr,
        variable: &Symbol,
        order: usize,
    ) -> Result<Self, TransseriesError> {
        crate::check_cancelled()?;
        let coefficients = coefficient_context(source, variable)?;
        let jet = Evaluator::at_infinity(variable, &coefficients, order, source)
            .map_err(expansion_error)?;
        Ok(Self {
            variable: variable.clone(),
            source: source.clone(),
            order,
            jet,
        })
    }

    /// Iterate from dominant to recessive, omitting zero coefficients.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = (&Transmonomial, &Expr)> {
        self.jet.terms.iter().rev()
    }

    /// The omitted tail is O(this monomial), or absent for an exact finite sum.
    #[must_use]
    pub fn remainder_order(&self) -> Option<&Transmonomial> {
        self.jet.remainder.as_ref()
    }

    /// Source restrictions, including any guards on parameters.
    pub fn conditions(&self) -> &[DomainCondition] {
        self.source.domain_conditions()
    }

    /// Reassemble just the retained terms, preserving source guards.
    #[must_use]
    pub fn to_expr(&self) -> Expr {
        Expr::add(
            self.terms()
                .map(|(scale, coefficient)| coefficient * scale.to_expr(&self.variable)),
        )
        .with_conditions(self.conditions().iter().cloned())
    }

    /// Compare leading scales, ignoring nonzero multiplicative constants.
    pub fn dominance(&self, other: &Self) -> Result<Ordering, TransseriesError> {
        self.require_same_variable(other)?;
        Ok(self.leading_scale()?.cmp(&other.leading_scale()?))
    }

    /// Expand the sum through the greater of the two correction orders.
    pub fn add(&self, other: &Self) -> Result<Self, TransseriesError> {
        self.require_same_variable(other)?;
        Self::expand(
            &(&self.source + &other.source),
            &self.variable,
            self.order.max(other.order),
        )
    }

    /// Expand the product through the greater of the two correction orders.
    pub fn multiply(&self, other: &Self) -> Result<Self, TransseriesError> {
        self.require_same_variable(other)?;
        Self::expand(
            &(&self.source * &other.source),
            &self.variable,
            self.order.max(other.order),
        )
    }

    /// Multiplicative inverse, with the original correction order.
    pub fn reciprocal(&self) -> Result<Self, TransseriesError> {
        let source =
            Expr::pow(self.source.clone(), -1).map_err(|_| TransseriesError::OutsideDomain)?;
        Self::expand(&source, &self.variable, self.order)
    }

    /// Compose the represented functions and expand in the inner variable.
    pub fn compose(&self, inner: &Self) -> Result<Self, TransseriesError> {
        let replacements = HashMap::from([(Expr::from(&self.variable), inner.source.clone())]);
        let source = crate::substitute(&self.source, &replacements)
            .map_err(|_| TransseriesError::OutsideDomain)?;
        Self::expand(&source, &inner.variable, self.order.max(inner.order))
    }

    /// Differentiate the defining function before truncating its expansion.
    pub fn differentiate(&self) -> Result<Self, TransseriesError> {
        crate::check_cancelled()?;
        let derivative = crate::math::differentiate(&self.source, &self.variable)
            .map_err(|_| TransseriesError::Unsupported)?;
        Self::expand(&derivative, &self.variable, self.order)
    }

    fn require_same_variable(&self, other: &Self) -> Result<(), TransseriesError> {
        if self.variable != other.variable {
            return Err(TransseriesError::DifferentVariables);
        }
        Ok(())
    }

    fn leading_scale(&self) -> Result<Option<&Transmonomial>, TransseriesError> {
        let Some((scale, coefficient)) = self.jet.leading().map_err(expansion_error)? else {
            return Ok(None);
        };
        let context = coefficient_context(&self.source, &self.variable)?;
        if !context.nonzero(coefficient).map_err(expansion_error)? {
            return Err(TransseriesError::UnknownSign);
        }
        Ok(Some(scale))
    }
}

fn coefficient_context(source: &Expr, variable: &Symbol) -> Result<Coefficients, TransseriesError> {
    Coefficients::new(variable, &Assumptions::new(), source.domain_conditions())
        .map_err(expansion_error)?
        .map_err(|_| TransseriesError::OutsideDomain)
}

fn expansion_error(error: Failure) -> TransseriesError {
    if let Err(interrupted) = crate::check_cancelled() {
        return interrupted.into();
    }
    match error {
        Failure::Unsupported => TransseriesError::Unsupported,
        Failure::Unknown => TransseriesError::UnknownSign,
        Failure::NeedMoreTerms => TransseriesError::InsufficientOrder,
        Failure::ResourceLimit => TransseriesError::ResourceLimit,
        Failure::OutsideDomain => TransseriesError::OutsideDomain,
    }
}

#[cfg(test)]
mod tests;
