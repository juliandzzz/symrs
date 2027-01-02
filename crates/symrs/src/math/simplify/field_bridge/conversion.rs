//! Optional bounds on expanded intermediates, not just the input DAG.

use num_traits::ToPrimitive;
use symrs_algebra::{polynomial::ExprLowerer, series::pow_by};
use symrs_core::TryFold;

use super::BridgeError;
use crate::{Expr, ExprView, RationalFunction, check_cancelled};

/// Limits for each rational-skeleton conversion. Steps count occurrences rather
/// than unique DAG nodes; term and byte bounds apply after every field operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ConversionLimits {
    depth: usize,
    steps: usize,
    exponent: usize,
    terms: usize,
    bytes: usize,
}

impl Default for ConversionLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl ConversionLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            depth: usize::MAX,
            steps: usize::MAX,
            exponent: usize::MAX,
            terms: usize::MAX,
            bytes: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_depth(mut self, depth: usize) -> Self {
        self.depth = depth;
        self
    }

    #[must_use]
    pub const fn with_steps(mut self, steps: usize) -> Self {
        self.steps = steps;
        self
    }

    #[must_use]
    pub const fn with_exponent(mut self, exponent: usize) -> Self {
        self.exponent = exponent;
        self
    }

    #[must_use]
    pub const fn with_terms(mut self, terms: usize) -> Self {
        self.terms = terms;
        self
    }

    #[must_use]
    pub const fn with_bytes(mut self, bytes: usize) -> Self {
        self.bytes = bytes;
        self
    }

    pub fn check(&self, value: RationalFunction) -> Result<RationalFunction, BridgeError> {
        let terms = value
            .numerator()
            .term_count()
            .saturating_add(value.denominator().term_count());
        if terms > self.terms {
            return Err(BridgeError::Limit {
                resource: "scalar polynomial terms",
                limit: self.terms,
            });
        }
        if value.estimated_size_bytes() > self.bytes {
            return Err(BridgeError::Limit {
                resource: "scalar field bytes",
                limit: self.bytes,
            });
        }
        Ok(value)
    }

    pub(super) fn convert(self, expr: &Expr) -> Result<RationalFunction, BridgeError> {
        if self == Self::unbounded() {
            return Ok(RationalFunction::from_expr_algebraic(expr)?);
        }
        // Budget expanded occurrences without expanding shared subgraphs.
        let mut policy = self;
        policy.try_fold(expr)?;
        policy.lower(expr)
    }
}

impl TryFold for ConversionLimits {
    type Output = (usize, usize);
    type Error = BridgeError;

    fn fold(
        &mut self,
        node: &Expr,
        children: Vec<Self::Output>,
    ) -> Result<Self::Output, BridgeError> {
        if let ExprView::Pow { exponent, .. } = node.view()
            && exponent
                .magnitude()
                .to_usize()
                .is_none_or(|n| n > self.exponent)
        {
            return Err(self.overflow(node));
        }
        let (mut depth, mut steps) = (0, 1usize);
        for (height, count) in children {
            check_cancelled()?;
            if height >= self.depth {
                return Err(BridgeError::Limit {
                    resource: "scalar nesting depth",
                    limit: self.depth,
                });
            }
            depth = depth.max(height + 1);
            steps = steps.saturating_add(count);
        }
        if steps > self.steps {
            return Err(BridgeError::Limit {
                resource: "scalar conversion steps",
                limit: self.steps,
            });
        }
        Ok((depth, steps))
    }
}

impl ExprLowerer for ConversionLimits {
    type Value = RationalFunction;
    type Error = BridgeError;
    type Power = usize;
    const SIGNED_POWERS: bool = true;

    fn atom(&mut self, node: &Expr) -> Result<Option<Self::Value>, BridgeError> {
        Ok(match node.view() {
            ExprView::Rational(r) => Some(self.check(RationalFunction::from_rational(r.clone()))?),
            ExprView::Symbol(s) => Some(self.check(RationalFunction::variable(s.clone()))?),
            _ => None,
        })
    }

    fn unsupported(&self, node: &Expr) -> BridgeError {
        BridgeError::OpaqueAtom(node.clone())
    }

    fn overflow(&self, _: &Expr) -> BridgeError {
        BridgeError::Limit {
            resource: "scalar exponent magnitude",
            limit: self.exponent,
        }
    }

    fn sum(&mut self, terms: Vec<Self::Value>) -> Result<Self::Value, BridgeError> {
        terms
            .into_iter()
            .try_fold(RationalFunction::zero(), |sum, term| {
                check_cancelled()?;
                self.check(sum.add(&term)?)
            })
    }

    fn product(&mut self, factors: Vec<Self::Value>) -> Result<Self::Value, BridgeError> {
        factors
            .into_iter()
            .try_fold(RationalFunction::one(), |product, factor| {
                check_cancelled()?;
                self.check(product.mul(&factor)?)
            })
    }

    fn power(
        &mut self,
        base: Self::Value,
        power: usize,
        inverse: bool,
    ) -> Result<Self::Value, BridgeError> {
        let base = if inverse { base.reciprocal()? } else { base };
        pow_by(RationalFunction::one(), base, power, |a, b| {
            check_cancelled()?;
            self.check(a.mul(b)?)
        })
    }
}
