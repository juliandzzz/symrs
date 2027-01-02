//! Truncated series with exact coefficients and a dominant remainder bound.

use std::collections::BTreeMap;

use crate::Expr;

use super::Transmonomial as Scale;
use super::coefficient::is_zero;
use super::{Failure, Result};

// Known terms strictly dominate the optional O(scale) remainder. An absent
// remainder means that the represented finite sum is exact.
#[derive(Clone, Debug, Default)]
pub(in crate::math::analysis) struct Jet {
    pub(in crate::math::analysis) terms: BTreeMap<Scale, Expr>,
    pub(in crate::math::analysis) remainder: Option<Scale>,
}

impl Jet {
    pub(in crate::math::analysis) fn term(scale: Scale, coefficient: Expr) -> Self {
        let mut result = Self::default();
        result.insert(scale, coefficient);
        result
    }

    pub(in crate::math::analysis) fn constant(coefficient: Expr) -> Self {
        Self::term(Scale::default(), coefficient)
    }

    pub(in crate::math::analysis) fn extent(&self) -> Option<&Scale> {
        self.terms
            .last_key_value()
            .map(|(scale, _)| scale)
            .or(self.remainder.as_ref())
    }

    pub(in crate::math::analysis) fn leading(&self) -> Result<Option<(&Scale, &Expr)>> {
        match self.terms.last_key_value() {
            None if self.remainder.is_some() => Err(Failure::NeedMoreTerms),
            term => Ok(term),
        }
    }

    pub(in crate::math::analysis) fn truncate(&mut self, bound: Scale) {
        if self.remainder.as_ref().is_none_or(|old| &bound > old) {
            self.terms.retain(|scale, _| scale > &bound);
            self.remainder = Some(bound);
        }
    }

    pub(in crate::math::analysis) fn insert(&mut self, scale: Scale, coefficient: Expr) {
        if self.remainder.as_ref().is_some_and(|bound| &scale <= bound) || is_zero(&coefficient) {
            return;
        }
        let coefficient = match self.terms.remove(&scale) {
            Some(previous) => Expr::add([previous, coefficient]),
            None => coefficient,
        };
        if !is_zero(&coefficient) {
            self.terms.insert(scale, coefficient);
        }
    }
}
