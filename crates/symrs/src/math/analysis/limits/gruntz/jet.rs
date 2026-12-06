//! Truncated series with exact coefficients and a dominant remainder bound.

use std::collections::BTreeMap;

use crate::Expr;

use super::coefficient::is_zero;
use super::scale::Scale;
use super::{Failure, Result};

// Known terms strictly dominate the optional O(scale) remainder. An absent
// remainder means that the represented finite sum is exact.
#[derive(Default)]
pub(super) struct Jet {
    pub(super) terms: BTreeMap<Scale, Expr>,
    pub(super) remainder: Option<Scale>,
}

impl Jet {
    pub(super) fn term(scale: Scale, coefficient: Expr) -> Self {
        let mut result = Self::default();
        result.insert(scale, coefficient);
        result
    }

    pub(super) fn constant(coefficient: Expr) -> Self {
        Self::term(Scale::default(), coefficient)
    }

    pub(super) fn extent(&self) -> Option<&Scale> {
        self.terms
            .last_key_value()
            .map(|(scale, _)| scale)
            .or(self.remainder.as_ref())
    }

    pub(super) fn leading(&self) -> Result<Option<(&Scale, &Expr)>> {
        match self.terms.last_key_value() {
            None if self.remainder.is_some() => Err(Failure::NeedMoreTerms),
            term => Ok(term),
        }
    }

    pub(super) fn truncate(&mut self, bound: Scale) {
        if self.remainder.as_ref().is_none_or(|old| &bound > old) {
            self.terms.retain(|scale, _| scale > &bound);
            self.remainder = Some(bound);
        }
    }

    pub(super) fn insert(&mut self, scale: Scale, coefficient: Expr) {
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
