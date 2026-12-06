//! Ordered asymptotic scales in t = 1/|h|.

use std::cmp::Ordering::{self, Equal, Greater, Less};
use std::collections::BTreeMap;

use num_rational::BigRational as Q;
use num_traits::{One, Zero};

use crate::Expr;

// Scales are ordered by eventual dominance for t = 1/|h| -> +infinity.
// shortcut: the fastest class is exp(P(t)) for finite sums P of positive powers.
// Nested exp and iterated log growth require a richer scale basis.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct ExponentialPhase(pub(super) BTreeMap<Q, Q>);

impl ExponentialPhase {
    pub(super) fn insert(&mut self, degree: Q, coefficient: Q) {
        let coefficient = match self.0.remove(&degree) {
            Some(previous) => previous + coefficient,
            None => coefficient,
        };
        if !coefficient.is_zero() {
            self.0.insert(degree, coefficient);
        }
    }
}

impl PartialOrd for ExponentialPhase {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ExponentialPhase {
    fn cmp(&self, other: &Self) -> Ordering {
        let mut left = self.0.iter().rev();
        let mut right = other.0.iter().rev();
        let zero = Q::zero();
        loop {
            let order = match (left.next(), right.next()) {
                (None, None) => return Equal,
                (Some((_, coefficient)), None) => return coefficient.cmp(&zero),
                (None, Some((_, coefficient))) => return zero.cmp(coefficient),
                (Some((a, x)), Some((b, y))) => match a.cmp(b) {
                    Greater => return x.cmp(&zero),
                    Less => return zero.cmp(y),
                    Equal => x.cmp(y),
                },
            };
            if order != Equal {
                return order;
            }
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Scale {
    pub(super) exponential: ExponentialPhase,
    pub(super) power: Q,
    pub(super) logarithm: Q,
}

impl Scale {
    pub(super) fn power(power: Q) -> Self {
        Self {
            power,
            ..Self::default()
        }
    }

    pub(super) fn logarithm() -> Self {
        Self {
            logarithm: Q::one(),
            ..Self::default()
        }
    }

    pub(super) fn product(&self, other: &Self) -> Self {
        let mut exponential = self.exponential.clone();
        for (degree, coefficient) in &other.exponential.0 {
            exponential.insert(degree.clone(), coefficient.clone());
        }
        Self {
            exponential,
            power: &self.power + &other.power,
            logarithm: &self.logarithm + &other.logarithm,
        }
    }

    pub(super) fn raised(&self, exponent: &Q) -> Self {
        Self {
            exponential: ExponentialPhase(
                self.exponential
                    .0
                    .iter()
                    .filter_map(|(degree, coefficient)| {
                        let value = coefficient * exponent;
                        (!value.is_zero()).then(|| (degree.clone(), value))
                    })
                    .collect(),
            ),
            power: &self.power * exponent,
            logarithm: &self.logarithm * exponent,
        }
    }

    pub(super) fn expression(&self, t: &Expr) -> Expr {
        let mut factors = Vec::new();
        if !self.exponential.0.is_empty() {
            let phase = self.exponential.0.iter().map(|(degree, coefficient)| {
                Expr::mul([
                    Expr::from_normalized_rational(coefficient.clone()),
                    Expr::pow_rational(t.clone(), degree.clone())
                        .expect("asymptotic parameter is positive"),
                ])
            });
            factors.push(Expr::apply("exp", [Expr::add(phase)]));
        }
        for (base, exponent) in [
            (t.clone(), &self.power),
            (Expr::apply("log", [t.clone()]), &self.logarithm),
        ] {
            if !exponent.is_zero() {
                factors.push(
                    Expr::pow_rational(base, exponent.clone())
                        .expect("asymptotic scale bases are positive"),
                );
            }
        }
        Expr::mul(factors)
    }
}
