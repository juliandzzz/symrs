//! Positive transmonomials at +infinity, ordered by the sign of log(left/right).

use std::cmp::Ordering::{self, Equal, Greater, Less};
use std::collections::BTreeMap;
use std::sync::Arc;

use num_rational::BigRational as Q;
use num_traits::{One, Zero};

use crate::Expr;

/// A positive scale `exp(P)` with a finite, purely large phase.
/// `Ord` compares eventual growth, not coefficients or syntactic complexity.
/// The default is the multiplicative identity.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Transmonomial(BTreeMap<Atom, Q>);

// Log(n) represents the nth iterated logarithm itself, not its exponential.
// Stopping recursion here avoids an infinite regress log(x), log(log(x)), ... .
// Nested never holds a pure iterated logarithm.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Atom {
    Log(usize),
    Nested(Arc<Transmonomial>),
}

impl Transmonomial {
    pub(in crate::math::analysis) fn power(power: Q) -> Self {
        let mut scale = Self::default();
        scale.insert(Atom::Log(1), power);
        scale
    }

    pub(super) fn insert_phase(&mut self, growth: Self, coefficient: Q) {
        debug_assert!(growth > Self::default());
        let atom = match growth.0.last_key_value() {
            Some((Atom::Log(n), q)) if growth.0.len() == 1 && *n > 1 && q.is_one() => {
                Atom::Log(n - 1)
            }
            _ => Atom::Nested(Arc::new(growth)),
        };
        self.insert(atom, coefficient);
    }

    pub(super) fn phase(self) -> impl Iterator<Item = (Self, Q)> {
        self.0.into_iter().map(|(atom, coefficient)| {
            let scale = match atom {
                Atom::Log(n) => Self(BTreeMap::from([(Atom::Log(n + 1), Q::one())])),
                Atom::Nested(scale) => Arc::unwrap_or_clone(scale),
            };
            (scale, coefficient)
        })
    }

    pub(super) fn phase_size(&self) -> usize {
        self.0.len()
    }

    fn insert(&mut self, atom: Atom, coefficient: Q) {
        let sum = self.0.remove(&atom).unwrap_or_default() + coefficient;
        if !sum.is_zero() {
            self.0.insert(atom, sum);
        }
    }

    /// Multiply two scales, cancelling opposite terms of their phases.
    #[must_use]
    pub fn product(&self, other: &Self) -> Self {
        let mut result = self.clone();
        for (atom, coefficient) in &other.0 {
            result.insert(atom.clone(), coefficient.clone());
        }
        result
    }

    /// Raise the positive scale to a rational power.
    #[must_use]
    pub fn raised(&self, exponent: &Q) -> Self {
        if exponent.is_zero() {
            return Self::default();
        }
        Self(
            self.0
                .iter()
                .map(|(atom, q)| (atom.clone(), q * exponent))
                .collect(),
        )
    }

    /// Recover the monomial, where `t` denotes an eventually positive indeterminate.
    #[must_use]
    pub fn to_expr(&self, variable: &crate::Symbol) -> Expr {
        self.expression(&Expr::from(variable))
    }

    pub(in crate::math::analysis) fn expression(&self, t: &Expr) -> Expr {
        let mut factors = Vec::new();
        let mut phase = Vec::new();
        for (atom, exponent) in &self.0 {
            match atom {
                Atom::Log(n) => {
                    let mut base = t.clone();
                    for _ in 1..*n {
                        base = Expr::apply("log", [base]);
                    }
                    factors
                        .push(Expr::pow_rational(base, exponent.clone()).expect("positive scale"));
                }
                Atom::Nested(scale) => phase.push(Expr::mul([
                    Expr::from_normalized_rational(exponent.clone()),
                    scale.expression(t),
                ])),
            }
        }
        if !phase.is_empty() {
            factors.push(Expr::apply("exp", [Expr::add(phase)]));
        }
        Expr::mul(factors)
    }
}

impl PartialOrd for Transmonomial {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Transmonomial {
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

impl PartialOrd for Atom {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Atom {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Log(a), Self::Log(b)) => b.cmp(a),
            (Self::Nested(a), Self::Nested(b)) => a.cmp(b),
            // Compare logs on both sides: log(log^n(x)) = log^(n+1)(x).
            // Each mixed comparison consumes one nesting level.
            (Self::Nested(scale), Self::Log(n)) => {
                let log = Transmonomial(BTreeMap::from([(Self::Log(n + 1), Q::one())]));
                scale.as_ref().cmp(&log)
            }
            (Self::Log(_), Self::Nested(_)) => other.cmp(self).reverse(),
        }
    }
}
