//! Sparse rational-power germs. `remainder` is the first possibly unknown
//! exponent, not the last retained one. `None` means a finite exact sum.

use std::{collections::BTreeMap, convert::Infallible};

use num_rational::BigRational as Q;
use num_traits::{One, Zero};
use symrs_algebra::linear::CanonicalRing;
use symrs_algebra::series::{OrderedTermIter, SeriesError, pow_by};

use crate::Expr;

pub(super) type Term = (Q, Expr);
type Result<T> = std::result::Result<T, SeriesError<Infallible>>;

#[derive(Clone, Default)]
pub(super) struct Germ {
    pub(super) terms: Vec<Term>,
    pub(super) remainder: Option<Q>,
}

pub(super) enum Analytic {
    Exp,
    Circular,
    Log,
    Power(Q),
}

impl Germ {
    pub(super) fn constant(value: Expr) -> Self {
        let mut result = Self::default();
        if !value.is_zero() {
            result.terms.push((Q::zero(), value));
        }
        result
    }

    pub(super) fn coordinate(center: Expr) -> Self {
        let mut result = Self::constant(center);
        result.terms.push((Q::one(), Expr::integer(1)));
        result
    }

    pub(super) fn add(&self, other: &Self) -> Result<Self> {
        let remainder = earlier(self.remainder.clone(), other.remainder.clone());
        let mut result = Self {
            terms: Vec::new(),
            remainder,
        };
        for term in OrderedTermIter::add(&self.terms, &other.terms, &CanonicalRing) {
            let (degree, value) = term?;
            if !result.knows(&degree) {
                break;
            }
            result.terms.push((degree, value));
        }
        Ok(result)
    }

    pub(super) fn multiply(&self, other: &Self, width: &Q) -> Result<Self> {
        let (Some(a), Some(b)) = (self.lower(), other.lower()) else {
            return Ok(Self::default());
        };
        let remainder = earlier(
            self.remainder.as_ref().map(|r| r + b),
            other.remainder.as_ref().map(|r| r + a),
        );
        let mut result = Self {
            terms: Vec::new(),
            remainder,
        };
        // Truncate relative to the product valuation. A later reciprocal or
        // pole may move an arbitrarily high leading term into the output.
        let through = a + b + width;
        let product =
            OrderedTermIter::mul_by(&self.terms, &other.terms, |x, y| x + y, &CanonicalRing);
        for term in product {
            let (degree, value) = term?;
            if !result.knows(&degree) {
                break;
            }
            if degree > through {
                result.remainder = Some(degree);
                break;
            }
            result.terms.push((degree, value));
        }
        Ok(result)
    }

    pub(super) fn pow(&self, exponent: usize, width: &Q) -> Result<Self> {
        pow_by(
            Self::constant(Expr::integer(1)),
            self.clone(),
            exponent,
            |a, b| a.multiply(b, width),
        )
    }

    pub(super) fn knows(&self, degree: &Q) -> bool {
        self.remainder.as_ref().is_none_or(|bound| degree < bound)
    }

    fn lower(&self) -> Option<&Q> {
        self.terms
            .first()
            .map(|(degree, _)| degree)
            .or(self.remainder.as_ref())
    }

    /// Returns the positive-order part after dividing by c·h^v.
    pub(super) fn relative_tail(&self, valuation: &Q, inverse: &Expr) -> Result<Self> {
        let mut terms = Vec::new();
        for (degree, value) in self.terms.iter().skip(1) {
            crate::check_cancelled()?;
            terms.push((degree - valuation, value * inverse));
        }
        Ok(Self {
            terms,
            remainder: self.remainder.as_ref().map(|r| r - valuation),
        })
    }

    pub(super) fn shifted(mut self, shift: &Q) -> Result<Self> {
        for (degree, _) in &mut self.terms {
            crate::check_cancelled()?;
            *degree += shift;
        }
        if let Some(bound) = &mut self.remainder {
            *bound += shift;
        }
        Ok(self)
    }
}

impl Analytic {
    /// Solve the composition differential equation directly on the support
    /// of the positive-order correction. There is no common denominator grid.
    /// Circular functions carry their companion derivative in the second slot.
    pub(super) fn compose(&self, tail: &Germ, initial: [Expr; 2], through: &Q) -> Result<Germ> {
        let mut result = Germ {
            terms: Vec::new(),
            remainder: tail.remainder.clone(),
        };
        let mut pending = BTreeMap::from([(Q::zero(), initial)]);
        while let Some((degree, mut state)) = pending.pop_first() {
            crate::check_cancelled()?;
            if !degree.is_zero() {
                let inverse = scalar(degree.recip());
                state = state.map(|value| value * &inverse);
            }
            if !state[0].is_zero() {
                result.terms.push((degree.clone(), state[0].clone()));
            }
            if !degree.is_zero() && state.iter().all(Expr::is_zero) {
                continue;
            }
            for (step, coefficient) in &tail.terms {
                crate::check_cancelled()?;
                if step.is_zero() {
                    continue;
                }
                let next = &degree + step;
                if !result.knows(&next) {
                    break;
                }
                if next > *through {
                    result.remainder = Some(next);
                    break;
                }
                let contribution = self.contribution(&degree, &state, step, coefficient);
                let entry = pending
                    .entry(next)
                    .or_insert_with(|| [Expr::integer(0), Expr::integer(0)]);
                for (sum, term) in entry.iter_mut().zip(contribution) {
                    if !term.is_zero() {
                        *sum = &*sum + term;
                    }
                }
            }
        }
        Ok(result)
    }

    // D = h d/dh. For y = c(1+u)^p, (1+u)Dy = p y Du, so a pair
    // (y_i, u_j) contributes (p j - i) y_i u_j to (i+j)y_{i+j}.
    fn contribution(&self, i: &Q, state: &[Expr; 2], j: &Q, u: &Expr) -> [Expr; 2] {
        let [y, companion] = state;
        let value = match self {
            Self::Circular => {
                let derivative = scalar(j.clone()) * u;
                return [&derivative * companion, -(&derivative * y)];
            }
            Self::Exp => scalar(j.clone()) * u * y,
            Self::Power(p) => scalar(p * j - i) * u * y,
            Self::Log if i.is_zero() => scalar(j.clone()) * u,
            Self::Log => scalar(-i) * u * y,
        };
        [value, Expr::integer(0)]
    }
}

fn scalar(value: Q) -> Expr {
    Expr::from_normalized_rational(value)
}

fn earlier(a: Option<Q>, b: Option<Q>) -> Option<Q> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}
