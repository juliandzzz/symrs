//! Affine integer forms and the public first-order syntax.

use std::collections::BTreeMap;

use num_bigint::{BigInt, Sign};
use num_traits::Zero;
use symrs_core::Symbol;

use crate::{Budget, LogicError};

/// An affine integer form `constant + sum(coefficient * variable)`.
#[derive(Clone, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub struct LinearTerm {
    pub(super) constant: BigInt,
    pub(super) coefficients: BTreeMap<Symbol, BigInt>,
}

impl LinearTerm {
    /// Constructs a form, summing duplicate coefficients and removing zeros.
    pub fn new<V, C>(constant: impl Into<BigInt>, terms: impl IntoIterator<Item = (V, C)>) -> Self
    where
        V: Into<Symbol>,
        C: Into<BigInt>,
    {
        let mut result = Self::constant(constant);
        for (variable, coefficient) in terms {
            result.add_coefficient(variable.into(), coefficient.into());
        }
        result
    }

    pub fn constant(value: impl Into<BigInt>) -> Self {
        Self {
            constant: value.into(),
            coefficients: BTreeMap::new(),
        }
    }

    pub fn variable(variable: impl Into<Symbol>) -> Self {
        Self::new(0, [(variable, 1)])
    }

    pub fn constant_part(&self) -> &BigInt {
        &self.constant
    }

    pub fn coefficients(&self) -> impl Iterator<Item = (&Symbol, &BigInt)> {
        self.coefficients.iter()
    }

    pub(super) fn difference(lhs: &Self, rhs: &Self) -> Self {
        let mut result = lhs.clone();
        result.add_signed(rhs, Sign::Minus);
        result
    }

    pub(super) fn add_signed(&mut self, other: &Self, sign: Sign) {
        if sign == Sign::Minus {
            self.constant -= &other.constant;
            for (variable, coefficient) in &other.coefficients {
                self.add_coefficient(variable.clone(), -coefficient);
            }
        } else {
            self.constant += &other.constant;
            for (variable, coefficient) in &other.coefficients {
                self.add_coefficient(variable.clone(), coefficient.clone());
            }
        }
    }

    fn add_coefficient(&mut self, variable: Symbol, value: BigInt) {
        use std::collections::btree_map::Entry;
        match self.coefficients.entry(variable) {
            Entry::Occupied(mut entry) => {
                *entry.get_mut() += value;
                if entry.get().is_zero() {
                    entry.remove();
                }
            }
            Entry::Vacant(entry) => {
                if !value.is_zero() {
                    entry.insert(value);
                }
            }
        }
    }

    pub(super) fn negated(mut self) -> Self {
        self.constant = -self.constant;
        for value in self.coefficients.values_mut() {
            *value = -std::mem::take(value);
        }
        self
    }

    pub(super) fn charge(&self, budget: &mut Budget) -> Result<(), LogicError> {
        budget.charge(
            self.coefficients
                .len()
                .saturating_add(words(&self.constant)),
        )?;
        for value in self.coefficients.values() {
            budget.charge(words(value))?;
        }
        Ok(())
    }
}

/// Atomic predicates over affine integer forms; comparison is against zero.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PresburgerAtom {
    Le(LinearTerm),
    Eq(LinearTerm),
    Lt(LinearTerm),
    /// The first argument divides the second. In particular, `0 | t` iff `t = 0`.
    Divides(BigInt, LinearTerm),
}

/// A first-order formula over the integers, with lexically scoped quantifiers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PresburgerFormula {
    True,
    False,
    Atom(PresburgerAtom),
    Not(Box<Self>),
    And(Vec<Self>),
    Or(Vec<Self>),
    Implies(Box<Self>, Box<Self>),
    Exists(Symbol, Box<Self>),
    ForAll(Symbol, Box<Self>),
}

impl PresburgerFormula {
    pub fn le(lhs: &LinearTerm, rhs: &LinearTerm) -> Self {
        Self::Atom(PresburgerAtom::Le(LinearTerm::difference(lhs, rhs)))
    }

    pub fn eq(lhs: &LinearTerm, rhs: &LinearTerm) -> Self {
        Self::Atom(PresburgerAtom::Eq(LinearTerm::difference(lhs, rhs)))
    }

    pub fn lt(lhs: &LinearTerm, rhs: &LinearTerm) -> Self {
        Self::Atom(PresburgerAtom::Lt(LinearTerm::difference(lhs, rhs)))
    }

    pub fn divides(divisor: impl Into<BigInt>, term: LinearTerm) -> Self {
        Self::Atom(PresburgerAtom::Divides(divisor.into(), term))
    }

    pub fn exists(variable: impl Into<Symbol>, body: Self) -> Self {
        Self::Exists(variable.into(), Box::new(body))
    }

    pub fn forall(variable: impl Into<Symbol>, body: Self) -> Self {
        Self::ForAll(variable.into(), Box::new(body))
    }
}

pub(super) fn words(value: &BigInt) -> usize {
    usize::try_from(value.bits().div_ceil(64)).unwrap_or(usize::MAX)
}
