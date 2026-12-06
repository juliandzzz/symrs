//! Exact positive extent arithmetic for matrix and tensor typing.

use std::{collections::BTreeMap, num::NonZeroUsize};

use num_bigint::BigUint;
use num_traits::{One, ToPrimitive};

use super::MatrixCalcError;

/// A positive extent: a nonzero polynomial in positive named sizes.
#[derive(Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct Dimension(BTreeMap<Vec<String>, BigUint>);

/// Rows and columns of a real matrix expression.
#[derive(Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct Shape {
    pub rows: Dimension,
    pub cols: Dimension,
}

impl Dimension {
    pub fn known(size: NonZeroUsize) -> Self {
        Self(BTreeMap::from([(Vec::new(), size.get().into())]))
    }

    pub fn one() -> Self {
        Self::known(NonZeroUsize::MIN)
    }

    pub fn named(name: impl Into<String>) -> Self {
        Self(BTreeMap::from([(vec![name.into()], BigUint::one())]))
    }

    pub fn plus(&self, rhs: &Self) -> Self {
        let mut terms = self.0.clone();
        for (factors, coefficient) in &rhs.0 {
            *terms.entry(factors.clone()).or_default() += coefficient;
        }
        Self(terms)
    }

    pub fn product(&self, rhs: &Self) -> Self {
        let mut terms = BTreeMap::<_, BigUint>::new();
        for (left, a) in &self.0 {
            for (right, b) in &rhs.0 {
                let mut factors = left.clone();
                factors.extend_from_slice(right);
                factors.sort_unstable();
                *terms.entry(factors).or_default() += a * b;
            }
        }
        Self(terms)
    }

    /// The fixed coefficient and named factors of a single-term extent.
    ///
    /// # Panics
    /// Panics for a sum of distinct monomials; use [`Self::terms`] for arbitrary extents.
    pub fn monomial(&self) -> (&BigUint, impl ExactSizeIterator<Item = &str> + '_) {
        assert_eq!(self.0.len(), 1, "extent is not a monomial");
        self.terms().next().expect("dimensions are positive")
    }

    /// The coefficient and named factors of each monomial, in canonical order.
    pub fn terms(
        &self,
    ) -> impl ExactSizeIterator<Item = (&BigUint, impl ExactSizeIterator<Item = &str> + '_)> {
        self.0
            .iter()
            .map(|(factors, coefficient)| (coefficient, factors.iter().map(String::as_str)))
    }

    /// Evaluates this extent with checked machine-size arithmetic.
    pub fn realize(
        &self,
        sizes: &BTreeMap<String, NonZeroUsize>,
    ) -> Result<usize, MatrixCalcError> {
        self.terms()
            .try_fold(0_usize, |sum, (coefficient, mut factors)| {
                let fixed = coefficient
                    .to_usize()
                    .ok_or(MatrixCalcError::DimensionOverflow)?;
                let product = factors.try_fold(fixed, |acc, name| {
                    let size = sizes
                        .get(name)
                        .ok_or_else(|| MatrixCalcError::UnboundDimension(name.into()))?;
                    acc.checked_mul(size.get())
                        .ok_or(MatrixCalcError::DimensionOverflow)
                })?;
                sum.checked_add(product)
                    .ok_or(MatrixCalcError::DimensionOverflow)
            })
    }
}

impl Shape {
    pub fn new(rows: Dimension, cols: Dimension) -> Self {
        Self { rows, cols }
    }

    pub fn scalar() -> Self {
        Self::square(Dimension::one())
    }

    pub fn square(size: Dimension) -> Self {
        Self::new(size.clone(), size)
    }

    pub(super) fn transposed(&self) -> Self {
        Self::new(self.cols.clone(), self.rows.clone())
    }

    pub(super) fn product(&self, rhs: &Self) -> Self {
        Self::new(self.rows.product(&rhs.rows), self.cols.product(&rhs.cols))
    }
}
