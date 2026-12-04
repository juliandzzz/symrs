use std::{collections::BTreeMap, num::NonZeroUsize};

use num_bigint::BigUint;
use num_traits::{One, ToPrimitive};

use super::MatrixCalcError;

/// A positive extent: a fixed integer times a commutative monomial in named sizes.
#[derive(Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct Dimension {
    fixed: BigUint,
    factors: Vec<String>,
}

/// Rows and columns of a real matrix expression.
#[derive(Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct Shape {
    pub rows: Dimension,
    pub cols: Dimension,
}

impl Dimension {
    pub fn known(size: NonZeroUsize) -> Self {
        Self {
            fixed: size.get().into(),
            factors: Vec::new(),
        }
    }

    pub fn one() -> Self {
        Self::known(NonZeroUsize::MIN)
    }

    pub fn named(name: impl Into<String>) -> Self {
        Self {
            fixed: BigUint::one(),
            factors: vec![name.into()],
        }
    }

    pub fn product(&self, rhs: &Self) -> Self {
        let mut factors = self.factors.clone();
        factors.extend_from_slice(&rhs.factors);
        factors.sort_unstable();
        Self {
            fixed: &self.fixed * &rhs.fixed,
            factors,
        }
    }

    /// The fixed coefficient and named factors of this extent, with multiplicity.
    pub fn monomial(&self) -> (&BigUint, impl ExactSizeIterator<Item = &str> + '_) {
        (&self.fixed, self.factors.iter().map(String::as_str))
    }

    /// Evaluates this extent with checked machine-size multiplication.
    pub fn realize(
        &self,
        sizes: &BTreeMap<String, NonZeroUsize>,
    ) -> Result<usize, MatrixCalcError> {
        let fixed = self
            .fixed
            .to_usize()
            .ok_or(MatrixCalcError::DimensionOverflow)?;
        self.factors.iter().try_fold(fixed, |acc, name| {
            let size = sizes
                .get(name)
                .ok_or_else(|| MatrixCalcError::UnboundDimension(name.clone()))?;
            acc.checked_mul(size.get())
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
