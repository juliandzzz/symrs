//! Finite graded left modules, validated by the mod-2 Adem identities.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigUint;
use num_traits::{One, Zero};
use symrs_core::{BudgetExceeded, WorkGuard};

use crate::{Result, TopologyError};

use super::{adem_product, support};

/// One coefficient of a positive square acting on an ordered homogeneous basis.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SquareAction {
    pub square: usize,
    pub source: usize,
    pub target: usize,
}

/// A finite integer-graded left module over the mod-2 Steenrod algebra.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SteenrodModule {
    degrees: Vec<i32>,
    squares: BTreeMap<(usize, usize), BigUint>,
}

impl SteenrodModule {
    /// Constructs a module from the basis degrees and sparse coefficients of positive squares.
    /// Missing terms are zero, repeated terms cancel over F₂, and `Sq⁰` is the identity.
    ///
    /// # Errors
    /// Returns [`TopologyError::InvalidSteenrodModule`] if a term has invalid basis
    /// indices or degree, specifies `Sq⁰`, or if the resulting action violates an Adem relation.
    /// Returns [`TopologyError::AdemValidationLimit`] when the sum of squared relation
    /// degrees over potentially nonzero source/degree pairs exceeds 1,000,000.
    pub fn from_square_actions(
        degrees: Vec<i32>,
        actions: impl IntoIterator<Item = SquareAction>,
    ) -> Result<Self> {
        let mut squares = BTreeMap::<_, BigUint>::new();
        for SquareAction {
            square,
            source,
            target,
        } in actions
        {
            let (Some(&from), Some(&to)) = (degrees.get(source), degrees.get(target)) else {
                return Err(TopologyError::InvalidSteenrodModule);
            };
            if square == 0 || usize::try_from(i64::from(to) - i64::from(from)) != Ok(square) {
                return Err(TopologyError::InvalidSteenrodModule);
            }
            let image = squares.entry((source, square)).or_default();
            image.set_bit(target as u64, !image.bit(target as u64));
        }
        squares.retain(|_, image| !image.is_zero());
        let module = Self { degrees, squares };
        module.check_adem()?;
        Ok(module)
    }

    /// The augmentation module F₂ in degree zero.
    #[must_use]
    pub fn sphere() -> Self {
        Self {
            degrees: vec![0],
            squares: BTreeMap::new(),
        }
    }

    /// Reduced cohomology of the stable cofiber of η: two cells in degrees 0 and 2
    /// with `Sq²` carrying the bottom cell to the top cell.
    #[must_use]
    pub fn c_eta() -> Self {
        Self {
            degrees: vec![0, 2],
            squares: BTreeMap::from([((0, 2), BigUint::from(2u8))]),
        }
    }

    /// Basis degrees in the order used by [`SquareAction`].
    #[must_use]
    pub fn degrees(&self) -> &[i32] {
        &self.degrees
    }

    pub(super) fn is_sphere(&self) -> bool {
        self.degrees == [0]
    }

    pub(super) fn positive_images(&self, t: i32) -> impl Iterator<Item = &BigUint> {
        self.squares.values().filter(move |image| {
            let target = support(image.iter_u64_digits())
                .next()
                .expect("nonzero square image");
            self.degrees[target] == t
        })
    }

    pub(super) fn act(&self, word: &[usize], source: usize) -> BigUint {
        word.iter()
            .rev()
            .fold(BigUint::one() << source, |vector, &square| {
                let mut image = BigUint::zero();
                for index in support(vector.iter_u64_digits()) {
                    if let Some(column) = self.squares.get(&(index, square)) {
                        image ^= column;
                    }
                }
                image
            })
    }

    fn check_adem(&self) -> Result<()> {
        for (source, degree) in self.relation_degrees()? {
            for a in 1..degree {
                symrs_core::check_cancelled()?;
                let b = degree - a;
                if a / 2 >= b {
                    break;
                }
                let mut residual = self.act(&[a, b], source);
                for word in adem_product(&[a], &[b]) {
                    residual ^= self.act(&word, source);
                }
                if !residual.is_zero() {
                    return Err(TopologyError::InvalidSteenrodModule);
                }
            }
        }
        Ok(())
    }

    fn relation_degrees(&self) -> Result<BTreeSet<(usize, usize)>> {
        // A degree d admits fewer than d relations, each with at most d terms.
        // Charge before reduction, independently of any later Adams truncation.
        const LIMIT: usize = 1_000_000;
        let mut work = WorkGuard::with_limit(Some(LIMIT));
        let mut degrees = BTreeSet::new();
        let mut include = |source, degree: usize| -> Result<()> {
            if degrees.insert((source, degree)) {
                work.charge(degree.saturating_mul(degree))
                    .map_err(|error| match error {
                        BudgetExceeded::Cancelled(error) => TopologyError::Cancelled(error),
                        BudgetExceeded::Exhausted { limit } => {
                            TopologyError::AdemValidationLimit { limit }
                        }
                        BudgetExceeded::Overflow => TopologyError::SizeOverflow,
                    })?;
            }
            Ok(())
        };
        // Each Adem relation is supported on squares and two-square composites.
        for (&(source, first), image) in &self.squares {
            include(source, first)?;
            for intermediate in support(image.iter_u64_digits()) {
                let following = self
                    .squares
                    .range((intermediate, 1)..=(intermediate, usize::MAX));
                for (&(_, second), _) in following {
                    include(source, first + second)?;
                }
            }
        }
        Ok(degrees)
    }
}
