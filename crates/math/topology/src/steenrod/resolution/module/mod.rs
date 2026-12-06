//! Finite graded left modules, validated by the mod-2 Adem identities.

use std::collections::{BTreeMap, BTreeSet};

use crate::{Result, TopologyError};

use super::{adem_product, f2::Bits};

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
    squares: BTreeMap<(usize, usize), Bits>,
}

impl SteenrodModule {
    /// Constructs a module from the basis degrees and sparse coefficients of positive squares.
    /// Missing terms are zero, repeated terms cancel over F₂, and `Sq⁰` is the identity.
    ///
    /// # Errors
    /// Returns [`TopologyError::InvalidSteenrodModule`] if a term has invalid basis
    /// indices or degree, specifies `Sq⁰`, or if the resulting action violates an Adem relation.
    pub fn from_square_actions(
        degrees: Vec<i32>,
        actions: impl IntoIterator<Item = SquareAction>,
    ) -> Result<Self> {
        let mut squares = BTreeMap::<_, Bits>::new();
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
            squares.entry((source, square)).or_default().toggle(target);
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
            squares: BTreeMap::from([((0, 2), Bits::unit(1))]),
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

    pub(super) fn positive_images(&self, t: i32) -> impl Iterator<Item = &Bits> {
        self.squares.values().filter(move |image| {
            let target = image.ones().next().expect("nonzero square image");
            self.degrees[target] == t
        })
    }

    pub(super) fn act(&self, word: &[usize], source: usize) -> Bits {
        word.iter()
            .rev()
            .fold(Bits::unit(source), |vector, &square| {
                let mut image = Bits::default();
                for index in vector.ones() {
                    if let Some(column) = self.squares.get(&(index, square)) {
                        image.add(column);
                    }
                }
                image
            })
    }

    fn check_adem(&self) -> Result<()> {
        for degree in self.relation_degrees() {
            for a in 1..degree {
                let b = degree - a;
                if a / 2 >= b {
                    break;
                }
                let right = adem_product(&[a], &[b]);
                for source in 0..self.degrees.len() {
                    let mut residual = self.act(&[a, b], source);
                    for word in &right {
                        residual.add(&self.act(word, source));
                    }
                    if !residual.is_zero() {
                        return Err(TopologyError::InvalidSteenrodModule);
                    }
                }
            }
        }
        Ok(())
    }

    fn relation_degrees(&self) -> BTreeSet<usize> {
        // Each Adem relation is supported on squares and two-square composites.
        let mut degrees = BTreeSet::new();
        for (&(_, first), image) in &self.squares {
            degrees.insert(first);
            for intermediate in image.ones() {
                let following = self
                    .squares
                    .range((intermediate, 1)..=(intermediate, usize::MAX));
                degrees.extend(following.map(|(&(_, second), _)| first + second));
            }
        }
        degrees
    }
}
