//! Integral lattice rotations, finite point groups, and the 32 crystal classes.

use std::array::from_fn;
use std::collections::BTreeSet;

use num_bigint::BigInt;
use num_traits::{One, Signed};

use super::{RationalVector, SymmetryError};

/// An automorphism of the direct lattice in fractional coordinates.
///
/// The integer entries are unbounded and the determinant is ±1. Individual
/// lattice automorphisms need not have finite order; [`PointGroup`] certifies
/// that a set generates a finite crystallographic group.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Rotation([[BigInt; 3]; 3]);

/// A finite subgroup of GL(3, Z).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PointGroup {
    rotations: BTreeSet<Rotation>,
}

/// The 32 crystallographic point-group types in Schoenflies notation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CrystalPointGroup {
    C1,
    Ci,
    C2,
    Cs,
    C2h,
    D2,
    C2v,
    D2h,
    C4,
    S4,
    C4h,
    D4,
    C4v,
    D2d,
    D4h,
    C3,
    C3i,
    D3,
    C3v,
    D3d,
    C6,
    C3h,
    C6h,
    D6,
    C6v,
    D3h,
    D6h,
    T,
    Th,
    O,
    Td,
    Oh,
}

impl Rotation {
    /// Constructs an integral, unimodular lattice automorphism.
    ///
    /// # Errors
    /// Returns [`SymmetryError::NonUnimodular`] for determinants other than ±1.
    pub fn new<T: Into<BigInt>>(entries: [[T; 3]; 3]) -> Result<Self, SymmetryError> {
        let rotation = Self::from_entries(entries);
        if rotation.determinant().abs() != BigInt::one() {
            return Err(SymmetryError::NonUnimodular);
        }
        Ok(rotation)
    }

    #[must_use]
    pub fn identity() -> Self {
        Self::from_entries(IDENTITY)
    }

    /// The matrix acting on direct-lattice column vectors.
    #[must_use]
    pub fn matrix(&self) -> &[[BigInt; 3]; 3] {
        &self.0
    }

    #[must_use]
    pub fn is_proper(&self) -> bool {
        self.determinant().is_one()
    }

    /// Composition applies `rhs` first.
    #[must_use]
    pub fn multiply(&self, rhs: &Self) -> Self {
        Self(from_fn(|i| {
            from_fn(|j| (0..3).map(|k| &self.0[i][k] * &rhs.0[k][j]).sum())
        }))
    }

    #[must_use]
    pub fn inverse(&self) -> Self {
        let det = self.determinant();
        Self(from_fn(|i| from_fn(|j| &det * cofactor(&self.0, j, i))))
    }

    /// Finite linear order, or `None` for an infinite-order automorphism.
    #[must_use]
    pub fn order(&self) -> Option<usize> {
        let identity = Self::identity();
        let mut power = identity.clone();
        (1..=6).find(|_| {
            power = power.multiply(self);
            power == identity
        })
    }

    fn from_entries<T: Into<BigInt>>(entries: [[T; 3]; 3]) -> Self {
        Self(entries.map(|row| row.map(Into::into)))
    }

    fn determinant(&self) -> BigInt {
        (0..3)
            .map(|j| &self.0[0][j] * cofactor(&self.0, 0, j))
            .sum()
    }

    pub(super) fn act(&self, vector: &RationalVector) -> RationalVector {
        self.0
            .each_ref()
            .map(|row| row.iter().zip(vector).map(|(entry, x)| x * entry).sum())
    }

    pub(super) fn reciprocal_action(&self, vector: &RationalVector) -> RationalVector {
        let inverse = self.inverse();
        from_fn(|j| (0..3).map(|i| &vector[i] * &inverse.0[i][j]).sum())
    }

    pub(super) fn trace(&self) -> BigInt {
        (0..3).map(|i| &self.0[i][i]).sum()
    }
}

impl PointGroup {
    /// Enumerates the exact closure of generators, with no choice of metric needed.
    ///
    /// # Errors
    /// Returns [`SymmetryError::InfinitePointGroup`] if the generators do not
    /// generate a finite subgroup. Every finite subgroup of GL(3, Z) has at most
    /// 48 elements.
    pub fn generated_by(generators: &[Rotation]) -> Result<Self, SymmetryError> {
        let identity = Rotation::identity();
        let mut rotations = BTreeSet::from([identity.clone()]);
        let mut pending = vec![identity];
        while let Some(rotation) = pending.pop() {
            for generator in generators {
                let product = rotation.multiply(generator);
                if rotations.insert(product.clone()) {
                    if rotations.len() > 48 || product.order().is_none() {
                        return Err(SymmetryError::InfinitePointGroup);
                    }
                    pending.push(product);
                }
            }
        }
        Ok(Self { rotations })
    }

    pub fn rotations(&self) -> impl ExactSizeIterator<Item = &Rotation> {
        self.rotations.iter()
    }
}

impl CrystalPointGroup {
    pub const ALL: [Self; 32] = {
        use CrystalPointGroup::*;
        [
            C1, Ci, C2, Cs, C2h, D2, C2v, D2h, C4, S4, C4h, D4, C4v, D2d, D4h, C3, C3i, D3, C3v,
            D3d, C6, C3h, C6h, D6, C6v, D3h, D6h, T, Th, O, Td, Oh,
        ]
    };

    /// The short Hermann–Mauguin symbol.
    #[must_use]
    pub const fn symbol(self) -> &'static str {
        use CrystalPointGroup::*;
        match self {
            C1 => "1",
            Ci => "-1",
            C2 => "2",
            Cs => "m",
            C2h => "2/m",
            D2 => "222",
            C2v => "mm2",
            D2h => "mmm",
            C4 => "4",
            S4 => "-4",
            C4h => "4/m",
            D4 => "422",
            C4v => "4mm",
            D2d => "-42m",
            D4h => "4/mmm",
            C3 => "3",
            C3i => "-3",
            D3 => "32",
            C3v => "3m",
            D3d => "-3m",
            C6 => "6",
            C3h => "-6",
            C6h => "6/m",
            D6 => "622",
            C6v => "6mm",
            D3h => "-6m2",
            D6h => "6/mmm",
            T => "23",
            Th => "m-3",
            O => "432",
            Td => "-43m",
            Oh => "m-3m",
        }
    }

    /// Integral generators in representative primitive bases (hexagonal axes
    /// for the trigonal and hexagonal classes).
    #[must_use]
    pub fn generators(self) -> Vec<Rotation> {
        use CrystalPointGroup::*;
        let matrices: &[_] = match self {
            C1 => &[],
            Ci => &[INVERSION],
            C2 => &[C2_Z],
            Cs => &[MIRROR_Z],
            C2h => &[C2_Z, INVERSION],
            D2 => &[C2_Z, C2_X],
            C2v => &[C2_Z, MIRROR_Y],
            D2h => &[C2_Z, C2_X, INVERSION],
            C4 => &[C4_Z],
            S4 => &[negated(C4_Z)],
            C4h => &[C4_Z, INVERSION],
            D4 => &[C4_Z, C2_X],
            C4v => &[C4_Z, MIRROR_Y],
            D2d => &[negated(C4_Z), C2_X],
            D4h => &[C4_Z, C2_X, INVERSION],
            C3 => &[HEX_C3],
            C3i => &[HEX_C3, INVERSION],
            D3 => &[HEX_C3, HEX_C2],
            C3v => &[HEX_C3, HEX_MIRROR],
            D3d => &[HEX_C3, HEX_C2, INVERSION],
            C6 => &[HEX_C6],
            C3h => &[negated(HEX_C6)],
            C6h => &[HEX_C6, INVERSION],
            D6 => &[HEX_C6, HEX_C2],
            C6v => &[HEX_C6, HEX_MIRROR],
            D3h => &[HEX_C3, negated(HEX_C2), MIRROR_Z],
            D6h => &[HEX_C6, HEX_C2, INVERSION],
            T => &[CUBIC_C3, C2_Z],
            Th => &[CUBIC_C3, C2_Z, INVERSION],
            O => &[CUBIC_C3, C4_Z],
            Td => &[CUBIC_C3, C2_Z, DIAGONAL_MIRROR],
            Oh => &[CUBIC_C3, C4_Z, INVERSION],
        };
        matrices
            .iter()
            .copied()
            .map(Rotation::from_entries)
            .collect()
    }

    #[must_use]
    pub fn group(self) -> PointGroup {
        PointGroup::generated_by(&self.generators())
            .expect("crystal class generators have finite closure")
    }
}

fn cofactor(matrix: &[[BigInt; 3]; 3], row: usize, column: usize) -> BigInt {
    let r = (row + 1) % 3;
    let s = (row + 2) % 3;
    let u = (column + 1) % 3;
    let v = (column + 2) % 3;
    &matrix[r][u] * &matrix[s][v] - &matrix[r][v] * &matrix[s][u]
}

type CatalogMatrix = [[i8; 3]; 3];
const IDENTITY: CatalogMatrix = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const INVERSION: CatalogMatrix = negated(IDENTITY);
const C2_X: CatalogMatrix = [[1, 0, 0], [0, -1, 0], [0, 0, -1]];
const C2_Z: CatalogMatrix = [[-1, 0, 0], [0, -1, 0], [0, 0, 1]];
const MIRROR_Z: CatalogMatrix = negated(C2_Z);
const MIRROR_Y: CatalogMatrix = [[1, 0, 0], [0, -1, 0], [0, 0, 1]];
const C4_Z: CatalogMatrix = [[0, -1, 0], [1, 0, 0], [0, 0, 1]];
const HEX_C6: CatalogMatrix = [[1, -1, 0], [1, 0, 0], [0, 0, 1]];
const HEX_C3: CatalogMatrix = [[0, -1, 0], [1, -1, 0], [0, 0, 1]];
const HEX_C2: CatalogMatrix = [[1, -1, 0], [0, -1, 0], [0, 0, -1]];
const HEX_MIRROR: CatalogMatrix = [[1, -1, 0], [0, -1, 0], [0, 0, 1]];
const CUBIC_C3: CatalogMatrix = [[0, 0, 1], [1, 0, 0], [0, 1, 0]];
const DIAGONAL_MIRROR: CatalogMatrix = [[0, 1, 0], [1, 0, 0], [0, 0, 1]];

const fn negated([[a, b, c], [d, e, f], [g, h, i]]: CatalogMatrix) -> CatalogMatrix {
    [[-a, -b, -c], [-d, -e, -f], [-g, -h, -i]]
}
