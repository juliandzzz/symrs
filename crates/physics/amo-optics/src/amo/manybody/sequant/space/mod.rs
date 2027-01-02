//! Direct sums of mutually orthogonal sectors and indexed local orbital bases.

use std::collections::BTreeSet;

use super::Orbital;

/// Atomic summands. Different sectors are orthogonal; `Custom` allows arbitrary
/// further partitions (including spin-resolved or symmetry-resolved orbitals).
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Sector {
    InactiveOccupied,
    ActiveOccupied,
    ActiveVirtual,
    InactiveVirtual,
    /// Complementary auxiliary basis orbitals, orthogonal to the orbital basis set.
    Cabs,
    Custom(Orbital, String),
    /// An independent fitting (e.g. Coulomb-metric RI) index, not a fermion.
    Auxiliary(String),
}

/// A finite union of disjoint sectors, with no machine-word limit on their number.
#[derive(Clone, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub struct Space(pub BTreeSet<Sector>);

/// Basis identity is the family *and* the ordered tuple of protoindices.
/// Distinct tuples in a common sector have an overlap, not a Kronecker delta.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Basis {
    Molecular,
    Pno,
    /// Projected atomic orbitals are nonorthogonal even within a domain.
    Pao,
    Local(String),
}

/// A tensor axis, optionally local to a slice of other axes. Dependencies form
/// a DAG and can reference other local axes. They need not be explicit slots.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Axis {
    pub space: Space,
    pub basis: Basis,
    pub parents: Vec<usize>,
}

impl Space {
    #[must_use]
    pub fn occupied() -> Self {
        Self::from([Sector::InactiveOccupied, Sector::ActiveOccupied])
    }

    /// Virtual orbitals in the orbital basis set (OBS), excluding the CABS.
    #[must_use]
    pub fn virtuals() -> Self {
        Self::from([Sector::ActiveVirtual, Sector::InactiveVirtual])
    }

    #[must_use]
    pub fn active() -> Self {
        Self::from([Sector::ActiveOccupied, Sector::ActiveVirtual])
    }

    #[must_use]
    pub fn inactive() -> Self {
        Self::from([Sector::InactiveOccupied, Sector::InactiveVirtual])
    }

    /// Orbital resolution of the identity for F12: OBS ⊕ CABS.
    #[must_use]
    pub fn ri() -> Self {
        Self::occupied()
            .union(&Self::virtuals())
            .union(&Self::from([Sector::Cabs]))
    }

    #[must_use]
    pub fn union(&self, other: &Self) -> Self {
        Self(&self.0 | &other.0)
    }

    #[must_use]
    pub fn intersection(&self, other: &Self) -> Self {
        Self(&self.0 & &other.0)
    }
}

impl<const N: usize> From<[Sector; N]> for Space {
    fn from(sectors: [Sector; N]) -> Self {
        Self(sectors.into())
    }
}

impl Sector {
    pub(super) fn orbital(&self) -> Option<Orbital> {
        match self {
            Self::InactiveOccupied | Self::ActiveOccupied => Some(Orbital::Occupied),
            Self::InactiveVirtual | Self::ActiveVirtual | Self::Cabs => Some(Orbital::Virtual),
            Self::Custom(orbital, _) => Some(*orbital),
            Self::Auxiliary(_) => None,
        }
    }
}

impl From<Space> for Axis {
    fn from(space: Space) -> Self {
        Self {
            space,
            basis: Basis::Molecular,
            parents: Vec::new(),
        }
    }
}
