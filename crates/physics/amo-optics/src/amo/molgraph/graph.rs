//! Labeled simple molecular graphs with explicitly represented atoms.

use std::num::NonZeroU16;

use super::{MolGraphError, Result};

/// An atom label. Isotope mass number and formal charge participate in symmetry.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Atom {
    atomic_number: u8,
    isotope: Option<NonZeroU16>,
    formal_charge: i8,
}

impl Atom {
    /// Creates a neutral atom without a specified isotope.
    pub const fn new(atomic_number: u8) -> Result<Self> {
        if atomic_number == 0 || atomic_number > 118 {
            return Err(MolGraphError::InvalidAtomicNumber(atomic_number));
        }
        Ok(Self {
            atomic_number,
            isotope: None,
            formal_charge: 0,
        })
    }

    #[must_use]
    pub const fn with_isotope(mut self, mass_number: NonZeroU16) -> Self {
        self.isotope = Some(mass_number);
        self
    }

    #[must_use]
    pub const fn with_formal_charge(mut self, charge: i8) -> Self {
        self.formal_charge = charge;
        self
    }

    pub const fn atomic_number(self) -> u8 {
        self.atomic_number
    }
    pub const fn isotope(self) -> Option<NonZeroU16> {
        self.isotope
    }
    pub const fn formal_charge(self) -> i8 {
        self.formal_charge
    }
}

/// A constitutional bond label; aromatic and alternating single/double labels differ.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum BondOrder {
    Single,
    Double,
    Triple,
    Aromatic,
}

/// An undirected bond, ordered by endpoint index independently of input order.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Bond {
    endpoints: [usize; 2],
    order: BondOrder,
}

impl Bond {
    /// Describes a bond. Endpoint validity is checked by [`MolecularGraph::new`].
    pub const fn new(a: usize, b: usize, order: BondOrder) -> Self {
        let endpoints = if a <= b { [a, b] } else { [b, a] };
        Self { endpoints, order }
    }

    pub const fn endpoints(self) -> [usize; 2] {
        self.endpoints
    }
    pub const fn order(self) -> BondOrder {
        self.order
    }
}

/// An immutable atom- and bond-labeled graph, with zero-based atom indices.
///
/// No implicit hydrogen, aromaticity, valence, or geometry is inferred. Use
/// explicit hydrogens when specifying stereocenters. Disconnected graphs are
/// allowed; algorithms requiring connectivity check it at their boundary.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MolecularGraph {
    atoms: Vec<Atom>,
    neighbors: Vec<Vec<(usize, BondOrder)>>,
}

impl MolecularGraph {
    /// Creates a simple graph and rejects repeated, self, and out-of-range bonds.
    pub fn new(atoms: Vec<Atom>, bonds: impl IntoIterator<Item = Bond>) -> Result<Self> {
        let mut graph = Self {
            neighbors: vec![Vec::new(); atoms.len()],
            atoms,
        };
        for bond in bonds {
            let [a, b] = bond.endpoints;
            graph.check_atom(a)?;
            graph.check_atom(b)?;
            if a == b {
                return Err(MolGraphError::SelfBond(a));
            }
            graph.neighbors[a].push((b, bond.order));
            graph.neighbors[b].push((a, bond.order));
        }
        for (a, neighbors) in graph.neighbors.iter_mut().enumerate() {
            neighbors.sort_unstable();
            if let Some(pair) = neighbors.windows(2).find(|p| p[0].0 == p[1].0) {
                return Err(MolGraphError::DuplicateBond(a, pair[0].0));
            }
        }
        Ok(graph)
    }

    pub fn order(&self) -> usize {
        self.atoms.len()
    }
    /// Returns the label of one atom, without exposing graph storage.
    pub fn atom(&self, index: usize) -> Result<Atom> {
        self.check_atom(index)?;
        Ok(self.atoms[index])
    }

    pub(super) fn labels(&self) -> impl ExactSizeIterator<Item = Atom> + '_ {
        self.atoms.iter().copied()
    }

    pub fn bonds(&self) -> impl Iterator<Item = Bond> + '_ {
        self.neighbors
            .iter()
            .enumerate()
            .flat_map(|(a, neighbors)| {
                neighbors
                    .iter()
                    .filter(move |&&(b, _)| a < b)
                    .map(move |&(b, order)| Bond::new(a, b, order))
            })
    }

    /// Returns the bond order, if any, between the specified indices.
    pub fn bond_order(&self, a: usize, b: usize) -> Option<BondOrder> {
        let neighbors = self.neighbors.get(a)?;
        neighbors
            .binary_search_by_key(&b, |&(atom, _)| atom)
            .ok()
            .map(|index| neighbors[index].1)
    }

    pub(super) fn neighbors(&self, index: usize) -> &[(usize, BondOrder)] {
        &self.neighbors[index]
    }

    pub(super) fn check_atom(&self, index: usize) -> Result<()> {
        if index >= self.order() {
            return Err(MolGraphError::UnknownAtom {
                index,
                order: self.order(),
            });
        }
        Ok(())
    }
}
