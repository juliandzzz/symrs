//! Certified local stereochemistry and its signed permutation action.

use std::collections::BTreeMap;

use num_bigint::BigUint;
use num_traits::{One, Zero};

use super::{BondOrder, MolGraphError, MolecularGraph, MolecularSymmetry, Result};

/// An ordered reference frame for a tetrahedral carbon or a carbon–carbon alkene.
///
/// All atoms, including any hydrogens, must be explicit. The parity of the
/// reference order matters; these are not CIP priority assignments.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Stereocenter {
    /// The order of the four ligands defines the handedness frame.
    Tetrahedral { atom: usize, ligands: [usize; 4] },
    /// The first ligand at each endpoint defines the reference for same-side geometry.
    Alkene {
        endpoints: [usize; 2],
        ligands: [[usize; 2]; 2],
    },
}

/// The orientation of a center relative to its supplied ligand frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StereoConfiguration {
    /// The reference handedness, or same-side geometry for the two reference alkene ligands.
    Reference,
    /// The opposite handedness, or opposite-side geometry for the reference alkene ligands.
    Inverted,
}

/// Independently assignable stereocenters certified by the constitutional graph.
///
/// Only neutral carbon centers with acyclic local connectivity and
/// constitutionally distinct ligands are admitted. This counts graph
/// stereoisomers, not conformations or geometry-dependent constraints; it
/// deliberately rejects ring-bound and pseudoasymmetric centers.
#[derive(Debug)]
pub struct Stereochemistry {
    centers: Vec<Stereocenter>,
    actions: Vec<Vec<(usize, bool)>>,
}

/// Certifies the specified stereocenters and induces the signed action of
/// the subgroup preserving them as a set. No centers are inferred.
///
/// Tetrahedral centers have four single-bonded ligands. Alkene centers have
/// a carbon–carbon double bond and two single-bonded ligands at each end.
/// Every involved bond must be a bridge. A graph automorphism fixing the
/// center (both endpoints individually for alkenes) must fix its ligands.
pub fn stereochemistry(
    symmetry: &MolecularSymmetry<'_>,
    centers: Vec<Stereocenter>,
) -> Result<Stereochemistry> {
    let mut lookup = BTreeMap::new();
    for (i, &center) in centers.iter().enumerate() {
        center.check_geometry(symmetry.graph())?;
        if lookup.insert(center.key(), i).is_some() {
            return Err(MolGraphError::DuplicateSite(center.atom()));
        }
    }
    let mut actions = Vec::new();
    for permutation in symmetry.elements()? {
        let images = permutation.images();
        for &center in &centers {
            center.check_distinguishability(images)?;
        }
        let action = centers
            .iter()
            .map(|&center| {
                let moved = center.relabel(images);
                let &target = lookup.get(&moved.key())?;
                Some((target, moved.reversed_from(centers[target])))
            })
            .collect::<Option<Vec<_>>>();
        actions.extend(action);
    }
    actions.sort_unstable();
    actions.dedup();
    Ok(Stereochemistry { centers, actions })
}

impl Stereochemistry {
    /// Returns the orientation frames in configuration-vector order.
    pub fn centers(&self) -> &[Stereocenter] {
        &self.centers
    }

    /// Counts orientation assignments modulo signed automorphisms. Enantiomers
    /// count separately unless the molecular graph action identifies them.
    pub fn count_stereoisomers(&self) -> BigUint {
        let sum: BigUint = self
            .actions
            .iter()
            .map(|action| fixed_configurations(action))
            .sum();
        sum / self.actions.len()
    }

    /// Tests whether two assignments represent the same stereoisomer.
    pub fn equivalent(
        &self,
        left: &[StereoConfiguration],
        right: &[StereoConfiguration],
    ) -> Result<bool> {
        let expected = self.centers.len();
        for actual in [left.len(), right.len()] {
            if actual != expected {
                return Err(MolGraphError::ConfigurationSize { expected, actual });
            }
        }
        Ok(self.actions.iter().any(|action| {
            action
                .iter()
                .enumerate()
                .all(|(source, &(target, reversed))| (left[source] != right[target]) == reversed)
        }))
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum CenterKey {
    Atom(usize),
    DoubleBond([usize; 2]),
}

impl Stereocenter {
    fn check_geometry(self, graph: &MolecularGraph) -> Result<()> {
        match self {
            Self::Tetrahedral { atom, ligands } => {
                self.check_carbon(graph, atom)?;
                self.check_ligands(graph, atom, None, ligands)
            }
            Self::Alkene {
                endpoints: [a, b],
                ligands: [left, right],
            } => {
                self.check_carbon(graph, a)?;
                self.check_carbon(graph, b)?;
                if graph.bond_order(a, b) != Some(BondOrder::Double) || !is_bridge(graph, a, b) {
                    return Err(self
                        .uncertified("alkene endpoints must share a double bond outside a ring"));
                }
                self.check_ligands(graph, a, Some(b), left)?;
                self.check_ligands(graph, b, Some(a), right)
            }
        }
    }

    fn check_carbon(self, graph: &MolecularGraph, index: usize) -> Result<()> {
        let atom = graph.atom(index)?;
        if atom.atomic_number() != 6 || atom.formal_charge() != 0 {
            return Err(self.uncertified("center must be neutral carbon"));
        }
        Ok(())
    }

    fn check_ligands<const N: usize>(
        self,
        graph: &MolecularGraph,
        atom: usize,
        other_endpoint: Option<usize>,
        mut ligands: [usize; N],
    ) -> Result<()> {
        for &ligand in &ligands {
            graph.check_atom(ligand)?;
        }
        ligands.sort_unstable();
        let expected = ligands
            .into_iter()
            .map(|ligand| (ligand, BondOrder::Single));
        let actual = graph
            .neighbors(atom)
            .iter()
            .copied()
            .filter(|&(neighbor, _)| Some(neighbor) != other_endpoint);
        if !actual.eq(expected)
            || !ligands
                .into_iter()
                .all(|ligand| is_bridge(graph, atom, ligand))
        {
            return Err(self.uncertified(
                "ligands must list all distinct single-bonded neighbors outside rings",
            ));
        }
        Ok(())
    }

    fn check_distinguishability(self, images: &[usize]) -> Result<()> {
        let moved = self.relabel(images);
        let exchanges_ligands = match (self, moved) {
            (Self::Tetrahedral { atom: a, .. }, Self::Tetrahedral { atom: b, .. }) => {
                a == b && self != moved
            }
            (Self::Alkene { endpoints: a, .. }, Self::Alkene { endpoints: b, .. }) => {
                a == b && self != moved
            }
            _ => unreachable!("relabeling preserves the center kind"),
        };
        if exchanges_ligands {
            return Err(self.uncertified("a constitutional symmetry exchanges two ligands"));
        }
        Ok(())
    }

    fn key(self) -> CenterKey {
        match self {
            Self::Tetrahedral { atom, .. } => CenterKey::Atom(atom),
            Self::Alkene { mut endpoints, .. } => {
                endpoints.sort_unstable();
                CenterKey::DoubleBond(endpoints)
            }
        }
    }

    fn relabel(self, images: &[usize]) -> Self {
        match self {
            Self::Tetrahedral { atom, ligands } => Self::Tetrahedral {
                atom: images[atom],
                ligands: ligands.map(|ligand| images[ligand]),
            },
            Self::Alkene { endpoints, ligands } => Self::Alkene {
                endpoints: endpoints.map(|atom| images[atom]),
                ligands: ligands.map(|pair| pair.map(|ligand| images[ligand])),
            },
        }
    }

    fn reversed_from(self, target: Self) -> bool {
        match (self, target) {
            (Self::Tetrahedral { ligands: a, .. }, Self::Tetrahedral { ligands: b, .. }) => {
                let indices = a.map(|atom| {
                    b.iter()
                        .position(|&ligand| ligand == atom)
                        .expect("frames are for the same center")
                });
                let inversions = indices
                    .iter()
                    .enumerate()
                    .map(|(i, index)| {
                        indices[..i]
                            .iter()
                            .filter(|&earlier| earlier > index)
                            .count()
                    })
                    .sum::<usize>();
                inversions % 2 == 1
            }
            (
                Self::Alkene {
                    endpoints: a,
                    ligands: mut frames,
                },
                Self::Alkene {
                    endpoints: b,
                    ligands: target,
                },
            ) => {
                if a != b {
                    frames.swap(0, 1);
                }
                (frames[0] != target[0]) ^ (frames[1] != target[1])
            }
            _ => unreachable!("center keys distinguish center kinds"),
        }
    }

    const fn atom(self) -> usize {
        match self {
            Self::Tetrahedral { atom, .. } => atom,
            Self::Alkene { endpoints, .. } => endpoints[0],
        }
    }

    const fn uncertified(self, reason: &'static str) -> MolGraphError {
        MolGraphError::UncertifiedStereocenter {
            site: self.atom(),
            reason,
        }
    }
}

fn fixed_configurations(action: &[(usize, bool)]) -> BigUint {
    let mut seen = vec![false; action.len()];
    let mut cycles = 0;
    for start in 0..action.len() {
        if seen[start] {
            continue;
        }
        cycles += 1;
        let mut vertex = start;
        let mut reversed = false;
        while !std::mem::replace(&mut seen[vertex], true) {
            let (target, flip) = action[vertex];
            reversed ^= flip;
            vertex = target;
        }
        if reversed {
            return BigUint::zero();
        }
    }
    BigUint::one() << cycles
}

fn is_bridge(graph: &MolecularGraph, source: usize, target: usize) -> bool {
    let mut seen = vec![false; graph.order()];
    seen[source] = true;
    let mut stack = vec![source];
    while let Some(vertex) = stack.pop() {
        for &(neighbor, _) in graph.neighbors(vertex) {
            if vertex == source && neighbor == target {
                continue;
            }
            if neighbor == target {
                return false;
            }
            if !std::mem::replace(&mut seen[neighbor], true) {
                stack.push(neighbor);
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_cycles_contribute_nothing_when_parity_is_odd() {
        assert_eq!(
            fixed_configurations(&[(1, true), (0, false)]),
            BigUint::zero()
        );
        assert_eq!(fixed_configurations(&[(1, true), (0, true)]), 2u8.into());
    }
}
