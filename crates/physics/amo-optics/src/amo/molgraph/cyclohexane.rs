//! Cyclohexane substitution on a planar hexagonal ring-face schema.

use symrs::math::{
    Permutation,
    combinatorics::polya::{CycleIndex, PolyaLimits},
    group_theory::BsgsGroup,
};

use super::Result;

const RING_SIZE: usize = 6;
const SLOTS: usize = 2 * RING_SIZE;

/// The proper rotation action on cyclohexane substituent face slots.
///
/// Atom `i` has slots `2*i` (up) and `2*i+1` (down). The planar reference
/// hexagon models relative face configurations, not the chair conformation.
/// A rotation about the normal cycles vertices and preserves faces; a half
/// turn about an in-plane symmetry axis reverses vertex order and swaps faces.
/// Together they give the order-12 proper dihedral action.
///
/// Global up/down inversion at fixed vertices is an improper operation, so
/// mirror images are not identified unless a proper operation relates them.
/// Chair flips preserve up/down labels and do not enter this action.
#[derive(Debug)]
pub struct CyclohexaneFaces {
    group: BsgsGroup,
}

impl Default for CyclohexaneFaces {
    fn default() -> Self {
        let rotation = slot_permutation(|vertex| (vertex + 1) % RING_SIZE, false);
        let half_turn = slot_permutation(|vertex| (RING_SIZE - vertex) % RING_SIZE, true);
        let group = BsgsGroup::new(SLOTS, &[rotation, half_turn])
            .expect("generators act on the twelve face slots");
        Self { group }
    }
}

impl CyclohexaneFaces {
    /// Returns the proper symmetry group acting on the twelve face slots.
    pub const fn group(&self) -> &BsgsGroup {
        &self.group
    }

    /// Counts face-resolved substitution patterns via the Pólya cycle index.
    pub fn cycle_index(&self, limits: PolyaLimits) -> Result<CycleIndex> {
        Ok(CycleIndex::from_group(&self.group, limits)?)
    }

    /// Returns the lexicographically least coloring in the proper-rotation orbit.
    ///
    /// Use one color for hydrogen and other colors for each distinct substituent.
    pub fn orbit_representative<T: Copy + Ord>(&self, coloring: &[T; SLOTS]) -> Result<[T; SLOTS]> {
        let representative = self
            .group
            .elements(12)?
            .iter()
            .map(|p| std::array::from_fn(|i| coloring[p.images()[i]]))
            .min()
            .expect("group contains the identity");
        Ok(representative)
    }

    /// Reflects the coloring in the ring plane without moving the vertices.
    pub fn mirror<T: Copy>(coloring: &[T; SLOTS]) -> [T; SLOTS] {
        std::array::from_fn(|slot| coloring[slot ^ 1])
    }
}

fn slot_permutation(vertices: impl Fn(usize) -> usize, flip_faces: bool) -> Permutation {
    let images: Vec<_> = (0..SLOTS)
        .map(|slot| 2 * vertices(slot / 2) + ((slot % 2) ^ usize::from(flip_faces)))
        .collect();
    Permutation::new(images).expect("rigid operations permute the face slots")
}
