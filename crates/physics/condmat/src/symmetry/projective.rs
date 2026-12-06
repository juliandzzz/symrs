//! Exact factor systems of rational-momentum magnetic little co-groups.

use num_rational::BigRational;
use num_traits::{Signed, Zero};

use super::{
    MagneticGroup, RationalVector, Seitz, SpinDoubleCover, SpinSign, SymmetryError, mod_one,
    normalize_vector,
};

/// The intrinsic action of rotations and time reversal on spin.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Spin {
    /// No rotation sign; time reversal squares to +1.
    Spinless,
    /// The axial SU(2) double cover; time reversal squares to −1.
    Half,
}

/// Magnetic little co-group and its normalized, antiunitary-twisted factor system.
///
/// Takes one Seitz representative per little co-group element and uses the
/// canonical spin section of the full spatial projection when spinful. A factor
/// phase is encoded as rational turns `f`, meaning `exp(2πi f)`.
#[derive(Clone, Debug)]
pub struct ProjectiveLittleGroup {
    momentum: RationalVector,
    representatives: Vec<Seitz>,
    table: Vec<Vec<Product>>,
}

impl ProjectiveLittleGroup {
    /// Keeps exactly those elements sending `k` to itself modulo Z³.
    ///
    /// # Errors
    /// Returns [`SymmetryError::ZeroDenominator`] for a malformed rational.
    pub fn new(
        group: &MagneticGroup,
        momentum: RationalVector,
        spin: Spin,
    ) -> Result<Self, SymmetryError> {
        let momentum = normalize_vector(momentum)?.map(mod_one);
        let representatives: Vec<_> = group
            .operations()
            .iter()
            .filter(|op| op.fixes_momentum(&momentum))
            .cloned()
            .collect();
        let cover = (spin == Spin::Half).then(|| SpinDoubleCover::new(group.point_group()));
        let table = build_table(&representatives, &momentum, cover.as_ref());
        Ok(Self {
            momentum,
            representatives,
            table,
        })
    }

    #[must_use]
    pub fn momentum(&self) -> &RationalVector {
        &self.momentum
    }

    /// Representatives indexed by the product table, with the identity at index zero.
    #[must_use]
    pub fn representatives(&self) -> &[Seitz] {
        &self.representatives
    }

    /// Returns `(gh, f(g,h))` for `U_g U_h = exp(2πi f(g,h)) U_gh`, with the
    /// right operand applied first. Phase turns are in `[0, 1)`.
    /// Returns `None` for an out-of-range index.
    #[must_use]
    pub fn multiply(&self, left: usize, right: usize) -> Option<(usize, &BigRational)> {
        let product = self.table.get(left)?.get(right)?;
        Some((product.index, &product.turns))
    }

    /// Checks normalization, associativity, and the exact twisted cocycle
    /// identity `f(g,h) + f(gh,j) = (−1)^anti(g) f(h,j) + f(g,hj)` mod 1.
    #[must_use]
    pub fn verify_twisted_cocycle(&self) -> bool {
        for (g, row) in self.table.iter().enumerate() {
            if self.table[0][g].index != g
                || row[0].index != g
                || !self.table[0][g].turns.is_zero()
                || !row[0].turns.is_zero()
            {
                return false;
            }
            let anti = self.representatives[g].is_antiunitary();
            for (h, gh) in row.iter().enumerate() {
                for (j, hj) in self.table[h].iter().enumerate() {
                    let gh_j = &self.table[gh.index][j];
                    let g_hj = &row[hj.index];
                    let diff = &gh.turns + &gh_j.turns - &g_hj.turns;
                    let diff = if anti {
                        diff + &hj.turns
                    } else {
                        diff - &hj.turns
                    };
                    if gh_j.index != g_hj.index || !diff.is_integer() {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Whether this antiunitary squares to −I on the Bloch fiber, forcing
    /// Kramers degeneracy in a Hamiltonian preserving the symmetry.
    /// An invalid index or square outside the identity coset gives `false`.
    #[must_use]
    pub fn certifies_kramers(&self, index: usize) -> bool {
        self.representatives
            .get(index)
            .is_some_and(Seitz::is_antiunitary)
            && self.table[index][index].index == 0
            && self.table[index][index].turns == half_turn()
    }

    /// Whether two unitary elements commute in the little co-group but
    /// anticommute on the Bloch fiber, forcing even-dimensional symmetry-
    /// preserving energy eigenspaces. Invalid indices give `false`.
    #[must_use]
    pub fn certifies_anticommuting_pair(&self, left: usize, right: usize) -> bool {
        if ![left, right].into_iter().all(|index| {
            self.representatives
                .get(index)
                .is_some_and(|op| !op.is_antiunitary())
        }) {
            return false;
        }
        let forward = &self.table[left][right];
        let reverse = &self.table[right][left];
        forward.index == reverse.index && (&forward.turns - &reverse.turns).abs() == half_turn()
    }

    /// Certifies energy-eigenspace dimension divisible by four at this `k`.
    ///
    /// The unitary `splitter` is an involution up to a scalar and anticommutes
    /// with the unitary `exchange`. The antiunitary `kramers` squares to −I
    /// and preserves each of the splitter's two eigenspaces after the splitter
    /// is normalized to square to +I. The exchange identifies these sectors,
    /// and Kramers pairing makes each even-dimensional. This is a sufficient
    /// criterion for band sticking, not a certificate of linear dispersion.
    #[must_use]
    pub fn certifies_fourfold_sticking(
        &self,
        splitter: usize,
        exchange: usize,
        kramers: usize,
    ) -> bool {
        if !self.certifies_anticommuting_pair(splitter, exchange)
            || !self.certifies_kramers(kramers)
        {
            return false;
        }
        let square = &self.table[splitter][splitter];
        let ta = &self.table[kramers][splitter];
        let at = &self.table[splitter][kramers];
        // Removing half the square phase from A adds the full phase to TA/AT,
        // because T conjugates the normalization factor.
        square.index == 0
            && ta.index == at.index
            && (&ta.turns - &at.turns + &square.turns).is_integer()
    }
}

#[derive(Clone, Debug)]
struct Product {
    index: usize,
    turns: BigRational,
}

fn build_table(
    ops: &[Seitz],
    momentum: &RationalVector,
    cover: Option<&SpinDoubleCover>,
) -> Vec<Vec<Product>> {
    ops.iter()
        .map(|left| {
            ops.iter()
                .map(|right| {
                    let (product, carry) = left.multiply_with_carry(right);
                    let index = ops
                        .iter()
                        .position(|op| op == &product)
                        .expect("little co-group is closed");
                    let bloch_turns: BigRational =
                        momentum.iter().zip(carry).map(|(k, t)| -k * t).sum();
                    let turns =
                        if cover.is_some_and(|spin| has_negative_spin_sign(spin, left, right)) {
                            bloch_turns + half_turn()
                        } else {
                            bloch_turns
                        };
                    Product {
                        index,
                        turns: mod_one(turns),
                    }
                })
                .collect()
        })
        .collect()
}

fn has_negative_spin_sign(cover: &SpinDoubleCover, left: &Seitz, right: &Seitz) -> bool {
    let lifts = cover
        .product_sign(left.rotation(), right.rotation())
        .expect("little co-group rotations lie in the full spatial projection");
    // Spin-half time reversal commutes with SU(2) and squares to −I.
    (lifts == SpinSign::Negative) ^ (left.is_antiunitary() && right.is_antiunitary())
}

fn half_turn() -> BigRational {
    BigRational::new(1.into(), 2.into())
}
