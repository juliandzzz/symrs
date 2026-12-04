//! Exact strong-coupling expansion of the half-filled, single-band Hubbard model.
//!
//! Write the Hamiltonian as `U D + t V`, with uniform `U > 0`, doublon count `D`,
//! and hopping `V = −Σ wᵢⱼ (c†ᵢσ cⱼσ + c†ⱼσ cᵢσ)` for real rational bond weights.
//! Let `P` project onto one electron per site, `Q = I − P`, `A = Q V P`, `B = Q V Q`,
//! and `R = (D|Q)⁻¹`. The canonical Hermitian Schrieffer–Wolff coefficients, after
//! factoring out `t²/U`, `t³/U²`, and `t⁴/U³`, are
//!
//! ```text
//! H₂ = −A† R A
//! H₃ = A† R B R A
//! H₄ = −A† R B R B R A + ½{A† R² A, A† R A}.
//! ```
//!
//! To obtain the folded term, set `λ = t/U` and write the perturbed subspace as
//! the graph of `X: P → Q`. Its invariance gives
//! `λ A + (D|Q + λ B) X = X λ A† X`. Iterating yields
//! `X = −λ R A + λ² R B R A + λ³ (−R B R B R A + R² A A† R A) + …`.
//! Conjugating `λ A† X` by `(I + X† X)^(1/2)` gives the canonical Hermitian block
//! and symmetrizes the fold. Here `R A = A` (one doublon after the first hop),
//! so the fold is exactly `H₂²`. This is a formal expansion, not a convergence
//! or finite-`t/U` error guarantee.
//!
//! # Spin exchange on a dimer and an isolated square
//!
//! Let `Pᵢⱼ` swap two spins and set `Δᵢⱼ = Sᵢ·Sⱼ − ¼ I = (Pᵢⱼ − I)/2`.
//! A dimer has a triplet at zero and the singlet energy
//! `(U − sqrt(U² + 16 w² t²))/2`. Hence its exchange is
//! `(4 w² t²/U − 16 w⁴ t⁴/U³) Δᵢⱼ`. A two-bond path `i–j–k` adds
//! `4 wᵢⱼ² wⱼₖ² Δᵢₖ` at fourth order after the fold.
//!
//! For the product of all four weights around a square, charge conservation
//! forces one of the two orientations. For each orientation, choosing which
//! sites replace their original particles partitions the directed edges into
//! chains of hops that must be ordered within each chain. Intermediate doublon
//! counts are `(1,d,1)`, with `d=2` when the first two edges are opposite.
//! The weighted order counts (with weight `1/d`) are `1, 4, 10, 20` for a
//! cyclic permutation on `1, 2, 3, 4` selected sites: one order for a single
//! chain, `4` or `2+4/2` for two chains, half the full count for three chains
//! sign and the negative resolvent sign yields
//! `−8I + 8ΣP₂ − 10Σ(P₃+P₃⁻¹) + 20(P₄+P₄⁻¹)` including both orientations.
//! For spin ½ the three-site antisymmetrizer vanishes, giving
//! `P₃+P₃⁻¹ = ΣP₂ − I` on each triple.
//! Thus the four-bond coefficient is `20(P₄+P₄⁻¹−2I) − 12Σᵢ<ⱼ(Pᵢⱼ−I)`.
//!
//! Expanding the swaps into spin products, the isolated square with unit
//! `+4 Δᵢⱼ`, and `80 (Q₄ − I/16)`, where
//! `Q₄ = (S₀·S₁)(S₂·S₃) + (S₀·S₃)(S₁·S₂) − (S₀·S₂)(S₁·S₃)`.
//! In particular, `20` is the cyclic-permutation coefficient, not the
//! four-spin-product coefficient.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use rayon::prelude::*;
use thiserror::Error;

/// Sparse spin-basis coefficients of the half-filled effective Hamiltonian.
/// Site `i` has spin down exactly when bit `i` of the basis index is set.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HubbardExpansion {
    columns: Vec<[SpinColumn; 3]>,
}

/// Hopping order and its associated energy factor.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HubbardOrder {
    /// The coefficient of `t²/U`.
    Second,
    /// The coefficient of `t³/U²` (zero for real hopping at half filling).
    Third,
    /// The coefficient of `t⁴/U³`, including folded terms.
    Fourth,
}

/// Invalid finite-cluster input to [`half_filled_hubbard`].
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum HubbardError {
    #[error("expected 1 to {MAX_SITES} Hubbard sites, got {sites}")]
    SiteCount { sites: usize },
    #[error("bond ({left}, {right}) must join distinct sites in 0..{sites}")]
    InvalidBond {
        left: usize,
        right: usize,
        sites: usize,
    },
    #[error("undirected bond ({left}, {right}) appears more than once")]
    DuplicateBond { left: usize, right: usize },
    #[error("bond ({left}, {right}) has a zero hopping-weight denominator")]
    InvalidWeight { left: usize, right: usize },
}

/// Block diagonalizes the half-filled Hubbard Hamiltonian through fourth order.
///
/// Each tuple `(i, j, w)` specifies one undirected bond of dimensionless weight
/// `w`; isolated sites, zero weights, and negative weights are allowed. The
/// zero- and first-order spin blocks are zero. The third-order block also
/// vanishes: the transformation `cᵢ↑ → c†ᵢ↓, cᵢ↓ → −c†ᵢ↑` is scalar on the
/// singly occupied block and maps `V` to `−V` while preserving `D` at half filling.
///
/// # Errors
/// Rejects clusters outside `1..=8` sites (this enumerates `2^sites` spin
/// columns), endpoints outside the cluster, self-loops, duplicate bonds, and
/// hopping weights with a zero denominator.
pub fn half_filled_hubbard(
    sites: usize,
    bonds: &[(usize, usize, BigRational)],
) -> Result<HubbardExpansion, HubbardError> {
    let hops = directed_hops(sites, bonds)?;
    let basis = 0..(1 << sites);
    let expand = |ket| irreducible_column(sites, ket, &hops);
    let mut columns: Vec<_> = if parallel_columns(basis.len()) {
        basis.into_par_iter().map(expand).collect()
    } else {
        basis.map(expand).collect()
    };
    add_folded_terms(&mut columns);
    Ok(HubbardExpansion { columns })
}

impl HubbardExpansion {
    /// Dimension of the spin block (`2^sites`).
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.columns.len()
    }

    /// Nonzero `(bra, coefficient)` entries for `ket`, sorted by bra index.
    /// Returns `None` for a ket outside the spin basis.
    pub fn column(
        &self,
        order: HubbardOrder,
        ket: usize,
    ) -> Option<impl ExactSizeIterator<Item = (usize, &BigRational)>> {
        let column = &self.columns.get(ket)?[order.index()];
        Some(column.iter().map(|(&bra, value)| (bra, value)))
    }

    /// Exact entry `⟨bra|H_order|ket⟩`. A missing sparse entry is zero.
    /// Returns `None` for an invalid index.
    #[must_use]
    pub fn matrix_element(
        &self,
        order: HubbardOrder,
        bra: usize,
        ket: usize,
    ) -> Option<BigRational> {
        if bra >= self.dimension() {
            return None;
        }
        let column = &self.columns.get(ket)?[order.index()];
        Some(
            column
                .get(&bra)
                .map_or_else(BigRational::zero, Clone::clone),
        )
    }
}

const MAX_SITES: usize = 8;
const PARALLEL_COLUMNS: usize = 64;

type SpinColumn = BTreeMap<usize, BigRational>;
type FockColumn = BTreeMap<FockState, BigRational>;

fn parallel_columns(dimension: usize) -> bool {
    dimension >= PARALLEL_COLUMNS
}

impl HubbardOrder {
    fn index(self) -> usize {
        match self {
            Self::Second => 0,
            Self::Third => 1,
            Self::Fourth => 2,
        }
    }
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
struct FockState(usize);

struct Hop<'a> {
    source: usize,
    target: usize,
    between: usize,
    weight: &'a BigRational,
}

fn directed_hops(
    sites: usize,
    bonds: &[(usize, usize, BigRational)],
) -> Result<Vec<Hop<'_>>, HubbardError> {
    if !(1..=MAX_SITES).contains(&sites) {
        return Err(HubbardError::SiteCount { sites });
    }
    let mut seen = BTreeSet::new();
    let mut hops = Vec::new();
    for &(left, right, ref weight) in bonds {
        if left >= sites || right >= sites || left == right {
            return Err(HubbardError::InvalidBond { left, right, sites });
        }
        let (left, right) = (left.min(right), left.max(right));
        if !seen.insert((left, right)) {
            return Err(HubbardError::DuplicateBond { left, right });
        }
        if weight.denom().is_zero() {
            return Err(HubbardError::InvalidWeight { left, right });
        }
        if !weight.is_zero() {
            for spin in 0..2 {
                let from = 1 << (2 * left + spin);
                let to = 1 << (2 * right + spin);
                let between = to - 2 * from;
                hops.push(Hop {
                    source: from,
                    target: to,
                    between,
                    weight,
                });
                hops.push(Hop {
                    source: to,
                    target: from,
                    between,
                    weight,
                });
            }
        }
    }
    Ok(hops)
}

fn irreducible_column(sites: usize, ket: usize, hops: &[Hop<'_>]) -> [SpinColumn; 3] {
    // First hop lands in Q with D = 1; each subsequent propagation folds in R
    // only for Q arrivals, so the irreducible walks cannot revisit P early.
    let initial = FockColumn::from([(FockState::from_down_spins(sites, ket), BigRational::one())]);
    let mut frontier = propagate(&initial, hops);
    let mut columns = std::array::from_fn(|_| SpinColumn::default());
    for (depth, column) in columns.iter_mut().enumerate() {
        let arrivals = propagate(&frontier, hops);
        frontier.clear();
        for (state, amplitude) in arrivals {
            match state.doublons() {
                0 => {
                    let value = if depth == HubbardOrder::Third.index() {
                        amplitude
                    } else {
                        -amplitude
                    };
                    column.insert(state.down_spins(sites), value);
                }
                count if depth != HubbardOrder::Fourth.index() => {
                    frontier.insert(state, amplitude / BigInt::from(count));
                }
                _ => {}
            }
        }
    }
    columns
}

fn propagate(frontier: &FockColumn, hops: &[Hop<'_>]) -> FockColumn {
    let mut arrivals = FockColumn::new();
    for (&state, amplitude) in frontier {
        for hop in hops {
            if let Some((next, fock_positive)) = state.apply(hop) {
                let contribution = amplitude * hop.weight;
                let total = arrivals.entry(next).or_default();
                if fock_positive {
                    *total -= contribution;
                } else {
                    *total += contribution;
                }
            }
        }
    }
    arrivals.retain(|_, amplitude| !amplitude.is_zero());
    arrivals
}

impl FockState {
    fn from_down_spins(sites: usize, down_spins: usize) -> Self {
        Self((0..sites).fold(0, |state, site| {
            let spin = (down_spins >> site) & 1;
            state | (1 << (2 * site + spin))
        }))
    }

    fn doublons(self) -> u32 {
        // The alternating mask 0b0101… selects the up orbital of every site.
        const UP_ORBITALS: usize = usize::MAX / 3;
        (self.0 & (self.0 >> 1) & UP_ORBITALS).count_ones()
    }

    fn down_spins(self, sites: usize) -> usize {
        (0..sites).fold(0, |spins, site| {
            spins | (((self.0 >> (2 * site + 1)) & 1) << site)
        })
    }

    fn apply(self, hop: &Hop<'_>) -> Option<(Self, bool)> {
        let toggle = hop.source | hop.target;
        if self.0 & toggle != hop.source {
            return None;
        }
        // c†_target c_source crosses exactly the occupied orbitals strictly
        // between its endpoints in the site-major (up, down) Fock ordering.
        let fock_positive = (self.0 & hop.between).count_ones().is_multiple_of(2);
        Some((Self(self.0 ^ toggle), fock_positive))
    }
}

fn add_folded_terms(columns: &mut [[SpinColumn; 3]]) {
    let (second, fourth): (Vec<_>, Vec<_>) = columns
        .iter_mut()
        .map(|[second, _, fourth]| (&*second, fourth))
        .unzip();
    let fold_column = |(ket, target): (usize, &mut SpinColumn)| {
        for (&intermediate, right) in second[ket] {
            for (&bra, left) in second[intermediate] {
                *target.entry(bra).or_default() += left * right;
            }
        }
        target.retain(|_, coefficient| !coefficient.is_zero());
    };
    if parallel_columns(fourth.len()) {
        fourth.into_par_iter().enumerate().for_each(fold_column);
    } else {
        fourth.into_iter().enumerate().for_each(fold_column);
    }
}

#[cfg(test)]
#[path = "hubbard_tests.rs"]
mod tests;
