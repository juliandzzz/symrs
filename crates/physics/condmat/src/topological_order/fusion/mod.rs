//! Exact fusion rings and multiplicity-free fusion categories.

pub mod catalog;
mod dimensions;
mod exact_expr;
pub(super) mod field;
mod gauge;
mod pentagon;
mod solve;

use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};

use num_bigint::BigUint;
use num_traits::Zero;
use symrs::Expr;

use crate::topological_order::error::{Result, TopologicalOrderError, TopologicalOrderLimits};

pub use catalog::{
    double_semion_category, fibonacci_category, fibonacci_ring, ising_category, ising_ring,
    rep_s3_category, rep_s3_ring, su2_k_category, su2_k_ring, toric_code_category, vec_s3_category,
    zn_category, zn_fusion_ring, zn_twisted_category,
};
pub(super) use exact_expr::algebraic_phase_argument;
pub use exact_expr::{expr_conj, expr_is_zero, expr_simplify};
pub(crate) use exact_expr::{expr_zero_status, phase_argument};
pub use gauge::{GaugeEquivalenceResult, VertexGauge};
pub use pentagon::{PentagonReport, PentagonResidual, UnitarityReport, UnitarityResidual};
pub use solve::{PentagonSolveOptions, solve_pentagon, solve_pentagon_with_options};

/// An associative based ring with distinguished vacuum `0` and a dual involution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusionRing {
    labels: Vec<String>,
    duals: Vec<usize>,
    rules: Vec<Vec<Vec<(usize, usize)>>>,
}

impl FusionRing {
    /// Validates a dense tensor indexed as `rules[a][b][c] = N_ab^c`.
    pub fn new(
        labels: Vec<String>,
        duals: Vec<usize>,
        rules: Vec<Vec<Vec<usize>>>,
    ) -> Result<Self> {
        Self::with_limits(labels, duals, rules, TopologicalOrderLimits::default())
    }

    /// Validates a dense fusion tensor subject to the supplied rank limit.
    pub fn with_limits(
        labels: Vec<String>,
        duals: Vec<usize>,
        rules: Vec<Vec<Vec<usize>>>,
        limits: TopologicalOrderLimits,
    ) -> Result<Self> {
        let rank = labels.len();
        if rank == 0 {
            return Err(TopologicalOrderError::EmptyObjects);
        }
        if rank > limits.max_rank {
            return Err(TopologicalOrderError::LimitExceeded {
                resource: "max_rank",
                limit: limits.max_rank,
            });
        }
        let mut unique = BTreeSet::new();
        for label in &labels {
            if label.is_empty() {
                return Err(TopologicalOrderError::FusionViolation {
                    detail: "empty simple-object label".into(),
                });
            }
            if !unique.insert(label) {
                return Err(TopologicalOrderError::DuplicateObjectLabel(label.clone()));
            }
        }
        validate_duals(&duals, rank)?;
        if rules.len() != rank
            || rules
                .iter()
                .any(|row| row.len() != rank || row.iter().any(|cell| cell.len() != rank))
        {
            return Err(TopologicalOrderError::FusionViolation {
                detail: format!("expected a {rank} × {rank} × {rank} fusion tensor"),
            });
        }
        let rules = rules
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|cell| {
                        cell.into_iter()
                            .enumerate()
                            .filter(|&(_, n)| n != 0)
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let ring = Self {
            labels,
            duals,
            rules,
        };
        ring.validate_local_axioms()?;
        ring.validate_associativity()?;
        Ok(ring)
    }

    /// Constructs a ring from the dense tensor `n_abc`.
    pub fn from_tensor(
        labels: Vec<String>,
        duals: Vec<usize>,
        n_abc: Vec<Vec<Vec<usize>>>,
    ) -> Result<Self> {
        Self::new(labels, duals, n_abc)
    }

    /// Constructs a ring from `n_abc` using an explicit rank limit.
    pub fn from_tensor_with_limits(
        labels: Vec<String>,
        duals: Vec<usize>,
        n_abc: Vec<Vec<Vec<usize>>>,
        limits: TopologicalOrderLimits,
    ) -> Result<Self> {
        Self::with_limits(labels, duals, n_abc, limits)
    }

    /// Number of simple objects.
    pub fn rank(&self) -> usize {
        self.labels.len()
    }

    /// Labels in object-index order.
    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    /// Label of object `a`. Panics for an out-of-range index.
    pub fn label(&self, a: usize) -> &str {
        &self.labels[a]
    }

    /// Index of the named object, if present.
    pub fn index_of(&self, label: &str) -> Option<usize> {
        self.labels.iter().position(|candidate| candidate == label)
    }

    /// Index of the tensor unit.
    pub const fn vacuum(&self) -> usize {
        0
    }

    /// Dual index of `a`. Panics for an out-of-range index.
    pub fn dual(&self, a: usize) -> usize {
        self.duals[a]
    }

    /// Whether `a` equals its dual. Panics for an out-of-range index.
    pub fn is_self_dual(&self, a: usize) -> bool {
        self.dual(a) == a
    }

    /// Whether tensor products commute at the level of the ring.
    pub fn is_commutative(&self) -> bool {
        (0..self.rank()).all(|a| (0..a).all(|b| self.rules[a][b] == self.rules[b][a]))
    }

    /// Whether each fusion multiplicity is zero or one.
    pub fn is_multiplicity_free(&self) -> bool {
        self.require_multiplicity_free().is_ok()
    }

    /// Whether all simple objects are invertible.
    pub fn is_pointed(&self) -> bool {
        (0..self.rank()).all(|a| self.rules[a][self.dual(a)].as_slice() == [(0, 1)])
    }

    /// Whether the invertible simple objects form an Abelian group comprising the whole ring.
    pub fn is_abelian(&self) -> bool {
        self.is_pointed() && self.is_commutative()
    }

    /// The multiplicity of `c` in `a ⊗ b`. Panics for an out-of-range index.
    pub fn n(&self, a: usize, b: usize, c: usize) -> usize {
        assert!(c < self.rank(), "output index {c} out of range");
        let cell = &self.rules[a][b];
        cell.binary_search_by_key(&c, |&(output, _)| output)
            .map_or(0, |index| cell[index].1)
    }

    /// Nonzero `(output, multiplicity)` pairs in object order. Panics for invalid inputs.
    pub fn fuse(&self, a: usize, b: usize) -> Vec<(usize, usize)> {
        self.rules[a][b].clone()
    }

    /// Fusion matrix `N_a`, with row `b` and column `c`. Panics for an invalid index.
    pub fn fusion_matrix(&self, a: usize) -> Vec<Vec<usize>> {
        self.rules[a]
            .iter()
            .map(|cell| {
                let mut row = vec![0; self.rank()];
                for &(c, multiplicity) in cell {
                    row[c] = multiplicity;
                }
                row
            })
            .collect()
    }

    /// Triples `(a, b, c)` with positive fusion multiplicity.
    pub fn admissible_triples(&self) -> Vec<(usize, usize, usize)> {
        self.products().map(|(a, b, c, _)| (a, b, c)).collect()
    }

    /// Left and right intermediates in the two bracketings of `a ⊗ b ⊗ c → d`.
    /// Both vertices of a channel must have multiplicity one. Panics for invalid indices.
    pub fn admissible_f_channels(
        &self,
        a: usize,
        b: usize,
        c: usize,
        d: usize,
    ) -> (Vec<usize>, Vec<usize>) {
        assert!(
            [a, b, c, d].iter().all(|&x| x < self.rank()),
            "F-block object index out of range"
        );
        let left = self.rules[a][b]
            .iter()
            .filter_map(|&(e, n)| (n == 1 && self.n(e, c, d) == 1).then_some(e))
            .collect();
        let right = self.rules[b][c]
            .iter()
            .filter_map(|&(f, n)| (n == 1 && self.n(a, f, d) == 1).then_some(f))
            .collect();
        (left, right)
    }
    pub(super) fn check_object(&self, index: usize) -> Result<()> {
        if index < self.rank() {
            Ok(())
        } else {
            Err(TopologicalOrderError::InvalidObjectIndex {
                index,
                rank: self.rank(),
            })
        }
    }

    fn products(&self) -> impl Iterator<Item = (usize, usize, usize, usize)> + '_ {
        self.rules.iter().enumerate().flat_map(|(a, row)| {
            row.iter()
                .enumerate()
                .flat_map(move |(b, cell)| cell.iter().map(move |&(c, n)| (a, b, c, n)))
        })
    }

    fn outputs(&self, a: usize, b: usize) -> impl Iterator<Item = usize> + '_ {
        self.rules[a][b].iter().map(|&(c, _)| c)
    }

    fn require_multiplicity_free(&self) -> Result<()> {
        if let Some((a, b, c, multiplicity)) = self.products().find(|&(_, _, _, n)| n > 1) {
            return Err(TopologicalOrderError::MultiplicityUnsupported {
                a,
                b,
                c,
                multiplicity,
            });
        }
        Ok(())
    }

    fn validate_local_axioms(&self) -> Result<()> {
        for a in 0..self.rank() {
            if self.rules[0][a].as_slice() != [(a, 1)] || self.rules[a][0].as_slice() != [(a, 1)] {
                return Err(TopologicalOrderError::InvalidVacuum {
                    detail: format!("unit law fails on object {a}"),
                });
            }
        }
        for a in 0..self.rank() {
            for b in 0..self.rank() {
                if self.n(a, b, 0) != usize::from(b == self.dual(a)) {
                    return Err(TopologicalOrderError::InvalidDual {
                        detail: format!("vacuum multiplicity N({a}, {b} → 0) fails rigidity"),
                    });
                }
            }
        }
        for (a, b, c, n) in self.products() {
            if self.n(self.dual(a), c, b) != n || self.n(c, self.dual(b), a) != n {
                return Err(TopologicalOrderError::FusionViolation {
                    detail: format!("Frobenius reciprocity fails at ({a}, {b}, {c})"),
                });
            }
        }
        Ok(())
    }

    fn validate_associativity(&self) -> Result<()> {
        let rank = self.rank();
        let mut left = vec![BigUint::zero(); rank];
        let mut right = left.clone();
        for a in 1..rank {
            for b in 1..rank {
                for c in 1..rank {
                    for &(e, ab) in &self.rules[a][b] {
                        for &(d, ec) in &self.rules[e][c] {
                            left[d] += (ab as u128) * (ec as u128);
                        }
                    }
                    for &(f, bc) in &self.rules[b][c] {
                        for &(d, af) in &self.rules[a][f] {
                            right[d] += (bc as u128) * (af as u128);
                        }
                    }
                    if let Some(d) = left.iter().zip(&right).position(|(l, r)| l != r) {
                        return Err(TopologicalOrderError::FusionViolation {
                            detail: format!("associativity fails at ({a}, {b}, {c} → {d})"),
                        });
                    }
                    left.iter_mut().chain(&mut right).for_each(Zero::set_zero);
                }
            }
        }
        Ok(())
    }
}

fn validate_duals(duals: &[usize], rank: usize) -> Result<()> {
    if duals.len() != rank || duals.first() != Some(&0) {
        return Err(TopologicalOrderError::InvalidDual {
            detail: "expected one dual per object with dual(0) = 0".into(),
        });
    }
    for (a, &dual) in duals.iter().enumerate() {
        if duals.get(dual) != Some(&a) {
            return Err(TopologicalOrderError::InvalidDual {
                detail: format!("dual({a}) = {dual} is not part of an involution"),
            });
        }
    }
    Ok(())
}

/// Index of `[F_d^{abc}]_{ef}` with left channel `e` and right channel `f`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FSymbolKey {
    pub a: usize,
    pub b: usize,
    pub c: usize,
    pub d: usize,
    pub e: usize,
    pub f: usize,
}

impl FSymbolKey {
    fn has_vacuum_input(self) -> bool {
        [self.a, self.b, self.c].contains(&0)
    }

    fn is_admissible(self, ring: &FusionRing) -> bool {
        [self.a, self.b, self.c, self.d, self.e, self.f]
            .iter()
            .all(|&a| a < ring.rank())
            && ring.n(self.a, self.b, self.e) == 1
            && ring.n(self.e, self.c, self.d) == 1
            && ring.n(self.b, self.c, self.f) == 1
            && ring.n(self.a, self.f, self.d) == 1
    }
}

/// Exact F-symbols. The tensor-unit entries may be left implicit on input.
pub type FSymbols = BTreeMap<FSymbolKey, Expr>;

/// A block of the associator. Rows are left channels; columns are right channels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FMatrix {
    left: Vec<usize>,
    right: Vec<usize>,
    entries: Vec<Vec<Expr>>,
}

impl FMatrix {
    /// Left bracketing channels (row labels).
    pub fn left_channels(&self) -> &[usize] {
        &self.left
    }

    /// Right bracketing channels (column labels).
    pub fn right_channels(&self) -> &[usize] {
        &self.right
    }

    /// Matrix entries in channel order.
    pub fn entries(&self) -> &[Vec<Expr>] {
        &self.entries
    }
}

/// A multiplicity-free fusion ring equipped with a triangle-normalized associator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusionCategory {
    ring: FusionRing,
    f_symbols: FSymbols,
}

impl FusionCategory {
    /// Validates channel support, completeness and unit normalization.
    /// Omitted admissible vacuum-input entries are filled with one. Use
    /// [`Self::new_verified`] to also check invertibility and the pentagon.
    pub fn new(ring: FusionRing, mut f_symbols: FSymbols) -> Result<Self> {
        ring.require_multiplicity_free()?;
        if let Some(key) = f_symbols.keys().find(|&&key| !key.is_admissible(&ring)) {
            return Err(TopologicalOrderError::InvalidFSymbol {
                detail: format!("inadmissible index {key:?}"),
            });
        }
        for [a, b, c, d] in external_blocks(ring.rank()) {
            let (left, right) = ring.admissible_f_channels(a, b, c, d);
            for e in left {
                for &f in &right {
                    let key = FSymbolKey { a, b, c, d, e, f };
                    if let Entry::Vacant(entry) = f_symbols.entry(key) {
                        if !key.has_vacuum_input() {
                            return Err(TopologicalOrderError::InvalidFSymbol {
                                detail: format!("missing associator entry {key:?}"),
                            });
                        }
                        entry.insert(Expr::integer(1));
                    }
                }
            }
        }
        let category = Self { ring, f_symbols };
        if !category.verify_triangle()? {
            return Err(TopologicalOrderError::InvalidFSymbol {
                detail: "triangle normalization failed".into(),
            });
        }
        Ok(category)
    }

    /// Also certifies every pentagon and the invertibility of each block.
    /// Unitarity is a separate condition, available via [`Self::verify_unitarity`].
    pub fn new_verified(ring: FusionRing, f_symbols: FSymbols) -> Result<Self> {
        let category = Self::new(ring, f_symbols)?;
        category.verify_invertibility()?;
        let report = category.verify_pentagon()?;
        if let Some(first) = report.residuals().first() {
            return Err(TopologicalOrderError::InvalidFSymbol {
                detail: format!(
                    "pentagon fails at {:?}: {}",
                    first.indices(),
                    first.residual()
                ),
            });
        }
        Ok(category)
    }

    /// Fusion ring of simple-object isomorphism classes.
    pub fn ring(&self) -> &FusionRing {
        &self.ring
    }

    /// Exact associator coefficient; zero for any inadmissible channel.
    pub fn f_symbol(&self, a: usize, b: usize, c: usize, d: usize, e: usize, f: usize) -> Expr {
        self.coefficient(FSymbolKey { a, b, c, d, e, f })
    }

    /// Retrieves a block with channels listed in object order. Unreachable outputs give an empty block.
    pub fn f_matrix(&self, a: usize, b: usize, c: usize, d: usize) -> Result<FMatrix> {
        for object in [a, b, c, d] {
            self.ring.check_object(object)?;
        }
        Ok(self.block([a, b, c, d]))
    }

    /// Checks that every associator with a vacuum input equals one.
    pub fn verify_triangle(&self) -> Result<bool> {
        for (key, value) in &self.f_symbols {
            if key.has_vacuum_input() {
                field::entry_nodes(value)?;
                if !expr_is_zero(&(value - Expr::integer(1))) {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// `d_a [F_a^{aaa}]_{00}` for self-dual objects; zero for non-self-dual objects.
    /// This is the unitary pivotal convention.
    pub fn frobenius_schur_indicator(&self, a: usize) -> Result<Expr> {
        self.ring.check_object(a)?;
        if !self.ring.is_self_dual(a) {
            return Ok(Expr::integer(0));
        }
        let dimension = self.ring.object_dimension(a)?;
        Ok(expr_simplify(
            &(dimension * self.f_symbol(a, a, a, a, 0, 0)),
        ))
    }

    /// Applies a nonzero trivalent basis rescaling, with omitted factors equal to one.
    pub fn apply_gauge(&self, gauge: &VertexGauge) -> Result<Self> {
        gauge::apply(self, gauge)
    }

    /// Solves for a gauge matching the other category at the same object indices.
    pub fn check_gauge_equivalence(&self, other: &Self) -> Result<GaugeEquivalenceResult> {
        gauge::compare(self, other)
    }

    fn coefficient(&self, key: FSymbolKey) -> Expr {
        self.f_symbols
            .get(&key)
            .cloned()
            .unwrap_or_else(|| Expr::integer(0))
    }

    fn block(&self, [a, b, c, d]: [usize; 4]) -> FMatrix {
        let (left, right) = self.ring.admissible_f_channels(a, b, c, d);
        let entries = left
            .iter()
            .map(|&e| {
                right
                    .iter()
                    .map(|&f| self.f_symbol(a, b, c, d, e, f))
                    .collect()
            })
            .collect();
        FMatrix {
            left,
            right,
            entries,
        }
    }
}

fn external_blocks(rank: usize) -> impl Iterator<Item = [usize; 4]> {
    (0..rank).flat_map(move |a| {
        (0..rank)
            .flat_map(move |b| (0..rank).flat_map(move |c| (0..rank).map(move |d| [a, b, c, d])))
    })
}

#[cfg(test)]
mod tests;
