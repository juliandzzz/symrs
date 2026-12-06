//! Exact row lattices with certified reduction, SVP, and CVP.

mod cvp;
mod enumeration;
mod fp_lll;
mod gso;

use std::num::NonZeroUsize;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use thiserror::Error;

pub use self::cvp::CvpMethod;
use self::cvp::closest_coefficients;
use self::enumeration::{Exhausted, Objective, SphereSearch};
use self::fp_lll::FloatingGso;
pub use self::gso::GramSchmidt;

/// Invalid lattice input or exhausted exact enumeration.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum LatticeError {
    /// A basis must have at least one row and one column.
    #[error("a lattice basis must have at least one row and one column")]
    EmptyBasis,
    /// An input row does not match the first row's ambient dimension.
    #[error("basis row {row} has dimension {actual}; expected {expected}")]
    RaggedBasis {
        row: usize,
        expected: usize,
        actual: usize,
    },
    /// The identified row is in the rational span of its predecessors.
    #[error("basis row {row} is linearly dependent on preceding rows")]
    DependentRow { row: usize },
    /// LLL requires a parameter strictly between one quarter and one.
    #[error("LLL delta must be a rational number strictly between 1/4 and 1")]
    InvalidDelta,
    /// The LLL step budget was exhausted before reduction finished.
    #[error("LLL reduction exhausted its {max_steps}-step budget")]
    LllStepLimitExceeded { max_steps: NonZeroUsize },
    /// BKZ requires a block size of at least two.
    #[error("BKZ block size {block_size} is smaller than two")]
    InvalidBlockSize { block_size: usize },
    /// The requested BKZ block cannot fit in the input basis.
    #[error("BKZ block size {block_size} exceeds the basis rank {rank}")]
    BlockSizeExceedsRank { block_size: usize, rank: usize },
    /// The node budget was consumed before an exact result was established.
    #[error("lattice enumeration exhausted its {max_nodes}-node budget")]
    EnumerationLimitExceeded { max_nodes: NonZeroUsize },
    /// A CVP target does not match the basis's ambient dimension.
    #[error("target has dimension {actual}; expected {expected}")]
    TargetDimension { expected: usize, actual: usize },
    /// The identified target coordinate has a zero denominator.
    #[error("target coordinate {coordinate} has a zero denominator")]
    InvalidTargetCoordinate { coordinate: usize },
}

/// Independent, nonempty integer rows in a common Euclidean ambient space.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LatticeBasis {
    rows: Vec<Vec<BigInt>>,
    gram_schmidt: GramSchmidt,
}

/// A reduced basis and its integer left transformation from the input basis.
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use]
pub struct LatticeReduction {
    basis: LatticeBasis,
    transform: Vec<Vec<BigInt>>,
}

/// An integer lattice vector with its unique row coefficients in the queried basis.
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use]
pub struct LatticePoint {
    vector: Vec<BigInt>,
    coefficients: Vec<BigInt>,
}

/// The exact LLL Lovász parameter, in the open interval `(1/4, 1)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LllDelta(BigRational);

/// Exact LLL parameter and row-visit budget.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LllOptions {
    delta: LllDelta,
    max_steps: NonZeroUsize,
}

/// Limits for exact block reduction, shared across every LLL pass and block search.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BkzOptions {
    block_size: usize,
    max_nodes: NonZeroUsize,
    lll: LllOptions,
}

/// Unimodular pre-reduction for the exact query. The default is LLL with default options.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LatticePreReduction {
    Lll(LllOptions),
    Bkz(BkzOptions),
}

/// A shortest nonzero point in the queried basis and its exact integer squared norm.
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use]
pub struct SvpCertificate {
    point: LatticePoint,
    squared_norm: BigInt,
    replay_transform: Vec<Vec<BigInt>>,
}

/// A closest point in the queried basis and its exact squared Euclidean distance to the target.
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use]
pub struct CvpCertificate {
    point: LatticePoint,
    squared_distance: BigRational,
}

impl LatticeBasis {
    /// Constructs a full-row-rank basis, which may have fewer rows than columns.
    ///
    /// # Errors
    ///
    /// Returns an error for an empty, ragged, or linearly dependent row matrix.
    pub fn new(rows: Vec<Vec<BigInt>>) -> Result<Self, LatticeError> {
        let ambient_dimension = rows.first().ok_or(LatticeError::EmptyBasis)?.len();
        if ambient_dimension == 0 {
            return Err(LatticeError::EmptyBasis);
        }
        for (row, entries) in rows.iter().enumerate() {
            if entries.len() != ambient_dimension {
                return Err(LatticeError::RaggedBasis {
                    row,
                    expected: ambient_dimension,
                    actual: entries.len(),
                });
            }
        }
        let gram_schmidt =
            GramSchmidt::compute(&rows).map_err(|row| LatticeError::DependentRow { row })?;
        Ok(Self { rows, gram_schmidt })
    }

    /// The basis rows, in the order used for Gram–Schmidt and coefficient vectors.
    pub fn rows(&self) -> &[Vec<BigInt>] {
        &self.rows
    }

    /// Number of independent rows.
    pub fn rank(&self) -> usize {
        self.rows.len()
    }

    /// Number of coordinates in each row.
    pub fn ambient_dimension(&self) -> usize {
        self.rows[0].len()
    }

    /// The exact Euclidean Gram–Schmidt decomposition of the rows.
    pub fn gram_schmidt(&self) -> &GramSchmidt {
        &self.gram_schmidt
    }

    /// Runs exact LLL with δ = 3/4 and a budget of 100,000 row visits.
    pub fn lll(&self) -> Result<LatticeReduction, LatticeError> {
        self.lll_reduce(&LllOptions::default())
    }

    /// Runs exact LLL, retaining the unimodular left transformation.
    ///
    /// # Errors
    ///
    /// Returns [`LatticeError::LllStepLimitExceeded`] without a partial result if the budget
    /// is exhausted.
    pub fn lll_reduce(&self, options: &LllOptions) -> Result<LatticeReduction, LatticeError> {
        let mut reduction = LatticeReduction::identity(self);
        let mut budget = LllStepBudget::new(options.max_steps);
        reduction.reduce_lll(&options.delta, &mut budget)?;
        Ok(reduction)
    }

    /// Checks exact size reduction and every adjacent Lovász inequality.
    pub fn is_lll_reduced(&self, delta: &LllDelta) -> bool {
        self.gram_schmidt.is_lll_reduced(delta.value())
    }

    /// Runs exact block reduction with default LLL options and a million enumeration nodes.
    ///
    /// # Errors
    /// Returns [`LatticeError::InvalidBlockSize`] if `block_size` is below two or a
    /// resource-limit error if reduction exceeds the LLL or enumeration budget.
    pub fn bkz(&self, block_size: usize) -> Result<LatticeReduction, LatticeError> {
        let options = BkzOptions::new(
            block_size,
            NonZeroUsize::new(1_000_000).unwrap(),
            LllOptions::default(),
        )?;
        self.bkz_reduce(&options)
    }

    /// Runs exact BKZ starting with LLL.
    ///
    /// On success each row is shortest in its block after projection orthogonal to the preceding
    /// rows. Trailing blocks are truncated to fit. With block size equal to the rank, the first
    /// row solves SVP in the original lattice. No partial reduction is returned on exhaustion.
    ///
    /// # Errors
    ///
    /// Returns an error if the requested block exceeds the rank, the enumeration node budget is
    /// exhausted, or the shared LLL step budget is exhausted.
    pub fn bkz_reduce(&self, options: &BkzOptions) -> Result<LatticeReduction, LatticeError> {
        let rank = self.rank();
        if options.block_size > rank {
            return Err(LatticeError::BlockSizeExceedsRank {
                block_size: options.block_size,
                rank,
            });
        }
        let mut budget = LllStepBudget::new(options.lll.max_steps);
        let mut reduction = LatticeReduction::identity(self);
        reduction.reduce_lll(&options.lll.delta, &mut budget)?;
        let mut search = SphereSearch::new(options.max_nodes);
        let mut start = 0;
        while start < rank - 1 {
            let end = start + options.block_size.min(rank - start);
            let shorter = search
                .find_shorter(reduction.basis.gram_schmidt(), start..end)
                .map_err(|_| LatticeError::EnumerationLimitExceeded {
                    max_nodes: options.max_nodes,
                })?;
            if let Some(coefficients) = shorter {
                // A strict insertion decreases the first changed prefix Gram determinant, and
                // subsequent LLL swaps can only decrease prefix Gram determinants further.
                reduction.insert_primitive(start, &coefficients);
                reduction.reduce_lll_exact(1, &options.lll.delta, &mut budget)?;
                start = 0;
            } else {
                start += 1;
            }
        }
        Ok(reduction)
    }

    /// Returns a nonzero vector of minimum Euclidean norm in this lattice.
    ///
    /// `max_nodes` counts visited integer candidates, including pruned candidates. LLL-reducing
    /// the basis first can improve enumeration efficiency. Either sign of a shortest vector is
    /// valid; enumeration order is deterministic for fixed rows.
    ///
    /// # Errors
    ///
    /// Returns an error if proving the minimum requires more than `max_nodes` candidates.
    pub fn shortest_vector(&self, max_nodes: NonZeroUsize) -> Result<LatticePoint, LatticeError> {
        let mut search = SphereSearch::new(max_nodes);
        let shorter = search
            .find_shorter(self.gram_schmidt(), 0..self.rank())
            .map_err(|_| LatticeError::EnumerationLimitExceeded { max_nodes })?;
        let coefficients = shorter.unwrap_or_else(|| unit_row(self.rank(), 0));
        Ok(self.point(coefficients))
    }

    /// Approximates Euclidean CVP by exact-arithmetic Babai nearest-plane rounding.
    ///
    /// Half-integer ties round away from zero. The result is a lattice point, but is not
    /// guaranteed to be the closest one; an LLL-reduced basis generally improves the estimate.
    /// Targets outside the row span are projected implicitly.
    ///
    /// # Errors
    ///
    /// Returns an error when the target dimension differs from the ambient dimension or a
    /// raw rational coordinate has a zero denominator.
    pub fn nearest_plane(&self, target: &[BigRational]) -> Result<LatticePoint, LatticeError> {
        let target = self.normalized_target(target)?;
        let gso = self.gram_schmidt();
        let projected = gso.project_target(&target);
        Ok(self.point(gso.nearest_plane_coefficients(&projected)))
    }

    /// Approximates the closest lattice point using [`Self::nearest_plane`].
    pub fn babai_nearest_plane(
        &self,
        target: &[BigRational],
    ) -> Result<LatticePoint, LatticeError> {
        self.nearest_plane(target)
    }

    /// Pre-reduces and solves SVP exactly, reporting coordinates in the original basis.
    ///
    /// `max_nodes` counts integer candidates (including pruned candidates) in the final search,
    /// independently of any reduction budget. Ties are resolved deterministically.
    ///
    /// # Errors
    ///
    /// Returns a reduction error, or [`LatticeError::EnumerationLimitExceeded`] if the search
    /// cannot certify the minimum within `max_nodes`.
    pub fn exact_svp(
        &self,
        pre_reduction: &LatticePreReduction,
        max_nodes: NonZeroUsize,
    ) -> Result<SvpCertificate, LatticeError> {
        let reduction = pre_reduction.reduce(self)?;
        let reduced = reduction.basis().shortest_vector(max_nodes)?;
        let coefficients = combine_rows(reduction.transform(), reduced.coefficients());
        let point = LatticePoint {
            vector: reduced.vector,
            coefficients,
        };
        let squared_norm = point.vector().iter().map(|x| x * x).sum();
        Ok(SvpCertificate {
            point,
            squared_norm,
            replay_transform: reduction.transform,
        })
    }

    /// Pre-reduces and solves Euclidean CVP exactly for a rational target.
    ///
    /// Output coordinates refer to the original basis, even for targets outside its row span.
    /// `max_nodes` is shared by the embedding and direct search, independently of any reduction
    /// budget. Ties are resolved deterministically, not necessarily identically across methods.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid target, a failed pre-reduction, or an exhausted search.
    pub fn exact_cvp(
        &self,
        target: &[BigRational],
        method: CvpMethod,
        pre_reduction: &LatticePreReduction,
        max_nodes: NonZeroUsize,
    ) -> Result<CvpCertificate, LatticeError> {
        let target = self.normalized_target(target)?;
        let reduction = pre_reduction.reduce(self)?;
        let coefficients = closest_coefficients(
            reduction.basis().rows(),
            reduction.basis().gram_schmidt(),
            &target,
            method,
            max_nodes,
        )
        .map_err(enumeration_limit(max_nodes))?;
        let point = self.point(combine_rows(reduction.transform(), &coefficients));
        let squared_distance = squared_distance(&target, point.vector());
        Ok(CvpCertificate {
            point,
            squared_distance,
        })
    }

    fn normalized_target(&self, target: &[BigRational]) -> Result<Vec<BigRational>, LatticeError> {
        if target.len() != self.ambient_dimension() {
            return Err(LatticeError::TargetDimension {
                expected: self.ambient_dimension(),
                actual: target.len(),
            });
        }
        target
            .iter()
            .enumerate()
            .map(|(coordinate, value)| {
                if value.denom().is_zero() {
                    Err(LatticeError::InvalidTargetCoordinate { coordinate })
                } else {
                    Ok(value.reduced())
                }
            })
            .collect()
    }

    fn point(&self, coefficients: Vec<BigInt>) -> LatticePoint {
        let vector = combine_rows(&self.rows, &coefficients);
        LatticePoint {
            vector,
            coefficients,
        }
    }
}

impl LatticeReduction {
    /// The reduced basis `B_reduced`.
    pub fn basis(&self) -> &LatticeBasis {
        &self.basis
    }

    /// The unimodular matrix `U` with `B_reduced = U * B_input`.
    pub fn transform(&self) -> &[Vec<BigInt>] {
        &self.transform
    }

    /// Independently checks `B_reduced = U * original`, `|det U| = 1`, size reduction, and
    /// the Lovász inequalities. Gram–Schmidt is recomputed from the output rows.
    pub fn verify_lll(&self, original: &LatticeBasis, delta: &LllDelta) -> bool {
        let rank = self.basis.rank();
        assert_eq!(
            self.transform.len(),
            rank,
            "transform has one row per basis row"
        );
        assert!(
            self.transform.iter().all(|row| row.len() == rank),
            "transform is square"
        );
        original.rank() == self.basis.rank()
            && original.ambient_dimension() == self.basis.ambient_dimension()
            && self
                .basis
                .rows
                .iter()
                .zip(&self.transform)
                .all(|(row, coefficients)| *row == combine_rows(&original.rows, coefficients))
            && has_unit_determinant(&self.transform)
            && GramSchmidt::compute(&self.basis.rows)
                .expect("a unimodular image of a basis is independent")
                .is_lll_reduced(delta.value())
    }

    fn identity(basis: &LatticeBasis) -> Self {
        let rank = basis.rank();
        Self {
            basis: basis.clone(),
            transform: (0..rank).map(|row| unit_row(rank, row)).collect(),
        }
    }

    fn reduce_lll(
        &mut self,
        delta: &LllDelta,
        budget: &mut LllStepBudget,
    ) -> Result<(), LatticeError> {
        let visited_prefix = self.pre_reduce_lll(delta, budget);
        // Certify completed floating-point visits without charging for those same visits twice.
        let row = (1..visited_prefix)
            .find(|&row| {
                !self
                    .basis
                    .gram_schmidt
                    .is_lll_row_reduced(row, delta.value())
            })
            .unwrap_or(visited_prefix);
        self.reduce_lll_exact(row, delta, budget)
    }

    fn pre_reduce_lll(&mut self, delta: &LllDelta, budget: &mut LllStepBudget) -> usize {
        let rank = self.basis.rank();
        if rank == 1 {
            return 1;
        }
        let Some(mut gso) = FloatingGso::compute(&self.basis.rows, delta.value()) else {
            return 1;
        };

        let mut row = 1;
        let mut changed = false;
        // Bound accumulated roundoff independently of the caller’s overall row-visit cap.
        budget.try_row_visits(rank.saturating_mul(64), || {
            if row == rank {
                return false;
            }
            for source in (0..row).rev() {
                let Some(scale) = gso.size_reduce(row, source) else {
                    return false;
                };
                if scale != 0 {
                    self.add_scaled_row(row, source, &BigInt::from(scale));
                    changed = true;
                }
            }
            match gso.swap_if_needed(row) {
                Some(false) => row += 1,
                Some(true) => {
                    self.swap_rows(row - 1, row);
                    row = (row - 1).max(1);
                    changed = true;
                }
                None => return false,
            }
            true
        });
        if changed {
            self.basis.gram_schmidt = GramSchmidt::compute(&self.basis.rows)
                .expect("unimodular row operations preserve basis independence");
        }
        row
    }

    fn reduce_lll_exact(
        &mut self,
        mut row: usize,
        delta: &LllDelta,
        budget: &mut LllStepBudget,
    ) -> Result<(), LatticeError> {
        while row < self.basis.rank() {
            budget.take_step()?;
            for source in (0..row).rev() {
                if let Some(factor) = self.basis.gram_schmidt.size_reduction_factor(row, source) {
                    let scale = -factor;
                    self.add_scaled_row(row, source, &scale);
                    self.basis.gram_schmidt.add_scaled_row(row, source, &scale);
                }
            }
            if self.basis.gram_schmidt.satisfies_lovasz(row, delta.value()) {
                row += 1;
            } else {
                self.swap_rows(row - 1, row);
                self.basis.gram_schmidt.swap_adjacent_rows(row);
                row = if row > 1 { row - 1 } else { 1 };
            }
        }
        Ok(())
    }

    fn insert_primitive(&mut self, start: usize, coefficients: &[BigInt]) {
        let mut leading = coefficients[0].clone();
        for (offset, coefficient) in coefficients.iter().enumerate().skip(1) {
            let row = start + offset;
            let mut other = coefficient.clone();
            // Apply Euclid to the coefficients and the inverse operation to the rows.
            // The represented vector stays fixed while its coefficient support shrinks.
            while !other.is_zero() {
                let quotient = &leading / &other;
                let residual = leading - &quotient * &other;
                if !quotient.is_zero() {
                    self.add_scaled_row(row, start, &quotient);
                }
                self.swap_rows(start, row);
                leading = other;
                other = residual;
            }
        }
        assert!(
            leading.abs().is_one(),
            "unimodular insertion requires primitive coefficients"
        );
        if leading.is_negative() {
            for entry in self.basis.rows[start]
                .iter_mut()
                .chain(&mut self.transform[start])
            {
                *entry = -std::mem::take(entry);
            }
        }
        self.basis.gram_schmidt = GramSchmidt::compute(&self.basis.rows)
            .expect("unimodular insertion preserves basis independence");
    }

    fn add_scaled_row(&mut self, target: usize, source: usize, scale: &BigInt) {
        for matrix in [&mut self.basis.rows, &mut self.transform] {
            let [target, source] = matrix
                .get_disjoint_mut([target, source])
                .expect("row addition uses two distinct basis indices");
            for (target, source) in target.iter_mut().zip(source) {
                *target += scale * &*source;
            }
        }
    }

    fn swap_rows(&mut self, left: usize, right: usize) {
        self.basis.rows.swap(left, right);
        self.transform.swap(left, right);
    }
}

impl LatticePoint {
    /// Ambient integer coordinates of the point.
    pub fn vector(&self) -> &[BigInt] {
        &self.vector
    }

    /// Coefficients in the row order of the basis on which the query was made.
    pub fn coefficients(&self) -> &[BigInt] {
        &self.coefficients
    }
}

impl LllDelta {
    /// Validates the exact Lovász parameter.
    ///
    /// # Errors
    ///
    /// Returns [`LatticeError::InvalidDelta`] for a zero denominator or a value outside `(1/4, 1)`.
    pub fn new(value: BigRational) -> Result<Self, LatticeError> {
        let (numerator, denominator) = value.into_raw();
        if denominator.is_zero() {
            return Err(LatticeError::InvalidDelta);
        }
        let value = BigRational::new(numerator, denominator);
        if value <= BigRational::new(1.into(), 4.into()) || value >= BigRational::one() {
            return Err(LatticeError::InvalidDelta);
        }
        Ok(Self(value))
    }

    /// The validated rational parameter.
    pub fn value(&self) -> &BigRational {
        &self.0
    }
}

impl Default for LllDelta {
    fn default() -> Self {
        Self(BigRational::new(3.into(), 4.into()))
    }
}

impl Default for LllOptions {
    fn default() -> Self {
        Self::new(NonZeroUsize::new(100_000).unwrap())
    }
}

impl LllOptions {
    /// Uses `delta = 3/4` and sets a maximum number of LLL row visits.
    ///
    /// A step visits one row, size-reduces it against its predecessors and tests the adjacent
    /// Lovász inequality. Revisits following swaps count as new steps.
    pub fn new(max_steps: NonZeroUsize) -> Self {
        Self {
            delta: LllDelta::default(),
            max_steps,
        }
    }

    /// Sets a custom, validated Lovász parameter.
    #[must_use]
    pub fn with_delta(mut self, delta: LllDelta) -> Self {
        self.delta = delta;
        self
    }
}

impl BkzOptions {
    /// Sets the maximum block size and the global enumeration and LLL budgets.
    ///
    /// The node budget counts visited integer candidates, including pruned candidates. The
    /// LLL step budget covers the initial reduction and all reductions following insertions.
    ///
    /// # Errors
    ///
    /// Returns [`LatticeError::InvalidBlockSize`] if the block size is below two.
    pub fn new(
        block_size: usize,
        max_nodes: NonZeroUsize,
        lll: LllOptions,
    ) -> Result<Self, LatticeError> {
        if block_size < 2 {
            return Err(LatticeError::InvalidBlockSize { block_size });
        }
        Ok(Self {
            block_size,
            max_nodes,
            lll,
        })
    }
}

impl SvpCertificate {
    /// The integer vector and its exact coefficients in the original basis.
    pub const fn point(&self) -> &LatticePoint {
        &self.point
    }

    /// Exact squared Euclidean norm.
    pub const fn squared_norm(&self) -> &BigInt {
        &self.squared_norm
    }

    /// Checks nonzero membership, the squared norm, and absence of shorter nonzero vectors.
    ///
    /// Replay checks membership in the original basis and independently enumerates in the
    /// unimodular image stored with the certificate, without rerunning pre-reduction.
    ///
    /// # Errors
    ///
    /// Returns [`LatticeError::EnumerationLimitExceeded`] if the replay exceeds `max_nodes`.
    pub fn verify(
        &self,
        basis: &LatticeBasis,
        max_nodes: NonZeroUsize,
    ) -> Result<bool, LatticeError> {
        let norm: BigInt = self.point.vector().iter().map(|x| x * x).sum();
        if norm.is_zero() || norm != self.squared_norm || !is_member(basis, &self.point) {
            return Ok(false);
        }
        if !has_unit_determinant(&self.replay_transform) {
            return Ok(false);
        }
        let replay_rows: Vec<_> = self
            .replay_transform
            .iter()
            .map(|coefficients| combine_rows(basis.rows(), coefficients))
            .collect();
        let replay_gso = GramSchmidt::compute(&replay_rows)
            .expect("a unimodular image of a basis is independent");
        let shorter = SphereSearch::new(max_nodes)
            .search(
                &replay_gso,
                0..basis.rank(),
                Objective::NonzeroShortest,
                BigRational::from_integer(norm),
            )
            .map_err(enumeration_limit(max_nodes))?;
        Ok(shorter.is_none())
    }
}

impl CvpCertificate {
    /// The integer vector and its exact coefficients in the original basis.
    pub const fn point(&self) -> &LatticePoint {
        &self.point
    }

    /// Exact squared Euclidean distance, including the perpendicular residual.
    pub const fn squared_distance(&self) -> &BigRational {
        &self.squared_distance
    }

    /// Checks membership, squared distance, and absence of strictly closer lattice points.
    ///
    /// Replay uses the original basis and need not reproduce the reduction, embedding, or ties.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid target or if the replay exceeds `max_nodes`.
    pub fn verify(
        &self,
        basis: &LatticeBasis,
        target: &[BigRational],
        max_nodes: NonZeroUsize,
    ) -> Result<bool, LatticeError> {
        let target = basis.normalized_target(target)?;
        if !is_member(basis, &self.point)
            || squared_distance(&target, self.point.vector()) != self.squared_distance
        {
            return Ok(false);
        }
        let gso = basis.gram_schmidt();
        let projected = gso.project_target(&target);
        let bound = gso.projected_distance(&projected, self.point.coefficients());
        let closer = SphereSearch::new(max_nodes)
            .search(gso, 0..basis.rank(), Objective::Closest(&projected), bound)
            .map_err(enumeration_limit(max_nodes))?;
        Ok(closer.is_none())
    }
}

impl Default for LatticePreReduction {
    fn default() -> Self {
        Self::Lll(LllOptions::default())
    }
}

impl LatticePreReduction {
    fn reduce(&self, basis: &LatticeBasis) -> Result<LatticeReduction, LatticeError> {
        match self {
            Self::Lll(options) => basis.lll_reduce(options),
            Self::Bkz(options) => basis.bkz_reduce(options),
        }
    }
}

struct LllStepBudget {
    max_steps: NonZeroUsize,
    remaining: usize,
}

impl LllStepBudget {
    fn new(max_steps: NonZeroUsize) -> Self {
        Self {
            max_steps,
            remaining: max_steps.get(),
        }
    }

    fn take_step(&mut self) -> Result<(), LatticeError> {
        self.remaining =
            self.remaining
                .checked_sub(1)
                .ok_or(LatticeError::LllStepLimitExceeded {
                    max_steps: self.max_steps,
                })?;
        Ok(())
    }

    fn try_row_visits(&mut self, limit: usize, mut visit: impl FnMut() -> bool) {
        for _ in 0..limit.min(self.remaining) {
            if !visit() {
                // An unfinished visit resumes in the exact phase.
                break;
            }
            self.remaining -= 1;
        }
    }
}

fn unit_row(len: usize, index: usize) -> Vec<BigInt> {
    let mut row = vec![BigInt::zero(); len];
    row[index] = BigInt::one();
    row
}

fn combine_rows(rows: &[Vec<BigInt>], coefficients: &[BigInt]) -> Vec<BigInt> {
    assert_eq!(
        rows.len(),
        coefficients.len(),
        "one coefficient per basis row"
    );
    let mut vector = vec![BigInt::zero(); rows[0].len()];
    for (row, coefficient) in rows.iter().zip(coefficients) {
        if !coefficient.is_zero() {
            for (entry, coordinate) in vector.iter_mut().zip(row) {
                *entry += coefficient * coordinate;
            }
        }
    }
    vector
}

fn is_member(basis: &LatticeBasis, point: &LatticePoint) -> bool {
    point.coefficients().len() == basis.rank()
        && combine_rows(basis.rows(), point.coefficients()) == point.vector()
}

fn squared_distance(target: &[BigRational], vector: &[BigInt]) -> BigRational {
    target
        .iter()
        .zip(vector)
        .map(|(t, v)| {
            let difference = t - BigRational::from_integer(v.clone());
            &difference * &difference
        })
        .sum()
}

fn enumeration_limit(max_nodes: NonZeroUsize) -> impl FnOnce(Exhausted) -> LatticeError {
    move |_| LatticeError::EnumerationLimitExceeded { max_nodes }
}

fn has_unit_determinant(matrix: &[Vec<BigInt>]) -> bool {
    let mut rows = matrix.to_vec();
    let mut divisor = BigInt::one();
    let rank = rows.len();
    // Bareiss elimination, with row pivoting. The determinant sign is immaterial here.
    for i in 0..rank - 1 {
        let Some(pivot_row) = (i..rank).find(|&j| !rows[j][i].is_zero()) else {
            return false;
        };
        rows.swap(i, pivot_row);
        let (prefix, below) = rows.split_at_mut(i + 1);
        let pivot_row = &prefix[i];
        let pivot = &pivot_row[i];
        for row in below {
            let factor = std::mem::take(&mut row[i]);
            for (entry, pivot_entry) in row[i + 1..].iter_mut().zip(&pivot_row[i + 1..]) {
                let numerator = pivot * &*entry - &factor * pivot_entry;
                assert!(
                    (&numerator % &divisor).is_zero(),
                    "Bareiss division is exact"
                );
                *entry = numerator / &divisor;
            }
        }
        divisor = pivot.clone();
    }
    rows[rank - 1][rank - 1].abs().is_one()
}

#[cfg(test)]
mod tests;
