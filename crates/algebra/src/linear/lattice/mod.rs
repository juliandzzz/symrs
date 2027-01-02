//! Exact LLL on independent integer rows. Floating-point visits are certified exactly.

mod ball_lll;
mod fp_lll;
mod gso;
mod nfloat;

use std::num::NonZeroUsize;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use symrs_core::check_cancelled;
use thiserror::Error;

pub use self::ball_lll::find_integer_relation_lll;
pub(crate) use self::ball_lll::reduced_relation_rows;
pub use self::ball_lll::{IntegerRelationConfig, IntegerRelationResult};
use self::fp_lll::FloatingGso;
pub use self::gso::GramSchmidt;
use self::nfloat::NFloatGso;

/// Precision tier that completed LLL reduction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LllTier {
    /// Tier 1: IEEE-754 `f64` approximate LDLᵀ.
    F64,
    /// Tier 2: Fixed-width 256-bit stack `NFloat256` LDLᵀ.
    NFloat256,
    /// Tier 3: Adaptive LDLᵀ with certified dyadic intervals.
    RealBall,
    /// Tier 4: Exact `BigRational` Gram–Schmidt.
    Exact,
}

/// Failure of exact reduction before a complete basis could be returned.
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum ExactReductionError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("ragged or dependent lattice row {0}")]
    InvalidRow(usize),
}

/// Reduce independent rows in place with δ = 3/4, without floating visits or a step limit.
/// `nearest` must return a nearest integer, choosing the caller’s convention at exact ties.
/// On interruption, discard the partially reduced rows.
pub fn try_reduce_basis_exact(
    rows: &mut [Vec<BigInt>],
    nearest: impl Fn(&BigRational) -> BigInt,
) -> Result<GramSchmidt, ExactReductionError> {
    let mut gso = GramSchmidt::compute_with(
        rows,
        || check_cancelled().map_err(ExactReductionError::from),
        ExactReductionError::InvalidRow,
    )?;
    let mut basis = LllRows::basis_only(rows);
    let delta = BigRational::new(3.into(), 4.into());
    basis.reduce_from(&mut gso, 1, &delta, check_cancelled, |mu| {
        let factor = nearest(mu);
        (!factor.is_zero()).then_some(factor)
    })?;
    Ok(gso)
}

/// Integer row operations, optionally tracking the left transformation.
pub struct LllRows<'a> {
    rows: &'a mut [Vec<BigInt>],
    transform: Option<&'a mut [Vec<BigInt>]>,
}

/// Initial visit policy for a budgeted reduction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LllStart {
    /// Try a floating-point prefix and certify it before exact continuation.
    FloatingPrefix,
    /// Use the exact decomposition from the first visit.
    Exact,
}

/// One visit per completed floating or exact row, shared across reductions.
#[derive(Debug)]
pub struct LllStepBudget {
    max_steps: NonZeroUsize,
    remaining: usize,
}

/// Failure of a budgeted reduction.
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum LllError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("LLL reduction exhausted its {max_steps}-step budget")]
    StepLimitExceeded { max_steps: NonZeroUsize },
}

// An undecided operation ends this pass; the caller discards the factorization.
enum ReduceAction<S> {
    /// Exact integer row multiple applied cleanly without precision loss.
    Exact(S),
    /// Safe partial integer chunk applied to shrink huge coefficients; caller refreshes GSO.
    Partial(S),
    /// Precision insufficient to decide any safe integer step.
    Undecided,
}

trait ApproximateGso {
    type Scale: Zero + Into<BigInt>;

    fn ensure_row(
        &mut self,
        row: usize,
        rows: &[Vec<BigInt>],
    ) -> Result<bool, symrs_core::Cancelled>;
    fn on_row_updated(&mut self, _row: usize, _rows: &[Vec<BigInt>]) {}
    fn on_rows_swapped(&mut self, _left: usize, _right: usize) {}
    fn size_reduce(&mut self, row: usize, source: usize) -> ReduceAction<Self::Scale>;
    fn swap_if_needed(&mut self, right: usize) -> Option<bool>;
}

impl<'a> LllRows<'a> {
    /// Pair an integer basis without tracking a separate left transformation.
    pub fn basis_only(rows: &'a mut [Vec<BigInt>]) -> Self {
        Self {
            rows,
            transform: None,
        }
    }

    /// Reduce independent rows using the 4-tier LLL pipeline (`f64 -> NFloat256 ->
    /// RealBall -> BigRat`) without computing exact `BigRational` Gram–Schmidt on
    /// the unreduced input. Returns the exact reduced `GramSchmidt` and the highest
    /// tier needed to complete reduction.
    pub fn reduce_4tier(
        mut self,
        delta: &BigRational,
    ) -> Result<(GramSchmidt, LllTier), ExactReductionError> {
        check_cancelled()?;
        let rank = self.rows.len();
        if rank == 0 {
            let gso = GramSchmidt::compute_with(
                self.rows,
                || check_cancelled().map_err(ExactReductionError::from),
                ExactReductionError::InvalidRow,
            )?;
            return Ok((gso, LllTier::F64));
        }
        let cols = self.rows[0].len();
        for (i, row) in self.rows.iter().enumerate() {
            if row.len() != cols {
                return Err(ExactReductionError::InvalidRow(i));
            }
        }
        let mut budget = LllStepBudget::new(NonZeroUsize::MAX);
        let (visited_prefix, mut tier, _) = self.run_pre_reduce_tiers(delta, &mut budget)?;
        let mut gso = GramSchmidt::compute_with(
            self.rows,
            || check_cancelled().map_err(ExactReductionError::from),
            ExactReductionError::InvalidRow,
        )?;
        let mut row = 1;
        while row < visited_prefix && gso.is_lll_row_reduced(row, delta) {
            check_cancelled()?;
            row += 1;
        }
        if row < rank {
            tier = LllTier::Exact;
            self.reduce_from(
                &mut gso,
                row,
                delta,
                || check_cancelled().map_err(ExactReductionError::from),
                |mu| (!gso::at_most_half(mu)).then(|| mu.round().to_integer()),
            )?;
        }
        Ok((gso, tier))
    }

    /// Pair an integer basis with the transformation from its original rows.
    pub fn new(rows: &'a mut [Vec<BigInt>], transform: &'a mut [Vec<BigInt>]) -> Self {
        assert_eq!(
            rows.len(),
            transform.len(),
            "one transform row per basis row"
        );
        Self {
            rows,
            transform: Some(transform),
        }
    }

    /// Reduce the rows and their exact decomposition together, with `1/4 < delta < 1`.
    /// Leave coefficients of absolute value 1/2 unchanged; round larger ties away from zero.
    /// Discard the working state if a visit is interrupted or the budget runs out.
    pub fn reduce(
        mut self,
        gso: &mut GramSchmidt,
        delta: &BigRational,
        budget: &mut LllStepBudget,
        start: LllStart,
    ) -> Result<(), LllError> {
        check_cancelled()?;
        let mut row = 1;
        if start == LllStart::FloatingPrefix {
            let visited_prefix = self.pre_reduce_lll(gso, delta, budget)?;
            // Certify completed floating-point visits without charging for those same visits twice.
            while row < visited_prefix && gso.is_lll_row_reduced(row, delta) {
                check_cancelled()?;
                row += 1;
            }
        }
        self.reduce_from(
            gso,
            row,
            delta,
            || budget.take_step(),
            |mu| (!gso::at_most_half(mu)).then(|| mu.round().to_integer()),
        )
    }

    /// Pre-reduces via floating/NFloat/Ball tiers and certifies LLL-reducedness via
    /// outward-rounded dyadic intervals before computing an exact `GramSchmidt`.
    /// Returns `Ok(None)` when interval certification proves LLL-reducedness directly.
    pub fn reduce_certified(
        mut self,
        delta: &BigRational,
        budget: &mut LllStepBudget,
    ) -> Result<Option<GramSchmidt>, LllError> {
        check_cancelled()?;
        let (visited_prefix, _, _) = self.run_pre_reduce_tiers(delta, budget)?;
        if visited_prefix == self.rows.len()
            && ball_lll::BallGso::verify_lll_reduced(self.rows, delta)?
        {
            return Ok(None);
        }
        let mut gso = GramSchmidt::compute_with(self.rows, check_cancelled, |_| {
            unreachable!("unimodular row operations preserve basis independence")
        })?;
        let mut row = 1;
        while row < visited_prefix && gso.is_lll_row_reduced(row, delta) {
            check_cancelled()?;
            row += 1;
        }
        self.reduce_from(
            &mut gso,
            row,
            delta,
            || budget.take_step(),
            |mu| (!gso::at_most_half(mu)).then(|| mu.round().to_integer()),
        )?;
        Ok(Some(gso))
    }

    /// Add a multiple of the source row to a distinct target row.
    pub fn add_scaled_row(&mut self, target: usize, source: usize, scale: &BigInt) {
        for matrix in std::iter::once(&mut *self.rows).chain(self.transform.as_deref_mut()) {
            let [target, source] = matrix
                .get_disjoint_mut([target, source])
                .expect("row addition uses two distinct basis indices");
            for (target, source) in target.iter_mut().zip(source) {
                *target += scale * &*source;
            }
        }
    }

    /// Exchange two rows in both matrices.
    pub fn swap_rows(&mut self, left: usize, right: usize) {
        self.rows.swap(left, right);
        if let Some(transform) = &mut self.transform {
            transform.swap(left, right);
        }
    }

    fn pre_reduce_lll(
        &mut self,
        exact: &mut GramSchmidt,
        delta: &BigRational,
        budget: &mut LllStepBudget,
    ) -> Result<usize, symrs_core::Cancelled> {
        let (row, _, changed) = self.run_pre_reduce_tiers(delta, budget)?;
        if changed {
            *exact = GramSchmidt::compute_with(self.rows, check_cancelled, |_| {
                unreachable!("unimodular row operations preserve basis independence")
            })?;
        }
        Ok(row)
    }

    fn run_pre_reduce_tiers(
        &mut self,
        delta: &BigRational,
        budget: &mut LllStepBudget,
    ) -> Result<(usize, LllTier, bool), symrs_core::Cancelled> {
        let rank = self.rows.len();
        if rank <= 1 {
            return Ok((1, LllTier::F64, false));
        }
        let mut changed = false;
        let (row, _) = self.run_tier(budget, &mut changed, None, |rows| {
            FloatingGso::new(rows, delta)
        })?;
        if row == rank || !budget.can_restart(row) {
            return Ok((row, LllTier::F64, changed));
        }
        let mut best_tier = LllTier::NFloat256;
        let (row, _) = self.run_tier(budget, &mut changed, None, |rows| {
            NFloatGso::new(rows, delta)
        })?;
        if row == rank || !budget.can_restart(row) {
            return Ok((row, LllTier::NFloat256, changed));
        }
        let mut prefix = row;
        let mut outer_rounds = 0usize;
        let mut ball_burst = rank.max(8);
        loop {
            outer_rounds += 1;
            let mut round_changed = false;
            for precision in ball_lll::ball_precision_schedule(self.rows) {
                let (row, ball_changed) =
                    self.run_tier(budget, &mut changed, Some(ball_burst), |rows| {
                        Ok(Some(ball_lll::BallGso::new(rows.len(), delta, precision)))
                    })?;
                best_tier = LllTier::RealBall;
                prefix = prefix.max(row);
                if prefix == rank || !budget.can_restart(prefix) {
                    return Ok((prefix, best_tier, changed));
                }
                if ball_changed {
                    round_changed = true;
                    // After BallGso dissolves a cancellation spike, hand back to f64/NFloat256
                    // so the bulk of LLL swaps run at native speed.
                    let (fp_row, fp_changed) =
                        self.run_tier(budget, &mut changed, None, |rows| {
                            FloatingGso::new(rows, delta)
                        })?;
                    prefix = prefix.max(fp_row);
                    if prefix == rank || !budget.can_restart(prefix) {
                        return Ok((prefix, best_tier, changed));
                    }
                    let (nf_row, nf_changed) =
                        self.run_tier(budget, &mut changed, None, |rows| {
                            NFloatGso::new(rows, delta)
                        })?;
                    prefix = prefix.max(nf_row);
                    if prefix == rank || !budget.can_restart(prefix) {
                        return Ok((prefix, best_tier, changed));
                    }
                    if fp_changed || nf_changed {
                        ball_burst = rank.max(8);
                    } else {
                        ball_burst = ball_burst.saturating_mul(2);
                    }
                    break;
                }
            }
            if !round_changed || outer_rounds >= 64 {
                break;
            }
        }
        Ok((prefix, best_tier, changed))
    }

    fn run_tier<G: ApproximateGso>(
        &mut self,
        budget: &mut LllStepBudget,
        changed: &mut bool,
        max_swaps: Option<usize>,
        compute: impl Fn(&[Vec<BigInt>]) -> Result<Option<G>, symrs_core::Cancelled>,
    ) -> Result<(usize, bool), symrs_core::Cancelled> {
        // Lazy prefix passes rebuild from shortened integer rows while strict progress continues.
        let rank = self.rows.len();
        let mut best_prefix = 1usize;
        let mut prev_bits = total_row_bits(self.rows);
        let mut stagnant = 0usize;
        let mut tier_changed = false;
        let mut swaps_done = 0usize;
        loop {
            check_cancelled()?;
            let Some(mut gso) = compute(self.rows)? else {
                break;
            };
            let mut row = 1usize;
            let mut pass_changed = false;
            let mut aborted_partial = false;
            let mut hit_swap_burst = false;
            if !gso.ensure_row(0, self.rows)? {
                break;
            }
            budget.try_floating_visits(rank, || {
                if row == rank {
                    return false;
                }
                match gso.ensure_row(row, self.rows) {
                    Ok(true) => {}
                    Ok(false) | Err(_) => return false,
                }
                for source in (0..row).rev() {
                    match gso.size_reduce(row, source) {
                        ReduceAction::Exact(scale) => {
                            if !scale.is_zero() {
                                self.add_scaled_row(row, source, &scale.into());
                                gso.on_row_updated(row, self.rows);
                                pass_changed = true;
                            }
                        }
                        ReduceAction::Partial(scale) => {
                            if !scale.is_zero() {
                                self.add_scaled_row(row, source, &scale.into());
                                gso.on_row_updated(row, self.rows);
                                pass_changed = true;
                                aborted_partial = true;
                            }
                            return false;
                        }
                        ReduceAction::Undecided => return false,
                    }
                }
                match gso.swap_if_needed(row) {
                    Some(false) => row += 1,
                    Some(true) => {
                        self.swap_rows(row - 1, row);
                        gso.on_rows_swapped(row - 1, row);
                        row = (row - 1).max(1);
                        pass_changed = true;
                        swaps_done += 1;
                        if max_swaps.is_some_and(|cap| swaps_done >= cap) {
                            hit_swap_burst = true;
                            return false;
                        }
                    }
                    None => return false,
                }
                true
            })?;
            *changed |= pass_changed;
            tier_changed |= pass_changed;
            if (row == rank && !pass_changed) || !budget.can_restart(row) || hit_swap_burst {
                return Ok((best_prefix.max(row), tier_changed));
            }
            let cur_bits = total_row_bits(self.rows);
            let progressed = row > best_prefix || cur_bits < prev_bits || aborted_partial;
            best_prefix = best_prefix.max(row);
            prev_bits = prev_bits.min(cur_bits);
            if !pass_changed {
                break;
            }
            if progressed {
                stagnant = 0;
            } else {
                stagnant += 1;
                if stagnant >= 3 {
                    break;
                }
            }
        }
        Ok((best_prefix, tier_changed))
    }

    fn reduce_from<E>(
        &mut self,
        gso: &mut GramSchmidt,
        mut row: usize,
        delta: &BigRational,
        mut take_step: impl FnMut() -> Result<(), E>,
        factor: impl Fn(&BigRational) -> Option<BigInt>,
    ) -> Result<(), E> {
        while row < self.rows.len() {
            take_step()?;
            for source in (0..row).rev() {
                if let Some(factor) = factor(&gso.coefficients()[row][source]) {
                    let scale = -factor;
                    self.add_scaled_row(row, source, &scale);
                    gso.add_scaled_row(row, source, &scale);
                }
            }
            if gso.satisfies_lovasz(row, delta) {
                row += 1;
            } else {
                self.swap_rows(row - 1, row);
                gso.swap_adjacent_rows(row);
                row = if row > 1 { row - 1 } else { 1 };
            }
        }
        Ok(())
    }
}

fn total_row_bits(rows: &[Vec<BigInt>]) -> u64 {
    rows.iter()
        .flat_map(|row| row.iter())
        .map(BigInt::bits)
        .sum()
}

impl LllStepBudget {
    /// Allow up to `max_steps` visits, including revisits following swaps.
    pub fn new(max_steps: NonZeroUsize) -> Self {
        Self {
            max_steps,
            remaining: max_steps.get(),
        }
    }

    // A fresh pass must revisit rows 1..prefix before it can advance prefix.
    // Otherwise leave the remaining visits for exact continuation.
    fn can_restart(&self, prefix: usize) -> bool {
        self.remaining >= prefix
    }

    fn try_floating_visits(
        &mut self,
        rank: usize,
        mut visit: impl FnMut() -> bool,
    ) -> Result<(), symrs_core::Cancelled> {
        // Bound accumulated roundoff independently of the caller’s overall row-visit cap.
        let limit = rank
            .checked_mul(64)
            .map_or(self.remaining, |cap| cap.min(self.remaining));
        for _ in 0..limit {
            check_cancelled()?;
            if !visit() {
                // An unfinished visit resumes in the exact phase and is charged there.
                break;
            }
            self.remaining -= 1;
        }
        Ok(())
    }

    fn take_step(&mut self) -> Result<(), LllError> {
        check_cancelled()?;
        self.remaining = self
            .remaining
            .checked_sub(1)
            .ok_or(LllError::StepLimitExceeded {
                max_steps: self.max_steps,
            })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_traits::One;

    #[test]
    fn mellin_periods_reduce_with_exact_transform() {
        // Four Mellin boxes, real then imaginary per box, at 495 fractional bits.
        let periods = [
            "13558893084188368218206557391419142195099508415257697425371913692898361034825603106727677681330075553364136553415133375766631393368165015211675027064239",
            "8402920214329066022642979176020687667416027674227654794800674253576208553809260847534433264606853238552073748488572610284820602281282711182489243675194",
            "5805914980172805834317436152844555411348855073134550951851573283067216040263554280231829636736487730711935862367150081501654999279196157532889457956523",
            "-3221580255535960667525699361621201819366461952820570242872336742045336008010916240941297262794832846260115447544614053264350738391171370131153007825394",
            "-64056203029501747228654227195123846102565390312259796249236268061601907678022208751816649410902505411802827933017638724879650731867624009735568320691522",
            "97003224859080876155940227568727965135546916213100549978909363350128716808645187600549741294385434879907070278318162725584144151748940035495398674089812",
            "24077291288855788843592883855267714485193417268074893528563604472105996163479604663843038942652814592809274478635698053016240618506780154360101300806752",
            "34486899789665399703031446263423750997021459646509219039739696807982205156505652660379268645225031987237203689742913536347199941779399882403007519297407",
        ].map(|value| value.parse::<BigInt>().unwrap());
        let mut transform: Vec<Vec<_>> = (0..periods.len())
            .map(|i| (0..periods.len()).map(|j| BigInt::from(i == j)).collect())
            .collect();
        let mut rows = transform.clone();
        for (row, value) in rows.iter_mut().zip(&periods) {
            row.push(value.clone());
        }
        let delta = BigRational::new(3.into(), 4.into());
        let mut budget = LllStepBudget::new(NonZeroUsize::new(4000).unwrap());
        let mut gso = GramSchmidt::compute(&rows).unwrap();
        LllRows::new(&mut rows, &mut transform)
            .reduce(&mut gso, &delta, &mut budget, LllStart::FloatingPrefix)
            .unwrap();
        for (row, coefficients) in rows.iter().zip(&transform) {
            assert_eq!(&row[..periods.len()], coefficients);
            assert_eq!(row[periods.len()], gso::integer_dot(coefficients, &periods));
        }
        // The Gram determinant of [I | a] is 1 + aᵀa. Preserving it proves |det U| = 1.
        let determinant: BigRational = gso.squared_norms().iter().product();
        let original = gso::integer_dot(&periods, &periods) + 1;
        assert_eq!(determinant, BigRational::from_integer(original));
        assert_eq!(gso, GramSchmidt::compute(&rows).unwrap());
        assert!(gso.is_lll_reduced(&delta));
    }

    #[test]
    fn exact_reduction_reports_interruption_between_row_visits() {
        let mut rows = vec![vec![2.into(), 0.into()], vec![1.into(), 1.into()]];
        let token = symrs_core::CancellationToken::new();
        let result = symrs_core::with_cancellation(&token, || {
            try_reduce_basis_exact(&mut rows, |mu| {
                token.cancel();
                mu.round().to_integer()
            })
        });
        assert_eq!(
            result,
            Err(ExactReductionError::Cancelled(
                symrs_core::Cancelled::requested()
            ))
        );
    }

    #[test]
    fn floating_prefix_completes_two_visits_on_huge_rows() {
        let scale: BigInt = BigInt::from(1) << 1_500;
        let mut rows = vec![
            vec![&scale * 3, BigInt::zero()],
            vec![BigInt::zero(), scale],
        ];
        let mut transform = vec![vec![1.into(), 0.into()], vec![0.into(), 1.into()]];
        let mut gso = GramSchmidt::compute(&rows).unwrap();
        let mut budget = LllStepBudget::new(NonZeroUsize::new(2).unwrap());
        let delta = BigRational::new(3.into(), 4.into());
        let prefix = LllRows::new(&mut rows, &mut transform)
            .pre_reduce_lll(&mut gso, &delta, &mut budget)
            .unwrap();
        assert_eq!(prefix, rows.len());
        assert!(matches!(
            budget.take_step(),
            Err(LllError::StepLimitExceeded { .. })
        ));
        assert_eq!(gso, GramSchmidt::compute(&rows).unwrap());
        assert!(gso.is_lll_reduced(&delta));
    }

    #[test]
    fn floating_prefix_reserves_the_last_visit_for_an_exact_half_tie() {
        let mut rows = [[4, 0, 0], [0, 1, 0], [2, 0, 4]].map(|r| r.map(BigInt::from).to_vec());
        let mut gso = GramSchmidt::compute(&rows).unwrap();
        let delta = BigRational::new(3.into(), 4.into());
        let mut budget = LllStepBudget::new(NonZeroUsize::new(3).unwrap());

        // Swapping the first pair and revisiting it leaves one visit for the tie.
        LllRows::basis_only(&mut rows)
            .reduce(&mut gso, &delta, &mut budget, LllStart::FloatingPrefix)
            .unwrap();
        assert_eq!(budget.remaining, 0);
        assert_eq!(rows[2], [2, 0, 4].map(BigInt::from));
        assert_eq!(gso, GramSchmidt::compute(&rows).unwrap());
        assert!(gso.is_lll_reduced(&delta));
    }

    #[test]
    fn four_tier_lll_finishes_well_conditioned_rows_in_f64() {
        let mut rows = vec![vec![3.into(), 0.into()], vec![7.into(), 2.into()]];
        let delta = BigRational::new(3.into(), 4.into());
        let (gso, tier) = LllRows::basis_only(&mut rows).reduce_4tier(&delta).unwrap();
        assert_eq!(tier, LllTier::F64);
        assert_eq!(gso, GramSchmidt::compute(&rows).unwrap());
        assert!(gso.is_lll_reduced(&delta));
    }

    #[test]
    fn four_tier_lll_escalates_from_f64_to_nfloat_and_ball() {
        use num_traits::One;
        let delta = BigRational::new(3.into(), 4.into());
        // 90-bit relation lattice (180-bit Gram cancellation): f64 bails, NFloat256 resolves it.
        let big = BigInt::one() << 90;
        let mut rows_nf = vec![
            vec![
                BigInt::from(1),
                BigInt::zero(),
                BigInt::zero(),
                &big * 3 + 1,
            ],
            vec![
                BigInt::zero(),
                BigInt::from(1),
                BigInt::zero(),
                &big * 5 - 2,
            ],
            vec![
                BigInt::zero(),
                BigInt::zero(),
                BigInt::from(1),
                &big * 8 - 1,
            ],
        ];
        let (gso_nf, tier_nf) = LllRows::basis_only(&mut rows_nf)
            .reduce_4tier(&delta)
            .unwrap();
        assert!(gso_nf.is_lll_reduced(&delta));
        assert_eq!(gso_nf, GramSchmidt::compute(&rows_nf).unwrap());
        assert_eq!(tier_nf, LllTier::NFloat256);
        // 320-bit relation lattice: NFloat256 (256-bit) escalates to certified intervals.
        let huge = BigInt::one() << 320;
        let mut rows_ball = vec![
            vec![
                BigInt::from(1),
                BigInt::zero(),
                BigInt::zero(),
                &huge * 7 + 3,
            ],
            vec![
                BigInt::zero(),
                BigInt::from(1),
                BigInt::zero(),
                &huge * 11 - 5,
            ],
            vec![
                BigInt::zero(),
                BigInt::zero(),
                BigInt::from(1),
                &huge * 18 - 2,
            ],
        ];
        let (gso_ball, tier_ball) = LllRows::basis_only(&mut rows_ball)
            .reduce_4tier(&delta)
            .unwrap();
        assert!(gso_ball.is_lll_reduced(&delta));
        assert_eq!(gso_ball, GramSchmidt::compute(&rows_ball).unwrap());
        assert_eq!(tier_ball, LllTier::RealBall);
    }

    #[test]
    fn find_integer_relation_recovers_algebraic_relations_at_high_precision() {
        use crate::ball::RealBall;
        use crate::high_precision::BinaryPrecision;
        let prec = BinaryPrecision::new(512).unwrap();
        let five = RealBall::from_integer(5, prec);
        let sqrt5 = five.sqrt().unwrap();
        let one = RealBall::one(prec);
        let two = RealBall::from_integer(2, prec);
        let phi = one.add(&sqrt5).div(&two).unwrap();
        let phi2 = phi.mul(&phi);
        let res = find_integer_relation_lll(&[one, phi, phi2], IntegerRelationConfig::default())
            .unwrap()
            .expect("golden ratio satisfies phi^2 - phi - 1 = 0");
        assert_eq!(
            res.relation,
            vec![BigInt::from(1), BigInt::from(1), BigInt::from(-1)]
        );
    }

    #[test]
    fn find_integer_relation_recovers_quartic_at_512_bits() {
        use crate::ball::RealBall;
        use crate::high_precision::BinaryPrecision;

        let prec = BinaryPrecision::new(512).unwrap();
        let sqrt2 = RealBall::from_integer(2, prec).sqrt().unwrap();
        let sqrt3 = RealBall::from_integer(3, prec).sqrt().unwrap();
        let x = sqrt2.add(&sqrt3);
        let x2 = x.mul(&x);
        let x3 = x2.mul(&x);
        let x4 = x2.mul(&x2);
        let powers = [RealBall::one(prec), x, x2, x3, x4];
        let result = find_integer_relation_lll(&powers, IntegerRelationConfig::default())
            .unwrap()
            .expect("sqrt(2) + sqrt(3) satisfies x^4 - 10 x^2 + 1 = 0");
        assert_eq!(result.relation, [1, 0, -10, 0, 1].map(BigInt::from));
    }
    #[test]
    fn lll_scales_across_256_bit_diophantine_and_column_bases() {
        let delta = BigRational::new(3.into(), 4.into());
        let scale: BigInt = BigInt::one() << 256;
        let make_val = |idx: usize| -> BigInt {
            let mut acc = BigInt::from(
                (idx as u64)
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407),
            );
            for round in 1..4 {
                acc = (acc << 64)
                    + BigInt::from(
                        ((idx + round * 31) as u64)
                            .wrapping_mul(2862933555777941757)
                            .wrapping_add(3037000493),
                    );
            }
            acc & (&scale - 1)
        };
        for dim in [20usize, 35, 50] {
            let mut col_rows = Vec::with_capacity(dim);
            for i in 0..dim {
                let mut row = vec![BigInt::zero(); dim + 1];
                row[i] = BigInt::one();
                row[dim] = make_val(i + 1);
                col_rows.push(row);
            }
            let (gso, tier) = LllRows::basis_only(&mut col_rows)
                .reduce_4tier(&delta)
                .unwrap();
            assert!(gso.is_lll_reduced(&delta), "col dim={dim} tier={tier:?}");
        }
        for dim in [20usize, 35, 50, 70] {
            let mut sim_rows = Vec::with_capacity(dim);
            let mut first = vec![BigInt::zero(); dim];
            first[0] = BigInt::one();
            for (j, slot) in first.iter_mut().enumerate().skip(1) {
                *slot = make_val(1000 + j);
            }
            sim_rows.push(first);
            for i in 1..dim {
                let mut row = vec![BigInt::zero(); dim];
                row[i] = scale.clone();
                sim_rows.push(row);
            }
            let (gso, tier) = LllRows::basis_only(&mut sim_rows)
                .reduce_4tier(&delta)
                .unwrap();
            assert!(gso.is_lll_reduced(&delta), "sim dim={dim} tier={tier:?}");
        }
    }

    #[test]
    fn lll_scales_on_unimodularly_scrambled_256_bit_lattice() {
        let delta = BigRational::new(3.into(), 4.into());
        let scale: BigInt = BigInt::one() << 256;
        let dim = 35usize;
        let mut rows = Vec::with_capacity(dim);
        for i in 0..dim {
            let mut row = vec![BigInt::zero(); dim];
            row[i] = if i == 0 { BigInt::one() } else { scale.clone() };
            rows.push(row);
        }
        for (j, slot) in rows[0].iter_mut().enumerate().skip(1) {
            let mut acc = BigInt::from(
                (j as u64)
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407),
            );
            for r in 1..4 {
                acc = (acc << 64)
                    + BigInt::from(
                        ((j + r * 37) as u64)
                            .wrapping_mul(2862933555777941757)
                            .wrapping_add(3037000493),
                    );
            }
            *slot = acc & (&scale - 1);
        }
        for pass in 0..3 {
            for i in 0..dim {
                let src = (i + 7 + pass * 5) % dim;
                if src != i {
                    let factor = BigInt::from(if (i + pass) % 2 == 0 { 1i64 } else { -1i64 });
                    let src_row = rows[src].clone();
                    for (dst_c, src_c) in rows[i].iter_mut().zip(src_row.iter()) {
                        *dst_c += &factor * src_c;
                    }
                }
            }
        }
        let (gso, tier) = LllRows::basis_only(&mut rows).reduce_4tier(&delta).unwrap();
        assert!(gso.is_lll_reduced(&delta), "scrambled 35d tier={tier:?}");
    }
}
