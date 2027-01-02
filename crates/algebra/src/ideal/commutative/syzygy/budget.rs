use num_rational::BigRational;

use super::super::error::CommutativeAlgebraError;

/// Limits for exact syzygy and Schreyer resolution computations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SyzygyLimits {
    pairs: usize,
    work: usize,
    differentials: usize,
    max_coefficient_bits: u64,
}

impl SyzygyLimits {
    /// Removes work budgets; representation and allocation limits still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            pairs: usize::MAX,
            work: usize::MAX,
            differentials: usize::MAX,
            max_coefficient_bits: u64::MAX,
        }
    }

    /// Bounds S-pair evaluations, aggregate arithmetic/storage work units, and resolution depth.
    /// Pair and work limits apply cumulatively, including verification and graded rank computation.
    /// Each stored rational costs one work unit per 64-bit numerator or denominator limb.
    /// Individual numerators and denominators default to at most 1,048,576 bits.
    /// Over a function field these bounds apply to every rational coefficient of both
    /// parameter polynomials. Sparse cross products also consume work.
    pub const fn new(pairs: usize, work: usize, differentials: usize) -> Self {
        Self {
            pairs,
            work,
            differentials,
            max_coefficient_bits: 1_048_576,
        }
    }

    /// Bounds the cumulative number of S-pair evaluations.
    #[must_use]
    pub const fn with_pairs(mut self, pairs: usize) -> Self {
        self.pairs = pairs;
        self
    }

    /// Returns the S-pair evaluation budget.
    #[must_use]
    pub const fn pairs(self) -> usize {
        self.pairs
    }

    /// Bounds cumulative arithmetic and storage work units.
    #[must_use]
    pub const fn with_work(mut self, work: usize) -> Self {
        self.work = work;
        self
    }

    /// Returns the aggregate arithmetic and storage work budget.
    #[must_use]
    pub const fn work(self) -> usize {
        self.work
    }

    /// Bounds the maximum number of Schreyer resolution differentials.
    #[must_use]
    pub const fn with_differentials(mut self, differentials: usize) -> Self {
        self.differentials = differentials;
        self
    }

    /// Returns the maximum Schreyer differential count.
    #[must_use]
    pub const fn differentials(self) -> usize {
        self.differentials
    }

    /// Bounds each numerator and denominator, including intermediate arithmetic results.
    #[must_use]
    pub const fn with_max_coefficient_bits(mut self, bits: u64) -> Self {
        self.max_coefficient_bits = bits;
        self
    }

    /// Returns the maximum coefficient bit length.
    #[must_use]
    pub const fn max_coefficient_bits(self) -> u64 {
        self.max_coefficient_bits
    }
}

impl Default for SyzygyLimits {
    fn default() -> Self {
        Self::new(10_000_000, 1_000_000_000, 4_096)
    }
}

pub(super) struct Work {
    limits: SyzygyLimits,
    pairs: usize,
    work: usize,
}

impl Work {
    pub(super) fn new(limits: SyzygyLimits) -> Self {
        Self {
            limits,
            pairs: limits.pairs,
            work: limits.work,
        }
    }

    pub(super) fn charge(&mut self, units: usize) -> Result<(), CommutativeAlgebraError> {
        symrs_core::check_cancelled()?;
        self.work = self
            .work
            .checked_sub(units)
            .ok_or(CommutativeAlgebraError::Limit {
                resource: "syzygy work",
                limit: self.limits.work,
            })?;
        Ok(())
    }

    pub(super) fn coefficient(
        &mut self,
        value: &BigRational,
    ) -> Result<(), CommutativeAlgebraError> {
        let numerator = value.numer().bits();
        let denominator = value.denom().bits();
        let limit = self.limits.max_coefficient_bits;
        if numerator.max(denominator) > limit {
            return Err(CommutativeAlgebraError::Limit {
                resource: "syzygy coefficient bits",
                limit: usize::try_from(limit).unwrap_or(usize::MAX),
            });
        }
        let limbs = numerator.div_ceil(64) + denominator.div_ceil(64);
        self.charge(usize::try_from(limbs).unwrap_or(usize::MAX))
    }

    pub(super) fn pair(&mut self) -> Result<(), CommutativeAlgebraError> {
        symrs_core::check_cancelled()?;
        self.pairs = self
            .pairs
            .checked_sub(1)
            .ok_or(CommutativeAlgebraError::Limit {
                resource: "syzygy S-pairs",
                limit: self.limits.pairs,
            })?;
        Ok(())
    }

    pub(super) fn depth(&self, degree: usize) -> Result<(), CommutativeAlgebraError> {
        symrs_core::check_cancelled()?;
        if degree > self.limits.differentials {
            return Err(CommutativeAlgebraError::Limit {
                resource: "Schreyer differential count",
                limit: self.limits.differentials,
            });
        }
        Ok(())
    }
}
