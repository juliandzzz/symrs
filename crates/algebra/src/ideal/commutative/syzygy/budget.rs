use super::super::error::CommutativeAlgebraError;

/// Limits for exact syzygy and Schreyer resolution computations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SyzygyLimits {
    pairs: usize,
    work: usize,
    differentials: usize,
}

impl SyzygyLimits {
    /// Bounds S-pair evaluations, aggregate arithmetic/storage work units, and resolution depth.
    /// Pair and work limits apply cumulatively, including verification and graded rank computation.
    pub const fn new(pairs: usize, work: usize, differentials: usize) -> Self {
        Self {
            pairs,
            work,
            differentials,
        }
    }
}

impl Default for SyzygyLimits {
    fn default() -> Self {
        Self::new(100_000, 10_000_000, 32)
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
        self.work = self
            .work
            .checked_sub(units)
            .ok_or(CommutativeAlgebraError::Limit {
                resource: "syzygy work",
                limit: self.limits.work,
            })?;
        Ok(())
    }

    pub(super) fn pair(&mut self) -> Result<(), CommutativeAlgebraError> {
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
        if degree > self.limits.differentials {
            return Err(CommutativeAlgebraError::Limit {
                resource: "Schreyer differential count",
                limit: self.limits.differentials,
            });
        }
        Ok(())
    }
}
