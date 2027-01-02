//! External MILP proposals for the exact branch-and-cut search.

use num_rational::BigRational;

use crate::math::solving::linear_program::external::{
    ClarabelJsonBackend, ExternalLpOracle, HighsBackend, LpHint, OracleError,
};
use crate::math::solving::linear_program::{
    LinearProgramLimits, StandardFormLinearProgram, check_rational,
};

/// Suggests a root basis or incumbent. Numerical bounds and solver status are
/// not evidence: the exact search proves an upper bound at every surviving leaf.
pub trait ExternalMilpOracle {
    /// `integer[j]` marks the integer columns of the original standard-form model.
    ///
    /// # Errors
    /// Returns a transport, cancellation or numerical error instead of a hint.
    fn suggest_milp(
        &self,
        relaxation: &StandardFormLinearProgram,
        integer: &[bool],
    ) -> Result<LpHint, OracleError>;
}

impl ExternalMilpOracle for HighsBackend {
    fn suggest_milp(
        &self,
        relaxation: &StandardFormLinearProgram,
        integer: &[bool],
    ) -> Result<LpHint, OracleError> {
        self.run(relaxation, Some(integer))
    }
}

/// Clarabel solves only the continuous relaxation.
impl<F> ExternalMilpOracle for ClarabelJsonBackend<F>
where
    F: Fn(&str) -> Result<LpHint, OracleError>,
{
    fn suggest_milp(
        &self,
        relaxation: &StandardFormLinearProgram,
        _integer: &[bool],
    ) -> Result<LpHint, OracleError> {
        self.suggest(relaxation)
    }
}

// Rounding proposes an integer, never a feasibility tolerance. Continuous
// coordinates keep their exact binary values. The search checks every row.
pub(super) fn proposed_point(
    primal: &[f64],
    integer: &[bool],
    limits: LinearProgramLimits,
) -> Result<Option<Vec<BigRational>>, crate::Cancelled> {
    if primal.len() != integer.len() {
        return Ok(None);
    }
    let mut point = Vec::with_capacity(primal.len());
    for (&x, &integral) in primal.iter().zip(integer) {
        crate::check_cancelled()?;
        let Some(value) = BigRational::from_float(if integral { x.round() } else { x }) else {
            return Ok(None);
        };
        if check_rational(&value, limits).is_err() {
            return Ok(None);
        }
        point.push(value);
    }
    Ok(Some(point))
}
