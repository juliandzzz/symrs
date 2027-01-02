//! Exact feasibility of affine conservation, sign and domain constraints.

use symrs::math::LinearProgramLimits;
use symrs::real_geometry::CadLimits;
use symrs::real_geometry::affine::affine_formula_feasible;
pub(crate) use symrs::real_geometry::affine::is_affine;
use symrs::real_geometry::formula::RealFormula;

use crate::{Result, exists};

/// Decide an existential query. Only nonlinear or quantified regions require QE.
pub(crate) fn feasible(formula: RealFormula, limits: CadLimits) -> Result<bool> {
    let (prefix, matrix) = formula.prenex_normal_form(limits)?;
    if prefix.is_empty()
        && let Some(answer) = affine_formula_feasible(&matrix, LinearProgramLimits::unbounded())?
    {
        return Ok(answer);
    }
    Ok(exists(formula).decide_with_limits(limits)?.is_true())
}
