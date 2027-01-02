//! Low-degree virtual substitution and exact real witness extraction.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs::Polynomial;
use symrs::real_geometry::formula::{PolyConstraint, RealFormula, RelationOp};
use symrs_verify::virtual_sub::{self, VsLimits};

use crate::coerce::Variable;
use crate::math::real_geometry::{PyRealAlgebraic, PyRealFormula};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(eliminate_exists, module)?)?;
    module.add_function(wrap_pyfunction!(find_univariate_witness, module)?)?;
    Ok(())
}

/// Eliminate an existential variable from a quantifier-free real formula.
///
/// Supports degree at most two in the eliminated variable, and degree three
/// when exact rational factorization reduces it to factors of degree at most two.
#[pyfunction(signature = (matrix, variable, *, max_steps=None))]
fn eliminate_exists(
    py: Python<'_>,
    matrix: &PyRealFormula,
    variable: Variable,
    max_steps: Option<usize>,
) -> PyResult<PyRealFormula> {
    py.detach(|| {
        virtual_sub::eliminate_exists(&matrix.scoped(), &variable.0, limits(max_steps))
            .map(PyRealFormula::from)
    })
    .map_err(symrs_error)
}

/// Find an exact witness to a conjunction of univariate real polynomial comparisons.
///
/// None means infeasible. Unsupported inputs or exhausted limits raise ValueError.
#[pyfunction(signature = (matrix, variable, *, max_steps=None))]
fn find_univariate_witness(
    py: Python<'_>,
    matrix: &PyRealFormula,
    variable: Variable,
    max_steps: Option<usize>,
) -> PyResult<Option<PyRealAlgebraic>> {
    py.detach(|| {
        let mut constraints = Vec::new();
        collect_conjuncts(&matrix.scoped(), &mut constraints)?;
        virtual_sub::find_univariate_witness(&constraints, &variable.0, limits(max_steps))
            .map(|witness| witness.map(PyRealAlgebraic::from))
            .map_err(symrs_error)
    })
}

fn limits(max_steps: Option<usize>) -> VsLimits {
    let defaults = VsLimits::default();
    max_steps.map_or(defaults, |steps| defaults.with_max_steps(steps))
}

fn collect_conjuncts(formula: &RealFormula, out: &mut Vec<PolyConstraint>) -> PyResult<()> {
    symrs::check_cancelled().map_err(symrs_error)?;
    match formula {
        RealFormula::True => {}
        RealFormula::False => out.push(PolyConstraint::new(Polynomial::zero(), RelationOp::Ne)),
        RealFormula::Atom(constraint) => out.push(constraint.clone()),
        RealFormula::And(children) => {
            for child in children {
                collect_conjuncts(child, out)?;
            }
        }
        _ => {
            return Err(PyValueError::new_err(
                "expected a conjunction of polynomial comparisons",
            ));
        }
    }
    Ok(())
}
