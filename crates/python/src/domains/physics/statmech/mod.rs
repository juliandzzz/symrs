//! Exact lattice, renormalization-group, stochastic, and chemical thermodynamics.

use num_rational::BigRational;
use pyo3::prelude::*;
use symrs::Expr;
use symrs_algebra::{RationalFunction, RationalFunctionMatrix};

use crate::coerce::{Rows, fraction, register_submodule};
use crate::core::PyExpr;
use crate::support::symrs_error;

mod bethe;
mod integrable;
mod landau;
mod markov;
mod noneq;
mod rg;
mod rg_profiles;
mod thermodynamics;
mod work;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    register_submodule(module, "symrs.statmech.integrable", integrable::register)?;
    register_submodule(module, "symrs.statmech.rg", rg::register)?;
    register_submodule(module, "symrs.statmech.noneq", noneq::register)?;
    register_submodule(
        module,
        "symrs.statmech.thermodynamics",
        thermodynamics::register,
    )
}

fn fractions<'a>(
    py: Python<'_>,
    values: impl IntoIterator<Item = &'a BigRational>,
) -> PyResult<Vec<Py<PyAny>>> {
    values
        .into_iter()
        .map(|value| fraction(py, value))
        .collect()
}

fn to_field(value: &Expr) -> PyResult<RationalFunction> {
    RationalFunction::from_expr_algebraic(value).map_err(symrs_error)
}

fn from_field(value: &RationalFunction) -> PyResult<PyExpr> {
    value.to_expr().map(PyExpr::from_expr).map_err(symrs_error)
}

fn field_rows(matrix: &RationalFunctionMatrix) -> PyResult<Rows> {
    matrix
        .iter_rows()
        .map(|row| row.iter().map(from_field).collect())
        .collect()
}
