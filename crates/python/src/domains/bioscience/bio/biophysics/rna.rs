//! Exact noncrossing matchings on an ordered set, independent of sequence.

use std::collections::HashSet;

use num_bigint::BigUint;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs::Expr;
use symrs::math::RealAlgebraicLimits;
use symrs_bio::biophysics::rna::{self, MatchingAsymptotic};

use crate::coerce::Variable;
use crate::core::PyExpr;
use crate::solvers::roots::RealRoot;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyMatchingAsymptotic>()?;
    module.add_function(wrap_pyfunction!(noncrossing_matching_count, module)?)?;
    module.add_function(wrap_pyfunction!(
        noncrossing_perfect_matching_count,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(noncrossing_matching_ogf, module)?)?;
    module.add_function(wrap_pyfunction!(maximum_noncrossing_matching, module)?)?;
    module.add_function(wrap_pyfunction!(noncrossing_matching_asymptotic, module)?)
}

/// Leading asymptotic law for the abstract matching recurrence.
#[pyclass(frozen, name = "MatchingAsymptotic", module = "symrs.bio.biophysics")]
struct PyMatchingAsymptotic(MatchingAsymptotic);

#[pymethods]
impl PyMatchingAsymptotic {
    /// The certified real algebraic dominant singularity.
    #[getter]
    fn singularity(&self) -> RealRoot {
        RealRoot {
            value: self.0.singularity().clone(),
            multiplicity: None,
        }
    }

    /// The exact leading amplitude and its variable (bound to the singularity).
    #[getter]
    fn amplitude(&self) -> (PyExpr, PyExpr) {
        let (amplitude, variable) = self.0.amplitude();
        (
            PyExpr::from_expr(amplitude.clone()),
            PyExpr::from_expr(Expr::symbol(variable.name())),
        )
    }
}

/// Number of partial noncrossing matchings on an ordered set.
#[pyfunction]
fn noncrossing_matching_count(py: Python<'_>, length: usize, minimum_interior: usize) -> BigUint {
    py.detach(|| rna::noncrossing_matching_count(length, minimum_interior))
}

/// Catalan number counting perfect noncrossing matchings on twice `pairs` vertices.
#[pyfunction]
fn noncrossing_perfect_matching_count(py: Python<'_>, pairs: usize) -> BigUint {
    py.detach(|| rna::noncrossing_perfect_matching_count(pairs))
}

/// Ordinary generating function of the exact partial matching counts.
#[pyfunction]
fn noncrossing_matching_ogf(minimum_interior: usize, variable: Variable) -> PyResult<PyExpr> {
    rna::noncrossing_matching_ogf(minimum_interior, &variable.0)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Maximum cardinality over noncrossing subsets of the supplied ordered edges.
/// An edge `(i, j)` must satisfy `0 <= i < j < length`.
#[pyfunction]
fn maximum_noncrossing_matching(
    py: Python<'_>,
    length: usize,
    minimum_interior: usize,
    edges: Vec<(usize, usize)>,
) -> PyResult<usize> {
    if edges.iter().any(|&(i, j)| i >= j || j >= length) {
        return Err(PyValueError::new_err(
            "each edge must satisfy 0 <= i < j < length",
        ));
    }
    let edges: HashSet<_> = edges.into_iter().collect();
    Ok(py.detach(|| {
        rna::maximum_noncrossing_matching(length, minimum_interior, |i, j| edges.contains(&(i, j)))
    }))
}

/// Certifies the dominant root and constructs the leading amplitude.
#[pyfunction]
#[pyo3(signature = (minimum_interior, variable, *, max_degree = None))]
fn noncrossing_matching_asymptotic(
    py: Python<'_>,
    minimum_interior: usize,
    variable: Variable,
    max_degree: Option<usize>,
) -> PyResult<PyMatchingAsymptotic> {
    let mut limits = RealAlgebraicLimits::default();
    if let Some(max_degree) = max_degree {
        limits.max_degree = max_degree;
    }
    py.detach(|| rna::noncrossing_matching_asymptotic(minimum_interior, &variable.0, limits))
        .map(PyMatchingAsymptotic)
        .map_err(symrs_error)
}
