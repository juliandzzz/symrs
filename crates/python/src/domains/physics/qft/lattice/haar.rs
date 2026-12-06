//! Exact compact-group Haar moments.

use num_bigint::BigInt;
use pyo3::prelude::*;
use symrs_qft::lattice::{self as haar, BalancedLink, DimensionRational, MatrixEntry};

use super::{fractions, polynomial_latex};
use crate::coerce::fraction;
use crate::core::latex::inline_math;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyDimensionRational>()?;
    module.add("MAX_WEINGARTEN_ORDER", haar::MAX_WEINGARTEN_ORDER)?;
    module.add_function(wrap_pyfunction!(unitary_weingarten, module)?)?;
    module.add_function(wrap_pyfunction!(unitary_weingarten_at, module)?)?;
    module.add_function(wrap_pyfunction!(unitary_haar_moment, module)?)?;
    module.add_function(wrap_pyfunction!(unitary_haar_moment_symbolic, module)?)?;
    module.add_function(wrap_pyfunction!(independent_link_moment, module)?)?;
    module.add_function(wrap_pyfunction!(orthogonal_weingarten, module)?)?;
    module.add_function(wrap_pyfunction!(orthogonal_weingarten_at, module)?)?;
    module.add_function(wrap_pyfunction!(orthogonal_zonal_spherical, module)?)?;
    module.add_function(wrap_pyfunction!(orthogonal_haar_moment, module)?)?;
    Ok(())
}

/// Generic-dimension rational function in lowest terms with monic denominator.
#[pyclass(frozen, eq, name = "DimensionRational", module = "symrs.qft.lattice")]
#[derive(PartialEq)]
struct PyDimensionRational(DimensionRational);

#[pymethods]
impl PyDimensionRational {
    /// Numerator coefficients in ascending degree.
    #[getter]
    fn numerator(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.numerator())
    }

    /// Denominator coefficients in ascending degree.
    #[getter]
    fn denominator(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.denominator())
    }

    /// Substitute the dimension, returning None at a pole (no fixed-rank continuation).
    fn evaluate(&self, py: Python<'_>, dimension: BigInt) -> PyResult<Option<Py<PyAny>>> {
        let value = py.detach(|| self.0.evaluate(dimension));
        value.as_ref().map(|value| fraction(py, value)).transpose()
    }

    fn __repr__(&self) -> String {
        format!(
            "DimensionRational(numerator_degree={}, denominator_degree={})",
            self.0.numerator().len() - 1,
            self.0.denominator().len() - 1
        )
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r#"\frac{{{}}}{{{}}}"#,
            polynomial_latex("N", self.0.numerator()),
            polynomial_latex("N", self.0.denominator())
        ))
    }
}

/// U(N) Weingarten function for the given cycle type at generic dimension.
#[pyfunction]
fn unitary_weingarten(py: Python<'_>, cycle_lengths: Vec<usize>) -> PyResult<PyDimensionRational> {
    py.detach(|| haar::unitary_weingarten(&cycle_lengths))
        .map(PyDimensionRational)
        .map_err(symrs_error)
}

/// U(N) Weingarten function with the Moore–Penrose convention at low rank.
#[pyfunction]
fn unitary_weingarten_at(
    py: Python<'_>,
    cycle_lengths: Vec<usize>,
    dimension: usize,
) -> PyResult<Py<PyAny>> {
    let value = py
        .detach(|| haar::unitary_weingarten_at(&cycle_lengths, dimension))
        .map_err(symrs_error)?;
    fraction(py, &value)
}

/// Balanced U(N) or SU(N) Haar moment with zero-based (row, column) indices.
#[pyfunction]
fn unitary_haar_moment(
    py: Python<'_>,
    dimension: usize,
    entries: Vec<MatrixEntry>,
    conjugates: Vec<MatrixEntry>,
) -> PyResult<Py<PyAny>> {
    let link = BalancedLink::new(&entries, &conjugates).map_err(symrs_error)?;
    let value = py.detach(|| link.moment(dimension)).map_err(symrs_error)?;
    fraction(py, &value)
}

/// Balanced Haar moment as a rational function of the generic group dimension.
#[pyfunction]
fn unitary_haar_moment_symbolic(
    py: Python<'_>,
    entries: Vec<MatrixEntry>,
    conjugates: Vec<MatrixEntry>,
) -> PyResult<PyDimensionRational> {
    let link = BalancedLink::new(&entries, &conjugates).map_err(symrs_error)?;
    Ok(PyDimensionRational(py.detach(|| link.symbolic_moment())))
}

/// Integrate pairs (entries, conjugates) belonging to independent Haar links.
#[pyfunction]
fn independent_link_moment(
    py: Python<'_>,
    dimension: usize,
    links: Vec<LinkEntries>,
) -> PyResult<Py<PyAny>> {
    let balanced = links
        .iter()
        .map(|(entries, conjugates)| BalancedLink::new(entries, conjugates))
        .collect::<Result<Vec<_>, _>>()
        .map_err(symrs_error)?;
    let value = py
        .detach(|| haar::independent_link_moment(dimension, &balanced))
        .map_err(symrs_error)?;
    fraction(py, &value)
}

/// O(N) Weingarten function for the given coset type at generic dimension.
#[pyfunction]
fn orthogonal_weingarten(py: Python<'_>, coset_type: Vec<usize>) -> PyResult<PyDimensionRational> {
    py.detach(|| haar::orthogonal_weingarten(&coset_type))
        .map(PyDimensionRational)
        .map_err(symrs_error)
}

/// O(N) Weingarten function with the Moore–Penrose convention at low rank.
#[pyfunction]
fn orthogonal_weingarten_at(
    py: Python<'_>,
    coset_type: Vec<usize>,
    dimension: usize,
) -> PyResult<Py<PyAny>> {
    let value = py
        .detach(|| haar::orthogonal_weingarten_at(&coset_type, dimension))
        .map_err(symrs_error)?;
    fraction(py, &value)
}

#[pyfunction]
fn orthogonal_zonal_spherical(
    py: Python<'_>,
    partition: Vec<usize>,
    coset_type: Vec<usize>,
) -> PyResult<Py<PyAny>> {
    let value = py
        .detach(|| haar::orthogonal_zonal_spherical(&partition, &coset_type))
        .map_err(symrs_error)?;
    fraction(py, &value)
}

/// O(N) Haar moment with zero-based (row, column) indices.
#[pyfunction]
fn orthogonal_haar_moment(
    py: Python<'_>,
    dimension: usize,
    entries: Vec<MatrixEntry>,
) -> PyResult<Py<PyAny>> {
    let value = py
        .detach(|| haar::orthogonal_haar_moment(dimension, &entries))
        .map_err(symrs_error)?;
    fraction(py, &value)
}

type LinkEntries = (Vec<MatrixEntry>, Vec<MatrixEntry>);
