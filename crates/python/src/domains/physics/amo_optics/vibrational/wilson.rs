//! Wilson internal-coordinate Jacobians and certified harmonic spectra.

use std::cmp::Ordering;

use pyo3::prelude::*;
use symrs_amo_optics::amo::vibrational::wilson::{self, SquaredFrequency as NativeFrequency};

use super::geometry::{InternalCoordinate, cartesian};
use crate::coerce::{Rows, Scalar, Variable, guarded_matrix_rows, matrix, rational, scalars};
use crate::core::PyExpr;
use crate::display::html;
use crate::math::real_geometry::PyRealAlgebraic;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<SquaredFrequency>()?;
    module.add_function(wrap_pyfunction!(wilson_b, module)?)?;
    module.add_function(wrap_pyfunction!(wilson_g, module)?)?;
    module.add_function(wrap_pyfunction!(gf_secular_polynomial, module)?)?;
    module.add_function(wrap_pyfunction!(gf_spectrum, module)?)?;
    module.add_function(wrap_pyfunction!(gf_mode_eigenvalue, module)?)
}

/// Exact positive squared angular frequency, with its algebraic multiplicity.
#[pyclass(frozen, module = "symrs.amo_optics.vibrational")]
struct SquaredFrequency(NativeFrequency);

#[pymethods]
impl SquaredFrequency {
    /// Exact real root, given by a polynomial and isolating interval.
    #[getter]
    fn value(&self) -> PyRealAlgebraic {
        self.0.value.clone().into()
    }

    /// Compare to an exact rational constant, returning -1, 0, or 1.
    fn compare_rational(&self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<i8> {
        let value = rational(value)?;
        py.detach(|| {
            self.0
                .value
                .compare_rational_with_limits(&value, Default::default())
        })
        .map(|order| match order {
            Ordering::Less => -1,
            Ordering::Equal => 0,
            Ordering::Greater => 1,
        })
        .map_err(symrs_error)
    }

    #[getter]
    fn multiplicity(&self) -> u32 {
        self.0.multiplicity
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Squared frequency",
            "Exact Wilson GF mode",
            &[
                ("Value", self.0.value.to_string()),
                ("Multiplicity", self.0.multiplicity.to_string()),
            ],
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "SquaredFrequency(value={}, multiplicity={})",
            self.0.value, self.0.multiplicity
        )
    }
}

/// Exact Wilson B, with one row per coordinate and atom-major XYZ columns.
#[pyfunction]
fn wilson_b(
    py: Python<'_>,
    coordinates: Vec<Py<InternalCoordinate>>,
    positions: Vec<[Scalar; 3]>,
) -> PyResult<Rows> {
    py.detach(|| {
        let coordinates = coordinates
            .iter()
            .map(|coordinate| coordinate.get().0.clone())
            .collect::<Vec<_>>();
        let b = wilson::wilson_b(&coordinates, &cartesian(positions)).map_err(symrs_error)?;
        guarded_matrix_rows(&b)
    })
}

/// Construct G = B M⁻¹ Bᵀ with one positive mass for each atom.
#[pyfunction]
fn wilson_g(py: Python<'_>, b: Vec<Vec<Scalar>>, masses: Vec<Scalar>) -> PyResult<Rows> {
    py.detach(|| {
        let g = wilson::wilson_g(&matrix(b)?, &scalars(masses)).map_err(symrs_error)?;
        guarded_matrix_rows(&g)
    })
}

/// Exact characteristic polynomial det(variable I − GF).
#[pyfunction]
fn gf_secular_polynomial(
    py: Python<'_>,
    force: Vec<Vec<Scalar>>,
    metric: Vec<Vec<Scalar>>,
    variable: Variable,
) -> PyResult<PyExpr> {
    py.detach(|| {
        wilson::gf_secular_polynomial(&matrix(force)?, &matrix(metric)?, &variable.0)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    })
}

/// Isolate the squared frequencies of an exact stable, nonredundant GF system.
/// Force and metric must be certifiably positive definite; coefficients must be closed.
#[pyfunction]
fn gf_spectrum(
    py: Python<'_>,
    force: Vec<Vec<Scalar>>,
    metric: Vec<Vec<Scalar>>,
    variable: Variable,
) -> PyResult<Vec<SquaredFrequency>> {
    py.detach(|| {
        wilson::gf_spectrum(&matrix(force)?, &matrix(metric)?, &variable.0)
            .map(|modes| modes.into_iter().map(SquaredFrequency).collect())
            .map_err(symrs_error)
    })
}

/// Certify the supplied internal-coordinate direction and return its squared frequency.
#[pyfunction]
fn gf_mode_eigenvalue(
    py: Python<'_>,
    force: Vec<Vec<Scalar>>,
    metric: Vec<Vec<Scalar>>,
    direction: Vec<Scalar>,
) -> PyResult<PyExpr> {
    py.detach(|| {
        wilson::gf_mode_eigenvalue(&matrix(force)?, &matrix(metric)?, &scalars(direction))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    })
}
