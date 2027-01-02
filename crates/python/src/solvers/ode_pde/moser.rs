//! Exact local gauges for systems Y′ = A(x)Y.

use crate::coerce::{Rows, Scalar, Variable, fraction, rational};
use crate::core::PyExpr;
use crate::display::html::card;
use crate::support::symrs_error;
use pyo3::prelude::*;
use symrs::math::diffeq::linear_ode_system::{self as ode, MoserReduction, ReductionPoint};
use symrs_algebra::{RationalFunction, RationalFunctionMatrix};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyMoserReduction>()?;
    module.add_function(wrap_pyfunction!(moser_reduce, module)?)?;
    module.add_function(wrap_pyfunction!(super_reduce, module)?)
}

/// Minimize the Poincaré rank and then the irregular leading rank at a rational point
/// (default zero) or at "infinity". Input is a square sequence of rows over Q(x).
#[pyfunction(signature=(matrix, variable, point=None))]
fn moser_reduce(
    py: Python<'_>,
    matrix: Vec<Vec<Scalar>>,
    variable: Variable,
    point: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyMoserReduction> {
    let point = place(point)?;
    py.detach(|| {
        ode::moser_reduce(&field_matrix(matrix)?, &variable.0, &point)
            .map(PyMoserReduction)
            .map_err(symrs_error)
    })
}

/// Super-reduce the rational system through all irregular column levels.
/// Use a rational point (default zero) or "infinity".
#[pyfunction(signature=(matrix, variable, point=None))]
fn super_reduce(
    py: Python<'_>,
    matrix: Vec<Vec<Scalar>>,
    variable: Variable,
    point: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyMoserReduction> {
    let point = place(point)?;
    py.detach(|| {
        ode::super_reduce(&field_matrix(matrix)?, &variable.0, &point)
            .map(PyMoserReduction)
            .map_err(symrs_error)
    })
}

/// A certified rational gauge Y = T Z and reduced system Z′ = B Z.
#[pyclass(frozen, name = "MoserReduction", module = "symrs.ode")]
struct PyMoserReduction(MoserReduction);

#[pymethods]
impl PyMoserReduction {
    #[getter]
    fn gauge(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| rows(self.0.gauge()))
    }
    #[getter]
    fn reduced(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| rows(self.0.reduced()))
    }
    #[getter]
    fn initial_rank(&self) -> usize {
        self.0.initial_rank()
    }
    #[getter]
    fn poincare_rank(&self) -> usize {
        self.0.poincare_rank()
    }
    #[getter]
    fn initial_leading_rank(&self) -> usize {
        self.0.initial_leading_rank()
    }
    #[getter]
    fn leading_rank(&self) -> usize {
        self.0.leading_rank()
    }
    #[getter]
    fn steps(&self) -> usize {
        self.0.steps()
    }
    #[getter]
    fn initial_measure(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.initial_measure())
    }
    #[getter]
    fn measure(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.measure())
    }

    /// Check det(T) ≠ 0 and A T − T′ = T B in the original variable.
    fn verify(
        &self,
        py: Python<'_>,
        matrix: Vec<Vec<Scalar>>,
        variable: Variable,
    ) -> PyResult<bool> {
        py.detach(|| {
            self.0
                .verify(&field_matrix(matrix)?, &variable.0)
                .map_err(symrs_error)
        })
    }

    fn _repr_html_(&self) -> String {
        card(
            "Moser reduction",
            "Rational gauge",
            &[
                ("Initial measure", self.0.initial_measure().to_string()),
                ("Final measure", self.0.measure().to_string()),
                ("Steps", self.steps().to_string()),
            ],
        )
    }
}

fn place(point: Option<&Bound<'_, PyAny>>) -> PyResult<ReductionPoint> {
    match point {
        None => Ok(ReductionPoint::Finite(Default::default())),
        Some(x) if x.extract::<String>().is_ok_and(|s| s == "infinity") => {
            Ok(ReductionPoint::Infinity)
        }
        Some(x) => rational(x).map(ReductionPoint::Finite),
    }
}

fn field_matrix(matrix: Vec<Vec<Scalar>>) -> PyResult<RationalFunctionMatrix> {
    let rows = matrix
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|x| RationalFunction::from_expr_algebraic(&x.0))
                .collect()
        })
        .collect::<Result<_, _>>()
        .map_err(symrs_error)?;
    RationalFunctionMatrix::from_rows(rows).map_err(symrs_error)
}

fn rows(matrix: &RationalFunctionMatrix) -> PyResult<Rows> {
    matrix
        .iter_rows()
        .map(|row| {
            row.iter()
                .map(|entry| entry.to_expr().map(PyExpr::from_expr).map_err(symrs_error))
                .collect()
        })
        .collect()
}
