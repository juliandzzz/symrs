//! Exact derivatives of real singular spectral maps and linear matrix operators.

use pyo3::prelude::*;
use symrs_ml::matrix_calc::spectral_calculus::{self, LinearSuperoperator};

use super::matrix_calc::{PyMatrixExpr, PyShape, shape_latex};
use crate::algebra::matrix::PyMatrix;
use crate::coerce::{Scalar, exprs};
use crate::core::latex::inline_math;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyLinearSuperoperator>()?;
    module.add_function(wrap_pyfunction!(singular_spectral_frechet, module)?)?;
    module.add_function(wrap_pyfunction!(hard_clip_frechet, module)?)
}

/// A shape-checked linear operator between real matrix spaces.
#[pyclass(
    frozen,
    name = "LinearSuperoperator",
    module = "symrs.ml.spectral_calculus"
)]
struct PyLinearSuperoperator(LinearSuperoperator);

#[pymethods]
impl PyLinearSuperoperator {
    /// Constructs the action E ↦ L E R.
    #[staticmethod]
    fn two_sided(left: &PyMatrixExpr, right: &PyMatrixExpr) -> Self {
        Self(LinearSuperoperator::two_sided(&left.0, &right.0))
    }

    /// Constructs the self-adjoint PSD action E ↦ (I − P) E (I − Q).
    #[staticmethod]
    fn orthogonal_complement_projector(
        row_projector: &PyMatrixExpr,
        column_projector: &PyMatrixExpr,
    ) -> PyResult<Self> {
        LinearSuperoperator::orthogonal_complement_projector(&row_projector.0, &column_projector.0)
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn input_shape(&self) -> PyShape {
        PyShape(self.0.input_shape().clone())
    }

    #[getter]
    fn output_shape(&self) -> PyShape {
        PyShape(self.0.output_shape().clone())
    }

    #[getter]
    fn is_certified_orthogonal_projector(&self) -> bool {
        self.0.is_certified_orthogonal_projector()
    }

    fn plus(&self, rhs: &Self) -> PyResult<Self> {
        self.0.plus(&rhs.0).map(Self).map_err(symrs_error)
    }

    /// Applies rhs first and then self.
    fn compose(&self, rhs: &Self) -> PyResult<Self> {
        self.0.compose(&rhs.0).map(Self).map_err(symrs_error)
    }

    fn adjoint(&self) -> Self {
        Self(self.0.adjoint())
    }

    fn apply(&self, py: Python<'_>, direction: &PyMatrixExpr) -> PyResult<PyMatrixExpr> {
        py.detach(|| self.0.apply(&direction.0))
            .map(PyMatrixExpr)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        let label = if self.0.is_certified_orthogonal_projector() {
            "P"
        } else {
            "L"
        };
        let input = shape_latex(self.0.input_shape());
        let output = shape_latex(self.0.output_shape());
        inline_math(&format!(
            r"mathcal{{{label}}}:mathbb{{R}}^{{{input}}}	omathbb{{R}}^{{{output}}}"
        ))
    }
}

/// Applies the derivative of a singular-value map specified by samples of h and h'.
/// U and V are the compact SVD frames, omitting all zero singular modes.
#[pyfunction(signature = (u, singular_values, v, direction, values, slopes, *, zero_slope=None))]
fn singular_spectral_frechet(
    u: &PyMatrix,
    singular_values: &Bound<'_, PyAny>,
    v: &PyMatrix,
    direction: &PyMatrix,
    values: &Bound<'_, PyAny>,
    slopes: &Bound<'_, PyAny>,
    zero_slope: Option<Scalar>,
) -> PyResult<PyMatrix> {
    let py = singular_values.py();
    let singular_values = exprs(singular_values)?;
    let values = exprs(values)?;
    let slopes = exprs(slopes)?;
    py.detach(|| {
        spectral_calculus::singular_spectral_frechet(
            u.symbolic(),
            &singular_values,
            v.symbolic(),
            direction.symbolic(),
            &values,
            &slopes,
            zero_slope.as_ref().map(|value| &value.0),
        )
    })
    .map(PyMatrix::from)
    .map_err(symrs_error)
}

/// Applies the derivative of h(s) = min(s, threshold) away from threshold crossings.
#[pyfunction]
fn hard_clip_frechet(
    py: Python<'_>,
    u: &PyMatrix,
    singular_values: &Bound<'_, PyAny>,
    v: &PyMatrix,
    direction: &PyMatrix,
    threshold: Scalar,
) -> PyResult<PyMatrix> {
    let singular_values = exprs(singular_values)?;
    py.detach(|| {
        spectral_calculus::hard_clip_frechet(
            u.symbolic(),
            &singular_values,
            v.symbolic(),
            direction.symbolic(),
            &threshold.0,
        )
    })
    .map(PyMatrix::from)
    .map_err(symrs_error)
}
