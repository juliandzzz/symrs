//! Infinite-width NNGP/NTK recursions and their exact Gaussian functionals.

use pyo3::prelude::*;
use symrs::Expr;
use symrs_ml::scaling::kernels::{
    Activation, Affine, GaussianExpectation, Kernel, Parameter,
    learned_attention as rust_learned_attention,
};

use crate::coerce::{Rows, Scalar, exprs, guarded_matrix_rows, matrix, wrap_exprs};
use crate::core::PyExpr;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyParameter>()?;
    module.add_class::<PyAffine>()?;
    module.add_class::<PyActivation>()?;
    module.add_class::<PyKernel>()?;
    module.add_class::<PyGaussianExpectation>()?;
    module.add_function(wrap_pyfunction!(learned_attention, module)?)
}

/// A fixed variance multiplier with trainable or frozen underlying weights.
#[pyclass(frozen, name = "Parameter", module = "symrs.ml.scaling")]
struct PyParameter(Parameter);

#[pymethods]
impl PyParameter {
    #[staticmethod]
    fn trainable(variance: Scalar) -> Self {
        Self(Parameter::Trainable(variance.0))
    }

    #[staticmethod]
    fn frozen(variance: Scalar) -> Self {
        Self(Parameter::Frozen(variance.0))
    }
}

/// An independent centered Gaussian affine projection in NTK parameterization.
#[pyclass(frozen, name = "Affine", module = "symrs.ml.scaling")]
struct PyAffine(Affine);

#[pymethods]
impl PyAffine {
    #[new]
    fn new(weight: &PyParameter, bias: &PyParameter) -> PyResult<Self> {
        Affine::new(weight.0.clone(), bias.0.clone())
            .map(Self)
            .map_err(symrs_error)
    }
}

#[pyclass(
    eq,
    from_py_object,
    frozen,
    name = "Activation",
    module = "symrs.ml.scaling"
)]
#[derive(Clone, Copy, PartialEq)]
enum PyActivation {
    Relu,
    Erf,
}

impl From<PyActivation> for Activation {
    fn from(value: PyActivation) -> Self {
        match value {
            PyActivation::Relu => Self::Relu,
            PyActivation::Erf => Self::Erf,
        }
    }
}

/// NNGP second moments and NTK inner products on the same ordered sites.
#[pyclass(frozen, eq, name = "Kernel", module = "symrs.ml.scaling")]
#[derive(PartialEq)]
struct PyKernel(Kernel);

#[pymethods]
impl PyKernel {
    #[new]
    fn new(py: Python<'_>, nngp: Vec<Vec<Scalar>>, ntk: Vec<Vec<Scalar>>) -> PyResult<Self> {
        py.detach(|| {
            Kernel::new(matrix(nngp)?, matrix(ntk)?)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[getter]
    fn nngp(&self) -> PyResult<Rows> {
        guarded_matrix_rows(self.0.nngp())
    }

    #[getter]
    fn ntk(&self) -> PyResult<Rows> {
        guarded_matrix_rows(self.0.ntk())
    }

    fn project(&self, py: Python<'_>, affine: &PyAffine) -> PyResult<Self> {
        py.detach(|| self.0.project(&affine.0))
            .map(Self)
            .map_err(symrs_error)
    }

    fn activate(&self, py: Python<'_>, activation: PyActivation) -> PyResult<Self> {
        py.detach(|| self.0.activate(activation.into()))
            .map(Self)
            .map_err(symrs_error)
    }

    fn add_residual(&self, py: Python<'_>, branch: &Self) -> PyResult<Self> {
        py.detach(|| self.0.add_residual(&branch.0))
            .map(Self)
            .map_err(symrs_error)
    }

    fn frozen_attention(
        &self,
        py: Python<'_>,
        mask: Vec<Vec<bool>>,
        value: &PyAffine,
        output: &PyAffine,
    ) -> PyResult<Self> {
        py.detach(|| {
            let mask: Vec<_> = mask.iter().map(Vec::as_slice).collect();
            self.0.frozen_attention(&mask, &value.0, &output.0)
        })
        .map(Self)
        .map_err(symrs_error)
    }
}

/// A decoded centered Gaussian functional; the covariance is not certified by decoding.
#[pyclass(frozen, name = "GaussianExpectation", module = "symrs.ml.scaling")]
struct PyGaussianExpectation(Expr);

#[pymethods]
impl PyGaussianExpectation {
    #[staticmethod]
    fn from_expr(expression: Scalar) -> Option<Self> {
        GaussianExpectation::from_expr(&expression.0)?;
        Some(Self(expression.0))
    }

    #[getter]
    fn coordinates(&self) -> Vec<PyExpr> {
        wrap_exprs(self.view().coordinates().iter().cloned())
    }

    /// Square covariance in row-major order.
    #[getter]
    fn covariance(&self) -> Vec<PyExpr> {
        wrap_exprs(self.view().covariance().iter().cloned())
    }

    #[getter]
    fn integrand(&self) -> PyExpr {
        PyExpr::from_expr(self.view().integrand().clone())
    }

    /// Forms f(Lz) with the supplied factor L, whose LLᵀ must equal the covariance.
    fn pullback(&self, factor: Vec<Vec<Scalar>>, normal: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        let coordinates = exprs(normal)?;
        normal.py().detach(|| {
            self.view()
                .pullback(&matrix(factor)?, &coordinates)
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }
}

impl PyGaussianExpectation {
    fn view(&self) -> GaussianExpectation<'_> {
        GaussianExpectation::from_expr(&self.0)
            .expect("the stored immutable node was decoded at construction")
    }
}

/// Single-head infinite-width learned-score attention with independent Q, K, and V branches.
#[pyfunction]
fn learned_attention(
    py: Python<'_>,
    query: &PyKernel,
    key: &PyKernel,
    value: &PyKernel,
    mask: Vec<Vec<bool>>,
    output: &PyAffine,
) -> PyResult<PyKernel> {
    py.detach(|| {
        let mask: Vec<_> = mask.iter().map(Vec::as_slice).collect();
        rust_learned_attention(&query.0, &key.0, &value.0, &mask, &output.0)
    })
    .map(PyKernel)
    .map_err(symrs_error)
}
