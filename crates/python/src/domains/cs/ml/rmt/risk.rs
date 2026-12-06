//! Exact ridge prediction risk and Gaussian activation statistics.

use pyo3::prelude::*;
use symrs_ml::rmt::risk::{
    FeatureTestLaw, GaussianActivation, IsotropicRidgeLimit, MAX_ACTIVATION_DEGREE,
    RandomFeaturePopulation, RidgeRisk, isotropic_ridge_limit as rust_isotropic_ridge_limit,
};

use crate::coerce::{Rows, Scalar, expr, fraction, guarded_matrix_rows, matrix, polynomial};
use crate::core::PyExpr;
use crate::support::symrs_error;

type InputRows = Vec<Vec<Scalar>>;
type TrainingSample = (InputRows, InputRows);

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyRidgeRisk>()?;
    module.add_class::<PyIsotropicRidgeLimit>()?;
    module.add_class::<PyGaussianActivation>()?;
    module.add_class::<PyFeatureTestLaw>()?;
    module.add("MAX_ACTIVATION_DEGREE", MAX_ACTIVATION_DEGREE)?;
    module.add_function(wrap_pyfunction!(isotropic_ridge_limit, module)?)?;
    module.add_function(wrap_pyfunction!(random_feature_test_covariance, module)?)?;
    module.add_function(wrap_pyfunction!(random_feature_ridge_risk, module)?)
}

/// Signal prediction error, excluding fresh test label noise.
#[pyclass(frozen, name = "RidgeRisk", module = "symrs.ml.rmt")]
struct PyRidgeRisk(RidgeRisk);

#[pymethods]
impl PyRidgeRisk {
    #[getter]
    fn squared_bias(&self) -> PyExpr {
        PyExpr::from_expr(self.0.squared_bias.clone())
    }

    #[getter]
    fn variance(&self) -> PyExpr {
        PyExpr::from_expr(self.0.variance.clone())
    }

    fn total(&self) -> PyExpr {
        PyExpr::from_expr(self.0.total())
    }
}

/// Isotropic Gaussian ridge limit and its transform m(z) = integral (t-z)^(-1) dMP(t).
#[pyclass(frozen, name = "IsotropicRidgeLimit", module = "symrs.ml.rmt")]
struct PyIsotropicRidgeLimit(IsotropicRidgeLimit);

#[pymethods]
impl PyIsotropicRidgeLimit {
    #[getter]
    fn stieltjes(&self) -> PyExpr {
        PyExpr::from_expr(self.0.stieltjes.clone())
    }

    #[getter]
    fn stieltjes_derivative(&self) -> PyExpr {
        PyExpr::from_expr(self.0.stieltjes_derivative.clone())
    }

    #[getter]
    fn risk(&self) -> PyRidgeRisk {
        PyRidgeRisk(self.0.risk.clone())
    }
}

/// The exact Gaussian Stein decomposition of a rational univariate polynomial.
#[pyclass(frozen, name = "GaussianActivation", module = "symrs.ml.rmt")]
struct PyGaussianActivation(GaussianActivation);

#[pymethods]
impl PyGaussianActivation {
    #[staticmethod]
    fn from_polynomial(polynomial_expression: &Bound<'_, PyAny>) -> PyResult<Self> {
        let value = polynomial(polynomial_expression)?;
        polynomial_expression
            .py()
            .detach(|| GaussianActivation::from_polynomial(&value))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn mean(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.mean())
    }

    #[getter]
    fn linear_coefficient(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.linear_coefficient())
    }

    #[getter]
    fn residual_variance(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let value = py.detach(|| self.0.residual_variance());
        fraction(py, &value)
    }

    fn has_no_quadratic_hermite_term(&self) -> bool {
        self.0.has_no_quadratic_hermite_term()
    }

    fn centered_covariance(&self, py: Python<'_>, correlation: Scalar) -> PyResult<PyExpr> {
        py.detach(|| self.0.centered_covariance(&correlation.0))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Gaussian-surrogate limit for a zero linear coefficient and positive residual variance.
    fn isotropic_gaussian_surrogate_limit(
        &self,
        py: Python<'_>,
        feature_aspect_ratio: Scalar,
        penalty: Scalar,
        signal_power: Scalar,
        noise_variance: Scalar,
    ) -> PyResult<PyRidgeRisk> {
        py.detach(|| {
            self.0.isotropic_gaussian_surrogate_limit(
                &feature_aspect_ratio.0,
                &penalty.0,
                &signal_power.0,
                &noise_variance.0,
            )
        })
        .map(PyRidgeRisk)
        .map_err(symrs_error)
    }

    /// Common nonlinear and surrogate limit for an orthonormal frame orthogonal to the teacher.
    fn orthonormal_projection_ridge_limit(
        &self,
        py: Python<'_>,
        feature_aspect_ratio: Scalar,
        penalty: Scalar,
        signal_power: Scalar,
        noise_variance: Scalar,
    ) -> PyResult<PyRidgeRisk> {
        py.detach(|| {
            self.0.orthonormal_projection_ridge_limit(
                &feature_aspect_ratio.0,
                &penalty.0,
                &signal_power.0,
                &noise_variance.0,
            )
        })
        .map(PyRidgeRisk)
        .map_err(symrs_error)
    }
}

#[pyclass(
    eq,
    from_py_object,
    frozen,
    name = "FeatureTestLaw",
    module = "symrs.ml.rmt"
)]
#[derive(Clone, Copy, PartialEq)]
enum PyFeatureTestLaw {
    Nonlinear,
    GaussianSurrogate,
}

impl From<PyFeatureTestLaw> for FeatureTestLaw {
    fn from(value: PyFeatureTestLaw) -> Self {
        match value {
            PyFeatureTestLaw::Nonlinear => Self::Nonlinear,
            PyFeatureTestLaw::GaussianSurrogate => Self::GaussianSurrogate,
        }
    }
}

/// Limit for isotropic Gaussian features with dimension/sample-size ratio `aspect_ratio`.
#[pyfunction]
fn isotropic_ridge_limit(
    py: Python<'_>,
    aspect_ratio: Scalar,
    penalty: Scalar,
    signal_power: Scalar,
    noise_variance: Scalar,
) -> PyResult<PyIsotropicRidgeLimit> {
    py.detach(|| {
        rust_isotropic_ridge_limit(
            &aspect_ratio.0,
            &penalty.0,
            &signal_power.0,
            &noise_variance.0,
        )
    })
    .map(PyIsotropicRidgeLimit)
    .map_err(symrs_error)
}

/// Held-out feature covariance for unit direction rows and a column teacher vector.
#[pyfunction]
fn random_feature_test_covariance(
    py: Python<'_>,
    activation: &PyGaussianActivation,
    directions: InputRows,
    teacher: InputRows,
    law: PyFeatureTestLaw,
) -> PyResult<Rows> {
    let covariance = py.detach(|| {
        let population =
            RandomFeaturePopulation::new(&activation.0, &matrix(directions)?, &matrix(teacher)?)
                .map_err(symrs_error)?;
        population.test_covariance(law.into()).map_err(symrs_error)
    })?;
    guarded_matrix_rows(&covariance)
}

/// Exact conditional ridge risk for `sample = (centered_features, noiseless_label_column)`.
#[pyfunction]
fn random_feature_ridge_risk(
    activation: &PyGaussianActivation,
    directions: InputRows,
    teacher: InputRows,
    sample: TrainingSample,
    penalty: &Bound<'_, PyAny>,
    noise_variance: Scalar,
    test_law: PyFeatureTestLaw,
) -> PyResult<PyRidgeRisk> {
    let penalty_value = expr(penalty)?;
    let (features, noiseless_labels) = sample;
    penalty.py().detach(|| {
        let population =
            RandomFeaturePopulation::new(&activation.0, &matrix(directions)?, &matrix(teacher)?)
                .map_err(symrs_error)?;
        population
            .ridge_risk(
                &matrix(features)?,
                &matrix(noiseless_labels)?,
                &penalty_value,
                &noise_variance.0,
                test_law.into(),
            )
            .map(PyRidgeRisk)
            .map_err(symrs_error)
    })
}
