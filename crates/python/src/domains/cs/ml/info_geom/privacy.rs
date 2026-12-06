//! Exact privacy-bound composition, conversion, amplification, and Gaussian tradeoff curves.

use pyo3::prelude::*;
use symrs_ml::info_geom::privacy::{
    ApproxDpBound, GaussianDp, GaussianThreshold, MAX_SUBSAMPLED_GAUSSIAN_ORDER, RdpBound,
};

use crate::coerce::{fraction, rational};
use crate::core::PyExpr;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyRdpBound>()?;
    module.add_class::<PyApproxDpBound>()?;
    module.add_class::<PyGaussianDp>()?;
    module.add(
        "MAX_SUBSAMPLED_GAUSSIAN_ORDER",
        MAX_SUBSAMPLED_GAUSSIAN_ORDER,
    )
}

/// A numerical guarantee at a fixed Rényi order, in both directions.
#[pyclass(frozen, eq, name = "RdpBound", module = "symrs.ml.info_geom")]
#[derive(PartialEq, Eq)]
struct PyRdpBound(RdpBound);

#[pymethods]
impl PyRdpBound {
    /// Construct parameters for an assumed guarantee, not a mechanism certificate.
    #[staticmethod]
    fn from_assumed_guarantee(
        order: &Bound<'_, PyAny>,
        epsilon: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        RdpBound::from_assumed_guarantee(&rational(order)?, &rational(epsilon)?)
            .map(Self)
            .map_err(symrs_error)
    }

    /// The exact (order, epsilon) pair.
    fn parameters(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let (order, epsilon) = self.0.parameters();
        Ok((fraction(py, order)?, fraction(py, epsilon)?))
    }

    fn compose_adaptive(&self, py: Python<'_>, next: &Self) -> PyResult<Self> {
        py.detach(|| self.0.compose_adaptive(&next.0))
            .map(Self)
            .map_err(symrs_error)
    }

    fn to_approximate_dp(
        &self,
        py: Python<'_>,
        delta: &Bound<'_, PyAny>,
    ) -> PyResult<PyApproxDpBound> {
        let delta = rational(delta)?;
        py.detach(|| self.0.to_approximate_dp(&delta))
            .map(PyApproxDpBound)
            .map_err(symrs_error)
    }
}

/// Exact epsilon and delta parameters for a symmetric approximate-DP guarantee.
#[pyclass(frozen, eq, name = "ApproxDpBound", module = "symrs.ml.info_geom")]
#[derive(PartialEq, Eq)]
struct PyApproxDpBound(ApproxDpBound);

#[pymethods]
impl PyApproxDpBound {
    /// Construct parameters for an assumed guarantee, not a mechanism certificate.
    #[staticmethod]
    fn from_assumed_guarantee(
        epsilon: &Bound<'_, PyAny>,
        delta: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        ApproxDpBound::from_assumed_guarantee(&rational(epsilon)?, &rational(delta)?)
            .map(Self)
            .map_err(symrs_error)
    }

    /// The (exact symbolic epsilon, rational delta) pair.
    fn parameters(&self, py: Python<'_>) -> PyResult<(PyExpr, Py<PyAny>)> {
        let (epsilon, delta) = self.0.parameters();
        Ok((PyExpr::from_expr(epsilon.clone()), fraction(py, delta)?))
    }

    /// Poisson amplification for add/remove adjacency.
    fn amplify_poisson_add_remove(
        &self,
        py: Python<'_>,
        inclusion_probability: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let probability = rational(inclusion_probability)?;
        py.detach(|| self.0.amplify_poisson_add_remove(&probability))
            .map(Self)
            .map_err(symrs_error)
    }
}

/// The Gaussian DP reference experiment with an exact squared standardized shift.
#[pyclass(frozen, eq, name = "GaussianDp", module = "symrs.ml.info_geom")]
#[derive(PartialEq, Eq)]
struct PyGaussianDp(GaussianDp);

#[pymethods]
impl PyGaussianDp {
    #[new]
    fn new(mu: &Bound<'_, PyAny>) -> PyResult<Self> {
        GaussianDp::new(&rational(mu)?)
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn from_gaussian_noise(
        l2_sensitivity: &Bound<'_, PyAny>,
        noise_stddev: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        GaussianDp::from_gaussian_noise(&rational(l2_sensitivity)?, &rational(noise_stddev)?)
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn mu_squared(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.mu_squared())
    }

    fn rdp(&self, py: Python<'_>, order: &Bound<'_, PyAny>) -> PyResult<PyRdpBound> {
        let order = rational(order)?;
        py.detach(|| self.0.rdp(&order))
            .map(PyRdpBound)
            .map_err(symrs_error)
    }

    /// Return the exact (type-I error, minimal type-II error) parametrized by
    /// a symbol name; "-inf" and "+inf" select the two endpoints.
    fn tradeoff(&self, py: Python<'_>, threshold: &str) -> (PyExpr, PyExpr) {
        let threshold = match threshold {
            "-inf" => GaussianThreshold::NegativeInfinity,
            "+inf" => GaussianThreshold::PositiveInfinity,
            name => GaussianThreshold::RealParameter(name),
        };
        let (alpha, beta) = py.detach(|| self.0.tradeoff(threshold));
        (PyExpr::from_expr(alpha), PyExpr::from_expr(beta))
    }

    /// Compose independent Gaussian reference experiments, not adaptive ones.
    #[staticmethod]
    fn compose_independent(py: Python<'_>, bounds: Vec<PyRef<'_, Self>>) -> Self {
        let bounds: Vec<_> = bounds.iter().map(|bound| bound.0.clone()).collect();
        Self(py.detach(|| GaussianDp::compose_independent(&bounds)))
    }

    /// Directed Rényi divergence of the Poisson mixture against the baseline Gaussian.
    fn poisson_mixture_forward_rdp(
        &self,
        py: Python<'_>,
        order: i32,
        inclusion_probability: &Bound<'_, PyAny>,
    ) -> PyResult<PyExpr> {
        let probability = rational(inclusion_probability)?;
        py.detach(|| self.0.poisson_mixture_forward_rdp(order, &probability))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
}
