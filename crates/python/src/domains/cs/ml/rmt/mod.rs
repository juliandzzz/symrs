//! Exact free probability, spectral equations, and random-feature risk.

use num_bigint::BigInt;
use pyo3::prelude::*;
use symrs::Expr;
use symrs_ml::rmt::spectral::{MAX_GINIBRE_FACTORS, SpectralLaw};
use symrs_ml::rmt::{FormalSeries, Moments, NonCrossingPartition};

use crate::coerce::{Scalar, exprs, rational, wrap_exprs};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::support::symrs_error;

mod risk;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyNonCrossingPartition>()?;
    module.add_class::<PyMoments>()?;
    module.add_class::<PyFormalSeries>()?;
    module.add_class::<PySpectralLaw>()?;
    module.add("MAX_GINIBRE_FACTORS", MAX_GINIBRE_FACTORS)?;
    risk::register(module)
}

/// The noncrossing partition lattice of zero-based circular vertices.
#[pyclass(
    frozen,
    eq,
    hash,
    name = "NonCrossingPartition",
    module = "symrs.ml.rmt"
)]
#[derive(Eq, Hash, PartialEq)]
struct PyNonCrossingPartition(NonCrossingPartition);

#[pymethods]
impl PyNonCrossingPartition {
    #[staticmethod]
    fn from_blocks(py: Python<'_>, n: usize, blocks: Vec<Vec<usize>>) -> PyResult<Self> {
        py.detach(|| NonCrossingPartition::from_blocks(n, &blocks))
            .map(Self)
            .map_err(symrs_error)
    }

    fn blocks(&self, py: Python<'_>) -> Vec<Vec<usize>> {
        py.detach(|| self.0.blocks())
    }

    /// Lazily visits the lattice from one block to the discrete partition.
    #[staticmethod]
    fn enumerate(py: Python<'_>, n: usize) -> PyPartitionIter {
        PyPartitionIter(Box::new(py.detach(|| NonCrossingPartition::enumerate(n))))
    }

    fn refines(&self, py: Python<'_>, upper: &Self) -> bool {
        py.detach(|| self.0.refines(&upper.0))
    }

    fn meet(&self, py: Python<'_>, other: &Self) -> Option<Self> {
        py.detach(|| self.0.meet(&other.0)).map(Self)
    }

    fn join(&self, py: Python<'_>, other: &Self) -> Option<Self> {
        py.detach(|| self.0.join(&other.0)).map(Self)
    }

    fn kreweras_complement(&self, py: Python<'_>) -> Self {
        Self(py.detach(|| self.0.kreweras_complement()))
    }

    fn mobius_to(&self, py: Python<'_>, upper: &Self) -> BigInt {
        py.detach(|| self.0.mobius_to(&upper.0))
    }
}

#[pyclass(name = "_NonCrossingPartitionIterator", module = "symrs.ml.rmt")]
struct PyPartitionIter(Box<dyn Iterator<Item = NonCrossingPartition> + Send + Sync>);

#[pymethods]
impl PyPartitionIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> Option<PyNonCrossingPartition> {
        py.detach(|| self.0.next()).map(PyNonCrossingPartition)
    }
}

/// A prefix of positive-order moments; the zeroth moment is implicit.
#[pyclass(frozen, eq, name = "Moments", module = "symrs.ml.rmt")]
#[derive(Eq, PartialEq)]
struct PyMoments(Moments);

#[pymethods]
impl PyMoments {
    #[staticmethod]
    fn from_coefficients(coefficients: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(Moments::from_coefficients(exprs(coefficients)?)))
    }

    #[staticmethod]
    fn from_free_cumulants(cumulants: &Bound<'_, PyAny>) -> PyResult<Self> {
        let values = exprs(cumulants)?;
        Ok(Self(
            cumulants
                .py()
                .detach(|| Moments::from_free_cumulants(&values)),
        ))
    }

    fn coefficients(&self) -> Vec<PyExpr> {
        wrap_exprs(self.0.coefficients().iter().cloned())
    }

    fn free_cumulants(&self, py: Python<'_>) -> Vec<PyExpr> {
        wrap_exprs(py.detach(|| self.0.free_cumulants()))
    }

    fn r_transform(&self, py: Python<'_>) -> PyFormalSeries {
        PyFormalSeries(py.detach(|| self.0.r_transform()))
    }

    fn s_transform(&self, py: Python<'_>) -> PyResult<PyFormalSeries> {
        py.detach(|| self.0.s_transform())
            .map(PyFormalSeries)
            .map_err(symrs_error)
    }

    fn free_additive_convolution(&self, py: Python<'_>, other: &Self) -> Self {
        Self(py.detach(|| self.0.free_additive_convolution(&other.0)))
    }

    fn free_multiplicative_convolution(&self, py: Python<'_>, other: &Self) -> Self {
        Self(py.detach(|| self.0.free_multiplicative_convolution(&other.0)))
    }
}

/// A finite series prefix in increasing order, starting at degree zero.
#[pyclass(frozen, eq, name = "FormalSeries", module = "symrs.ml.rmt")]
#[derive(Eq, PartialEq)]
struct PyFormalSeries(FormalSeries);

#[pymethods]
impl PyFormalSeries {
    fn coefficients(&self) -> Vec<PyExpr> {
        wrap_exprs(self.0.coefficients().iter().cloned())
    }

    fn truncation_polynomial(&self, py: Python<'_>, variable: Scalar) -> PyExpr {
        PyExpr::from_expr(py.detach(|| self.0.truncation_polynomial(&variable.0)))
    }
}

/// Algebraic law for the Cauchy transform normalized by g(z) ~ 1/z.
#[pyclass(frozen, name = "SpectralLaw", module = "symrs.ml.rmt")]
struct PySpectralLaw(SpectralLaw);

#[pymethods]
impl PySpectralLaw {
    #[staticmethod]
    fn semicircle(variance: &Bound<'_, PyAny>) -> PyResult<Self> {
        SpectralLaw::semicircle(rational(variance)?)
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn marchenko_pastur(aspect: &Bound<'_, PyAny>) -> PyResult<Self> {
        SpectralLaw::marchenko_pastur(rational(aspect)?)
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn free_poisson(rate: &Bound<'_, PyAny>, jump: &Bound<'_, PyAny>) -> PyResult<Self> {
        SpectralLaw::free_poisson(rational(rate)?, rational(jump)?)
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn ginibre_product(factors: u32) -> PyResult<Self> {
        SpectralLaw::ginibre_product(factors)
            .map(Self)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        let residual = self
            .0
            .stieltjes_residual(&Expr::symbol("z"), &Expr::symbol("g"));
        inline_math(&format!(
            r"{} = 0,\qquad g = G(z),\quad zG(z) \to 1 \quad (z \to \infty)",
            latex(&residual),
        ))
    }

    fn stieltjes_residual(&self, py: Python<'_>, z: Scalar, g: Scalar) -> PyExpr {
        PyExpr::from_expr(py.detach(|| self.0.stieltjes_residual(&z.0, &g.0)))
    }
}
