//! Exact multivariate probability laws and conjugate updates.

use pyo3::prelude::*;
use symrs_stats as stats;

use crate::coerce::{Rows, Scalar, expressions, guarded_matrix_rows, matrix, scalars};
use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex, matrix_latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<MultivariateNormal>()?;
    module.add_class::<Dirichlet>()?;
    module.add_class::<Wishart>()?;
    module.add_class::<NormalInverseWishart>()?;
    Ok(())
}

/// A Gaussian law with a positive-definite covariance matrix.
#[pyclass(frozen, module = "symrs.stats")]
struct MultivariateNormal(stats::MultivariateNormal);

#[pymethods]
impl MultivariateNormal {
    fn _repr_latex_(&self) -> String {
        let mean = bmatrix(self.0.mean().iter().map(|value| [latex(value)]));
        inline_math(&format!(
            r"\mathcal{{N}}\left({mean}, {}\right)",
            matrix_latex(self.0.covariance())
        ))
    }

    #[new]
    fn new(py: Python<'_>, mean: Vec<Scalar>, covariance: Vec<Vec<Scalar>>) -> PyResult<Self> {
        py.detach(|| {
            stats::MultivariateNormal::new(scalars(mean), matrix(covariance)?)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[getter]
    fn mean(&self) -> Vec<PyExpr> {
        expressions(self.0.mean().iter().cloned())
    }

    #[getter]
    fn covariance(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| guarded_matrix_rows(self.0.covariance()))
    }

    /// Return the natural log density at a point in coordinate order.
    fn log_pdf(&self, py: Python<'_>, x: Vec<Scalar>) -> PyResult<PyExpr> {
        py.detach(|| self.0.log_pdf(&scalars(x)))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Keep the given zero-based coordinates, in the requested order.
    fn marginal(&self, py: Python<'_>, indices: Vec<usize>) -> PyResult<Self> {
        py.detach(|| self.0.marginal(&indices))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Condition on zero-based coordinates paired with their observation values.
    fn condition(
        &self,
        py: Python<'_>,
        observed: Vec<usize>,
        values: Vec<Scalar>,
    ) -> PyResult<Self> {
        py.detach(|| self.0.condition(&observed, &scalars(values)))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Return the law of `linear @ x + offset` for a full-row-rank transformation.
    fn affine_pushforward(
        &self,
        py: Python<'_>,
        linear: Vec<Vec<Scalar>>,
        offset: Vec<Scalar>,
    ) -> PyResult<Self> {
        py.detach(|| {
            self.0
                .affine_pushforward(&matrix(linear)?, &scalars(offset))
                .map(Self)
                .map_err(symrs_error)
        })
    }

    /// Return differential entropy in nats.
    fn entropy(&self, py: Python<'_>) -> PyExpr {
        py.detach(|| PyExpr::from_expr(self.0.entropy()))
    }

    /// Return the directed divergence `D_KL(self || reference)` in nats.
    fn kl_divergence(&self, py: Python<'_>, reference: &Self) -> PyResult<PyExpr> {
        py.detach(|| self.0.kl_divergence(&reference.0))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
}

/// A Dirichlet law with one positive concentration per category.
#[pyclass(frozen, module = "symrs.stats")]
struct Dirichlet(stats::Dirichlet);

#[pymethods]
impl Dirichlet {
    fn _repr_latex_(&self) -> String {
        let concentration = self
            .0
            .concentration()
            .iter()
            .map(latex)
            .collect::<Vec<_>>()
            .join(", ");
        inline_math(&format!(
            r"\operatorname{{Dirichlet}}\left({concentration}\right)"
        ))
    }

    #[new]
    fn new(py: Python<'_>, concentration: Vec<Scalar>) -> PyResult<Self> {
        py.detach(|| stats::Dirichlet::new(scalars(concentration)))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn concentration(&self, py: Python<'_>) -> Vec<PyExpr> {
        py.detach(|| expressions(self.0.concentration().iter().cloned()))
    }

    fn mean(&self, py: Python<'_>) -> Vec<PyExpr> {
        py.detach(|| expressions(self.0.mean()))
    }

    fn variance(&self, py: Python<'_>) -> Vec<PyExpr> {
        py.detach(|| expressions(self.0.variance()))
    }

    fn covariance(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| guarded_matrix_rows(&self.0.covariance().map_err(symrs_error)?))
    }

    /// Return differential entropy in nats on the first `k - 1` simplex coordinates.
    fn entropy(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.entropy())
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Return the posterior from one nonnegative count per category.
    fn observe_counts(&self, py: Python<'_>, counts: Vec<u64>) -> PyResult<Self> {
        py.detach(|| self.0.observe_counts(&counts))
            .map(Self)
            .map_err(symrs_error)
    }
}

/// A real Wishart law with positive-definite scale and degrees of freedom above `d - 1`.
#[pyclass(frozen, module = "symrs.stats")]
struct Wishart(stats::Wishart);

#[pymethods]
impl Wishart {
    fn _repr_latex_(&self) -> String {
        let (degrees, scale) = self.0.parameters();
        inline_math(&format!(
            r"\operatorname{{Wishart}}\left({}, {}\right)",
            latex(degrees),
            matrix_latex(scale)
        ))
    }

    #[new]
    fn new(py: Python<'_>, degrees_of_freedom: Scalar, scale: Vec<Vec<Scalar>>) -> PyResult<Self> {
        py.detach(|| {
            stats::Wishart::new(degrees_of_freedom.0, matrix(scale)?)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    fn mean(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| guarded_matrix_rows(&self.0.mean().map_err(symrs_error)?))
    }

    /// Return the matrix of componentwise variances.
    fn variance(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| guarded_matrix_rows(&self.0.variance().map_err(symrs_error)?))
    }

    /// Return the natural logarithm of the density denominator.
    fn log_normalizer(&self, py: Python<'_>) -> PyExpr {
        py.detach(|| PyExpr::from_expr(self.0.log_normalizer()))
    }
}

/// The conjugate joint prior for a Gaussian mean and covariance.
#[pyclass(frozen, module = "symrs.stats")]
struct NormalInverseWishart(stats::NormalInverseWishart);

#[pymethods]
impl NormalInverseWishart {
    fn _repr_latex_(&self) -> String {
        let location = bmatrix(self.0.location().iter().map(|value| [latex(value)]));
        inline_math(&format!(
            r"\operatorname{{NormalInverseWishart}}\left({location}, {}, {}, {}\right)",
            latex(self.0.kappa()),
            latex(self.0.degrees_of_freedom()),
            matrix_latex(self.0.scale())
        ))
    }

    #[new]
    fn new(
        py: Python<'_>,
        location: Vec<Scalar>,
        kappa: Scalar,
        degrees_of_freedom: Scalar,
        scale: Vec<Vec<Scalar>>,
    ) -> PyResult<Self> {
        py.detach(|| {
            stats::NormalInverseWishart::new(
                scalars(location),
                kappa.0,
                degrees_of_freedom.0,
                matrix(scale)?,
            )
            .map(Self)
            .map_err(symrs_error)
        })
    }

    #[getter]
    fn location(&self) -> Vec<PyExpr> {
        expressions(self.0.location().iter().cloned())
    }

    #[getter]
    fn kappa(&self) -> PyExpr {
        PyExpr::from_expr(self.0.kappa().clone())
    }

    #[getter]
    fn degrees_of_freedom(&self) -> PyExpr {
        PyExpr::from_expr(self.0.degrees_of_freedom().clone())
    }

    #[getter]
    fn scale(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| guarded_matrix_rows(self.0.scale()))
    }

    /// Return the posterior from independent observation rows; an empty batch leaves it unchanged.
    fn observe(&self, py: Python<'_>, samples: Vec<Vec<Scalar>>) -> PyResult<Self> {
        py.detach(|| {
            let samples: Vec<_> = samples.into_iter().map(scalars).collect();
            self.0.observe(&samples)
        })
        .map(Self)
        .map_err(symrs_error)
    }
}
