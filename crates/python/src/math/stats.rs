//! Exact probability laws, conjugate Bayes updates, and factor graphs.

mod graphical;
mod multivariate;

use pyo3::prelude::*;
use symrs::{Assumptions, Piecewise, PiecewiseEvaluation, Predicate};
use symrs_stats::{Distribution as Law, bayes, info};

use crate::coerce::{Rows, Scalar, Variable, matrix_rows, scalars};
use crate::core::PyExpr;
use crate::core::latex::{escape_latex_text, inline_math, latex};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Distribution>()?;
    module.add_class::<PiecewiseValue>()?;
    module.add_class::<NormalInverseGamma>()?;
    multivariate::register(module)?;
    graphical::register(module)?;
    module.add_function(wrap_pyfunction!(beta_binomial, module)?)?;
    module.add_function(wrap_pyfunction!(gamma_poisson, module)?)?;
    module.add_function(wrap_pyfunction!(normal_normal, module)?)?;
    module.add_function(wrap_pyfunction!(normal_inverse_gamma, module)?)?;
    module.add_function(wrap_pyfunction!(entropy, module)?)?;
    module.add_function(wrap_pyfunction!(kl_divergence, module)?)?;
    module.add_function(wrap_pyfunction!(fisher_information, module)?)?;
    module.add_function(wrap_pyfunction!(shannon_entropy, module)?)?;
    Ok(())
}

/// An exact continuous or discrete probability law.
#[pyclass(frozen, module = "symrs.systems")]
struct Distribution(Law);

#[pymethods]
impl Distribution {
    fn _repr_latex_(&self) -> String {
        let (family, parameters) = self.0.family_and_parameters();
        let parameters = parameters
            .iter()
            .map(|(_, value)| latex(value))
            .collect::<Vec<_>>()
            .join(", ");
        inline_math(&format!(
            r"\operatorname{{{}}}\left({parameters}\right)",
            escape_latex_text(family)
        ))
    }

    fn _repr_html_(&self) -> String {
        let (family, parameters) = self.0.family_and_parameters();
        let rows = parameters
            .iter()
            .map(|(name, value)| (*name, value.to_string()))
            .collect::<Vec<_>>();
        html::card(family, "Probability distribution", &rows)
    }

    #[staticmethod]
    fn normal(py: Python<'_>, mean: Scalar, variance: Scalar) -> PyResult<Self> {
        py.detach(|| {
            Law::normal(mean.0, variance.0)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[staticmethod]
    fn log_normal(py: Python<'_>, log_mean: Scalar, log_variance: Scalar) -> PyResult<Self> {
        py.detach(|| {
            Law::log_normal(log_mean.0, log_variance.0)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[staticmethod]
    fn exponential(py: Python<'_>, rate: Scalar) -> PyResult<Self> {
        py.detach(|| Law::exponential(rate.0).map(Self).map_err(symrs_error))
    }

    #[staticmethod]
    fn gamma(py: Python<'_>, shape: Scalar, rate: Scalar) -> PyResult<Self> {
        py.detach(|| Law::gamma(shape.0, rate.0).map(Self).map_err(symrs_error))
    }

    #[staticmethod]
    fn beta(py: Python<'_>, alpha: Scalar, beta: Scalar) -> PyResult<Self> {
        py.detach(|| Law::beta(alpha.0, beta.0).map(Self).map_err(symrs_error))
    }

    #[staticmethod]
    fn uniform(py: Python<'_>, lower: Scalar, upper: Scalar) -> PyResult<Self> {
        py.detach(|| {
            Law::uniform(lower.0, upper.0)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[staticmethod]
    fn chi_squared(py: Python<'_>, degrees_of_freedom: Scalar) -> PyResult<Self> {
        py.detach(|| {
            Law::chi_squared(degrees_of_freedom.0)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[staticmethod]
    fn cauchy(py: Python<'_>, location: Scalar, scale: Scalar) -> PyResult<Self> {
        py.detach(|| {
            Law::cauchy(location.0, scale.0)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[staticmethod]
    fn poisson(py: Python<'_>, rate: Scalar) -> PyResult<Self> {
        py.detach(|| Law::poisson(rate.0).map(Self).map_err(symrs_error))
    }

    #[staticmethod]
    fn geometric(py: Python<'_>, p: Scalar) -> PyResult<Self> {
        py.detach(|| Law::geometric(p.0).map(Self).map_err(symrs_error))
    }

    #[staticmethod]
    fn binomial(py: Python<'_>, trials: u64, p: Scalar) -> PyResult<Self> {
        py.detach(|| Law::binomial(trials, p.0).map(Self).map_err(symrs_error))
    }

    #[staticmethod]
    fn bernoulli(py: Python<'_>, p: Scalar) -> PyResult<Self> {
        py.detach(|| Law::bernoulli(p.0).map(Self).map_err(symrs_error))
    }

    fn pdf(&self, py: Python<'_>, x: Scalar) -> PyResult<Py<PyAny>> {
        let value = py.detach(|| self.0.pdf(&x.0).map_err(symrs_error))?;
        piecewise_result(py, value)
    }

    fn cdf(&self, py: Python<'_>, x: Scalar) -> PyResult<Py<PyAny>> {
        let value = py.detach(|| self.0.cdf(&x.0).map_err(symrs_error))?;
        piecewise_result(py, value)
    }

    fn pmf(&self, py: Python<'_>, x: Scalar) -> PyResult<Py<PyAny>> {
        let value = py.detach(|| self.0.pmf_at(&x.0).map_err(symrs_error))?;
        piecewise_result(py, value)
    }

    fn mgf(&self, py: Python<'_>, t: Scalar) -> PyResult<PyExpr> {
        py.detach(|| self.0.mgf(&t.0).map(PyExpr::from_expr).map_err(symrs_error))
    }

    fn cf(&self, py: Python<'_>, t: Scalar) -> PyResult<PyExpr> {
        py.detach(|| self.0.cf(&t.0).map(PyExpr::from_expr).map_err(symrs_error))
    }

    fn mean(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.mean().map(PyExpr::from_expr).map_err(symrs_error))
    }

    fn variance(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| {
            self.0
                .variance()
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }

    fn skewness(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| {
            self.0
                .skewness()
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }

    fn kurtosis(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| {
            self.0
                .kurtosis()
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }

    /// Return Shannon entropy for discrete laws or differential entropy for continuous laws.
    fn entropy(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.entropy().map(PyExpr::from_expr).map_err(symrs_error))
    }

    /// Return KL(self || reference) in natural logarithm units.
    fn kl_divergence(&self, py: Python<'_>, reference: &Self) -> PyResult<PyExpr> {
        py.detach(|| {
            self.0
                .kl_divergence(&reference.0)
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }

    /// Return the per-observation Fisher matrix in the law's parameter order.
    fn fisher_information(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| matrix_rows(&self.0.fisher_information().map_err(symrs_error)?))
    }

    /// Density under a monotone change of variables specified by its inverse and image support.
    #[pyo3(signature = (variable, inverse, *, lower=None, upper=None))]
    fn transformed_pdf(
        &self,
        py: Python<'_>,
        variable: Variable,
        inverse: Scalar,
        lower: Option<Scalar>,
        upper: Option<Scalar>,
    ) -> PyResult<Py<PyAny>> {
        let value = py.detach(|| {
            self.0
                .transformed_pdf(
                    &variable.0,
                    &inverse.0,
                    lower.map(|x| x.0),
                    upper.map(|x| x.0),
                )
                .map_err(symrs_error)
        })?;
        piecewise_result(py, value)
    }

    fn independent_sum(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| {
            self.0
                .independent_sum(&other.0)
                .map(Self)
                .map_err(symrs_error)
        })
    }
}

/// Ordered branches that could not be decided without more assumptions.
#[pyclass(frozen, module = "symrs.systems")]
pub(crate) struct PiecewiseValue(Piecewise);

type Branch = (PyExpr, &'static str, PyExpr, Option<PyExpr>);

#[pymethods]
impl PiecewiseValue {
    fn _repr_latex_(&self) -> PyResult<String> {
        let mut rows = self
            .0
            .branches()
            .iter()
            .map(|branch| {
                let (_, relation, left, right) = predicate_parts(&branch.condition)?;
                let right = right.map_or_else(|| "0".to_owned(), latex);
                Ok(format!(
                    r"{} & \text{{if }} {} {relation} {right}",
                    latex(&branch.value),
                    latex(left)
                ))
            })
            .collect::<PyResult<Vec<_>>>()?;
        if let Some(value) = self.0.default() {
            rows.push(format!(r"{} & \text{{otherwise}}", latex(value)));
        }
        if rows.is_empty() {
            rows.push(r"\text{undefined} & {}".to_owned());
        }
        Ok(inline_math(&format!(
            r"\begin{{cases}} {} \end{{cases}}",
            rows.join(r" \\ ")
        )))
    }

    /// (value, predicate, left, right) tuples, in first-match order.
    #[getter]
    fn branches(&self) -> PyResult<Vec<Branch>> {
        self.0
            .branches()
            .iter()
            .map(|branch| {
                let (op, _, left, right) = predicate_parts(&branch.condition)?;
                Ok((
                    PyExpr::from_expr(branch.value.clone()),
                    op,
                    PyExpr::from_expr(left.clone()),
                    right.cloned().map(PyExpr::from_expr),
                ))
            })
            .collect()
    }

    #[getter]
    fn default(&self) -> Option<PyExpr> {
        self.0.default().cloned().map(PyExpr::from_expr)
    }
}

impl From<Piecewise> for PiecewiseValue {
    fn from(piecewise: Piecewise) -> Self {
        Self(piecewise)
    }
}

/// Updates a beta prior and returns its posterior beta distribution.
#[pyfunction]
fn beta_binomial(
    py: Python<'_>,
    alpha: Scalar,
    beta: Scalar,
    successes: u64,
    trials: u64,
) -> PyResult<Distribution> {
    py.detach(|| {
        bayes::BetaPrior::new(alpha.0, beta.0)
            .and_then(|prior| prior.observe_binomial(successes, trials))
            .map(|posterior| Distribution(posterior.distribution()))
            .map_err(symrs_error)
    })
}

/// Updates a gamma prior given the total count and the number of unit-exposure observations.
#[pyfunction]
fn gamma_poisson(
    py: Python<'_>,
    shape: Scalar,
    rate: Scalar,
    total: u64,
    observations: u64,
) -> PyResult<Distribution> {
    py.detach(|| {
        bayes::GammaPrior::new(shape.0, rate.0)
            .and_then(|prior| prior.observe_poisson(total, observations))
            .map(|posterior| Distribution(posterior.distribution()))
            .map_err(symrs_error)
    })
}

/// Updates a normal location prior for observations with known common variance.
#[pyfunction]
fn normal_normal(
    py: Python<'_>,
    mean: Scalar,
    variance: Scalar,
    observation_variance: Scalar,
    samples: Vec<Scalar>,
) -> PyResult<Distribution> {
    py.detach(|| {
        bayes::NormalKnownVariance::new(mean.0, variance.0, observation_variance.0)
            .and_then(|prior| prior.observe(&scalars(samples)))
            .map(|posterior| Distribution(posterior.distribution()))
            .map_err(symrs_error)
    })
}

/// Updates a joint prior with unknown location and variance.
#[pyfunction]
fn normal_inverse_gamma(
    py: Python<'_>,
    location: Scalar,
    kappa: Scalar,
    shape: Scalar,
    scale: Scalar,
    samples: Vec<Scalar>,
) -> PyResult<NormalInverseGamma> {
    py.detach(|| {
        bayes::NormalInverseGamma::new(location.0, kappa.0, shape.0, scale.0)
            .and_then(|prior| prior.observe(&scalars(samples)))
            .map(NormalInverseGamma)
            .map_err(symrs_error)
    })
}

#[pyclass(frozen, module = "symrs.systems")]
struct NormalInverseGamma(bayes::NormalInverseGamma);

#[pymethods]
impl NormalInverseGamma {
    fn _repr_latex_(&self) -> String {
        let [location, kappa, shape, scale] = self.0.parameters().map(latex);
        inline_math(&format!(
            r"\operatorname{{NormalInverseGamma}}\left({location}, {kappa}, {shape}, {scale}\right)"
        ))
    }

    fn mean(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.mean().map(PyExpr::from_expr).map_err(symrs_error))
    }

    fn variance(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| {
            self.0
                .variance()
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }

    fn variance_mean(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| {
            self.0
                .variance_mean()
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }

    fn variance_variance(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| {
            self.0
                .variance_variance()
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }

    fn predictive_mean(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| {
            self.0
                .predictive_mean()
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }

    fn predictive_variance(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| {
            self.0
                .predictive_variance()
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }

    fn predictive_pdf(&self, py: Python<'_>, x: Scalar) -> PyResult<Py<PyAny>> {
        let value = py.detach(|| self.0.predictive_pdf(&x.0).map_err(symrs_error))?;
        piecewise_result(py, value)
    }
}

#[pyfunction]
fn entropy(py: Python<'_>, distribution: &Distribution) -> PyResult<PyExpr> {
    distribution.entropy(py)
}

#[pyfunction]
fn kl_divergence(
    py: Python<'_>,
    distribution: &Distribution,
    reference: &Distribution,
) -> PyResult<PyExpr> {
    distribution.kl_divergence(py, reference)
}

#[pyfunction]
fn fisher_information(py: Python<'_>, distribution: &Distribution) -> PyResult<Rows> {
    distribution.fisher_information(py)
}

#[pyfunction]
fn shannon_entropy(py: Python<'_>, probabilities: Vec<Scalar>) -> PyResult<PyExpr> {
    py.detach(|| {
        info::shannon_entropy(&scalars(probabilities))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    })
}

fn piecewise_result(py: Python<'_>, piecewise: Piecewise) -> PyResult<Py<PyAny>> {
    let decision = py.detach(|| piecewise.evaluate(&Assumptions::default()));
    match decision {
        PiecewiseEvaluation::Selected { value, .. } => {
            Ok(Py::new(py, PyExpr::from_expr(value))?.into_any())
        }
        _ => Ok(Py::new(py, PiecewiseValue::from(piecewise))?.into_any()),
    }
}

type PredicateParts<'a> = (
    &'static str,
    &'static str,
    &'a symrs::Expr,
    Option<&'a symrs::Expr>,
);

fn predicate_parts(predicate: &Predicate) -> PyResult<PredicateParts<'_>> {
    let parts = match predicate {
        Predicate::Equal { left, right } => ("equal", r"=", left, Some(right)),
        Predicate::NotEqual { left, right } => ("not_equal", r"\ne", left, Some(right)),
        Predicate::Positive(expr) => ("positive", r">", expr, None),
        Predicate::NonNegative(expr) => ("nonnegative", r"\ge", expr, None),
        Predicate::Negative(expr) => ("negative", r"<", expr, None),
        Predicate::NonPositive(expr) => ("nonpositive", r"\le", expr, None),
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "unsupported probability support predicate",
            ));
        }
    };
    Ok(parts)
}
