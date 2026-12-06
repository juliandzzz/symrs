//! Exact divergences and proper scoring losses on a finite alphabet.

use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;
use symrs_ml::info_geom::{Divergence, ExtendedValue, FiniteLaw, ScoringRule};

use super::{fractions, rationals};
use crate::coerce::rational;
use crate::core::PyExpr;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyFiniteLaw>()?;
    module.add_class::<PyDivergence>()?;
    module.add_class::<PyScoringRule>()
}

/// A normalized rational law on a finite ordered alphabet.
#[pyclass(frozen, eq, name = "FiniteLaw", module = "symrs.ml.info_geom")]
#[derive(PartialEq, Eq)]
struct PyFiniteLaw(FiniteLaw);

#[pymethods]
impl PyFiniteLaw {
    #[new]
    fn new(py: Python<'_>, masses: &Bound<'_, PyAny>) -> PyResult<Self> {
        let masses = rationals(masses)?;
        py.detach(|| FiniteLaw::new(masses))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn masses(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.masses())
    }

    /// Shannon entropy in nats.
    fn entropy(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.entropy())
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// The directed divergence from this law to the reference, or "positive_infinity".
    fn divergence(
        &self,
        py: Python<'_>,
        reference: &Self,
        divergence: &PyDivergence,
    ) -> PyResult<Py<PyAny>> {
        let result = py.detach(|| self.0.divergence(&reference.0, divergence.0.clone()));
        extended(py, result.map_err(symrs_error)?)
    }

    /// Ambient Fisher–Rao distance on the full categorical simplex.
    fn fisher_rao_distance(&self, py: Python<'_>, other: &Self) -> PyResult<PyExpr> {
        py.detach(|| self.0.fisher_rao_distance(&other.0))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// The loss at one zero-based outcome, or "positive_infinity".
    fn loss(&self, py: Python<'_>, rule: PyScoringRule, outcome: usize) -> PyResult<Py<PyAny>> {
        let result = py.detach(|| self.0.loss(rule.into(), outcome));
        extended(py, result.map_err(symrs_error)?)
    }

    /// Expected loss of this prediction under the truth law.
    fn expected_loss(
        &self,
        py: Python<'_>,
        truth: &Self,
        rule: PyScoringRule,
    ) -> PyResult<Py<PyAny>> {
        let result = py.detach(|| self.0.expected_loss(&truth.0, rule.into()));
        extended(py, result.map_err(symrs_error)?)
    }
}

/// A divergence on finite laws; directed divergences use the reference law second.
#[pyclass(frozen, eq, name = "Divergence", module = "symrs.ml.info_geom")]
#[derive(PartialEq, Eq)]
struct PyDivergence(Divergence);

#[pymethods]
impl PyDivergence {
    #[classattr]
    const KULLBACK_LEIBLER: Self = Self(Divergence::KullbackLeibler);
    #[classattr]
    const REVERSE_KULLBACK_LEIBLER: Self = Self(Divergence::ReverseKullbackLeibler);
    #[classattr]
    const JENSEN_SHANNON: Self = Self(Divergence::JensenShannon);
    #[classattr]
    const CHI_SQUARED: Self = Self(Divergence::ChiSquared);
    #[classattr]
    const HELLINGER: Self = Self(Divergence::Hellinger);
    #[classattr]
    const SQUARED_HELLINGER: Self = Self(Divergence::SquaredHellinger);

    /// Order one selects the Kullback–Leibler limit.
    #[staticmethod]
    fn renyi(order: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(Divergence::Renyi(rational(order)?)))
    }

    /// Order one selects the Kullback–Leibler limit.
    #[staticmethod]
    fn tsallis(order: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(Divergence::Tsallis(rational(order)?)))
    }
}

/// Proper prediction losses; smaller values are better.
#[pyclass(
    frozen,
    eq,
    from_py_object,
    name = "ScoringRule",
    module = "symrs.ml.info_geom"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyScoringRule {
    Logarithmic,
    Brier,
}

impl From<PyScoringRule> for ScoringRule {
    fn from(value: PyScoringRule) -> Self {
        match value {
            PyScoringRule::Logarithmic => Self::Logarithmic,
            PyScoringRule::Brier => Self::Brier,
        }
    }
}

fn extended(py: Python<'_>, value: ExtendedValue) -> PyResult<Py<PyAny>> {
    match value {
        ExtendedValue::Finite(value) => PyExpr::from_expr(value).into_py_any(py),
        ExtendedValue::PositiveInfinity => "positive_infinity".into_py_any(py),
    }
}
