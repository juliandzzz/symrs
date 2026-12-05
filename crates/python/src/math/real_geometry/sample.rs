//! Exact real algebraic coordinates and decision evidence.

use pyo3::prelude::*;
use symrs::{RealAlgebraic, Symbol, real_geometry::qe::RealDecision};

use crate::{
    coerce as exact,
    core::{
        PyExpr,
        latex::{inline_math, latex, rational_latex},
    },
    display::html,
};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyRealAlgebraic>()?;
    module.add_class::<PyRealDecision>()
}

pub(super) type Sample = Vec<(String, PyRealAlgebraic)>;

/// An exact real root with its defining polynomial and rational isolating interval.
#[pyclass(frozen, name = "RealAlgebraic", module = "symrs.real_geometry")]
pub(crate) struct PyRealAlgebraic(pub(super) RealAlgebraic);

impl From<RealAlgebraic> for PyRealAlgebraic {
    fn from(value: RealAlgebraic) -> Self {
        Self(value)
    }
}

#[pymethods]
impl PyRealAlgebraic {
    fn _repr_latex_(&self) -> String {
        let polynomial = latex(&self.0.defining_polynomial().to_expr());
        let interval = self.0.isolating_interval();
        let lower = rational_latex(interval.lower());
        let upper = rational_latex(interval.upper());
        inline_math(&format!(
            r"\operatorname{{Root}}\left({polynomial},\, ({lower}, {upper})\right)"
        ))
    }

    /// Square-free univariate defining polynomial.
    #[getter]
    fn defining_polynomial(&self) -> PyExpr {
        PyExpr::from_expr(self.0.defining_polynomial().to_expr())
    }

    /// The two rational endpoints of an open interval isolating this root.
    #[getter]
    fn isolating_interval(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let interval = self.0.isolating_interval();
        Ok((
            exact::fraction(py, interval.lower())?,
            exact::fraction(py, interval.upper())?,
        ))
    }
}

/// The exact truth of a real sentence and any decisive sample path.
#[pyclass(frozen, name = "RealDecision", module = "symrs.real_geometry")]
pub(crate) struct PyRealDecision(RealDecision);

impl From<RealDecision> for PyRealDecision {
    fn from(decision: RealDecision) -> Self {
        Self(decision)
    }
}

#[pymethods]
impl PyRealDecision {
    fn __str__(&self) -> String {
        let (truth, label) = if self.0.is_true() {
            ("True", "witness")
        } else {
            ("False", "counterexample")
        };
        if let Some(sample) = self.0.evidence() {
            let entries = sample
                .iter()
                .map(|(name, value)| format!("{:?}: {value}", name.name()))
                .collect::<Vec<_>>()
                .join(", ");
            format!("RealDecision({truth}, {label}={{{entries}}})")
        } else {
            format!("RealDecision({truth})")
        }
    }

    fn __repr__(&self) -> String {
        self.__str__()
    }

    fn _repr_html_(&self) -> String {
        let (truth, tone, evidence_label) = if self.0.is_true() {
            ("True", html::Tone::Success, "Witness")
        } else {
            ("False", html::Tone::Caution, "Counterexample")
        };
        let card = html::card("Exact real decision", "Ordered real field", &[]);
        let badge = html::badge(truth, tone);
        if let Some(sample) = self.0.evidence() {
            format!(
                "{card}{badge}{}",
                html::details(evidence_label, &sample_table(sample))
            )
        } else {
            format!("{card}{badge}")
        }
    }

    /// Whether the sentence holds in the ordered real field.
    #[getter]
    fn is_true(&self) -> bool {
        self.0.is_true()
    }

    /// Whether the sentence is false in the ordered real field.
    #[getter]
    fn is_false(&self) -> bool {
        self.0.is_false()
    }

    /// Witness or counterexample path, if the outermost quantifier admits one.
    #[getter]
    fn evidence(&self) -> Option<Sample> {
        self.0.evidence().map(wrap_sample)
    }

    fn __bool__(&self) -> bool {
        self.is_true()
    }
}

pub(super) fn sample_table(sample: &[(Symbol, RealAlgebraic)]) -> String {
    let rows = sample
        .iter()
        .map(|(variable, root)| {
            let interval = root.isolating_interval();
            vec![
                variable.name().to_owned(),
                root.defining_polynomial().to_expr().to_string(),
                format!("({}, {})", interval.lower(), interval.upper()),
            ]
        })
        .collect::<Vec<_>>();
    html::table(
        &["Coordinate", "Defining polynomial", "Isolating interval"],
        &rows,
    )
}

pub(super) fn wrap_sample(sample: &[(Symbol, RealAlgebraic)]) -> Sample {
    sample
        .iter()
        .map(|(name, value)| (name.name().to_owned(), PyRealAlgebraic(value.clone())))
        .collect()
}
