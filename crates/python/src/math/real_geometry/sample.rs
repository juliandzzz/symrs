//! Exact real algebraic coordinates and decision evidence.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use pyo3::prelude::*;
use pyo3::types::PyDict;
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

    fn __str__(&self) -> String {
        self.0.to_string()
    }

    fn __repr__(&self) -> String {
        self.0.to_string()
    }

    /// Refines the exact isolating interval to IEEE-754 double precision.
    fn to_float(&self, py: Python<'_>) -> PyResult<f64> {
        py.detach(|| real_algebraic_to_f64(&self.0))
    }

    fn __float__(&self, py: Python<'_>) -> PyResult<f64> {
        self.to_float(py)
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

    /// Witness dictionary for a true outer-existential sentence, or `None`.
    #[getter]
    fn witness(&self, py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
        if !self.0.is_true() {
            return Ok(None);
        }
        self.0
            .evidence()
            .map(|sample| sample_dict(py, sample))
            .transpose()
    }

    /// Counterexample dictionary for a false outer-universal sentence, or `None`.
    #[getter]
    fn counterexample(&self, py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
        if !self.0.is_false() {
            return Ok(None);
        }
        self.0
            .evidence()
            .map(|sample| sample_dict(py, sample))
            .transpose()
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

fn sample_dict(py: Python<'_>, sample: &[(Symbol, RealAlgebraic)]) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    for (name, value) in sample {
        dict.set_item(name.name(), Py::new(py, PyRealAlgebraic(value.clone()))?)?;
    }
    Ok(dict.unbind())
}

fn real_algebraic_to_f64(value: &RealAlgebraic) -> PyResult<f64> {
    if value.is_zero() {
        return Ok(0.0);
    }
    let poly = value.defining_polynomial();
    if poly.variables().len() == 1 {
        let mut constant = BigRational::zero();
        let mut linear = BigRational::zero();
        let mut degree = 0u32;
        for (exps, coeff) in poly.terms() {
            degree = degree.max(exps[0]);
            match exps[0] {
                0 => constant = coeff.clone(),
                1 => linear = coeff.clone(),
                _ => {}
            }
        }
        if degree == 1 && !linear.is_zero() {
            let exact = -constant / linear;
            return exact.to_f64().ok_or_else(|| {
                pyo3::exceptions::PyOverflowError::new_err(
                    "real algebraic value out of float64 range",
                )
            });
        }
    }
    let mut refined = value.clone();
    let two = BigInt::from(2);
    let eps = BigRational::new(BigInt::from(1), BigInt::from(1u64 << 56));
    for _ in 0..80 {
        let interval = refined.isolating_interval();
        let lo = interval.lower();
        let hi = interval.upper();
        if let (Some(lo_f), Some(hi_f)) = (lo.to_f64(), hi.to_f64())
            && lo_f == hi_f
            && lo_f.is_finite()
        {
            return Ok(lo_f);
        }
        let width = hi - lo;
        let scale = lo
            .abs()
            .max(hi.abs())
            .max(BigRational::from_integer(BigInt::from(1)));
        if width <= &eps * &scale {
            break;
        }
        if refined.refine().is_err() {
            break;
        }
    }
    let interval = refined.isolating_interval();
    let midpoint = (interval.lower() + interval.upper()) / two;
    midpoint.to_f64().ok_or_else(|| {
        pyo3::exceptions::PyOverflowError::new_err("real algebraic value out of float64 range")
    })
}
