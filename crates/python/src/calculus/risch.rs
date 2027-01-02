//! Elementary integration decisions with exact non-elementarity witnesses.

use pyo3::prelude::*;
use symrs::math::risch::{
    NonElementaryCertificate, NonElementaryReason, RischLimits, RischOutcome,
    integrate_liouvillian_with_limits, integrate_risch_with_limits,
};

use crate::coerce::Scalar;
use crate::core::PyExpr;
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyRischResult>()?;
    module.add_class::<PyNonElementaryCertificate>()?;
    module.add_function(wrap_pyfunction!(risch, module)?)
}

/// An elementary or special-function primitive, a negative decision, or an unsupported case.
#[pyclass(frozen, name = "RischResult", module = "symrs.calculus")]
pub(super) struct PyRischResult(pub(super) RischOutcome);

#[pymethods]
impl PyRischResult {
    #[getter]
    fn status(&self) -> &'static str {
        match self.0 {
            RischOutcome::Elementary(_) => "elementary",
            RischOutcome::Special(_) => "special",
            RischOutcome::ProvablyNonElementary(_) => "non_elementary",
            RischOutcome::Unsupported(_) => "unsupported",
        }
    }

    #[getter]
    fn antiderivative(&self) -> Option<PyExpr> {
        match &self.0 {
            RischOutcome::Elementary(value) | RischOutcome::Special(value) => {
                Some(PyExpr::from_expr(value.clone()))
            }
            _ => None,
        }
    }

    #[getter]
    fn certificate(&self, py: Python<'_>) -> Option<PyNonElementaryCertificate> {
        match &self.0 {
            RischOutcome::ProvablyNonElementary(proof) => Some(PyNonElementaryCertificate(
                py.detach(|| proof.as_ref().clone()),
            )),
            _ => None,
        }
    }

    #[getter]
    fn unsupported_reason(&self) -> Option<String> {
        match &self.0 {
            RischOutcome::Unsupported(reason) => Some(reason.to_string()),
            _ => None,
        }
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let (label, detail) = match &self.0 {
                RischOutcome::Elementary(value) | RischOutcome::Special(value) => {
                    ("Antiderivative", value.to_string())
                }
                RischOutcome::ProvablyNonElementary(proof) => {
                    ("Obstruction", reason_fields(proof.reason()).0.to_owned())
                }
                RischOutcome::Unsupported(reason) => ("Reason", reason.to_string()),
            };
            html::card("Risch decision", self.status(), &[(label, detail)])
        })
    }
}

/// An exact residue or differential-equation obstruction to elementary integration.
#[pyclass(frozen, name = "NonElementaryCertificate", module = "symrs.calculus")]
struct PyNonElementaryCertificate(NonElementaryCertificate);

#[pymethods]
impl PyNonElementaryCertificate {
    #[getter]
    fn reason(&self) -> &'static str {
        reason_fields(self.0.reason()).0
    }

    #[getter]
    fn generator(&self) -> String {
        reason_fields(self.0.reason()).1.to_owned()
    }

    #[getter]
    fn variable(&self) -> String {
        self.0.tower().base_variable().name().to_owned()
    }

    #[getter]
    fn integrand(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.0.tower().to_expr(self.0.integrand()))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Replay the obstruction in verified tower coordinates.
    fn verify(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.verify()).map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Non-elementarity certificate",
            self.reason(),
            &[
                ("Variable", self.variable()),
                ("Tower generator", self.generator()),
            ],
        )
    }
}

/// Decide elementary integrability, optionally trying special-function primitives.
#[pyfunction]
#[pyo3(signature = (expr, var, *, special=false, max_extensions=None, max_degree=None, max_rde_degree=None))]
fn risch(
    py: Python<'_>,
    expr: Scalar,
    var: &Bound<'_, PyAny>,
    special: bool,
    max_extensions: Option<usize>,
    max_degree: Option<usize>,
    max_rde_degree: Option<usize>,
) -> PyResult<PyRischResult> {
    let (expression, variable) = PyExpr::bind_variable(&expr.0, var)?;
    let mut limits = RischLimits::default();
    if let Some(value) = max_extensions {
        limits = limits.with_max_extensions(value);
    }
    if let Some(value) = max_degree {
        limits = limits.with_max_degree(value);
    }
    if let Some(value) = max_rde_degree {
        limits = limits.with_max_rde_degree(value);
    }
    let decide = if special {
        integrate_liouvillian_with_limits
    } else {
        integrate_risch_with_limits
    };
    py.detach(|| decide(&expression, &variable, limits))
        .map(PyRischResult)
        .map_err(symrs_error)
}

fn reason_fields(reason: &NonElementaryReason) -> (&'static str, &str) {
    match reason {
        NonElementaryReason::NonConstantResidues { generator, .. } => {
            ("nonconstant_residues", generator.name())
        }
        NonElementaryReason::HyperexponentialRde { generator, .. } => {
            ("hyperexponential_rde", generator.name())
        }
        NonElementaryReason::PrimitivePolynomial { generator, .. } => {
            ("primitive_polynomial", generator.name())
        }
    }
}
