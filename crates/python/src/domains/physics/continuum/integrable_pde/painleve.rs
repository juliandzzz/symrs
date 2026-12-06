//! Exact Painleve screening of autonomous scalar evolution equations.

use num_bigint::BigInt;
use pyo3::prelude::*;
use symrs_algebra::Polynomial;
use symrs_continuum::integrable_pde as p;

use crate::algebra::PyPolynomial;
use crate::coerce::{Scalar, fraction};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, rational_latex};
use crate::display::html::card;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyDifferentialMonomial>()?;
    module.add_class::<PyKruskalBalance>()?;
    module.add_class::<PyKruskalBranch>()?;
    module.add_class::<PyLaurentCompatibility>()?;
    module.add_class::<PyRecurrenceExclusion>()?;
    module.add_function(wrap_pyfunction!(analyze_kruskal_poles, module)?)?;
    Ok(())
}

/// One term `c prod d_x^k u` in the spatial part of an evolution equation.
#[pyclass(
    frozen,
    from_py_object,
    name = "DifferentialMonomial",
    module = "symrs.continuum.integrable_pde"
)]
#[derive(Clone)]
struct PyDifferentialMonomial(p::painleve::DifferentialMonomial);

#[pymethods]
impl PyDifferentialMonomial {
    /// Constructs a monomial from an exact rational coefficient and derivative orders.
    #[new]
    fn new(coefficient: Scalar, derivative_orders: Vec<u32>) -> PyResult<Self> {
        p::painleve::DifferentialMonomial::new(&coefficient.0, &derivative_orders)
            .map(Self)
            .map_err(symrs_error)
    }
    fn _repr_latex_(&self) -> String {
        let factors = self
            .0
            .derivative_orders()
            .iter()
            .map(|order| match order {
                0 => "u".to_owned(),
                1 => r"\partial_x u".to_owned(),
                n => format!(r"\partial_x^{{{n}}} u"),
            })
            .collect::<Vec<_>>()
            .join(r"\,");
        inline_math(&format!(
            r"{}\,{}",
            rational_latex(self.0.coefficient()),
            factors
        ))
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

/// A candidate leading power in `u ~ a phi^p` with its exact balance equation.
#[pyclass(
    frozen,
    name = "KruskalBalance",
    module = "symrs.continuum.integrable_pde"
)]
struct PyKruskalBalance(p::painleve::KruskalBalance);

#[pymethods]
impl PyKruskalBalance {
    /// Candidate negative exponent `p`.
    fn power(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.power())
    }

    /// Lowest spatial exponent before cancellation, `q = min(dp - w)`.
    fn dominant_exponent(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.dominant_exponent())
    }

    /// Polynomial in the leading amplitude that must vanish at `phi^q`.
    fn leading_polynomial(&self) -> PyResult<PyPolynomial> {
        wrap_polynomial(self.0.leading_polynomial().clone())
    }

    /// Whether factorization found roots outside the rationals.
    fn has_nonrational_amplitudes(&self) -> bool {
        self.0.has_nonrational_amplitudes()
    }

    /// Analyzed nonzero rational roots of the balance equation, in order.
    fn branches(&self) -> Vec<PyKruskalBranch> {
        self.0
            .branches()
            .iter()
            .cloned()
            .map(PyKruskalBranch)
            .collect()
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}p &= {}\\ q &= {}\\ \text{{Leading equation: }}&{} = 0\end{{aligned}}",
            rational_latex(self.0.power()),
            rational_latex(self.0.dominant_exponent()),
            latex(&self.0.leading_polynomial().to_expr()),
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "KruskalBalance(power={}, branches={})",
            self.0.power(),
            self.0.branches().len()
        )
    }
}

/// A nonzero rational leading coefficient and its linearized branch data.
#[pyclass(
    frozen,
    name = "KruskalBranch",
    module = "symrs.continuum.integrable_pde"
)]
struct PyKruskalBranch(p::painleve::KruskalBranch);

#[pymethods]
impl PyKruskalBranch {
    /// Leading coefficient `a` in `u ~ a phi^p`.
    fn amplitude(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.amplitude())
    }

    /// Polynomial whose roots are the resonances of the linearized branch.
    fn resonance_polynomial(&self) -> PyResult<PyPolynomial> {
        wrap_polynomial(self.0.resonance_polynomial().clone())
    }

    /// Sorted rational resonances, with multiplicity.
    fn rational_resonances(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        self.0
            .rational_resonances()
            .iter()
            .map(|value| fraction(py, value))
            .collect()
    }

    /// Whether factorization found roots outside the rationals.
    fn has_nonrational_resonances(&self) -> bool {
        self.0.has_nonrational_resonances()
    }

    /// Compatibility of the right Laurent recurrence, where applicable.
    fn compatibility(&self) -> PyLaurentCompatibility {
        PyLaurentCompatibility(self.0.compatibility().clone())
    }
    fn _repr_html_(&self) -> String {
        card(
            "Kruskal branch",
            "Leading amplitude and resonances",
            &[
                ("Amplitude", self.0.amplitude().to_string()),
                (
                    "Rational resonances",
                    self.0
                        .rational_resonances()
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(", "),
                ),
                (
                    "Has nonrational resonances",
                    self.0.has_nonrational_resonances().to_string(),
                ),
            ],
        )
    }

    fn __repr__(&self) -> String {
        format!("KruskalBranch(amplitude={})", self.0.amplitude())
    }
}

/// Exact outcome of the forward Laurent recurrence on one branch.
#[pyclass(
    frozen,
    name = "LaurentCompatibility",
    module = "symrs.continuum.integrable_pde"
)]
struct PyLaurentCompatibility(p::painleve::LaurentCompatibility);

#[pymethods]
impl PyLaurentCompatibility {
    /// One of `compatible`, `obstructed`, or `not_checked`.
    #[getter]
    fn kind(&self) -> PyResult<&'static str> {
        match &self.0 {
            p::painleve::LaurentCompatibility::Compatible { .. } => Ok("compatible"),
            p::painleve::LaurentCompatibility::Obstructed { .. } => Ok("obstructed"),
            p::painleve::LaurentCompatibility::NotChecked(_) => Ok("not_checked"),
            _ => Err(symrs_error("unrecognized Laurent compatibility variant")),
        }
    }

    /// Coefficients of `phi^(p+j)` when the recurrence is compatible.
    #[getter]
    fn coefficients(&self) -> PyResult<Option<Vec<PyExpr>>> {
        match &self.0 {
            p::painleve::LaurentCompatibility::Compatible { coefficients } => Ok(Some(
                coefficients
                    .iter()
                    .cloned()
                    .map(PyExpr::from_expr)
                    .collect(),
            )),
            p::painleve::LaurentCompatibility::Obstructed { .. }
            | p::painleve::LaurentCompatibility::NotChecked(_) => Ok(None),
            _ => Err(symrs_error("unrecognized Laurent compatibility variant")),
        }
    }

    /// Resonance index at which the recurrence is obstructed.
    #[getter]
    fn resonance(&self) -> PyResult<Option<usize>> {
        match &self.0 {
            p::painleve::LaurentCompatibility::Compatible { .. }
            | p::painleve::LaurentCompatibility::NotChecked(_) => Ok(None),
            p::painleve::LaurentCompatibility::Obstructed { resonance, .. } => Ok(Some(*resonance)),
            _ => Err(symrs_error("unrecognized Laurent compatibility variant")),
        }
    }

    /// Exact polynomial condition on earlier jets at an obstruction.
    #[getter]
    fn residual(&self) -> PyResult<Option<PyExpr>> {
        match &self.0 {
            p::painleve::LaurentCompatibility::Compatible { .. }
            | p::painleve::LaurentCompatibility::NotChecked(_) => Ok(None),
            p::painleve::LaurentCompatibility::Obstructed { residual, .. } => {
                Ok(Some(PyExpr::from_expr(residual.clone())))
            }
            _ => Err(symrs_error("unrecognized Laurent compatibility variant")),
        }
    }

    /// Why the recurrence was not run, when `kind == "not_checked"`.
    #[getter]
    fn exclusion(&self) -> PyResult<Option<PyRecurrenceExclusion>> {
        match &self.0 {
            p::painleve::LaurentCompatibility::Compatible { .. }
            | p::painleve::LaurentCompatibility::Obstructed { .. } => Ok(None),
            p::painleve::LaurentCompatibility::NotChecked(reason) => {
                Ok(Some(PyRecurrenceExclusion(reason.clone())))
            }
            _ => Err(symrs_error("unrecognized Laurent compatibility variant")),
        }
    }
    fn _repr_html_(&self) -> PyResult<String> {
        let rendered = match &self.0 {
            p::painleve::LaurentCompatibility::Compatible { coefficients } => card(
                "Laurent compatibility",
                "Compatible through the checked recurrence",
                &[("Coefficients", coefficients.len().to_string())],
            ),
            p::painleve::LaurentCompatibility::Obstructed {
                resonance,
                residual,
            } => card(
                "Laurent compatibility",
                "Obstructed",
                &[
                    ("Resonance", resonance.to_string()),
                    ("Residual", residual.to_string()),
                ],
            ),
            p::painleve::LaurentCompatibility::NotChecked(reason) => {
                recurrence_exclusion_card(reason)?
            }
            _ => return Err(symrs_error("unrecognized Laurent compatibility variant")),
        };
        Ok(rendered)
    }

    fn __repr__(&self) -> &'static str {
        match &self.0 {
            p::painleve::LaurentCompatibility::Compatible { .. } => {
                "LaurentCompatibility(compatible)"
            }
            p::painleve::LaurentCompatibility::Obstructed { .. } => {
                "LaurentCompatibility(obstructed)"
            }
            p::painleve::LaurentCompatibility::NotChecked(_) => "LaurentCompatibility(not_checked)",
            _ => "LaurentCompatibility(unknown)",
        }
    }
}

/// Reasons a forward principal Laurent recurrence was not run.
#[pyclass(
    frozen,
    name = "RecurrenceExclusion",
    module = "symrs.continuum.integrable_pde"
)]
struct PyRecurrenceExclusion(p::painleve::RecurrenceExclusion);

#[pymethods]
impl PyRecurrenceExclusion {
    /// One of `fractional_leading_power`, `noninteger_resonance`,
    /// `nonprincipal_spectrum`, or `index_limit`.
    #[getter]
    fn kind(&self) -> PyResult<&'static str> {
        match &self.0 {
            p::painleve::RecurrenceExclusion::FractionalLeadingPower => {
                Ok("fractional_leading_power")
            }
            p::painleve::RecurrenceExclusion::NonintegerResonance => Ok("noninteger_resonance"),
            p::painleve::RecurrenceExclusion::NonprincipalSpectrum => Ok("nonprincipal_spectrum"),
            p::painleve::RecurrenceExclusion::IndexLimit { .. } => Ok("index_limit"),
            _ => Err(symrs_error("unrecognized recurrence exclusion")),
        }
    }

    /// Highest positive resonance when the exclusion is an index limit.
    #[getter]
    fn highest(&self) -> PyResult<Option<BigInt>> {
        match &self.0 {
            p::painleve::RecurrenceExclusion::FractionalLeadingPower
            | p::painleve::RecurrenceExclusion::NonintegerResonance
            | p::painleve::RecurrenceExclusion::NonprincipalSpectrum => Ok(None),
            p::painleve::RecurrenceExclusion::IndexLimit { highest, .. } => {
                Ok(Some(highest.clone()))
            }
            _ => Err(symrs_error("unrecognized recurrence exclusion")),
        }
    }

    /// Caller-supplied recurrence limit when the exclusion is an index limit.
    #[getter]
    fn limit(&self) -> PyResult<Option<usize>> {
        match &self.0 {
            p::painleve::RecurrenceExclusion::FractionalLeadingPower
            | p::painleve::RecurrenceExclusion::NonintegerResonance
            | p::painleve::RecurrenceExclusion::NonprincipalSpectrum => Ok(None),
            p::painleve::RecurrenceExclusion::IndexLimit { limit, .. } => Ok(Some(*limit)),
            _ => Err(symrs_error("unrecognized recurrence exclusion")),
        }
    }
    fn _repr_html_(&self) -> PyResult<String> {
        recurrence_exclusion_card(&self.0)
    }

    fn __repr__(&self) -> &'static str {
        match &self.0 {
            p::painleve::RecurrenceExclusion::FractionalLeadingPower => {
                "RecurrenceExclusion(fractional_leading_power)"
            }
            p::painleve::RecurrenceExclusion::NonintegerResonance => {
                "RecurrenceExclusion(noninteger_resonance)"
            }
            p::painleve::RecurrenceExclusion::NonprincipalSpectrum => {
                "RecurrenceExclusion(nonprincipal_spectrum)"
            }
            p::painleve::RecurrenceExclusion::IndexLimit { .. } => {
                "RecurrenceExclusion(index_limit)"
            }
            _ => "RecurrenceExclusion(unknown)",
        }
    }
}

fn recurrence_exclusion_card(reason: &p::painleve::RecurrenceExclusion) -> PyResult<String> {
    use p::painleve::RecurrenceExclusion;
    let (status, rows) = match reason {
        RecurrenceExclusion::FractionalLeadingPower => ("Fractional leading power", vec![]),
        RecurrenceExclusion::NonintegerResonance => ("Noninteger resonance", vec![]),
        RecurrenceExclusion::NonprincipalSpectrum => ("Nonprincipal spectrum", vec![]),
        RecurrenceExclusion::IndexLimit { highest, limit } => (
            "Recurrence index limit",
            vec![
                ("Highest index", highest.to_string()),
                ("Configured limit", limit.to_string()),
            ],
        ),
        _ => return Err(symrs_error("unrecognized recurrence exclusion")),
    };
    Ok(card("Laurent recurrence not checked", status, &rows))
}

/// Finds dominant balances and runs the forward Laurent recurrence.
#[pyfunction]
fn analyze_kruskal_poles(
    terms: Vec<PyDifferentialMonomial>,
    recurrence_limit: usize,
) -> PyResult<Vec<PyKruskalBalance>> {
    let terms = terms.into_iter().map(|term| term.0).collect::<Vec<_>>();
    p::painleve::analyze_kruskal_poles(&terms, recurrence_limit)
        .map(|balances| balances.into_iter().map(PyKruskalBalance).collect())
        .map_err(symrs_error)
}

fn wrap_polynomial(value: Polynomial) -> PyResult<PyPolynomial> {
    let ring = value.variables().to_vec();
    PyPolynomial::from_polynomial(value, ring)
}
