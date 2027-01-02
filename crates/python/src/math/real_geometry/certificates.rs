//! Wu characteristic sets and theorem proofs.

use pyo3::prelude::*;
use symrs::Polynomial;
use symrs::real_geometry::{
    CadLimits,
    wu::{self, CharacteristicSet, WuProofResult},
};

use super::sample::{Sample, sample_table, wrap_sample};
use crate::{
    coerce as exact,
    core::{
        PyExpr,
        latex::{inline_math, latex},
    },
    display::html,
    support::symrs_error,
};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyCharacteristicSet>()?;
    module.add_class::<PyWuProofResult>()?;
    module.add_function(wrap_pyfunction!(characteristic_set, module)?)?;
    module.add_function(wrap_pyfunction!(wu_prove_theorem, module)?)
}

/// An ascending Ritt-Wu characteristic set with explicit non-degeneracy conditions.
#[pyclass(frozen, name = "CharacteristicSet", module = "symrs.real_geometry")]
struct PyCharacteristicSet(CharacteristicSet);

#[pymethods]
impl PyCharacteristicSet {
    fn _repr_latex_(&self) -> String {
        let equations = self
            .0
            .equations()
            .map(|polynomial| format!("{} = 0", latex(&polynomial.to_expr())));
        let premises = self
            .0
            .non_degeneracy_conditions()
            .map(|polynomial| format!(r"{} \ne 0", latex(&polynomial.to_expr())));
        let body = equations
            .chain(premises)
            .collect::<Vec<_>>()
            .join(r",\quad ");
        inline_math(&format!(r"\left\{{{body}\right\}}"))
    }

    /// Equations (equal to zero), in increasing leader rank.
    #[getter]
    fn equations(&self) -> Vec<PyExpr> {
        exact::wrap_exprs(self.0.equations().map(Polynomial::to_expr))
    }

    /// Initials that must be nonzero for the pseudo-reduction implication.
    #[getter]
    fn non_degeneracy_conditions(&self) -> Vec<PyExpr> {
        exact::wrap_exprs(self.0.non_degeneracy_conditions().map(Polynomial::to_expr))
    }
}

/// The result of a bounded Wu proof on the nondegenerate hypothesis locus.
#[pyclass(frozen, name = "WuProofResult", module = "symrs.real_geometry")]
struct PyWuProofResult(WuProofResult);

#[pymethods]
impl PyWuProofResult {
    fn _repr_html_(&self) -> String {
        let card = html::card(
            "Wu proof",
            "Bounded proof on the nondegenerate locus",
            &[("Status", self.status().to_owned())],
        );
        if let WuProofResult::Disproved { counterexample } = &self.0 {
            format!(
                "{card}{}",
                html::details("Counterexample", &sample_table(counterexample))
            )
        } else {
            card
        }
    }

    /// One of proved, disproved, or undetermined.
    #[getter]
    fn status(&self) -> &'static str {
        match self.0 {
            WuProofResult::Proved { .. } => "proved",
            WuProofResult::Disproved { .. } => "disproved",
            WuProofResult::Undetermined => "undetermined",
        }
    }

    /// The characteristic set of a successful proof.
    #[getter]
    fn characteristic_set(&self) -> Option<PyCharacteristicSet> {
        match &self.0 {
            WuProofResult::Proved {
                characteristic_set, ..
            } => Some(PyCharacteristicSet(characteristic_set.clone())),
            _ => None,
        }
    }

    /// Initials that must be nonzero in the proved implication.
    #[getter]
    fn non_degeneracy_conditions(&self) -> Option<Vec<PyExpr>> {
        match &self.0 {
            WuProofResult::Proved {
                non_degeneracy_conditions,
                ..
            } => Some(exact::wrap_exprs(
                non_degeneracy_conditions.iter().map(Polynomial::to_expr),
            )),
            _ => None,
        }
    }

    /// A certified real counterexample, if disproved.
    #[getter]
    fn counterexample(&self) -> Option<Sample> {
        match &self.0 {
            WuProofResult::Disproved { counterexample } => Some(wrap_sample(counterexample)),
            _ => None,
        }
    }
}

/// Build an ascending characteristic set, with the last variable ranking highest.
#[pyfunction]
fn characteristic_set(
    py: Python<'_>,
    hypotheses: &Bound<'_, PyAny>,
    variable_order: &Bound<'_, PyAny>,
) -> PyResult<PyCharacteristicSet> {
    let hypotheses = exact::polynomials(hypotheses)?;
    let variable_order = exact::symbols(variable_order)?;
    py.detach(|| wu::characteristic_set(&hypotheses, &variable_order, CadLimits::default()))
        .map(PyCharacteristicSet)
        .map_err(symrs_error)
}

/// Prove a polynomial equality on the nondegenerate real hypothesis locus.
#[pyfunction]
fn wu_prove_theorem(
    py: Python<'_>,
    hypotheses: &Bound<'_, PyAny>,
    conclusion: &Bound<'_, PyAny>,
    variable_order: &Bound<'_, PyAny>,
) -> PyResult<PyWuProofResult> {
    let hypotheses = exact::polynomials(hypotheses)?;
    let conclusion = exact::polynomial(conclusion)?;
    let variable_order = exact::symbols(variable_order)?;
    py.detach(|| wu::wu_prove_theorem(&hypotheses, &conclusion, &variable_order))
        .map(PyWuProofResult)
        .map_err(symrs_error)
}
