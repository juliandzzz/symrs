//! Polynomial transition maps, invariant ideals, and exact ranking proofs.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs::{Polynomial, PolynomialIdeal, math::LinearProgramLimits};
use symrs_verify::{
    invariant as i,
    smt::SmtLimits,
    termination as t,
    transition::{PolynomialLimits, Transition as PolynomialTransition},
};

use super::smt::{SmtModel, coerce_smt_formula, model_html};
use crate::coerce::{Scalar, Variable, expressions, variables};
use crate::core::PyExpr;
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Transition>()?;
    module.add_class::<RankingResult>()?;
    module.add_function(wrap_pyfunction!(synthesize_invariants, module)?)?;
    module.add_function(wrap_pyfunction!(ideal_fixpoint, module)?)?;
    module.add_function(wrap_pyfunction!(verify_ranking_function, module)?)?;
    module.add_function(wrap_pyfunction!(synthesize_linear_ranking, module)?)?;
    Ok(())
}

/// A simultaneous polynomial update on a declared set of real coordinates.
#[pyclass(frozen, module = "symrs.verify")]
pub(super) struct Transition(PolynomialTransition);

impl Transition {
    pub(super) fn as_native(&self) -> &PolynomialTransition {
        &self.0
    }
}

#[pymethods]
impl Transition {
    #[new]
    fn new(
        py: Python<'_>,
        coordinates: Vec<Variable>,
        assignments: Vec<(Variable, Scalar)>,
    ) -> PyResult<Self> {
        py.detach(|| {
            let assignments = assignments
                .into_iter()
                .map(|(name, value)| Polynomial::from_expr(&value.0).map(|poly| (name.0, poly)))
                .collect::<Result<Vec<_>, _>>()
                .map_err(symrs_error)?;
            PolynomialTransition::new(variables(coordinates), assignments)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[getter]
    fn coordinates(&self) -> Vec<String> {
        self.0
            .coordinates()
            .map(|coordinate| coordinate.name().to_owned())
            .collect()
    }

    /// Return a basis of fixed or jointly inductive invariants in the given initial ideal.
    #[pyo3(signature = (initial, max_degree, *, mode="fixed"))]
    fn synthesize_invariants(
        &self,
        py: Python<'_>,
        initial: Vec<Scalar>,
        max_degree: u32,
        mode: &str,
    ) -> PyResult<Vec<PyExpr>> {
        let mode = match mode {
            "fixed" => i::InvariantMode::Fixed,
            "inductive" => i::InvariantMode::Inductive,
            _ => return Err(PyValueError::new_err("mode must be fixed or inductive")),
        };
        py.detach(|| {
            let ideal = initial_ideal(initial, &self.0)?;
            let basis = i::synthesize_invariants(
                &ideal,
                &self.0,
                max_degree,
                mode,
                i::InvariantLimits::default(),
            )
            .map_err(symrs_error)?;
            Ok(expressions(basis.iter().map(Polynomial::to_expr)))
        })
    }

    /// Return a generating basis of the stabilized initial ideal under transition pullback.
    fn ideal_fixpoint(&self, py: Python<'_>, initial: Vec<Scalar>) -> PyResult<Vec<PyExpr>> {
        py.detach(|| {
            let ideal = initial_ideal(initial, &self.0)?;
            let fixed = i::ideal_fixpoint(&ideal, &self.0, i::InvariantLimits::default())
                .map_err(symrs_error)?;
            Ok(expressions(
                fixed.generators().iter().map(Polynomial::to_expr),
            ))
        })
    }

    /// Prove nonnegativity and decrease by at least one on the supplied domain.
    fn verify_ranking(
        &self,
        py: Python<'_>,
        domain: &Bound<'_, PyAny>,
        ranking: Scalar,
    ) -> PyResult<RankingResult> {
        let domain = coerce_smt_formula(py, domain)?;
        py.detach(|| {
            let ranking = Polynomial::from_expr(&ranking.0).map_err(symrs_error)?;
            t::verify_ranking_function(
                &domain,
                &self.0,
                &ranking,
                PolynomialLimits::default(),
                SmtLimits::default(),
            )
            .map(RankingResult)
            .map_err(symrs_error)
        })
    }

    /// Return a rational affine ranking, or None if no such ranking exists.
    fn synthesize_linear_ranking(
        &self,
        py: Python<'_>,
        domain: &Bound<'_, PyAny>,
    ) -> PyResult<Option<PyExpr>> {
        let domain = coerce_smt_formula(py, domain)?;
        py.detach(|| {
            t::synthesize_linear_ranking(
                &domain,
                &self.0,
                PolynomialLimits::default(),
                LinearProgramLimits::default(),
            )
            .map(|p| p.map(|p| PyExpr::from_expr(p.to_expr())))
            .map_err(symrs_error)
        })
    }
}

#[pyfunction]
#[pyo3(signature = (initial, transition, max_degree, *, mode="fixed"))]
fn synthesize_invariants(
    py: Python<'_>,
    initial: Vec<Scalar>,
    transition: &Transition,
    max_degree: u32,
    mode: &str,
) -> PyResult<Vec<PyExpr>> {
    transition.synthesize_invariants(py, initial, max_degree, mode)
}

#[pyfunction]
fn ideal_fixpoint(
    py: Python<'_>,
    initial: Vec<Scalar>,
    transition: &Transition,
) -> PyResult<Vec<PyExpr>> {
    transition.ideal_fixpoint(py, initial)
}

#[pyfunction]
fn verify_ranking_function(
    py: Python<'_>,
    domain: &Bound<'_, PyAny>,
    transition: &Transition,
    ranking: Scalar,
) -> PyResult<RankingResult> {
    transition.verify_ranking(py, domain, ranking)
}

#[pyfunction]
fn synthesize_linear_ranking(
    py: Python<'_>,
    domain: &Bound<'_, PyAny>,
    transition: &Transition,
) -> PyResult<Option<PyExpr>> {
    transition.synthesize_linear_ranking(py, domain)
}

#[pyclass(frozen, module = "symrs.verify")]
struct RankingResult(t::RankingResult);

#[pymethods]
impl RankingResult {
    #[getter]
    fn status(&self) -> &'static str {
        match &self.0 {
            t::RankingResult::Verified => "verified",
            t::RankingResult::Counterexample { .. } => "counterexample",
            t::RankingResult::Unknown { .. } => "unknown",
        }
    }

    #[getter]
    fn obligation(&self) -> Option<&'static str> {
        let obligation = match &self.0 {
            t::RankingResult::Counterexample { obligation, .. }
            | t::RankingResult::Unknown { obligation, .. } => obligation,
            t::RankingResult::Verified => return None,
        };
        Some(match obligation {
            t::RankingObligation::Nonnegative => "nonnegative",
            t::RankingObligation::UnitDecrease => "unit_decrease",
        })
    }

    #[getter]
    fn model(&self) -> Option<SmtModel> {
        match &self.0 {
            t::RankingResult::Counterexample { model, .. } => Some(SmtModel(model.clone())),
            _ => None,
        }
    }

    #[getter]
    fn reason(&self) -> Option<String> {
        match &self.0 {
            t::RankingResult::Unknown { reason, .. } => Some(reason.to_string()),
            _ => None,
        }
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let mut rows = Vec::new();
            if let Some(obligation) = self.obligation() {
                rows.push(("Obligation", obligation.to_owned()));
            }
            if let Some(reason) = self.reason() {
                rows.push(("Reason", reason));
            }
            let mut output = html::card("RankingResult", self.status(), &rows);
            if let t::RankingResult::Counterexample { model, .. } = &self.0 {
                output.push_str(&html::details(
                    "Countermodel to this obligation",
                    &model_html(model),
                ));
            }
            output
        })
    }
}

fn initial_ideal(
    initial: Vec<Scalar>,
    transition: &PolynomialTransition,
) -> PyResult<PolynomialIdeal> {
    let polynomials = initial
        .into_iter()
        .map(|value| Polynomial::from_expr(&value.0))
        .collect::<Result<Vec<_>, _>>()
        .map_err(symrs_error)?;
    PolynomialIdeal::new_with_limits(
        polynomials,
        transition.coordinates().cloned(),
        Default::default(),
    )
    .map_err(symrs_error)
}
