//! Structured polynomial statements and verification obligations.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs::Polynomial;
use symrs_verify::{hoare as h, smt::SmtLimits};

use super::smt::{SmtFormula, SmtModel, coerce_smt_formula, formula_latex, model_html};
use crate::coerce::{Scalar, Variable};
use crate::core::latex::inline_math;
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Stmt>()?;
    module.add_class::<VerificationCondition>()?;
    module.add_class::<VerificationReport>()?;
    module.add_class::<VcResult>()?;
    module.add_function(wrap_pyfunction!(weakest_precondition, module)?)?;
    module.add_function(wrap_pyfunction!(generate_vcs, module)?)?;
    module.add_function(wrap_pyfunction!(verify_hoare_triple, module)?)?;
    Ok(())
}

/// Structured polynomial statement. Assignments in a sequence execute in order.
#[pyclass(frozen, module = "symrs.verify")]
struct Stmt(h::Stmt);

#[pymethods]
impl Stmt {
    #[staticmethod]
    fn skip() -> Self {
        Self(h::Stmt::Skip)
    }

    #[staticmethod]
    fn assign(py: Python<'_>, variable: Variable, value: Scalar) -> PyResult<Self> {
        py.detach(|| {
            Polynomial::from_expr(&value.0)
                .map(|p| Self(h::Stmt::Assign(variable.0, p)))
                .map_err(symrs_error)
        })
    }

    #[staticmethod]
    fn sequence(statements: Vec<PyRef<'_, Stmt>>) -> PyResult<Self> {
        check_statements(statements.iter().map(|stmt| &stmt.0))?;
        Ok(Self(h::Stmt::Seq(
            statements.iter().map(|stmt| stmt.0.clone()).collect(),
        )))
    }

    #[staticmethod]
    fn if_else(
        py: Python<'_>,
        condition: &Bound<'_, PyAny>,
        then_branch: &Stmt,
        else_branch: &Stmt,
    ) -> PyResult<Self> {
        check_statements([&then_branch.0, &else_branch.0])?;
        Ok(Self(h::Stmt::If {
            cond: coerce_smt_formula(py, condition)?,
            then_branch: Box::new(then_branch.0.clone()),
            else_branch: Box::new(else_branch.0.clone()),
        }))
    }

    #[staticmethod]
    fn while_loop(
        py: Python<'_>,
        condition: &Bound<'_, PyAny>,
        invariant: &Bound<'_, PyAny>,
        body: &Stmt,
    ) -> PyResult<Self> {
        check_statements([&body.0])?;
        Ok(Self(h::Stmt::While {
            cond: coerce_smt_formula(py, condition)?,
            invariant: coerce_smt_formula(py, invariant)?,
            body: Box::new(body.0.clone()),
        }))
    }

    #[staticmethod]
    fn assert_(formula: &SmtFormula) -> Self {
        Self(h::Stmt::Assert(formula.0.clone()))
    }

    /// Compute the liberal weakest precondition relative to the annotated loop invariants.
    fn weakest_precondition(
        &self,
        py: Python<'_>,
        post: &Bound<'_, PyAny>,
    ) -> PyResult<SmtFormula> {
        let post = coerce_smt_formula(py, post)?;
        py.detach(|| {
            h::weakest_precondition(&self.0, &post, h::VcLimits::default())
                .map(SmtFormula)
                .map_err(symrs_error)
        })
    }

    /// Generate initialization, preservation, and exit obligations without discharging them.
    fn generate_vcs(
        &self,
        py: Python<'_>,
        pre: &Bound<'_, PyAny>,
        post: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<VerificationCondition>> {
        let pre = coerce_smt_formula(py, pre)?;
        let post = coerce_smt_formula(py, post)?;
        py.detach(|| {
            h::generate_vcs(&pre, &self.0, &post, h::VcLimits::default())
                .map(|conditions| conditions.iter().map(VerificationCondition::from).collect())
                .map_err(symrs_error)
        })
    }

    /// Prove partial correctness or return countermodels for failed obligations.
    fn verify(
        &self,
        py: Python<'_>,
        pre: &Bound<'_, PyAny>,
        post: &Bound<'_, PyAny>,
    ) -> PyResult<VerificationReport> {
        let pre = coerce_smt_formula(py, pre)?;
        let post = coerce_smt_formula(py, post)?;
        py.detach(|| {
            h::verify_hoare_triple(
                &pre,
                &self.0,
                &post,
                h::VcLimits::default(),
                SmtLimits::default(),
            )
            .map(VerificationReport)
            .map_err(symrs_error)
        })
    }
}

#[pyfunction]
fn weakest_precondition(
    py: Python<'_>,
    statement: &Stmt,
    post: &Bound<'_, PyAny>,
) -> PyResult<SmtFormula> {
    statement.weakest_precondition(py, post)
}

#[pyfunction]
fn generate_vcs(
    py: Python<'_>,
    pre: &Bound<'_, PyAny>,
    statement: &Stmt,
    post: &Bound<'_, PyAny>,
) -> PyResult<Vec<VerificationCondition>> {
    statement.generate_vcs(py, pre, post)
}

#[pyfunction]
fn verify_hoare_triple(
    py: Python<'_>,
    pre: &Bound<'_, PyAny>,
    statement: &Stmt,
    post: &Bound<'_, PyAny>,
) -> PyResult<VerificationReport> {
    statement.verify(py, pre, post)
}

/// A universally quantified implication, with free variables representing the quantified state.
#[pyclass(frozen, module = "symrs.verify")]
#[derive(Clone)]
struct VerificationCondition {
    kind: h::VcKind,
    formula: SmtFormula,
}

#[pymethods]
impl VerificationCondition {
    #[getter]
    fn kind(&self) -> &'static str {
        vc_kind(self.kind)
    }

    #[getter]
    fn loop_id(&self) -> Option<usize> {
        vc_loop_id(self.kind)
    }

    #[getter]
    fn formula(&self) -> SmtFormula {
        self.formula.clone()
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&formula_latex(&self.formula.0))
    }
}

impl From<&h::VerificationCondition> for VerificationCondition {
    fn from(condition: &h::VerificationCondition) -> Self {
        Self {
            kind: condition.kind(),
            formula: SmtFormula(condition.formula().clone()),
        }
    }
}

#[pyclass(frozen, module = "symrs.verify")]
struct VerificationReport(h::VerificationReport);

#[pymethods]
impl VerificationReport {
    #[getter]
    fn is_verified(&self) -> bool {
        self.0.is_verified()
    }

    #[getter]
    fn obligations(&self) -> Vec<VcResult> {
        self.0
            .obligations()
            .map(|(condition, outcome)| {
                let (countermodel, reason) = match outcome {
                    h::VcOutcome::Valid => (None, None),
                    h::VcOutcome::Counterexample(model) => (Some(model.clone()), None),
                    h::VcOutcome::Unknown(reason) => (None, Some(reason.to_string())),
                };
                VcResult {
                    condition: VerificationCondition::from(condition),
                    status: vc_status(outcome),
                    countermodel,
                    reason,
                }
            })
            .collect()
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            const PREVIEW_ROWS: usize = 16;
            let obligations = self.0.obligations();
            let total = obligations.len();
            let (status, tone) = if self.is_verified() {
                ("verified", html::Tone::Success)
            } else {
                ("not verified", html::Tone::Caution)
            };
            let rows: Vec<_> = obligations
                .take(PREVIEW_ROWS)
                .map(|(condition, outcome)| {
                    let kind = condition.kind();
                    vec![
                        vc_kind(kind).to_owned(),
                        vc_loop_id(kind).map_or_else(|| "—".to_owned(), |id| id.to_string()),
                        vc_status(outcome).to_owned(),
                        inline_math(&formula_latex(condition.formula())),
                        match outcome {
                            h::VcOutcome::Unknown(reason) => reason.to_string(),
                            _ => String::new(),
                        },
                    ]
                })
                .collect();
            let card = html::card(
                "VerificationReport",
                "Hoare verification obligations",
                &[("Obligations", total.to_string())],
            );
            let table = html::table(&["Kind", "Loop", "Status", "Formula", "Reason"], &rows);
            let summary = format!("Obligations (showing {} of {total})", rows.len());
            format!(
                "{card}{}{}",
                html::badge(status, tone),
                html::details(&summary, &table)
            )
        })
    }
}

/// Outcome of an individual condition. A countermodel need not be a reachable state.
#[pyclass(frozen, module = "symrs.verify")]
struct VcResult {
    condition: VerificationCondition,
    status: &'static str,
    countermodel: Option<symrs_verify::smt::Model>,
    reason: Option<String>,
}

#[pymethods]
impl VcResult {
    #[getter]
    fn condition(&self) -> VerificationCondition {
        self.condition.clone()
    }

    #[getter]
    fn status(&self) -> &'static str {
        self.status
    }

    #[getter]
    fn countermodel(&self) -> Option<SmtModel> {
        self.countermodel.clone().map(SmtModel)
    }

    #[getter]
    fn reason(&self) -> Option<&str> {
        self.reason.as_deref()
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let mut rows = vec![
                ("Kind", self.condition.kind().to_owned()),
                ("Condition", self.condition._repr_latex_()),
            ];
            if let Some(id) = self.condition.loop_id() {
                rows.push(("Loop", id.to_string()));
            }
            if let Some(reason) = self.reason() {
                rows.push(("Reason", reason.to_owned()));
            }
            let mut output = html::card("VcResult", self.status(), &rows);
            if let Some(model) = &self.countermodel {
                output.push_str(&html::details(
                    "Countermodel to this obligation",
                    &model_html(model),
                ));
            }
            output
        })
    }
}

fn vc_kind(kind: h::VcKind) -> &'static str {
    match kind {
        h::VcKind::Entry => "entry",
        h::VcKind::LoopInitialization => "loop_initialization",
        h::VcKind::LoopPreservation(_) => "loop_preservation",
        h::VcKind::LoopExit(_) => "loop_exit",
    }
}

fn vc_loop_id(kind: h::VcKind) -> Option<usize> {
    match kind {
        h::VcKind::LoopPreservation(id) | h::VcKind::LoopExit(id) => Some(id),
        h::VcKind::Entry | h::VcKind::LoopInitialization => None,
    }
}

fn vc_status(outcome: &h::VcOutcome) -> &'static str {
    match outcome {
        h::VcOutcome::Valid => "valid",
        h::VcOutcome::Counterexample(_) => "counterexample",
        h::VcOutcome::Unknown(_) => "unknown",
    }
}

fn check_statements<'a>(statements: impl IntoIterator<Item = &'a h::Stmt>) -> PyResult<()> {
    let mut pending = vec![(statements.into_iter().collect::<Vec<_>>().into_iter(), 1)];
    let mut size = 1usize;
    while let Some((siblings, depth)) = pending.last_mut() {
        symrs::check_cancelled().map_err(symrs_error)?;
        let Some(statement) = siblings.next() else {
            pending.pop();
            continue;
        };
        let depth = *depth;
        size += 1;
        if size > 1_000_000 || depth > 128 {
            return Err(PyValueError::new_err(
                "constructed statement exceeds its node or depth budget",
            ));
        }
        let children: Vec<_> = match statement {
            h::Stmt::Seq(children) => children.iter().collect(),
            h::Stmt::If {
                then_branch,
                else_branch,
                ..
            } => vec![then_branch.as_ref(), else_branch.as_ref()],
            h::Stmt::While { body, .. } => vec![body.as_ref()],
            h::Stmt::Skip | h::Stmt::Assign(..) | h::Stmt::Assert(_) => continue,
        };
        pending.push((children.into_iter(), depth + 1));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_programs_are_checked_before_cloning() {
        let statements = vec![h::Stmt::Skip; 4096];
        check_statements(&statements).unwrap();
        let token = symrs::CancellationToken::new();
        token.cancel();
        assert!(symrs::with_cancellation(&token, || check_statements(&statements)).is_err());
    }
}
