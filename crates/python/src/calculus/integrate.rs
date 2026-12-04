//! Python access to definite and rule-based indefinite integration.

use num_rational::BigRational;
use pyo3::exceptions::{PyNotImplementedError, PyOverflowError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use symrs::{
    DefiniteIntegralOutcome, DefiniteIntegralUnsupported, Expr, Symbol, definite_integral,
};
use symrs_integrate::{
    IntegrateLimits, IntegrateOptions, IntegrateOutcome, IntegrateResult, IntegrateStop,
    IntegrationTrace, NumericVerification, VerificationMode,
};

use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::display::html::{self, Tone};
use crate::support::symrs_error;

use super::pi_interval::integrate_pi_interval;

/// An integration outcome and its optional trace and derivative evidence.
#[pyclass(frozen, module = "symrs")]
struct RuleIntegrateResult {
    result: IntegrateResult,
    verification_requested: bool,
}

#[pymethods]
impl RuleIntegrateResult {
    /// The primitive, or a partial expression with unevaluated integrals.
    #[getter]
    fn expr(&self) -> Option<PyExpr> {
        self.primitive_or_partial()
            .map(|expr| PyExpr::from_expr(expr.clone()))
    }

    #[getter]
    fn outcome(&self) -> &'static str {
        match self.result.outcome() {
            IntegrateOutcome::Solved(_) => "solved",
            IntegrateOutcome::Partial(_) => "partial",
            IntegrateOutcome::Unsolved => "unsolved",
        }
    }

    #[getter]
    fn solved(&self) -> bool {
        matches!(self.result.outcome(), IntegrateOutcome::Solved(_))
    }

    /// The first reason the rules could not complete the integral, if any.
    #[getter]
    fn stop(&self) -> Option<&'static str> {
        self.result.stop().map(|stop| match stop {
            IntegrateStop::NoRule => "no_rule",
            IntegrateStop::Cycle => "cycle",
            IntegrateStop::DepthLimit => "depth_limit",
            IntegrateStop::NodeLimit => "node_limit",
            IntegrateStop::StepLimit => "step_limit",
            IntegrateStop::MatchLimit => "match_limit",
        })
    }

    /// The ordered list of applied rules, or None when tracing is disabled.
    #[getter]
    fn trace<'py>(&self, py: Python<'py>) -> PyResult<Option<Vec<Bound<'py, PyDict>>>> {
        self.result
            .trace()
            .map(|trace| {
                trace
                    .steps()
                    .map(|step| {
                        let item = PyDict::new(py);
                        item.set_item("rule", step.rule_id())?;
                        item.set_item("rank", step.priority())?;
                        item.set_item("input", PyExpr::from_expr(step.input().clone()))?;
                        item.set_item("output", PyExpr::from_expr(step.output().clone()))?;
                        Ok(item)
                    })
                    .collect()
            })
            .transpose()
    }

    /// True if a requested check passed without a numerical mismatch.
    #[getter]
    fn verified(&self) -> Option<bool> {
        self.verification_requested.then(|| {
            self.result
                .verification()
                .is_some_and(|report| report.is_verified())
        })
    }

    #[getter]
    fn verification_summary(&self) -> Option<String> {
        if !self.verification_requested {
            return None;
        }
        let Some(report) = self.result.verification() else {
            return Some("not checked: no complete primitive".to_owned());
        };
        let symbolic = report.symbolic_certified().map(|certified| {
            if certified {
                "symbolic: certified"
            } else {
                "symbolic: not certified"
            }
        });
        let numeric = report.numeric().map(|evidence| match evidence {
            NumericVerification::Passed {
                samples,
                max_scaled_error,
            } => {
                format!(
                    "numeric: passed ({samples} samples, max scaled error {max_scaled_error:e})"
                )
            }
            NumericVerification::Mismatch {
                point,
                expected,
                observed,
            } => {
                format!("numeric: mismatch at {point} (expected {expected}, observed {observed})")
            }
            NumericVerification::Inconclusive { samples } => {
                format!("numeric: inconclusive ({samples} samples)")
            }
        });
        Some(
            symbolic
                .map(str::to_owned)
                .into_iter()
                .chain(numeric)
                .collect::<Vec<_>>()
                .join("; "),
        )
    }

    fn _repr_latex_(&self) -> String {
        self.primitive_or_partial().map_or_else(
            || inline_math(r"\text{Unsolved}"),
            |expr| inline_math(&latex(expr)),
        )
    }

    fn _repr_html_(&self) -> String {
        let mut rows = Vec::new();
        let outcome = match self.result.outcome() {
            IntegrateOutcome::Solved(expr) => {
                rows.push(("Primitive", inline_math(&latex(expr))));
                "Solved"
            }
            IntegrateOutcome::Partial(expr) => {
                rows.push(("Partial primitive", inline_math(&latex(expr))));
                "Partially solved"
            }
            IntegrateOutcome::Unsolved => "Unsolved",
        };
        if let Some(summary) = self.verification_summary() {
            rows.push(("Verification", summary));
        }
        let card = html::card("Rule integration", outcome, &rows);
        let badge = self.status_badge();
        let trace = self.result.trace().map_or_else(String::new, trace_html);
        format!("<div>{card}<p>{badge}</p>{trace}</div>")
    }
}

impl RuleIntegrateResult {
    fn primitive_or_partial(&self) -> Option<&Expr> {
        match self.result.outcome() {
            IntegrateOutcome::Solved(expr) | IntegrateOutcome::Partial(expr) => Some(expr),
            IntegrateOutcome::Unsolved => None,
        }
    }

    fn status_badge(&self) -> String {
        if let Some(stop) = self.stop() {
            return html::badge(
                &format!("Stopped: {}", stop.replace('_', " ")),
                Tone::Caution,
            );
        }
        let (label, tone) = match self.result.verification() {
            Some(report) if report.is_verified() => {
                let label = if report.symbolic_certified() == Some(true) {
                    "Verified symbolically"
                } else {
                    "Verified numerically"
                };
                (label, Tone::Success)
            }
            Some(report)
                if matches!(report.numeric(), Some(NumericVerification::Mismatch { .. })) =>
            {
                ("Numerical mismatch", Tone::Caution)
            }
            Some(_) => ("Verification inconclusive", Tone::Caution),
            None => ("Verification not requested", Tone::Caution),
        };
        html::badge(label, tone)
    }
}

fn trace_html(trace: &IntegrationTrace) -> String {
    let rows = trace
        .steps()
        .map(|step| {
            vec![
                step.rule_id().to_owned(),
                step.priority().to_string(),
                step.depth().to_string(),
                inline_math(&latex(step.input())),
                inline_math(&latex(step.output())),
            ]
        })
        .collect::<Vec<_>>();
    html::details(
        &format!("Rule trace ({})", rows.len()),
        &html::table(&["Rule", "Rank", "Depth", "Input", "Output"], &rows),
    )
}

/// Integrate exactly on a strictly increasing finite interval.
///
/// Rational bounds use the general checked integrator. Rational multiples of
/// Pi use a restricted, globally smooth trigonometric-polynomial path.
///
/// Raises ValueError for invalid intervals, other variables, or poles;
/// NotImplementedError for unsupported integrands or uncertified domains;
/// and OverflowError if a native work limit is reached.
#[pyfunction]
fn definite_integrate(
    expr: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    lower: &Bound<'_, PyAny>,
    upper: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    let py = expr.py();
    let expr = PyExpr::coerce_expr(expr)?;
    let var = PyExpr::coerce_symbol(var)?;
    let lower = PyExpr::coerce_expr(lower)?;
    let upper = PyExpr::coerce_expr(upper)?;
    if !lower.domain_conditions().is_empty() || !upper.domain_conditions().is_empty() {
        return Err(PyNotImplementedError::new_err(
            "definite integration bounds must not carry domain conditions",
        ));
    }
    py.detach(|| match (lower.as_rational(), upper.as_rational()) {
        (Some(lower), Some(upper)) => integrate_rational_interval(&expr, &var, lower, upper),
        _ => integrate_pi_interval(&expr, &var, &lower, &upper),
    })
    .map(PyExpr::from_expr)
}

fn integrate_rational_interval(
    expr: &Expr,
    var: &Symbol,
    lower: &BigRational,
    upper: &BigRational,
) -> PyResult<Expr> {
    match definite_integral(expr, var, lower.clone(), upper.clone()) {
        DefiniteIntegralOutcome::Finite(result) => Ok(result.value().clone()),
        DefiniteIntegralOutcome::Divergent(reason) => Err(symrs_error(reason)),
        DefiniteIntegralOutcome::Unsupported(
            reason @ (DefiniteIntegralUnsupported::InvalidInterval
            | DefiniteIntegralUnsupported::OtherVariables),
        ) => Err(symrs_error(reason)),
        DefiniteIntegralOutcome::Unsupported(
            reason @ DefiniteIntegralUnsupported::CertificateMismatch,
        ) => Err(PyRuntimeError::new_err(reason.to_string())),
        DefiniteIntegralOutcome::Unsupported(reason) => {
            Err(PyNotImplementedError::new_err(reason.to_string()))
        }
        DefiniteIntegralOutcome::ResourceLimit(limit) => {
            Err(PyOverflowError::new_err(limit.to_string()))
        }
    }
}

/// Finds an indefinite primitive using the built-in rules and unchecked real algebra.
/// The primitive is local to intervals where the integrand and formula are defined.
/// Set verify to "symbolic", "numeric", or "both" for post-hoc derivative checks,
/// and trace=True to record the applied rules.
#[pyfunction]
#[pyo3(signature = (expr, var, *, verify = None, trace = false, max_depth = 64, max_nodes = 65_536, max_steps = 1_024))]
fn integrate_rules(
    expr: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    verify: Option<&str>,
    trace: bool,
    max_depth: usize,
    max_nodes: usize,
    max_steps: usize,
) -> PyResult<RuleIntegrateResult> {
    let py = expr.py();
    let expr = PyExpr::coerce_expr(expr)?;
    let var = PyExpr::coerce_symbol(var)?;
    let (options, verification_requested) =
        options(verify, trace, max_depth, max_nodes, max_steps)?;
    let result = py
        .detach(|| symrs_integrate::integrate(&expr, &var, &options))
        .map_err(symrs_error)?;
    Ok(RuleIntegrateResult {
        result,
        verification_requested,
    })
}

/// Integrates expressions against one variable, preserving input order.
/// The options have the same meaning as in integrate_rules.
#[pyfunction]
#[pyo3(signature = (expressions, var, *, verify = None, trace = false, max_depth = 64, max_nodes = 65_536, max_steps = 1_024))]
fn batch_integrate(
    expressions: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    verify: Option<&str>,
    trace: bool,
    max_depth: usize,
    max_nodes: usize,
    max_steps: usize,
) -> PyResult<Vec<RuleIntegrateResult>> {
    let (options, verification_requested) =
        options(verify, trace, max_depth, max_nodes, max_steps)?;
    let var = PyExpr::coerce_symbol(var)?;
    let values = expressions
        .try_iter()?
        .map(|value| PyExpr::coerce_expr(&value?))
        .collect::<PyResult<Vec<_>>>()?;
    let items = values.iter().map(|expr| (expr, &var)).collect::<Vec<_>>();
    expressions
        .py()
        .detach(|| symrs_integrate::integrate_batch(&items, &options))
        .into_iter()
        .map(|result| {
            Ok(RuleIntegrateResult {
                result: result.map_err(symrs_error)?,
                verification_requested,
            })
        })
        .collect()
}

/// Returns the number of compiled static MIT RUBI IR rules.
#[pyfunction]
fn rubi_ir_rule_count() -> usize {
    symrs_integrate::rubi_ir_rule_count()
}

/// Integrates directly through the static MIT RUBI IR decision tree.
#[pyfunction]
#[pyo3(signature = (expr, var, *, verify = None, trace = false, max_depth = 64, max_nodes = 65_536, max_steps = 1_024))]
fn integrate_rubi_ir(
    expr: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    verify: Option<&str>,
    trace: bool,
    max_depth: usize,
    max_nodes: usize,
    max_steps: usize,
) -> PyResult<RuleIntegrateResult> {
    let py = expr.py();
    let expr = PyExpr::coerce_expr(expr)?;
    let var = PyExpr::coerce_symbol(var)?;
    let (options, verification_requested) =
        options(verify, trace, max_depth, max_nodes, max_steps)?;
    let result = py.detach(|| symrs_integrate::integrate_rubi_ir(&expr, &var, options));
    Ok(RuleIntegrateResult {
        result,
        verification_requested,
    })
}

/// Integrates expressions in parallel through the static MIT RUBI IR decision tree.
#[pyfunction]
#[pyo3(signature = (expressions, var, *, verify = None, trace = false, max_depth = 64, max_nodes = 65_536, max_steps = 1_024))]
fn batch_integrate_rubi_ir(
    expressions: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    verify: Option<&str>,
    trace: bool,
    max_depth: usize,
    max_nodes: usize,
    max_steps: usize,
) -> PyResult<Vec<RuleIntegrateResult>> {
    let (options, verification_requested) =
        options(verify, trace, max_depth, max_nodes, max_steps)?;
    let var = PyExpr::coerce_symbol(var)?;
    let values = expressions
        .try_iter()?
        .map(|value| PyExpr::coerce_expr(&value?))
        .collect::<PyResult<Vec<_>>>()?;
    let items = values.iter().map(|expr| (expr, &var)).collect::<Vec<_>>();
    Ok(expressions
        .py()
        .detach(|| symrs_integrate::integrate_rubi_ir_batch(&items, &options))
        .into_iter()
        .map(|result| RuleIntegrateResult {
            result,
            verification_requested,
        })
        .collect())
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<RuleIntegrateResult>()?;
    module.add_function(wrap_pyfunction!(definite_integrate, module)?)?;
    module.add_function(wrap_pyfunction!(integrate_rules, module)?)?;
    module.add_function(wrap_pyfunction!(batch_integrate, module)?)?;
    module.add_function(wrap_pyfunction!(rubi_ir_rule_count, module)?)?;
    module.add_function(wrap_pyfunction!(integrate_rubi_ir, module)?)?;
    module.add_function(wrap_pyfunction!(batch_integrate_rubi_ir, module)?)
}

fn options(
    verify: Option<&str>,
    trace: bool,
    max_depth: usize,
    max_nodes: usize,
    max_steps: usize,
) -> PyResult<(IntegrateOptions, bool)> {
    let verification = match verify {
        None | Some("none") => VerificationMode::Off,
        Some("symbolic") => VerificationMode::Symbolic,
        Some("numeric") => VerificationMode::Numeric,
        Some("both") => VerificationMode::Both,
        Some(_) => {
            return Err(PyValueError::new_err(
                "verify must be None, 'none', 'symbolic', 'numeric', or 'both'",
            ));
        }
    };
    let options = IntegrateOptions::default()
        .with_limits(IntegrateLimits::new(max_depth, max_nodes, max_steps))
        .with_verification(verification)
        .with_trace(trace);
    Ok((options, verification != VerificationMode::Off))
}
