//! Notebook-friendly traces for checked exact integration.

use pyo3::prelude::*;
use symrs::math::{
    NativeIntegrationTrace, integrate_native, integrate_rational, partial_fraction_decomposition,
};
use symrs::{Expr, RationalFunction, Symbol, differentiate};

use crate::core::latex;
use crate::support::symrs_error;

/// A titled, ordered derivation summary suitable for notebooks and logs.
#[pyclass(frozen, name = "StepOverview", module = "symrs")]
pub struct PyStepOverview {
    title: String,
    summary: String,
    steps: Vec<String>,
}

impl PyStepOverview {
    pub(crate) fn new(
        title: impl Into<String>,
        summary: impl Into<String>,
        steps: Vec<String>,
    ) -> Self {
        Self {
            title: title.into(),
            summary: summary.into(),
            steps,
        }
    }

    pub(crate) fn step_list(&self) -> Vec<String> {
        self.steps.clone()
    }
}

#[pymethods]
impl PyStepOverview {
    /// Short human-readable title of the derivation.
    #[getter]
    fn title(&self) -> String {
        self.title.clone()
    }

    /// One-line summary of the method used.
    #[getter]
    fn summary(&self) -> String {
        self.summary.clone()
    }

    /// Ordered derivation steps.
    #[getter]
    fn steps(&self) -> Vec<String> {
        self.steps.clone()
    }

    /// Number of recorded steps.
    fn __len__(&self) -> usize {
        self.steps.len()
    }

    fn __str__(&self) -> String {
        let mut rendered = format!("{}\n{}\n", self.title, self.summary);
        for (index, step) in self.steps.iter().enumerate() {
            rendered.push_str(&format!("{}. {}\n", index + 1, step));
        }
        rendered
    }

    fn __repr__(&self) -> String {
        format!(
            "StepOverview(title={:?}, steps={})",
            self.title,
            self.steps.len()
        )
    }

    /// LaTeX source for Jupyter/IPython rich display.
    fn _repr_latex_(&self) -> String {
        latex::latex_steps(&self.title, &self.steps)
    }
}

fn describe_trace(trace: &NativeIntegrationTrace) -> String {
    match trace {
        NativeIntegrationTrace::StrategySelected { strategy, .. } => {
            format!("Selected the {strategy:?} integration strategy.")
        }
        NativeIntegrationTrace::CandidateGenerated { .. } => {
            "Generated a candidate antiderivative identity.".to_owned()
        }
        NativeIntegrationTrace::ReductionChecked { accepted, .. } => {
            if *accepted {
                "Checked the candidate identity symbolically.".to_owned()
            } else {
                "Rejected a candidate that failed independent checking.".to_owned()
            }
        }
        NativeIntegrationTrace::ResidualResolved { method, .. } => {
            format!("Resolved a residual integral with {method:?}.")
        }
        NativeIntegrationTrace::ReductionsComposed {
            remaining_residuals,
            ..
        } => format!("Composed checked reductions; {remaining_residuals} residual(s) remain."),
        NativeIntegrationTrace::FinalDerivativeVerified { accepted, .. } => {
            if *accepted {
                "Verified the final antiderivative by exact differentiation.".to_owned()
            } else {
                "Final derivative verification failed.".to_owned()
            }
        }
    }
}

fn rational_steps(
    integrand: &Expr,
    rational: &RationalFunction,
    variable: &Symbol,
    result: &Expr,
) -> PyResult<Vec<String>> {
    let mut steps = vec![format!(
        "Rewrote the integrand as a rational function in {}.",
        variable.name()
    )];
    if let Ok(decomposition) = partial_fraction_decomposition(rational, variable) {
        steps.push(format!(
            "Split the integrand into {} partial-fraction term(s).",
            decomposition.terms.len()
        ));
    }
    steps.push("Integrated every term with the exact rational backend.".to_owned());
    let derivative = differentiate(result, variable).map_err(symrs_error)?;
    let verified = match (
        RationalFunction::from_expr_algebraic(&derivative),
        RationalFunction::from_expr_algebraic(integrand),
    ) {
        (Ok(left), Ok(right)) => left == right,
        _ => false,
    };
    if verified {
        steps.push("Verified the antiderivative by exact differentiation.".to_owned());
    }
    Ok(steps)
}

pub(crate) fn integrate_with_overview(
    integrand: &Expr,
    variable: &Symbol,
) -> PyResult<(Expr, PyStepOverview)> {
    if let Ok(rational) = RationalFunction::from_expr_algebraic(integrand)
        && let Ok(integral) = integrate_rational(&rational, variable)
    {
        let result = integral
            .to_expr()
            .map_err(symrs_error)?
            .with_conditions(integrand.domain_conditions().iter().cloned());
        let steps = rational_steps(integrand, &rational, variable, &result)?;
        let overview = PyStepOverview::new(
            "Rational integration",
            format!(
                "Integrated an exact rational function of {} over Q.",
                variable.name()
            ),
            steps,
        );
        return Ok((result, overview));
    }
    let execution = integrate_native(integrand, variable);
    let steps = execution
        .trace()
        .iter()
        .map(describe_trace)
        .collect::<Vec<_>>();
    match execution.outcome() {
        Ok(certified) => Ok((
            certified.expression().clone(),
            PyStepOverview::new(
                "Native reduction",
                format!(
                    "Reduced the integrand with checked native strategies in {}.",
                    variable.name()
                ),
                steps,
            ),
        )),
        Err(error) => Err(symrs_error(error)),
    }
}
