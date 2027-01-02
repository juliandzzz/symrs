//! Symbolic diffusion steps and compiled terminal payoff kernels.

use pyo3::prelude::*;
use symrs_sde::codegen;

use super::SdeSystem;
use crate::coerce::{Scalar, Variable, expressions, variables};
use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<SdeScheme>()?;
    module.add_class::<SymbolicStep>()?;
    module.add_class::<TerminalPayoff>()?;
    module.add_class::<TerminalWeight>()?;
    module.add_class::<FeynmanKacKernel>()
}

/// Numerical scheme used to derive a symbolic SDE step.
#[pyclass(eq, from_py_object, frozen, module = "symrs.sde")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum SdeScheme {
    EulerMaruyama,
    Milstein,
    StratonovichHeun,
    WeakTaylor2,
}

/// Simultaneous symbolic next-state expressions for a diffusion.
#[pyclass(frozen, module = "symrs.sde")]
struct SymbolicStep(codegen::SymbolicStep);

#[pymethods]
impl SymbolicStep {
    fn _repr_latex_(&self) -> String {
        let next = bmatrix(
            self.0
                .expressions()
                .iter()
                .map(|expression| [latex(expression)]),
        );
        inline_math(&format!(r"\text{{Next state}}\quad {next}"))
    }

    /// The time step and Brownian increment symbols must be distinct and fresh for the model.
    #[new]
    fn new(
        py: Python<'_>,
        system: &SdeSystem,
        scheme: SdeScheme,
        dt: Variable,
        increments: Vec<Variable>,
    ) -> PyResult<Self> {
        py.detach(|| {
            codegen::SymbolicStep::new(&system.0, scheme.into(), dt.0, variables(increments))
                .map(Self)
                .map_err(symrs_error)
        })
    }

    /// Next-state expressions evaluated simultaneously in state order.
    #[getter]
    fn expressions(&self) -> Vec<PyExpr> {
        expressions(self.0.expressions().iter().cloned())
    }
}

/// Scalar payoff bound to terminal state, terminal time, and model parameters.
#[pyclass(frozen, module = "symrs.sde")]
struct TerminalPayoff(codegen::TerminalPayoff);

#[pymethods]
impl TerminalPayoff {
    fn _repr_latex_(&self) -> String {
        let body = match &self.0 {
            codegen::TerminalPayoff::Expression(expression) => latex(expression),
            codegen::TerminalPayoff::PositivePart(expression) => {
                format!(r"\max\left(0, {}\right)", latex(expression))
            }
            codegen::TerminalPayoff::IndicatorPositive(expression) => {
                format!(r"\mathbf{{1}}\!\left[{} > 0\right]", latex(expression))
            }
        };
        inline_math(&body)
    }

    /// Use the scalar expression itself, including negative values.
    #[staticmethod]
    fn expression(expression: Scalar) -> Self {
        Self(codegen::TerminalPayoff::Expression(expression.0))
    }

    /// Use the maximum of the expression and zero.
    #[staticmethod]
    fn positive_part(expression: Scalar) -> Self {
        Self(codegen::TerminalPayoff::PositivePart(expression.0))
    }

    /// Pay one exactly where the expression is strictly positive, and zero otherwise.
    #[staticmethod]
    fn indicator_positive(expression: Scalar) -> Self {
        Self(codegen::TerminalPayoff::IndicatorPositive(expression.0))
    }
}

/// Multiplier of the discounted terminal payoff, for example a terminal Greek weight.
#[pyclass(frozen, module = "symrs.sde")]
struct TerminalWeight(codegen::TerminalWeight);

#[pymethods]
impl TerminalWeight {
    fn _repr_latex_(&self) -> String {
        inline_math(&latex(self.0.expression()))
    }

    /// Bind symbols for the ordered initial state, elapsed duration, and total Brownian increments.
    /// The expression can also use terminal state, terminal time, and model parameters.
    #[new]
    fn new(
        expression: Scalar,
        initial: Vec<Variable>,
        elapsed: Variable,
        brownian: Vec<Variable>,
    ) -> Self {
        Self(codegen::TerminalWeight::new(
            expression.0,
            variables(initial),
            elapsed.0,
            variables(brownian),
        ))
    }
}

/// Compiled diffusion step, discount rate, terminal payoff, and optional weight.
#[pyclass(frozen, module = "symrs.sde")]
struct FeynmanKacKernel(codegen::FeynmanKacKernel);

#[pymethods]
impl FeynmanKacKernel {
    fn _repr_html_(&self) -> String {
        let (states, drivers, parameters) = self.0.dimensions();
        html::card(
            "Feynman–Kac kernel",
            "Compiled discounted payoff simulation",
            &[
                ("States", states.to_string()),
                ("Brownian drivers", drivers.to_string()),
                ("Runtime parameters", parameters.to_string()),
                (
                    "Terminal weight",
                    if self.0.has_terminal_weight() {
                        "Yes"
                    } else {
                        "No"
                    }
                    .to_owned(),
                ),
            ],
        )
    }

    /// Compile the model and set the positional order of the runtime parameters.
    #[new]
    #[pyo3(signature = (step, parameters, discount_rate, payoff, *, weight=None))]
    fn new(
        py: Python<'_>,
        step: &SymbolicStep,
        parameters: Vec<Variable>,
        discount_rate: Scalar,
        payoff: &TerminalPayoff,
        weight: Option<&TerminalWeight>,
    ) -> PyResult<Self> {
        py.detach(|| {
            codegen::FeynmanKacKernel::new(
                &step.0,
                &variables(parameters),
                &discount_rate.0,
                payoff.0.clone(),
                weight.map(|weight| weight.0.clone()),
            )
            .map(Self)
            .map_err(symrs_error)
        })
    }

    /// Return the simulated discounted payoff mean and optional weighted mean.
    /// The time pair is (start, end); parameters follow the order used to compile the kernel.
    #[allow(clippy::too_many_arguments)] // The Python API names each simulation input.
    fn run(
        &self,
        py: Python<'_>,
        initial: Vec<f64>,
        parameters: Vec<f64>,
        time: (f64, f64),
        steps: usize,
        paths: usize,
        seed: u64,
    ) -> PyResult<(f64, Option<f64>)> {
        let (start, end) = time;
        py.detach(|| {
            self.0
                .run(&initial, &parameters, start..end, steps, paths, seed)
                .map_err(symrs_error)
        })
    }

    /// Emit standalone Rust source defining symrs_feynman_kac.
    fn emit_rust(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| self.0.emit_rust().map_err(symrs_error))
    }

    /// Emit a C99 translation unit defining symrs_feynman_kac.
    fn emit_c99(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| self.0.emit_c99().map_err(symrs_error))
    }
}

impl From<SdeScheme> for codegen::SdeScheme {
    fn from(scheme: SdeScheme) -> Self {
        match scheme {
            SdeScheme::EulerMaruyama => Self::EulerMaruyama,
            SdeScheme::Milstein => Self::Milstein,
            SdeScheme::StratonovichHeun => Self::StratonovichHeun,
            SdeScheme::WeakTaylor2 => Self::WeakTaylor2,
        }
    }
}
