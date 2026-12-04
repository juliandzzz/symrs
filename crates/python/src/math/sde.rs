//! Itô and Stratonovich calculus, sensitivity weights, and diffusion simulation.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs::Expr;
use symrs_sde as sde;
use symrs_sde::codegen;

use super::stats::PiecewiseValue;
use crate::coerce::{
    Rows, Scalar, Variable, expressions, guarded_matrix_rows, matrix, matrix_rows, scalars,
    variables,
};
use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex, matrix_latex, symbol_latex};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<SdeSystem>()?;
    module.add_class::<SdePde>()?;
    module.add_class::<MomentSystem>()?;
    module.add_class::<MalliavinVariation>()?;
    module.add_class::<BelDeltaWeight>()?;
    module.add_class::<SdeScheme>()?;
    module.add_class::<SymbolicStep>()?;
    module.add_class::<TerminalPayoff>()?;
    module.add_class::<TerminalWeight>()?;
    module.add_class::<FeynmanKacKernel>()?;
    module.add_function(wrap_pyfunction!(malliavin_variation, module)?)?;
    module.add_function(wrap_pyfunction!(bel_delta_weight, module)?)?;
    module.add_function(wrap_pyfunction!(gbm_vega_weight, module)?)?;
    Ok(())
}

/// A diffusion with drift vector and one diffusion column per independent Brownian driver.
#[pyclass(frozen, module = "symrs.systems")]
pub(crate) struct SdeSystem(sde::SdeSystem);

impl SdeSystem {
    pub(crate) fn native(&self) -> &sde::SdeSystem {
        &self.0
    }

    pub(crate) fn from_native(system: sde::SdeSystem) -> Self {
        Self(system)
    }
}

#[pymethods]
impl SdeSystem {
    fn _repr_latex_(&self) -> String {
        let system = self.native();
        let time = format!(r"\mathrm{{d}}{}", symbol_latex(system.time().name()));
        let diffusion = system.diffusion();
        let noise_notation = match system.convention() {
            sde::SdeConvention::Ito => "",
            sde::SdeConvention::Stratonovich => r"\circ ",
        };
        let equations = system
            .states()
            .iter()
            .zip(system.drift())
            .enumerate()
            .map(|(row, (state, drift))| {
                let terms = std::iter::once((drift, time.clone()))
                    .chain((0..diffusion.columns()).filter_map(|column| {
                        diffusion.get(row, column).map(|coefficient| {
                            (
                                coefficient,
                                format!(r"{noise_notation}\mathrm{{d}}W_{{{}}}", column + 1),
                            )
                        })
                    }))
                    .filter(|(coefficient, _)| !coefficient.is_zero())
                    .map(|(coefficient, differential)| {
                        if coefficient
                            .as_rational()
                            .is_some_and(num_traits::One::is_one)
                        {
                            differential
                        } else {
                            format!(r"\left({}\right)\,{differential}", latex(coefficient))
                        }
                    })
                    .collect::<Vec<_>>();
                let rhs = if terms.is_empty() {
                    "0".to_owned()
                } else {
                    terms.join(" + ")
                };
                format!(r"\mathrm{{d}}{} &= {rhs}", symbol_latex(state.name()))
            })
            .collect::<Vec<_>>()
            .join(r" \\ ");
        inline_math(&format!(r"\begin{{aligned}} {equations} \end{{aligned}}"))
    }

    fn _repr_html_(&self) -> String {
        let system = self.native();
        let diffusion = system.diffusion();
        let convention = match system.convention() {
            sde::SdeConvention::Ito => "Itô",
            sde::SdeConvention::Stratonovich => "Stratonovich",
        };
        let summary = html::card(
            "SDE system",
            convention,
            &[
                ("Time", system.time().name().to_owned()),
                ("Brownian drivers", diffusion.columns().to_string()),
            ],
        );
        let zero = Expr::integer(0);
        let rows = system
            .states()
            .iter()
            .zip(system.drift())
            .enumerate()
            .map(|(row, (state, drift))| {
                let coefficients = (0..diffusion.columns())
                    .map(|column| diffusion.get(row, column).unwrap_or(&zero).to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                vec![
                    state.name().to_owned(),
                    drift.to_string(),
                    format!("[{coefficients}]"),
                ]
            })
            .collect::<Vec<_>>();
        format!(
            "{summary}{}",
            html::table(&["State", "Drift", "Diffusion"], &rows)
        )
    }

    #[new]
    #[pyo3(signature = (states, time, drift, diffusion, *, convention="ito"))]
    fn new(
        py: Python<'_>,
        states: Vec<Variable>,
        time: Variable,
        drift: Vec<Scalar>,
        diffusion: Vec<Vec<Scalar>>,
        convention: &str,
    ) -> PyResult<Self> {
        let convention = parse_convention(convention)?;
        py.detach(|| {
            sde::SdeSystem::new(
                variables(states),
                time.0,
                convention,
                scalars(drift),
                matrix(diffusion)?,
            )
            .map(Self)
            .map_err(symrs_error)
        })
    }

    #[staticmethod]
    #[pyo3(signature = (state, time, drift, diffusion, *, convention="ito"))]
    fn scalar(
        py: Python<'_>,
        state: Variable,
        time: Variable,
        drift: Scalar,
        diffusion: Scalar,
        convention: &str,
    ) -> PyResult<Self> {
        let convention = parse_convention(convention)?;
        py.detach(|| {
            sde::SdeSystem::scalar(state.0, time.0, convention, drift.0, diffusion.0)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[getter]
    fn drift(&self) -> Vec<PyExpr> {
        expressions(self.0.drift().iter().cloned())
    }

    fn in_convention(&self, py: Python<'_>, convention: &str) -> PyResult<Self> {
        let convention = parse_convention(convention)?;
        py.detach(|| {
            self.0
                .in_convention(convention)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    fn covariance(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| matrix_rows(&self.0.covariance().map_err(symrs_error)?))
    }

    /// Returns (drift, Brownian coefficients) of the observable differential.
    fn ito_lemma(&self, py: Python<'_>, observable: Scalar) -> PyResult<(PyExpr, Vec<PyExpr>)> {
        py.detach(|| {
            let result = self.0.ito_lemma(&observable.0).map_err(symrs_error)?;
            Ok((
                PyExpr::from_expr(result.drift().clone()),
                expressions(result.brownian_coefficients().iter().cloned()),
            ))
        })
    }

    fn infinitesimal_generator(&self, py: Python<'_>, observable: Scalar) -> PyResult<PyExpr> {
        py.detach(|| {
            self.0
                .infinitesimal_generator(&observable.0)
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }

    /// Returns the Kolmogorov backward PDE for terminal data.
    fn backward_equation(&self, py: Python<'_>) -> PyResult<SdePde> {
        py.detach(|| self.0.backward_equation().map(SdePde).map_err(symrs_error))
    }

    fn fokker_planck(&self, py: Python<'_>) -> PyResult<SdePde> {
        py.detach(|| self.0.fokker_planck().map(SdePde).map_err(symrs_error))
    }

    /// Returns the discounted backward PDE, e.g. Black–Scholes for geometric Brownian motion.
    fn feynman_kac(&self, py: Python<'_>, discount_rate: Scalar) -> PyResult<SdePde> {
        py.detach(|| {
            self.0
                .feynman_kac(&discount_rate.0)
                .map(SdePde)
                .map_err(symrs_error)
        })
    }

    fn moment_ode_system(&self, py: Python<'_>, order: u32) -> PyResult<MomentSystem> {
        py.detach(|| {
            self.0
                .moment_odes(order)
                .map(MomentSystem)
                .map_err(symrs_error)
        })
    }
}

/// A symbolic forward or backward PDE for an unknown field.
#[pyclass(frozen, module = "symrs.systems")]
struct SdePde(sde::SdePde);

#[pymethods]
impl SdePde {
    fn _repr_latex_(&self, py: Python<'_>) -> PyResult<String> {
        let (lhs, rhs) = py
            .detach(|| self.0.symbolic_equation("u"))
            .map_err(symrs_error)?;
        Ok(inline_math(&format!("{} = {}", latex(&lhs), latex(&rhs))))
    }

    fn symbolic_equation(&self, py: Python<'_>, field_name: &str) -> PyResult<(PyExpr, PyExpr)> {
        py.detach(|| {
            self.0
                .symbolic_equation(field_name)
                .map(|(lhs, rhs)| (PyExpr::from_expr(lhs), PyExpr::from_expr(rhs)))
                .map_err(symrs_error)
        })
    }
}

/// Closed polynomial moment ODE system.
#[pyclass(frozen, module = "symrs.systems")]
struct MomentSystem(sde::MomentSystem);

#[pymethods]
impl MomentSystem {
    fn _repr_html_(&self) -> String {
        html::card(
            "Moment system",
            "Closed Dynkin equations for raw moments",
            &[
                ("Time", self.0.time().name().to_owned()),
                ("Equations", self.0.equation_count().to_string()),
                (
                    "Process domain conditions",
                    self.0.process_domain().len().to_string(),
                ),
            ],
        )
    }

    fn equation(&self, py: Python<'_>, powers: Vec<u32>) -> PyResult<Option<(PyExpr, PyExpr)>> {
        py.detach(|| {
            self.0
                .equation(&powers)
                .map(|value| {
                    value.map(|(lhs, rhs)| (PyExpr::from_expr(lhs), PyExpr::from_expr(rhs)))
                })
                .map_err(symrs_error)
        })
    }

    fn variance_equation(
        &self,
        py: Python<'_>,
        coordinate: usize,
    ) -> PyResult<Option<(PyExpr, PyExpr)>> {
        py.detach(|| {
            self.0
                .variance_equation(coordinate)
                .map(|value| {
                    value.map(|(lhs, rhs)| (PyExpr::from_expr(lhs), PyExpr::from_expr(rhs)))
                })
                .map_err(symrs_error)
        })
    }
}

/// Itô linearization of a diffusion with respect to its Brownian drivers.
#[pyclass(frozen, module = "symrs.sde")]
struct MalliavinVariation(sde::MalliavinVariation);

#[pymethods]
impl MalliavinVariation {
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\text{{Noise-time jump}}\quad {} \qquad \text{{Drift Jacobian}}\quad {}",
            matrix_latex(self.0.jump()),
            matrix_latex(self.0.drift_jacobian())
        ))
    }

    /// Noise-time initial value, in state-by-driver order.
    #[getter]
    fn jump(&self) -> PyResult<Rows> {
        guarded_matrix_rows(self.0.jump())
    }

    /// State Jacobian of the Itô drift.
    #[getter]
    fn drift_jacobian(&self) -> PyResult<Rows> {
        guarded_matrix_rows(self.0.drift_jacobian())
    }

    /// State Jacobian of each diffusion column, in Brownian-driver order.
    #[getter]
    fn diffusion_jacobians(&self) -> PyResult<Vec<Rows>> {
        self.0
            .diffusion_jacobians()
            .iter()
            .map(guarded_matrix_rows)
            .collect()
    }

    /// Solve the scalar affine Malliavin derivative as ordered branches in elapsed time.
    ///
    /// The elapsed time and Brownian increment are measured from the noise time.
    /// Return None if the system has no recognized scalar affine solution.
    fn scalar_affine_derivative(
        &self,
        py: Python<'_>,
        elapsed: Scalar,
        brownian_increment: Scalar,
        state_at_noise_time: Scalar,
        noise_time: Scalar,
    ) -> PyResult<Option<PiecewiseValue>> {
        py.detach(|| {
            self.0
                .scalar_affine_derivative(
                    &elapsed.0,
                    &brownian_increment.0,
                    &state_at_noise_time.0,
                    &noise_time.0,
                )
                .map(|solution| solution.map(PiecewiseValue::from))
                .map_err(symrs_error)
        })
    }
}

/// Form the Malliavin variational equation, converting Stratonovich input to Itô first.
#[pyfunction]
fn malliavin_variation(py: Python<'_>, system: &SdeSystem) -> PyResult<MalliavinVariation> {
    py.detach(|| {
        sde::malliavin_variation(&system.0)
            .map(MalliavinVariation)
            .map_err(symrs_error)
    })
}

/// Directional Bismut–Elworthy–Li Delta weight, represented by its Itô integrand.
#[pyclass(frozen, module = "symrs.sde")]
struct BelDeltaWeight(sde::BelDeltaWeight);

#[pymethods]
impl BelDeltaWeight {
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\text{{BEL Itô integrand}}\quad {}",
            matrix_latex(self.0.integrand())
        ))
    }

    /// Brownian-driver-by-one column to integrate against the Brownian drivers.
    #[getter]
    fn integrand(&self) -> PyResult<Rows> {
        guarded_matrix_rows(self.0.integrand())
    }
}

/// Build a BEL Delta integrand from the supplied initial-state flow Jacobian and direction.
///
/// The caller supplies the actual flow Jacobian and ensures the hypotheses for the BEL identity.
#[pyfunction]
fn bel_delta_weight(
    py: Python<'_>,
    system: &SdeSystem,
    initial_state_jacobian: Vec<Vec<Scalar>>,
    direction: Vec<Scalar>,
    horizon: Scalar,
) -> PyResult<BelDeltaWeight> {
    py.detach(|| {
        sde::bel_delta_weight(
            &system.0,
            &matrix(initial_state_jacobian)?,
            &scalars(direction),
            &horizon.0,
        )
        .map(BelDeltaWeight)
        .map_err(symrs_error)
    })
}

/// Return the exact terminal Vega weight for scalar geometric Brownian motion.
///
/// The horizon must be positive, the volatility nonzero, and the payoff must have
/// no explicit volatility dependence.
#[pyfunction]
fn gbm_vega_weight(
    py: Python<'_>,
    volatility: Scalar,
    horizon: Scalar,
    brownian_increment: Scalar,
) -> PyResult<PyExpr> {
    py.detach(|| {
        sde::gbm_vega_weight(&volatility.0, &horizon.0, &brownian_increment.0)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    })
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

pub(crate) fn parse_convention(value: &str) -> PyResult<sde::SdeConvention> {
    match value {
        "ito" => Ok(sde::SdeConvention::Ito),
        "stratonovich" => Ok(sde::SdeConvention::Stratonovich),
        _ => Err(PyValueError::new_err(
            "convention must be ito or stratonovich",
        )),
    }
}
