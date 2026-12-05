//! Exact first-, second-, and system-level linear differential equations.

mod kovacic;
mod lie;

use num_rational::BigRational;
use pyo3::exceptions::{
    PyNotImplementedError, PyOverflowError, PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyDict, PyModule};
use symrs::{
    FirstOrderOde, FirstOrderPde, LinearOdeSystemError, LinearOdeSystemSolution, OdeError,
    OdeSolution, OdeSolveOutcome, PdeError, PdeSolution, PdeSolveOutcome, SecondOrderForcing,
    SecondOrderOde, SecondOrderOdeError, SecondOrderOdeKind, SecondOrderOdeSolution, Symbol,
    solve_exponential_transport_pde, solve_first_order_ode as solve_first_order,
    solve_first_order_ode_with_initial_condition, solve_linear_ode_system as solve_linear_system,
    solve_second_order_ode as solve_second_order,
    solve_second_order_ode_ivp as solve_second_order_ivp, verify_first_order_ode_solution,
    verify_first_order_pde_solution,
};

use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex, symbol_latex};
use crate::support::symrs_error;

use super::{format_condition, zero_value};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyOdeSolution>()?;
    module.add_class::<PyPdeSolution>()?;
    module.add_class::<PySecondOrderOdeSolution>()?;
    module.add_class::<PyLinearOdeSystemSolution>()?;
    module.add_function(wrap_pyfunction!(solve_first_order_ode, module)?)?;
    module.add_function(wrap_pyfunction!(solve_transport_pde, module)?)?;
    module.add_function(wrap_pyfunction!(solve_second_order_ode, module)?)?;
    module.add_function(wrap_pyfunction!(solve_second_order_ode_ivp, module)?)?;
    module.add_function(wrap_pyfunction!(solve_linear_ode_system, module)?)?;
    module.add("dsolve", module.getattr("solve_first_order_ode")?)?;
    module.add("pdsolve", module.getattr("solve_transport_pde")?)?;
    kovacic::register(module)?;
    lie::register(module)
}

/// Solve deriv_coeff*y'(x) + remainder(x, y) = 0 for an explicit expression.
/// An Eq remainder instead denotes deriv_coeff*y'(x) + lhs = rhs.
///
/// Supported equations are y' + b*y + c = 0 for rational b, c and x*y' + b*y = 0
/// for integral b. The optional initial condition is an exact rational pair (x0, y0).
/// Unsupported equations raise NotImplementedError; work limits raise OverflowError.
#[pyfunction]
#[pyo3(signature = (x, y, deriv_coeff, remainder, constant = "C1", ic = None))]
fn solve_first_order_ode(
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    deriv_coeff: &Bound<'_, PyAny>,
    remainder: &Bound<'_, PyAny>,
    constant: &str,
    ic: Option<(Bound<'_, PyAny>, Bound<'_, PyAny>)>,
) -> PyResult<PyOdeSolution> {
    if constant.is_empty() {
        return Err(PyValueError::new_err(
            "integration constant must have a nonempty name",
        ));
    }
    let equation = FirstOrderOde::new(
        PyExpr::coerce_symbol(x)?,
        PyExpr::coerce_symbol(y)?,
        PyExpr::coerce_expr(deriv_coeff)?,
        super::coerce_equation(remainder)?,
    );
    let constant = Symbol::new(constant);
    let initial_condition = ic
        .map(|(point, value)| -> PyResult<_> {
            Ok((PyExpr::coerce_expr(&point)?, PyExpr::coerce_expr(&value)?))
        })
        .transpose()?;
    let outcome = x
        .py()
        .detach(|| match initial_condition {
            Some((point, value)) => {
                solve_first_order_ode_with_initial_condition(&equation, &constant, &point, &value)
            }
            None => solve_first_order(&equation, &constant),
        })
        .map_err(ode_error)?;
    match outcome {
        OdeSolveOutcome::Solved(solution) => Ok(PyOdeSolution { equation, solution }),
        OdeSolveOutcome::Unsupported(reason) => Err(PyNotImplementedError::new_err(format!(
            "unsupported first-order ODE: {reason:?}"
        ))),
        OdeSolveOutcome::ResourceLimit(limit) => Err(PyOverflowError::new_err(format!(
            "first-order ODE resource limit: {limit:?}"
        ))),
    }
}

/// Solve spatial_coeff*u_x + temporal_coeff*u_t + remainder(x,t,u) = 0.
///
/// Supports u_t + v*u_x + lambda*u = 0 and the profile
/// u(x,0) = initial_amplitude * exp(spatial_rate*x), all with exact rational
/// parameters. Unsupported equations raise NotImplementedError; work limits
/// raise OverflowError.
#[pyfunction]
#[allow(clippy::too_many_arguments)] // The Python API names each equation and profile parameter.
fn solve_transport_pde(
    x: &Bound<'_, PyAny>,
    t: &Bound<'_, PyAny>,
    u: &Bound<'_, PyAny>,
    spatial_coeff: &Bound<'_, PyAny>,
    temporal_coeff: &Bound<'_, PyAny>,
    remainder: &Bound<'_, PyAny>,
    initial_amplitude: &Bound<'_, PyAny>,
    spatial_rate: &Bound<'_, PyAny>,
) -> PyResult<PyPdeSolution> {
    let equation = FirstOrderPde::new(
        PyExpr::coerce_symbol(x)?,
        PyExpr::coerce_symbol(t)?,
        PyExpr::coerce_symbol(u)?,
        PyExpr::coerce_expr(spatial_coeff)?,
        PyExpr::coerce_expr(temporal_coeff)?,
        PyExpr::coerce_expr(remainder)?,
    );
    let amplitude = PyExpr::coerce_expr(initial_amplitude)?;
    let rate = PyExpr::coerce_expr(spatial_rate)?;
    let outcome = x
        .py()
        .detach(|| solve_exponential_transport_pde(&equation, &amplitude, &rate))
        .map_err(pde_error)?;
    match outcome {
        PdeSolveOutcome::Solved(solution) => Ok(PyPdeSolution { equation, solution }),
        PdeSolveOutcome::Unsupported(reason) => Err(PyNotImplementedError::new_err(format!(
            "unsupported transport PDE: {reason:?}"
        ))),
        PdeSolveOutcome::ResourceLimit(limit) => Err(PyOverflowError::new_err(format!(
            "transport PDE resource limit: {limit:?}"
        ))),
    }
}

/// An explicit ODE solution and its exact residual and domain information.
#[pyclass(frozen, name = "OdeSolution", module = "symrs")]
struct PyOdeSolution {
    equation: FirstOrderOde,
    solution: OdeSolution,
}

#[pymethods]
impl PyOdeSolution {
    fn _repr_latex_(&self) -> String {
        let y = symbol_latex(self.equation.dependent_variable().name());
        let x = symbol_latex(self.equation.independent_variable().name());
        let solution = latex(self.solution.expression());
        inline_math(&format!(r"{y}\left({x}\right) = {solution}"))
    }

    #[getter]
    fn expr(&self) -> PyExpr {
        PyExpr::from_expr(self.solution.expression().clone())
    }

    #[getter]
    fn residual(&self) -> PyExpr {
        PyExpr::from_expr(self.solution.verification_residual().clone())
    }

    #[getter]
    fn singular_points(&self) -> Vec<PyExpr> {
        self.solution
            .singular_points()
            .iter()
            .cloned()
            .map(PyExpr::from_expr)
            .collect()
    }

    #[getter]
    fn initial_condition(&self) -> Option<(PyExpr, PyExpr)> {
        self.solution.initial_condition().map(|ic| {
            (
                PyExpr::from_expr(ic.point().clone()),
                PyExpr::from_expr(ic.value().clone()),
            )
        })
    }

    /// Human-readable restrictions on the solution's domain.
    #[getter]
    fn domain_conditions(&self) -> Vec<String> {
        self.solution
            .domain_conditions()
            .iter()
            .map(format_condition)
            .collect()
    }

    /// Recompute the ODE residual and check that its value is zero on the solution's domain.
    fn verify(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| verify_first_order_ode_solution(&self.equation, self.solution.expression()))
            .map(|residual| zero_value(&residual))
            .map_err(ode_error)
    }
}

/// An explicit transport PDE solution with its certified time-zero profile.
#[pyclass(frozen, name = "PdeSolution", module = "symrs")]
struct PyPdeSolution {
    equation: FirstOrderPde,
    solution: PdeSolution,
}

#[pymethods]
impl PyPdeSolution {
    fn _repr_latex_(&self) -> String {
        let u = symbol_latex(self.equation.dependent_variable().name());
        let x = symbol_latex(self.equation.spatial_variable().name());
        let t = symbol_latex(self.equation.temporal_variable().name());
        let solution = latex(self.solution.expression());
        inline_math(&format!(r"{u}\left({x}, {t}\right) = {solution}"))
    }

    #[getter]
    fn expr(&self) -> PyExpr {
        PyExpr::from_expr(self.solution.expression().clone())
    }

    #[getter]
    fn residual(&self) -> PyExpr {
        PyExpr::from_expr(self.solution.verification_residual().clone())
    }

    #[getter]
    fn initial_condition(&self) -> (PyExpr, PyExpr) {
        let ic = self.solution.initial_condition();
        (
            PyExpr::from_expr(ic.time().clone()),
            PyExpr::from_expr(ic.profile().clone()),
        )
    }

    /// Human-readable restrictions on the solution's domain.
    #[getter]
    fn domain_conditions(&self) -> Vec<String> {
        self.solution
            .domain_conditions()
            .iter()
            .map(format_condition)
            .collect()
    }

    /// Recompute the PDE residual and check that its value is zero.
    fn verify(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| verify_first_order_pde_solution(&self.equation, self.solution.expression()))
            .map(|residual| zero_value(&residual))
            .map_err(pde_error)
    }
}

/// An exact, certified solution of a scalar second-order linear ODE.
#[pyclass(frozen, name = "SecondOrderOdeSolution", module = "symrs")]
pub(crate) struct PySecondOrderOdeSolution {
    inner: SecondOrderOdeSolution,
}

#[pymethods]
impl PySecondOrderOdeSolution {
    fn _repr_latex_(&self) -> String {
        inline_math(&latex(self.inner.expression()))
    }

    /// The certified solution expression in the independent variable.
    #[getter]
    fn expr(&self) -> PyExpr {
        PyExpr::from_expr(self.inner.expression().clone())
    }

    /// The exact residual of the equation substituted into the solution.
    #[getter]
    fn residual(&self) -> PyExpr {
        PyExpr::from_expr(self.inner.verification_residual().clone())
    }

    /// All exact residuals: the equation residual followed by IVP initial-jet residuals.
    #[getter]
    fn residuals(&self) -> Vec<PyExpr> {
        let mut residuals = vec![self.inner.verification_residual().clone()];
        if let Some(initial) = self.inner.initial_residuals() {
            residuals.extend(initial.iter().cloned());
        }
        residuals.into_iter().map(PyExpr::from_expr).collect()
    }

    /// Exact initial-jet residuals for an IVP, or None for a general solution.
    #[getter]
    fn initial_residuals(&self) -> Option<Vec<PyExpr>> {
        self.inner
            .initial_residuals()
            .map(|residuals| residuals.iter().cloned().map(PyExpr::from_expr).collect())
    }

    /// Human-readable restrictions on the solution's domain.
    #[getter]
    fn domain_conditions(&self) -> Vec<String> {
        self.inner
            .expression()
            .domain_conditions()
            .iter()
            .map(format_condition)
            .collect()
    }

    /// Recomputes the exact residual and checks that it is zero.
    fn verify(&self) -> bool {
        zero_value(self.inner.verification_residual())
            && self
                .inner
                .initial_residuals()
                .is_none_or(|residuals| residuals.iter().all(zero_value))
    }
}

/// Solves `a y'' + b y' + c y = forcing` with two arbitrary real constants.
#[pyfunction]
#[pyo3(signature = (x, a, b, c, *, kind = "constant", forcing = None, constants = None))]
#[allow(clippy::too_many_arguments)] // The Python API names each equation parameter.
pub(crate) fn solve_second_order_ode(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    c: &Bound<'_, PyAny>,
    kind: &str,
    forcing: Option<&Bound<'_, PyAny>>,
    constants: Option<(String, String)>,
) -> PyResult<PySecondOrderOdeSolution> {
    let ode = build_ode(x, a, b, c, kind, forcing)?;
    let (first_name, second_name) = constants.unwrap_or_else(|| ("C1".to_owned(), "C2".to_owned()));
    let first = Symbol::new(first_name);
    let second = Symbol::new(second_name);
    let solution = py
        .detach(|| solve_second_order(&ode, [&first, &second]))
        .map_err(second_order_error)?;
    Ok(PySecondOrderOdeSolution { inner: solution })
}

/// Solves an IVP with exact rational value and derivative at `point`.
#[pyfunction]
#[pyo3(signature = (x, a, b, c, *, point, value, derivative, kind = "constant", forcing = None))]
#[allow(clippy::too_many_arguments)] // The Python API names each equation parameter.
pub(crate) fn solve_second_order_ode_ivp(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    c: &Bound<'_, PyAny>,
    point: &Bound<'_, PyAny>,
    value: &Bound<'_, PyAny>,
    derivative: &Bound<'_, PyAny>,
    kind: &str,
    forcing: Option<&Bound<'_, PyAny>>,
) -> PyResult<PySecondOrderOdeSolution> {
    let ode = build_ode(x, a, b, c, kind, forcing)?;
    let point = PyExpr::coerce_rational(point)?;
    let value = PyExpr::coerce_rational(value)?;
    let derivative = PyExpr::coerce_rational(derivative)?;
    let solution = py
        .detach(|| solve_second_order_ivp(&ode, &point, &value, &derivative))
        .map_err(second_order_error)?;
    Ok(PySecondOrderOdeSolution { inner: solution })
}

fn build_ode(
    x: &Bound<'_, PyAny>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    c: &Bound<'_, PyAny>,
    kind: &str,
    forcing: Option<&Bound<'_, PyAny>>,
) -> PyResult<SecondOrderOde> {
    let independent = PyExpr::coerce_symbol(x)?;
    let forcing = parse_forcing(forcing)?.unwrap_or_default();
    SecondOrderOde::new(
        independent,
        parse_kind(kind)?,
        PyExpr::coerce_rational(a)?,
        PyExpr::coerce_rational(b)?,
        PyExpr::coerce_rational(c)?,
        forcing,
    )
    .map_err(second_order_error)
}

fn parse_kind(kind: &str) -> PyResult<SecondOrderOdeKind> {
    match kind {
        "constant" | "constant_coefficients" | "constant-coefficients" => {
            Ok(SecondOrderOdeKind::ConstantCoefficients)
        }
        "cauchy_euler" | "cauchy-euler" | "euler" => Ok(SecondOrderOdeKind::CauchyEuler),
        _ => Err(PyValueError::new_err(
            "kind must be 'constant' or 'cauchy_euler'",
        )),
    }
}

fn parse_forcing(forcing: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<SecondOrderForcing>>> {
    let Some(forcing) = forcing else {
        return Ok(None);
    };
    let mut terms = Vec::new();
    for term in forcing.try_iter()? {
        let term = term?;
        let mapping = term.cast::<PyDict>().map_err(|_| {
            PyTypeError::new_err("each forcing term must be a dict such as {'polynomial': [1, 2]}")
        })?;
        if mapping.len() != 1 {
            return Err(PyValueError::new_err(
                "each forcing dict must contain exactly one term kind",
            ));
        }
        for (name, value) in mapping.iter() {
            let name: String = name.extract()?;
            terms.push(parse_forcing_term(&name, &value)?);
        }
    }
    Ok(Some(terms))
}

fn parse_forcing_term(name: &str, value: &Bound<'_, PyAny>) -> PyResult<SecondOrderForcing> {
    match name {
        "polynomial" => Ok(SecondOrderForcing::Polynomial(coerce_rationals(value)?)),
        "exponential" => {
            let [rate, amplitude] = pair(value)?;
            Ok(SecondOrderForcing::Exponential {
                rate: PyExpr::coerce_rational(&rate)?,
                amplitude: PyExpr::coerce_rational(&amplitude)?,
            })
        }
        "harmonic" => {
            let items = sequence(value)?;
            let [frequency, cosine, sine] = items.as_slice() else {
                return Err(PyValueError::new_err(
                    "harmonic forcing expects (frequency, cosine, sine)",
                ));
            };
            Ok(SecondOrderForcing::Harmonic {
                frequency: PyExpr::coerce_rational(frequency)?,
                cosine: PyExpr::coerce_rational(cosine)?,
                sine: PyExpr::coerce_rational(sine)?,
            })
        }
        "power" => {
            let [exponent, amplitude] = pair(value)?;
            Ok(SecondOrderForcing::EulerPower {
                exponent: PyExpr::coerce_rational(&exponent)?,
                amplitude: PyExpr::coerce_rational(&amplitude)?,
            })
        }
        _ => Err(PyValueError::new_err(format!(
            "unsupported forcing term {name:?}; use polynomial, exponential, harmonic, or power"
        ))),
    }
}

fn pair<'py>(value: &Bound<'py, PyAny>) -> PyResult<[Bound<'py, PyAny>; 2]> {
    let items = sequence(value)?;
    let [first, second] = items.as_slice() else {
        return Err(PyValueError::new_err(
            "forcing term expects two rational values",
        ));
    };
    Ok([first.clone(), second.clone()])
}

fn sequence<'py>(value: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    value.try_iter()?.collect()
}

fn coerce_rationals(value: &Bound<'_, PyAny>) -> PyResult<Vec<BigRational>> {
    value
        .try_iter()?
        .map(|item| PyExpr::coerce_rational(&item?))
        .collect()
}

fn second_order_error(error: SecondOrderOdeError) -> PyErr {
    match error {
        SecondOrderOdeError::ResourceLimit => PyOverflowError::new_err(error.to_string()),
        SecondOrderOdeError::VerificationFailed => PyRuntimeError::new_err(error.to_string()),
        _ => symrs_error(error),
    }
}

/// An exact, certified solution of `Y' = A Y`, `Y(point) = values`.
#[pyclass(frozen, name = "LinearOdeSystemSolution", module = "symrs")]
pub(crate) struct PyLinearOdeSystemSolution {
    inner: LinearOdeSystemSolution,
}

#[pymethods]
impl PyLinearOdeSystemSolution {
    fn _repr_latex_(&self) -> String {
        let rows = self.inner.expressions().iter().map(|value| [latex(value)]);
        inline_math(&bmatrix(rows))
    }

    /// Solution components in the input matrix row order.
    #[getter]
    fn exprs(&self) -> Vec<PyExpr> {
        self.inner
            .expressions()
            .iter()
            .cloned()
            .map(PyExpr::from_expr)
            .collect()
    }

    /// Certified exact residuals `Y' - A Y`, in matrix row order.
    #[getter]
    fn residuals(&self) -> Vec<PyExpr> {
        self.inner
            .verification_residuals()
            .iter()
            .cloned()
            .map(PyExpr::from_expr)
            .collect()
    }

    /// Recomputes the exact residual checks.
    fn verify(&self) -> bool {
        self.inner.verification_residuals().iter().all(zero_value)
    }
}

/// Solves `Y' = A Y`, `Y(point) = values` for an exact rational constant matrix.
#[pyfunction]
fn solve_linear_ode_system(
    py: Python<'_>,
    matrix: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    point: &Bound<'_, PyAny>,
    values: &Bound<'_, PyAny>,
) -> PyResult<PyLinearOdeSystemSolution> {
    let matrix = read_matrix(matrix)?;
    let independent = PyExpr::coerce_symbol(x)?;
    let point = PyExpr::coerce_rational(point)?;
    let values = coerce_rationals(values)?;
    let solution = py
        .detach(|| solve_linear_system(&matrix, &independent, &point, &values))
        .map_err(system_error)?;
    Ok(PyLinearOdeSystemSolution { inner: solution })
}

fn read_matrix(matrix: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<BigRational>>> {
    let mut rows = Vec::new();
    for row in matrix.try_iter()? {
        rows.push(coerce_rationals(&row?)?);
    }
    Ok(rows)
}

fn system_error(error: LinearOdeSystemError) -> PyErr {
    match error {
        LinearOdeSystemError::UnsupportedCoupledBlock { .. } => {
            PyNotImplementedError::new_err(error.to_string())
        }
        LinearOdeSystemError::DimensionLimit { .. }
        | LinearOdeSystemError::SpectralResourceLimit { .. } => {
            PyOverflowError::new_err(error.to_string())
        }
        LinearOdeSystemError::VerificationFailed => PyRuntimeError::new_err(error.to_string()),
        LinearOdeSystemError::InvalidDimensions | LinearOdeSystemError::InvalidRational => {
            PyValueError::new_err(error.to_string())
        }
        _ => symrs_error(error),
    }
}

fn ode_error(error: OdeError) -> PyErr {
    match error {
        OdeError::VerificationFailed => PyRuntimeError::new_err(error.to_string()),
        OdeError::VerificationResourceLimit => PyOverflowError::new_err(error.to_string()),
        _ => symrs_error(error),
    }
}

fn pde_error(error: PdeError) -> PyErr {
    match error {
        PdeError::VerificationFailed | PdeError::InitialConditionVerificationFailed => {
            PyRuntimeError::new_err(error.to_string())
        }
        PdeError::VerificationResourceLimit => PyOverflowError::new_err(error.to_string()),
        _ => symrs_error(error),
    }
}
