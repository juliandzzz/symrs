//! Exact convex analysis and symbolic optimal-control conditions.
use crate::coerce::{Scalar, Variable, expr_rational, fraction, scalars, variables, wrap_exprs};
use crate::core::PyExpr;
use crate::display::html;
use crate::support::symrs_error;
use num_rational::BigRational;
use pyo3::prelude::*;
use symrs::math::solving::convex::{
    self, ConvexFunction, ConvexLimits, ConvexValue, Subdifferential, dcp,
    pontryagin::{PontryaginConditions, PontryaginLimits, PontryaginProblem},
};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyFenchelConjugate>()?;
    module.add_class::<PySubdifferential>()?;
    module.add_class::<PyPontryaginConditions>()?;
    module.add_function(wrap_pyfunction!(fenchel_conjugate, module)?)?;
    module.add_function(wrap_pyfunction!(subdifferential, module)?)?;
    module.add_function(wrap_pyfunction!(analyze_dcp, module)?)?;
    module.add_function(wrap_pyfunction!(is_convex_polynomial, module)?)?;
    module.add_function(wrap_pyfunction!(pontryagin_conditions, module)?)?;
    Ok(())
}

#[pyclass(frozen, name = "FenchelConjugate", module = "symrs.solvers")]
struct PyFenchelConjugate(ConvexValue);

#[pymethods]
impl PyFenchelConjugate {
    #[getter]
    fn branches(&self) -> Option<Vec<(String, PyExpr)>> {
        match &self.0 {
            ConvexValue::Explicit(branches) => Some(
                branches
                    .iter()
                    .map(|b| (b.guard.to_string(), PyExpr::from_expr(b.value.clone())))
                    .collect(),
            ),
            ConvexValue::Graph { .. } => None,
        }
    }
    #[getter]
    fn graph(&self) -> Option<(String, String, String)> {
        match &self.0 {
            ConvexValue::Explicit(_) => None,
            ConvexValue::Graph {
                value,
                formula,
                otherwise,
            } => Some((
                value.name().to_owned(),
                formula.to_string(),
                format!("{otherwise:?}"),
            )),
        }
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Fenchel conjugate",
            "Extended-real convex function",
            &[(
                "Representation",
                if self.branches().is_some() {
                    "Explicit branches".to_owned()
                } else {
                    "Semialgebraic graph".to_owned()
                },
            )],
        )
    }
}

#[pyclass(frozen, name = "Subdifferential", module = "symrs.solvers")]
struct PySubdifferential(Subdifferential);

#[pymethods]
impl PySubdifferential {
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.0 {
            Subdifferential::Empty => "empty",
            Subdifferential::Singleton(_) => "singleton",
            Subdifferential::Cartesian(_) => "cartesian",
            Subdifferential::Region(_) => "region",
        }
    }
    #[getter]
    fn point(&self) -> Option<Vec<PyExpr>> {
        if let Subdifferential::Singleton(v) = &self.0 {
            Some(wrap_exprs(v.iter().cloned()))
        } else {
            None
        }
    }
    #[getter]
    fn intervals(&self) -> Option<Vec<(Option<PyExpr>, Option<PyExpr>)>> {
        if let Subdifferential::Cartesian(v) = &self.0 {
            Some(
                v.iter()
                    .map(|[a, b]| {
                        (
                            a.clone().map(PyExpr::from_expr),
                            b.clone().map(PyExpr::from_expr),
                        )
                    })
                    .collect(),
            )
        } else {
            None
        }
    }
    #[getter]
    fn region(&self) -> Option<String> {
        if let Subdifferential::Region(value) = &self.0 {
            Some(value.to_string())
        } else {
            None
        }
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Subdifferential",
            "Supporting slopes",
            &[("Kind", self.kind().to_owned())],
        )
    }
}

#[pyfunction]
fn fenchel_conjugate(
    py: Python<'_>,
    expression: Scalar,
    primal: Vec<Variable>,
    dual: Vec<Variable>,
) -> PyResult<PyFenchelConjugate> {
    py.detach(|| {
        convex::fenchel_conjugate(
            ConvexFunction::Expression(&expression.0),
            &variables(primal),
            &variables(dual),
            ConvexLimits::default(),
        )
    })
    .map(PyFenchelConjugate)
    .map_err(symrs_error)
}
#[pyfunction]
fn subdifferential(
    py: Python<'_>,
    expression: Scalar,
    primal: Vec<Variable>,
    point: Vec<Scalar>,
    dual: Vec<Variable>,
) -> PyResult<PySubdifferential> {
    let point = rationals(point)?;
    py.detach(|| {
        convex::subdifferential(
            ConvexFunction::Expression(&expression.0),
            &variables(primal),
            &point,
            &variables(dual),
            ConvexLimits::default(),
        )
    })
    .map(PySubdifferential)
    .map_err(symrs_error)
}
#[pyfunction]
fn analyze_dcp(
    py: Python<'_>,
    expression: Scalar,
    coordinates: Vec<Variable>,
) -> PyResult<(String, String, Vec<String>)> {
    py.detach(|| {
        dcp::analyze_dcp(
            &expression.0,
            &variables(coordinates),
            ConvexLimits::default(),
        )
    })
    .map(|v| {
        (
            format!("{:?}", v.curvature),
            format!("{:?}", v.sign),
            v.monotonicity
                .into_iter()
                .map(|m| format!("{m:?}"))
                .collect(),
        )
    })
    .map_err(symrs_error)
}
#[pyfunction]
fn is_convex_polynomial(
    py: Python<'_>,
    expression: Scalar,
    coordinates: Vec<Variable>,
) -> PyResult<bool> {
    py.detach(|| {
        convex::hessian_is_psd(
            &expression.0,
            &variables(coordinates),
            ConvexLimits::default(),
        )
    })
    .map_err(symrs_error)
}

#[pyclass(frozen, name = "PontryaginConditions", module = "symrs.solvers")]
struct PyPontryaginConditions(PontryaginConditions);

#[pymethods]
impl PyPontryaginConditions {
    #[getter]
    fn hamiltonian(&self) -> PyExpr {
        PyExpr::from_expr(self.0.hamiltonian.clone())
    }
    #[getter]
    fn costate_rhs(&self) -> Vec<PyExpr> {
        wrap_exprs(self.0.costate_rhs.iter().cloned())
    }
    #[getter]
    fn stationarity(&self) -> Vec<PyExpr> {
        wrap_exprs(self.0.stationarity.iter().cloned())
    }
    #[getter]
    fn terminal_costate(&self) -> Vec<Option<PyExpr>> {
        self.0
            .terminal_costate
            .iter()
            .cloned()
            .map(|v| v.map(PyExpr::from_expr))
            .collect()
    }
    #[getter]
    fn terminal_time_residual(&self) -> Option<PyExpr> {
        self.0.terminal_time_residual.clone().map(PyExpr::from_expr)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Pontryagin conditions",
            "Necessary conditions for optimal control",
            &[
                ("Hamiltonian", self.0.hamiltonian.to_string()),
                ("Control coordinates", self.0.stationarity.len().to_string()),
            ],
        )
    }
}

#[pyfunction]
#[pyo3(signature = (state, control, costate, time, dynamics, running_cost, *, terminal_cost=None, free_terminal_state=None, free_terminal_time=false))]
#[expect(
    clippy::too_many_arguments,
    reason = "Python signature names independent optimal-control inputs"
)]
fn pontryagin_conditions(
    py: Python<'_>,
    state: Vec<Variable>,
    control: Vec<Variable>,
    costate: Vec<Variable>,
    time: Variable,
    dynamics: Vec<Scalar>,
    running_cost: Scalar,
    terminal_cost: Option<Scalar>,
    free_terminal_state: Option<Vec<bool>>,
    free_terminal_time: bool,
) -> PyResult<PyPontryaginConditions> {
    let free_terminal_state = free_terminal_state.unwrap_or_else(|| vec![false; state.len()]);
    py.detach(|| {
        PontryaginProblem {
            state: &variables(state),
            control: &variables(control),
            costate: &variables(costate),
            time: &time.0,
            dynamics: &scalars(dynamics),
            running_cost: &running_cost.0,
            terminal_cost: terminal_cost.as_ref().map(|v| &v.0),
            free_terminal_state: &free_terminal_state,
            free_terminal_time,
        }
        .derive(PontryaginLimits::default())
    })
    .map(PyPontryaginConditions)
    .map_err(symrs_error)
}

pub(super) fn rationals(values: Vec<Scalar>) -> PyResult<Vec<BigRational>> {
    values.into_iter().map(|v| expr_rational(&v.0)).collect()
}
pub(super) fn fractions(py: Python<'_>, values: &[BigRational]) -> PyResult<Vec<Py<PyAny>>> {
    values.iter().map(|c| fraction(py, c)).collect()
}
pub(super) fn rational_rows(values: Vec<Vec<Scalar>>) -> PyResult<Vec<Vec<BigRational>>> {
    values.into_iter().map(rationals).collect()
}
pub(super) fn fraction_rows(
    py: Python<'_>,
    values: &[Vec<BigRational>],
) -> PyResult<Vec<Vec<Py<PyAny>>>> {
    values.iter().map(|row| fractions(py, row)).collect()
}
