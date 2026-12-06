//! WKB, saddle expansions, formal resummation, and fast–slow systems.
use crate::coerce::{
    Rows, Scalar, Variable, expr_rational, fraction, scalars, variables, wrap_exprs,
};
use crate::core::{
    PyExpr,
    latex::{inline_math, latex},
};
use crate::display::html;
use crate::support::symrs_error;
use num_rational::BigRational;
use pyo3::{exceptions::PyValueError, prelude::*};
use symrs::math::asymptotics::{
    borel::{self, GevreyTransseries},
    integrals::{self, IntegralExpansion},
    perturbation,
    slow_manifold::{self, FastSlowSystem},
    wkb::{self, WkbBranch, WkbExpansion, WkbLimits},
};
use symrs::{Expr, Symbol};
use symrs_algebra::{GaussianRational, RationalFunction, UniPolynomial};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyWkbExpansion>()?;
    module.add_class::<PyIntegralExpansion>()?;
    module.add_class::<PyGevreyTransseries>()?;
    module.add_function(wrap_pyfunction!(wkb_expansion, module)?)?;
    module.add_function(wrap_pyfunction!(laplace_interior, module)?)?;
    module.add_function(wrap_pyfunction!(stationary_phase, module)?)?;
    module.add_function(wrap_pyfunction!(stirling_coefficients, module)?)?;
    module.add_function(wrap_pyfunction!(dominant_balances, module)?)?;
    module.add_function(wrap_pyfunction!(borel_transform, module)?)?;
    module.add_function(wrap_pyfunction!(borel_pade, module)?)?;
    module.add_function(wrap_pyfunction!(borel_ray_poles, module)?)?;
    module.add_function(wrap_pyfunction!(slow_manifold_expansion, module)?)?;
    Ok(())
}

#[pyclass(frozen, name = "WkbExpansion", module = "symrs.calculus")]
struct PyWkbExpansion(WkbExpansion);

#[pymethods]
impl PyWkbExpansion {
    #[getter]
    fn logarithmic_derivative_coefficients(&self) -> Vec<PyExpr> {
        wrap_exprs(self.0.logarithmic_derivative_coefficients().iter().cloned())
    }
    fn exponent_coefficient(&self, py: Python<'_>, n: usize) -> PyResult<PyExpr> {
        py.detach(|| self.0.exponent_coefficient(n))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
    fn approximation(&self, py: Python<'_>, epsilon: Scalar) -> PyResult<PyExpr> {
        py.detach(|| self.0.approximation(&epsilon.0))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
    fn _repr_latex_(&self) -> String {
        let leading = &self.0.logarithmic_derivative_coefficients()[0];
        inline_math(&format!(r"S_0={}", latex(leading)))
    }
}

#[pyfunction]
#[pyo3(signature = (potential, variable, order, *, branch="plus"))]
fn wkb_expansion(
    py: Python<'_>,
    potential: Scalar,
    variable: Variable,
    order: usize,
    branch: &str,
) -> PyResult<PyWkbExpansion> {
    let branch = match branch {
        "plus" => WkbBranch::Plus,
        "minus" => WkbBranch::Minus,
        _ => return Err(PyValueError::new_err("branch must be plus or minus")),
    };
    py.detach(|| {
        wkb::wkb_expansion(
            &potential.0,
            &variable.0,
            branch,
            order,
            WkbLimits::default(),
        )
    })
    .map(PyWkbExpansion)
    .map_err(symrs_error)
}

#[pyclass(frozen, name = "IntegralExpansion", module = "symrs.calculus")]
struct PyIntegralExpansion(IntegralExpansion);

#[pymethods]
impl PyIntegralExpansion {
    #[getter]
    fn exponential_rate(&self) -> PyExpr {
        PyExpr::from_expr(self.0.exponential_rate.clone())
    }
    #[getter]
    fn prefactor(&self) -> PyExpr {
        PyExpr::from_expr(self.0.prefactor.clone())
    }
    #[getter]
    fn leading_power(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.leading_power)
    }
    #[getter]
    fn step_power(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.step_power)
    }
    #[getter]
    fn coefficients(&self) -> Vec<PyExpr> {
        wrap_exprs(self.0.coefficients.iter().cloned())
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Asymptotic integral expansion",
            "Exponential rate times a power series",
            &[
                ("Exponential rate", self.0.exponential_rate.to_string()),
                ("Leading power", self.0.leading_power.to_string()),
                ("Terms", self.0.coefficients.len().to_string()),
            ],
        )
    }
}

#[pyfunction]
fn laplace_interior(
    py: Python<'_>,
    amplitude: Scalar,
    phase: Scalar,
    variable: Variable,
    point: Scalar,
    order: usize,
) -> PyResult<PyIntegralExpansion> {
    py.detach(|| integrals::laplace_interior(&amplitude.0, &phase.0, &variable.0, &point.0, order))
        .map(PyIntegralExpansion)
        .map_err(symrs_error)
}
#[pyfunction]
fn stationary_phase(
    py: Python<'_>,
    amplitude: Scalar,
    phase: Scalar,
    variable: Variable,
    point: Scalar,
    order: usize,
) -> PyResult<PyIntegralExpansion> {
    py.detach(|| integrals::stationary_phase(&amplitude.0, &phase.0, &variable.0, &point.0, order))
        .map(PyIntegralExpansion)
        .map_err(symrs_error)
}
#[pyfunction]
fn stirling_coefficients(py: Python<'_>, order: usize) -> PyResult<Vec<PyExpr>> {
    let variable = Symbol::new("x");
    let x = Expr::from(&variable);
    let phase = Expr::apply("log", [x.clone()]) - x;
    let one = Expr::integer(1);
    py.detach(|| integrals::laplace_interior(&one, &phase, &variable, &one, order))
        .map(|r| wrap_exprs(r.coefficients))
        .map_err(symrs_error)
}
#[pyfunction]
fn dominant_balances(
    py: Python<'_>,
    residual: Scalar,
    dependent: Variable,
    epsilon: Variable,
) -> PyResult<Vec<Balance>> {
    let balances = py
        .detach(|| perturbation::algebraic_dominant_balances(&residual.0, &dependent.0, &epsilon.0))
        .map_err(symrs_error)?;
    balances
        .into_iter()
        .map(|b| {
            Ok((
                fraction(py, &b.scale_power)?,
                fraction(py, &b.epsilon_power)?,
                PyExpr::from_expr(b.leading),
            ))
        })
        .collect()
}
#[pyfunction]
fn borel_transform(py: Python<'_>, coefficients: Vec<Scalar>) -> PyResult<Vec<Py<PyAny>>> {
    let coefficients = rationals(coefficients)?;
    py.detach(|| borel::borel_transform(&coefficients))
        .map_err(symrs_error)?
        .iter()
        .map(|c| fraction(py, c))
        .collect()
}
#[pyfunction]
fn borel_pade(
    py: Python<'_>,
    coefficients: Vec<Scalar>,
    variable: Variable,
    numerator_degree: usize,
    denominator_degree: usize,
) -> PyResult<PyExpr> {
    let coefficients = rationals(coefficients)?;
    let value = py
        .detach(|| {
            borel::pade(
                &coefficients,
                &variable.0,
                numerator_degree,
                denominator_degree,
            )
        })
        .map_err(symrs_error)?;
    value.to_expr().map(PyExpr::from_expr).map_err(symrs_error)
}

#[pyclass(frozen, name = "GevreyTransseries", module = "symrs.calculus")]
struct PyGevreyTransseries(GevreyTransseries);

#[pymethods]
impl PyGevreyTransseries {
    #[new]
    fn new(
        py: Python<'_>,
        order: usize,
        max_action: Scalar,
        sectors: Vec<(Scalar, Vec<Scalar>)>,
    ) -> PyResult<Self> {
        let max_action = expr_rational(&max_action.0)?;
        let sectors = sectors
            .into_iter()
            .map(|(action, coefficients)| {
                Ok((
                    expr_rational(&action.0)?,
                    UniPolynomial::from_coefficients(rationals(coefficients)?),
                ))
            })
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| GevreyTransseries::new(order, max_action, sectors))
            .map(Self)
            .map_err(symrs_error)
    }
    fn add(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.add(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }
    fn mul(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.mul(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }
    fn sectors(&self, py: Python<'_>) -> PyResult<Vec<Sector>> {
        self.0
            .sectors()
            .iter()
            .map(|(action, series)| {
                Ok((
                    fraction(py, action)?,
                    series
                        .coefficients()
                        .iter()
                        .map(|c| fraction(py, c))
                        .collect::<PyResult<_>>()?,
                ))
            })
            .collect()
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Gevrey transseries",
            "Formal exponential sectors",
            &[
                ("Power order", self.0.truncation().0.to_string()),
                ("Action cutoff", self.0.truncation().1.to_string()),
            ],
        )
    }
}

#[pyfunction]
#[expect(
    clippy::too_many_arguments,
    reason = "Python signature names the fast and slow system coordinates"
)]
fn slow_manifold_expansion(
    py: Python<'_>,
    slow_variables: Vec<Variable>,
    fast_variables: Vec<Variable>,
    slow_field: Vec<Scalar>,
    fast_field: Vec<Scalar>,
    epsilon: Variable,
    leading: Vec<Scalar>,
    order: usize,
) -> PyResult<Rows> {
    let expansion = py
        .detach(|| {
            slow_manifold::slow_manifold_expansion(
                &FastSlowSystem {
                    slow_variables: &variables(slow_variables),
                    fast_variables: &variables(fast_variables),
                    slow_field: &scalars(slow_field),
                    fast_field: &scalars(fast_field),
                    epsilon: &epsilon.0,
                },
                &scalars(leading),
                order,
            )
        })
        .map_err(symrs_error)?;
    let conditions = expansion.domain_conditions();
    Ok(expansion
        .coefficients()
        .iter()
        .map(|row| {
            wrap_exprs(
                row.iter()
                    .map(|v| v.clone().with_conditions(conditions.iter().cloned())),
            )
        })
        .collect())
}

#[pyfunction]
fn borel_ray_poles(
    py: Python<'_>,
    transform: Scalar,
    variable: Variable,
    direction: (Scalar, Scalar),
) -> PyResult<Vec<RayPoleCertificate>> {
    let (real, imaginary) = direction;
    let direction = GaussianRational::new(expr_rational(&real.0)?, expr_rational(&imaginary.0)?)
        .map_err(symrs_error)?;
    let poles = py.detach(|| {
        let transform = RationalFunction::from_expr_algebraic(&transform.0).map_err(symrs_error)?;
        borel::poles_on_ray(&transform, &variable.0, &direction).map_err(symrs_error)
    })?;
    poles
        .into_iter()
        .map(|pole| {
            let interval = pole.parameter.isolating_interval();
            Ok((
                PyExpr::from_expr(pole.parameter.polynomial().to_expr()),
                (
                    fraction(py, interval.lower())?,
                    fraction(py, interval.upper())?,
                ),
                pole.multiplicity,
            ))
        })
        .collect()
}

type RayPoleCertificate = (PyExpr, (Py<PyAny>, Py<PyAny>), u32);
type Balance = (Py<PyAny>, Py<PyAny>, PyExpr);
type Sector = (Py<PyAny>, Vec<Py<PyAny>>);
pub(super) fn rationals(values: Vec<Scalar>) -> PyResult<Vec<BigRational>> {
    values.into_iter().map(|v| expr_rational(&v.0)).collect()
}
