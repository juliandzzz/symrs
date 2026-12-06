//! Exact polynomial approximation and certified numerical Remez exchange.
use super::asymptotics::rationals;
use crate::coerce::{Scalar, Variable, expr_rational, fraction};
use crate::core::{PyExpr, latex::inline_math};
use crate::display::html;
use crate::support::{default_precision, symrs_error};
use pyo3::prelude::*;
use std::collections::BTreeMap;
use symrs::CompiledEvaluator;
use symrs::DomainCondition;
use symrs::math::approximation::{
    chebyshev::{self, ChebyshevSeries},
    interpolation::BarycentricInterpolator,
    pade::{self, PadeApproximant},
    remez::{self, RemezAlternation, RemezApproximation, RemezLimits},
    splines::{self, Spline},
};
use symrs_algebra::{RationalFunction, UniPolynomial};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyChebyshevSeries>()?;
    module.add_class::<PyPadeApproximant>()?;
    module.add_class::<PyBSpline>()?;
    module.add_class::<PyBarycentricInterpolator>()?;
    module.add_class::<PyRemezApproximation>()?;
    module.add_function(wrap_pyfunction!(chebyshev_interpolant, module)?)?;
    module.add_function(wrap_pyfunction!(pade_approximant, module)?)?;
    module.add_function(wrap_pyfunction!(bspline_basis, module)?)?;
    module.add_function(wrap_pyfunction!(remez_minimax, module)?)?;
    Ok(())
}

#[pyclass(frozen, name = "ChebyshevSeries", module = "symrs.calculus")]
struct PyChebyshevSeries(ChebyshevSeries);

#[pymethods]
impl PyChebyshevSeries {
    #[new]
    fn new(py: Python<'_>, monomial_coefficients: Vec<Scalar>) -> PyResult<Self> {
        let polynomial = UniPolynomial::from_coefficients(rationals(monomial_coefficients)?);
        Ok(Self(
            py.detach(|| ChebyshevSeries::from_polynomial(&polynomial)),
        ))
    }
    #[getter]
    fn coefficients(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        self.0
            .coefficients()
            .iter()
            .map(|c| fraction(py, c))
            .collect()
    }
    fn monomial_coefficients(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        py.detach(|| self.0.to_polynomial())
            .coefficients()
            .iter()
            .map(|c| fraction(py, c))
            .collect()
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\sum_j c_j T_j(x)\quad ({}\text{{ stored coefficients}})",
            self.0.coefficients().len()
        ))
    }
}

#[pyfunction]
fn chebyshev_interpolant(
    py: Python<'_>,
    expression: Scalar,
    variable: Variable,
    nodes: usize,
) -> PyResult<Vec<f64>> {
    py.detach(|| {
        let evaluator = CompiledEvaluator::compile(&expression.0).map_err(symrs_error)?;
        let precision = default_precision();
        let mut evaluation_error = None;
        let result = chebyshev::chebyshev_interpolant(nodes, precision, |x| {
            evaluator
                .evaluate_real(
                    &BTreeMap::from([(variable.0.clone(), x.clone())]),
                    precision,
                )
                .map_err(|error| {
                    evaluation_error = Some(error);
                    symrs::HighPrecisionError::NonFiniteInput
                })
        });
        if let Some(error) = evaluation_error {
            return Err(symrs_error(error));
        }
        result
            .map_err(symrs_error)?
            .iter()
            .map(|v| {
                v.to_f64().ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(
                        "coefficient is not representable as a finite f64",
                    )
                })
            })
            .collect()
    })
}

#[pyclass(frozen, name = "PadeApproximant", module = "symrs.calculus")]
struct PyPadeApproximant {
    approximation: PadeApproximant,
    source_conditions: Vec<DomainCondition>,
}

#[pymethods]
impl PyPadeApproximant {
    #[getter]
    fn numerator(&self) -> PyResult<Vec<PyExpr>> {
        self.coefficient_exprs(self.approximation.numerator())
    }
    #[getter]
    fn denominator(&self) -> PyResult<Vec<PyExpr>> {
        self.coefficient_exprs(self.approximation.denominator())
    }
    fn to_expr(&self, variable: Variable) -> PyResult<PyExpr> {
        self.approximation
            .to_expr(&variable.0)
            .map(|expr| {
                PyExpr::from_expr(expr.with_conditions(self.source_conditions.iter().cloned()))
            })
            .map_err(symrs_error)
    }
    fn _repr_latex_(&self) -> String {
        inline_math(r"\frac{P(x)}{Q(x)},\quad Q(0)=1")
    }
}

#[pyfunction]
fn pade_approximant(
    py: Python<'_>,
    coefficients: Vec<Scalar>,
    numerator_degree: usize,
    denominator_degree: usize,
) -> PyResult<PyPadeApproximant> {
    py.detach(|| exact_pade(coefficients, numerator_degree, denominator_degree))
}

fn exact_pade(coefficients: Vec<Scalar>, m: usize, n: usize) -> PyResult<PyPadeApproximant> {
    let mut source_conditions = Vec::new();
    let coefficients = coefficients
        .into_iter()
        .take(m.saturating_add(n).saturating_add(1))
        .map(|Scalar(expr)| {
            source_conditions.extend(expr.domain_conditions().iter().cloned());
            RationalFunction::from_expr_algebraic(&expr).map_err(symrs_error)
        })
        .collect::<PyResult<Vec<_>>>()?;
    let approximation =
        pade::pade_from_coefficients(&coefficients, m, n, pade::PadeMethod::LinearSystem)
            .map_err(symrs_error)?;
    Ok(PyPadeApproximant {
        approximation,
        source_conditions,
    })
}

#[pyclass(frozen, name = "BSpline", module = "symrs.calculus")]
struct PyBSpline(Spline);

#[pymethods]
impl PyBSpline {
    fn evaluate(&self, py: Python<'_>, x: Scalar) -> PyResult<Option<Py<PyAny>>> {
        let result = self.0.evaluate(&expr_rational(&x.0)?);
        result.as_ref().map(|v| fraction(py, v)).transpose()
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "B-spline basis",
            "Exact piecewise polynomial",
            &[("Pieces", self.0.pieces().len().to_string())],
        )
    }
}

#[pyfunction]
fn bspline_basis(
    py: Python<'_>,
    knots: Vec<Scalar>,
    degree: usize,
    index: usize,
) -> PyResult<PyBSpline> {
    let knots = rationals(knots)?;
    py.detach(|| splines::bspline_basis(&knots, degree, index))
        .map(PyBSpline)
        .map_err(symrs_error)
}

#[pyclass(frozen, name = "BarycentricInterpolator", module = "symrs.calculus")]
struct PyBarycentricInterpolator(BarycentricInterpolator);

#[pymethods]
impl PyBarycentricInterpolator {
    #[new]
    fn new(py: Python<'_>, points: Vec<(Scalar, Scalar)>) -> PyResult<Self> {
        let points = points
            .into_iter()
            .map(|(x, y)| Ok((expr_rational(&x.0)?, expr_rational(&y.0)?)))
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| BarycentricInterpolator::new(&points))
            .map(Self)
            .map_err(symrs_error)
    }
    fn evaluate(&self, py: Python<'_>, x: Scalar) -> PyResult<Py<PyAny>> {
        let x = expr_rational(&x.0)?;
        fraction(py, &py.detach(|| self.0.evaluate(&x)))
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Barycentric interpolator",
            "Exact rational arithmetic",
            &[("Nodes", self.0.nodes_and_weights().len().to_string())],
        )
    }
}

#[pyclass(frozen, name = "RemezApproximation", module = "symrs.calculus")]
struct PyRemezApproximation(RemezApproximation);

#[pymethods]
impl PyRemezApproximation {
    fn evaluate(&self, x: f64) -> Option<f64> {
        self.0.evaluate(x)
    }
    #[getter]
    fn max_abs_error(&self) -> f64 {
        self.0.certificate().max_abs_error
    }
    #[getter]
    fn alternation(&self) -> Option<Vec<(f64, f64)>> {
        match &self.0.certificate().alternation {
            RemezAlternation::Equioscillation(extrema) => Some(extrema.clone()),
            RemezAlternation::RoundoffLimited => None,
        }
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Remez approximation",
            "Numerically measured grid certificate",
            &[
                ("Grid points", self.0.certificate().grid_points.to_string()),
                (
                    "Maximum sampled error",
                    self.0.certificate().max_abs_error.to_string(),
                ),
            ],
        )
    }
}

#[pyfunction]
#[pyo3(signature = (target, interval, numerator_degree, *, denominator_degree=0))]
fn remez_minimax(
    target: &Bound<'_, PyAny>,
    interval: (f64, f64),
    numerator_degree: usize,
    denominator_degree: usize,
) -> PyResult<PyRemezApproximation> {
    let mut error = None;
    let sample = |x| match target.call1((x,)).and_then(|v| v.extract::<f64>()) {
        Ok(y) => y,
        Err(e) => {
            error = Some(e);
            f64::NAN
        }
    };
    let limits = RemezLimits::default();
    let result = if denominator_degree == 0 {
        remez::remez_polynomial(sample, interval, numerator_degree, limits)
    } else {
        remez::remez_rational(
            sample,
            interval,
            numerator_degree,
            denominator_degree,
            limits,
        )
    };
    if let Some(error) = error {
        return Err(error);
    }
    result.map(PyRemezApproximation).map_err(symrs_error)
}

impl PyPadeApproximant {
    fn coefficient_exprs(&self, values: &[RationalFunction]) -> PyResult<Vec<PyExpr>> {
        values
            .iter()
            .map(|value| {
                value
                    .to_expr()
                    .map(|expr| {
                        PyExpr::from_expr(
                            expr.with_conditions(self.source_conditions.iter().cloned()),
                        )
                    })
                    .map_err(symrs_error)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs::{Expr, Symbol};

    #[test]
    fn pade_binding_accepts_a_symbolic_coefficient_field() {
        let a = Expr::symbol("a");
        let a_squared_half = Expr::rational(1, 2).unwrap() * Expr::pow(a.clone(), 2).unwrap();
        let coefficients = vec![
            Scalar(Expr::integer(1)),
            Scalar(a.clone()),
            Scalar(a_squared_half),
        ];
        let result = exact_pade(coefficients, 1, 1).unwrap();
        let x = Expr::symbol("x");
        let linear = Expr::rational(1, 2).unwrap() * a * x;
        let expected =
            (Expr::integer(1) + &linear) * Expr::pow(Expr::integer(1) - linear, -1).unwrap();
        assert_eq!(
            result
                .approximation
                .to_expr(&Symbol::new("x"))
                .unwrap()
                .without_conditions(),
            expected.without_conditions()
        );
    }
}
