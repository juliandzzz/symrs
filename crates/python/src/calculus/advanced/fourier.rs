//! Fourier projections and exact distributional calculus.
use crate::coerce::{Scalar, Variable};
use crate::core::{
    PyExpr,
    latex::{inline_math, latex},
};
use crate::support::symrs_error;
use pyo3::prelude::*;
use symrs::math::{
    distributions::{self, BoundarySide},
    fourier_series::FourierSeries,
};
use symrs::{Expr, Piecewise, Predicate, Symbol};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyFourierSeries>()?;
    module.add_function(wrap_pyfunction!(distributional_derivative, module)?)?;
    module.add_function(wrap_pyfunction!(sokhotski_plemelj, module)?)?;
    module.add_function(wrap_pyfunction!(principal_value_reciprocal, module)?)?;
    module.add_function(wrap_pyfunction!(hilbert_transform, module)?)?;
    module.add_function(wrap_pyfunction!(piecewise_jump_derivative, module)?)?;
    Ok(())
}

#[pyclass(frozen, name = "FourierSeries", module = "symrs.calculus")]
struct PyFourierSeries {
    source: FourierSource,
    variable: Symbol,
    endpoints: [Expr; 2],
}

#[pymethods]
impl PyFourierSeries {
    #[new]
    fn new(
        py: Python<'_>,
        expression: Scalar,
        variable: Variable,
        lower: Scalar,
        upper: Scalar,
    ) -> PyResult<Self> {
        py.detach(|| {
            Self::checked(
                FourierSource::Expression(expression.0),
                variable.0,
                [lower.0, upper.0],
            )
        })
    }
    #[staticmethod]
    #[pyo3(signature = (expression, variable, length, *, odd=false))]
    fn half_range(
        py: Python<'_>,
        expression: Scalar,
        variable: Variable,
        length: Scalar,
        odd: bool,
    ) -> PyResult<Self> {
        py.detach(|| {
            let x = Expr::from(&variable.0);
            let reflected = symrs::substitute(
                &expression.0,
                &std::collections::HashMap::from([(x.clone(), -x)]),
            )
            .map_err(symrs_error)?;
            let reflected = if odd { -reflected } else { reflected };
            let piecewise = Piecewise::new(
                [(expression.0, Predicate::Positive(Expr::from(&variable.0)))],
                Some(reflected),
            )
            .map_err(symrs_error)?;
            Self::checked(
                FourierSource::Piecewise(piecewise),
                variable.0,
                [-length.0.clone(), length.0],
            )
        })
    }
    fn real_coefficients(&self, py: Python<'_>, mode: u64) -> PyResult<(PyExpr, PyExpr)> {
        py.detach(|| {
            self.series()?
                .real_coefficients(mode)
                .map(|(a, b)| (PyExpr::from_expr(a), PyExpr::from_expr(b)))
                .map_err(symrs_error)
        })
    }
    fn symbolic_real_coefficients(
        &self,
        py: Python<'_>,
        mode: Variable,
    ) -> PyResult<(PyExpr, PyExpr)> {
        py.detach(|| {
            self.series()?
                .symbolic_real_coefficients(&mode.0)
                .map(|(a, b)| (PyExpr::from_expr(a), PyExpr::from_expr(b)))
                .map_err(symrs_error)
        })
    }
    fn partial_sum(&self, py: Python<'_>, degree: u64) -> PyResult<PyExpr> {
        py.detach(|| {
            self.series()?
                .partial_sum(degree)
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }
    fn fejer_sum(&self, py: Python<'_>, degree: u64) -> PyResult<PyExpr> {
        py.detach(|| {
            self.series()?
                .fejer_sum(degree)
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }
    fn complex_coefficient(&self, py: Python<'_>, mode: i64) -> PyResult<PyExpr> {
        py.detach(|| {
            self.series()?
                .complex_coefficient(mode)
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }
    fn parseval(&self, py: Python<'_>) -> PyResult<(PyExpr, PyExpr, PyExpr)> {
        py.detach(|| {
            let series = self.series()?;
            let report = series.parseval_identity().map_err(symrs_error)?;
            Ok((
                PyExpr::from_expr(report.mean_square),
                PyExpr::from_expr(report.constant_term),
                PyExpr::from_expr(report.harmonic_sum),
            ))
        })
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\mathcal{{F}}_{{[{},{}]}}({})",
            latex(&self.endpoints[0]),
            latex(&self.endpoints[1]),
            latex(&Expr::from(&self.variable))
        ))
    }
}

enum FourierSource {
    Expression(Expr),
    Piecewise(Piecewise),
}

impl PyFourierSeries {
    fn checked(source: FourierSource, variable: Symbol, endpoints: [Expr; 2]) -> PyResult<Self> {
        let value = Self {
            source,
            variable,
            endpoints,
        };
        value.series()?;
        Ok(value)
    }
    fn series(&self) -> PyResult<FourierSeries<'_>> {
        let [lower, upper] = self.endpoints.clone();
        match &self.source {
            FourierSource::Expression(value) => {
                FourierSeries::new(value, &self.variable, lower, upper)
            }
            FourierSource::Piecewise(value) => {
                FourierSeries::from_piecewise(value, &self.variable, lower, upper)
            }
        }
        .map_err(symrs_error)
    }
}

#[pyfunction]
fn distributional_derivative(
    py: Python<'_>,
    expression: Scalar,
    variable: Variable,
    order: usize,
) -> PyResult<PyExpr> {
    py.detach(|| distributions::distributional_derivative(&expression.0, &variable.0, order))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}
#[pyfunction]
fn principal_value_reciprocal(
    py: Python<'_>,
    expression: Scalar,
    variable: Variable,
) -> PyResult<PyExpr> {
    py.detach(|| distributions::principal_value_reciprocal(&expression.0, &variable.0))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}
#[pyfunction]
fn hilbert_transform(py: Python<'_>, expression: Scalar, variable: Variable) -> PyResult<PyExpr> {
    py.detach(|| distributions::hilbert_transform(&expression.0, &variable.0))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}
#[pyfunction]
#[pyo3(signature = (expression, variable, *, upper=true))]
fn sokhotski_plemelj(
    py: Python<'_>,
    expression: Scalar,
    variable: Variable,
    upper: bool,
) -> PyResult<PyExpr> {
    py.detach(|| {
        distributions::sokhotski_plemelj(
            &expression.0,
            &variable.0,
            if upper {
                BoundarySide::Upper
            } else {
                BoundarySide::Lower
            },
        )
    })
    .map(PyExpr::from_expr)
    .map_err(symrs_error)
}
#[pyfunction]
fn piecewise_jump_derivative(
    py: Python<'_>,
    left: Scalar,
    right: Scalar,
    variable: Variable,
    cut: Scalar,
    order: usize,
) -> PyResult<PyExpr> {
    py.detach(|| {
        let source = Piecewise::new(
            [(
                right.0,
                Predicate::Positive(Expr::from(&variable.0) - cut.0),
            )],
            Some(left.0),
        )
        .map_err(symrs_error)?;
        distributions::piecewise_distributional_derivative(&source, &variable.0, order)
            .map(|result| PyExpr::from_expr(result.singular().clone()))
            .map_err(symrs_error)
    })
}
