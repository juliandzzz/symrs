//! Certified real intervals and complex rectangles with exact endpoints.

use std::borrow::Cow;
use std::collections::BTreeMap;

use num_rational::BigRational;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use symrs_algebra::ball::{self, BallEvalLimits, ComplexBall, RealBall, RealBallSpecialFunctions};
use symrs_algebra::high_precision::BinaryPrecision;

use crate::algebra::PyPolynomial;
use crate::coerce::{Scalar, expr_rational, fraction, rational};
use crate::core::{
    PyExpr,
    latex::{inline_math, rational_latex},
};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyRealBall>()?;
    module.add_class::<PyComplexBall>()?;
    module.add_function(wrap_pyfunction!(evaluate_ball, module)?)?;
    module.add_function(wrap_pyfunction!(evaluate_complex_ball, module)?)?;
    module.add_function(wrap_pyfunction!(interval_newton_step, module)?)
}

/// An exact closed interval with outward rounding for arithmetic.
#[pyclass(frozen, eq, name = "RealBall", module = "symrs.numerics")]
#[derive(PartialEq)]
pub(crate) struct PyRealBall(RealBall);

#[pymethods]
impl PyRealBall {
    #[new]
    #[pyo3(signature = (midpoint, radius=None, *, precision=128))]
    fn new(
        py: Python<'_>,
        midpoint: &Bound<'_, PyAny>,
        radius: Option<&Bound<'_, PyAny>>,
        precision: u32,
    ) -> PyResult<Self> {
        let midpoint = rational(midpoint)?;
        let radius = optional_rational(radius)?;
        let precision = binary_precision(precision)?;
        py.detach(|| RealBall::from_midpoint_radius(midpoint, radius, precision))
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    #[pyo3(signature = (lower, upper, *, precision=128))]
    fn from_bounds(
        py: Python<'_>,
        lower: &Bound<'_, PyAny>,
        upper: &Bound<'_, PyAny>,
        precision: u32,
    ) -> PyResult<Self> {
        let lower = rational(lower)?;
        let upper = rational(upper)?;
        let precision = binary_precision(precision)?;
        py.detach(|| RealBall::from_bounds(lower, upper, precision))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn midpoint(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.midpoint())
    }

    #[getter]
    fn radius(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.radius())
    }

    #[getter]
    fn lower(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &py.detach(|| self.0.lower()))
    }

    #[getter]
    fn upper(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &py.detach(|| self.0.upper()))
    }

    #[getter]
    fn width(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &py.detach(|| self.0.width()))
    }

    #[getter]
    fn precision(&self) -> u32 {
        self.0.precision().bits()
    }

    fn contains(&self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        let value = rational(value)?;
        Ok(py.detach(|| self.0.contains(&value)))
    }

    fn __contains__(&self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.contains(py, value)
    }

    fn encloses(&self, py: Python<'_>, other: &Self) -> bool {
        py.detach(|| self.0.encloses(&other.0))
    }

    fn overlaps(&self, py: Python<'_>, other: &Self) -> bool {
        py.detach(|| self.0.overlaps(&other.0))
    }

    fn hull(&self, py: Python<'_>, other: &Self) -> Self {
        Self(py.detach(|| self.0.hull(&other.0)))
    }

    fn intersect(&self, py: Python<'_>, other: &Self) -> Option<Self> {
        py.detach(|| self.0.intersect(&other.0)).map(Self)
    }

    fn rounded(&self, py: Python<'_>, precision: u32) -> PyResult<Self> {
        let precision = binary_precision(precision)?;
        Ok(Self(py.detach(|| self.0.rounded(precision))))
    }

    fn sqrt(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.sqrt()).map(Self).map_err(symrs_error)
    }

    fn exp(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.exp()).map(Self).map_err(symrs_error)
    }

    fn ln(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.ln()).map(Self).map_err(symrs_error)
    }

    fn atan(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.atan()).map(Self).map_err(symrs_error)
    }

    fn sinh(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.sinh()).map(Self).map_err(symrs_error)
    }

    fn cosh(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.cosh()).map(Self).map_err(symrs_error)
    }

    /// Enclose the Riemann zeta function on an interval excluding 1.
    fn zeta(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.zeta()).map(Self).map_err(symrs_error)
    }

    fn sin(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.sin()).map(Self).map_err(symrs_error)
    }

    fn cos(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.cos()).map(Self).map_err(symrs_error)
    }

    fn tan(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.tan()).map(Self).map_err(symrs_error)
    }

    fn asin(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.asin()).map(Self).map_err(symrs_error)
    }

    fn acos(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.acos()).map(Self).map_err(symrs_error)
    }

    fn tanh(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.tanh()).map(Self).map_err(symrs_error)
    }

    fn polylog(&self, py: Python<'_>, order: i32) -> PyResult<Self> {
        py.detach(|| self.0.polylog(order))
            .map(Self)
            .map_err(symrs_error)
    }

    fn gamma(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.gamma()).map(Self).map_err(symrs_error)
    }

    fn ln_gamma(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.ln_gamma())
            .map(Self)
            .map_err(symrs_error)
    }

    fn elliptic_k(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.elliptic_k())
            .map(Self)
            .map_err(symrs_error)
    }

    fn elliptic_e(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.elliptic_e())
            .map(Self)
            .map_err(symrs_error)
    }

    fn bessel_j(&self, py: Python<'_>, order: &Self) -> PyResult<Self> {
        py.detach(|| self.0.bessel_j(&order.0))
            .map(Self)
            .map_err(symrs_error)
    }

    fn erf(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.erf()).map(Self).map_err(symrs_error)
    }

    fn erfc(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.erfc()).map(Self).map_err(symrs_error)
    }

    fn erfi(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.erfi()).map(Self).map_err(symrs_error)
    }

    fn __pow__(
        &self,
        py: Python<'_>,
        exponent: i32,
        modulo: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        reject_modulus(modulo)?;
        py.detach(|| self.0.pow_i32(exponent))
            .map(Self)
            .map_err(symrs_error)
    }

    fn __neg__(&self, py: Python<'_>) -> Self {
        Self(py.detach(|| self.0.neg()))
    }

    fn __abs__(&self, py: Python<'_>) -> Self {
        Self(py.detach(|| self.0.abs()))
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| inline_math(&interval_latex(&self.0)))
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            html::card(
                "RealBall",
                "Certified closed interval",
                &[
                    ("Bounds", interval_text(&self.0)),
                    ("Fractional bits", self.precision().to_string()),
                ],
            )
        })
    }
}

impl PyRealBall {
    pub(crate) fn as_ball(&self) -> &RealBall {
        &self.0
    }
}

impl From<RealBall> for PyRealBall {
    fn from(ball: RealBall) -> Self {
        Self(ball)
    }
}

/// A closed complex rectangle with real and imaginary interval projections.
#[pyclass(frozen, eq, name = "ComplexBall", module = "symrs.numerics")]
#[derive(PartialEq)]
pub(crate) struct PyComplexBall(ComplexBall);

#[pymethods]
impl PyComplexBall {
    #[new]
    #[pyo3(signature = (real, imaginary=None))]
    fn new(py: Python<'_>, real: &PyRealBall, imaginary: Option<PyRef<'_, PyRealBall>>) -> Self {
        let imaginary = imaginary.as_deref();
        py.detach(|| match imaginary {
            Some(imaginary) => ComplexBall::new(real.0.clone(), imaginary.0.clone()),
            None => ComplexBall::from_real(real.0.clone()),
        })
        .into()
    }

    #[staticmethod]
    #[pyo3(signature = (real, imaginary=None, *, precision=128))]
    fn from_exact(
        py: Python<'_>,
        real: &Bound<'_, PyAny>,
        imaginary: Option<&Bound<'_, PyAny>>,
        precision: u32,
    ) -> PyResult<Self> {
        let real = rational(real)?;
        let imaginary = optional_rational(imaginary)?;
        let precision = binary_precision(precision)?;
        Ok(py
            .detach(|| ComplexBall::from_rationals(&real, &imaginary, precision))
            .into())
    }

    #[getter]
    fn real(&self) -> PyRealBall {
        self.0.real().clone().into()
    }

    #[getter]
    fn imaginary(&self) -> PyRealBall {
        self.0.imaginary().clone().into()
    }

    #[getter]
    fn precision(&self) -> u32 {
        self.0.precision().bits()
    }

    #[getter]
    fn midpoint(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let (real, imaginary) = self.0.midpoint();
        Ok((fraction(py, real)?, fraction(py, imaginary)?))
    }

    #[pyo3(signature = (real, imaginary=None))]
    fn contains(
        &self,
        py: Python<'_>,
        real: &Bound<'_, PyAny>,
        imaginary: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        let real = rational(real)?;
        let imaginary = optional_rational(imaginary)?;
        Ok(py.detach(|| self.0.contains(&real, &imaginary)))
    }

    fn encloses(&self, py: Python<'_>, other: &Self) -> bool {
        py.detach(|| self.0.encloses(&other.0))
    }

    fn overlaps(&self, py: Python<'_>, other: &Self) -> bool {
        py.detach(|| self.0.overlaps(&other.0))
    }

    fn hull(&self, py: Python<'_>, other: &Self) -> Self {
        py.detach(|| self.0.hull(&other.0)).into()
    }

    fn intersect(&self, py: Python<'_>, other: &Self) -> Option<Self> {
        py.detach(|| self.0.intersect(&other.0)).map(Self)
    }

    fn rounded(&self, py: Python<'_>, precision: u32) -> PyResult<Self> {
        let precision = binary_precision(precision)?;
        Ok(py.detach(|| self.0.rounded(precision)).into())
    }

    fn conjugate(&self, py: Python<'_>) -> Self {
        py.detach(|| self.0.conjugate()).into()
    }

    fn sqrt(&self, py: Python<'_>) -> Self {
        py.detach(|| self.0.sqrt()).into()
    }

    fn norm_squared(&self, py: Python<'_>) -> PyRealBall {
        py.detach(|| self.0.norm_squared()).into()
    }

    /// Enclose the Riemann zeta function on a rectangle excluding 1.
    fn zeta(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.zeta()).map(Self).map_err(symrs_error)
    }

    fn exp(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.exp()).map(Self).map_err(symrs_error)
    }

    fn ln(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.ln()).map(Self).map_err(symrs_error)
    }

    fn sin(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.sin()).map(Self).map_err(symrs_error)
    }

    fn cos(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.cos()).map(Self).map_err(symrs_error)
    }

    fn tan(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.tan()).map(Self).map_err(symrs_error)
    }

    fn sinh(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.sinh()).map(Self).map_err(symrs_error)
    }

    fn cosh(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.cosh()).map(Self).map_err(symrs_error)
    }

    fn tanh(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.tanh()).map(Self).map_err(symrs_error)
    }

    fn atan(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.atan()).map(Self).map_err(symrs_error)
    }

    fn polylog(&self, py: Python<'_>, order: i32) -> PyResult<Self> {
        py.detach(|| self.0.polylog(order))
            .map(Self)
            .map_err(symrs_error)
    }

    fn gamma(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.gamma()).map(Self).map_err(symrs_error)
    }

    fn ln_gamma(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.ln_gamma())
            .map(Self)
            .map_err(symrs_error)
    }

    fn elliptic_k(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.elliptic_k())
            .map(Self)
            .map_err(symrs_error)
    }

    fn elliptic_e(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.elliptic_e())
            .map(Self)
            .map_err(symrs_error)
    }

    fn bessel_j(&self, py: Python<'_>, order: &Self) -> PyResult<Self> {
        py.detach(|| self.0.bessel_j(&order.0))
            .map(Self)
            .map_err(symrs_error)
    }

    fn erf(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.erf()).map(Self).map_err(symrs_error)
    }

    fn erfc(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.erfc()).map(Self).map_err(symrs_error)
    }

    fn erfi(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.erfi()).map(Self).map_err(symrs_error)
    }

    fn __pow__(
        &self,
        py: Python<'_>,
        exponent: i32,
        modulo: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        reject_modulus(modulo)?;
        py.detach(|| self.0.pow_i32(exponent))
            .map(Self)
            .map_err(symrs_error)
    }

    fn __neg__(&self, py: Python<'_>) -> Self {
        py.detach(|| self.0.neg()).into()
    }

    fn __abs__(&self, py: Python<'_>) -> PyRealBall {
        py.detach(|| self.0.abs()).into()
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            inline_math(&format!(
                "{} + i {}",
                interval_latex(self.0.real()),
                interval_latex(self.0.imaginary())
            ))
        })
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            html::card(
                "ComplexBall",
                "Certified closed rectangle",
                &[
                    ("Real", interval_text(self.0.real())),
                    ("Imaginary", interval_text(self.0.imaginary())),
                    ("Fractional bits", self.precision().to_string()),
                ],
            )
        })
    }
}

impl PyComplexBall {
    pub(crate) fn as_ball(&self) -> &ComplexBall {
        &self.0
    }
}

impl From<ComplexBall> for PyComplexBall {
    fn from(ball: ComplexBall) -> Self {
        Self(ball)
    }
}

#[derive(FromPyObject)]
enum RealOperand<'py> {
    Interval(Bound<'py, PyRealBall>),
    Scalar(#[pyo3(from_py_with = exact_operand)] BigRational),
}

fn exact_operand(value: &Bound<'_, PyAny>) -> PyResult<BigRational> {
    expr_rational(&PyExpr::coerce_expr(value)?)
}

impl RealOperand<'_> {
    fn at_precision(&self, precision: BinaryPrecision) -> Cow<'_, RealBall> {
        match self {
            Self::Interval(value) => Cow::Borrowed(value.get().as_ball()),
            Self::Scalar(value) => Cow::Owned(RealBall::from_rational(value, precision)),
        }
    }
}

#[derive(FromPyObject)]
enum ComplexOperand<'py> {
    Rectangle(Bound<'py, PyComplexBall>),
    Real(RealOperand<'py>),
}

impl ComplexOperand<'_> {
    fn at_precision(&self, precision: BinaryPrecision) -> Cow<'_, ComplexBall> {
        match self {
            Self::Rectangle(value) => Cow::Borrowed(value.get().as_ball()),
            Self::Real(value) => Cow::Owned(ComplexBall::from_real(
                value.at_precision(precision).into_owned(),
            )),
        }
    }
}

// PyO3 returns NotImplemented on extraction failure, so a complex RHS
// reaches the reflected complex operation without weakening the real result type.
macro_rules! ball_arithmetic {
    ($class:ident, $operand:ident) => {
        #[pymethods]
        impl $class {
            fn __add__(&self, py: Python<'_>, other: $operand<'_>) -> Self {
                let other = other.at_precision(self.0.precision());
                Self(py.detach(|| self.0.add(&other)))
            }

            fn __radd__(&self, py: Python<'_>, other: $operand<'_>) -> Self {
                self.__add__(py, other)
            }

            fn __sub__(&self, py: Python<'_>, other: $operand<'_>) -> Self {
                let other = other.at_precision(self.0.precision());
                Self(py.detach(|| self.0.sub(&other)))
            }

            fn __rsub__(&self, py: Python<'_>, other: $operand<'_>) -> Self {
                let other = other.at_precision(self.0.precision());
                Self(py.detach(|| other.sub(&self.0)))
            }

            fn __mul__(&self, py: Python<'_>, other: $operand<'_>) -> Self {
                let other = other.at_precision(self.0.precision());
                Self(py.detach(|| self.0.mul(&other)))
            }

            fn __rmul__(&self, py: Python<'_>, other: $operand<'_>) -> Self {
                self.__mul__(py, other)
            }

            fn __truediv__(&self, py: Python<'_>, other: $operand<'_>) -> PyResult<Self> {
                let other = other.at_precision(self.0.precision());
                py.detach(|| self.0.div(&other))
                    .map(Self)
                    .map_err(symrs_error)
            }

            fn __rtruediv__(&self, py: Python<'_>, other: $operand<'_>) -> PyResult<Self> {
                let other = other.at_precision(self.0.precision());
                py.detach(|| other.div(&self.0))
                    .map(Self)
                    .map_err(symrs_error)
            }
        }
    };
}

ball_arithmetic!(PyRealBall, RealOperand);
ball_arithmetic!(PyComplexBall, ComplexOperand);

/// Enclose a real expression or polynomial over the supplied symbol intervals.
/// Pass a Polynomial directly for repeated probes to share monomial powers.
#[pyfunction]
#[pyo3(signature = (expression, bindings=None, *, precision=128))]
fn evaluate_ball(
    py: Python<'_>,
    expression: &Bound<'_, PyAny>,
    bindings: Option<&Bound<'_, PyDict>>,
    precision: u32,
) -> PyResult<PyRealBall> {
    let precision = binary_precision(precision)?;
    let mut environment = BTreeMap::new();
    if let Some(bindings) = bindings {
        for (key, value) in bindings.iter() {
            let symbol = PyExpr::coerce_symbol(&key)?;
            let ball = value.extract::<PyRef<'_, PyRealBall>>()?;
            if environment.insert(symbol, ball.0.clone()).is_some() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "duplicate symbol in ball bindings",
                ));
            }
        }
    }
    let limits = BallEvalLimits::default();
    if let Ok(polynomial) = expression.cast::<PyPolynomial>() {
        let polynomial = polynomial.get();
        return py
            .detach(|| {
                ball::evaluate_polynomial(
                    polynomial.as_polynomial(),
                    precision,
                    &environment,
                    limits,
                )
            })
            .map(PyRealBall)
            .map_err(symrs_error);
    }
    let expression = expression.extract::<Scalar>()?;
    py.detach(|| ball::evaluate_expr(&expression.0, precision, &environment, limits))
        .map(PyRealBall)
        .map_err(symrs_error)
}

/// Enclose a real or complex expression over the supplied complex-ball bindings.
#[pyfunction]
#[pyo3(signature = (expression, bindings=None, *, precision=128))]
fn evaluate_complex_ball(
    py: Python<'_>,
    expression: &Bound<'_, PyAny>,
    bindings: Option<&Bound<'_, PyDict>>,
    precision: u32,
) -> PyResult<PyComplexBall> {
    let precision = binary_precision(precision)?;
    let mut environment = BTreeMap::new();
    if let Some(bindings) = bindings {
        for (key, value) in bindings.iter() {
            let symbol = PyExpr::coerce_symbol(&key)?;
            let ball = if let Ok(complex) = value.extract::<PyRef<'_, PyComplexBall>>() {
                complex.0.clone()
            } else {
                let real = value.extract::<PyRef<'_, PyRealBall>>()?;
                ComplexBall::from_real(real.0.clone())
            };
            if environment.insert(symbol, ball).is_some() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "duplicate symbol in ball bindings",
                ));
            }
        }
    }
    let expression = expression.extract::<Scalar>()?;
    let limits = BallEvalLimits::default();
    py.detach(|| {
        ball::evaluate_complex_expr_with_limits(&expression.0, precision, &environment, limits)
    })
    .map(PyComplexBall)
    .map_err(symrs_error)
}

/// Form the interval Newton image from enclosures of the midpoint value and derivative.
#[pyfunction]
fn interval_newton_step(
    py: Python<'_>,
    region: &PyRealBall,
    value_at_center: &PyRealBall,
    derivative: &PyRealBall,
) -> PyResult<PyRealBall> {
    py.detach(|| ball::interval_newton_step(&region.0, &value_at_center.0, &derivative.0))
        .map(PyRealBall)
        .map_err(symrs_error)
}

pub(super) fn binary_precision(precision: u32) -> PyResult<BinaryPrecision> {
    BinaryPrecision::new(precision).map_err(symrs_error)
}

fn optional_rational(value: Option<&Bound<'_, PyAny>>) -> PyResult<BigRational> {
    Ok(value.map(rational).transpose()?.unwrap_or_default())
}

fn reject_modulus(modulo: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    if modulo.is_some() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "ball exponentiation does not accept a modulus",
        ));
    }
    Ok(())
}

fn interval_latex(ball: &RealBall) -> String {
    format!(
        "[{}, {}]",
        rational_latex(&ball.lower()),
        rational_latex(&ball.upper())
    )
}

fn interval_text(ball: &RealBall) -> String {
    format!("[{}, {}]", ball.lower(), ball.upper())
}
