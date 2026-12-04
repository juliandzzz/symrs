//! Exact formal series, coefficient asymptotics, and q-hypergeometric certificates.

use std::fmt::Write;

use num_rational::BigRational;
use num_traits::{One, Signed};
use pyo3::exceptions::{PyOverflowError, PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyString};
use symrs::holonomic::combinatorics::{self, CoefficientAsymptotic};
use symrs::holonomic::{self, HolonomicFunction, HolonomicLimits, PRecursiveSequence};
use symrs::q_hypergeom::{
    self, QGosperCertificate, QHypergeometricError, QHypergeometricLimits, QZeilbergerCertificate,
};
use symrs::{Expr, Polynomial, RationalFunction, RealAlgebraic, Symbol, UniPolynomial};

use crate::coerce as exact;
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, rational_latex};
use crate::display::html;
use crate::solvers::roots::real_algebraic_latex;
use crate::support::symrs_error;

// Bound dense polynomial conversion and Python iterables before allocating native inputs.
const MAX_RECURRENCE_DEGREE: usize = 64;
const MAX_INITIAL_TERMS: usize = 512;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyHolonomicFunction>()?;
    module.add_class::<PyPRecursiveSequence>()?;
    module.add_class::<PyCoefficientAsymptotic>()?;
    module.add_class::<PyIsolatedReal>()?;
    module.add_class::<PyQGosperCertificate>()?;
    module.add_class::<PyQZeilbergerCertificate>()?;
    module.add_function(wrap_pyfunction!(diagonal, module)?)?;
    module.add_function(wrap_pyfunction!(diagonal_square_root, module)?)?;
    module.add_function(wrap_pyfunction!(rational_asymptotic, module)?)?;
    module.add_function(wrap_pyfunction!(square_root_asymptotic, module)?)?;
    module.add_function(wrap_pyfunction!(q_pochhammer, module)?)?;
    module.add_function(wrap_pyfunction!(q_factorial, module)?)?;
    module.add_function(wrap_pyfunction!(q_binomial, module)?)?;
    module.add_function(wrap_pyfunction!(q_gosper, module)?)?;
    module.add_function(wrap_pyfunction!(q_zeilberger, module)?)
}

/// An exact D-finite Taylor series at zero.
#[pyclass(frozen, name = "HolonomicFunction", module = "symrs.holonomic")]
struct PyHolonomicFunction(HolonomicFunction);

#[pymethods]
impl PyHolonomicFunction {
    fn _repr_latex_(&self) -> String {
        let operator = annihilator_latex(&self.0);
        let center = rational_latex(self.0.center());
        inline_math(&format!(
            r"\left({operator}\right)f = 0,\quad D=\frac{{\mathrm{{d}}}}{{\mathrm{{d}}t}},\quad t=x-x_0,\quad x_0={center}"
        ))
    }

    /// Construct the Taylor series of exp(x).
    #[staticmethod]
    fn exp() -> PyResult<Self> {
        HolonomicFunction::exp(HolonomicLimits::default())
            .map(Self)
            .map_err(symrs_error)
    }

    /// Construct the Taylor series of sin(x).
    #[staticmethod]
    fn sin() -> PyResult<Self> {
        HolonomicFunction::sin(HolonomicLimits::default())
            .map(Self)
            .map_err(symrs_error)
    }

    /// Construct the Taylor series of cos(x).
    #[staticmethod]
    fn cos() -> PyResult<Self> {
        HolonomicFunction::cos(HolonomicLimits::default())
            .map(Self)
            .map_err(symrs_error)
    }

    /// Construct the ordinary generating function of 1, 1, 2, 5, ... .
    #[staticmethod]
    fn catalan_ogf() -> PyResult<Self> {
        HolonomicFunction::catalan_ogf(HolonomicLimits::default())
            .map(Self)
            .map_err(symrs_error)
    }

    /// Construct the ordinary generating function of 0, 1, 1, 2, ... .
    #[staticmethod]
    fn fibonacci_ogf() -> PyResult<Self> {
        HolonomicFunction::fibonacci_ogf(HolonomicLimits::default())
            .map(Self)
            .map_err(symrs_error)
    }

    /// Return the sum of two series.
    fn add(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.add(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }

    fn __add__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        self.add(py, other)
    }

    /// Return the ordinary (Cauchy) product of two series.
    fn mul(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.mul(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }

    fn __mul__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        self.mul(py, other)
    }

    /// Differentiate the series.
    fn differentiate(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.differentiate())
            .map(Self)
            .map_err(symrs_error)
    }

    /// Integrate the series with the given exact constant term (zero by default).
    #[pyo3(signature = (value_at_center=None))]
    fn integrate(
        &self,
        py: Python<'_>,
        value_at_center: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let constant = value_at_center
            .map(exact::rational)
            .transpose()?
            .unwrap_or_default();
        py.detach(|| self.0.integrate(constant))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Multiply corresponding Taylor coefficients, without a convolution.
    fn hadamard(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.hadamard_product(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Return the first count Taylor coefficients as fractions.Fraction values.
    fn terms(&self, py: Python<'_>, count: usize) -> PyResult<Vec<Py<PyAny>>> {
        let coefficients = py
            .detach(|| self.0.coefficients(count))
            .map_err(symrs_error)?;
        fractions(py, &coefficients)
    }

    /// Return a polynomial recurrence for the Taylor coefficients.
    fn to_recurrence(&self, py: Python<'_>) -> PyResult<PyPRecursiveSequence> {
        py.detach(|| self.0.to_recurrence())
            .map(PyPRecursiveSequence)
            .map_err(symrs_error)
    }
}

/// Exact sequence satisfying sum_j p_j(n) a[n + j] = 0 for n >= 0.
#[pyclass(frozen, name = "PRecursiveSequence", module = "symrs.holonomic")]
struct PyPRecursiveSequence(PRecursiveSequence);

#[pymethods]
impl PyPRecursiveSequence {
    fn _repr_latex_(&self) -> String {
        let polynomials = self.0.shift_coefficients();
        let order = polynomials.len() - 1;
        let index = Symbol::new("n");
        let coefficients = polynomials
            .map(|polynomial| latex(&polynomial.to_polynomial(&index).to_expr()))
            .collect::<Vec<_>>()
            .join(", ");
        inline_math(&format!(
            r"\sum_{{j=0}}^{{{order}}}p_j(n)\,a_{{n+j}}=0\quad(n\ge 0),\qquad \bigl(p_j(n)\bigr)_{{j=0}}^{{{order}}}=\left({coefficients}\right)"
        ))
    }

    /// Construct from polynomial coefficients in forward shift order and exact initial terms.
    /// The polynomial variable defaults to n.
    #[new]
    #[pyo3(signature = (coefficients, initial, *, variable=None))]
    fn new(
        py: Python<'_>,
        coefficients: &Bound<'_, PyAny>,
        initial: &Bound<'_, PyAny>,
        variable: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let variable = recurrence_variable(variable)?;
        let coefficients = bounded_items(coefficients, MAX_RECURRENCE_DEGREE + 1, exact::expr)?;
        let initial = bounded_items(initial, MAX_INITIAL_TERMS, exact::rational)?;
        py.detach(|| {
            let polynomials = coefficients
                .iter()
                .map(|p| univariate(p, &variable))
                .collect::<PyResult<_>>()?;
            PRecursiveSequence::new(polynomials, initial, HolonomicLimits::default())
                .map(Self)
                .map_err(symrs_error)
        })
    }

    /// Return the coefficient polynomials p_j in forward shift order.
    #[pyo3(signature = (variable=None))]
    fn shift_coefficients(&self, variable: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<PyExpr>> {
        let variable = recurrence_variable(variable)?;
        Ok(exact::wrap_exprs(
            self.0
                .shift_coefficients()
                .map(|p| p.to_polynomial(&variable).to_expr()),
        ))
    }

    /// Return the first count sequence terms as fractions.Fraction values.
    fn terms(&self, py: Python<'_>, count: usize) -> PyResult<Vec<Py<PyAny>>> {
        let terms = py.detach(|| self.0.terms(count)).map_err(symrs_error)?;
        fractions(py, &terms)
    }

    /// Multiply corresponding terms.
    fn hadamard(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.hadamard_product(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Convolve sequence terms, equivalently multiplying their generating functions.
    fn cauchy_product(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.cauchy_product(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Return the ordinary generating function of the sequence.
    fn to_holonomic(&self, py: Python<'_>) -> PyResult<PyHolonomicFunction> {
        py.detach(|| self.0.to_holonomic())
            .map(PyHolonomicFunction)
            .map_err(symrs_error)
    }
}

/// Extract the diagonal of a rational function regular at the origin.
#[pyfunction]
fn diagonal(
    py: Python<'_>,
    f: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
) -> PyResult<PyHolonomicFunction> {
    let f = exact::expr(f)?;
    let x = PyExpr::coerce_symbol(x)?;
    let y = PyExpr::coerce_symbol(y)?;
    py.detach(|| {
        holonomic::diagonal(&rational_function(&f)?, &x, &y, HolonomicLimits::default())
            .map(PyHolonomicFunction)
            .map_err(symrs_error)
    })
}

/// Extract the diagonal of f * sqrt(radicand), with the square root equal to 1 at the origin.
#[pyfunction]
fn diagonal_square_root(
    py: Python<'_>,
    f: &Bound<'_, PyAny>,
    radicand: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
) -> PyResult<PyHolonomicFunction> {
    let f = exact::expr(f)?;
    let radicand = exact::expr(radicand)?;
    let x = PyExpr::coerce_symbol(x)?;
    let y = PyExpr::coerce_symbol(y)?;
    py.detach(|| {
        holonomic::diagonal_square_root(
            &rational_function(&f)?,
            &rational_function(&radicand)?,
            &x,
            &y,
            HolonomicLimits::default(),
        )
        .map(PyHolonomicFunction)
        .map_err(symrs_error)
    })
}

/// Certified leading coefficient asymptotic: c * singularity**(-n) * n**exponent.
#[pyclass(frozen, name = "CoefficientAsymptotic", module = "symrs.holonomic")]
struct PyCoefficientAsymptotic(CoefficientAsymptotic);

#[pymethods]
impl PyCoefficientAsymptotic {
    fn _repr_latex_(&self) -> String {
        let rho = real_algebraic_latex(self.0.singularity());
        let beta = rational_latex(self.0.exponent());
        let amplitude = real_algebraic_latex(self.0.algebraic_factor());
        let coefficient = if self.0.has_inverse_sqrt_pi() {
            format!(r"\frac{{{amplitude}}}{{\sqrt{{\pi}}}}")
        } else {
            amplitude
        };
        inline_math(&format!(
            r"a_n\sim c\,\rho^{{-n}}n^{{{beta}}},\quad \rho={rho},\quad c={coefficient}"
        ))
    }

    /// The unique positive dominant singularity.
    #[getter]
    fn singularity(&self) -> PyIsolatedReal {
        PyIsolatedReal(self.0.singularity().clone())
    }

    /// The exact power of n.
    #[getter]
    fn exponent(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        exact::fraction(py, self.0.exponent())
    }

    /// The exact algebraic factor of c, before any inverse square root of pi.
    #[getter]
    fn algebraic_factor(&self) -> PyIsolatedReal {
        PyIsolatedReal(self.0.algebraic_factor().clone())
    }

    /// Whether c includes the factor 1/sqrt(pi).
    #[getter]
    fn has_inverse_sqrt_pi(&self) -> bool {
        self.0.has_inverse_sqrt_pi()
    }
}

/// An exact real number described by a defining polynomial and an open isolating interval.
#[pyclass(frozen, name = "IsolatedReal", module = "symrs.holonomic")]
struct PyIsolatedReal(RealAlgebraic);

#[pymethods]
impl PyIsolatedReal {
    fn _repr_latex_(&self) -> String {
        inline_math(&real_algebraic_latex(&self.0))
    }

    /// A polynomial whose only root in the interval is this real number.
    #[getter]
    fn defining_polynomial(&self) -> PyExpr {
        PyExpr::from_expr(self.0.defining_polynomial().to_expr())
    }

    /// The strictly enclosing interval as two fractions.Fraction endpoints.
    #[getter]
    fn interval(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let interval = self.0.isolating_interval();
        Ok((
            exact::fraction(py, interval.lower())?,
            exact::fraction(py, interval.upper())?,
        ))
    }
}

/// Transfer a uniquely dominant positive pole of a rational generating function.
#[pyfunction]
fn rational_asymptotic(
    py: Python<'_>,
    f: &Bound<'_, PyAny>,
    variable: &Bound<'_, PyAny>,
) -> PyResult<PyCoefficientAsymptotic> {
    let f = exact::expr(f)?;
    let variable = PyExpr::coerce_symbol(variable)?;
    py.detach(|| {
        combinatorics::rational_asymptotic(
            &rational_function(&f)?,
            &variable,
            HolonomicLimits::default(),
        )
        .map(PyCoefficientAsymptotic)
        .map_err(symrs_error)
    })
}

/// Transfer the positive branch of (a + b sqrt(c)) / d, for polynomials a, b, c, d.
#[pyfunction]
fn square_root_asymptotic(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    c: &Bound<'_, PyAny>,
    d: &Bound<'_, PyAny>,
    variable: &Bound<'_, PyAny>,
) -> PyResult<PyCoefficientAsymptotic> {
    let [a, b, c, d] = [
        exact::expr(a)?,
        exact::expr(b)?,
        exact::expr(c)?,
        exact::expr(d)?,
    ];
    let variable = PyExpr::coerce_symbol(variable)?;
    py.detach(|| {
        combinatorics::square_root_asymptotic(
            &univariate(&a, &variable)?,
            &univariate(&b, &variable)?,
            &univariate(&c, &variable)?,
            &univariate(&d, &variable)?,
            &variable,
            HolonomicLimits::default(),
        )
        .map(PyCoefficientAsymptotic)
        .map_err(symrs_error)
    })
}

/// An exact q-Gosper antidifference, expressed as a rational multiple of the summand.
#[pyclass(frozen, name = "QGosperCertificate", module = "symrs.holonomic")]
struct PyQGosperCertificate(QGosperCertificate);

#[pymethods]
impl PyQGosperCertificate {
    fn _repr_html_(&self, py: Python<'_>) -> PyResult<String> {
        let multiplier = self.multiplier(py)?.inner.to_string();
        Ok(html::card(
            "q-Gosper certificate",
            "Rational antidifference",
            &[("Multiplier", multiplier)],
        ))
    }

    /// The rational multiplier R(q, K), where K = q**k.
    #[getter]
    fn multiplier(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| rational_expression(self.0.multiplier()))
    }

    /// Verify ratio(q, K) * R(q, q*K) - R(q, K) = 1 exactly.
    fn verify(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.verify()).map_err(q_error)
    }
}

/// A q-Zeilberger telescoper and its exact discrete flux multiplier.
#[pyclass(frozen, name = "QZeilbergerCertificate", module = "symrs.holonomic")]
struct PyQZeilbergerCertificate(QZeilbergerCertificate);

#[pymethods]
impl PyQZeilbergerCertificate {
    fn _repr_html_(&self, py: Python<'_>) -> PyResult<String> {
        let coefficients = self
            .coefficients(py)?
            .iter()
            .map(|coefficient| coefficient.inner.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let multiplier = self.multiplier(py)?.inner.to_string();
        Ok(html::card(
            "q-Zeilberger certificate",
            "Telescoper and discrete flux",
            &[
                ("Forward-shift coefficients", coefficients),
                ("Flux multiplier", multiplier),
            ],
        ))
    }

    /// The coefficients in q and N = q**n, in forward shift order.
    #[getter]
    fn coefficients(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        py.detach(|| self.0.coefficients().map(rational_expression).collect())
    }

    /// For summand F(n, k), the certificate flux is R(q, N, K) * F(n, k).
    #[getter]
    fn multiplier(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| rational_expression(self.0.multiplier()))
    }

    /// Verify the telescoping identity exactly, without assuming vanishing boundary terms.
    fn verify(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.verify()).map_err(q_error)
    }
}

/// Return the finite q-Pochhammer product (a; q)_n.
#[pyfunction]
fn q_pochhammer(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    q: &Bound<'_, PyAny>,
    n: usize,
) -> PyResult<PyExpr> {
    let a = exact::expr(a)?;
    let q = PyExpr::coerce_symbol(q)?;
    py.detach(|| {
        let value = q_hypergeom::q_pochhammer(
            &rational_function(&a)?,
            &q,
            n,
            QHypergeometricLimits::default(),
        )
        .map_err(q_error)?;
        rational_expression(&value)
    })
}

/// Return the product of q-integers [1]_q through [n]_q.
#[pyfunction]
fn q_factorial(py: Python<'_>, n: usize, q: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    let q = PyExpr::coerce_symbol(q)?;
    py.detach(|| {
        let value =
            q_hypergeom::q_factorial(n, &q, QHypergeometricLimits::default()).map_err(q_error)?;
        rational_expression(&value)
    })
}

/// Return the Gaussian binomial [n choose k]_q.
#[pyfunction]
fn q_binomial(py: Python<'_>, n: usize, k: usize, q: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    let q = PyExpr::coerce_symbol(q)?;
    py.detach(|| {
        let value =
            q_hypergeom::q_binomial(n, k, &q, QHypergeometricLimits::default()).map_err(q_error)?;
        rational_expression(&value)
    })
}

/// Certify a rational antidifference from the forward k-shift quotient.
#[pyfunction]
fn q_gosper(
    py: Python<'_>,
    ratio: &Bound<'_, PyAny>,
    q: &Bound<'_, PyAny>,
    k: &Bound<'_, PyAny>,
) -> PyResult<Option<PyQGosperCertificate>> {
    let ratio = exact::expr(ratio)?;
    let q = PyExpr::coerce_symbol(q)?;
    let k = PyExpr::coerce_symbol(k)?;
    py.detach(|| {
        match q_hypergeom::q_gosper(
            &rational_function(&ratio)?,
            &q,
            &k,
            QHypergeometricLimits::default(),
        ) {
            Ok(value) => Ok(Some(PyQGosperCertificate(value))),
            Err(QHypergeometricError::NoRationalAntidifference) => Ok(None),
            Err(error) => Err(q_error(error)),
        }
    })
}

/// Certify a telescoper from the forward n- and k-shift quotients.
#[pyfunction]
fn q_zeilberger(
    py: Python<'_>,
    n_ratio: &Bound<'_, PyAny>,
    k_ratio: &Bound<'_, PyAny>,
    q: &Bound<'_, PyAny>,
    n: &Bound<'_, PyAny>,
    k: &Bound<'_, PyAny>,
) -> PyResult<PyQZeilbergerCertificate> {
    let n_ratio = exact::expr(n_ratio)?;
    let k_ratio = exact::expr(k_ratio)?;
    let q = PyExpr::coerce_symbol(q)?;
    let n = PyExpr::coerce_symbol(n)?;
    let k = PyExpr::coerce_symbol(k)?;
    py.detach(|| {
        q_hypergeom::q_zeilberger(
            &rational_function(&n_ratio)?,
            &rational_function(&k_ratio)?,
            &q,
            &n,
            &k,
            QHypergeometricLimits::default(),
        )
        .map(PyQZeilbergerCertificate)
        .map_err(q_error)
    })
}

fn annihilator_latex(function: &HolonomicFunction) -> String {
    let mut body = String::new();
    for (degree, order, coefficient) in function.annihilator().terms() {
        body.push_str(match (body.is_empty(), coefficient.is_negative()) {
            (true, false) => "",
            (true, true) => "-",
            (false, false) => " + ",
            (false, true) => " - ",
        });
        let magnitude = coefficient.abs();
        if !magnitude.is_one() || (degree == 0 && order == 0) {
            body.push_str(&rational_latex(&magnitude));
        }
        match degree {
            0 => (),
            1 => body.push('t'),
            _ => write!(body, "t^{{{degree}}}").unwrap(),
        }
        match order {
            0 => (),
            1 => body.push('D'),
            _ => write!(body, "D^{{{order}}}").unwrap(),
        }
    }
    body
}

fn recurrence_variable(variable: Option<&Bound<'_, PyAny>>) -> PyResult<Symbol> {
    variable.map_or_else(|| Ok(Symbol::new("n")), PyExpr::coerce_symbol)
}

fn univariate(expression: &Expr, variable: &Symbol) -> PyResult<UniPolynomial> {
    let polynomial = Polynomial::from_expr(expression).map_err(symrs_error)?;
    UniPolynomial::from_polynomial(&polynomial, variable, MAX_RECURRENCE_DEGREE)
        .map_err(|error| symrs_error(holonomic::HolonomicError::from(error)))
}

fn bounded_items<T>(
    value: &Bound<'_, PyAny>,
    maximum: usize,
    convert: impl Fn(&Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<Vec<T>> {
    if value.is_instance_of::<PyString>() || value.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(
            "expected an iterable of exact values, not text or bytes",
        ));
    }
    let mut items = Vec::new();
    for item in value.try_iter()? {
        if items.len() == maximum {
            return Err(PyOverflowError::new_err(format!(
                "expected at most {maximum} values"
            )));
        }
        items.push(convert(&item?)?);
    }
    Ok(items)
}

fn fractions(py: Python<'_>, values: &[BigRational]) -> PyResult<Vec<Py<PyAny>>> {
    values
        .iter()
        .map(|value| exact::fraction(py, value))
        .collect()
}

fn rational_function(value: &Expr) -> PyResult<RationalFunction> {
    RationalFunction::from_expr_algebraic(value).map_err(symrs_error)
}

fn rational_expression(value: &RationalFunction) -> PyResult<PyExpr> {
    value.to_expr().map(PyExpr::from_expr).map_err(symrs_error)
}

fn q_error(error: QHypergeometricError) -> PyErr {
    match error {
        QHypergeometricError::ResourceLimit { .. }
        | QHypergeometricError::TelescoperOrderLimit(_) => {
            PyOverflowError::new_err(error.to_string())
        }
        QHypergeometricError::InvalidCertificate => PyRuntimeError::new_err(error.to_string()),
        _ => symrs_error(error),
    }
}
