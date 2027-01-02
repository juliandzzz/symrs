//! Exact and numerical Goncharov hyperlogarithm bindings.

mod integration;
mod rationalization;

pub(super) use integration::{PyLinearReducibilityReport, linear_reducibility_report};

use std::collections::BTreeMap;

use num_complex::Complex64;
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyList, PyModule};
use symrs::math::{BinaryPrecision, HighPrecisionComplex, HighPrecisionReal};
use symrs_algebra::Polynomial;
use symrs_hep::hyperlog::algebra::{HyperlogExpr, HyperlogWord};
use symrs_hep::hyperlog::coproduct::{GoncharovCoproduct, IteratedIntegral};
use symrs_hep::hyperlog::fibration::change_fibration_basis as rust_change_fibration_basis;
use symrs_hep::hyperlog::kite::kite_period as rust_kite_period;
use symrs_hep::hyperlog::numeric::{
    Complex64 as NumericComplex, HyperlogError as NumericError,
    evaluate_complex as numeric_evaluate_complex, evaluate_points_parallel,
    evaluate_real as numeric_evaluate_real, polylog as numeric_polylog,
    zeta_real as numeric_zeta_real,
};
use symrs_hep::hyperlog::symbol::{
    SymbolCoproduct, SymbolExpr, SymbolWord,
    classical_polylog_symbol as rust_classical_polylog_symbol,
};

use crate::algebra::PyPolynomial;
use crate::coerce::fraction;
use crate::core::{Expr, PyExpr, Symbol};
use crate::support::{default_precision, symrs_error};

/// Registers the hyperlogarithm classes and functions on the HEP submodule.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyHyperlogWord>()?;
    m.add_class::<PyHyperlogExpr>()?;
    integration::register(m)?;
    rationalization::register(m)?;
    m.add_class::<PySymbolWord>()?;
    m.add_class::<PySymbolExpr>()?;
    m.add_class::<PySymbolCoproduct>()?;
    m.add_class::<PyGoncharovCoproduct>()?;
    m.add_function(wrap_pyfunction!(classical_polylog_symbol, m)?)?;
    m.add_function(wrap_pyfunction!(change_fibration_basis, m)?)?;
    m.add_function(wrap_pyfunction!(kite_period, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_hyperlog_points_parallel, m)?)?;
    m.add_function(wrap_pyfunction!(polylog, m)?)?;
    m.add_function(wrap_pyfunction!(zeta_real, m)?)?;
    Ok(())
}

/// A word of hyperlogarithm letters, ordered from the outermost integration.
#[pyclass(frozen, name = "HyperlogWord", module = "symrs.hep")]
#[derive(Clone)]
struct PyHyperlogWord {
    inner: HyperlogWord,
}

#[pymethods]
impl PyHyperlogWord {
    #[new]
    #[pyo3(signature = (letters = None))]
    fn new(letters: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let letters = match letters {
            Some(letters) => letters
                .try_iter()?
                .map(|letter| PyExpr::coerce_expr(&letter?))
                .collect::<PyResult<Vec<_>>>()?,
            None => Vec::new(),
        };
        Ok(Self {
            inner: HyperlogWord::new(letters),
        })
    }

    /// The letters, outermost first.
    #[getter]
    fn letters(&self) -> Vec<PyExpr> {
        self.inner
            .letters()
            .iter()
            .cloned()
            .map(PyExpr::from_expr)
            .collect()
    }

    /// Number of letters.
    #[getter]
    fn weight(&self) -> usize {
        self.inner.weight()
    }

    /// Whether the word is empty.
    #[getter]
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Enumerates all interleavings, keeping the multiplicity of equal words.
    fn shuffle(&self, other: &Self) -> Vec<Self> {
        self.inner
            .shuffle(&other.inner)
            .map(|inner| Self { inner })
            .collect()
    }

    /// Decomposes the trailing-zero limit as `(log_power, word, coefficient)` terms.
    fn regularize(&self) -> Vec<RegularizedTerm> {
        regularized_terms(&self.inner, &Expr::integer(1)).collect()
    }

    /// Rescales `G(word; argument)` to `G(word/argument; 1)`.
    fn normalize_to_one(&self, argument: &Bound<'_, PyAny>) -> PyResult<Self> {
        let argument = PyExpr::coerce_expr(argument)?;
        self.inner
            .normalize_to_one(&argument)
            .map(|inner| Self { inner })
            .map_err(symrs_error)
    }

    /// Differentiates in `variable` and returns the resulting linear combination.
    fn differentiate(&self, variable: &Bound<'_, PyAny>) -> PyResult<PyHyperlogExpr> {
        let py = variable.py();
        let variable = PyExpr::coerce_symbol(variable)?;
        py.detach(|| self.inner.derivative(&variable))
            .map(|inner| PyHyperlogExpr { inner })
            .map_err(symrs_error)
    }

    /// Converts to a classical expression when a pattern is recognized, else to `G(...)`.
    fn to_expr(&self, argument: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        let argument = PyExpr::coerce_expr(argument)?;
        Ok(PyExpr::from_expr(self.inner.to_expr(&argument)))
    }

    /// Evaluates the word on the real contour from zero to `point`.
    fn evaluate_real(&self, point: f64) -> PyResult<f64> {
        let weights = real_weights(&self.inner)?;
        let estimate = numeric_evaluate_real(&weights, point).map_err(symrs_error)?;
        real_part(estimate.value)
    }

    /// Evaluates the word on the straight complex contour from zero to `point`.
    fn evaluate_complex(&self, point: Complex64) -> PyResult<Complex64> {
        let weights = complex_weights(&self.inner)?;
        numeric_evaluate_complex(&weights, numeric_complex(point))
            .map(|estimate| python_complex(estimate.value))
            .map_err(symrs_error)
    }

    /// Shuffle product with another word or linear combination.
    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyHyperlogExpr> {
        shuffle_product(&HyperlogExpr::from_word(self.inner.clone()), other)
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        let letters = self
            .inner
            .letters()
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        format!("HyperlogWord([{letters}])")
    }
}

/// An exact linear combination of hyperlogarithm words.
#[pyclass(frozen, name = "HyperlogExpr", module = "symrs.hep")]
#[derive(Clone)]
pub(super) struct PyHyperlogExpr {
    inner: HyperlogExpr,
}

impl PyHyperlogExpr {
    pub(super) fn from_native(inner: HyperlogExpr) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyHyperlogExpr {
    /// Builds an empty combination, a single-word combination, or a term list.
    #[new]
    #[pyo3(signature = (terms = None))]
    fn new(terms: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let mut inner = HyperlogExpr::new();
        let Some(terms) = terms else {
            return Ok(Self { inner });
        };
        if let Ok(word) = terms.cast::<PyHyperlogWord>() {
            return Ok(Self {
                inner: HyperlogExpr::from_word(word.borrow().inner.clone()),
            });
        }
        for item in terms.try_iter()? {
            let (word, coefficient) =
                item?.extract::<(PyRef<'_, PyHyperlogWord>, Bound<'_, PyAny>)>()?;
            let coefficient = PyExpr::coerce_expr(&coefficient)?;
            inner
                .add_term(word.inner.clone(), coefficient)
                .map_err(symrs_error)?;
        }
        Ok(Self { inner })
    }

    /// Builds the single term `1 * G(word; z)`.
    #[staticmethod]
    fn from_word(word: &PyHyperlogWord) -> Self {
        Self {
            inner: HyperlogExpr::from_word(word.inner.clone()),
        }
    }

    /// The `(word, coefficient)` terms in canonical word order.
    #[getter]
    fn terms(&self) -> Vec<(PyHyperlogWord, PyExpr)> {
        self.inner
            .terms()
            .map(|(word, coefficient)| {
                (
                    PyHyperlogWord {
                        inner: word.clone(),
                    },
                    PyExpr::from_expr(coefficient.clone()),
                )
            })
            .collect()
    }

    /// Decomposes the linear combination into `(log_power, word, coefficient)` terms.
    fn regularize(&self) -> Vec<RegularizedTerm> {
        self.inner
            .terms()
            .flat_map(|(word, coefficient)| regularized_terms(word, coefficient))
            .collect()
    }

    /// Rescales each word to endpoint one, leaving its coefficient unchanged.
    fn normalize_to_one(&self, argument: &Bound<'_, PyAny>) -> PyResult<Self> {
        let argument = PyExpr::coerce_expr(argument)?;
        let mut inner = HyperlogExpr::new();
        for (word, coefficient) in self.inner.terms() {
            let word = word.normalize_to_one(&argument).map_err(symrs_error)?;
            inner
                .add_term(word, coefficient.clone())
                .map_err(symrs_error)?;
        }
        Ok(Self { inner })
    }

    /// Differentiates every term in `variable`.
    fn differentiate(&self, variable: &Bound<'_, PyAny>) -> PyResult<Self> {
        let py = variable.py();
        let variable = PyExpr::coerce_symbol(variable)?;
        py.detach(|| self.inner.derivative(&variable))
            .map(|inner| Self { inner })
            .map_err(symrs_error)
    }

    /// Converts every word to a classical or formal expression.
    fn to_expr(&self, argument: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        let argument = PyExpr::coerce_expr(argument)?;
        Ok(PyExpr::from_expr(self.inner.to_expr(&argument)))
    }

    /// Evaluates on the real contour, optionally binding a coefficient symbol to `point`.
    #[pyo3(signature = (point, *, variable = None))]
    fn evaluate_real(&self, point: f64, variable: Option<&Bound<'_, PyAny>>) -> PyResult<f64> {
        let coefficients = CoefficientValues::at_point(variable, point.into())?;
        evaluate_real_expression(&self.inner, point, &coefficients)
    }

    /// Evaluates on the straight complex contour, optionally binding a coefficient symbol.
    #[pyo3(signature = (point, *, variable = None))]
    fn evaluate_complex(
        &self,
        point: Complex64,
        variable: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Complex64> {
        let coefficients = CoefficientValues::at_point(variable, point)?;
        evaluate_complex_expression(&self.inner, numeric_complex(point), &coefficients)
            .map(python_complex)
    }

    /// Shuffle product with another word or linear combination.
    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        shuffle_product(&self.inner, other)
    }

    /// Adds two linear combinations term by term.
    fn __add__(&self, other: &Self) -> PyResult<Self> {
        let mut inner = self.inner.clone();
        for (word, coefficient) in other.inner.terms() {
            inner
                .add_term(word.clone(), coefficient.clone())
                .map_err(symrs_error)?;
        }
        Ok(Self { inner })
    }

    /// Subtracts two linear combinations term by term.
    fn __sub__(&self, other: &Self) -> PyResult<Self> {
        self.inner
            .sub(&other.inner)
            .map(Self::from_native)
            .map_err(symrs_error)
    }

    /// Negates every exact coefficient.
    fn __neg__(&self) -> PyResult<Self> {
        self.inner.neg().map(Self::from_native).map_err(symrs_error)
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner.terms().count() == other.inner.terms().count()
            && self.inner.terms().zip(other.inner.terms()).all(
                |((left_word, left), (right_word, right))| left_word == right_word && left == right,
            )
    }

    fn __repr__(&self) -> String {
        format!("HyperlogExpr(terms={})", self.inner.terms().count())
    }
}

/// Express a moving HyperlogWord at `argument` in a fixed-letter basis at `var`.
///
/// Returns `(word, coefficient, constants)` tuples. Each term is the exact
/// coefficient times the product of the constant Exprs times the new word
/// evaluated at `var`. The identity is on the Euclidean germ at `var -> 0+`,
/// not a continuation across poles.
#[pyfunction]
fn change_fibration_basis(
    py: Python<'_>,
    word: &PyHyperlogWord,
    argument: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
) -> PyResult<Vec<PyFibrationTerm>> {
    let argument = PyExpr::coerce_expr(argument)?;
    let variable = PyExpr::coerce_symbol(var)?;
    py.detach(|| rust_change_fibration_basis(&word.inner, &argument, &variable))
        .map_err(symrs_error)?
        .into_iter()
        .map(|term| {
            Ok((
                PyHyperlogWord { inner: term.word },
                PyExpr::from_expr(term.coefficient.to_expr().map_err(symrs_error)?),
                term.constants.into_iter().map(PyExpr::from_expr).collect(),
            ))
        })
        .collect()
}

/// The finite scalar four-dimensional kite period at Euclidean `rho`.
///
/// `rho` must be positive and both squared masses nonnegative. Exact integers
/// and `fractions.Fraction` values are preferred; floats are converted exactly.
#[pyfunction]
#[pyo3(
    signature = (rho, m1_sq = None, m2_sq = None),
    text_signature = "(rho, m1_sq=0, m2_sq=0)"
)]
fn kite_period(
    py: Python<'_>,
    rho: &Bound<'_, PyAny>,
    m1_sq: Option<&Bound<'_, PyAny>>,
    m2_sq: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyExpr> {
    let rho = exact_rational(rho)?;
    let m1_sq = match m1_sq {
        Some(value) => exact_rational(value)?,
        None => BigRational::zero(),
    };
    let m2_sq = match m2_sq {
        Some(value) => exact_rational(value)?,
        None => BigRational::zero(),
    };
    let result = py
        .detach(|| rust_kite_period(&rho, [&m1_sq, &m2_sq]))
        .map_err(symrs_error)?;
    Ok(PyExpr::from_expr(result))
}

/// Evaluates one real-letter word at many complex points in input order without the GIL.
///
/// By default returns complex values or raises `ValueError` at the first failing index.
/// With `detailed=True`, each point yields `(value, uncertainty, None)` or
/// `(None, None, error_message)`. The binary64 uncertainty is an adaptive
/// estimate, not a certified bound. Cancellation still interrupts the batch.
#[pyfunction]
#[pyo3(signature = (weights, points, *, detailed = false))]
fn evaluate_hyperlog_points_parallel(
    py: Python<'_>,
    weights: Vec<f64>,
    points: Vec<Complex64>,
    detailed: bool,
) -> PyResult<Bound<'_, PyList>> {
    let points = points.into_iter().map(numeric_complex).collect::<Vec<_>>();
    let results =
        crate::support::cancel::run_detach(py, || Ok(evaluate_points_parallel(&weights, &points)))?;
    let rows = PyList::empty(py);
    for (index, result) in results.into_iter().enumerate() {
        match result {
            Ok(estimate) if detailed => rows.append((
                python_complex(estimate.value),
                estimate.uncertainty,
                py.None(),
            ))?,
            Ok(estimate) => rows.append(python_complex(estimate.value))?,
            Err(NumericError::Cancelled(reason)) => return Err(symrs_error(reason)),
            Err(error) if detailed => {
                rows.append((py.None(), py.None(), format!("{error} at point {index}")))?
            }
            Err(error) => return Err(symrs_error(format!("{error} at point {index}"))),
        }
    }
    Ok(rows)
}

/// Evaluates the principal polylogarithm `Li_weight(z)` for weights one through four.
/// For real `z > 1`, returns the limit from the lower half-plane.
#[pyfunction]
#[pyo3(signature = (weight, z))]
fn polylog(py: Python<'_>, weight: u32, z: Complex64) -> PyResult<Complex64> {
    let point = numeric_complex(z);
    py.detach(move || numeric_polylog(weight, point))
        .map(|estimate| python_complex(estimate.value))
        .map_err(symrs_error)
}

/// Evaluates the Riemann zeta function at real `s >= 0`, excluding the pole at one.
#[pyfunction]
#[pyo3(signature = (s))]
fn zeta_real(py: Python<'_>, s: f64) -> PyResult<f64> {
    py.detach(move || numeric_zeta_real(s))
        .map(|estimate| estimate.value.re)
        .map_err(symrs_error)
}

type PyFibrationTerm = (PyHyperlogWord, PyExpr, Vec<PyExpr>);

fn read_polynomial(value: &Bound<'_, PyAny>) -> PyResult<Polynomial> {
    if let Ok(polynomial) = value.cast::<PyPolynomial>() {
        return Ok(polynomial.get().as_polynomial().clone());
    }
    let expression = PyExpr::coerce_expr(value)?;
    value
        .py()
        .detach(|| Polynomial::from_expr(&expression).map_err(symrs_error))
}

type RegularizedTerm = (usize, PyHyperlogWord, PyExpr);

fn regularized_terms<'a>(
    word: &'a HyperlogWord,
    coefficient: &'a Expr,
) -> impl Iterator<Item = RegularizedTerm> + 'a {
    word.regularize().into_iter().map(move |term| {
        (
            term.log_power(),
            PyHyperlogWord {
                inner: term.word().clone(),
            },
            PyExpr::from_expr(Expr::mul([coefficient.clone(), term.coefficient().clone()])),
        )
    })
}

fn shuffle_product(left: &HyperlogExpr, other: &Bound<'_, PyAny>) -> PyResult<PyHyperlogExpr> {
    let inner = if let Ok(word) = other.cast::<PyHyperlogWord>() {
        left.shuffle(&HyperlogExpr::from_word(word.borrow().inner.clone()))
    } else if let Ok(expression) = other.cast::<PyHyperlogExpr>() {
        left.shuffle(&expression.borrow().inner)
    } else {
        return Err(PyTypeError::new_err(
            "expected HyperlogWord or HyperlogExpr",
        ));
    };
    inner
        .map(|inner| PyHyperlogExpr { inner })
        .map_err(symrs_error)
}

fn python_complex(value: NumericComplex) -> Complex64 {
    Complex64::new(value.re, value.im)
}

fn numeric_complex(value: Complex64) -> NumericComplex {
    NumericComplex::new(value.re, value.im)
}

fn required_constant(expression: &Expr, role: &str) -> PyResult<NumericComplex> {
    let evaluated = (|| {
        if expression.as_rational().is_some() {
            return real_component(expression).map(NumericComplex::from_real);
        }
        Ok(NumericComplex::new(
            real_component(&symrs::simplification::complex_re(expression, None))?,
            real_component(&symrs::simplification::complex_im(expression, None))?,
        ))
    })();
    evaluated.map_err(|error: PyErr| {
        PyValueError::new_err(format!(
            "hyperlogarithm {role} is not a finite numeric constant: {expression}: {error}"
        ))
    })
}

fn real_component(expression: &Expr) -> PyResult<f64> {
    let value = if expression.domain_conditions().is_empty()
        && let Some(rational) = expression.as_rational()
    {
        rational.to_f64()
    } else {
        symrs::math::evaluate_real(expression, &BTreeMap::new(), default_precision())
            .map_err(symrs_error)?
            .to_f64()
    };
    finite_float(value)
}

fn finite_float(value: Option<f64>) -> PyResult<f64> {
    value
        .filter(|value| value.is_finite())
        .ok_or_else(|| PyValueError::new_err("value is not representable as a finite float"))
}

fn real_constant(expression: &Expr, role: &str) -> PyResult<f64> {
    let value = required_constant(expression, role)?;
    if value.im != 0.0 {
        return Err(PyValueError::new_err(format!(
            "hyperlogarithm {role} is not real: {expression}"
        )));
    }
    Ok(value.re)
}

fn real_weights(word: &HyperlogWord) -> PyResult<Vec<f64>> {
    word.letters()
        .iter()
        .map(|letter| real_constant(letter, "letter"))
        .collect()
}

fn complex_weights(word: &HyperlogWord) -> PyResult<Vec<NumericComplex>> {
    word.letters()
        .iter()
        .map(|letter| required_constant(letter, "letter"))
        .collect()
}

fn real_part(value: NumericComplex) -> PyResult<f64> {
    if value.im.abs() > 1.0e-9 * (1.0 + value.re.abs()) {
        return Err(PyValueError::new_err(
            "hyperlogarithm has no real value at this point; use evaluate_complex",
        ));
    }
    Ok(value.re)
}

fn evaluate_real_expression(
    inner: &HyperlogExpr,
    point: f64,
    coefficients: &CoefficientValues,
) -> PyResult<f64> {
    let mut total = NumericComplex::ZERO;
    for (word, coefficient) in inner.terms() {
        let coefficient = coefficients.evaluate(coefficient)?;
        let weights = real_weights(word)?;
        let estimate = numeric_evaluate_real(&weights, point).map_err(symrs_error)?;
        total += estimate.value * coefficient;
    }
    real_part(total)
}

fn evaluate_complex_expression(
    inner: &HyperlogExpr,
    point: NumericComplex,
    coefficients: &CoefficientValues,
) -> PyResult<NumericComplex> {
    let mut total = NumericComplex::ZERO;
    for (word, coefficient) in inner.terms() {
        let coefficient = coefficients.evaluate(coefficient)?;
        let weights = complex_weights(word)?;
        let estimate = numeric_evaluate_complex(&weights, point).map_err(symrs_error)?;
        total += estimate.value * coefficient;
    }
    Ok(total)
}

struct CoefficientValues {
    precision: BinaryPrecision,
    bindings: BTreeMap<Symbol, HighPrecisionComplex>,
}

impl CoefficientValues {
    fn at_point(variable: Option<&Bound<'_, PyAny>>, point: Complex64) -> PyResult<Self> {
        // Exact endpoint inputs, including subnormal binary64 values, keep domain checks exact.
        let precision = BinaryPrecision::new(1074).map_err(symrs_error)?;
        let mut bindings = BTreeMap::new();
        if let Some(variable) = variable {
            let symbol = PyExpr::coerce_symbol(variable)?;
            let real = HighPrecisionReal::from_f64(point.re, precision).map_err(symrs_error)?;
            let imaginary =
                HighPrecisionReal::from_f64(point.im, precision).map_err(symrs_error)?;
            let value = HighPrecisionComplex::new(real, imaginary).map_err(symrs_error)?;
            bindings.insert(symbol, value);
        }
        Ok(Self {
            precision,
            bindings,
        })
    }

    fn evaluate(&self, coefficient: &Expr) -> PyResult<NumericComplex> {
        if coefficient.domain_conditions().is_empty()
            && let Some(rational) = coefficient.as_rational()
        {
            return finite_float(rational.to_f64()).map(NumericComplex::from_real);
        }
        let value = symrs::math::evaluate_complex(coefficient, &self.bindings, self.precision)
            .map_err(symrs_error)?;
        Ok(NumericComplex::new(
            finite_float(value.real().to_f64())?,
            finite_float(value.imaginary().to_f64())?,
        ))
    }
}

fn exact_rational(value: &Bound<'_, PyAny>) -> PyResult<BigRational> {
    if value.is_instance_of::<PyFloat>() {
        let float = value.extract::<f64>()?;
        return BigRational::from_float(float)
            .ok_or_else(|| PyValueError::new_err("expected a finite number"));
    }
    PyExpr::coerce_rational(value)
}

/// An ordered tensor of monic irreducible polynomial factors over the rationals.
#[pyclass(frozen, eq, hash, name = "SymbolWord", module = "symrs.hep")]
#[derive(Eq, Hash, PartialEq)]
struct PySymbolWord(SymbolWord);

#[pymethods]
impl PySymbolWord {
    /// Constructs a word from irreducible factors, up to rational units.
    #[new]
    fn new(py: Python<'_>, factors: &Bound<'_, PyAny>) -> PyResult<Self> {
        let factors = read_entries(factors)?;
        py.detach(|| SymbolWord::new(factors))
            .map(Self)
            .map_err(symrs_error)
    }

    /// The canonical polynomial factors as expressions in tensor order.
    #[getter]
    fn factors(&self, py: Python<'_>) -> Vec<PyExpr> {
        py.detach(|| {
            self.0
                .factors()
                .map(|factor| PyExpr::from_expr(factor.to_expr()))
                .collect()
        })
    }

    /// The number of tensor slots.
    #[getter]
    fn weight(&self) -> usize {
        self.0.weight()
    }
}

/// An exact rational linear combination of tensor words.
#[pyclass(frozen, eq, name = "SymbolExpr", module = "symrs.hep")]
#[derive(Eq, PartialEq)]
struct PySymbolExpr(SymbolExpr);

#[pymethods]
impl PySymbolExpr {
    /// Builds the zero symbol or combines `(SymbolWord, rational)` terms.
    #[new]
    #[pyo3(signature = (terms = None))]
    fn new(py: Python<'_>, terms: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let Some(terms) = terms else {
            return Ok(Self(SymbolExpr::new()));
        };
        let terms = terms
            .try_iter()?
            .map(|term| {
                let (word, coeff) =
                    term?.extract::<(PyRef<'_, PySymbolWord>, Bound<'_, PyAny>)>()?;
                Ok((word.0.clone(), PyExpr::coerce_rational(&coeff)?))
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(py.detach(|| {
            let mut symbol = SymbolExpr::new();
            for (word, coefficient) in terms {
                symbol.add_term(word, coefficient);
            }
            Self(symbol)
        }))
    }

    /// Expands a tensor of nonzero rational functions into canonical words.
    #[staticmethod]
    fn from_tensor(py: Python<'_>, letters: &Bound<'_, PyAny>) -> PyResult<Self> {
        let letters = read_entries(letters)?;
        py.detach(|| SymbolExpr::from_tensor(letters))
            .map(Self)
            .map_err(symrs_error)
    }

    /// The `(word, Fraction)` terms in canonical word order.
    fn terms(&self, py: Python<'_>) -> PyResult<Vec<(PySymbolWord, Py<PyAny>)>> {
        self.0
            .terms()
            .map(|(word, coefficient)| Ok((PySymbolWord(word.clone()), fraction(py, coefficient)?)))
            .collect()
    }

    /// Whether this symbol has no nonzero terms.
    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }

    /// Multiplies symbols by shuffling their words with multiplicities.
    fn shuffle(&self, py: Python<'_>, other: &Self) -> Self {
        Self(py.detach(|| self.0.shuffle(&other.0)))
    }

    /// Adds two symbols term by term.
    fn __add__(&self, py: Python<'_>, other: &Self) -> Self {
        py.detach(|| {
            let mut symbol = self.0.clone();
            for (word, coefficient) in other.0.terms() {
                symbol.add_term(word.clone(), coefficient.clone());
            }
            Self(symbol)
        })
    }

    /// Multiplies two symbols by shuffle.
    fn __mul__(&self, py: Python<'_>, other: &Self) -> Self {
        self.shuffle(py, other)
    }

    /// Checks the adjacent dlog-wedge equations; unlisted variables are held constant.
    fn is_integrable(&self, py: Python<'_>, variables: &Bound<'_, PyAny>) -> PyResult<bool> {
        let variables = PyExpr::coerce_symbols(variables)?;
        py.detach(|| self.0.is_integrable(&variables))
            .map_err(symrs_error)
    }

    /// Whether the first slots are canonical factors of the allowed rational entries.
    fn first_entries_allowed(&self, py: Python<'_>, allowed: &Bound<'_, PyAny>) -> PyResult<bool> {
        let allowed = read_entries(allowed)?;
        py.detach(|| self.0.first_entries_allowed(&allowed))
            .map_err(symrs_error)
    }

    /// Splits the tensor words at every boundary, including the unit splits.
    fn deconcatenate(&self, py: Python<'_>) -> PySymbolCoproduct {
        PySymbolCoproduct(py.detach(|| self.0.deconcatenate()))
    }
}

/// The deconcatenation coproduct of a symbol, not that of the underlying integral.
#[pyclass(frozen, eq, name = "SymbolCoproduct", module = "symrs.hep")]
#[derive(Eq, PartialEq)]
struct PySymbolCoproduct(SymbolCoproduct);

#[pymethods]
impl PySymbolCoproduct {
    /// The `(left_word, right_word, Fraction)` terms in canonical order.
    fn terms(&self, py: Python<'_>) -> PyResult<Vec<PySymbolCoproductTerm>> {
        self.0
            .terms()
            .map(|((left, right), coefficient)| {
                Ok((
                    PySymbolWord(left.clone()),
                    PySymbolWord(right.clone()),
                    fraction(py, coefficient)?,
                ))
            })
            .collect()
    }

    /// Keeps only terms with the requested weights.
    fn project(&self, py: Python<'_>, left_weight: usize, right_weight: usize) -> Self {
        Self(py.detach(|| self.0.project(left_weight, right_weight)))
    }
}

/// A formal rational linear combination of pairs of iterated-integral factors.
#[pyclass(frozen, eq, name = "GoncharovCoproduct", module = "symrs.hep")]
#[derive(Eq, PartialEq)]
struct PyGoncharovCoproduct(GoncharovCoproduct);

#[pymethods]
impl PyGoncharovCoproduct {
    /// The `(left, right, Fraction)` terms. Each integral is `(start, letters, end)`
    /// in Chen order, nearest the start first. The left unit is `None`; the right
    /// factor is a list of integrals in product order, with `[]` for the unit.
    fn terms(&self, py: Python<'_>) -> PyResult<Vec<PyGoncharovCoproductTerm>> {
        self.0
            .terms()
            .map(|(term, coefficient)| {
                Ok((
                    term.left().map(python_integral),
                    term.right().iter().map(python_integral).collect(),
                    fraction(py, coefficient)?,
                ))
            })
            .collect()
    }

    /// Keeps only terms with the requested left-integral and right-product weights.
    fn project(&self, py: Python<'_>, left_weight: usize, right_weight: usize) -> Self {
        Self(py.detach(|| self.0.project(left_weight, right_weight)))
    }
}

/// Computes the exact symbol of `Li_weight(argument)` for positive `weight`.
#[pyfunction]
fn classical_polylog_symbol(
    py: Python<'_>,
    weight: usize,
    argument: &Bound<'_, PyAny>,
) -> PyResult<PySymbolExpr> {
    let argument = PyExpr::coerce_expr(argument)?;
    py.detach(|| rust_classical_polylog_symbol(weight, &argument))
        .map(PySymbolExpr)
        .map_err(symrs_error)
}

#[pymethods]
impl PyHyperlogWord {
    /// Extracts the exact tensor symbol at `argument`.
    fn symbol(&self, py: Python<'_>, argument: &Bound<'_, PyAny>) -> PyResult<PySymbolExpr> {
        let argument = PyExpr::coerce_expr(argument)?;
        py.detach(|| self.inner.symbol(&argument))
            .map(PySymbolExpr)
            .map_err(symrs_error)
    }

    /// Enumerates the formal subsequence coproduct at `argument`, including unit splits.
    /// This enumerates `2**weight` subsets before combining equal terms.
    fn coproduct(
        &self,
        py: Python<'_>,
        argument: &Bound<'_, PyAny>,
    ) -> PyResult<PyGoncharovCoproduct> {
        let argument = PyExpr::coerce_expr(argument)?;
        Ok(PyGoncharovCoproduct(
            py.detach(|| self.inner.coproduct(&argument)),
        ))
    }
}

#[pymethods]
impl PyHyperlogExpr {
    /// Extracts the exact tensor symbol by rational linearity at `argument`.
    fn symbol(&self, py: Python<'_>, argument: &Bound<'_, PyAny>) -> PyResult<PySymbolExpr> {
        let argument = PyExpr::coerce_expr(argument)?;
        py.detach(|| self.inner.symbol(&argument))
            .map(PySymbolExpr)
            .map_err(symrs_error)
    }

    /// Computes the formal coproduct by rational linearity at `argument`.
    /// Each word of weight `w` contributes `2**w` subsets before collection.
    fn coproduct(
        &self,
        py: Python<'_>,
        argument: &Bound<'_, PyAny>,
    ) -> PyResult<PyGoncharovCoproduct> {
        let argument = PyExpr::coerce_expr(argument)?;
        py.detach(|| self.inner.coproduct(&argument))
            .map(PyGoncharovCoproduct)
            .map_err(symrs_error)
    }
}

type PySymbolCoproductTerm = (PySymbolWord, PySymbolWord, Py<PyAny>);
type PyIteratedIntegral = (PyExpr, Vec<PyExpr>, PyExpr);
type PyGoncharovCoproductTerm = (
    Option<PyIteratedIntegral>,
    Vec<PyIteratedIntegral>,
    Py<PyAny>,
);

fn read_entries(entries: &Bound<'_, PyAny>) -> PyResult<Vec<Expr>> {
    entries
        .try_iter()?
        .map(|entry| PyExpr::coerce_expr(&entry?))
        .collect()
}

fn python_integral(integral: &IteratedIntegral) -> PyIteratedIntegral {
    (
        PyExpr::from_expr(integral.start().clone()),
        integral
            .letters()
            .iter()
            .cloned()
            .map(PyExpr::from_expr)
            .collect(),
        PyExpr::from_expr(integral.end().clone()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::types::PyDict;

    #[test]
    fn python_subtraction_and_negation_agree() -> PyResult<()> {
        Python::initialize();
        Python::attach(|py| {
            let class = py.get_type::<PyHyperlogExpr>();
            let zero = class.call0()?;
            let word = py.get_type::<PyHyperlogWord>().call1((vec![0_i64],))?;
            let expression = class.call1((word,))?;
            let negative = expression.call_method0("__neg__")?;
            assert!(negative.eq(zero.call_method1("__sub__", (&expression,))?)?);
            assert!(zero.eq(expression.call_method1("__sub__", (&expression,))?)?);
            assert!(expression.eq(negative.call_method0("__neg__")?)?);
            Ok(())
        })
    }

    #[test]
    fn detailed_points_keep_successes_around_distinct_failures() -> PyResult<()> {
        type Row = (Option<Complex64>, Option<f64>, Option<String>);

        Python::initialize();
        Python::attach(|py| {
            let evaluate = wrap_pyfunction!(evaluate_hyperlog_points_parallel, py)?;
            let values = evaluate
                .call1((vec![0.5], vec![0.25, 0.4]))?
                .extract::<Vec<Complex64>>()?;
            assert_eq!(values.len(), 2);
            let points = vec![0.25, 0.75, 0.4, f64::NAN, 0.0];
            let error = evaluate.call1((vec![0.5], points.clone())).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
            assert!(error.to_string().contains("point 1"));

            let kwargs = PyDict::new(py);
            kwargs.set_item("detailed", true)?;
            let rows = evaluate.call((vec![0.5], points), Some(&kwargs))?;
            let rows = rows.extract::<Vec<Row>>()?;
            assert_eq!(rows.len(), 5);
            assert_eq!(rows[0].0, Some(values[0]));
            assert_eq!(rows[2].0, Some(values[1]));
            for (index, point) in [(0, 0.25), (2, 0.4), (4, 0.0)] {
                let estimate = numeric_evaluate_real(&[0.5], point).unwrap();
                assert_eq!(
                    rows[index],
                    (
                        Some(python_complex(estimate.value)),
                        Some(estimate.uncertainty),
                        None
                    )
                );
            }
            for (index, reason) in [(1, "inside the integration contour"), (3, "not finite")] {
                let (value, uncertainty, error) = &rows[index];
                assert!(value.is_none() && uncertainty.is_none());
                let message = error.as_ref().unwrap();
                assert!(message.contains(reason) && message.contains(&format!("point {index}")));
            }
            Ok(())
        })
    }
}
