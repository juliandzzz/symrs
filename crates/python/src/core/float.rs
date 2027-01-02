//! Exact decimal values and high-precision evaluation entry points.

use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyComplex, PyTuple};
use symrs::math::numeric::eval_engine::numeric::{self, FloatOutcome};
use symrs::math::{BinaryPrecision, MAX_BINARY_PRECISION_BITS};
use symrs::{Expr, ExprView};

use crate::core::PyExpr;
use crate::core::programming::rewrite_nodes;
use crate::core::symbols::Hook;
use crate::support::{fraction, rational_value, symrs_error};

const DISPLAY_DIGITS: usize = 24;
const GUARD_BITS: u32 = 64;
const MAX_DECIMAL_DIGITS: u32 =
    ((MAX_BINARY_PRECISION_BITS - GUARD_BITS) as f64 / std::f64::consts::LOG2_10) as u32;

/// An exact rational displayed as a high-precision decimal.
#[pyclass(frozen, name = "Float", module = "symrs")]
#[derive(Clone, Debug)]
pub struct PyFloat {
    pub(crate) value: BigRational,
    pub(crate) digits: Option<u32>,
}

impl PyFloat {
    pub(crate) fn from_rational(value: BigRational) -> Self {
        Self {
            value,
            digits: None,
        }
    }

    pub(crate) fn with_digits(value: BigRational, digits: Option<u32>) -> Self {
        Self { value, digits }
    }

    pub(crate) fn coerce(value: &Bound<'_, PyAny>) -> PyResult<BigRational> {
        if let Ok(other) = value.cast::<PyFloat>() {
            return Ok(other.borrow().value.clone());
        }
        if let Ok(integer) = value.extract::<BigInt>() {
            return Ok(BigRational::from_integer(integer));
        }
        if let Ok(text) = value.extract::<String>() {
            return parse_decimal(&text);
        }
        if let Some(rational) = rational_value(value)? {
            return Ok(rational);
        }
        if let Ok(ratio) = value.call_method0("as_integer_ratio") {
            let numerator: BigInt = ratio.get_item(0)?.extract()?;
            let denominator: BigInt = ratio.get_item(1)?.extract()?;
            if denominator.is_zero() {
                return Err(PyValueError::new_err("denominator must be nonzero"));
            }
            return Ok(BigRational::new(numerator, denominator));
        }
        if let Ok(float) = value.extract::<f64>() {
            return BigRational::from_float(float)
                .ok_or_else(|| PyValueError::new_err("float must be finite"));
        }
        Err(PyTypeError::new_err(
            "expected symrs.Float, int, float, str, Decimal, or Fraction",
        ))
    }
}

pub(crate) fn parse_decimal(text: &str) -> PyResult<BigRational> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(PyValueError::new_err("empty decimal string"));
    }
    let (mantissa, exponent) = match trimmed.find(['e', 'E']) {
        Some(index) => {
            let exponent: i64 = trimmed[index + 1..]
                .parse()
                .map_err(|_| PyValueError::new_err(format!("invalid decimal exponent: {text}")))?;
            (&trimmed[..index], exponent)
        }
        None => (trimmed, 0),
    };
    let (negative, mantissa) = match mantissa.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, mantissa.strip_prefix('+').unwrap_or(mantissa)),
    };
    let (integer, fraction) = match mantissa.split_once('.') {
        Some((integer, fraction)) => (integer, fraction),
        None => (mantissa, ""),
    };
    if integer.is_empty() && fraction.is_empty() {
        return Err(PyValueError::new_err(format!(
            "invalid decimal string: {text}"
        )));
    }
    let digits = format!("{integer}{fraction}");
    let mut numerator: BigInt = digits
        .parse()
        .map_err(|_| PyValueError::new_err(format!("invalid decimal string: {text}")))?;
    let scale = i64::try_from(fraction.len()).expect("string length is at most isize::MAX");
    let limit = symrs::ExprIoLimits::untrusted().max_integer_digits as u64;
    let shift = exponent
        .checked_sub(scale)
        .filter(|shift| shift.unsigned_abs() <= limit)
        .ok_or_else(|| {
            PyValueError::new_err("decimal exponent exceeds the expression digit limit")
        })?;
    let power =
        BigInt::from(10).pow(u32::try_from(shift.unsigned_abs()).expect("digit limit fits u32"));
    let denominator = if shift < 0 {
        power
    } else {
        numerator *= power;
        BigInt::one()
    };
    if negative {
        numerator = -numerator;
    }
    Ok(BigRational::new(numerator, denominator))
}

pub(crate) fn decimal_string(value: &BigRational, significant: usize) -> String {
    if value.denom().is_one() {
        return value.numer().to_string();
    }
    let negative = value.is_negative();
    let numerator = value.numer().abs();
    let denominator = value.denom();
    let integer = &numerator / denominator;
    let mut remainder = &numerator % denominator;
    let mut fraction = String::new();
    while !remainder.is_zero() && fraction.len() < significant {
        remainder *= 10;
        let digit = &remainder / denominator;
        remainder %= denominator;
        fraction.push_str(&digit.to_string());
    }
    while fraction.ends_with('0') {
        fraction.pop();
    }
    let sign = if negative { "-" } else { "" };
    if fraction.is_empty() {
        format!("{sign}{integer}")
    } else {
        format!("{sign}{integer}.{fraction}")
    }
}

pub(crate) fn precision_for_digits(decimal_digits: u32) -> PyResult<BinaryPrecision> {
    if decimal_digits == 0 || decimal_digits > MAX_DECIMAL_DIGITS {
        return Err(PyValueError::new_err(format!(
            "decimal digits must be between 1 and {MAX_DECIMAL_DIGITS}"
        )));
    }
    let bits = (f64::from(decimal_digits) * std::f64::consts::LOG2_10).ceil() as u32 + GUARD_BITS;
    BinaryPrecision::new(bits).map_err(symrs_error)
}

enum DecimalInput {
    Expression(Expr),
    Parts(BigRational, BigRational),
}

fn decimal_input(value: &Bound<'_, PyAny>) -> PyResult<DecimalInput> {
    if let Ok(expr) = value.cast::<PyExpr>() {
        return Ok(DecimalInput::Expression(expr.borrow().inner.clone()));
    }
    let (real, imag) = if let Ok(number) = value.cast::<PyComplexFloat>() {
        number.borrow().parts()
    } else if value.is_instance_of::<PyComplex>() {
        (
            PyFloat::coerce(&value.getattr("real")?)?,
            PyFloat::coerce(&value.getattr("imag")?)?,
        )
    } else {
        (PyFloat::coerce(value)?, BigRational::zero())
    };
    Ok(DecimalInput::Parts(real, imag))
}

fn optional_component(value: &Bound<'_, PyAny>) -> PyResult<Option<DecimalInput>> {
    (!value.is_none()).then(|| decimal_input(value)).transpose()
}

impl DecimalInput {
    fn parts(self, py: Python<'_>, digits: u32) -> PyResult<(BigRational, BigRational)> {
        match self {
            Self::Parts(real, imag) => {
                precision_for_digits(digits)?;
                Ok((real, imag))
            }
            Self::Expression(expr) => match to_float(py, &expr, digits)? {
                FloatOutcome::Value(number) => number
                    .into_decimal_complex()
                    .map_err(|error| PyValueError::new_err(error.message())),
                FloatOutcome::Symbolic => Err(PyValueError::new_err(
                    "expression contains free variables; use evalf() for constant folding",
                )),
            },
        }
    }

    fn real(self, py: Python<'_>, digits: u32) -> PyResult<BigRational> {
        let (real, imaginary) = self.parts(py, digits)?;
        if !imaginary.is_zero() {
            return Err(PyValueError::new_err(
                "non-real complex number; use ComplexFloat()",
            ));
        }
        Ok(real)
    }
}

#[pymethods]
impl PyFloat {
    #[new]
    #[pyo3(signature = (value, decimal_digits = 16))]
    fn new(
        py: Python<'_>,
        #[pyo3(from_py_with = decimal_input)] value: DecimalInput,
        decimal_digits: u32,
    ) -> PyResult<Self> {
        let real = value.real(py, decimal_digits)?;
        Ok(Self::with_digits(real, Some(decimal_digits)))
    }

    /// Decimal precision requested at construction, when one was supplied.
    #[getter]
    fn decimal_digits(&self) -> Option<u32> {
        self.digits
    }

    /// Exact numerator of the stored rational value.
    #[getter]
    fn numerator(&self) -> BigInt {
        self.value.numer().clone()
    }

    /// Exact denominator of the stored rational value.
    #[getter]
    fn denominator(&self) -> BigInt {
        self.value.denom().clone()
    }

    /// Return the exact stored value as a `fractions.Fraction`.
    fn as_rational(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.value)
    }

    /// Renders the value with at most `digits` significant decimal digits.
    #[pyo3(signature = (digits = DISPLAY_DIGITS))]
    fn decimal(&self, digits: usize) -> String {
        decimal_string(&self.value, digits)
    }

    fn __float__(&self) -> f64 {
        self.value.to_f64().unwrap_or(f64::NAN)
    }

    fn __str__(&self) -> String {
        let digits = self.digits.map_or(DISPLAY_DIGITS, |digits| {
            usize::try_from(digits).unwrap_or(DISPLAY_DIGITS)
        });
        decimal_string(&self.value, digits)
    }

    fn __format__(&self, format_spec: &str) -> PyResult<String> {
        super::float_format::format_rational(&self.value, format_spec, &self.__str__())
    }

    fn _repr_latex_(&self) -> String {
        super::latex::inline_math(&self.__str__())
    }

    fn __repr__(&self) -> String {
        format!("Float({})", self.__str__())
    }

    fn __hash__(&self) -> isize {
        use std::hash::{DefaultHasher, Hash, Hasher};
        let mut hasher = DefaultHasher::new();
        self.value.hash(&mut hasher);
        hasher.finish() as isize
    }

    fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: CompareOp) -> PyResult<bool> {
        let right = Self::coerce(other)?;
        Ok(match op {
            CompareOp::Eq => self.value == right,
            CompareOp::Ne => self.value != right,
            CompareOp::Lt => self.value < right,
            CompareOp::Le => self.value <= right,
            CompareOp::Gt => self.value > right,
            CompareOp::Ge => self.value >= right,
        })
    }

    fn __neg__(&self) -> Self {
        Self::from_rational(-self.value.clone())
    }

    fn __abs__(&self) -> Self {
        Self::from_rational(self.value.abs())
    }

    fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::from_rational(&self.value + Self::coerce(other)?))
    }

    fn __radd__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::from_rational(Self::coerce(other)? + &self.value))
    }

    fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::from_rational(&self.value - Self::coerce(other)?))
    }

    fn __rsub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::from_rational(Self::coerce(other)? - &self.value))
    }

    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::from_rational(&self.value * Self::coerce(other)?))
    }

    fn __rmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::from_rational(Self::coerce(other)? * &self.value))
    }

    fn __truediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let divisor = Self::coerce(other)?;
        if divisor.is_zero() {
            return Err(PyValueError::new_err("division by zero"));
        }
        Ok(Self::from_rational(&self.value / divisor))
    }

    fn __rtruediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        if self.value.is_zero() {
            return Err(PyValueError::new_err("division by zero"));
        }
        Ok(Self::from_rational(Self::coerce(other)? / &self.value))
    }

    fn __pow__(&self, exponent: i32, modulo: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        if modulo.is_some() {
            return Err(PyTypeError::new_err(
                "modular exponentiation is not supported",
            ));
        }
        if exponent < 0 && self.value.is_zero() {
            return Err(PyValueError::new_err(
                "zero cannot be raised to a negative power",
            ));
        }
        Ok(Self::from_rational(self.value.pow(exponent)))
    }
}

/// An arbitrary-precision complex number stored as exact rational parts.
#[pyclass(frozen, name = "ComplexFloat", module = "symrs")]
#[derive(Clone, Debug)]
pub struct PyComplexFloat {
    pub(crate) real: BigRational,
    pub(crate) imaginary: BigRational,
    pub(crate) digits: Option<u32>,
}

impl PyComplexFloat {
    pub(crate) fn new(real: BigRational, imaginary: BigRational) -> Self {
        Self {
            real,
            imaginary,
            digits: None,
        }
    }

    pub(crate) fn with_digits(
        real: BigRational,
        imaginary: BigRational,
        digits: Option<u32>,
    ) -> Self {
        Self {
            real,
            imaginary,
            digits,
        }
    }

    pub(crate) fn parts(&self) -> (BigRational, BigRational) {
        (self.real.clone(), self.imaginary.clone())
    }

    fn coerce(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(other) = value.cast::<PyComplexFloat>() {
            return Ok(other.borrow().clone());
        }
        if let Ok(real) = value.extract::<f64>() {
            return Ok(Self::new(
                BigRational::from_float(real)
                    .ok_or_else(|| PyValueError::new_err("value must be finite"))?,
                BigRational::zero(),
            ));
        }
        let real = value.getattr("real")?.extract::<f64>()?;
        let imaginary = value.getattr("imag")?.extract::<f64>()?;
        Ok(Self::new(
            BigRational::from_float(real)
                .ok_or_else(|| PyValueError::new_err("real part must be finite"))?,
            BigRational::from_float(imaginary)
                .ok_or_else(|| PyValueError::new_err("imaginary part must be finite"))?,
        ))
    }

    fn pow_unsigned(&self, exponent: u32) -> Self {
        let mut result = Self::new(BigRational::one(), BigRational::zero());
        let mut square = self.clone();
        let mut remaining = exponent;
        while remaining > 0 {
            if remaining & 1 == 1 {
                result = result.multiply_exact(&square);
            }
            remaining >>= 1;
            if remaining > 0 {
                square = square.multiply_exact(&square);
            }
        }
        result
    }

    fn multiply_exact(&self, other: &Self) -> Self {
        Self::new(
            &self.real * &other.real - &self.imaginary * &other.imaginary,
            &self.real * &other.imaginary + &self.imaginary * &other.real,
        )
    }
}

#[pymethods]
impl PyComplexFloat {
    #[new]
    #[pyo3(signature = (value, decimal_digits = 16, *, imag = None))]
    fn py_new(
        py: Python<'_>,
        #[pyo3(from_py_with = decimal_input)] value: DecimalInput,
        decimal_digits: u32,
        #[pyo3(from_py_with = optional_component)] imag: Option<DecimalInput>,
    ) -> PyResult<Self> {
        let (real, imaginary) = match imag {
            Some(imag) => (
                value.real(py, decimal_digits)?,
                imag.real(py, decimal_digits)?,
            ),
            None => value.parts(py, decimal_digits)?,
        };
        Ok(Self::with_digits(real, imaginary, Some(decimal_digits)))
    }

    /// Exact real part.
    #[getter]
    fn real(&self) -> PyFloat {
        PyFloat::with_digits(self.real.clone(), self.digits)
    }

    /// Exact imaginary part.
    #[getter]
    fn imag(&self) -> PyFloat {
        PyFloat::with_digits(self.imaginary.clone(), self.digits)
    }

    /// Requested decimal precision, when one was supplied.
    #[getter]
    fn decimal_digits(&self) -> Option<u32> {
        self.digits
    }

    fn __complex__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(pyo3::types::PyComplex::from_doubles(
            py,
            self.real.to_f64().unwrap_or(f64::NAN),
            self.imaginary.to_f64().unwrap_or(f64::NAN),
        )
        .into_any()
        .unbind())
    }

    fn __str__(&self) -> String {
        let digits = self.digits.map_or(DISPLAY_DIGITS, |digits| {
            usize::try_from(digits).unwrap_or(DISPLAY_DIGITS)
        });
        let imaginary = decimal_string(&self.imaginary, digits);
        let sign = if self.imaginary.is_negative() {
            ""
        } else {
            "+"
        };
        format!("{}{sign}{imaginary}j", decimal_string(&self.real, digits))
    }

    fn _repr_latex_(&self) -> String {
        let re = self.real().__str__();
        let im = self.imag().__str__();
        let sign = if self.imaginary.is_negative() {
            ""
        } else {
            "+"
        };
        super::latex::inline_math(&format!(r"{re}{sign}{im}\,\mathrm{{i}}"))
    }

    fn __repr__(&self) -> String {
        format!("ComplexFloat({})", self.__str__())
    }

    fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: CompareOp) -> bool {
        let equal = match Self::coerce(other) {
            Ok(other) => self.real == other.real && self.imaginary == other.imaginary,
            Err(_) => false,
        };
        match op {
            CompareOp::Eq => equal,
            CompareOp::Ne => !equal,
            _ => false,
        }
    }

    fn __neg__(&self) -> Self {
        Self::new(-self.real.clone(), -self.imaginary.clone())
    }

    fn __abs__(&self) -> PyFloat {
        let squared = &self.real * &self.real + &self.imaginary * &self.imaginary;
        let approximate = |value: &BigRational| value.to_f64().unwrap_or(f64::NAN);
        let magnitude = match (squared.numer().sqrt(), squared.denom().sqrt()) {
            (numerator, denominator)
                if &numerator * &numerator == *squared.numer()
                    && &denominator * &denominator == *squared.denom() =>
            {
                BigRational::new(numerator, denominator)
            }
            _ => {
                BigRational::from_float(approximate(&self.real).hypot(approximate(&self.imaginary)))
                    .unwrap_or_else(BigRational::zero)
            }
        };
        PyFloat::from_rational(magnitude)
    }

    fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let other = Self::coerce(other)?;
        Ok(Self::new(
            &self.real + &other.real,
            &self.imaginary + &other.imaginary,
        ))
    }

    fn __radd__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.__add__(other)
    }

    fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let other = Self::coerce(other)?;
        Ok(Self::new(
            &self.real - &other.real,
            &self.imaginary - &other.imaginary,
        ))
    }

    fn __rsub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let other = Self::coerce(other)?;
        Ok(Self::new(
            &other.real - &self.real,
            &other.imaginary - &self.imaginary,
        ))
    }

    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(self.multiply_exact(&Self::coerce(other)?))
    }

    fn __rmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.__mul__(other)
    }

    fn __truediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let other = Self::coerce(other)?;
        let denominator = &other.real * &other.real + &other.imaginary * &other.imaginary;
        if denominator.is_zero() {
            return Err(PyValueError::new_err("division by zero"));
        }
        Ok(Self::new(
            (&self.real * &other.real + &self.imaginary * &other.imaginary) / &denominator,
            (&self.imaginary * &other.real - &self.real * &other.imaginary) / denominator,
        ))
    }

    fn __pow__(&self, exponent: i32, modulo: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        if modulo.is_some() {
            return Err(PyTypeError::new_err(
                "modular exponentiation is not supported",
            ));
        }
        if exponent < 0 {
            return Err(PyValueError::new_err(
                "negative complex powers are not supported",
            ));
        }
        Ok(self.pow_unsigned(exponent.unsigned_abs()))
    }
}

pub(crate) fn to_float(
    py: Python<'_>,
    expression: &Expr,
    digits: u32,
) -> PyResult<numeric::FloatOutcome> {
    let precision = precision_for_digits(digits)?;
    let width = digits as usize;
    py.detach(|| {
        let expression = resolve_hooks(expression, precision, digits)?;
        numeric::to_float(&expression, precision, width).map_err(symrs_error)
    })
}

pub(crate) fn fold_constants(py: Python<'_>, expression: &Expr, digits: u32) -> PyResult<Expr> {
    let precision = precision_for_digits(digits)?;
    let width = digits as usize;
    py.detach(|| {
        let expression = resolve_hooks(expression, precision, digits)?;
        numeric::fold_constants(&expression, precision, width).map_err(symrs_error)
    })
}

fn resolve_hooks(expression: &Expr, precision: BinaryPrecision, digits: u32) -> PyResult<Expr> {
    let width = digits as usize;
    rewrite_nodes(expression, |node| {
        let Some(callback) = Hook::Constant.get(node) else {
            return Ok(None);
        };
        let args = match node.view() {
            ExprView::Function { args, .. } => args,
            ExprView::Symbol(_) => &[],
            _ => unreachable!("only symbols have numeric hooks"),
        };
        if !numeric::all_constant(args).map_err(symrs_error)? {
            return Ok(None);
        }
        let values = args
            .iter()
            .map(|arg| {
                numeric::evaluate(
                    arg,
                    &HashMap::new(),
                    precision,
                    Some(width),
                    &numeric::NoCallbacks,
                )
                .map_err(symrs_error)
            })
            .collect::<PyResult<Vec<_>>>()?;
        Python::attach(|py| {
            let values = values
                .iter()
                .map(|value| number_to_python(py, value, digits))
                .collect::<PyResult<Vec<_>>>()?;
            let args = PyTuple::new(py, values)?;
            let result = callback.bind(py).call1((args, digits))?;
            let value = result.cast::<PyFloat>()?.borrow().value.clone();
            Ok(Some(Expr::from_normalized_rational(value)))
        })
    })
}

/// Converts a numeric value into its Python representation.
pub(crate) fn number_to_python(
    py: Python<'_>,
    value: &numeric::Num,
    digits: u32,
) -> PyResult<Py<PyAny>> {
    match value {
        numeric::Num::Real(real) => Ok(pyo3::types::PyFloat::new(py, *real).into_any().unbind()),
        numeric::Num::Complex(real, imaginary) => {
            Ok(pyo3::types::PyComplex::from_doubles(py, *real, *imaginary)
                .into_any()
                .unbind())
        }
        numeric::Num::Decimal(real) => {
            Ok(Py::new(py, PyFloat::with_digits(real.clone(), Some(digits)))?.into_any())
        }
        numeric::Num::DecimalComplex(real, imaginary) => Ok(Py::new(
            py,
            PyComplexFloat::with_digits(real.clone(), imaginary.clone(), Some(digits)),
        )?
        .into_any()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimal_precision_reserves_guard_bits_on_the_binary_grid() {
        assert!(precision_for_digits(0).is_err());
        assert!(precision_for_digits(MAX_DECIMAL_DIGITS).is_ok());
        assert!(precision_for_digits(MAX_DECIMAL_DIGITS + 1).is_err());
        assert!(precision_for_digits(u32::MAX).is_err());
    }

    #[test]
    fn float_evaluates_pi_at_two_thousand_digits() {
        Python::initialize();
        Python::attach(|py| {
            let pi = DecimalInput::Expression(Expr::symbol("pi"));
            let value = PyFloat::new(py, pi, 2000).unwrap();
            assert_eq!(value.decimal_digits(), Some(2000));
            assert!(value.value.denom().bits() > 6600);
            assert_eq!(value.value.to_f64(), Some(std::f64::consts::PI));
        });
    }
}
