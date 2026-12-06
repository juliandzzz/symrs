//! Numeric callbacks and conversion at the Python boundary.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use num_complex::Complex64;
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use symrs::{Expr, ExprView};

use super::execute::CustomCalls;
use super::numeric;
use crate::core::float::{PyComplexFloat, PyFloat, precision_for_digits};
use crate::core::programming::rewrite_nodes;
use crate::core::symbols::Hook;
use crate::support::rational_value;

pub(crate) fn to_float(
    py: Python<'_>,
    expression: &Expr,
    digits: u32,
) -> PyResult<numeric::FloatOutcome> {
    let precision = precision_for_digits(digits)?;
    let width = digits as usize;
    let expression = rewrite_nodes(expression, |node| {
        let Some(callback) = Hook::Constant.get(py, node) else {
            return Ok(None);
        };
        let args = match node.view() {
            ExprView::Function { args, .. } => args,
            ExprView::Symbol(_) => &[],
            _ => unreachable!("only symbols have numeric hooks"),
        };
        if !args.iter().all(numeric::contains_only_constants) {
            return Ok(None);
        }
        let mut values = Vec::new();
        for arg in args {
            let value = numeric::evaluate(
                arg,
                &HashMap::new(),
                precision,
                Some(width),
                &numeric::NoCallbacks,
            )
            .map_err(|error| PyValueError::new_err(error.message()))?;
            values.push(number_to_python(py, &value, digits)?);
        }
        let args = PyTuple::new(py, values)?;
        let result = callback.bind(py).call1((args, digits))?;
        let value = result.cast::<PyFloat>()?.borrow().value.clone();
        Ok(Some(Expr::from_normalized_rational(value)))
    })?;
    numeric::to_float(&expression, precision, width)
        .map_err(|error| PyValueError::new_err(error.message()))
}

pub(crate) fn evaluate(
    expression: &Expr,
    py: Python<'_>,
    bindings: &Bound<'_, PyDict>,
    decimal_digit_precision: Option<u32>,
    coerce: impl Fn(&Bound<'_, PyAny>) -> PyResult<Expr>,
) -> PyResult<Py<PyAny>> {
    let mut values = std::collections::HashMap::new();
    let mut decimal = decimal_digit_precision.is_some();
    let mut complex = false;
    let mut inferred: Option<u32> = None;
    for (key, value) in bindings.iter() {
        let key = coerce(&key)?;
        if let Ok(float) = value.cast::<PyFloat>() {
            let borrowed = float.borrow();
            decimal = true;
            inferred = inferred.max(borrowed.digits);
            values.insert(key, numeric::Num::decimal(borrowed.value.clone()));
            continue;
        }
        if let Ok(number) = value.cast::<PyComplexFloat>() {
            let borrowed = number.borrow();
            let (real, imaginary) = borrowed.parts();
            decimal = true;
            complex = true;
            values.insert(key, numeric::Num::DecimalComplex(real, imaginary));
            continue;
        }
        if value.is_instance_of::<pyo3::types::PyComplex>() {
            complex = true;
            values.insert(
                key,
                numeric::Num::Complex(
                    value.getattr("real")?.extract::<f64>()?,
                    value.getattr("imag")?.extract::<f64>()?,
                ),
            );
            continue;
        }
        if let Some(rational) = rational_value(&value)? {
            values.insert(key, numeric::Num::decimal(rational));
            continue;
        }
        if value.is_instance_of::<pyo3::types::PyFloat>() {
            values.insert(key, numeric::Num::real(value.extract()?));
            continue;
        }
        if let Ok(rational) = PyFloat::coerce(&value) {
            decimal = true;
            values.insert(key, numeric::Num::decimal(rational));
            continue;
        }
        return Err(PyTypeError::new_err(format!(
            "unsupported binding value of type {}",
            value.get_type().name()?
        )));
    }
    let digits = decimal_digit_precision.or(inferred).unwrap_or(32);
    for value in values.values_mut() {
        use numeric::Num;
        *value = match (&*value, decimal) {
            (Num::Real(real), true) => Num::Decimal(exact_binary(*real)?),
            (Num::Complex(real, imag), true) => {
                Num::DecimalComplex(exact_binary(*real)?, exact_binary(*imag)?)
            }
            (Num::Decimal(real), false) => Num::Real(
                real.to_f64()
                    .filter(|value| value.is_finite())
                    .ok_or_else(|| {
                        PyValueError::new_err("binding is outside the binary64 range")
                    })?,
            ),
            _ => continue,
        };
    }
    let precision = precision_for_digits(digits)?;
    let variant = match (decimal, complex) {
        (true, true) => "decimal_complex",
        (true, false) => "decimal",
        (false, true) => "complex",
        (false, false) => "float",
    };
    let value = evaluate_with_bindings(py, expression, precision, &values, variant, digits)
        .map_err(PyValueError::new_err)?;
    match value {
        numeric::Num::Decimal(real) => Ok(Py::new(
            py,
            PyComplexFloat::with_digits(real, BigRational::zero(), Some(digits)),
        )?
        .into_any()),
        value => number_to_python(py, &value, digits),
    }
}

fn exact_binary(value: f64) -> PyResult<BigRational> {
    BigRational::from_float(value)
        .ok_or_else(|| PyValueError::new_err("high-precision bindings must be finite"))
}

/// Process-wide registry of Python numeric callbacks keyed by symbol name.
fn callback_registry() -> &'static Mutex<HashMap<String, Py<PyDict>>> {
    static REGISTRY: OnceLock<Mutex<HashMap<String, Py<PyDict>>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Registers the callback table attached to a symbol by S(name, eval=...).
#[pyfunction]
#[pyo3(name = "register_numeric_callback")]
pub(crate) fn register_numeric_callback(
    name: &str,
    specification: &Bound<'_, PyDict>,
) -> PyResult<()> {
    for key in specification.keys() {
        let key = key.extract::<String>()?;
        if !matches!(
            key.as_str(),
            "float" | "complex" | "decimal" | "decimal_complex"
        ) {
            return Err(PyValueError::new_err(format!(
                "unknown callback variant {key:?}; expected 'float', 'complex', 'decimal' or 'decimal_complex'"
            )));
        }
        let value = specification.get_item(&key)?.ok_or_else(|| {
            PyValueError::new_err("numeric callback table changed during registration")
        })?;
        if !value.is_callable() {
            return Err(PyValueError::new_err(format!(
                "callback variant {key:?} must be callable"
            )));
        }
    }
    callback_registry()
        .lock()
        .expect("callback registry lock")
        .insert(name.to_owned(), specification.clone().unbind());
    Ok(())
}

/// Python callbacks used by the IR interpreter.
pub(crate) struct PythonCallbacks<'py> {
    pub(crate) py: Python<'py>,
    pub(crate) names: &'py [String],
    pub(crate) variant: &'static str,
}

impl<'py> PythonCallbacks<'py> {
    fn invoke<T: IntoPyObject<'py> + Copy>(
        &self,
        function: u32,
        arguments: &[T],
    ) -> Result<Bound<'py, PyAny>, String> {
        let name = self
            .names
            .get(function as usize)
            .ok_or_else(|| "unknown numeric callback".to_owned())?;
        let callable = callback_for(self.py, name, self.variant)?;
        let values =
            PyTuple::new(self.py, arguments.iter().copied()).map_err(|error| error.to_string())?;
        callable
            .bind(self.py)
            .call1(values)
            .map_err(|error| error.to_string())
    }
}

impl CustomCalls for PythonCallbacks<'_> {
    fn call(&mut self, function: u32, arguments: &[f64]) -> Result<f64, String> {
        self.invoke(function, arguments)?
            .extract::<f64>()
            .map_err(|error| error.to_string())
    }
}

impl CustomCalls<Complex64> for PythonCallbacks<'_> {
    fn call(&mut self, function: u32, arguments: &[Complex64]) -> Result<Complex64, String> {
        self.invoke(function, arguments)?
            .extract::<Complex64>()
            .map_err(|error| error.to_string())
    }
}

/// Looks up one callback variant from the process registry.
fn callback_for(py: Python<'_>, name: &str, variant: &str) -> Result<Py<PyAny>, String> {
    let registry = callback_registry().lock().expect("callback registry lock");
    let table = registry
        .get(name)
        .ok_or_else(|| format!("no numeric callback is registered for {name}"))?
        .clone_ref(py);
    let callable = table
        .bind(py)
        .get_item(variant)
        .map_err(|error| error.to_string())?
        .ok_or_else(|| format!("callback {name} has no {variant:?} variant"))?;
    Ok(callable.unbind())
}

/// Evaluates an expression with Python bindings, honouring callback tables.
fn evaluate_with_bindings(
    py: Python<'_>,
    expression: &Expr,
    precision: symrs::BinaryPrecision,
    bindings: &HashMap<Expr, numeric::Num>,
    variant: &'static str,
    digits: u32,
) -> Result<numeric::Num, String> {
    let callbacks = NumericCallbacks { py, variant };
    let decimal_digits =
        matches!(variant, "decimal" | "decimal_complex").then_some(digits as usize);
    numeric::evaluate(expression, bindings, precision, decimal_digits, &callbacks)
        .map_err(|error| error.message())
}

struct NumericCallbacks<'py> {
    py: Python<'py>,
    variant: &'static str,
}

impl numeric::CustomCallbacks for NumericCallbacks<'_> {
    fn call(&self, name: &str, arguments: &[numeric::Num]) -> Result<numeric::Num, String> {
        let callable = callback_for(self.py, name, self.variant)?;
        let mut values = Vec::with_capacity(arguments.len());
        for argument in arguments {
            values.push(numeric_to_python(self.py, argument, self.variant)?);
        }
        let tuple = PyTuple::new(self.py, values).map_err(|error| error.to_string())?;
        let result = callable
            .bind(self.py)
            .call1(tuple)
            .map_err(|error| error.to_string())?;
        python_to_numeric(&result, self.variant)
    }
}

/// Converts a numeric value into its Python representation for a callback.
fn numeric_to_python(
    py: Python<'_>,
    value: &numeric::Num,
    variant: &str,
) -> Result<Py<PyAny>, String> {
    match variant {
        "decimal" | "decimal_complex" => {
            let real = value.real_part().unwrap_or_else(BigRational::zero);
            let imaginary = value.imaginary_part().unwrap_or_else(BigRational::zero);
            if variant == "decimal" {
                Ok(Py::new(py, PyFloat::from_rational(real))
                    .map_err(|error| error.to_string())?
                    .into_any())
            } else {
                Ok(Py::new(py, PyComplexFloat::new(real, imaginary))
                    .map_err(|error| error.to_string())?
                    .into_any())
            }
        }
        _ => match variant {
            "complex" => {
                let value = match value.to_f64() {
                    Some(real) => (real, 0.0),
                    None => {
                        let (real, imaginary) = value.parts();
                        (real, imaginary)
                    }
                };
                Ok(pyo3::types::PyComplex::from_doubles(py, value.0, value.1)
                    .into_any()
                    .unbind())
            }
            _ => {
                let value = value
                    .to_f64()
                    .ok_or_else(|| "callback needs a real argument".to_owned())?;
                Ok(pyo3::types::PyFloat::new(py, value).into_any().unbind())
            }
        },
    }
}

/// Converts a Python callback result into a numeric value.
fn python_to_numeric(value: &Bound<'_, PyAny>, variant: &str) -> Result<numeric::Num, String> {
    match variant {
        "decimal" => PyFloat::coerce(value)
            .map(numeric::Num::decimal)
            .map_err(|error| error.to_string()),
        "decimal_complex" => {
            if let Ok(value) = value.cast::<PyComplexFloat>() {
                let (real, imaginary) = value.borrow().parts();
                return Ok(numeric::Num::DecimalComplex(real, imaginary));
            }
            PyFloat::coerce(value)
                .map(numeric::Num::decimal)
                .map_err(|error| error.to_string())
        }
        "complex" => {
            if let Ok(value) = value.extract::<f64>() {
                return Ok(numeric::Num::Complex(value, 0.0));
            }
            let complex = value
                .extract::<(f64, f64)>()
                .or_else(|_| {
                    let real = value.getattr("real")?.extract::<f64>()?;
                    let imaginary = value.getattr("imag")?.extract::<f64>()?;
                    Ok::<_, PyErr>((real, imaginary))
                })
                .map_err(|error| error.to_string())?;
            Ok(numeric::Num::Complex(complex.0, complex.1))
        }
        _ => value
            .extract::<f64>()
            .map(numeric::Num::real)
            .map_err(|error| error.to_string()),
    }
}

/// Names of every registered numeric callback.
pub(super) fn registered_callback_names() -> Vec<String> {
    callback_registry()
        .lock()
        .expect("callback registry lock")
        .keys()
        .cloned()
        .collect()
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
