//! First-class exact rational polynomials backed by `symrs_algebra::RationalFunction`.

use pyo3::basic::CompareOp;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs::{Expr, RationalFunction, Symbol, free_symbols};

use crate::algebra::poly::PyPolynomial;
use crate::core::{PyExpr, latex};
use crate::support::{rational_value, symrs_error, type_error};

/// An exact rational polynomial over Q in an explicit variable order.
#[pyclass(frozen, name = "RationalPolynomial", module = "symrs")]
pub(crate) struct PyRationalPolynomial {
    inner: RationalFunction,
    variables: Vec<Symbol>,
}

/// Python-facing entrypoint for converting an expression.
pub(crate) fn to_rational_polynomial(
    expression: &PyExpr,
    vars: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyRationalPolynomial> {
    let variables = vars.map(PyExpr::coerce_symbols).transpose()?;
    from_expression(&expression.inner, variables)
}

/// Converts an expression into a rational polynomial over the declared variables.
///
/// With `variables` omitted, the free symbols of `expression` in lexicographic
/// order define the variable order. Supplied variables must cover every free symbol.
pub(crate) fn from_expression(
    expression: &Expr,
    variables: Option<Vec<Symbol>>,
) -> PyResult<PyRationalPolynomial> {
    let variables = match variables {
        Some(variables) => variables,
        None => free_symbols(expression).into_iter().collect(),
    };
    for (index, variable) in variables.iter().enumerate() {
        if variables[..index].contains(variable) {
            return Err(PyValueError::new_err(format!(
                "duplicate variable {} in the declared order",
                variable.name()
            )));
        }
    }
    if let Some(unexpected) = free_symbols(expression)
        .iter()
        .find(|symbol| !variables.contains(symbol))
    {
        return Err(PyValueError::new_err(format!(
            "expression contains variable {} outside the declared variables",
            unexpected.name()
        )));
    }
    let inner = RationalFunction::from_expr_algebraic(expression).map_err(symrs_error)?;
    Ok(PyRationalPolynomial { inner, variables })
}

impl PyRationalPolynomial {
    fn with_inner(inner: RationalFunction, variables: Vec<Symbol>) -> Self {
        Self { inner, variables }
    }

    fn coerce_operand(&self, value: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(other) = value.cast::<Self>() {
            let other = other.borrow();
            return Ok(Self::with_inner(
                other.inner.clone(),
                other.variables.clone(),
            ));
        }
        if let Some(rational) = rational_value(value)? {
            return Ok(Self::with_inner(
                RationalFunction::from_rational(rational),
                self.variables.clone(),
            ));
        }
        Err(type_error(
            value,
            "RationalPolynomial, int, or fractions.Fraction",
        ))
    }

    fn combined_variables(&self, other: &Self) -> Vec<Symbol> {
        let mut variables = self.variables.clone();
        for variable in &other.variables {
            if !variables.contains(variable) {
                variables.push(variable.clone());
            }
        }
        variables
    }
}

#[pymethods]
impl PyRationalPolynomial {
    /// Creates a rational polynomial from explicit numerator and denominator values.
    #[new]
    fn new(numerator: &PyPolynomial, denominator: &PyPolynomial) -> PyResult<Self> {
        let inner = RationalFunction::new(numerator.inner.clone(), denominator.inner.clone())
            .map_err(symrs_error)?;
        let mut variables = numerator.ring.clone();
        for variable in &denominator.ring {
            if !variables.contains(variable) {
                variables.push(variable.clone());
            }
        }
        Ok(Self::with_inner(inner, variables))
    }

    /// Parses a rational polynomial from `text`; `vars` lists every variable as a
    /// symbol expression or name.
    #[staticmethod]
    #[pyo3(signature = (text, vars))]
    fn parse(text: &str, vars: &Bound<'_, PyAny>) -> PyResult<Self> {
        let expression = crate::core::parse::parse(text)?;
        let variables = PyExpr::coerce_symbols(vars)?;
        from_expression(&expression, Some(variables))
    }

    /// Declared variable names in order.
    #[getter]
    fn variables(&self) -> Vec<String> {
        self.variables
            .iter()
            .map(|symbol| symbol.name().to_owned())
            .collect()
    }

    /// The canonical numerator.
    #[getter]
    fn numerator(&self) -> PyResult<PyPolynomial> {
        PyPolynomial::from_polynomial(self.inner.numerator().clone(), self.variables.clone())
    }

    /// The canonical monic denominator.
    #[getter]
    fn denominator(&self) -> PyResult<PyPolynomial> {
        PyPolynomial::from_polynomial(self.inner.denominator().clone(), self.variables.clone())
    }

    /// Cancels common polynomial factors, returning the normalized value.
    fn cancel(&self) -> Self {
        Self::with_inner(self.inner.clone(), self.variables.clone())
    }

    /// Converts this rational polynomial to an exact expression.
    fn to_expression(&self) -> PyResult<PyExpr> {
        Ok(PyExpr::from_expr(
            self.inner.to_expr().map_err(symrs_error)?,
        ))
    }

    /// Alias for [`Self::to_expression`].
    fn to_expr(&self) -> PyResult<PyExpr> {
        self.to_expression()
    }

    fn __str__(&self) -> String {
        self.inner.to_string()
    }

    fn __repr__(&self) -> String {
        format!("RationalPolynomial({})", self.inner)
    }

    fn __hash__(&self) -> isize {
        use std::hash::{DefaultHasher, Hash, Hasher};
        let mut hasher = DefaultHasher::new();
        self.inner.hash(&mut hasher);
        hasher.finish() as isize
    }

    fn __richcmp__(&self, other: &Self, op: CompareOp) -> bool {
        match op {
            CompareOp::Eq => self.inner == other.inner,
            CompareOp::Ne => self.inner != other.inner,
            _ => false,
        }
    }

    fn __neg__(&self) -> Self {
        Self::with_inner(self.inner.neg(), self.variables.clone())
    }

    fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let other = self.coerce_operand(other)?;
        Ok(Self::with_inner(
            self.inner.add(&other.inner).map_err(symrs_error)?,
            self.combined_variables(&other),
        ))
    }

    fn __radd__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.__add__(other)
    }

    fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let other = self.coerce_operand(other)?;
        Ok(Self::with_inner(
            self.inner.sub(&other.inner).map_err(symrs_error)?,
            self.combined_variables(&other),
        ))
    }

    fn __rsub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let other = self.coerce_operand(other)?;
        Ok(Self::with_inner(
            other.inner.sub(&self.inner).map_err(symrs_error)?,
            other.combined_variables(self),
        ))
    }
    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let other = self.coerce_operand(other)?;
        Ok(Self::with_inner(
            self.inner.mul(&other.inner).map_err(symrs_error)?,
            self.combined_variables(&other),
        ))
    }

    fn __rmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.__mul__(other)
    }

    fn __truediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let other = self.coerce_operand(other)?;
        Ok(Self::with_inner(
            self.inner.div(&other.inner).map_err(symrs_error)?,
            self.combined_variables(&other),
        ))
    }

    fn __rtruediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let other = self.coerce_operand(other)?;
        Ok(Self::with_inner(
            other.inner.div(&self.inner).map_err(symrs_error)?,
            other.combined_variables(self),
        ))
    }

    fn __pow__(&self, exponent: i64, _modulo: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let magnitude = u32::try_from(exponent.unsigned_abs())
            .map_err(|_| PyValueError::new_err("rational polynomial exponent is too large"))?;
        let value = self.inner.pow(magnitude).map_err(symrs_error)?;
        let value = if exponent < 0 {
            value.reciprocal().map_err(symrs_error)?
        } else {
            value
        };
        Ok(Self::with_inner(value, self.variables.clone()))
    }

    /// LaTeX source for Jupyter/IPython rich display.
    fn _repr_latex_(&self) -> PyResult<String> {
        let expression = self.inner.to_expr().map_err(symrs_error)?;
        Ok(latex::inline_math(&latex::latex(&expression)))
    }
}
