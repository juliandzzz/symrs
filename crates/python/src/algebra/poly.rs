//! First-class exact polynomials with a compact integer numerator and common denominator.

use std::collections::HashSet;
use std::sync::Arc;

use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString, PyTuple};
use rayon::prelude::*;
use symrs::math::simplify::polynomial::{self as polynomial_ops, ScaledPolynomial};
use symrs::math::{GroebnerLimits, RationalFunctionError};
use symrs::{
    Expr, MonomialOrder, Polynomial, PolynomialError, RationalFunction, Symbol, free_symbols,
};
use symrs_algebra::AlgebraicExtension;

use super::extension::{PyAlgebraicExtension, factor_over_fields, gcd_with_inferred_extensions};
use crate::core::{PyExpr, latex};
use crate::display::budget::Value;
use crate::support::{rational_value, symrs_error, type_error};

/// Computes the monic GCD over Q or an inferred univariate number field.
pub(crate) fn polynomial_gcd(left: &Expr, right: &Expr) -> PyResult<Expr> {
    match polynomial_ops::polynomial_gcd(left, right) {
        Err(RationalFunctionError::Polynomial(
            error @ PolynomialError::UnsupportedExpression(_),
        )) => {
            let result = gcd_with_inferred_extensions(
                &left.without_conditions(),
                &right.without_conditions(),
            )?
            .ok_or_else(|| symrs_error(error))?;
            Ok(result.with_conditions(
                left.domain_conditions()
                    .iter()
                    .chain(right.domain_conditions())
                    .cloned(),
            ))
        }
        result => result.map_err(symrs_error),
    }
}

/// Factors matrix entries over Q without a designated variable.
pub(crate) fn factor_expression(expression: &Expr) -> PyResult<Expr> {
    factor_with_variable(expression, None)
}

pub(crate) fn factor_with_variable(expression: &Expr, variable: Option<&Symbol>) -> PyResult<Expr> {
    polynomial_ops::factor(expression, variable).map_err(symrs_error)
}

pub(crate) fn collect(expression: &Expr, variable: &Symbol) -> PyResult<Expr> {
    Python::attach(|py| py.detach(|| polynomial_ops::collect(expression, variable)))
        .map_err(symrs_error)
}

/// An exact multivariate polynomial in the declared variable ring.
#[pyclass(frozen, name = "Polynomial", module = "symrs")]
pub(crate) struct PyPolynomial {
    inner: ScaledPolynomial,
    ring: Vec<Symbol>,
}

impl PyPolynomial {
    pub(crate) fn from_polynomial(inner: Polynomial, ring: Vec<Symbol>) -> PyResult<Self> {
        crate::coerce::ensure_distinct_variables(&ring)?;
        Self::from_scaled(ScaledPolynomial::from_polynomial(&inner), ring)
    }

    fn from_expression(expression: &Expr, mut ring: Vec<Symbol>) -> PyResult<Self> {
        let polynomial = Polynomial::from_expr(expression).map_err(symrs_error)?;
        if ring.is_empty() {
            ring = polynomial.variables().to_vec();
        }
        Self::from_polynomial(polynomial, ring)
    }

    fn union_ring(&self, other: &Self) -> Vec<Symbol> {
        let mut variables = self.ring.clone();
        for variable in &other.ring {
            if !variables.contains(variable) {
                variables.push(variable.clone());
            }
        }
        variables
    }

    fn from_scaled(inner: ScaledPolynomial, ring: Vec<Symbol>) -> PyResult<Self> {
        if inner.variables() != ring
            && let Some(variable) = inner
                .variables()
                .iter()
                .find(|variable| !ring.contains(variable))
        {
            return Err(PyValueError::new_err(format!(
                "expression contains variable {} outside the declared ring",
                variable.name()
            )));
        }
        Ok(Self { inner, ring })
    }

    pub(crate) fn as_polynomial(&self) -> &Polynomial {
        self.inner.as_polynomial()
    }

    fn expression(&self) -> Expr {
        self.inner.to_expr()
    }
}

/// Builds a first-class polynomial from a borrowed Python expression.
pub(crate) fn py_polynomial_from_expr(
    expression: &Bound<'_, PyExpr>,
    vars: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyPolynomial> {
    let ring = vars
        .map(PyExpr::coerce_symbols)
        .transpose()?
        .unwrap_or_default();
    let inner = &expression.get().inner;
    expression
        .py()
        .detach(|| PyPolynomial::from_expression(inner, ring))
}

/// Builds an exact rational polynomial from a Python expression and optional ring order.
pub(crate) fn py_rational_polynomial_from_expr(
    expression: &Bound<'_, PyExpr>,
    vars: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyRationalPolynomial> {
    let variables = vars.map(PyExpr::coerce_symbols).transpose()?;
    let expression_ref = &expression.get().inner;
    expression
        .py()
        .detach(|| PyRationalPolynomial::from_expression(expression_ref, variables))
}

/// Builds a first-class polynomial from an expression or a source string.
#[pyfunction]
#[pyo3(signature = (expression, vars = None))]
pub(crate) fn polynomial(
    expression: &Bound<'_, PyAny>,
    vars: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyPolynomial> {
    if let Ok(value) = expression.cast::<PyExpr>() {
        return py_polynomial_from_expr(value, vars);
    }
    let py = expression.py();
    let ring = vars
        .map(PyExpr::coerce_symbols)
        .transpose()?
        .unwrap_or_default();
    if let Ok(source) = expression.cast::<PyString>() {
        let source = source.to_cow()?;
        return py.detach(|| {
            PyPolynomial::from_expression(&crate::core::parse::parse_equation(&source)?, ring)
        });
    }
    let expression = PyExpr::coerce_expr(expression)?;
    py.detach(|| PyPolynomial::from_expression(&expression, ring))
}

/// Compute a reduced Gröbner basis over QQ or QQ(parameters).
/// The first declared variable comes first; omitting vars uses canonical name order.
#[pyfunction]
#[pyo3(signature = (polynomials, vars = None, order = "lex", *, parameters=None, domain=None, **limits),
    text_signature = "(polynomials, vars=None, order='lex', *, parameters=None, domain=None, max_basis_terms=None, max_matrix_terms=None, max_critical_pairs=None, max_steps=None, max_coefficient_bits=None)")]
pub(crate) fn groebner(
    py: Python<'_>,
    polynomials: &Bound<'_, PyAny>,
    vars: Option<&Bound<'_, PyAny>>,
    order: &str,
    parameters: Option<&Bound<'_, PyAny>>,
    domain: Option<&str>,
    limits: Option<&Bound<'_, PyDict>>,
) -> PyResult<Vec<PyExpr>> {
    let order = parse_monomial_order(order)?;
    let limits = groebner_limits(GroebnerLimits::default(), limits)?;
    let parameters = coefficient_parameters(parameters, domain)?;
    let variables = vars.map(crate::coerce::symbols).transpose()?;
    if polynomials.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(
            "polynomials must be an iterable of expressions, not a string",
        ));
    }
    let mut generators = Vec::new();
    for polynomial in polynomials.try_iter()? {
        let polynomial = polynomial?;
        let expression = match polynomial.extract::<String>() {
            Ok(source) => crate::core::parse::parse_equation(&source)?,
            Err(_) => PyExpr::coerce_expr(&polynomial)?,
        };
        generators.push(expression);
    }
    py.detach(|| {
        polynomial_ops::groebner(
            &generators,
            variables.as_deref(),
            &parameters,
            order,
            limits,
        )
    })
    .map(crate::coerce::expressions)
    .map_err(symrs_error)
}

pub(crate) fn groebner_limits(
    mut limits: GroebnerLimits,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<GroebnerLimits> {
    let Some(kwargs) = kwargs else {
        return Ok(limits);
    };
    for (name, value) in kwargs.iter() {
        let name = name.extract::<String>()?;
        let slot = match name.as_str() {
            "max_basis_terms" => &mut limits.max_total_basis_terms,
            "max_matrix_terms" => &mut limits.max_matrix_terms,
            "max_critical_pairs" => &mut limits.max_critical_pairs,
            "max_steps" => &mut limits.max_reduction_steps,
            "max_coefficient_bits" => {
                if !value.is_none() {
                    limits.max_coefficient_bits = value.extract()?;
                }
                continue;
            }
            _ => {
                return Err(PyTypeError::new_err(format!(
                    "unexpected keyword argument '{name}'"
                )));
            }
        };
        if !value.is_none() {
            *slot = value.extract()?;
        }
    }
    Ok(limits)
}

pub(crate) fn coefficient_parameters(
    parameters: Option<&Bound<'_, PyAny>>,
    domain: Option<&str>,
) -> PyResult<Vec<Symbol>> {
    match (parameters, domain.map(str::trim)) {
        (Some(_), Some(_)) => Err(PyValueError::new_err(
            "specify either parameters or domain, not both",
        )),
        (Some(parameters), None) => crate::coerce::symbols(parameters),
        (None, None | Some("QQ")) => Ok(Vec::new()),
        (None, Some(domain)) => {
            let invalid = || {
                PyValueError::new_err(
                    "domain must be QQ or QQ(parameter, ...) with distinct symbol names",
                )
            };
            let parameters = domain
                .strip_prefix("QQ(")
                .and_then(|s| s.strip_suffix(')'))
                .ok_or_else(invalid)?;
            parameters
                .split(',')
                .map(|name| {
                    let name = name.trim();
                    let mut chars = name.chars();
                    if !chars.next().is_some_and(|c| c == '_' || c.is_alphabetic())
                        || !chars.all(|c| c == '_' || c.is_alphanumeric())
                    {
                        return Err(invalid());
                    }
                    Ok(Symbol::new(name))
                })
                .collect()
        }
    }
}

pub(crate) fn parse_monomial_order(order: &str) -> PyResult<MonomialOrder> {
    match order {
        "lex" => Ok(MonomialOrder::Lex),
        "grlex" => Ok(MonomialOrder::Grlex),
        "grevlex" => Ok(MonomialOrder::Grevlex),
        _ => Err(PyValueError::new_err(
            "order must be 'lex', 'grlex', or 'grevlex'",
        )),
    }
}

#[pymethods]
impl PyPolynomial {
    /// Declared variable names in ring order.
    #[getter]
    fn variables(&self) -> Vec<String> {
        self.ring
            .iter()
            .map(|symbol| symbol.name().to_owned())
            .collect()
    }

    /// Number of nonzero terms.
    #[getter]
    fn term_count(&self) -> usize {
        self.inner.term_count()
    }

    /// Degree in `variable`, or total degree when `variable` is omitted.
    /// Returns None for the zero polynomial or a variable outside the ring.
    #[pyo3(signature = (variable = None))]
    fn degree(&self, py: Python<'_>, variable: Option<&Bound<'_, PyAny>>) -> PyResult<Option<u64>> {
        if self.term_count() == 0 {
            return Ok(None);
        }
        let variable = variable.map(PyExpr::coerce_symbol).transpose()?;
        if variable
            .as_ref()
            .is_some_and(|symbol| !self.ring.contains(symbol))
        {
            return Ok(None);
        }
        py.detach(|| self.inner.degree(variable.as_ref()))
            .map_err(symrs_error)
    }

    /// Returns `(exponents, coefficient)` pairs in declared ring variable order.
    fn terms<'py>(&self, py: Python<'py>) -> PyResult<Vec<(Bound<'py, PyTuple>, PyExpr)>> {
        let inner_vars = self.inner.variables();
        let ring_map: Vec<Option<usize>> = self
            .ring
            .iter()
            .map(|sym| inner_vars.iter().position(|v| v == sym))
            .collect();
        let mut out = Vec::with_capacity(self.term_count());
        let polynomial = py.detach(|| self.as_polynomial());
        for (exponents, coeff) in polynomial.terms() {
            let ordered: Vec<u32> = ring_map
                .iter()
                .map(|idx| idx.and_then(|i| exponents.get(i).copied()).unwrap_or(0))
                .collect();
            let key = PyTuple::new(py, ordered)?;
            let value = PyExpr::from_expr(Expr::from_normalized_rational(coeff.clone()));
            out.push((key, value));
        }
        Ok(out)
    }

    /// Returns a dict mapping exponent tuples in ring order to exact coefficients.
    fn as_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for (exponents, coeff) in self.terms(py)? {
            dict.set_item(exponents, coeff)?;
        }
        Ok(dict)
    }

    /// Extracts the exact coefficient of `variable**power` as an `Expr`.
    #[pyo3(signature = (variable, power = 1))]
    fn coeff(&self, variable: &Bound<'_, PyAny>, power: u32) -> PyResult<PyExpr> {
        let symbol = PyExpr::coerce_symbol(variable)?;
        Ok(PyExpr::from_expr(
            variable
                .py()
                .detach(|| self.inner.coefficient(&symbol, power)),
        ))
    }

    /// Returns the equivalent exact expression.
    fn to_expr(&self, py: Python<'_>) -> PyExpr {
        py.detach(|| PyExpr::from_expr(self.expression()))
    }

    /// Differentiates `order` times with respect to `variable`.
    #[pyo3(signature = (variable, order = 1))]
    fn diff(&self, variable: &Bound<'_, PyAny>, order: usize) -> PyResult<Self> {
        let symbol = PyExpr::coerce_symbol(variable)?;
        variable.py().detach(|| {
            let derivative = self.inner.derivative(&symbol, order).map_err(symrs_error)?;
            Self::from_scaled(derivative, self.ring.clone())
        })
    }

    /// Factors the polynomial over Q or over the supplied algebraic extensions.
    #[pyo3(signature = (extension = None))]
    fn factor(
        &self,
        py: Python<'_>,
        #[pyo3(from_py_with = PyAlgebraicExtension::optional_fields)] extension: Option<
            Vec<AlgebraicExtension>,
        >,
    ) -> PyResult<PyExpr> {
        let factored = match extension {
            Some(fields) => factor_over_fields(py, &py.detach(|| self.expression()), &fields)?,
            None => py.detach(|| self.inner.factor()).map_err(symrs_error)?,
        };
        Ok(PyExpr::from_expr(factored))
    }

    /// Returns the monic GCD with `other` through the `CompactPoly` kernel.
    fn gcd(&self, py: Python<'_>, other: &PyPolynomial) -> PyResult<Self> {
        py.detach(|| {
            let common = self.inner.gcd(&other.inner).map_err(symrs_error)?;
            Self::from_scaled(common, self.ring.clone())
        })
    }

    /// Returns the exact quotient by `other`.
    fn div_exact(&self, py: Python<'_>, other: &PyPolynomial) -> PyResult<Self> {
        py.detach(|| {
            let quotient = self
                .inner
                .exact_quotient(&other.inner)
                .map_err(symrs_error)?;
            Self::from_scaled(quotient, self.ring.clone())
        })
    }

    fn __str__(&self) -> String {
        self.expression().to_string()
    }

    fn __repr__(&self) -> PyResult<String> {
        Value::Polynomial(&self.inner).repr(|| Ok(format!("Polynomial({})", self.expression())))
    }

    fn __hash__(&self) -> isize {
        use std::hash::{DefaultHasher, Hash, Hasher};
        let mut hasher = DefaultHasher::new();
        self.expression().hash(&mut hasher);
        hasher.finish() as isize
    }

    fn __richcmp__(&self, other: &PyPolynomial, op: CompareOp) -> bool {
        let equal = self.inner == other.inner;
        match op {
            CompareOp::Eq => equal,
            CompareOp::Ne => !equal,
            _ => false,
        }
    }

    fn __add__(&self, py: Python<'_>, other: &PyPolynomial) -> PyResult<Self> {
        py.detach(|| Self::from_scaled(self.inner.add(&other.inner), self.ring.clone()))
    }

    fn __sub__(&self, py: Python<'_>, other: &PyPolynomial) -> PyResult<Self> {
        py.detach(|| Self::from_scaled(self.inner.sub(&other.inner), self.ring.clone()))
    }

    fn __neg__(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| Self::from_scaled(self.inner.neg(), self.ring.clone()))
    }

    fn __mul__(&self, py: Python<'_>, other: &PyPolynomial) -> PyResult<Self> {
        py.detach(|| {
            let product = self.inner.mul(&other.inner).map_err(symrs_error)?;
            Self::from_scaled(product, self.ring.clone())
        })
    }

    fn to_latex(&self) -> PyResult<String> {
        Ok(latex::latex(&self.expression()))
    }

    /// Complete LaTeX source, independent of the notebook display budget.
    fn latex(&self) -> PyResult<String> {
        self.to_latex()
    }

    fn _repr_latex_(&self) -> PyResult<String> {
        Value::Polynomial(&self.inner).latex(|| self.to_latex())
    }

    fn _repr_html_(&self) -> Option<String> {
        Value::Polynomial(&self.inner).html()
    }

    fn _display_size(&self) -> Option<usize> {
        Value::Polynomial(&self.inner).size()
    }
}

/// Parses and reduces rational functions in input order over a shared variable list.
#[pyfunction]
pub(crate) fn batch_parse_rational_polynomial(
    texts: &Bound<'_, PyAny>,
    vars: &Bound<'_, PyAny>,
) -> PyResult<Vec<PyRationalPolynomial>> {
    PyRationalPolynomial::parse_batch(texts, vars)
}

/// An exact rational polynomial over Q in an explicit variable order.
#[pyclass(frozen, name = "RationalPolynomial", module = "symrs")]
pub(crate) struct PyRationalPolynomial {
    inner: RationalFunction,
    variables: Arc<[Symbol]>,
}

impl PyRationalPolynomial {
    fn from_expression(expression: &Expr, variables: Option<Vec<Symbol>>) -> PyResult<Self> {
        let Some(variables) = variables else {
            let variables = free_symbols(expression).into_iter().collect::<Vec<_>>();
            let inner = RationalFunction::from_expr_algebraic(expression).map_err(symrs_error)?;
            return Ok(Self::with_inner(inner, variables));
        };
        let declared = crate::coerce::ensure_distinct_variables(&variables)?;
        let inner = Self::reduce(expression, &declared)?;
        Ok(Self::with_inner(inner, variables))
    }

    fn reduce(expression: &Expr, declared: &HashSet<&Symbol>) -> PyResult<RationalFunction> {
        if let Some(unexpected) = free_symbols(expression)
            .iter()
            .find(|symbol| !declared.contains(symbol))
        {
            return Err(PyValueError::new_err(format!(
                "expression contains variable {} outside the declared variables",
                unexpected.name()
            )));
        }
        RationalFunction::from_expr_algebraic(expression).map_err(symrs_error)
    }

    fn with_inner(inner: RationalFunction, variables: impl Into<Arc<[Symbol]>>) -> Self {
        Self {
            inner,
            variables: variables.into(),
        }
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
        let mut variables = self.variables.to_vec();
        for variable in other.variables.iter() {
            if !variables.contains(variable) {
                variables.push(variable.clone());
            }
        }
        variables
    }

    fn binary_op(
        &self,
        py: Python<'_>,
        other: &Self,
        op: fn(
            &RationalFunction,
            &RationalFunction,
        ) -> Result<RationalFunction, RationalFunctionError>,
    ) -> PyResult<Self> {
        let inner = py
            .detach(|| op(&self.inner, &other.inner))
            .map_err(symrs_error)?;
        Ok(Self::with_inner(inner, self.combined_variables(other)))
    }
}

#[pymethods]
impl PyRationalPolynomial {
    /// Creates a rational polynomial from explicit numerator and denominator values.
    #[new]
    fn new(py: Python<'_>, numerator: &PyPolynomial, denominator: &PyPolynomial) -> PyResult<Self> {
        let inner = py
            .detach(|| {
                RationalFunction::new(
                    numerator.as_polynomial().clone(),
                    denominator.as_polynomial().clone(),
                )
            })
            .map_err(symrs_error)?;
        Ok(Self::with_inner(inner, numerator.union_ring(denominator)))
    }

    /// Parses a rational polynomial from `text`; `vars` lists every variable as a
    /// symbol expression or name.
    #[staticmethod]
    #[pyo3(signature = (text, vars))]
    fn parse(text: &str, vars: &Bound<'_, PyAny>) -> PyResult<Self> {
        let variables = PyExpr::coerce_symbols(vars)?;
        vars.py().detach(|| {
            let expression = crate::core::parse::parse(text)?;
            Self::from_expression(&expression, Some(variables))
        })
    }

    /// Parses and reduces a batch without the GIL, preserving input order.
    /// An invalid item is reported with its zero-based index.
    #[staticmethod]
    fn parse_batch(texts: &Bound<'_, PyAny>, vars: &Bound<'_, PyAny>) -> PyResult<Vec<Self>> {
        const PARALLEL_MIN_ITEMS: usize = 32;
        let variables: Arc<[Symbol]> = PyExpr::coerce_symbols(vars)?.into();
        let declared = crate::coerce::ensure_distinct_variables(&variables)?;
        let inputs = crate::coerce::items(texts)?
            .enumerate()
            .map(|(index, item)| {
                item?
                    .extract::<String>()
                    .map_err(|error| PyTypeError::new_err(format!("texts[{index}]: {error}")))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let results = texts.py().detach(|| {
            let parse = |text: &String| {
                let expression = crate::core::parse::parse(text)?;
                Self::reduce(&expression, &declared)
                    .map(|inner| Self::with_inner(inner, Arc::clone(&variables)))
            };
            if inputs.len() < PARALLEL_MIN_ITEMS {
                inputs.iter().map(parse).collect::<Vec<_>>()
            } else {
                let active = symrs::ActiveCancellation::snapshot();
                inputs
                    .par_iter()
                    .map(|text| active.enter(|| parse(text)))
                    .collect()
            }
        });
        // Collect before propagating errors: Rayon may finish later indices first.
        results
            .into_iter()
            .enumerate()
            .map(|(index, result)| {
                result.map_err(|error| {
                    if error.is_instance_of::<PyValueError>(texts.py()) {
                        PyValueError::new_err(format!("texts[{index}]: {error}"))
                    } else {
                        error
                    }
                })
            })
            .collect()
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
        PyPolynomial::from_polynomial(self.inner.numerator().clone(), self.variables.to_vec())
    }

    /// The canonical monic denominator.
    #[getter]
    fn denominator(&self) -> PyResult<PyPolynomial> {
        PyPolynomial::from_polynomial(self.inner.denominator().clone(), self.variables.to_vec())
    }

    /// Cancels common polynomial factors, returning the normalized value.
    fn cancel(&self) -> Self {
        Self::with_inner(self.inner.clone(), self.variables.clone())
    }

    /// Converts this rational polynomial to an exact expression.
    fn to_expr(&self) -> PyResult<PyExpr> {
        Ok(PyExpr::from_expr(
            self.inner.to_expr().map_err(symrs_error)?,
        ))
    }

    fn __str__(&self) -> String {
        self.inner.to_string()
    }

    fn __repr__(&self) -> PyResult<String> {
        Value::Rational(&self.inner).repr(|| Ok(format!("RationalPolynomial({})", self.inner)))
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
        self.binary_op(
            other.py(),
            &self.coerce_operand(other)?,
            RationalFunction::add,
        )
    }

    fn __radd__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.__add__(other)
    }

    fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary_op(
            other.py(),
            &self.coerce_operand(other)?,
            RationalFunction::sub,
        )
    }

    fn __rsub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.coerce_operand(other)?
            .binary_op(other.py(), self, RationalFunction::sub)
    }

    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary_op(
            other.py(),
            &self.coerce_operand(other)?,
            RationalFunction::mul,
        )
    }

    fn __rmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.__mul__(other)
    }

    fn __truediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary_op(
            other.py(),
            &self.coerce_operand(other)?,
            RationalFunction::div,
        )
    }

    fn __rtruediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.coerce_operand(other)?
            .binary_op(other.py(), self, RationalFunction::div)
    }

    fn __pow__(
        &self,
        py: Python<'_>,
        exponent: i64,
        _modulo: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let magnitude = u32::try_from(exponent.unsigned_abs())
            .map_err(|_| PyValueError::new_err("rational polynomial exponent is too large"))?;
        let value = py
            .detach(|| {
                let value = self.inner.pow(magnitude)?;
                if exponent < 0 {
                    value.reciprocal()
                } else {
                    Ok(value)
                }
            })
            .map_err(symrs_error)?;
        Ok(Self::with_inner(value, self.variables.clone()))
    }

    fn to_latex(&self) -> PyResult<String> {
        let expression = self.inner.to_expr().map_err(symrs_error)?;
        Ok(latex::latex(&expression))
    }

    /// Complete LaTeX source, independent of the notebook display budget.
    fn latex(&self) -> PyResult<String> {
        self.to_latex()
    }

    fn _repr_latex_(&self) -> PyResult<String> {
        Value::Rational(&self.inner).latex(|| self.to_latex())
    }

    fn _repr_html_(&self) -> Option<String> {
        Value::Rational(&self.inner).html()
    }

    fn _display_size(&self) -> Option<usize> {
        Value::Rational(&self.inner).size()
    }
}
