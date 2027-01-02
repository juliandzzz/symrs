//! Certified real algebraic roots, simple number fields, and extension factorization.

use std::collections::HashSet;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyDict, PyModule};
use symrs::{ExactConstant, Expr, ExprView, Symbol, free_symbols};
use symrs_algebra::extension::gcd_expr_over_extension;
use symrs_algebra::{
    AlgebraicExtension, AlgebraicRoot, FactorizationLimits, Polynomial, PolynomialConversionError,
    UniPolynomial, factor_expr_over_extension,
};

use crate::coerce::{Scalar, Variable, fraction, fractions, minimal_polynomial_coefficients};
use crate::core::latex::{inline_math, latex};
use crate::core::{PyComplexFloat, PyExpr, PyFloat};
use crate::support::{PyErrorMapping, symrs_error};

// Allow up to 256 MiB for the decimal refinement target (at most four bits per digit).
const MAX_APPROX_DIGITS: u32 = 1 << 29;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyAlgebraicRoot>()?;
    module.add_class::<PyAlgebraicExtension>()?;
    module.add_function(wrap_pyfunction!(minimal_polynomial, module)?)?;
    Ok(())
}

/// Minimal polynomial in a fresh indeterminate over the rational parameter field.
#[pyfunction]
fn minimal_polynomial(py: Python<'_>, expr: Scalar, var: Variable) -> PyResult<PyExpr> {
    py.detach(|| symrs::math::expr_minimal_polynomial(&expr.0, &var.0))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// A certified real root of an irreducible polynomial over Q, indexed in increasing order.
#[pyclass(frozen, name = "AlgebraicRoot", module = "symrs")]
pub(crate) struct PyAlgebraicRoot {
    inner: AlgebraicRoot,
    variable: Symbol,
}

impl PyAlgebraicRoot {
    fn midpoint(&self, py: Python<'_>, digits: u32) -> PyResult<BigRational> {
        if !(1..=MAX_APPROX_DIGITS).contains(&digits) {
            return Err(PyValueError::new_err(format!(
                "digits must be between 1 and {MAX_APPROX_DIGITS}"
            )));
        }
        py.detach(|| {
            symrs::check_cancelled().map_err(symrs_error)?;
            let mut root = self.inner.clone();
            let (lower, upper) = root
                .try_refine(digits)
                .map_err(PyErrorMapping::into_py_err)?;
            Ok((lower + upper) / BigRational::from_integer(BigInt::from(2)))
        })
    }
}

#[pymethods]
impl PyAlgebraicRoot {
    fn _repr_latex_(&self) -> String {
        inline_math(&latex(&self.inner.to_expr_in(&self.variable)))
    }

    /// Certifies that `index` selects one of the real roots of `min_poly`.
    /// Coefficients are supplied in ascending degree order.
    #[new]
    fn new(min_poly: &Bound<'_, PyAny>, index: usize) -> PyResult<Self> {
        let coefficients = minimal_polynomial_coefficients(min_poly)?;
        let inner = min_poly
            .py()
            .detach(|| AlgebraicRoot::new(coefficients, index))
            .map_err(PyErrorMapping::into_py_err)?;
        Ok(Self {
            inner,
            variable: Symbol::new("t"),
        })
    }

    /// Ascending coefficients of the normalized monic minimal polynomial.
    #[getter]
    fn minimal_polynomial(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.inner.minimal_polynomial())
    }

    /// Zero-based position among the real roots in increasing order.
    #[getter]
    fn index(&self) -> usize {
        self.inner.index()
    }

    /// The certified rational interval containing exactly this root.
    #[getter]
    fn interval(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let (lower, upper) = self.inner.interval();
        Ok((fraction(py, lower)?, fraction(py, upper)?))
    }

    /// Returns a symrs.Float midpoint after refining the interval.
    #[pyo3(signature = (digits = 30))]
    fn approx(&self, py: Python<'_>, digits: u32) -> PyResult<PyFloat> {
        let midpoint = self.midpoint(py, digits)?;
        Ok(PyFloat::with_digits(midpoint, Some(digits)))
    }

    /// The canonical Root(poly, index) generator expression.
    fn to_expr(&self) -> PyExpr {
        PyExpr::from_expr(self.inner.to_expr_in(&self.variable))
    }

    /// Evaluates the certified root at the requested decimal precision.
    ///
    /// The root has no free symbols, so `bindings` must be empty.
    #[pyo3(signature = (bindings, decimal_digit_precision = None))]
    fn evaluate(
        &self,
        bindings: &Bound<'_, PyDict>,
        decimal_digit_precision: Option<u32>,
    ) -> PyResult<PyComplexFloat> {
        if bindings.len() != 0 {
            return Err(PyValueError::new_err(
                "an algebraic root has no free symbols; bindings must be empty",
            ));
        }
        let digits = decimal_digit_precision.unwrap_or(32);
        let midpoint = self.midpoint(bindings.py(), digits)?;
        Ok(PyComplexFloat::with_digits(
            midpoint,
            BigRational::from_integer(BigInt::from(0)),
            Some(digits),
        ))
    }

    fn __float__(&self, py: Python<'_>) -> PyResult<f64> {
        self.midpoint(py, 17)?
            .to_f64()
            .filter(|value| value.is_finite())
            .ok_or_else(|| PyOverflowError::new_err("algebraic root is outside the float range"))
    }

    fn __repr__(&self) -> String {
        format!(
            "AlgebraicRoot({}, {})",
            self.inner.to_expr_in(&self.variable),
            self.inner.index()
        )
    }
}

/// A simple number field Q[t]/(m) with a caller-selected presentation of t.
#[pyclass(frozen, name = "AlgebraicExtension", module = "symrs")]
pub(crate) struct PyAlgebraicExtension {
    inner: AlgebraicExtension,
}

#[pymethods]
impl PyAlgebraicExtension {
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\mathbb{{Q}}\left({}\right)",
            latex(self.inner.generator_expr())
        ))
    }

    /// Certifies an irreducible polynomial and a generator expression denoting one of its roots.
    #[new]
    fn new(min_poly: &Bound<'_, PyAny>, generator: &Bound<'_, PyAny>) -> PyResult<Self> {
        let coefficients = minimal_polynomial_coefficients(min_poly)?;
        let generator = PyExpr::coerce_expr(generator)?;
        let inner = min_poly
            .py()
            .detach(|| AlgebraicExtension::new(coefficients, generator))
            .map_err(PyErrorMapping::into_py_err)?;
        Ok(Self { inner })
    }

    /// Creates a field whose generator is the supplied certified real root.
    #[staticmethod]
    fn from_root(root: &PyAlgebraicRoot) -> Self {
        Self {
            inner: AlgebraicExtension::from_root(&root.inner),
        }
    }

    /// Builds the quadratic extension Q(sqrt(radicand)) for a positive rational.
    #[staticmethod]
    fn sqrt(radicand: &Bound<'_, PyAny>) -> PyResult<Self> {
        let radicand = PyExpr::coerce_rational(radicand)?;
        Ok(Self {
            inner: sqrt_extension(&radicand)?,
        })
    }

    /// Dimension of the field over Q.
    #[getter]
    fn degree(&self) -> usize {
        self.inner.degree()
    }

    /// Ascending coefficients of the monic minimal polynomial of the generator.
    #[getter]
    fn minimal_polynomial(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.inner.minimal_polynomial())
    }

    /// The expression used to render the distinguished root.
    #[getter]
    fn generator(&self) -> PyExpr {
        PyExpr::from_expr(self.inner.generator_expr().clone())
    }

    fn __repr__(&self) -> String {
        format!(
            "AlgebraicExtension({}, degree={})",
            self.inner.generator_expr(),
            self.inner.degree()
        )
    }

    fn __richcmp__(&self, other: &Self, op: pyo3::basic::CompareOp) -> bool {
        match op {
            pyo3::basic::CompareOp::Eq => self.inner == other.inner,
            pyo3::basic::CompareOp::Ne => self.inner != other.inner,
            _ => false,
        }
    }
}

pub(super) fn factor_over_fields(
    py: Python<'_>,
    expression: &Expr,
    fields: &[AlgebraicExtension],
) -> PyResult<Expr> {
    let plain = expression.without_conditions();
    let factored = py
        .detach(|| factor_expr_over_extension(&plain, fields))
        .map_err(PyErrorMapping::into_py_err)?;
    Ok(factored.with_conditions(expression.domain_conditions().iter().cloned()))
}

pub(crate) fn gcd_with_inferred_extensions(left: &Expr, right: &Expr) -> PyResult<Option<Expr>> {
    let mut pending = vec![right, left];
    let mut visited = HashSet::new();
    let mut fields = Vec::new();
    while let Some(node) = pending.pop() {
        if !visited.insert(node) {
            continue;
        }
        if let Some(field) = extension_from_label(node)? {
            fields.push(field);
        } else {
            pending.extend(node.children());
        }
    }
    if fields.is_empty() {
        return Ok(None);
    }
    gcd_expr_over_extension(left, right, &fields)
        .map(Some)
        .map_err(PyErrorMapping::into_py_err)
}

/// Python-facing entrypoint for certifying the `index`th real root.
pub(crate) fn root(
    expression: &PyExpr,
    index: usize,
    variable: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyAlgebraicRoot> {
    let variable = variable.map(PyExpr::coerce_symbol).transpose()?;
    Python::attach(|py| py.detach(|| root_from_expression(&expression.inner, index, variable)))
}

/// Certifies `index` as one of the real roots of the polynomial `expression`.
///
/// When `variable` is omitted, `expression` must contain exactly one symbol.
/// Parameters are rejected because the certificate requires rational coefficients.
fn root_from_expression(
    expression: &Expr,
    index: usize,
    variable: Option<Symbol>,
) -> PyResult<PyAlgebraicRoot> {
    let variable = match variable {
        Some(variable) => variable,
        None => {
            let symbols = free_symbols(expression);
            match symbols.len() {
                0 => {
                    return Err(PyValueError::new_err(
                        "cannot construct a root of a constant expression",
                    ));
                }
                1 => symbols.into_iter().next().expect("one free symbol"),
                _ => {
                    return Err(PyValueError::new_err(
                        "expression has multiple variables; pass variable= to select the polynomial variable",
                    ));
                }
            }
        }
    };
    let polynomial = Polynomial::from_expr(expression).map_err(symrs_error)?;
    let dense = UniPolynomial::from_polynomial(
        &polynomial,
        &variable,
        FactorizationLimits::default().max_degree,
    )
    .map_err(|error| match error {
        PolynomialConversionError::VariableMismatch(symbol) => PyValueError::new_err(format!(
            "algebraic root requires rational coefficients; found parameter {}",
            symbol.0
        )),
        PolynomialConversionError::DegreeLimit { degree, maximum } => PyOverflowError::new_err(
            format!("root polynomial degree {degree} exceeds the supported limit {maximum}"),
        ),
    })?;
    if dense.is_zero() {
        return Err(PyValueError::new_err(
            "cannot construct a root of the zero polynomial",
        ));
    }
    if dense.degree() == Some(0) {
        return Err(PyValueError::new_err(format!(
            "expression is constant in variable {}",
            variable.name()
        )));
    }
    let inner = AlgebraicRoot::new(dense.coefficients().iter().cloned(), index)
        .map_err(PyErrorMapping::into_py_err)?;
    Ok(PyAlgebraicRoot { inner, variable })
}

impl PyAlgebraicExtension {
    pub(super) fn optional_fields(
        extension: &Bound<'_, PyAny>,
    ) -> PyResult<Option<Vec<AlgebraicExtension>>> {
        if extension.is_none() {
            return Ok(None);
        }
        Self::extract_fields(extension).map(Some)
    }

    pub(super) fn extract_fields(
        extension: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<AlgebraicExtension>> {
        if let Some(field) = Self::try_extract_single(extension)? {
            return Ok(vec![field]);
        }
        Self::collect_iterable(extension)
    }

    fn collect_iterable(extensions: &Bound<'_, PyAny>) -> PyResult<Vec<AlgebraicExtension>> {
        let mut fields = Vec::new();
        for extension in extensions.try_iter()? {
            let extension = extension?;
            let field = Self::try_extract_single(&extension)?.ok_or_else(|| {
                PyTypeError::new_err(
                    "extensions must be AlgebraicExtension, AlgebraicRoot, I, or sqrt(rational)",
                )
            })?;
            fields.push(field);
        }
        Ok(fields)
    }

    fn try_extract_single(value: &Bound<'_, PyAny>) -> PyResult<Option<AlgebraicExtension>> {
        if let Ok(field) = value.cast::<PyAlgebraicExtension>() {
            return Ok(Some(field.borrow().inner.clone()));
        }
        if let Ok(root) = value.cast::<PyAlgebraicRoot>() {
            return Ok(Some(AlgebraicExtension::from_root(&root.borrow().inner)));
        }
        if let Some(label) = PyExpr::try_coerce_expr(value)? {
            return extension_from_label(&label)?.map(Some).ok_or_else(|| {
                PyValueError::new_err(
                    "unsupported extension label; expected I or sqrt(positive rational)",
                )
            });
        }
        Ok(None)
    }
}

fn extension_from_label(label: &Expr) -> PyResult<Option<AlgebraicExtension>> {
    if *label == Expr::exact_constant(ExactConstant::ImaginaryUnit) {
        return quadratic_extension(&BigRational::from_integer((-1).into()), label.clone())
            .map(Some);
    }
    let radicand = match label.view() {
        ExprView::Function { function, args } if function.name().eq_ignore_ascii_case("sqrt") => {
            let [argument] = args else {
                return Ok(None);
            };
            argument.as_rational().cloned()
        }
        ExprView::RationalPow { base, exponent }
            if exponent.numer() == &BigInt::from(1) && exponent.denom() == &BigInt::from(2) =>
        {
            base.as_rational().cloned()
        }
        _ => None,
    };
    match radicand {
        Some(radicand) if radicand.is_positive() => {
            quadratic_extension(&radicand, label.clone()).map(Some)
        }
        _ => Ok(None),
    }
}

fn sqrt_extension(radicand: &BigRational) -> PyResult<AlgebraicExtension> {
    if !radicand.is_positive() {
        return Err(PyValueError::new_err(
            "sqrt extension requires a positive rational radicand",
        ));
    }
    let generator = Expr::apply("sqrt", [Expr::from_normalized_rational(radicand.clone())]);
    quadratic_extension(radicand, generator)
}

fn quadratic_extension(radicand: &BigRational, generator: Expr) -> PyResult<AlgebraicExtension> {
    let coefficients = vec![
        -radicand.clone(),
        BigRational::from_integer(BigInt::from(0)),
        BigRational::from_integer(BigInt::from(1)),
    ];
    AlgebraicExtension::new(coefficients, generator).map_err(PyErrorMapping::into_py_err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imaginary_unit_label_factors_over_gaussian_rationals() {
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let field = extension_from_label(&i).unwrap().unwrap();
        let x = Expr::symbol("x");
        let input = Expr::add([Expr::pow(x.clone(), 2).unwrap(), Expr::integer(1)]);
        let expected = Expr::mul([
            Expr::add([x.clone(), i.clone()]),
            Expr::add([x, Expr::mul([Expr::integer(-1), i])]),
        ]);
        assert_eq!(
            factor_expr_over_extension(&input, &[field]).unwrap(),
            expected
        );
    }

    #[test]
    fn expression_gcd_infers_a_sqrt_coefficient_field() {
        let x = Expr::symbol("x");
        let root =
            Expr::pow_rational(Expr::integer(2), BigRational::new(1.into(), 2.into())).unwrap();
        let left = Expr::add([Expr::pow(x.clone(), 2).unwrap(), Expr::integer(-2)]);
        let right = Expr::add([x, Expr::mul([Expr::integer(-1), root])]);
        let squared = Expr::pow(right.clone(), 2).unwrap();
        let gcd = super::super::poly::polynomial_gcd;
        assert_eq!(gcd(&left, &right).unwrap(), right);
        assert_eq!(gcd(&squared, &left).unwrap(), right);
        assert_eq!(gcd(&Expr::integer(0), &right).unwrap(), right);
    }
}
