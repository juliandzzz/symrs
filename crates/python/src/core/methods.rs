//! Python-visible methods on [`PyExpr`].

#![allow(clippy::mutable_key_type)] // Expr keys have only a derived hash cache.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyAttributeError, PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use symrs::{Expr, ExprView, PolynomialUtilityOutcome, coefficient_in_variable};

use crate::algebra::expand::expand_expression;
use crate::algebra::extension::PyAlgebraicRoot;
use crate::algebra::poly::{PyPolynomial, collect, polynomial_gcd, py_polynomial_from_expr};
use crate::algebra::rational_ops::{apart, cancel, together};
use crate::algebra::rational_poly::PyRationalPolynomial;
use crate::calculus::{PyStepOverview, integrate_with_overview};
use crate::core::PyExpr;
use crate::core::assumptions::{
    PyAssumptions, simplify_conditions, simplify_with_assumptions, symbol_declarations,
};
use crate::core::{programming, symbols};
use crate::support::{integer_power, rational_power, rational_value, symrs_error};
use symrs::AtomKind;

impl PyExpr {
    pub(crate) fn build_evaluator(
        expressions: Vec<Expr>,
        variables: &Bound<'_, PyAny>,
        functions: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<crate::numerics::eval_engine::bindings::PyEvaluator> {
        crate::numerics::eval_engine::bindings::PyEvaluator::build(
            expressions,
            Self::coerce_symbols(variables)?,
            &Self::coerce_function_defs(functions)?,
        )
    }
}

#[pymethods]
impl PyExpr {
    #[new]
    #[pyo3(signature = (value))]
    fn new(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(source) = value.extract::<String>() {
            return Ok(Self::from_expr(crate::support::parse_source(&source)?));
        }
        Ok(Self::from_expr(Self::coerce_expr(value)?))
    }

    fn __str__(&self) -> String {
        crate::core::assumptions::format_expr_with_conditions(&self.inner)
    }

    fn __repr__(&self) -> String {
        format!("Expr({})", self.__str__())
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        if self.inner.domain_conditions().is_empty()
            && let Some(value) = self.inner.as_rational()
        {
            if value.is_integer() {
                return value.numer().clone().into_pyobject(py)?.hash();
            }
            return py
                .import("fractions")?
                .getattr("Fraction")?
                .call1((value.numer().clone(), value.denom().clone()))?
                .hash();
        }
        use std::hash::{DefaultHasher, Hash, Hasher};
        let mut hasher = DefaultHasher::new();
        self.inner.hash(&mut hasher);
        Ok(hasher.finish() as isize)
    }

    fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, (String,))> {
        let restore = py.get_type::<Self>().getattr("_from_pickle")?.unbind();
        let payload = symrs::serialize_expr(&self.inner).map_err(symrs_error)?;
        Ok((restore, (payload,)))
    }

    #[staticmethod]
    fn _from_pickle(payload: &str) -> PyResult<Self> {
        symrs::deserialize_expr(payload)
            .map(Self::from_expr)
            .map_err(symrs_error)
    }

    fn __richcmp__<'py>(
        slf: PyRef<'py, Self>,
        other: &Bound<'py, PyAny>,
        op: CompareOp,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let relation = match op {
            CompareOp::Eq | CompareOp::Ne => {
                let equal = if let Ok(other) = other.cast::<Self>() {
                    slf.inner == other.borrow().inner
                } else if slf.inner.domain_conditions().is_empty()
                    && let Some(rational) = slf.inner.as_rational()
                    && (other.is_instance_of::<PyInt>()
                        || other.is_instance(&py.import("fractions")?.getattr("Fraction")?)?)
                {
                    *rational == Self::coerce_rational(other)?
                } else {
                    return Ok(py.NotImplemented().into_bound(py));
                };
                let result = if matches!(op, CompareOp::Eq) {
                    equal
                } else {
                    !equal
                };
                return Ok(PyBool::new(py, result).to_owned().into_any());
            }
            CompareOp::Lt => "<",
            CompareOp::Le => "<=",
            CompareOp::Gt => ">",
            CompareOp::Ge => ">=",
        };
        let coerced_other = Self::try_coerce_expr(other)?;
        if slf.inner.domain_conditions().is_empty()
            && let Some(left) = slf.inner.as_rational()
            && let Some(right_expr) = coerced_other.as_ref()
            && right_expr.domain_conditions().is_empty()
            && let Some(right) = right_expr.as_rational()
        {
            let holds = match op {
                CompareOp::Lt => left < right,
                CompareOp::Le => left <= right,
                CompareOp::Gt => left > right,
                CompareOp::Ge => left >= right,
                CompareOp::Eq | CompareOp::Ne => unreachable!("handled above"),
            };
            return Ok(PyBool::new(py, holds).to_owned().into_any());
        }
        let other = if other.is_instance_of::<Self>() || other.is_instance_of::<PyString>() {
            other.clone()
        } else if let Some(other) = coerced_other {
            Bound::new(py, Self::from_expr(other))?.into_any()
        } else {
            return Ok(py.NotImplemented().into_bound(py));
        };
        py.import("symrs.formula")?
            .getattr("Relational")?
            .call1((slf, other, relation))
    }

    fn __abs__(&self) -> PyResult<Self> {
        let bare = self.inner.without_conditions();
        let result = if let Some(value) = bare.as_rational() {
            Expr::from_rational(value.abs()).map_err(symrs_error)?
        } else if matches!(
            bare.view(),
            ExprView::Function { function, args } if function.name() == "I" && args.is_empty()
        ) {
            Expr::integer(1)
        } else {
            Expr::apply("Abs", [self.inner.clone()])
        };
        Ok(Self::from_expr(result.with_conditions(
            self.inner.domain_conditions().iter().cloned(),
        )))
    }

    fn __float__(&self, py: Python<'_>) -> PyResult<f64> {
        use crate::numerics::eval_engine::{
            numeric::{FloatOutcome, Num},
            python_values,
        };
        match python_values::to_float(py, &self.inner, 16)? {
            FloatOutcome::Value(value) => {
                if let Some(real) = value.to_f64() {
                    Ok(real)
                } else if matches!(value, Num::Complex(..) | Num::DecimalComplex(..)) {
                    Err(PyTypeError::new_err(
                        "cannot convert complex expression to float",
                    ))
                } else {
                    Err(PyTypeError::new_err(
                        "expression value is out of float range",
                    ))
                }
            }
            FloatOutcome::Expression(_) => Err(PyTypeError::new_err(
                "cannot convert symbolic expression to float",
            )),
        }
    }

    fn __neg__(&self) -> Self {
        Self::from_expr(Expr::mul([Expr::integer(-1), self.inner.clone()]))
    }

    fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::from_expr(Expr::add([
            self.inner.clone(),
            self.coerce(other)?,
        ])))
    }

    fn __radd__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::from_expr(Expr::add([
            self.coerce(other)?,
            self.inner.clone(),
        ])))
    }

    fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let other = self.coerce(other)?;
        Ok(Self::from_expr(Expr::add([
            self.inner.clone(),
            Expr::mul([Expr::integer(-1), other]),
        ])))
    }

    fn __rsub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let other = self.coerce(other)?;
        Ok(Self::from_expr(Expr::add([
            other,
            Expr::mul([Expr::integer(-1), self.inner.clone()]),
        ])))
    }

    fn __mul__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let Some(other) = Self::try_coerce_expr(other)? else {
            return Ok(py.NotImplemented());
        };
        Ok(Py::new(py, Self::from_expr(Expr::mul([self.inner.clone(), other])))?.into_any())
    }

    fn __rmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::from_expr(Expr::mul([
            self.coerce(other)?,
            self.inner.clone(),
        ])))
    }

    fn __truediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let other = self.coerce(other)?;
        let inverse = Expr::pow(other, -1).map_err(symrs_error)?;
        Ok(Self::from_expr(Expr::mul([self.inner.clone(), inverse])))
    }

    fn __rtruediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let other = self.coerce(other)?;
        let inverse = Expr::pow(self.inner.clone(), -1).map_err(symrs_error)?;
        Ok(Self::from_expr(Expr::mul([other, inverse])))
    }

    fn __pow__(
        &self,
        other: &Bound<'_, PyAny>,
        modulo: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if modulo.is_some() {
            return Err(PyTypeError::new_err(
                "modular exponentiation is not supported",
            ));
        }
        if let Ok(exponent) = other.cast::<PyExpr>() {
            let exponent = &exponent.borrow().inner;
            if let Some(value) = exponent.as_rational() {
                return Ok(Self::from_expr(
                    rational_power(&self.inner, value)?
                        .with_conditions(exponent.domain_conditions().iter().cloned()),
                ));
            }
            return Ok(Self::from_expr(symrs::math::real_power(
                self.inner.clone(),
                exponent.clone(),
            )));
        }
        if let Ok(integer) = other.extract::<BigInt>() {
            return Ok(Self::from_expr(integer_power(&self.inner, &integer)?));
        }
        if let Some(rational) = rational_value(other)? {
            return Ok(Self::from_expr(rational_power(&self.inner, &rational)?));
        }
        if other.is_instance_of::<PyFloat>() {
            let float: f64 = other.extract()?;
            if let Some(rational) = BigRational::from_float(float) {
                return Ok(Self::from_expr(rational_power(&self.inner, &rational)?));
            }
        }
        Err(PyTypeError::new_err(
            "exponents must be integers, rationals, floats, or expressions",
        ))
    }

    /// Returns the structural node kind: rational, symbol, add, mul, pow, rational_pow, or function.
    fn kind(&self) -> &'static str {
        match self.inner.view() {
            ExprView::Rational(_) => "rational",
            ExprView::Symbol(_) => "symbol",
            ExprView::Add(_) => "add",
            ExprView::Mul(_) => "mul",
            ExprView::Pow { .. } => "pow",
            ExprView::RationalPow { .. } => "rational_pow",
            ExprView::Function { .. } => "function",
        }
    }

    /// Returns `(numerator, denominator)` for a rational node.
    fn as_rational(&self) -> Option<(BigInt, BigInt)> {
        self.inner
            .as_rational()
            .map(|value| (value.numer().clone(), value.denom().clone()))
    }

    /// Exact numerator of a rational Expr (raises AttributeError for non-rational Expr).
    #[getter]
    fn numerator(&self) -> PyResult<BigInt> {
        self.inner
            .without_conditions()
            .as_rational()
            .map(|value| value.numer().clone())
            .ok_or_else(|| {
                PyAttributeError::new_err(
                    "numerator is only defined on exact rational expressions; use as_numer_denom() for symbolic expressions",
                )
            })
    }

    /// Exact denominator of a rational Expr (raises AttributeError for non-rational Expr).
    #[getter]
    fn denominator(&self) -> PyResult<BigInt> {
        self.inner
            .without_conditions()
            .as_rational()
            .map(|value| value.denom().clone())
            .ok_or_else(|| {
                PyAttributeError::new_err(
                    "denominator is only defined on exact rational expressions; use as_numer_denom() for symbolic expressions",
                )
            })
    }

    /// Returns the symbol name for a symbol node.
    fn symbol_name(&self) -> Option<String> {
        self.inner
            .as_symbol()
            .map(|symbol| symbol.name().to_owned())
    }

    /// Returns the symbol name for a symbol node (property form).
    #[getter]
    fn name(&self) -> Option<String> {
        self.inner
            .as_symbol()
            .map(|symbol| symbol.name().to_owned())
    }

    /// Returns the canonical domain restrictions carried by this expression.
    #[getter]
    fn conditions(&self) -> Vec<String> {
        let mut rendered = Vec::with_capacity(self.inner.domain_conditions().len());
        for condition in self.inner.domain_conditions() {
            let text = crate::core::assumptions::format_condition(condition);
            if !rendered.contains(&text) {
                rendered.push(text);
            }
        }
        rendered
    }

    /// Returns the value expression with its domain restrictions removed.
    fn without_conditions(&self) -> Self {
        Self::from_expr(self.inner.without_conditions())
    }

    /// Returns the operands of an addition or multiplication.
    fn operands(&self) -> Vec<Self> {
        match self.inner.view() {
            ExprView::Add(terms) | ExprView::Mul(terms) => {
                terms.iter().cloned().map(Self::from_expr).collect()
            }
            _ => Vec::new(),
        }
    }

    /// Returns `(base, exponent)` for an integer power node.
    fn power(&self) -> Option<(Self, BigInt)> {
        match self.inner.view() {
            ExprView::Pow { base, exponent } => {
                Some((Self::from_expr((*base).clone()), exponent.clone()))
            }
            _ => None,
        }
    }

    /// Returns `(base, numerator, denominator)` for a rational power node.
    fn rational_power(&self) -> Option<(Self, BigInt, BigInt)> {
        match self.inner.view() {
            ExprView::RationalPow { base, exponent } => Some((
                Self::from_expr((*base).clone()),
                exponent.numer().clone(),
                exponent.denom().clone(),
            )),
            _ => None,
        }
    }

    /// Returns the function head for a function application.
    fn function_name(&self) -> Option<String> {
        match self.inner.view() {
            ExprView::Function { function, .. } => Some(function.name().to_owned()),
            _ => None,
        }
    }

    /// Returns the arguments of a function application.
    fn function_args(&self) -> Vec<Self> {
        match self.inner.view() {
            ExprView::Function { args, .. } => args.iter().cloned().map(Self::from_expr).collect(),
            _ => Vec::new(),
        }
    }

    /// Returns the free symbols in deterministic name order.
    fn free_symbols(&self) -> Vec<Self> {
        self.free_symbol_values()
    }

    /// Simultaneously substitutes symbols or exact subexpressions, without rewriting replacement values.
    #[pyo3(signature = (mapping_or_old = None, new = None, **kwargs))]
    fn subs(
        &self,
        mapping_or_old: Option<&Bound<'_, PyAny>>,
        new: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let replacements =
            Self::substitution_map_args(mapping_or_old, new, kwargs, Self::substitution_key)?;
        let substituted = self.substitute_replacements(&replacements)?;
        Ok(Self::from_expr(simplify_conditions(substituted.inner)))
    }

    /// Differentiates with respect to one or more variables: `diff(x)`, `diff(x, 2)`, `diff(x, y)`, `diff(x, 2, y, 1)`.
    #[pyo3(signature = (*args, order = None))]
    fn diff(&self, args: &Bound<'_, PyTuple>, order: Option<usize>) -> PyResult<Self> {
        if args.is_empty() {
            return Err(PyTypeError::new_err("diff requires at least one variable"));
        }
        if let Some(order) = order {
            if args.len() != 1 {
                return Err(PyTypeError::new_err(
                    "order keyword cannot be combined with multiple positional arguments",
                ));
            }
            let var = args.get_item(0)?;
            return self.derivative(&var, order);
        }
        let mut current = self.clone();
        let mut index = 0usize;
        while index < args.len() {
            let var = args.get_item(index)?;
            index += 1;
            let count = if index < args.len() {
                let next = args.get_item(index)?;
                if next.is_instance_of::<PyInt>() && !next.is_instance_of::<PyBool>() {
                    let parsed: isize = next.extract()?;
                    if parsed < 0 {
                        return Err(PyValueError::new_err(
                            "derivative order must be nonnegative",
                        ));
                    }
                    index += 1;
                    parsed as usize
                } else {
                    1
                }
            } else {
                1
            };
            if count > 0 {
                current = current.derivative(&var, count)?;
            }
        }
        Ok(current)
    }

    /// Extracts the exact polynomial coefficient of `variable**power`.
    #[pyo3(signature = (variable, power = 1))]
    fn coeff(&self, variable: &Bound<'_, PyAny>, power: u32) -> PyResult<Self> {
        let symbol = Self::coerce_symbol(variable)?;
        match coefficient_in_variable(&self.inner, &symbol, power) {
            PolynomialUtilityOutcome::Value(value) => Ok(Self::from_expr(value)),
            PolynomialUtilityOutcome::NotPolynomial => Err(PyValueError::new_err(format!(
                "expression is not a polynomial in {}",
                symbol.name()
            ))),
            PolynomialUtilityOutcome::Unsupported(reason) => Err(symrs_error(reason)),
        }
    }

    /// Differentiates `order` times with respect to `variable`.
    #[pyo3(signature = (variable, order = 1))]
    fn derivative(&self, variable: &Bound<'_, PyAny>, order: usize) -> PyResult<Self> {
        let symbol = Self::coerce_symbol(variable)?;
        let mut current = self.inner.clone();
        for _ in 0..order {
            current = programming::derivative(
                variable.py(),
                &current,
                &symbol,
                &|callback, node, index| {
                    let result = callback
                        .bind(variable.py())
                        .call1((Self::from_expr(node.clone()), index))?;
                    Self::coerce_expr(&result)
                },
            )?;
        }
        Ok(Self::from_expr(current))
    }

    /// Returns whether the canonical expression has the exact rational value zero.
    fn is_zero(&self) -> bool {
        self.inner.as_rational().is_some_and(Zero::is_zero)
    }

    /// Determines whether the expression is real, or returns `None` if unknown.
    fn is_real(&self) -> PyResult<Option<bool>> {
        crate::core::assumptions::decide_property(&self.inner, "real")
    }

    /// Determines whether the expression is integer, or returns `None` if unknown.
    fn is_integer(&self) -> PyResult<Option<bool>> {
        crate::core::assumptions::decide_property(&self.inner, "integer")
    }

    /// Determines whether the expression is positive, or returns `None` if unknown.
    fn is_positive(&self) -> PyResult<Option<bool>> {
        crate::core::assumptions::decide_property(&self.inner, "positive")
    }

    /// Determines whether the expression is nonnegative, or returns `None` if unknown.
    fn is_nonnegative(&self) -> PyResult<Option<bool>> {
        crate::core::assumptions::decide_property(&self.inner, "nonnegative")
    }

    /// The tags of this symbol or function head, in sorted order.
    fn get_tags(&self) -> Vec<String> {
        symbols::tags(&self.inner)
    }

    /// The user data for a symbol or function head, or `None` for an absent key.
    fn get_symbol_data(&self, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        symbols::data(key.py(), &self.inner, key)
    }

    /// Distributes products and nonnegative integer powers.
    fn expand(&self) -> Self {
        Self::from_expr(expand_expression(&self.inner))
    }

    /// Applies canonical simplification and any provable assumption-dependent branches.
    #[pyo3(signature = (assumptions = None))]
    fn simplify(&self, assumptions: Option<&PyAssumptions>) -> PyResult<Self> {
        Ok(Self::from_expr(simplify_with_assumptions(
            &self.inner,
            assumptions,
        )?))
    }

    /// Runs bounded cost-guided rational, radical, log, trig, and complex simplification.
    #[pyo3(signature = (assumptions = None))]
    fn simplify_full(&self, assumptions: Option<&PyAssumptions>) -> PyResult<Self> {
        let facts = crate::core::assumptions::kernel_assumptions(assumptions, [&self.inner])?;
        let normalized = crate::core::assumptions::canonical_complex_heads(&self.inner)?;
        let result = symrs::simplify_full(&normalized, Some(&facts));
        let result = crate::core::assumptions::bridge_complex_heads(&result)?;
        Ok(Self::from_expr(
            crate::core::assumptions::simplify_conditions_with_assumptions(
                crate::core::assumptions::preserve_source_conditions(&self.inner, result),
                Some(&facts),
            ),
        ))
    }

    /// Tests symbolic mathematical equivalence against `other` via exact simplification.
    #[pyo3(signature = (other, assumptions = None))]
    fn equals(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        assumptions: Option<&PyAssumptions>,
    ) -> PyResult<bool> {
        let other = self.coerce(other)?;
        if self.inner.without_conditions() == other.without_conditions() {
            return Ok(true);
        }
        let facts =
            crate::core::assumptions::kernel_assumptions(assumptions, [&self.inner, &other])?;
        let diff = Expr::add([self.inner.clone(), -other]);
        py.detach(move || {
            if symrs::simplify_full(&diff, Some(&facts))
                .without_conditions()
                .as_rational()
                .is_some_and(Zero::is_zero)
            {
                return Ok(true);
            }
            if let Ok(expanded) = symrs::expand(&diff)
                && symrs::simplify_full(&expanded, Some(&facts))
                    .without_conditions()
                    .as_rational()
                    .is_some_and(Zero::is_zero)
            {
                return Ok(true);
            }
            if crate::support::simplify_expression(&diff, &facts)
                .without_conditions()
                .as_rational()
                .is_some_and(Zero::is_zero)
            {
                return Ok(true);
            }
            if let Ok(combined) = crate::algebra::rational_ops::together(&diff)
                && combined
                    .without_conditions()
                    .as_rational()
                    .is_some_and(Zero::is_zero)
            {
                return Ok(true);
            }
            Ok(false)
        })
    }

    /// Splits the expression into `(numerator, denominator)` over a common denominator.
    fn as_numer_denom(&self) -> PyResult<(Self, Self)> {
        let (num, den) = crate::algebra::rational_ops::as_numer_denom(&self.inner)?;
        Ok((Self::from_expr(num), Self::from_expr(den)))
    }

    /// Symbol declarations retained in the expression, for interoperability.
    fn _symbol_assumptions(&self) -> PyResult<crate::core::assumptions::SymbolDeclarations> {
        symbol_declarations([self.inner.domain_conditions()])
    }

    fn _nonzero_guards(&self) -> Vec<Self> {
        let mut intrinsic = std::collections::HashSet::new();
        let mut seen = std::collections::HashSet::new();
        let mut pending = vec![&self.inner];
        while let Some(node) = pending.pop() {
            if !seen.insert(node) {
                continue;
            }
            pending.extend(node.children());
            let base = match node.view() {
                ExprView::Pow { base, exponent } if exponent.is_negative() => base,
                ExprView::RationalPow { base, exponent } if exponent.is_negative() => base,
                _ => continue,
            };
            let inverse = Expr::pow(base.without_conditions(), -1)
                .expect("a stored negative power has a valid base");
            intrinsic.extend(inverse.domain_conditions().iter().cloned());
        }
        self.inner
            .domain_conditions()
            .iter()
            .filter_map(|condition| match condition {
                symrs::DomainCondition::NonZero(argument) if !intrinsic.contains(condition) => {
                    Some(Self::from_expr(argument.clone()))
                }
                _ => None,
            })
            .collect()
    }

    fn _with_nonzero_guards(&self, arguments: Vec<PyRef<'_, Self>>) -> Self {
        Self::from_expr(
            self.inner.with_conditions(
                arguments
                    .iter()
                    .map(|argument| symrs::DomainCondition::NonZero(argument.inner.clone())),
            ),
        )
    }

    /// Groups terms by powers of `variable`.
    fn collect(&self, variable: &Bound<'_, PyAny>) -> PyResult<Self> {
        let variable = Self::coerce_symbol(variable)?;
        Ok(Self::from_expr(collect(&self.inner, &variable)?))
    }

    /// Factors the expression over Q or over the supplied algebraic extensions.
    #[pyo3(signature = (variable = None, extension = None))]
    fn factor(
        &self,
        py: Python<'_>,
        variable: Option<&Bound<'_, PyAny>>,
        extension: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        crate::algebra::factor::factor_python(py, self, variable, extension)
    }

    /// Returns the monic polynomial GCD with `other` over Q.
    fn gcd(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::from_expr(polynomial_gcd(
            &self.inner,
            &self.coerce(other)?,
        )?))
    }

    /// Expands a Taylor series; `series(x, order)` or `series(x, point, order)`.
    #[pyo3(signature = (variable, second, third = None))]
    fn series(
        &self,
        variable: &Bound<'_, PyAny>,
        second: &Bound<'_, PyAny>,
        third: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let py = variable.py();
        let variable = Self::coerce_symbol(variable)?;
        let order = third.unwrap_or(second).extract::<usize>()?;
        let (source, order) =
            programming::series_source(py, &self.inner, order, |callback, args| {
                let args = PyTuple::new(py, args.iter().cloned().map(Self::from_expr))?;
                let result = callback.bind(py).call1((args,))?;
                let (order, expr) = result.extract::<(usize, Bound<'_, PyAny>)>()?;
                Ok((order, Self::coerce_expr(&expr)?))
            })?;
        let facts = crate::core::assumptions::kernel_assumptions(None, [&self.inner])?;
        let result = if third.is_some() {
            let point = Self::coerce_rational(second)?;
            crate::calculus::series_at_point(&source, &variable, &point, order)?
        } else {
            let series = symrs::taylor_series(&source, &variable, order).map_err(symrs_error)?;
            series.to_expr()
        };
        let normalized = match result.view() {
            ExprView::Add(terms) => Expr::add(
                terms
                    .iter()
                    .map(|term| symrs::combine_fractional_powers(term, Some(&facts))),
            )
            .with_conditions(result.domain_conditions().iter().cloned()),
            _ => symrs::combine_fractional_powers(&result, Some(&facts)),
        };
        let cleaned = crate::core::assumptions::simplify_conditions_with_assumptions(
            normalized,
            Some(&facts),
        );
        Ok(Self::from_expr(cleaned))
    }

    /// Computes a two-sided real limit at a finite point or infinity.
    fn limit(
        &self,
        py: Python<'_>,
        variable: &Bound<'_, PyAny>,
        target: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let variable = Self::coerce_symbol(variable)?;
        let mut target = Self::limit_target(target)?;
        let mut parameter_source = self.inner.clone();
        if let symrs::LimitTarget::AtExpression { point, .. } = &mut target {
            parameter_source =
                parameter_source.with_conditions(point.domain_conditions().iter().cloned());
            *point = crate::core::assumptions::strip_symbol_declarations(point);
        }
        let assumptions =
            crate::core::assumptions::parameter_assumptions(&parameter_source, &variable)?;
        let expression = crate::core::assumptions::strip_symbol_declarations(&self.inner);
        let outcome = py
            .detach(|| {
                symrs::limit_at_with_assumptions(
                    &expression,
                    &variable,
                    target,
                    symrs::LimitLimits::default(),
                    &assumptions,
                )
            })
            .map_err(symrs_error)?;
        let outcome = match outcome {
            symrs::GeneralLimitOutcome::Certified(mut certified) => {
                if let symrs::LimitValue::Finite(expression) = certified.value {
                    certified.value = symrs::LimitValue::Finite(
                        crate::core::assumptions::simplify_conditions_with_assumptions(
                            expression,
                            Some(&assumptions),
                        ),
                    );
                }
                symrs::GeneralLimitOutcome::Certified(certified)
            }
            other => other,
        };
        Self::limit_value(py, outcome)
    }

    /// Integrates a univariate rational expression exactly.
    fn integrate_rational(&self, variable: &Bound<'_, PyAny>) -> PyResult<Self> {
        let variable = Self::coerce_symbol(variable)?;
        let rational =
            symrs::RationalFunction::from_expr_algebraic(&self.inner).map_err(symrs_error)?;
        let integral = symrs::integrate_rational(&rational, &variable).map_err(symrs_error)?;
        let expression = integral
            .to_expr()
            .map_err(symrs_error)?
            .with_conditions(self.inner.domain_conditions().iter().cloned());
        Ok(Self::from_expr(expression))
    }

    /// Integrates with the checked native reduction backend.
    fn integrate_native(&self, variable: &Bound<'_, PyAny>) -> PyResult<Self> {
        let variable = Self::coerce_symbol(variable)?;
        match symrs::integrate_native(&self.inner, &variable).outcome() {
            Ok(certified) => Ok(Self::from_expr(certified.expression().clone())),
            Err(error) => Err(symrs_error(error)),
        }
    }

    /// Integrates with the best available exact backend.
    fn integrate(&self, variable: &Bound<'_, PyAny>) -> PyResult<Self> {
        let variable = Self::coerce_symbol(variable)?;
        Ok(Self::from_expr(
            integrate_with_overview(&self.inner, &variable)?.0,
        ))
    }

    /// Returns `(antiderivative, overview, steps)` for the given variable.
    fn integrate_with_steps(
        &self,
        variable: &Bound<'_, PyAny>,
    ) -> PyResult<(Self, PyStepOverview, Vec<String>)> {
        let variable = Self::coerce_symbol(variable)?;
        let (result, overview) = integrate_with_overview(&self.inner, &variable)?;
        let steps = overview.step_list();
        Ok((Self::from_expr(result), overview, steps))
    }

    /// Combines additive rational terms over a single common denominator.
    #[pyo3(signature = (*, conditions = true))]
    fn together(&self, conditions: bool) -> PyResult<Self> {
        let combined = together(&self.inner)?;
        Ok(Self::from_expr(if conditions {
            combined
        } else {
            combined.without_conditions()
        }))
    }

    /// Cancels common polynomial factors between numerators and denominators.
    #[pyo3(signature = (*, conditions = true))]
    fn cancel(&self, conditions: bool) -> PyResult<Self> {
        let cancelled = cancel(&self.inner)?;
        Ok(Self::from_expr(if conditions {
            cancelled
        } else {
            cancelled.without_conditions()
        }))
    }

    /// Computes the partial-fraction decomposition with respect to `variable`.
    fn apart(&self, variable: &Bound<'_, PyAny>) -> PyResult<Self> {
        let variable = Self::coerce_symbol(variable)?;
        apart(&self.inner, &variable, &[]).map(Self::from_expr)
    }

    /// Converts an expanded polynomial expression into a first-class `Polynomial`.
    #[pyo3(signature = (vars = None))]
    fn to_polynomial(&self, vars: Option<&Bound<'_, PyAny>>) -> PyResult<PyPolynomial> {
        py_polynomial_from_expr(self, vars)
    }

    /// Converts to a rational polynomial over the supplied variable order.
    #[pyo3(signature = (vars = None))]
    fn to_rational_polynomial(
        &self,
        vars: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyRationalPolynomial> {
        crate::algebra::rational_poly::to_rational_polynomial(self, vars)
    }

    /// Certifies the zero-based `index`th real root of this rational polynomial.
    #[pyo3(signature = (index, variable = None))]
    fn root(&self, index: usize, variable: Option<&Bound<'_, PyAny>>) -> PyResult<PyAlgebraicRoot> {
        crate::algebra::extension::root(self, index, variable)
    }
    /// Builds an evaluator over the declared variables with optional sub-functions.
    #[pyo3(signature = (variables, functions = None))]
    fn evaluator(
        &self,
        variables: &Bound<'_, PyAny>,
        functions: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<crate::numerics::eval_engine::bindings::PyEvaluator> {
        Self::build_evaluator(vec![self.inner.clone()], variables, functions)
    }

    /// Builds one evaluator sharing CSE across several expressions.
    #[staticmethod]
    #[pyo3(signature = (expressions, variables, functions = None))]
    fn evaluator_multiple(
        expressions: &Bound<'_, PyAny>,
        variables: &Bound<'_, PyAny>,
        functions: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<crate::numerics::eval_engine::bindings::PyEvaluator> {
        let expressions = expressions
            .try_iter()?
            .map(|expr| Self::coerce_expr(&expr?))
            .collect::<PyResult<Vec<_>>>()?;
        Self::build_evaluator(expressions, variables, functions)
    }

    /// Evaluates constant subexpressions at the requested decimal precision.
    #[pyo3(signature = (decimal_digits = 16))]
    fn to_float(&self, py: Python<'_>, decimal_digits: u32) -> PyResult<Py<PyAny>> {
        use crate::numerics::eval_engine::{numeric::FloatOutcome, python_values};
        match python_values::to_float(py, &self.inner, decimal_digits)? {
            FloatOutcome::Value(value) => {
                python_values::number_to_python(py, &value, decimal_digits)
            }
            FloatOutcome::Expression(value) => Ok(Py::new(py, Self::from_expr(value))?.into_any()),
        }
    }

    /// Evaluates the expression with explicit bindings, including subexpressions.
    #[pyo3(signature = (bindings, decimal_digit_precision = None))]
    fn evaluate(
        &self,
        py: Python<'_>,
        bindings: &Bound<'_, PyDict>,
        decimal_digit_precision: Option<u32>,
    ) -> PyResult<Py<PyAny>> {
        crate::numerics::eval_engine::python_values::evaluate(
            &self.inner,
            py,
            bindings,
            decimal_digit_precision,
            Self::coerce_expr,
        )
    }

    /// Evaluates the expression in binary64 at the given symbol environment.
    fn eval_f64(&self, environment: &Bound<'_, PyDict>) -> PyResult<f64> {
        crate::core::assumptions::eval_real_sample(&self.inner, Self::real_bindings(environment)?)
    }

    /// Compiles a register evaluator for repeated binary64 calls.
    fn compile(
        &self,
        variables: &Bound<'_, PyAny>,
    ) -> PyResult<crate::numerics::compiled::PyCompiledExpr> {
        crate::numerics::compiled::PyCompiledExpr::compile(
            &self.inner,
            PyExpr::coerce_symbols(variables)?,
        )
    }
    /// Solves linear or polynomial equations for the declared variables.
    #[staticmethod]
    #[pyo3(signature = (equations, vars = None, domain = None, *, variables = None, dict = true))]
    fn solve(
        py: Python<'_>,
        equations: &Bound<'_, PyAny>,
        vars: Option<&Bound<'_, PyAny>>,
        domain: Option<&Bound<'_, PyAny>>,
        variables: Option<&Bound<'_, PyAny>>,
        dict: bool,
    ) -> PyResult<Py<PyAny>> {
        crate::solvers::solve::solve_python(py, equations, vars, domain, variables, dict)
    }

    /// Returns the coarse structural kind of the expression.
    fn get_type(&self) -> AtomType {
        AtomType::from(self.inner.atom_kind())
    }

    /// Returns the coarse structural kind of the expression (property form).
    #[getter]
    fn atom_type(&self) -> AtomType {
        self.get_type()
    }

    /// Number of AST children: zero for leaves, two for powers.
    fn __len__(&self) -> usize {
        ast_children(&self.inner).len()
    }

    /// Expressions are always truthy; only their AST length is exposed.
    fn __bool__(&self) -> bool {
        true
    }

    /// Returns the child at `index`, supporting negative indices.
    fn __getitem__(&self, index: isize) -> PyResult<Self> {
        let children = ast_children(&self.inner);
        let length = children.len();
        let normalized = if index < 0 {
            length as isize + index
        } else {
            index
        };
        let index = usize::try_from(normalized)
            .ok()
            .filter(|index| *index < length)
            .ok_or_else(|| PyIndexError::new_err("expression child index out of range"))?;
        Ok(Self::from_expr(children[index].clone()))
    }

    /// Iterates over AST children in canonical order.
    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let children = ast_children(&self.inner)
            .into_iter()
            .map(Self::from_expr)
            .collect::<Vec<_>>();
        let list = PyList::new(py, children)?;
        Ok(list.try_iter()?.into_any().unbind())
    }
}

/// Coarse structural classification of an expression node.
#[pyclass(eq, eq_int, frozen, name = "AtomType", module = "symrs")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomType {
    Num,
    Var,
    Add,
    Mul,
    Pow,
    Fn,
}

impl From<AtomKind> for AtomType {
    fn from(kind: AtomKind) -> Self {
        match kind {
            AtomKind::Num => Self::Num,
            AtomKind::Var => Self::Var,
            AtomKind::Add => Self::Add,
            AtomKind::Mul => Self::Mul,
            AtomKind::Pow => Self::Pow,
            AtomKind::Fn => Self::Fn,
        }
    }
}

#[pymethods]
impl AtomType {
    fn __str__(&self) -> &'static str {
        match self {
            Self::Num => "Num",
            Self::Var => "Var",
            Self::Add => "Add",
            Self::Mul => "Mul",
            Self::Pow => "Pow",
            Self::Fn => "Fn",
        }
    }

    fn __repr__(&self) -> String {
        format!("AtomType.{}", self.__str__())
    }
}

fn ast_children(expression: &Expr) -> Vec<Expr> {
    match expression.view() {
        ExprView::Rational(_) | ExprView::Symbol(_) => Vec::new(),
        ExprView::Add(terms) | ExprView::Mul(terms) => terms.to_vec(),
        ExprView::Pow { base, exponent } => {
            vec![base.clone(), Expr::integer(exponent.clone())]
        }
        ExprView::RationalPow { base, exponent } => {
            vec![
                base.clone(),
                Expr::from_normalized_rational(exponent.clone()),
            ]
        }
        ExprView::Function { args, .. } => args.to_vec(),
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<AtomType>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::types::{PySet, PySetMethods};

    fn canceled_quotient(variable: &Expr) -> Expr {
        Expr::mul([variable.clone(), Expr::pow(variable.clone(), -1).unwrap()])
    }

    #[test]
    fn equality_and_hash_distinguish_partial_and_total_scalar_values() {
        Python::initialize();
        Python::attach(|py| {
            let x = Expr::symbol("x");
            let partial = Bound::new(py, PyExpr::from_expr(canceled_quotient(&x))).unwrap();
            let one = Bound::new(py, PyExpr::from_expr(Expr::integer(1))).unwrap();
            assert!(!partial.eq(&one).unwrap());
            assert!(!partial.eq(1).unwrap());
            let seen = PySet::new(py, [&partial, &one]).unwrap();
            assert_eq!(seen.len(), 2);
        });
    }

    #[test]
    fn exact_scalars_use_python_numeric_hash_and_dictionary_lookup() {
        Python::initialize();
        Python::attach(|py| {
            let fractions = py.import("fractions").unwrap().getattr("Fraction").unwrap();
            for (numerator, denominator) in [(-1, 1), (1, 1), (5, 23), (i64::MAX, 1)] {
                let value = Bound::new(
                    py,
                    PyExpr::from_expr(Expr::rational(numerator, denominator).unwrap()),
                )
                .unwrap();
                let equivalent = fractions.call1((numerator, denominator)).unwrap();
                assert!(value.eq(&equivalent).unwrap());
                assert_eq!(value.hash().unwrap(), equivalent.hash().unwrap());
                let dict = PyDict::new(py);
                dict.set_item(&value, "found").unwrap();
                assert_eq!(
                    dict.get_item(equivalent)
                        .unwrap()
                        .unwrap()
                        .extract::<String>()
                        .unwrap(),
                    "found"
                );
                if denominator == 1 {
                    assert_eq!(
                        dict.get_item(numerator)
                            .unwrap()
                            .unwrap()
                            .extract::<String>()
                            .unwrap(),
                        "found"
                    );
                }
            }
        });
    }

    #[test]
    fn bridge_preserves_nonzero_conditions_invisible_in_the_value() {
        let x = Expr::symbol("x");
        let source = PyExpr::from_expr(canceled_quotient(&x));
        let guards = source._nonzero_guards();
        assert_eq!(guards.len(), 1);
        assert_eq!(guards[0].inner, x);
        let ordinary_inverse = PyExpr::from_expr(Expr::pow(x, -1).unwrap());
        assert!(ordinary_inverse._nonzero_guards().is_empty());
    }

    #[test]
    fn versioned_pickle_payload_restores_conditions_and_exact_symbols() {
        Python::initialize();
        Python::attach(|py| {
            let x = Expr::symbol("test::x");
            let source = PyExpr::from_expr(canceled_quotient(&x) + Expr::rational(1, 3).unwrap());
            let (restore, args) = source.__reduce__(py).unwrap();
            let result = restore.call1(py, args).unwrap();
            assert_eq!(
                result.extract::<PyRef<'_, PyExpr>>(py).unwrap().inner,
                source.inner
            );
        });
    }
}
