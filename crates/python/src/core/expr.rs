//! Python-visible expression wrapper and exact-value coercion.

#![allow(clippy::mutable_key_type)] // Expr keys have only a derived hash cache.

use std::collections::{BTreeMap, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyDict, PyFloat, PyInt};
use symrs::traversal::substitute_applications;
use symrs::{
    Expr, ExprError, GeneralLimitOutcome, LimitDirection, LimitTarget, LimitValue, Symbol,
};

use crate::support::{rational_value, symrs_error, type_error};

/// How a sub-function definition is lowered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Inlining {
    Auto,
    Always,
    Never,
}

impl Inlining {
    /// Parses the Python-facing spelling.
    pub(crate) fn parse(value: &str) -> Result<Self, String> {
        match value {
            "auto" => Ok(Self::Auto),
            "always" => Ok(Self::Always),
            "never" => Ok(Self::Never),
            other => Err(format!(
                "inlining must be 'auto', 'always' or 'never', got {other:?}"
            )),
        }
    }
}

/// A user-defined sub-function available during lowering.
#[derive(Clone, Debug)]
pub(crate) struct FunctionDef {
    pub(crate) name: String,
    pub(crate) params: Vec<Symbol>,
    pub(crate) body: Expr,
    pub(crate) inlining: Inlining,
    pub(crate) tags: Vec<String>,
}

impl PartialEq for FunctionDef {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name && self.params == other.params && self.body == other.body
    }
}

/// An exact symbolic expression.
#[pyclass(frozen, name = "Expr", module = "symrs", subclass)]
#[derive(Clone)]
pub struct PyExpr {
    pub(crate) inner: Expr,
}

impl PyExpr {
    pub(crate) fn from_expr(inner: Expr) -> Self {
        Self { inner }
    }

    pub(crate) fn coerce(&self, other: &Bound<'_, PyAny>) -> PyResult<Expr> {
        Self::coerce_expr(other)
    }

    pub(crate) fn coerce_expr(value: &Bound<'_, PyAny>) -> PyResult<Expr> {
        Self::try_coerce_expr(value)?
            .ok_or_else(|| type_error(value, "symrs.Expr, int, or fractions.Fraction"))
    }

    /// Tries exact coercion, distinguishing unsupported operands from invalid values.
    pub(crate) fn try_coerce_expr(value: &Bound<'_, PyAny>) -> PyResult<Option<Expr>> {
        if let Ok(expression) = value.cast::<PyExpr>() {
            return Ok(Some(expression.borrow().inner.clone()));
        }
        if value.is_instance_of::<PyInt>() {
            let integer: BigInt = value.extract()?;
            return Ok(Some(Expr::integer(integer)));
        }
        if value.is_exact_instance_of::<PyFloat>() {
            return Err(PyTypeError::new_err(
                "Python float is not an exact symbolic operand; use Q(num, den) or fractions.Fraction(num, den), for example Q(1, 2) for 0.5",
            ));
        }
        if let Some(rational) = rational_value(value)? {
            return Expr::from_rational(rational).map(Some).map_err(symrs_error);
        }
        if is_numpy_integer(value)? {
            let integer: BigInt = value.call_method0("__index__")?.extract()?;
            return Ok(Some(Expr::integer(integer)));
        }
        Ok(None)
    }

    /// Extracts a symbol from an expression-symbol node or a string.
    pub(crate) fn coerce_symbol(value: &Bound<'_, PyAny>) -> PyResult<Symbol> {
        if let Ok(expression) = value.cast::<PyExpr>() {
            let expression = expression.borrow();
            if let Some(symbol) = expression.inner.as_symbol() {
                return Ok(symbol.clone());
            }
            return Err(PyTypeError::new_err("expected a symbol expression"));
        }
        if let Ok(name) = value.extract::<String>() {
            return Ok(Symbol::new(name));
        }
        Err(type_error(value, "symbol expression or str"))
    }

    /// Extracts an exact rational from a Python integer or `Fraction`.
    pub(crate) fn coerce_rational(value: &Bound<'_, PyAny>) -> PyResult<BigRational> {
        if let Ok(integer) = value.extract::<BigInt>() {
            return Ok(BigRational::from_integer(integer));
        }
        if let Some(rational) = rational_value(value)? {
            return Ok(rational);
        }
        Err(type_error(value, "int or fractions.Fraction"))
    }

    /// Reads real sample bindings without rounding away declaration-relevant bits.
    pub(crate) fn real_bindings(
        environment: &Bound<'_, PyDict>,
    ) -> PyResult<BTreeMap<Symbol, BigRational>> {
        let mut result = BTreeMap::new();
        for (key, value) in environment.iter() {
            let symbol = Self::coerce_symbol(&key)?;
            let exact = if value.is_instance_of::<PyInt>() {
                BigRational::from_integer(value.extract()?)
            } else {
                BigRational::from_float(value.extract::<f64>()?)
                    .ok_or_else(|| PyValueError::new_err("numeric bindings must be finite"))?
            };
            result.insert(symbol, exact);
        }
        Ok(result)
    }

    pub(crate) fn substitution_map_args<Key: Eq + std::hash::Hash + std::fmt::Display>(
        mapping_or_old: Option<&Bound<'_, PyAny>>,
        new: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
        key: fn(&Bound<'_, PyAny>) -> PyResult<Key>,
    ) -> PyResult<HashMap<Key, Expr>> {
        let mut replacements = HashMap::new();
        match (mapping_or_old, new) {
            (Some(old), Some(replacement)) => {
                insert_replacement(
                    &mut replacements,
                    key(old)?,
                    Self::coerce_expr(replacement)?,
                )?;
            }
            (Some(mapping), None) => {
                for item in mapping.call_method0("items")?.try_iter()? {
                    let item = item?;
                    insert_replacement(
                        &mut replacements,
                        key(&item.get_item(0)?)?,
                        Self::coerce_expr(&item.get_item(1)?)?,
                    )?;
                }
            }
            (None, Some(_)) => {
                return Err(PyTypeError::new_err(
                    "subs requires a key when passing a replacement value",
                ));
            }
            (None, None) => {}
        }
        if let Some(kwargs) = kwargs {
            for (name, value) in kwargs.iter() {
                insert_replacement(&mut replacements, key(&name)?, Self::coerce_expr(&value)?)?;
            }
        }
        Ok(replacements)
    }

    pub(crate) fn substitution_key(value: &Bound<'_, PyAny>) -> PyResult<Expr> {
        if let Ok(name) = value.extract::<String>() {
            return Ok(Expr::symbol(name));
        }
        let key = Self::coerce_expr(value)?;
        if key.as_symbol().is_some() {
            Ok(key.without_conditions())
        } else {
            Ok(key)
        }
    }

    pub(crate) fn substitute_replacements(
        &self,
        replacements: &HashMap<Expr, Expr>,
    ) -> PyResult<Self> {
        Self::substitute_expression(&self.inner, replacements)
            .map(Self::from_expr)
            .map_err(symrs_error)
    }

    pub(crate) fn substitute_expression(
        expression: &Expr,
        replacements: &HashMap<Expr, Expr>,
    ) -> Result<Expr, ExprError> {
        substitute_applications(
            expression,
            replacements,
            super::scoped_substitution::scope_derivative_substitution,
            Self::rebuild_substituted_function,
        )
    }

    pub(crate) fn free_symbol_values(&self) -> Vec<PyExpr> {
        super::scoped_substitution::free_symbols_after_substitution(&self.inner)
            .into_iter()
            .map(|symbol| Self::from_expr(Expr::symbol(symbol.name())))
            .collect()
    }

    pub(crate) fn rebuild_substituted_function(
        name: &str,
        args: Vec<Expr>,
    ) -> Result<Expr, ExprError> {
        if matches!(name, "real_power" | "principal_power")
            && let [base, exponent] = args.as_slice()
            && let Some(value) = exponent.as_rational().filter(|value| value.is_integer())
        {
            return Ok(Expr::pow(base.clone(), value.numer().clone())?
                .with_conditions(exponent.domain_conditions().iter().cloned()));
        }
        let at_regular_origin = match (name, args.as_slice()) {
            ("exp", [argument]) => argument.without_conditions().is_zero(),
            ("HypergeometricPFQ", [p, q, parameters @ .., argument]) => {
                argument.without_conditions().is_zero()
                    && regular_hypergeometric_parameters(p, q, parameters)
            }
            _ => false,
        };
        if at_regular_origin {
            return Ok(Expr::integer(1).with_conditions(
                args.iter()
                    .flat_map(|x| x.domain_conditions().iter().cloned()),
            ));
        }
        Ok(Expr::apply(name, args))
    }

    /// Coerces a Python iterable of symbols.
    pub(crate) fn coerce_symbols(values: &Bound<'_, PyAny>) -> PyResult<Vec<Symbol>> {
        let mut symbols = Vec::new();
        for value in values.try_iter()? {
            symbols.push(Self::coerce_symbol(&value?)?);
        }
        Ok(symbols)
    }

    /// Coerces optional evaluator sub-function definitions.
    pub(crate) fn coerce_function_defs(
        functions: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<FunctionDef>> {
        functions
            .map(|functions| {
                functions
                    .try_iter()?
                    .map(|definition| {
                        let definition = definition?;
                        let definition =
                            definition.cast::<PyFunctionDefinition>().map_err(|_| {
                                PyTypeError::new_err(
                                    "functions must contain FunctionDefinition objects",
                                )
                            })?;
                        Ok(definition.borrow().definition.clone())
                    })
                    .collect()
            })
            .unwrap_or_else(|| Ok(Vec::new()))
    }

    /// Coerces a mapping or iterable of `(pattern, replacement)` pairs.
    pub(crate) fn coerce_expression_pairs(value: &Bound<'_, PyAny>) -> PyResult<Vec<(Expr, Expr)>> {
        let pairs = if value.hasattr("items")? {
            value.call_method0("items")?
        } else {
            value.clone()
        };
        let mut rules = Vec::new();
        for pair in pairs.try_iter()? {
            let pair = pair?;
            rules.push((
                Self::coerce_expr(&pair.get_item(0)?)?,
                Self::coerce_expr(&pair.get_item(1)?)?,
            ));
        }
        Ok(rules)
    }

    pub(crate) fn limit_target(value: &Bound<'_, PyAny>) -> PyResult<LimitTarget> {
        if let Ok(name) = value.extract::<String>() {
            return match name.as_str() {
                "inf" | "+inf" | "oo" | "+oo" | "infinity" | "+infinity" => {
                    Ok(LimitTarget::PositiveInfinity)
                }
                "-inf" | "-oo" | "-infinity" => Ok(LimitTarget::NegativeInfinity),
                other => Err(PyValueError::new_err(format!(
                    "unsupported limit target {other:?}; use an exact expression, number, or ±oo"
                ))),
            };
        }
        if value.is_instance_of::<PyFloat>() {
            let float: f64 = value.extract()?;
            if float.is_infinite() {
                return Ok(if float.is_sign_positive() {
                    LimitTarget::PositiveInfinity
                } else {
                    LimitTarget::NegativeInfinity
                });
            }
            if float.is_nan() {
                return Err(PyValueError::new_err("limit target must not be NaN"));
            }
            let point = BigRational::from_float(float).ok_or_else(|| {
                PyValueError::new_err("limit target is not representable exactly")
            })?;
            return Ok(LimitTarget::AtRational {
                point,
                direction: LimitDirection::Both,
            });
        }
        if let Ok(expression) = value.cast::<PyExpr>() {
            let point = expression.borrow().inner.clone();
            if let Some(value) = point
                .as_rational()
                .filter(|_| point.domain_conditions().is_empty())
            {
                return Ok(LimitTarget::AtRational {
                    point: value.clone(),
                    direction: LimitDirection::Both,
                });
            }
            return Ok(LimitTarget::AtExpression {
                point,
                direction: LimitDirection::Both,
            });
        }
        let point = PyExpr::coerce_rational(value)?;
        Ok(LimitTarget::AtRational {
            point,
            direction: LimitDirection::Both,
        })
    }

    pub(crate) fn limit_value(py: Python<'_>, outcome: GeneralLimitOutcome) -> PyResult<Py<PyAny>> {
        match outcome {
            GeneralLimitOutcome::Certified(certified) => match certified.value {
                LimitValue::Finite(expression) => Ok(PyExpr::from_expr(expression)
                    .into_pyobject(py)?
                    .into_any()
                    .unbind()),
                LimitValue::Infinite(symrs::LimitSign::Positive) => {
                    Ok(f64::INFINITY.into_pyobject(py)?.into_any().unbind())
                }
                LimitValue::Infinite(symrs::LimitSign::Negative) => {
                    Ok(f64::NEG_INFINITY.into_pyobject(py)?.into_any().unbind())
                }
                LimitValue::Divergent => Err(PyValueError::new_err("limit does not exist")),
            },
            GeneralLimitOutcome::NoApproach(_) => {
                Err(PyValueError::new_err("limit has no source-domain approach"))
            }
            GeneralLimitOutcome::Unknown => Err(PyValueError::new_err("limit is undetermined")),
            GeneralLimitOutcome::Unsupported => Err(PyValueError::new_err(
                "limit is outside the supported grammar",
            )),
            GeneralLimitOutcome::ResourceLimit => {
                Err(PyValueError::new_err("limit exceeded its resource budget"))
            }
        }
    }
}

/// A sub-function definition used while lowering an evaluator.
#[pyclass(frozen, name = "FunctionDefinition", module = "symrs")]
#[derive(Clone)]
pub struct PyFunctionDefinition {
    pub(crate) definition: FunctionDef,
}

impl PyFunctionDefinition {
    pub(crate) fn from_python(
        symbol: &Bound<'_, PyAny>,
        params: &Bound<'_, PyAny>,
        body: &Bound<'_, PyAny>,
        inlining: &str,
    ) -> PyResult<Self> {
        let name = match PyExpr::coerce_symbol(symbol) {
            Ok(symbol) => symbol.name().to_owned(),
            Err(_) => symbol.extract::<String>()?,
        };
        let mut parameters = Vec::new();
        for parameter in params.try_iter()? {
            parameters.push(PyExpr::coerce_symbol(&parameter?)?);
        }
        let body = PyExpr::coerce_expr(body)?;
        Ok(Self {
            definition: FunctionDef {
                name,
                params: parameters,
                body,
                inlining: Inlining::parse(inlining).map_err(PyValueError::new_err)?,
                tags: Vec::new(),
            },
        })
    }
}

#[pymethods]
impl PyFunctionDefinition {
    #[new]
    #[pyo3(signature = (symbol, params, body, inlining = "auto"))]
    fn new(
        symbol: &Bound<'_, PyAny>,
        params: &Bound<'_, PyAny>,
        body: &Bound<'_, PyAny>,
        inlining: &str,
    ) -> PyResult<Self> {
        Self::from_python(symbol, params, body, inlining)
    }

    /// Declared sub-function name.
    #[getter]
    fn name(&self) -> String {
        self.definition.name.clone()
    }

    /// Declared parameter names.
    #[getter]
    fn params(&self) -> Vec<String> {
        self.definition
            .params
            .iter()
            .map(|parameter| parameter.name().to_owned())
            .collect()
    }

    /// Sub-function body.
    #[getter]
    fn body(&self) -> PyExpr {
        PyExpr::from_expr(self.definition.body.clone())
    }

    /// Lowering policy: 'auto', 'always' or 'never'.
    #[getter]
    fn inlining(&self) -> String {
        match self.definition.inlining {
            Inlining::Auto => "auto",
            Inlining::Always => "always",
            Inlining::Never => "never",
        }
        .to_owned()
    }

    fn _repr_latex_(&self) -> String {
        let definition = &self.definition;
        let parameters = definition
            .params
            .iter()
            .map(|s| super::latex::symbol_latex(s.name()))
            .collect::<Vec<_>>()
            .join(", ");
        super::latex::inline_math(&format!(
            r"{}\left({parameters}\right) := {}",
            super::latex::symbol_latex(&definition.name),
            super::latex::latex(&definition.body)
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "FunctionDefinition({}({}), inlining={:?})",
            self.definition.name,
            self.definition
                .params
                .iter()
                .map(|parameter| parameter.name().to_owned())
                .collect::<Vec<_>>()
                .join(", "),
            self.inlining()
        )
    }
}

fn regular_hypergeometric_parameters(p: &Expr, q: &Expr, parameters: &[Expr]) -> bool {
    let count = |value: &Expr| {
        value
            .as_rational()
            .filter(|value| value.is_integer())
            .and_then(|value| value.to_integer().to_usize())
    };
    let (Some(p), Some(q)) = (count(p), count(q)) else {
        return false;
    };
    if p.checked_add(q) != Some(parameters.len()) || p > q + 1 {
        return false;
    }
    parameters[p..].iter().all(|parameter| {
        parameter
            .as_rational()
            .is_some_and(|value| !value.is_integer() || value.is_positive())
    })
}

fn is_numpy_integer(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if value.is_instance_of::<pyo3::types::PyBool>() {
        return Ok(false);
    }
    let Ok(module) = value.get_type().getattr("__module__") else {
        return Ok(false);
    };
    let Ok(name) = module.extract::<String>() else {
        return Ok(false);
    };
    if name != "numpy" && !name.starts_with("numpy.") {
        return Ok(false);
    }
    value.hasattr("__index__")
}

fn insert_replacement<Key: Eq + std::hash::Hash + std::fmt::Display>(
    replacements: &mut HashMap<Key, Expr>,
    key: Key,
    value: Expr,
) -> PyResult<()> {
    match replacements.entry(key) {
        std::collections::hash_map::Entry::Vacant(entry) => {
            entry.insert(value);
            Ok(())
        }
        std::collections::hash_map::Entry::Occupied(entry) if entry.get() != &value => Err(
            PyValueError::new_err(format!("conflicting substitutions for {}", entry.key())),
        ),
        std::collections::hash_map::Entry::Occupied(_) => Ok(()),
    }
}
