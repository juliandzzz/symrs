//! Deferred wildcard restrictions and their composition.
//!
//! This module is the Python-independent restriction domain: callers hand in
//! already-coerced kernel expressions and a `WrapValue` adapter used only for
//! user callbacks, so no binding-type reference can tangle the domain.

use std::cmp::Ordering;
use std::sync::{Arc, Mutex};

use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyDict};
use symrs::pattern::{Comparison, ConditionValue, PatternCondition};
use symrs::{Bindings, Expr, ExprView};

use crate::expression_api::AtomType;

use super::replace::is_wildcard;

pub(crate) type FailureSlot = Arc<Mutex<Option<PyErr>>>;

/// Converts a kernel expression into a Python value for user callbacks.
pub(crate) type WrapValue = fn(Python<'_>, Expr) -> PyResult<Py<PyAny>>;

/// The kernel condition and callback error slots of one restriction.
pub(crate) struct RestrictionParts {
    condition: PatternCondition,
    failures: Vec<FailureSlot>,
}

/// A deferred restriction on the values bound by a pattern.
#[pyclass(frozen, name = "PatternRestriction", module = "symrs")]
#[derive(Clone)]
pub struct PyPatternRestriction {
    condition: PatternCondition,
    failures: Vec<FailureSlot>,
}

impl PyPatternRestriction {
    pub(crate) fn from_parts(parts: RestrictionParts) -> Self {
        Self {
            condition: parts.condition,
            failures: parts.failures,
        }
    }

    pub(crate) fn condition(&self) -> PatternCondition {
        self.condition.clone()
    }

    /// Raises the first Python error raised by a callback on this restriction.
    pub(crate) fn check_error(&self) -> PyResult<()> {
        for slot in &self.failures {
            if let Some(error) = slot
                .lock()
                .expect("pattern restriction failure lock")
                .take()
            {
                return Err(error);
            }
        }
        Ok(())
    }

    pub(crate) fn conjunction(&self, other: &Self) -> Self {
        let mut failures = self.failures.clone();
        failures.extend(other.failures.iter().cloned());
        Self {
            condition: PatternCondition::And(vec![self.condition.clone(), other.condition.clone()]),
            failures,
        }
    }

    pub(crate) fn disjunction(&self, other: &Self) -> Self {
        let mut failures = self.failures.clone();
        failures.extend(other.failures.iter().cloned());
        Self {
            condition: PatternCondition::Or(vec![self.condition.clone(), other.condition.clone()]),
            failures,
        }
    }

    pub(crate) fn negated(&self) -> Self {
        Self {
            condition: PatternCondition::Not(Box::new(self.condition.clone())),
            failures: self.failures.clone(),
        }
    }
}

fn parts(condition: PatternCondition) -> RestrictionParts {
    RestrictionParts {
        condition,
        failures: Vec::new(),
    }
}

fn callback_parts(condition: PatternCondition, failure: FailureSlot) -> RestrictionParts {
    RestrictionParts {
        condition,
        failures: vec![failure],
    }
}

/// Restricts the wildcard to a matched length in `[min, max]`.
pub(crate) fn req_len(name: String, min: usize, max: Option<usize>) -> PyResult<RestrictionParts> {
    if max.is_some_and(|max| max < min) {
        return Err(PyValueError::new_err(
            "req_len maximum must be greater than or equal to its minimum",
        ));
    }
    let condition = PatternCondition::Custom(Arc::new(move |bindings| {
        bindings.get(&name).is_some_and(|value| {
            let length = value_length(value);
            length >= min && max.is_none_or(|max| length <= max)
        })
    }));
    Ok(parts(condition))
}

/// Restricts the wildcard to a structural atom type.
pub(crate) fn req_type(name: String, atom_type: AtomType) -> RestrictionParts {
    parts(on(name, PatternCondition::AtomKind(atom_kind(atom_type))))
}

/// Restricts the wildcard to a symbol or function carrying `tag`.
pub(crate) fn req_tag(name: String, tag: &str) -> RestrictionParts {
    let tag = tag.to_owned();
    let condition = PatternCondition::Custom(Arc::new(move |bindings| {
        bindings
            .get(&name)
            .is_some_and(|value| crate::core::symbols::has_tag(value, &tag))
    }));
    parts(condition)
}

/// Restricts the wildcard to exactly `expected`.
pub(crate) fn req_value(name: String, expected: Expr) -> RestrictionParts {
    parts(literal_condition(name, expected, Comparison::Equal))
}

/// Restricts the wildcard with a user callback.
pub(crate) fn req_callback(name: String, callback: Py<PyAny>, wrap: WrapValue) -> RestrictionParts {
    let failure = new_failure_slot();
    let slot = Arc::clone(&failure);
    let condition = PatternCondition::Custom(Arc::new(move |bindings| {
        let Some(value) = bindings.get(&name) else {
            return false;
        };
        match call_unary(wrap, &callback, value) {
            Ok(Some(accepted)) => accepted,
            Ok(None) => false,
            Err(error) => {
                record_failure(&slot, error);
                false
            }
        }
    }));
    callback_parts(condition, failure)
}

/// Compares two wildcard bindings with a built-in operator.
pub(crate) fn req_cmp_operator(
    name: String,
    other: String,
    comparison: Comparison,
) -> RestrictionParts {
    parts(cross_condition(name, other, comparison))
}

/// Compares two wildcard bindings with a user callback.
pub(crate) fn req_cmp_callback(
    name: String,
    other: String,
    callback: Py<PyAny>,
    wrap: WrapValue,
) -> RestrictionParts {
    let failure = new_failure_slot();
    let slot = Arc::clone(&failure);
    let condition = PatternCondition::Custom(Arc::new(move |bindings| {
        let (Some(left), Some(right)) = (bindings.get(&name), bindings.get(&other)) else {
            return false;
        };
        match call_binary(wrap, &callback, left, right) {
            Ok(Some(accepted)) => accepted,
            Ok(None) => false,
            Err(error) => {
                record_failure(&slot, error);
                false
            }
        }
    }));
    callback_parts(condition, failure)
}

/// Restricts the wildcard to values containing `needle`.
pub(crate) fn contains(name: String, needle: Expr) -> RestrictionParts {
    parts(on(name, PatternCondition::Contains(needle)))
}

/// Builds a restriction from a match-operator comparison.
pub(crate) fn comparison(name: String, other: &Expr, op: CompareOp) -> RestrictionParts {
    let comparison = match op {
        CompareOp::Eq => Comparison::Equal,
        CompareOp::Ne => Comparison::NotEqual,
        CompareOp::Lt => Comparison::Less,
        CompareOp::Le => Comparison::LessOrEqual,
        CompareOp::Gt => Comparison::Greater,
        CompareOp::Ge => Comparison::GreaterOrEqual,
    };
    if let Some(symbol) = other
        .as_symbol()
        .filter(|symbol| is_wildcard(symbol.name()))
    {
        return parts(cross_condition(name, symbol.name().to_owned(), comparison));
    }
    parts(literal_condition(name, other.clone(), comparison))
}

pub(crate) fn ordered(
    name: String,
    right: Expr,
    comparison: Comparison,
    cmp_any_atom: bool,
) -> RestrictionParts {
    let condition = PatternCondition::Custom(Arc::new(move |bindings| {
        bindings
            .get(&name)
            .is_some_and(|left| ordered_holds(left, &right, comparison, cmp_any_atom))
    }));
    parts(condition)
}

/// Creates a restriction from a callback over all current wildcard bindings.
pub(crate) fn req_matches(callback: Py<PyAny>, wrap: WrapValue) -> RestrictionParts {
    let failure = new_failure_slot();
    let slot = Arc::clone(&failure);
    let condition = PatternCondition::Custom(Arc::new(move |bindings| {
        match call_bindings(wrap, &callback, bindings) {
            Ok(Some(accepted)) => accepted,
            Ok(None) => false,
            Err(error) => {
                record_failure(&slot, error);
                false
            }
        }
    }));
    callback_parts(condition, failure)
}

/// Parses a textual comparison operator used by `req_cmp`.
pub(crate) fn parse_comparison(operator: &str) -> PyResult<Comparison> {
    match operator {
        "<" => Ok(Comparison::Less),
        "<=" => Ok(Comparison::LessOrEqual),
        ">" => Ok(Comparison::Greater),
        ">=" => Ok(Comparison::GreaterOrEqual),
        "==" => Ok(Comparison::Equal),
        "!=" => Ok(Comparison::NotEqual),
        other => Err(PyValueError::new_err(format!(
            "unknown comparison operator {other:?}"
        ))),
    }
}

/// Returns the wildcard name or raises when `expression` is not a wildcard.
pub(crate) fn wildcard_name(expression: &Expr) -> PyResult<String> {
    let Some(symbol) = expression.as_symbol() else {
        return Err(PyTypeError::new_err(format!(
            "pattern restrictions require a wildcard symbol such as x_, got {expression}"
        )));
    };
    if !is_wildcard(symbol.name()) {
        return Err(PyTypeError::new_err(format!(
            "pattern restrictions require a wildcard symbol such as x_, got {expression}"
        )));
    }
    Ok(symbol.name().to_owned())
}

/// Validates that `expression` is a wildcard usable as an optional pattern.
pub(crate) fn require_wildcard(expression: &Expr) -> PyResult<()> {
    wildcard_name(expression).map(|_| ())
}

fn on(name: String, condition: PatternCondition) -> PatternCondition {
    PatternCondition::On {
        name,
        condition: Box::new(condition),
    }
}

fn literal_condition(name: String, value: Expr, comparison: Comparison) -> PatternCondition {
    on(
        name,
        PatternCondition::Compare {
            left: ConditionValue::Subject,
            op: comparison,
            right: ConditionValue::Literal(value),
        },
    )
}

fn cross_condition(name: String, other: String, comparison: Comparison) -> PatternCondition {
    PatternCondition::Custom(Arc::new(move |bindings| {
        let (Some(left), Some(right)) = (bindings.get(&name), bindings.get(&other)) else {
            return false;
        };
        ordered_holds(left, right, comparison, false)
    }))
}

fn ordered_holds(left: &Expr, right: &Expr, comparison: Comparison, cmp_any_atom: bool) -> bool {
    match comparison {
        Comparison::Equal => left == right,
        Comparison::NotEqual => left != right,
        relation => {
            let ordering = if cmp_any_atom {
                left.cmp(right)
            } else {
                let (Some(left), Some(right)) = (left.as_rational(), right.as_rational()) else {
                    return false;
                };
                left.cmp(right)
            };
            match relation {
                Comparison::Less => ordering == Ordering::Less,
                Comparison::LessOrEqual => ordering != Ordering::Greater,
                Comparison::Greater => ordering == Ordering::Greater,
                Comparison::GreaterOrEqual => ordering != Ordering::Less,
                Comparison::Equal | Comparison::NotEqual => unreachable!(),
            }
        }
    }
}

fn value_length(value: &Expr) -> usize {
    match value.view() {
        ExprView::Add(terms) | ExprView::Mul(terms) => terms.len(),
        ExprView::Function { function, args } if function.name() == "Sequence" => args.len(),
        _ => 1,
    }
}

fn atom_kind(atom_type: AtomType) -> symrs::AtomKind {
    match atom_type {
        AtomType::Num => symrs::AtomKind::Num,
        AtomType::Var => symrs::AtomKind::Var,
        AtomType::Add => symrs::AtomKind::Add,
        AtomType::Mul => symrs::AtomKind::Mul,
        AtomType::Pow => symrs::AtomKind::Pow,
        AtomType::Fn => symrs::AtomKind::Fn,
    }
}

fn new_failure_slot() -> FailureSlot {
    Arc::new(Mutex::new(None))
}

fn record_failure(slot: &FailureSlot, error: PyErr) {
    let mut slot = slot.lock().expect("pattern restriction failure lock");
    if slot.is_none() {
        *slot = Some(error);
    }
}

fn call_unary(wrap: WrapValue, callback: &Py<PyAny>, value: &Expr) -> PyResult<Option<bool>> {
    Python::attach(|py| {
        let argument = wrap(py, value.clone())?;
        callback
            .bind(py)
            .call1((argument,))?
            .extract::<Option<bool>>()
    })
}

fn call_binary(
    wrap: WrapValue,
    callback: &Py<PyAny>,
    left: &Expr,
    right: &Expr,
) -> PyResult<Option<bool>> {
    Python::attach(|py| {
        let left = wrap(py, left.clone())?;
        let right = wrap(py, right.clone())?;
        callback
            .bind(py)
            .call1((left, right))?
            .extract::<Option<bool>>()
    })
}

fn call_bindings(
    wrap: WrapValue,
    callback: &Py<PyAny>,
    bindings: &Bindings,
) -> PyResult<Option<bool>> {
    Python::attach(|py| {
        let mapping = PyDict::new(py);
        for (name, value) in bindings {
            mapping.set_item(
                wrap(py, Expr::symbol(name.as_str()))?,
                wrap(py, value.clone())?,
            )?;
        }
        callback
            .bind(py)
            .call1((mapping,))?
            .extract::<Option<bool>>()
    })
}
