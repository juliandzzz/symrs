//! Python-visible expression pattern methods.
//!
//! Every method here coerces its Python arguments to kernel expressions before
//! calling the domain helpers in `pattern` and `restrictions`; the helpers only
//! ever see `Expr` values and a `WrapValue` adapter for user callbacks.

use std::collections::BTreeSet;

use pyo3::basic::CompareOp;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyDict, PyList, PyTuple};
use symrs::Expr;
use symrs::pattern::{Comparison, LocatedMatch, MatchOptions};

use crate::core::PyExpr;
use crate::expression_api::AtomType;

use super::pattern as kernel;
use super::replace::is_wildcard;
use super::restrictions::{self, PyPatternRestriction};

impl PyExpr {
    fn wrap_value(py: Python<'_>, expression: Expr) -> PyResult<Py<PyAny>> {
        Ok(Py::new(py, Self::from_expr(expression))?.into_any())
    }
    fn wildcard_names(values: Option<&Bound<'_, PyAny>>) -> PyResult<BTreeSet<String>> {
        let Some(values) = values else {
            return Ok(BTreeSet::new());
        };
        let mut names = BTreeSet::new();
        for value in values.try_iter()? {
            let value = value?;
            if let Ok(name) = value.extract::<String>() {
                names.insert(name);
                continue;
            }
            let expression = Self::coerce_expr(&value)?;
            let Some(symbol) = expression.as_symbol() else {
                return Err(PyTypeError::new_err(
                    "non_greedy_wildcards must contain wildcards or wildcard names",
                ));
            };
            names.insert(symbol.name().to_owned());
        }
        Ok(names)
    }

    fn replacement_pairs(py: Python<'_>, rules: &Bound<'_, PyAny>) -> PyResult<Vec<(Expr, Expr)>> {
        let mut pairs = Vec::new();
        if rules.hasattr("items")? {
            for item in rules.call_method0("items")?.try_iter()? {
                let item = item?;
                pairs.push((
                    Self::coerce_expr(&item.get_item(0)?)?,
                    Self::coerce_expr(&item.get_item(1)?)?,
                ));
            }
            return Ok(pairs);
        }
        for item in rules.try_iter()? {
            let item = item?;
            if let Ok(replacement) = item.cast::<PyReplacement>() {
                let replacement = replacement.borrow();
                pairs.push((
                    Self::coerce_expr(replacement.pattern.bind(py))?,
                    Self::coerce_expr(replacement.replacement.bind(py))?,
                ));
            } else {
                pairs.push((
                    Self::coerce_expr(&item.get_item(0)?)?,
                    Self::coerce_expr(&item.get_item(1)?)?,
                ));
            }
        }
        Ok(pairs)
    }

    fn match_rows(py: Python<'_>, matches: &[LocatedMatch]) -> PyResult<Vec<Py<PyDict>>> {
        let mut rows = Vec::with_capacity(matches.len());
        for matched in matches {
            let row = PyDict::new(py);
            row.set_item(
                "expression",
                PyExpr::from_expr(matched.expression().clone()),
            )?;
            row.set_item("path", PyTuple::new(py, matched.path().iter().copied())?)?;
            let bindings = PyDict::new(py);
            for (name, value) in matched.bindings() {
                let value = PyExpr::from_expr(value);
                bindings.set_item(&name, value.clone())?;
                if name != "expression" && name != "path" && name != "bindings" {
                    row.set_item(&name, value)?;
                }
            }
            row.set_item("bindings", bindings)?;
            rows.push(row.unbind());
        }
        Ok(rows)
    }

    fn binding_rows(py: Python<'_>, matches: &[LocatedMatch]) -> PyResult<Vec<Py<PyDict>>> {
        let mut rows = Vec::with_capacity(matches.len());
        for matched in matches {
            let row = PyDict::new(py);
            for (name, value) in matched.bindings() {
                row.set_item(
                    PyExpr::from_expr(Expr::symbol(name.as_str())),
                    PyExpr::from_expr(value),
                )?;
            }
            rows.push(row.unbind());
        }
        Ok(rows)
    }

    fn traversal_options(
        options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<(usize, Option<usize>, BTreeSet<String>)> {
        let Some(options) = options else {
            return Ok((0, None, BTreeSet::new()));
        };
        let mut min_level = 0usize;
        let mut max_level = None;
        let mut non_greedy = None;
        for (key, value) in options.iter() {
            match key.extract::<String>()?.as_str() {
                "min_level" => min_level = value.extract()?,
                "max_level" => max_level = value.extract()?,
                "non_greedy_wildcards" => non_greedy = Some(value),
                other => {
                    return Err(PyTypeError::new_err(format!(
                        "unexpected keyword argument {other:?}"
                    )));
                }
            }
        }
        Ok((
            min_level,
            max_level,
            Self::wildcard_names(non_greedy.as_ref())?,
        ))
    }
}

#[pymethods]
impl PyExpr {
    #[pyo3(signature = (min_len, max_len = None))]
    fn req_len(&self, min_len: usize, max_len: Option<usize>) -> PyResult<PyPatternRestriction> {
        let name = restrictions::wildcard_name(&self.inner)?;
        restrictions::req_len(name, min_len, max_len).map(PyPatternRestriction::from_parts)
    }

    fn req_type(&self, atom_type: PyRef<'_, AtomType>) -> PyResult<PyPatternRestriction> {
        let name = restrictions::wildcard_name(&self.inner)?;
        Ok(PyPatternRestriction::from_parts(restrictions::req_type(
            name, *atom_type,
        )))
    }

    fn req_tag(&self, tag: &str) -> PyResult<PyPatternRestriction> {
        let name = restrictions::wildcard_name(&self.inner)?;
        Ok(PyPatternRestriction::from_parts(restrictions::req_tag(
            name, tag,
        )))
    }

    #[pyo3(signature = (value, cmp_any_atom = false))]
    fn req_lt(
        &self,
        value: &Bound<'_, PyAny>,
        cmp_any_atom: bool,
    ) -> PyResult<PyPatternRestriction> {
        self.ordered(value, Comparison::Less, cmp_any_atom)
    }

    #[pyo3(signature = (value, cmp_any_atom = false))]
    fn req_le(
        &self,
        value: &Bound<'_, PyAny>,
        cmp_any_atom: bool,
    ) -> PyResult<PyPatternRestriction> {
        self.ordered(value, Comparison::LessOrEqual, cmp_any_atom)
    }

    #[pyo3(signature = (value, cmp_any_atom = false))]
    fn req_gt(
        &self,
        value: &Bound<'_, PyAny>,
        cmp_any_atom: bool,
    ) -> PyResult<PyPatternRestriction> {
        self.ordered(value, Comparison::Greater, cmp_any_atom)
    }

    #[pyo3(signature = (value, cmp_any_atom = false))]
    fn req_ge(
        &self,
        value: &Bound<'_, PyAny>,
        cmp_any_atom: bool,
    ) -> PyResult<PyPatternRestriction> {
        self.ordered(value, Comparison::GreaterOrEqual, cmp_any_atom)
    }

    fn req(&self, filter: &Bound<'_, PyAny>) -> PyResult<PyPatternRestriction> {
        let name = restrictions::wildcard_name(&self.inner)?;
        if filter.is_callable() {
            Ok(PyPatternRestriction::from_parts(
                restrictions::req_callback(name, filter.clone().unbind(), Self::wrap_value),
            ))
        } else {
            Ok(PyPatternRestriction::from_parts(restrictions::req_value(
                name,
                Self::coerce_expr(filter)?,
            )))
        }
    }

    fn req_cmp(
        &self,
        other: &Bound<'_, PyAny>,
        comparator: &Bound<'_, PyAny>,
    ) -> PyResult<PyPatternRestriction> {
        let name = restrictions::wildcard_name(&self.inner)?;
        let other = Self::coerce_expr(other)?;
        let Some(symbol) = other
            .as_symbol()
            .filter(|symbol| is_wildcard(symbol.name()))
        else {
            return Err(PyTypeError::new_err(
                "req_cmp requires a wildcard as its comparison target",
            ));
        };
        let other_name = symbol.name().to_owned();
        if let Ok(operator) = comparator.extract::<String>() {
            let comparison = restrictions::parse_comparison(&operator)?;
            return Ok(PyPatternRestriction::from_parts(
                restrictions::req_cmp_operator(name, other_name, comparison),
            ));
        }
        if !comparator.is_callable() {
            return Err(PyTypeError::new_err(
                "req_cmp expects a callable or one of '<', '<=', '>', '>=', '==', '!='",
            ));
        }
        Ok(PyPatternRestriction::from_parts(
            restrictions::req_cmp_callback(
                name,
                other_name,
                comparator.clone().unbind(),
                Self::wrap_value,
            ),
        ))
    }

    fn contains(&self, needle: &Bound<'_, PyAny>) -> PyResult<PyPatternRestriction> {
        let name = restrictions::wildcard_name(&self.inner)?;
        Ok(PyPatternRestriction::from_parts(restrictions::contains(
            name,
            Self::coerce_expr(needle)?,
        )))
    }

    fn eq(&self, other: &Bound<'_, PyAny>) -> PyResult<PyPatternRestriction> {
        self.comparison(other, CompareOp::Eq)
    }

    fn ne(&self, other: &Bound<'_, PyAny>) -> PyResult<PyPatternRestriction> {
        self.comparison(other, CompareOp::Ne)
    }

    fn opt(&self) -> PyResult<PyExpr> {
        restrictions::require_wildcard(&self.inner)?;
        Ok(Self::from_expr(Expr::apply("opt", [self.inner.clone()])))
    }

    #[pyo3(name = "match", signature = (pattern, cond = None, min_level = 0, max_level = None, non_greedy_wildcards = None))]
    fn match_pattern(
        &self,
        py: Python<'_>,
        pattern: &Bound<'_, PyAny>,
        cond: Option<&PyPatternRestriction>,
        min_level: usize,
        max_level: Option<usize>,
        non_greedy_wildcards: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let pattern = Self::coerce_expr(pattern)?;
        let options = kernel::options(
            min_level,
            max_level,
            Self::wildcard_names(non_greedy_wildcards)?,
        )?;
        let condition = cond.map(PyPatternRestriction::condition);
        let matches = kernel::matches(&self.inner, &pattern, &options, condition.as_ref())?;
        if let Some(cond) = cond {
            cond.check_error()?;
        }
        let rows = Self::binding_rows(py, &matches)?;
        Ok(PyList::new(py, rows)?.try_iter()?.into_any().unbind())
    }

    #[pyo3(signature = (pattern))]
    fn match_all(&self, py: Python<'_>, pattern: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let pattern = Self::coerce_expr(pattern)?;
        let matches = kernel::matches(&self.inner, &pattern, &MatchOptions::default(), None)?;
        let rows = Self::match_rows(py, &matches)?;
        Ok(PyList::new(py, rows)?.into_any().unbind())
    }

    #[pyo3(signature = (pattern, replacement, cond = None, repeat = false, **options))]
    fn replace(
        &self,
        pattern: &Bound<'_, PyAny>,
        replacement: &Bound<'_, PyAny>,
        cond: Option<&PyPatternRestriction>,
        repeat: bool,
        options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let pattern = Self::coerce_expr(pattern)?;
        let replacement = Self::coerce_expr(replacement)?;
        let (min_level, max_level, non_greedy) = Self::traversal_options(options)?;
        let options = kernel::options(min_level, max_level, non_greedy)?;
        let condition = cond.map(PyPatternRestriction::condition);
        let result = kernel::replace_all(
            &self.inner,
            &pattern,
            &replacement,
            condition.as_ref(),
            &options,
            repeat,
        )?;
        if let Some(cond) = cond {
            cond.check_error()?;
        }
        Ok(Self::from_expr(result))
    }

    #[pyo3(signature = (pattern, replacement, cond = None, **options))]
    fn replace_iter(
        &self,
        py: Python<'_>,
        pattern: &Bound<'_, PyAny>,
        replacement: &Bound<'_, PyAny>,
        cond: Option<&PyPatternRestriction>,
        options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let pattern = Self::coerce_expr(pattern)?;
        let replacement = Self::coerce_expr(replacement)?;
        let (min_level, max_level, non_greedy) = Self::traversal_options(options)?;
        let options = kernel::options(min_level, max_level, non_greedy)?;
        let condition = cond.map(PyPatternRestriction::condition);
        let results = kernel::replace_iter(
            &self.inner,
            &pattern,
            &replacement,
            condition.as_ref(),
            &options,
        )?;
        if let Some(cond) = cond {
            cond.check_error()?;
        }
        let expressions = results.into_iter().map(Self::from_expr).collect::<Vec<_>>();
        Ok(PyList::new(py, expressions)?
            .try_iter()?
            .into_any()
            .unbind())
    }

    #[pyo3(signature = (replacements, repeat = false, min_level = 0, max_level = None, non_greedy_wildcards = None))]
    fn replace_multiple(
        &self,
        py: Python<'_>,
        replacements: &Bound<'_, PyAny>,
        repeat: bool,
        min_level: usize,
        max_level: Option<usize>,
        non_greedy_wildcards: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let pairs = Self::replacement_pairs(py, replacements)?;
        let options = kernel::options(
            min_level,
            max_level,
            Self::wildcard_names(non_greedy_wildcards)?,
        )?;
        Ok(Self::from_expr(kernel::replace_multiple(
            &self.inner,
            &pairs,
            &options,
            repeat,
        )?))
    }
}

impl PyExpr {
    fn ordered(
        &self,
        value: &Bound<'_, PyAny>,
        comparison: Comparison,
        cmp_any_atom: bool,
    ) -> PyResult<PyPatternRestriction> {
        let name = restrictions::wildcard_name(&self.inner)?;
        let value = Self::coerce_expr(value)?;
        Ok(PyPatternRestriction::from_parts(restrictions::ordered(
            name,
            value,
            comparison,
            cmp_any_atom,
        )))
    }

    fn comparison(
        &self,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<PyPatternRestriction> {
        let name = restrictions::wildcard_name(&self.inner)?;
        let other = Self::coerce_expr(other)?;
        Ok(PyPatternRestriction::from_parts(restrictions::comparison(
            name, &other, op,
        )))
    }
}

/// A pattern/replacement pair usable in `replace_multiple`.
#[pyclass(frozen, name = "Replacement", module = "symrs")]
pub struct PyReplacement {
    pattern: Py<PyAny>,
    replacement: Py<PyAny>,
}

#[pymethods]
impl PyReplacement {
    #[new]
    #[pyo3(signature = (pattern, replacement))]
    fn new(pattern: &Bound<'_, PyAny>, replacement: &Bound<'_, PyAny>) -> Self {
        Self {
            pattern: pattern.clone().unbind(),
            replacement: replacement.clone().unbind(),
        }
    }

    #[getter]
    fn pattern(&self, py: Python<'_>) -> Py<PyAny> {
        self.pattern.clone_ref(py)
    }

    #[getter]
    fn replacement(&self, py: Python<'_>) -> Py<PyAny> {
        self.replacement.clone_ref(py)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let pattern = self.pattern.bind(py).repr()?.extract::<String>()?;
        let replacement = self.replacement.bind(py).repr()?.extract::<String>()?;
        Ok(format!("Replacement({pattern}, {replacement})"))
    }
}

#[pymethods]
impl PyPatternRestriction {
    fn __and__(&self, other: &Self) -> Self {
        self.conjunction(other)
    }

    fn __or__(&self, other: &Self) -> Self {
        self.disjunction(other)
    }

    fn __invert__(&self) -> Self {
        self.negated()
    }

    fn __repr__(&self) -> String {
        "PatternRestriction()".to_owned()
    }
}

/// Creates a restriction from a callback over all current wildcard bindings.
#[pyfunction]
fn _req_matches(callback: &Bound<'_, PyAny>) -> PyResult<PyPatternRestriction> {
    if !callback.is_callable() {
        return Err(PyTypeError::new_err("req_matches expects a callable"));
    }
    Ok(PyPatternRestriction::from_parts(restrictions::req_matches(
        callback.clone().unbind(),
        PyExpr::wrap_value,
    )))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyReplacement>()?;
    module.add_class::<PyPatternRestriction>()?;
    module.add_function(wrap_pyfunction!(_req_matches, module)?)
}
