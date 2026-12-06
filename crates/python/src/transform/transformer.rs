//! Composable, reusable expression transformation pipelines.

use pyo3::prelude::*;
use pyo3::types::PyAnyMethods;
use symrs::replacement::RewriteError;
use symrs::transformer::Predicate;
use symrs::{Expr, MatchOptions, Transformer};

use crate::core::{PyExpr, PySymbolRegistry};
use crate::support::symrs_error;

use super::replace::{contains_wildcard, lower_pattern, replacement_rules};

/// An immutable, reusable expression transformation pipeline.
#[pyclass(frozen, name = "Transformer", module = "symrs", subclass)]
#[derive(Clone, Default)]
pub struct PyTransformer {
    pub(crate) inner: Transformer,
}

impl PyTransformer {
    fn wrap(inner: Transformer) -> Self {
        Self { inner }
    }

    fn unwrap(&self) -> Transformer {
        self.inner.clone()
    }

    fn append(&self, next: Transformer) -> Self {
        Self::wrap(self.unwrap().then(next))
    }
}

#[pymethods]
impl PyTransformer {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// Appends product expansion to the pipeline.
    fn expand(&self) -> Self {
        self.append(Transformer::expand())
    }

    /// Appends wildcard replacement to the pipeline.
    #[pyo3(signature = (pattern, replacement))]
    fn replace(
        &self,
        pattern: &Bound<'_, PyAny>,
        replacement: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let pattern = PyExpr::coerce_expr(pattern)?;
        let replacement = PyExpr::coerce_expr(replacement)?;
        Ok(self.append(Transformer::replace(
            lower_pattern(&pattern),
            lower_pattern(&replacement),
            None,
            MatchOptions::default(),
        )))
    }

    /// Appends simultaneous multi-rule replacement to the pipeline.
    fn replace_multiple(&self, rules: &Bound<'_, PyAny>) -> PyResult<Self> {
        let pairs = PyExpr::coerce_expression_pairs(rules)?;
        Ok(self.append(Transformer::replace_multiple(
            replacement_rules(&pairs),
            MatchOptions::default(),
        )))
    }

    /// Appends attribute canonicalization with a registry snapshot.
    fn canonicalize(&self, registry: &PySymbolRegistry) -> Self {
        self.append(Transformer::canonicalize_attributes(
            registry.kernel().clone(),
        ))
    }

    /// Alias for [`PyTransformer::canonicalize`].
    #[pyo3(name = "canonicalize_attributes")]
    fn canonicalize_attributes_alias(&self, registry: &PySymbolRegistry) -> Self {
        self.canonicalize(registry)
    }

    /// Repeats the current pipeline until it stabilizes.
    #[pyo3(signature = (max_iters = 64))]
    fn repeat(&self, max_iters: usize) -> Self {
        Self::wrap(Transformer::repeat(self.unwrap(), max_iters))
    }

    /// Appends per-summand application of `body` (Rayon above the kernel threshold).
    fn map_terms(&self, body: &PyTransformer) -> Self {
        self.append(Transformer::map_terms(body.unwrap()))
    }

    /// Appends a conditional application of `body`.
    fn if_then(&self, condition: &Bound<'_, PyAny>, body: &PyTransformer) -> PyResult<Self> {
        Ok(self.append(Transformer::if_then(
            predicate_from_python(condition)?,
            body.unwrap(),
        )))
    }

    /// Appends a follow-up pipeline that runs only when the current chain changed.
    fn if_changed(&self, on_changed: &PyTransformer) -> Self {
        Self::wrap(Transformer::if_changed(self.unwrap(), on_changed.unwrap()))
    }

    /// Runs transformers in order into a fresh pipeline.
    #[staticmethod]
    fn seq(transformers: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut pipeline = Vec::new();
        for transformer in transformers.try_iter()? {
            let transformer = transformer?;
            let transformer = transformer.cast::<PyTransformer>().map_err(|_| {
                pyo3::exceptions::PyTypeError::new_err("seq requires Transformer instances")
            })?;
            pipeline.push(transformer.borrow().unwrap());
        }
        Ok(Self::wrap(Transformer::seq(pipeline)))
    }

    /// Appends another pipeline to this one.
    fn then(&self, next: &PyTransformer) -> Self {
        self.append(next.unwrap())
    }

    /// Composes two pipelines left-to-right.
    fn __or__(&self, next: &PyTransformer) -> Self {
        self.then(next)
    }

    /// Executes the pipeline against an expression without holding the GIL.
    #[pyo3(signature = (expression, registry = None))]
    fn apply(
        &self,
        py: Python<'_>,
        expression: &Bound<'_, PyAny>,
        registry: Option<&PySymbolRegistry>,
    ) -> PyResult<PyExpr> {
        let expression = PyExpr::coerce_expr(expression)?;
        let registry = registry
            .map(|registry| registry.kernel().clone())
            .unwrap_or_default();
        let transformer = self.unwrap();
        let result = py.detach(move || transformer.apply(&expression, &registry));
        Ok(PyExpr::from_expr(result.map_err(symrs_error)?))
    }

    /// Alias for [`PyTransformer::apply`].
    #[pyo3(signature = (expression, registry = None))]
    fn __call__(
        &self,
        py: Python<'_>,
        expression: &Bound<'_, PyAny>,
        registry: Option<&PySymbolRegistry>,
    ) -> PyResult<PyExpr> {
        self.apply(py, expression, registry)
    }

    fn __repr__(&self) -> String {
        "Transformer()".to_owned()
    }
}

fn predicate_from_python(value: &Bound<'_, PyAny>) -> PyResult<Predicate> {
    if let Ok(expression) = value.cast::<PyExpr>() {
        let expression = expression.borrow().inner.clone();
        if contains_wildcard(&expression) {
            return Ok(Predicate::matches(lower_pattern(&expression)));
        }
        return Ok(Predicate::contains(expression));
    }
    if value.is_callable() {
        let callable = value.clone().unbind();
        return Ok(Predicate::custom(move |expression: &Expr| {
            Python::attach(|py| {
                let argument = Py::new(py, PyExpr::from_expr(expression.clone()))?;
                let result = callable.call1(py, (argument,))?;
                result.bind(py).extract::<bool>()
            })
            .map_err(|error| {
                RewriteError::UnsupportedReplacement(format!("predicate raised: {error}"))
            })
        }));
    }
    Err(pyo3::exceptions::PyTypeError::new_err(
        "expected an Expr condition or a callable predicate",
    ))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyTransformer>()?;
    let transformer = module.getattr("Transformer")?;
    module.add("T", transformer)
}
