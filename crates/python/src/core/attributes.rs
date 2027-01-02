//! Symbol attributes, attribute sets, and namespace-aware registries.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyDict, PyList, PyString};
use symrs::attributes::canonicalize_attributes;
use symrs::{
    SymbolAttribute as KernelAttribute, SymbolAttributes as KernelAttributes, SymbolRegistry,
};

use crate::core::expr::PyExpr;
use crate::support::symrs_error;

/// A built-in property attached to a registered symbol or function head.
#[pyclass(eq, eq_int, frozen, name = "SymbolAttribute", module = "symrs")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PySymbolAttribute {
    Symmetric,
    Antisymmetric,
    Cyclesymmetric,
    Flat,
    Linear,
    Scalar,
    Real,
    Integer,
    Positive,
}

impl PySymbolAttribute {
    pub(crate) const fn kernel(self) -> KernelAttribute {
        match self {
            Self::Symmetric => KernelAttribute::Symmetric,
            Self::Antisymmetric => KernelAttribute::Antisymmetric,
            Self::Cyclesymmetric => KernelAttribute::Cyclesymmetric,
            Self::Flat => KernelAttribute::Flat,
            Self::Linear => KernelAttribute::Linear,
            Self::Scalar => KernelAttribute::Scalar,
            Self::Real => KernelAttribute::Real,
            Self::Integer => KernelAttribute::Integer,
            Self::Positive => KernelAttribute::Positive,
        }
    }

    pub(crate) fn from_kernel(attribute: KernelAttribute) -> Self {
        match attribute {
            KernelAttribute::Symmetric => Self::Symmetric,
            KernelAttribute::Antisymmetric => Self::Antisymmetric,
            KernelAttribute::Cyclesymmetric => Self::Cyclesymmetric,
            KernelAttribute::Flat => Self::Flat,
            KernelAttribute::Linear => Self::Linear,
            KernelAttribute::Scalar => Self::Scalar,
            KernelAttribute::Real => Self::Real,
            KernelAttribute::Integer => Self::Integer,
            KernelAttribute::Positive => Self::Positive,
        }
    }
}

#[pymethods]
impl PySymbolAttribute {
    fn __str__(&self) -> &'static str {
        match self {
            Self::Symmetric => "Symmetric",
            Self::Antisymmetric => "Antisymmetric",
            Self::Cyclesymmetric => "Cyclesymmetric",
            Self::Flat => "Flat",
            Self::Linear => "Linear",
            Self::Scalar => "Scalar",
            Self::Real => "Real",
            Self::Integer => "Integer",
            Self::Positive => "Positive",
        }
    }

    fn __repr__(&self) -> String {
        format!("SymbolAttribute.{}", self.__str__())
    }
}

/// A copyable set of [`SymbolAttribute`] flags.
#[pyclass(frozen, name = "SymbolAttributes", module = "symrs")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PySymbolAttributes {
    pub(crate) inner: KernelAttributes,
}

impl From<KernelAttributes> for PySymbolAttributes {
    fn from(inner: KernelAttributes) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySymbolAttributes {
    #[new]
    #[pyo3(signature = (attributes = None))]
    fn new(attributes: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let inner = match attributes {
            Some(attributes) => attributes_from_python(attributes)?,
            None => KernelAttributes::empty(),
        };
        Ok(Self { inner })
    }

    /// The empty attribute set.
    #[staticmethod]
    fn empty() -> Self {
        Self {
            inner: KernelAttributes::empty(),
        }
    }

    /// The set containing every attribute.
    #[staticmethod]
    fn all() -> Self {
        Self {
            inner: KernelAttributes::ALL,
        }
    }

    fn __len__(&self) -> usize {
        self.inner.iter().count()
    }

    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    fn contains(&self, attribute: &Bound<'_, PyAny>) -> PyResult<bool> {
        Ok(self.inner.contains(attribute_from_python(attribute)?))
    }

    fn __contains__(&self, attribute: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.contains(attribute)
    }

    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let values = self
            .inner
            .iter()
            .map(PySymbolAttribute::from_kernel)
            .collect::<Vec<_>>();
        let list = PyList::new(py, values)?;
        Ok(list.try_iter()?.into_any().unbind())
    }

    fn __or__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.union(attributes_from_python(other)?),
        })
    }

    fn __and__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.intersection(attributes_from_python(other)?),
        })
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .cast::<PySymbolAttributes>()
            .map(|other| other.borrow().inner == self.inner)
            .unwrap_or(false)
    }

    fn __repr__(&self) -> String {
        let names = self
            .inner
            .iter()
            .map(|attribute| PySymbolAttribute::from_kernel(attribute).__str__())
            .collect::<Vec<_>>()
            .join("|");
        format!("SymbolAttributes({names})")
    }
}

/// A namespace-aware registry of symbol attributes, aliases, and tags.
#[pyclass(name = "SymbolRegistry", module = "symrs")]
#[derive(Clone, Debug, Default)]
pub struct PySymbolRegistry {
    pub(crate) inner: SymbolRegistry,
}

impl PySymbolRegistry {
    pub(crate) fn kernel(&self) -> &SymbolRegistry {
        &self.inner
    }
}

#[pymethods]
impl PySymbolRegistry {
    #[new]
    #[pyo3(signature = (namespaces = None))]
    fn new(namespaces: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let mut registry = SymbolRegistry::new();
        if let Some(namespaces) = namespaces {
            for namespace in namespaces.try_iter()? {
                registry.add_default_namespace(namespace?.extract::<String>()?);
            }
        }
        Ok(Self { inner: registry })
    }

    /// Registers a canonical symbol with attributes, flags, tags, and aliases.
    #[pyo3(signature = (name, attributes = None, **flags))]
    fn register(
        &mut self,
        name: &str,
        attributes: Option<&Bound<'_, PyAny>>,
        flags: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let mut parsed = match attributes {
            Some(attributes) => attributes_from_python(attributes)?,
            None => KernelAttributes::empty(),
        };
        let mut tags = Vec::new();
        let mut aliases = Vec::new();
        if let Some(flags) = flags {
            for (key, value) in flags.iter() {
                let key: String = key.extract()?;
                match normalize(&key).as_str() {
                    "symmetric" => insert_flag(&mut parsed, KernelAttribute::Symmetric, &value)?,
                    "antisymmetric" => {
                        insert_flag(&mut parsed, KernelAttribute::Antisymmetric, &value)?;
                    }
                    "cyclesymmetric" => {
                        insert_flag(&mut parsed, KernelAttribute::Cyclesymmetric, &value)?;
                    }
                    "flat" => insert_flag(&mut parsed, KernelAttribute::Flat, &value)?,
                    "linear" => insert_flag(&mut parsed, KernelAttribute::Linear, &value)?,
                    "scalar" => insert_flag(&mut parsed, KernelAttribute::Scalar, &value)?,
                    "real" => insert_flag(&mut parsed, KernelAttribute::Real, &value)?,
                    "integer" => insert_flag(&mut parsed, KernelAttribute::Integer, &value)?,
                    "positive" => insert_flag(&mut parsed, KernelAttribute::Positive, &value)?,
                    "tags" => tags = string_list(&value, "tags")?,
                    "aliases" => aliases = string_list(&value, "aliases")?,
                    other => {
                        return Err(PyTypeError::new_err(format!(
                            "unknown SymbolRegistry.register flag {other:?}"
                        )));
                    }
                }
            }
        }
        self.inner.register(name, parsed);
        for tag in tags {
            self.inner.add_tag(name, tag);
        }
        for alias in aliases {
            self.inner.alias(alias, name);
        }
        Ok(())
    }

    /// Adds an alternate name for a canonical symbol.
    fn alias(&mut self, alias: &str, canonical: &str) {
        self.inner.alias(alias, canonical);
    }

    /// Adds one exact tag to a symbol, auto-registering unknown names.
    fn add_tag(&mut self, name: &str, tag: &str) {
        self.inner.add_tag(name, tag);
    }

    /// Adds exact tags to a symbol, auto-registering unknown names.
    fn add_tags(&mut self, name: &str, tags: &Bound<'_, PyAny>) -> PyResult<()> {
        for tag in string_list(tags, "tags")? {
            self.inner.add_tag(name, tag);
        }
        Ok(())
    }

    fn set_default_namespace(&mut self, namespace: &str) {
        self.inner.set_default_namespace(namespace);
    }

    fn add_default_namespace(&mut self, namespace: &str) {
        self.inner.add_default_namespace(namespace);
    }

    fn clear_default_namespace(&mut self) {
        self.inner.clear_default_namespace();
    }

    #[getter]
    fn default_namespace(&self) -> Option<String> {
        self.inner.default_namespace().map(str::to_owned)
    }

    #[getter]
    fn default_namespaces(&self) -> Vec<String> {
        self.inner.default_namespaces().to_vec()
    }

    /// Resolves a possibly unqualified name to its canonical full name.
    fn canonical_name(&self, name: &str) -> String {
        self.inner.canonical_name(name).into_owned()
    }

    /// Returns the attributes registered for a possibly unqualified name.
    fn attributes(&self, name: &str) -> PySymbolAttributes {
        self.inner.attributes(name).into()
    }

    fn has_tag(&self, name: &str, tag: &str) -> bool {
        self.inner.has_tag(name, tag)
    }

    /// Applies the registry attributes to an expression.
    fn canonicalize(&self, expression: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        let expression = PyExpr::coerce_expr(expression)?;
        Ok(PyExpr::from_expr(
            canonicalize_attributes(&expression, &self.inner).map_err(symrs_error)?,
        ))
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    fn __repr__(&self) -> String {
        format!("SymbolRegistry(entries={})", self.inner.len())
    }
}

fn normalize(text: &str) -> String {
    text.chars()
        .filter(|character| !matches!(character, '_' | '-' | ' '))
        .flat_map(char::to_lowercase)
        .collect()
}

fn parse_attribute_name(name: &str) -> Option<KernelAttribute> {
    match normalize(name).as_str() {
        "symmetric" => Some(KernelAttribute::Symmetric),
        "antisymmetric" => Some(KernelAttribute::Antisymmetric),
        "cyclesymmetric" => Some(KernelAttribute::Cyclesymmetric),
        "flat" => Some(KernelAttribute::Flat),
        "linear" => Some(KernelAttribute::Linear),
        "scalar" => Some(KernelAttribute::Scalar),
        "real" => Some(KernelAttribute::Real),
        "integer" => Some(KernelAttribute::Integer),
        "positive" => Some(KernelAttribute::Positive),
        _ => None,
    }
}

pub(crate) fn attribute_from_python(value: &Bound<'_, PyAny>) -> PyResult<KernelAttribute> {
    if let Ok(attribute) = value.cast::<PySymbolAttribute>() {
        return Ok(attribute.borrow().kernel());
    }
    if let Ok(name) = value.extract::<String>() {
        return parse_attribute_name(&name)
            .ok_or_else(|| PyValueError::new_err(format!("unknown symbol attribute {name:?}")));
    }
    Err(PyTypeError::new_err(
        "expected a SymbolAttribute or attribute name",
    ))
}

pub(crate) fn attributes_from_python(value: &Bound<'_, PyAny>) -> PyResult<KernelAttributes> {
    if let Ok(attributes) = value.cast::<PySymbolAttributes>() {
        return Ok(attributes.borrow().inner);
    }
    if let Ok(attribute) = value.cast::<PySymbolAttribute>() {
        return Ok(attribute.borrow().kernel().into());
    }
    if let Ok(name) = value.extract::<String>() {
        return parse_attribute_name(&name)
            .map(Into::into)
            .ok_or_else(|| PyValueError::new_err(format!("unknown symbol attribute {name:?}")));
    }
    if value.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err("expected a symbol attribute name"));
    }
    let mut attributes = KernelAttributes::empty();
    for item in value.try_iter()? {
        attributes.insert(attribute_from_python(&item?)?);
    }
    Ok(attributes)
}

fn insert_flag(
    attributes: &mut KernelAttributes,
    attribute: KernelAttribute,
    value: &Bound<'_, PyAny>,
) -> PyResult<()> {
    if value.extract::<bool>()? {
        attributes.insert(attribute);
    }
    Ok(())
}

fn string_list(value: &Bound<'_, PyAny>, field: &str) -> PyResult<Vec<String>> {
    if let Ok(text) = value.extract::<String>() {
        return Ok(vec![text]);
    }
    value
        .try_iter()?
        .map(|item| {
            item?
                .extract::<String>()
                .map_err(|_| PyTypeError::new_err(format!("{field} must contain strings")))
        })
        .collect()
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySymbolAttribute>()?;
    module.add_class::<PySymbolAttributes>()?;
    module.add_class::<PySymbolRegistry>()
}
