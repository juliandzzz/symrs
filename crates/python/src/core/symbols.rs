//! Default symbol namespace, kernel attributes, and Python-side metadata.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use symrs::attributes::canonicalize_attributes;
use symrs::{Expr, ExprView, SymbolAttributes, SymbolRegistry};

use super::attributes::attribute_from_python;
use crate::support::symrs_error;

#[derive(Default)]
struct Symbols {
    registry: SymbolRegistry,
    metadata: BTreeMap<String, Metadata>,
    // Aliases, qualified names and hooks can be added but not removed.
    resolves_names: bool,
    has_normalizers: bool,
    structural_heads: usize,
}

#[derive(Default)]
struct Metadata {
    tags: BTreeSet<String>,
    data: Option<Py<PyDict>>,
    hooks: BTreeMap<Hook, Arc<Py<PyAny>>>,
}

// Monotonic bitset of hook kinds that have at least one registered callback.
static REGISTERED_HOOKS: AtomicU8 = AtomicU8::new(0);

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub(crate) enum Hook {
    Normalize = 0,
    Print = 1,
    Derivative = 2,
    Series = 3,
    Constant = 4,
}

impl Hook {
    const OPTIONS: [(Self, &'static str); 5] = [
        (Self::Normalize, "normalization"),
        (Self::Print, "print"),
        (Self::Derivative, "derivative"),
        (Self::Series, "series"),
        (Self::Constant, "constant"),
    ];

    #[inline]
    fn bit(self) -> u8 {
        1u8 << (self as u8)
    }

    #[inline]
    pub(crate) fn any_registered(self) -> bool {
        REGISTERED_HOOKS.load(Ordering::Acquire) & self.bit() != 0
    }

    // Borrowing a registered callback must not require the GIL during a DAG walk.
    pub(crate) fn get(self, expression: &Expr) -> Option<Arc<Py<PyAny>>> {
        if !self.any_registered() {
            return None;
        }
        let name = head(expression)?;
        let state = symbols().read().expect("symbol registry lock");
        state.metadata.get(name)?.hooks.get(&self).cloned()
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(set_namespace, module)?)?;
    module.add_function(wrap_pyfunction!(_symbol_name, module)?)?;
    module.add_function(wrap_pyfunction!(_register_symbol, module)?)
}

/// Returns the canonical expression and whether a Python hook pass is needed.
/// Take both decisions under one read lock, released before invoking Python.
pub(super) fn canonicalize(expression: &Expr) -> PyResult<(Expr, bool)> {
    let state = symbols().read().expect("symbol registry lock");
    let canonical = if state.resolves_names || state.structural_heads != 0 {
        canonicalize_attributes(expression, &state.registry).map_err(symrs_error)?
    } else {
        expression.clone()
    };
    Ok((canonical, state.has_normalizers))
}

pub(crate) fn has_tag(expression: &Expr, tag: &str) -> bool {
    head(expression).is_some_and(|name| {
        let state = symbols().read().expect("symbol registry lock");
        state.registry.has_tag(name, tag)
    })
}

pub(crate) fn tags(expression: &Expr) -> Vec<String> {
    let Some(name) = head(expression) else {
        return Vec::new();
    };
    let state = symbols().read().expect("symbol registry lock");
    state
        .metadata
        .get(name)
        .into_iter()
        .flat_map(|entry| entry.tags.iter().cloned())
        .collect()
}

pub(crate) fn data(
    py: Python<'_>,
    expression: &Expr,
    key: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let data = head(expression).and_then(|name| {
        let state = symbols().read().expect("symbol registry lock");
        state
            .metadata
            .get(name)?
            .data
            .as_ref()
            .map(|data| data.clone_ref(py))
    });
    if let Some(data) = data
        && let Some(value) = data.bind(py).get_item(key)?
    {
        return Ok(value.unbind());
    }
    Ok(py.None())
}

pub(super) fn resolve_application(name: &str) -> String {
    let qualified = qualify(name);
    let state = symbols().read().expect("symbol registry lock");
    if state.metadata.contains_key(&qualified)
        || state.registry.canonical_name(&qualified) != qualified
    {
        return state.registry.canonical_name(&qualified).into_owned();
    }
    state.registry.canonical_name(name).into_owned()
}

/// Sets the calling thread's default namespace, returning its previous value.
#[pyfunction]
#[pyo3(signature = (namespace))]
fn set_namespace(namespace: Option<String>) -> Option<String> {
    NAMESPACE.with(|current| current.replace(namespace.filter(|value| !value.is_empty())))
}

#[pyfunction]
fn _symbol_name(name: &str) -> String {
    let qualified = qualify(name);
    let state = symbols().read().expect("symbol registry lock");
    if qualified == name {
        // Exact names and aliases are valid outside an active namespace. A name
        // merely unique among qualified declarations is a different symbol.
        let resolved = state.registry.canonical_name(name);
        if !name.contains("::") && resolved.contains("::") {
            name.to_owned()
        } else {
            resolved.into_owned()
        }
    } else {
        state.registry.canonical_name(&qualified).into_owned()
    }
}

#[pyfunction]
#[pyo3(signature = (name, flags, aliases, tags, data, hooks))]
fn _register_symbol(
    name: String,
    flags: &Bound<'_, PyDict>,
    aliases: Vec<String>,
    tags: Vec<String>,
    data: Option<Py<PyDict>>,
    hooks: &Bound<'_, PyDict>,
) -> PyResult<()> {
    let mut changes = Vec::new();
    for (flag, enabled) in flags.iter() {
        changes.push((attribute_from_python(&flag)?, enabled.extract::<bool>()?));
    }
    let mut callbacks = BTreeMap::new();
    for (kind, key) in Hook::OPTIONS {
        if let Some(callback) = hooks.get_item(key)? {
            if !callback.is_callable() {
                return Err(PyTypeError::new_err(format!("{key} must be callable")));
            }
            callbacks.insert(kind, Arc::new(callback.unbind()));
        }
    }
    let mut state = symbols().write().expect("symbol registry lock");
    let previous = if state.metadata.contains_key(&name) {
        state.registry.attributes(&name)
    } else {
        SymbolAttributes::empty()
    };
    let mut attributes = previous;
    for (attribute, enabled) in changes {
        if enabled {
            attributes.insert(attribute);
        } else {
            attributes.remove(attribute);
        }
    }
    state.structural_heads -= usize::from(previous.has_structural());
    state.structural_heads += usize::from(attributes.has_structural());
    state.resolves_names |= name.contains("::") || aliases.iter().any(|alias| alias != &name);
    state.has_normalizers |= callbacks.contains_key(&Hook::Normalize);
    let added_hooks = callbacks.keys().fold(0u8, |mask, kind| mask | kind.bit());
    if added_hooks != 0 {
        REGISTERED_HOOKS.fetch_or(added_hooks, Ordering::Release);
    }
    state
        .registry
        .register(&name, attributes)
        .add_tags(&name, tags.iter().cloned());
    for alias in aliases {
        state.registry.alias(alias, &name);
    }
    let entry = state.metadata.entry(name).or_default();
    entry.tags.extend(tags);
    let previous_data = data.and_then(|data| entry.data.replace(data));
    let previous_hooks = callbacks
        .into_iter()
        .filter_map(|(kind, callback)| entry.hooks.insert(kind, callback))
        .collect::<Vec<_>>();
    drop(state);
    drop((previous_data, previous_hooks));
    Ok(())
}

thread_local! {
    static NAMESPACE: RefCell<Option<String>> = const { RefCell::new(None) };
}

fn symbols() -> &'static RwLock<Symbols> {
    static REGISTRY: OnceLock<RwLock<Symbols>> = OnceLock::new();
    REGISTRY.get_or_init(RwLock::default)
}

fn qualify(name: &str) -> String {
    if name.contains("::") {
        return name.to_owned();
    }
    NAMESPACE.with(|namespace| match namespace.borrow().as_ref() {
        Some(namespace) => format!("{namespace}::{name}"),
        None => name.to_owned(),
    })
}

fn head(expression: &Expr) -> Option<&str> {
    match expression.view() {
        ExprView::Symbol(symbol) => Some(symbol.name()),
        ExprView::Function { function, .. } => Some(function.name()),
        _ => None,
    }
}
