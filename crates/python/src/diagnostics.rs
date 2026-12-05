//! Opt-in structured tracing for debugging symbolic simplification, CAD/QE, and solving.
//!
//! Tracing stays completely inactive (zero subscriber installed) until either
//! the `SYMRS_LOG` environment variable is set at import time or Python calls
//! `symrs.enable_tracing(...)`.

use std::sync::OnceLock;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use tracing_subscriber::filter::EnvFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::reload;
use tracing_subscriber::util::SubscriberInitExt;

type FilterHandle = reload::Handle<EnvFilter, tracing_subscriber::Registry>;

static FILTER_HANDLE: OnceLock<FilterHandle> = OnceLock::new();

/// Installs the tracing subscriber when `SYMRS_LOG` is set and non-empty.
pub(crate) fn init_from_env() {
    let Ok(spec) = std::env::var("SYMRS_LOG") else {
        return;
    };
    if spec.trim().is_empty() {
        return;
    }
    if let Ok(filter) = EnvFilter::try_new(spec) {
        let _ = install_or_reload(filter);
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(enable_tracing, module)?)?;
    module.add_function(wrap_pyfunction!(disable_tracing, module)?)?;
    Ok(())
}

fn install_or_reload(filter: EnvFilter) -> Result<(), String> {
    if let Some(handle) = FILTER_HANDLE.get() {
        return handle.reload(filter).map_err(|error| error.to_string());
    }
    let (layer, handle) = reload::Layer::new(filter);
    let fmt_layer = tracing_subscriber::fmt::layer()
        .with_writer(std::io::stderr)
        .with_target(true)
        .compact();
    let subscriber = tracing_subscriber::registry().with(layer).with(fmt_layer);
    subscriber
        .try_init()
        .map_err(|error| format!("failed to initialize tracing subscriber: {error}"))?;
    let _ = FILTER_HANDLE.set(handle);
    Ok(())
}

/// Enables structured Rust debug tracing to stderr using an `EnvFilter` directive.
///
/// Examples: `"symrs::simplify=debug"`, `"symrs::real_geometry=debug"`,
/// `"symrs=debug,symrs_python=debug"`.
#[pyfunction]
#[pyo3(signature = (filter = "symrs=debug,symrs_python=debug"))]
fn enable_tracing(filter: &str) -> PyResult<()> {
    let parsed = EnvFilter::try_new(filter).map_err(|error| {
        PyValueError::new_err(format!("invalid trace filter {filter:?}: {error}"))
    })?;
    install_or_reload(parsed).map_err(PyValueError::new_err)
}

/// Silences structured Rust debug tracing.
#[pyfunction]
fn disable_tracing() -> PyResult<()> {
    let Some(handle) = FILTER_HANDLE.get() else {
        return Ok(());
    };
    let off = EnvFilter::try_new("off").expect("literal off filter is valid");
    handle
        .reload(off)
        .map_err(|error| PyValueError::new_err(error.to_string()))
}
