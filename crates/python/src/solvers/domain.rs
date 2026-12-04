//! Solution-domain markers accepted by `Expr.solve`.

use pyo3::PyTypeInfo;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use crate::core::latex::inline_math;

/// Singleton marker for the real solution domain, exported as `symrs.Reals`.
#[pyclass(frozen, name = "_Reals", module = "symrs")]
pub(crate) struct RealsMarker;

#[pymethods]
impl RealsMarker {
    fn _repr_latex_(&self) -> String {
        inline_math(r"\mathbb{R}")
    }

    fn __repr__(&self) -> &'static str {
        "Reals"
    }
}

/// The exact domain a solve request is restricted to.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SolveDomain {
    /// Generic exact solving: real and complex solutions are both allowed.
    Generic,
    /// Restrict the solution set to real values.
    Reals,
}

impl SolveDomain {
    pub(crate) fn from_python(domain: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let Some(domain) = domain else {
            return Ok(Self::Generic);
        };
        if domain.is_none() {
            return Ok(Self::Generic);
        }
        let py = domain.py();
        if domain.is_instance_of::<RealsMarker>() || domain.is(RealsMarker::type_object(py)) {
            return Ok(Self::Reals);
        }
        Err(PyTypeError::new_err("domain must be None or symrs.Reals"))
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<RealsMarker>()?;
    module.add("Reals", Py::new(module.py(), RealsMarker)?)?;
    Ok(())
}
