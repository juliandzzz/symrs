//! Core exact-expression model, attributes, parsing, and formatting.

use pyo3::prelude::*;

pub(crate) mod assumptions;
pub(crate) mod attributes;
pub(crate) mod expr;
pub(crate) mod float;
pub(crate) mod latex;
mod ops;
pub(crate) mod parse;
mod printing;
pub(crate) mod programming;
pub(crate) mod symbols;

pub(crate) use attributes::PySymbolRegistry;
pub(crate) use expr::PyExpr;
pub(crate) use float::{PyComplexFloat, PyFloat};
pub(crate) use symrs::{Expr, Symbol};

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyExpr>()?;
    module.add_class::<expr::PyFunctionDefinition>()?;
    module.add_class::<PyFloat>()?;
    module.add_class::<PyComplexFloat>()?;
    assumptions::register(module)?;
    attributes::register(module)?;
    symbols::register(module)?;
    printing::register(module)?;
    ops::register(module)
}
