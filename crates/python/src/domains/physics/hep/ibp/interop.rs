//! Python wire boundary for exact external IBP reductions.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use symrs_hep::ibp::{ExternalIbpTables, IntegralFamily, parse_fire_tables, parse_kira_tables};

use super::integral_index;
use crate::core::PyExpr;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_parse_kira_tables, module)?)?;
    module.add_function(wrap_pyfunction!(py_parse_fire_tables, module)?)?;
    Ok(())
}

/// Reads Kira `kira2math` rules into a dict of integral-tuple expansions.
#[pyfunction(name = "parse_kira_tables")]
fn py_parse_kira_tables(py: Python<'_>, text: &str, family_name: &str) -> PyResult<Py<PyDict>> {
    let tables = py
        .detach(|| parse_kira_tables(text, family_name))
        .map_err(symrs_error)?;
    tables_output(py, tables)
}

/// Reads FIRE `.tables` rules using the family index recorded in the file.
#[pyfunction(name = "parse_fire_tables")]
fn py_parse_fire_tables(py: Python<'_>, text: &str, family_index: usize) -> PyResult<Py<PyDict>> {
    let tables = py
        .detach(|| parse_fire_tables(text, family_index))
        .map_err(symrs_error)?;
    tables_output(py, tables)
}

pub(super) fn extract_tables(
    family: &IntegralFamily,
    rules: &Bound<'_, PyDict>,
) -> PyResult<ExternalIbpTables> {
    rules
        .iter()
        .map(|(target, expansion)| {
            let target = integral_index(family, &target)?;
            let expansion = expansion
                .cast::<PyDict>()?
                .iter()
                .map(|(term, coefficient)| {
                    Ok((
                        integral_index(family, &term)?,
                        PyExpr::coerce_expr(&coefficient)?,
                    ))
                })
                .collect::<PyResult<_>>()?;
            Ok((target, expansion))
        })
        .collect()
}

fn tables_output(py: Python<'_>, tables: ExternalIbpTables) -> PyResult<Py<PyDict>> {
    let output = PyDict::new(py);
    for (target, expansion) in tables {
        let terms = PyDict::new(py);
        for (master, coefficient) in expansion {
            let key = PyTuple::new(py, master.powers().iter().copied())?;
            terms.set_item(key, PyExpr::from_expr(coefficient))?;
        }
        output.set_item(PyTuple::new(py, target.powers().iter().copied())?, terms)?;
    }
    Ok(output.unbind())
}
