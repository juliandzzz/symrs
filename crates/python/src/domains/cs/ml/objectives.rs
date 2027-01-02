//! Neural network primitives over the dimension-free tensor expression graph.

use pyo3::prelude::*;
use symrs_ml::matrix_calc::objectives;

use crate::math::tensor_ir::{PyTensorExpr, unary};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(batched_attention, module)?)?;
    module.add_function(wrap_pyfunction!(categorical_cross_entropy, module)?)?;
    module.add_function(wrap_pyfunction!(residual_mlp, module)?)
}

/// Scaled dot-product attention over matching leading batch and head axes.
#[pyfunction]
fn batched_attention(
    py: Python<'_>,
    query: &PyTensorExpr,
    key: &PyTensorExpr,
    value: &PyTensorExpr,
) -> PyResult<PyTensorExpr> {
    PyTensorExpr::build(py, || {
        objectives::batched_attention(&query.0, &key.0, &value.0)
    })
}

/// Sum the soft-target cross entropy over classes and examples.
#[pyfunction]
fn categorical_cross_entropy(
    py: Python<'_>,
    logits: &PyTensorExpr,
    targets: &PyTensorExpr,
    class_axis: usize,
) -> PyResult<PyTensorExpr> {
    PyTensorExpr::build(py, || {
        objectives::categorical_cross_entropy(&logits.0, &targets.0, class_axis)
    })
}

/// Compute input + activation(input @ up) @ down over the last axis.
#[pyfunction]
fn residual_mlp(
    py: Python<'_>,
    input: &PyTensorExpr,
    up: &PyTensorExpr,
    down: &PyTensorExpr,
    activation: &Bound<'_, PyAny>,
) -> PyResult<PyTensorExpr> {
    let activation = unary(activation)?;
    PyTensorExpr::build(py, || {
        objectives::residual_mlp(&input.0, &up.0, &down.0, activation)
    })
}
