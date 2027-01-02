//! Checked row-major assignments and exact evaluation.

use pyo3::prelude::*;
use symrs::tensor_ir::TensorBindings;

use crate::coerce::{Rows, Scalar, guarded_matrix_rows, matrix, scalars, wrap_exprs};
use crate::core::PyExpr;
use crate::display::html;
use crate::support::symrs_error;

use super::PyTensorExpr;
use super::dimension::{Sizes, positive_extent};

/// Set concrete sizes before assigning variables. Entries are in row-major order.
#[pyclass(name = "TensorBindings", module = "symrs.tensor_ir")]
pub(super) struct PyTensorBindings(TensorBindings);

#[pymethods]
impl PyTensorBindings {
    #[new]
    #[pyo3(signature = (sizes=None))]
    fn new(sizes: Option<Sizes>) -> Self {
        let mut bindings = TensorBindings::default();
        for (name, size) in sizes.unwrap_or_default() {
            bindings.set_size(name, size);
        }
        Self(bindings)
    }

    fn set_size(&mut self, name: String, size: usize) -> PyResult<()> {
        self.0.set_size(name, positive_extent(size)?);
        Ok(())
    }

    fn bind(&mut self, py: Python<'_>, var: &PyTensorExpr, entries: Vec<Scalar>) -> PyResult<()> {
        py.detach(|| self.0.bind(&var.0, scalars(entries)))
            .map_err(symrs_error)
    }

    fn bind_matrix(
        &mut self,
        py: Python<'_>,
        var: &PyTensorExpr,
        rows: Vec<Vec<Scalar>>,
    ) -> PyResult<()> {
        py.detach(|| {
            self.0
                .bind_matrix(&var.0, &matrix(rows)?)
                .map_err(symrs_error)
        })
    }

    /// Return the exact entries as a flat row-major list (one entry for a scalar).
    fn evaluate(&self, py: Python<'_>, expr: &PyTensorExpr) -> PyResult<Vec<PyExpr>> {
        py.detach(|| self.0.evaluate(&expr.0).map(wrap_exprs))
            .map_err(symrs_error)
    }

    fn matrix(&self, py: Python<'_>, expr: &PyTensorExpr) -> PyResult<Rows> {
        py.detach(|| guarded_matrix_rows(&self.0.matrix(&expr.0).map_err(symrs_error)?))
    }

    /// Flatten the first row_axes dimensions into rows and all remaining axes into columns.
    fn unfold(&self, py: Python<'_>, expr: &PyTensorExpr, row_axes: usize) -> PyResult<Rows> {
        py.detach(|| guarded_matrix_rows(&self.0.unfold(&expr.0, row_axes).map_err(symrs_error)?))
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Tensor bindings",
            "Exact scalar assignments",
            &[("Layout", "Row-major".to_owned())],
        )
    }
}
