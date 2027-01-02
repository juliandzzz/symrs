//! Symmetrized Einstein-de Sitter kernels for the matter power spectrum.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs::Expr;
use symrs_gravity::cosmology::structure::{
    SecondOrderKernels, eds_second_order as rust_eds_second_order,
    eds_third_order as rust_eds_third_order, power_counterterm as rust_power_counterterm,
};

use super::expression_array;
use crate::coerce::{Scalar, items};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySecondOrderKernels>()?;
    module.add_function(wrap_pyfunction!(eds_second_order, module)?)?;
    module.add_function(wrap_pyfunction!(eds_third_order, module)?)?;
    module.add_function(wrap_pyfunction!(power_counterterm, module)?)?;
    Ok(())
}

/// EdS density and normalized velocity-divergence kernels at second order.
#[pyclass(
    frozen,
    name = "SecondOrderKernels",
    module = "symrs.gravity.cosmology"
)]
struct PySecondOrderKernels(SecondOrderKernels);

#[pymethods]
impl PySecondOrderKernels {
    #[getter]
    fn density(&self) -> PyExpr {
        PyExpr::from_expr(self.0.density.clone())
    }

    #[getter]
    fn velocity(&self) -> PyExpr {
        PyExpr::from_expr(self.0.velocity.clone())
    }

    fn __repr__(&self) -> String {
        format!(
            "SecondOrderKernels(density={}, velocity={})",
            self.0.density, self.0.velocity
        )
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r#"\begin{{aligned}}F_2&={}\\G_2&={}\end{{aligned}}"#,
            latex(&self.0.density),
            latex(&self.0.velocity)
        ))
    }
}

/// F2 and G2 from the squared external momenta and their dot product.
#[pyfunction]
fn eds_second_order(
    py: Python<'_>,
    p_squared: Scalar,
    q_squared: Scalar,
    p_dot_q: Scalar,
) -> PyResult<PySecondOrderKernels> {
    py.detach(move || rust_eds_second_order(&p_squared.0, &q_squared.0, &p_dot_q.0))
        .map(PySecondOrderKernels)
        .map_err(symrs_error)
}

/// Symmetric F3 for three nonzero Cartesian wavevectors.
#[pyfunction]
fn eds_third_order(py: Python<'_>, momenta: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    let rows = wavevectors(momenta)?;
    py.detach(move || rust_eds_third_order(std::array::from_fn(|index| &rows[index])))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Leading one-loop EFT contribution to the matter power spectrum.
#[pyfunction]
fn power_counterterm(
    py: Python<'_>,
    sound_speed_squared: Scalar,
    k_squared: Scalar,
    linear_power: Scalar,
) -> PyExpr {
    PyExpr::from_expr(py.detach(move || {
        rust_power_counterterm(&sound_speed_squared.0, &k_squared.0, &linear_power.0)
    }))
}

fn wavevectors(value: &Bound<'_, PyAny>) -> PyResult<[[Expr; 3]; 3]> {
    let mut wavevectors = Vec::with_capacity(3);
    for row in items(value)?.take(4) {
        wavevectors.push(expression_array::<3>(&row?, "each wavevector")?);
    }
    let length = wavevectors.len();
    if length != 3 {
        let observed = if length > 3 {
            "more than 3".to_owned()
        } else {
            length.to_string()
        };
        return Err(PyValueError::new_err(format!(
            "momenta must contain exactly 3 wavevectors, got {observed}"
        )));
    }
    wavevectors
        .try_into()
        .map_err(|_| PyValueError::new_err("momenta must contain exactly 3 wavevectors"))
}
