//! Magri's bi-Hamiltonian KdV hierarchy and conserved currents.

use pyo3::prelude::*;
use symrs_continuum::integrable_pde as p;

use super::jet::PyEvolutionJet;
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyKdvCurrent>()?;
    module.add_function(wrap_pyfunction!(kdv_hierarchy, module)?)?;
    Ok(())
}

/// A density and flux on the KdV flow `u_t = -6u u_x - u_xxx`.
#[pyclass(frozen, name = "KdvCurrent", module = "symrs.continuum.integrable_pde")]
struct PyKdvCurrent(p::KdvCurrent);

#[pymethods]
impl PyKdvCurrent {
    #[getter]
    fn density(&self) -> PyExpr {
        PyExpr::from_expr(self.0.density().clone())
    }

    #[getter]
    fn flux(&self) -> PyExpr {
        PyExpr::from_expr(self.0.flux().clone())
    }

    #[getter]
    fn variational_gradient(&self) -> PyExpr {
        PyExpr::from_expr(self.0.variational_gradient().clone())
    }

    /// Evaluates `d_t rho + d_x J` on the KdV flow.
    fn conservation_residual(&self) -> PyResult<PyExpr> {
        self.0
            .conservation_residual()
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Evaluates the Euler variational derivative of the density minus the stored gradient.
    fn variational_residual(&self) -> PyResult<PyExpr> {
        self.0
            .variational_residual()
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}\rho &= {}\\ J &= {}\\ \frac{{\delta H}}{{\delta u}} &= {}\end{{aligned}}",
            latex(self.0.density()),
            latex(self.0.flux()),
            latex(self.0.variational_gradient())
        ))
    }

    fn __repr__(&self) -> String {
        format!("KdvCurrent(density={})", self.0.density())
    }
}

/// Generates `H_0` through `H_4` by the Lenard-Magri recursion.
#[pyfunction]
fn kdv_hierarchy(field: &PyEvolutionJet) -> PyResult<Vec<PyKdvCurrent>> {
    p::kdv_hierarchy(field.native())
        .map(|currents| currents.into_iter().map(PyKdvCurrent).collect())
        .map_err(symrs_error)
}
