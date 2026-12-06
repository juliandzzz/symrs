//! Bulk conformal cubic wavefunction coefficients in exact de Sitter.

use pyo3::prelude::*;
use symrs_gravity::cosmology::conformal::BulkConformalCubic;

use super::expression_array;
use crate::coerce::Scalar;
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyBulkConformalCubic>()?;
    Ok(())
}

/// Constant bulk cubic potential for a conformally coupled de Sitter scalar.
#[pyclass(
    frozen,
    name = "BulkConformalCubic",
    module = "symrs.gravity.cosmology"
)]
struct PyBulkConformalCubic(BulkConformalCubic);

#[pymethods]
impl PyBulkConformalCubic {
    #[new]
    fn new(py: Python<'_>, coupling: Scalar, hubble: Scalar) -> PyResult<Self> {
        py.detach(move || BulkConformalCubic::new(&coupling.0, &hubble.0))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Renormalized psi3 with a late-time local phase subtraction.
    fn psi3(
        &self,
        py: Python<'_>,
        momenta: &Bound<'_, PyAny>,
        subtraction_momentum: Scalar,
    ) -> PyResult<PyExpr> {
        let momenta = expression_array::<3>(momenta, "momenta")?;
        py.detach(|| {
            self.0.psi3(
                [&momenta[0], &momenta[1], &momenta[2]],
                &subtraction_momentum.0,
            )
        })
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
    }

    /// Finite tree exchange for one partition.
    fn psi4_exchange_channel(
        &self,
        py: Python<'_>,
        left: &Bound<'_, PyAny>,
        right: &Bound<'_, PyAny>,
        s: Scalar,
    ) -> PyResult<PyExpr> {
        let left = expression_array::<2>(left, "left")?;
        let right = expression_array::<2>(right, "right")?;
        py.detach(|| {
            self.0
                .psi4_exchange_channel([&left[0], &left[1]], [&right[0], &right[1]], &s.0)
        })
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
    }

    fn __repr__(&self) -> String {
        "BulkConformalCubic()".to_owned()
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r#"\text{{Bulk conformal cubic}},\quad \lambda/H={}"#,
            latex(self.0.vertex_strength())
        ))
    }
}
