//! Passive cable Green functions.

use pyo3::prelude::*;
use symrs_bio::biophysics::cable::{CableBoundary, PassiveCable};

use crate::coerce::Scalar;
use crate::core::PyExpr;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyCableBoundary>()?;
    module.add_class::<PyPassiveCable>()
}

/// Homogeneous boundary condition at both cable ends.
#[pyclass(
    eq,
    from_py_object,
    frozen,
    name = "CableBoundary",
    module = "symrs.bio.biophysics"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyCableBoundary {
    Clamped,
    Sealed,
}

/// Green functions for a homogeneous passive cable.
#[pyclass(frozen, name = "PassiveCable", module = "symrs.bio.biophysics")]
struct PyPassiveCable(PassiveCable);

#[pymethods]
impl PyPassiveCable {
    #[new]
    fn new(diffusivity: Scalar, decay: Scalar) -> PyResult<Self> {
        PassiveCable::new(&diffusivity.0, &decay.0)
            .map(Self)
            .map_err(symrs_error)
    }

    /// Causal whole-line impulse Green function on the positive-time domain.
    fn whole_line_impulse(&self, displacement: Scalar, time: Scalar) -> PyResult<PyExpr> {
        self.0
            .whole_line_impulse(&displacement.0, &time.0)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Whole-line Laplace Green function for a unit point source.
    fn whole_line_resolvent(&self, displacement: Scalar, laplace: Scalar) -> PyResult<PyExpr> {
        self.0
            .whole_line_resolvent(&displacement.0, &laplace.0)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Finite-interval Laplace Green function, with the two positions given in increasing order.
    fn interval_resolvent(
        &self,
        boundary: PyCableBoundary,
        length: Scalar,
        left: Scalar,
        right: Scalar,
        laplace: Scalar,
    ) -> PyResult<PyExpr> {
        let boundary = match boundary {
            PyCableBoundary::Clamped => CableBoundary::Clamped,
            PyCableBoundary::Sealed => CableBoundary::Sealed,
        };
        self.0
            .interval_resolvent(boundary, &length.0, &left.0, &right.0, &laplace.0)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
}
