//! Integer-spin SO(3) intertwiners in the Condon–Shortley spherical basis.

use pyo3::prelude::*;
use symrs_ml::equivariance::so3::{
    AngularLimits, So3Irrep, TensorProductBasis, recoupling_coefficient as exact_recoupling,
    wigner_3j as exact_3j, wigner_6j as exact_6j,
};

use crate::core::PyExpr;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySo3Irrep>()?;
    module.add_class::<PyTensorProductBasis>()?;
    module.add_function(wrap_pyfunction!(wigner_3j, module)?)?;
    module.add_function(wrap_pyfunction!(wigner_6j, module)?)?;
    module.add_function(wrap_pyfunction!(recoupling_coefficient, module)?)
}

/// The integer-spin irrep of degree ell and dimension 2*ell+1.
#[pyclass(
    frozen,
    eq,
    from_py_object,
    name = "So3Irrep",
    module = "symrs.ml.equivariance"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
struct PySo3Irrep(So3Irrep);

#[pymethods]
impl PySo3Irrep {
    #[new]
    fn new(degree: u32) -> Self {
        Self(So3Irrep::new(degree))
    }

    #[getter]
    fn degree(&self) -> u32 {
        self.0.degree()
    }

    #[getter]
    fn dimension(&self) -> u64 {
        self.0.dimension()
    }
}

/// The Condon–Shortley basis for the multiplicity-free product of two irreps.
#[pyclass(
    frozen,
    eq,
    name = "TensorProductBasis",
    module = "symrs.ml.equivariance"
)]
#[derive(PartialEq, Eq)]
struct PyTensorProductBasis(TensorProductBasis);

#[pymethods]
impl PyTensorProductBasis {
    #[new]
    fn new(left: &PySo3Irrep, right: &PySo3Irrep) -> PyResult<Self> {
        TensorProductBasis::new(left.0, right.0)
            .map(Self)
            .map_err(symrs_error)
    }

    /// Iterate over the allowed output irreps in ascending degree.
    fn channels(&self) -> PySo3Channels {
        PySo3Channels(Box::new(self.0.channels()))
    }

    /// Nonzero ((left weight, right weight), coefficient) terms of the coupled state.
    fn coupled_state(
        &self,
        py: Python<'_>,
        output: &PySo3Irrep,
        magnetic: i64,
    ) -> PyResult<Vec<((i64, i64), PyExpr)>> {
        py.detach(|| {
            self.0
                .coupled_state(output.0, magnetic, AngularLimits::default())
                .map(|state| {
                    state
                        .into_iter()
                        .map(|([left, right], coefficient)| {
                            ((left, right), PyExpr::from_expr(coefficient))
                        })
                        .collect()
                })
        })
        .map_err(symrs_error)
    }
}

#[pyfunction]
fn wigner_3j(py: Python<'_>, irreps: [PySo3Irrep; 3], magnetic: [i64; 3]) -> PyResult<PyExpr> {
    py.detach(|| {
        exact_3j(
            irreps.map(|irrep| irrep.0),
            magnetic,
            AngularLimits::default(),
        )
    })
    .map(PyExpr::from_expr)
    .map_err(symrs_error)
}

#[pyfunction]
fn wigner_6j(py: Python<'_>, rows: [[PySo3Irrep; 3]; 2]) -> PyResult<PyExpr> {
    py.detach(|| {
        exact_6j(
            rows.map(|row| row.map(|irrep| irrep.0)),
            AngularLimits::default(),
        )
    })
    .map(PyExpr::from_expr)
    .map_err(symrs_error)
}

/// Overlap between the two ways of coupling three irreps to one output irrep.
#[pyfunction]
fn recoupling_coefficient(
    py: Python<'_>,
    irreps: [PySo3Irrep; 3],
    intermediate: [PySo3Irrep; 2],
    output: &PySo3Irrep,
) -> PyResult<PyExpr> {
    py.detach(|| {
        exact_recoupling(
            irreps.map(|irrep| irrep.0),
            intermediate.map(|irrep| irrep.0),
            output.0,
            AngularLimits::default(),
        )
    })
    .map(PyExpr::from_expr)
    .map_err(symrs_error)
}

#[pyclass(name = "_So3Channels", module = "symrs.ml.equivariance")]
struct PySo3Channels(Box<dyn Iterator<Item = So3Irrep> + Send + Sync>);

#[pymethods]
impl PySo3Channels {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self) -> Option<PySo3Irrep> {
        self.0.next().map(PySo3Irrep)
    }
}
