//! Finite-chain partition sums and helicity.

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use symrs_bio::biophysics::helix::{self, HelixPartition, PolandScheragaEnds};

use crate::coerce::{Scalar, expr};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyHelixPartition>()?;
    module.add_class::<PyPolandScheragaEnds>()?;
    module.add_function(wrap_pyfunction!(zimm_bragg, module)?)?;
    module.add_function(wrap_pyfunction!(poland_scheraga, module)?)
}

/// Partition sum and first unnormalized moment of the number of bound sites.
#[pyclass(frozen, name = "HelixPartition", module = "symrs.bio.biophysics")]
struct PyHelixPartition(HelixPartition);

#[pymethods]
impl PyHelixPartition {
    #[getter]
    fn partition_sum(&self) -> PyExpr {
        PyExpr::from_expr(self.0.partition_sum().clone())
    }

    #[getter]
    fn weighted_bound_sites(&self) -> PyExpr {
        PyExpr::from_expr(self.0.weighted_bound_sites().clone())
    }

    /// The mean bound fraction, or None for an empty chain.
    fn helicity(&self) -> PyResult<Option<PyExpr>> {
        self.0
            .helicity()
            .map(|value| value.map(PyExpr::from_expr))
            .map_err(symrs_error)
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            html::card(
                "HelixPartition",
                "Finite-chain partition sum and first moment",
                &[
                    ("Partition sum", inline_math(&latex(self.0.partition_sum()))),
                    (
                        "Weighted bound sites",
                        inline_math(&latex(self.0.weighted_bound_sites())),
                    ),
                ],
            )
        })
    }
}

/// Whether the end sites of a nonempty chain must be bound.
#[pyclass(
    eq,
    from_py_object,
    frozen,
    name = "PolandScheragaEnds",
    module = "symrs.bio.biophysics"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyPolandScheragaEnds {
    Free,
    Bound,
}

/// Zimm–Bragg finite-chain partition sum with free ends.
#[pyfunction]
fn zimm_bragg(
    py: Python<'_>,
    length: usize,
    initiation: Scalar,
    propagation: Scalar,
) -> PyHelixPartition {
    PyHelixPartition(py.detach(|| helix::zimm_bragg(length, &initiation.0, &propagation.0)))
}

/// Poland–Scheraga partition sum with a scalar weight for each internal gap.
#[pyfunction]
fn poland_scheraga(
    py: Python<'_>,
    length: usize,
    bound_weight: Scalar,
    ends: PyPolandScheragaEnds,
    loop_weight: &Bound<'_, PyAny>,
) -> PyResult<PyHelixPartition> {
    if !loop_weight.is_callable() {
        return Err(PyTypeError::new_err("loop_weight must be callable"));
    }
    let ends = match ends {
        PyPolandScheragaEnds::Free => PolandScheragaEnds::Free,
        PyPolandScheragaEnds::Bound => PolandScheragaEnds::Bound,
    };
    let weights = (1..length.saturating_sub(1))
        .map(|gap| expr(&loop_weight.call1((gap,))?))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyHelixPartition(py.detach(|| {
        helix::poland_scheraga(length, &bound_weight.0, ends, |gap| {
            weights[gap - 1].clone()
        })
    })))
}
