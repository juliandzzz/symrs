//! Verified linearizations and symbolic local dynamics.
use crate::coerce::{
    Rows, Scalar, Variable, guarded_matrix_rows, matrix, scalars, variables, wrap_exprs,
};
use crate::core::PyExpr;
use crate::display::html;
use crate::support::symrs_error;
use pyo3::prelude::*;
use symrs::math::diffeq::dynamics::{
    center::{self, CenterManifoldJet, CenterManifoldLimits, CenterSplit},
    equilibrium,
    periodic::{self, ExactFloquet, FloquetLimits, FloquetSegment},
};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyCenterManifoldJet>()?;
    module.add_class::<PyExactFloquet>()?;
    module.add_function(wrap_pyfunction!(linearize_equilibrium, module)?)?;
    module.add_function(wrap_pyfunction!(classify_linearization, module)?)?;
    module.add_function(wrap_pyfunction!(center_manifold, module)?)?;
    module.add_function(wrap_pyfunction!(floquet_piecewise_constant, module)?)?;
    Ok(())
}

#[pyfunction]
fn linearize_equilibrium(
    py: Python<'_>,
    field: Vec<Scalar>,
    state: Vec<Variable>,
    point: Vec<Scalar>,
) -> PyResult<Rows> {
    let value = py
        .detach(|| {
            equilibrium::linearize_equilibrium(
                &scalars(field),
                &variables(state),
                &scalars(point),
                None,
            )
        })
        .map_err(symrs_error)?;
    guarded_matrix_rows(&value)
}
#[pyfunction]
fn classify_linearization(py: Python<'_>, entries: Vec<Vec<Scalar>>) -> PyResult<String> {
    let value = matrix(entries)?;
    py.detach(|| equilibrium::classify_linearization(&value, None))
        .map(|kind| format!("{kind:?}"))
        .map_err(symrs_error)
}
#[pyfunction]
fn center_manifold(
    py: Python<'_>,
    state: Vec<Variable>,
    field: Vec<Scalar>,
    center_dimension: usize,
    order: u32,
) -> PyResult<PyCenterManifoldJet> {
    py.detach(|| {
        center::center_manifold(
            &variables(state),
            &scalars(field),
            CenterSplit::Coordinates { center_dimension },
            order,
            CenterManifoldLimits::default(),
        )
    })
    .map(PyCenterManifoldJet)
    .map_err(symrs_error)
}
#[pyfunction]
fn floquet_piecewise_constant(
    py: Python<'_>,
    segments: Vec<(Vec<Vec<Scalar>>, Scalar)>,
) -> PyResult<PyExactFloquet> {
    let segments = segments
        .into_iter()
        .map(|(coefficient, duration)| Ok((matrix(coefficient)?, duration.0)))
        .collect::<PyResult<Vec<_>>>()?;
    py.detach(|| {
        let segments: Vec<_> = segments
            .iter()
            .map(|(coefficient, duration)| FloquetSegment {
                coefficient,
                duration,
            })
            .collect();
        periodic::floquet_piecewise_constant(&segments, FloquetLimits::default())
    })
    .map(PyExactFloquet)
    .map_err(symrs_error)
}

#[pyclass(frozen, name = "CenterManifoldJet", module = "symrs.solvers")]
struct PyCenterManifoldJet(CenterManifoldJet);

#[pymethods]
impl PyCenterManifoldJet {
    #[getter]
    fn order(&self) -> u32 {
        self.0.order
    }
    #[getter]
    fn graph(&self) -> Vec<PyExpr> {
        wrap_exprs(self.0.graph.iter().cloned())
    }
    #[getter]
    fn reduced_field(&self) -> Vec<PyExpr> {
        wrap_exprs(self.0.reduced_field.iter().cloned())
    }
    #[getter]
    fn invariance_residual(&self) -> Vec<PyExpr> {
        wrap_exprs(self.0.invariance_residual.iter().cloned())
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Center manifold",
            "Finite local invariance jet",
            &[
                ("Order", self.0.order.to_string()),
                (
                    "Center dimension",
                    self.0.center_variables.len().to_string(),
                ),
            ],
        )
    }
}

#[pyclass(frozen, name = "ExactFloquet", module = "symrs.solvers")]
struct PyExactFloquet(ExactFloquet);

#[pymethods]
impl PyExactFloquet {
    #[getter]
    fn period(&self) -> PyExpr {
        PyExpr::from_expr(self.0.period.clone())
    }
    #[getter]
    fn monodromy(&self) -> PyResult<Rows> {
        guarded_matrix_rows(&self.0.monodromy)
    }
    #[getter]
    fn modes(&self) -> Vec<(PyExpr, PyExpr, usize)> {
        self.0
            .modes
            .iter()
            .map(|m| {
                (
                    PyExpr::from_expr(m.multiplier.clone()),
                    PyExpr::from_expr(m.exponent.clone()),
                    m.multiplicity,
                )
            })
            .collect()
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Floquet monodromy",
            "Exact one-period evolution",
            &[
                ("Period", self.0.period.to_string()),
                ("Distinct modes", self.0.modes.len().to_string()),
            ],
        )
    }
}
