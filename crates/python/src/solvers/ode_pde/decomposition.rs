//! Disjoint Janet specializations and radical differential membership.

use pyo3::prelude::*;
use symrs::Polynomial;
use symrs::math::diffeq::diff_algebra::{
    self, DiffAlgebraError, RosenfeldGroebner, ThomasDecomposition, ThomasNode,
};

use super::diff_algebra::{PyDifferentialComponent, PyDifferentialRing, diff_limits, solve_system};
use crate::coerce::{Scalar, wrap_exprs};
use crate::core::PyExpr;
use crate::display::html::card;
use crate::support::PyErrorMapping;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyThomasDecomposition>()?;
    module.add_class::<PyRosenfeldGroebner>()?;
    module.add_function(wrap_pyfunction!(rifsimp, module)?)?;
    module.add_function(wrap_pyfunction!(rosenfeld_groebner, module)?)
}

/// Build the complete disjoint Janet/Thomas tree. Inequations must be nonzero.
#[pyfunction(signature=(ring, equations, inequations=None, *, max_steps=None,max_order=None))]
fn rifsimp(
    py: Python<'_>,
    ring: &PyDifferentialRing,
    equations: &Bound<'_, PyAny>,
    inequations: Option<&Bound<'_, PyAny>>,
    max_steps: Option<usize>,
    max_order: Option<usize>,
) -> PyResult<PyThomasDecomposition> {
    solve_system(
        py,
        ring,
        equations,
        inequations,
        diff_limits(max_steps, max_order),
        diff_algebra::rifsimp,
    )
    .map(PyThomasDecomposition)
}

/// Cache saturated components for repeated radical ideal membership queries.
#[pyfunction(signature=(ring, equations, inequations=None, *, max_steps=None,max_order=None))]
fn rosenfeld_groebner(
    py: Python<'_>,
    ring: &PyDifferentialRing,
    equations: &Bound<'_, PyAny>,
    inequations: Option<&Bound<'_, PyAny>>,
    max_steps: Option<usize>,
    max_order: Option<usize>,
) -> PyResult<PyRosenfeldGroebner> {
    solve_system(
        py,
        ring,
        equations,
        inequations,
        diff_limits(max_steps, max_order),
        diff_algebra::rosenfeld_groebner,
    )
    .map(PyRosenfeldGroebner)
}

/// A binary specialization tree rooted at node zero.
#[pyclass(frozen, name = "ThomasDecomposition", module = "symrs.ode")]
struct PyThomasDecomposition(ThomasDecomposition);

#[pymethods]
impl PyThomasDecomposition {
    #[getter]
    fn components(&self, py: Python<'_>) -> Vec<PyDifferentialComponent> {
        py.detach(|| {
            self.0
                .components()
                .iter()
                .cloned()
                .map(PyDifferentialComponent)
                .collect()
        })
    }

    /// Nodes are tagged tuples: (split, polynomial, zero, nonzero),
    /// (component, index), or (inconsistent, obstructions).
    #[getter]
    fn nodes(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        use pyo3::IntoPyObjectExt;
        self.0
            .nodes()
            .iter()
            .map(|node| match node {
                ThomasNode::Split {
                    polynomial,
                    zero,
                    nonzero,
                } => (
                    "split",
                    PyExpr::from_expr(polynomial.to_expr()),
                    *zero,
                    *nonzero,
                )
                    .into_py_any(py),
                ThomasNode::Component(i) => ("component", *i).into_py_any(py),
                ThomasNode::Inconsistent { obstructions } => (
                    "inconsistent",
                    wrap_exprs(obstructions.iter().map(Polynomial::to_expr)),
                )
                    .into_py_any(py),
            })
            .collect()
    }

    fn _repr_html_(&self) -> String {
        card(
            "Thomas decomposition",
            "Disjoint Janet systems",
            &[
                ("Nodes", self.0.nodes().len().to_string()),
                ("Components", self.0.components().len().to_string()),
            ],
        )
    }
}

/// Intersection of the radical differential ideals of regular systems.
#[pyclass(frozen, name = "RosenfeldGroebner", module = "symrs.ode")]
struct PyRosenfeldGroebner(RosenfeldGroebner);

#[pymethods]
impl PyRosenfeldGroebner {
    #[getter]
    fn components(&self, py: Python<'_>) -> Vec<PyDifferentialComponent> {
        py.detach(|| {
            self.0
                .components()
                .iter()
                .cloned()
                .map(PyDifferentialComponent)
                .collect()
        })
    }

    #[pyo3(signature=(expression,*,max_steps=None,max_order=None))]
    fn contains(
        &self,
        py: Python<'_>,
        expression: Scalar,
        max_steps: Option<usize>,
        max_order: Option<usize>,
    ) -> PyResult<bool> {
        py.detach(|| {
            self.0.contains(
                &Polynomial::from_expr(&expression.0)?,
                diff_limits(max_steps, max_order),
            )
        })
        .map_err(PyErrorMapping::into_py_err)
    }

    /// One differential pseudo-normal form per component, up to invertible factors.
    #[pyo3(signature=(expression,*,max_steps=None,max_order=None))]
    fn normal_forms(
        &self,
        py: Python<'_>,
        expression: Scalar,
        max_steps: Option<usize>,
        max_order: Option<usize>,
    ) -> PyResult<Vec<PyExpr>> {
        py.detach(|| {
            let forms = self.0.normal_forms(
                &Polynomial::from_expr(&expression.0)?,
                diff_limits(max_steps, max_order),
            )?;
            Ok::<_, DiffAlgebraError>(wrap_exprs(forms.iter().map(Polynomial::to_expr)))
        })
        .map_err(PyErrorMapping::into_py_err)
    }

    fn _repr_html_(&self) -> String {
        card(
            "Rosenfeld–Gröbner",
            "Radical differential ideal",
            &[("Components", self.0.components().len().to_string())],
        )
    }
}
