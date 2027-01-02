use pyo3::prelude::*;
use symrs_bio::epidemiology::{Equilibrium, InteriorEquilibriumFamily};

use crate::coerce::{Rows, expressions, guarded_matrix_rows};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::display::html;
use crate::domains::engineering::control::RouthTable;
use crate::math::real_geometry::PyRealFormula;
use crate::support::symrs_error;

/// A candidate equilibrium with exact feasibility and strict linear stability conditions.
#[pyclass(frozen, name = "Equilibrium", module = "symrs.bio.epidemiology")]
pub(super) struct PyEquilibrium(Equilibrium);

#[pymethods]
impl PyEquilibrium {
    #[getter]
    fn point(&self) -> Vec<PyExpr> {
        expressions(self.0.point().iter().cloned())
    }

    #[getter]
    fn jacobian(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| guarded_matrix_rows(self.0.jacobian()))
    }

    #[getter]
    fn feasibility(&self, py: Python<'_>) -> PyRealFormula {
        py.detach(|| self.0.feasibility().clone().into())
    }

    /// Routh table of the full linearization, without feasibility constraints.
    fn routh(&self, py: Python<'_>) -> PyResult<RouthTable> {
        py.detach(|| self.0.routh())
            .map(RouthTable::from)
            .map_err(symrs_error)
    }

    fn strict_stability_region(&self, py: Python<'_>) -> PyResult<PyRealFormula> {
        py.detach(|| self.0.strict_stability_region().map(PyRealFormula::from))
            .map_err(symrs_error)
    }
}

impl From<Equilibrium> for PyEquilibrium {
    fn from(equilibrium: Equilibrium) -> Self {
        Self(equilibrium)
    }
}

/// An interior equilibrium family with free state coordinates and exact feasibility conditions.
#[pyclass(
    frozen,
    name = "InteriorEquilibriumFamily",
    module = "symrs.bio.epidemiology"
)]
pub(super) struct PyInteriorEquilibriumFamily(InteriorEquilibriumFamily);

#[pymethods]
impl PyInteriorEquilibriumFamily {
    #[getter]
    fn point(&self) -> Vec<PyExpr> {
        expressions(self.0.point().iter().cloned())
    }

    /// Free state coordinates parameterizing the family, in state order.
    #[getter]
    fn parameters(&self) -> Vec<String> {
        self.0
            .parameters()
            .iter()
            .map(|parameter| parameter.name().to_owned())
            .collect()
    }

    #[getter]
    fn feasibility(&self, py: Python<'_>) -> PyRealFormula {
        py.detach(|| self.0.feasibility().clone().into())
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let point = self
                .0
                .point()
                .iter()
                .map(latex)
                .collect::<Vec<_>>()
                .join(r",\ ");
            let parameters = self
                .0
                .parameters()
                .iter()
                .map(|parameter| parameter.name())
                .collect::<Vec<_>>()
                .join(", ");
            html::card(
                "InteriorEquilibriumFamily",
                "Interior equilibria parameterized by free state coordinates",
                &[
                    ("Free coordinates", parameters),
                    ("Point", inline_math(&point)),
                    ("Feasibility", self.0.feasibility().to_string()),
                ],
            )
        })
    }
}

impl From<InteriorEquilibriumFamily> for PyInteriorEquilibriumFamily {
    fn from(family: InteriorEquilibriumFamily) -> Self {
        Self(family)
    }
}
