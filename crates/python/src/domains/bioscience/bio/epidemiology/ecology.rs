use pyo3::prelude::*;
use symrs_bio::epidemiology::ecology::{
    AdaptiveDerivatives, LotkaVolterra, PriceDecomposition, ReplicatorMutator,
};

use crate::coerce::{Scalar, Variable, expressions, matrix, scalars, variables};
use crate::core::PyExpr;
use crate::math::real_geometry::PyRealFormula;
use crate::support::symrs_error;

use super::equilibrium::{PyEquilibrium, PyInteriorEquilibriumFamily};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyLotkaVolterra>()?;
    module.add_class::<PyInteriorEquilibriumFamily>()?;
    module.add_class::<PyReplicatorMutator>()?;
    module.add_class::<PyPriceDecomposition>()?;
    module.add_class::<PyAdaptiveDerivatives>()
}

/// Generalized Lotka–Volterra field in the supplied state order.
#[pyclass(frozen, name = "LotkaVolterra", module = "symrs.bio.epidemiology")]
struct PyLotkaVolterra(LotkaVolterra);

#[pymethods]
impl PyLotkaVolterra {
    #[new]
    fn new(
        py: Python<'_>,
        states: Vec<Variable>,
        growth: Vec<Scalar>,
        interactions: Vec<Vec<Scalar>>,
    ) -> PyResult<Self> {
        py.detach(|| {
            LotkaVolterra::new(&variables(states), &scalars(growth), matrix(interactions)?)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[getter]
    fn field(&self) -> Vec<PyExpr> {
        expressions(self.0.field().iter().cloned())
    }

    fn interior_equilibrium(&self, py: Python<'_>) -> PyResult<PyEquilibrium> {
        py.detach(|| self.0.interior_equilibrium())
            .map(PyEquilibrium::from)
            .map_err(symrs_error)
    }

    /// Parameterized interior family when the interaction matrix is singular.
    fn interior_equilibrium_family(&self, py: Python<'_>) -> PyResult<PyInteriorEquilibriumFamily> {
        py.detach(|| self.0.interior_equilibrium_family())
            .map(PyInteriorEquilibriumFamily::from)
            .map_err(symrs_error)
    }
}

/// Exact replicator–mutator field with mutation indexed as `[parent][offspring]`.
#[pyclass(frozen, name = "ReplicatorMutator", module = "symrs.bio.epidemiology")]
struct PyReplicatorMutator(ReplicatorMutator);

#[pymethods]
impl PyReplicatorMutator {
    #[new]
    fn new(
        py: Python<'_>,
        frequency: Vec<Scalar>,
        fitness: Vec<Scalar>,
        mutation: Vec<Vec<Scalar>>,
    ) -> PyResult<Self> {
        py.detach(|| {
            ReplicatorMutator::new(&scalars(frequency), &scalars(fitness), &matrix(mutation)?)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[getter]
    fn field(&self) -> Vec<PyExpr> {
        expressions(self.0.field().iter().cloned())
    }

    #[getter]
    fn admissibility(&self, py: Python<'_>) -> PyRealFormula {
        py.detach(|| self.0.admissibility().clone().into())
    }
}

/// Exact within- and between-group components of a change in a weighted mean.
#[pyclass(frozen, name = "PriceDecomposition", module = "symrs.bio.epidemiology")]
struct PyPriceDecomposition(PriceDecomposition);

#[pymethods]
impl PyPriceDecomposition {
    #[new]
    fn new(
        py: Python<'_>,
        weights: Vec<Scalar>,
        contribution: Vec<Scalar>,
        ancestral: Vec<Scalar>,
        descendant: Vec<Scalar>,
    ) -> PyResult<Self> {
        py.detach(|| {
            PriceDecomposition::new(
                &scalars(weights),
                &scalars(contribution),
                &scalars(ancestral),
                &scalars(descendant),
            )
        })
        .map(Self)
        .map_err(symrs_error)
    }

    #[getter]
    fn change(&self) -> PyExpr {
        PyExpr::from_expr(self.0.change().clone())
    }

    #[getter]
    fn between(&self) -> PyExpr {
        PyExpr::from_expr(self.0.between().clone())
    }

    #[getter]
    fn within(&self) -> PyExpr {
        PyExpr::from_expr(self.0.within().clone())
    }

    #[getter]
    fn admissibility(&self, py: Python<'_>) -> PyRealFormula {
        py.detach(|| self.0.admissibility().clone().into())
    }
}

/// Exact one-dimensional local derivative certificates for an ecological invasion function.
#[pyclass(
    frozen,
    name = "AdaptiveDerivatives",
    module = "symrs.bio.epidemiology"
)]
struct PyAdaptiveDerivatives(AdaptiveDerivatives);

#[pymethods]
impl PyAdaptiveDerivatives {
    #[new]
    fn new(
        py: Python<'_>,
        invasion: Scalar,
        resident: Variable,
        candidate: Variable,
    ) -> PyResult<Self> {
        py.detach(|| AdaptiveDerivatives::new(&invasion.0, &resident.0, &candidate.0))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn gradient(&self) -> PyExpr {
        PyExpr::from_expr(self.0.gradient().clone())
    }

    #[getter]
    fn convergence_slope(&self) -> PyExpr {
        PyExpr::from_expr(self.0.convergence_slope().clone())
    }

    #[getter]
    fn invasion_curvature(&self) -> PyExpr {
        PyExpr::from_expr(self.0.invasion_curvature().clone())
    }

    fn local_noninvasion_region(&self, py: Python<'_>) -> PyResult<PyRealFormula> {
        py.detach(|| self.0.local_noninvasion_region().map(PyRealFormula::from))
            .map_err(symrs_error)
    }

    fn convergence_stability_region(&self, py: Python<'_>) -> PyResult<PyRealFormula> {
        py.detach(|| {
            self.0
                .convergence_stability_region()
                .map(PyRealFormula::from)
        })
        .map_err(symrs_error)
    }

    fn attracting_noninvasion_region(&self, py: Python<'_>) -> PyResult<PyRealFormula> {
        py.detach(|| {
            self.0
                .attracting_noninvasion_region()
                .map(PyRealFormula::from)
        })
        .map_err(symrs_error)
    }
}
