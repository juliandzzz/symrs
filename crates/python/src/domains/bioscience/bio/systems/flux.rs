//! Rational stoichiometric kernels and support-minimal flux vectors.

use pyo3::prelude::*;
use symrs::math::SymbolicMatrixLimits;
use symrs_bio::systems::flux::{FluxMode, ReactionDirection, Stoichiometry};

use crate::coerce::{Rows, Scalar, fraction, matrix as matrix_from_rows, matrix_rows};
use crate::domains::bioscience::crnt::ReactionNetwork;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyReactionDirection>()?;
    module.add_class::<PyFluxMode>()?;
    module.add_class::<PyStoichiometry>()
}

/// The allowed sign of a flux in its matrix column orientation.
#[pyclass(
    eq,
    eq_int,
    from_py_object,
    frozen,
    name = "ReactionDirection",
    module = "symrs.bio.systems"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyReactionDirection {
    ForwardOnly,
    Reversible,
}

impl From<PyReactionDirection> for ReactionDirection {
    fn from(value: PyReactionDirection) -> Self {
        match value {
            PyReactionDirection::ForwardOnly => Self::ForwardOnly,
            PyReactionDirection::Reversible => Self::Reversible,
        }
    }
}

/// A nonzero, support-minimal flux vector in sparse form.
#[pyclass(frozen, name = "FluxMode", module = "symrs.bio.systems")]
struct PyFluxMode(FluxMode);

#[pymethods]
impl PyFluxMode {
    /// Returns nonzero `(reaction_index, flux)` pairs in reaction order.
    fn terms(&self, py: Python<'_>) -> PyResult<Vec<(usize, Py<PyAny>)>> {
        self.0
            .terms()
            .map(|(index, flux)| Ok((index, fraction(py, flux)?)))
            .collect()
    }
}

/// An unguarded rational species-by-reaction matrix.
#[pyclass(frozen, name = "Stoichiometry", module = "symrs.bio.systems")]
struct PyStoichiometry(Stoichiometry);

#[pymethods]
impl PyStoichiometry {
    #[staticmethod]
    fn from_matrix(py: Python<'_>, matrix: Vec<Vec<Scalar>>) -> PyResult<Self> {
        py.detach(|| {
            Stoichiometry::from_matrix(matrix_from_rows(matrix)?, SymbolicMatrixLimits::default())
                .map(Self)
                .map_err(symrs_error)
        })
    }

    /// Uses the reaction network column order, including both directed columns of reversible pairs.
    #[staticmethod]
    fn from_network(py: Python<'_>, network: &ReactionNetwork) -> PyResult<Self> {
        py.detach(|| {
            Stoichiometry::from_network(network.as_native(), SymbolicMatrixLimits::default())
        })
        .map(Self)
        .map_err(symrs_error)
    }

    /// Returns the flux kernel basis as column matrices in reaction coordinates.
    fn flux_kernel(&self, py: Python<'_>) -> PyResult<Vec<Rows>> {
        py.detach(|| {
            self.0
                .flux_kernel()
                .map_err(symrs_error)?
                .iter()
                .map(matrix_rows)
                .collect()
        })
    }

    /// Returns the conservation kernel basis as column matrices in species coordinates.
    fn conservation_kernel(&self, py: Python<'_>) -> PyResult<Vec<Rows>> {
        py.detach(|| {
            self.0
                .conservation_kernel()
                .map_err(symrs_error)?
                .iter()
                .map(matrix_rows)
                .collect()
        })
    }

    /// Enumerates all feasible support-minimal flux vectors within the native work budget.
    fn elementary_flux_modes(
        &self,
        py: Python<'_>,
        directions: Vec<PyReactionDirection>,
        max_support_tests: usize,
    ) -> PyResult<Vec<PyFluxMode>> {
        py.detach(|| {
            let directions: Vec<_> = directions
                .into_iter()
                .map(ReactionDirection::from)
                .collect();
            self.0
                .elementary_flux_modes(&directions, max_support_tests)
                .map(|modes| modes.into_iter().map(PyFluxMode).collect())
                .map_err(symrs_error)
        })
    }
}
