//! Exact univariate differential equations and their certified canonical form.

use num_complex::Complex64 as PythonComplex;
use num_rational::BigRational;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use symrs_algebra::RationalFunction;
use symrs_algebra::high_precision::BinaryPrecision;
use symrs_hep::SeedBounds;
use symrs_hep::flow::{
    CanonicalSystem, DifferentialEquationSystem, EvaluationOptions, FlowError, IntegralEvaluator,
    MpIntegralEvaluator,
};
use symrs_hep::ibp::CacheReductionOptions;

use crate::core::PyExpr;
use crate::support::symrs_error;

use super::super::hyperlog::PyHyperlogExpr;
use super::super::ibp::{PyIbpReductionCache, PyIntegralFamily};
use super::super::rational_object;
use super::{cache_stats_dict, integral_basis, python_complex, rational_matrix};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyDifferentialEquationSystem>()?;
    module.add_class::<PyCanonicalSystem>()
}

/// An exact matrix differential equation in one kinematic flow parameter.
#[pyclass(frozen, name = "DifferentialEquationSystem", module = "symrs.hep")]
#[derive(Clone)]
pub(super) struct PyDifferentialEquationSystem {
    inner: DifferentialEquationSystem,
}

#[pymethods]
impl PyDifferentialEquationSystem {
    /// Builds the flow matrix for `basis` from an integral family.
    #[staticmethod]
    #[pyo3(signature = (family, basis, parameter, epsilon, r_max = 3, s_max = 1, *, cache = None))]
    #[allow(clippy::too_many_arguments)]
    fn from_family(
        py: Python<'_>,
        family: &PyIntegralFamily,
        basis: &Bound<'_, PyAny>,
        parameter: &Bound<'_, PyAny>,
        epsilon: &Bound<'_, PyAny>,
        r_max: u32,
        s_max: u32,
        cache: Option<&PyIbpReductionCache>,
    ) -> PyResult<Self> {
        let basis = integral_basis(&family.inner, basis)?;
        let parameter = PyExpr::coerce_symbol(parameter)?;
        let epsilon = PyExpr::coerce_symbol(epsilon)?;
        let bounds = SeedBounds::new(r_max, s_max);
        let inner = py
            .detach(|| match cache {
                Some(cache) => {
                    let options = CacheReductionOptions {
                        bounds,
                        ..CacheReductionOptions::default()
                    };
                    DifferentialEquationSystem::from_family_cached(
                        &family.inner,
                        &basis,
                        parameter,
                        epsilon,
                        &cache.inner,
                        &options,
                    )
                }
                None => DifferentialEquationSystem::from_family(
                    &family.inner,
                    &basis,
                    parameter,
                    epsilon,
                    bounds,
                ),
            })
            .map_err(symrs_error)?;
        Ok(Self { inner })
    }

    /// Cache hit/miss statistics when built with `cache`, or None otherwise.
    #[getter]
    fn cache_stats(&self, py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
        self.inner
            .cache_stats()
            .map(|stats| cache_stats_dict(py, stats))
            .transpose()
    }

    /// Wraps an already assembled square rational-function matrix.
    #[staticmethod]
    fn from_matrix(
        py: Python<'_>,
        parameter: &Bound<'_, PyAny>,
        epsilon: &Bound<'_, PyAny>,
        matrix: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let matrix = rational_matrix(matrix)?;
        let parameter = PyExpr::coerce_symbol(parameter)?;
        let epsilon = PyExpr::coerce_symbol(epsilon)?;
        let inner = py
            .detach(|| DifferentialEquationSystem::from_matrix(parameter, epsilon, matrix))
            .map_err(symrs_error)?;
        Ok(Self { inner })
    }

    /// The flow parameter symbol.
    #[getter]
    fn parameter(&self) -> String {
        self.inner.parameter().name().to_owned()
    }

    /// The regulator symbol.
    #[getter]
    fn epsilon(&self) -> String {
        self.inner.epsilon().name().to_owned()
    }

    /// Number of master integrals, equal to the matrix order.
    #[getter]
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    /// The real part of the square coefficient matrix, one row per basis integral.
    #[getter]
    fn matrix(&self) -> PyResult<Vec<Vec<PyExpr>>> {
        expression_matrix(self.inner.matrix())
    }

    /// The exact imaginary part of a complex pullback, or `None` for a real connection.
    #[getter]
    fn imaginary_matrix(&self) -> PyResult<Option<Vec<Vec<PyExpr>>>> {
        self.inner
            .imaginary_matrix()
            .map(expression_matrix)
            .transpose()
    }

    /// The integral basis in matrix order, or `None` for a raw matrix.
    #[getter]
    fn basis(&self) -> Option<Vec<Vec<i32>>> {
        self.inner
            .basis()
            .map(|basis| basis.iter().map(|id| id.powers().to_vec()).collect())
    }

    /// Poles of the connection matrix in the flow parameter.
    fn singular_poles(&self, py: Python<'_>) -> PyResult<Vec<PythonComplex>> {
        let poles = py
            .detach(|| self.inner.singular_poles())
            .map_err(symrs_error)?;
        Ok(poles.into_iter().map(python_complex).collect())
    }

    /// Attempts exact reduction to an epsilon-factorized dlog system.
    fn canonicalize(&self, py: Python<'_>) -> PyResult<PyCanonicalSystem> {
        let inner = py
            .detach(|| self.inner.canonicalize())
            .map_err(symrs_error)?;
        Ok(PyCanonicalSystem { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "DifferentialEquationSystem(parameter='{}', dimension={})",
            self.inner.parameter().name(),
            self.inner.dimension()
        )
    }
}

impl PyDifferentialEquationSystem {
    pub(super) fn compile_evaluator(
        &self,
        options: EvaluationOptions,
    ) -> Result<IntegralEvaluator, FlowError> {
        IntegralEvaluator::new(&self.inner, options)
    }

    pub(super) fn compile_mp_evaluator(
        &self,
        precision: BinaryPrecision,
        options: EvaluationOptions,
    ) -> Result<MpIntegralEvaluator, FlowError> {
        MpIntegralEvaluator::new(&self.inner, precision, options)
    }
}

impl From<DifferentialEquationSystem> for PyDifferentialEquationSystem {
    fn from(inner: DifferentialEquationSystem) -> Self {
        Self { inner }
    }
}

/// Certified canonical connection `dJ/dx = epsilon * sum_a R_a / (x - a) * J`.
#[pyclass(frozen, name = "CanonicalSystem", module = "symrs.hep")]
struct PyCanonicalSystem {
    inner: CanonicalSystem,
}

#[pymethods]
impl PyCanonicalSystem {
    /// The flow parameter symbol.
    #[getter]
    fn parameter(&self) -> String {
        self.inner.parameter().name().to_owned()
    }

    /// The regulator symbol.
    #[getter]
    fn epsilon(&self) -> String {
        self.inner.epsilon().name().to_owned()
    }

    /// The rational gauge T mapping canonical solutions J to original solutions I = T J.
    #[getter]
    fn gauge(&self, py: Python<'_>) -> PyResult<Vec<Vec<PyExpr>>> {
        py.detach(|| expression_matrix(self.inner.gauge()))
    }

    /// Finite-pole residues, ordered by pole, with Fraction keys and matrix entries.
    #[getter]
    fn residues(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let output = PyDict::new(py);
        for (pole, residue) in self.inner.residues() {
            output.set_item(rational_object(py, pole)?, fraction_matrix(py, residue)?)?;
        }
        Ok(output.unbind())
    }

    /// The residue matrix in the local coordinate 1/x, with Fraction entries.
    #[getter]
    fn infinity_residue(&self, py: Python<'_>) -> PyResult<Vec<Vec<Py<PyAny>>>> {
        let residue = py.detach(|| self.inner.infinity_residue());
        fraction_matrix(py, &residue)
    }

    /// The finite dlog letters x - a in residue order.
    fn dlog_letters(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        py.detach(|| {
            self.inner
                .dlog_letters()
                .map(|letter| letter.to_expr().map(PyExpr::from_expr).map_err(symrs_error))
                .collect()
        })
    }

    /// Expands through max_eps_order (inclusive), indexed by [epsilon_order][component].
    /// Coefficients and x0 must be exact; letters and endpoints are shifted by x0.
    fn expand_hyperlogs(
        &self,
        py: Python<'_>,
        x0: &Bound<'_, PyAny>,
        boundary_at_x0: &Bound<'_, PyAny>,
        max_eps_order: usize,
    ) -> PyResult<Vec<Vec<PyHyperlogExpr>>> {
        let x0 = PyExpr::coerce_rational(x0)?;
        let boundary = boundary_at_x0
            .try_iter()?
            .map(|row| {
                row?.try_iter()?
                    .map(|entry| PyExpr::coerce_rational(&entry?))
                    .collect()
            })
            .collect::<PyResult<Vec<Vec<_>>>>()?;
        let expansion = py
            .detach(|| self.inner.expand_hyperlogs(&x0, &boundary, max_eps_order))
            .map_err(symrs_error)?;
        Ok(expansion
            .into_iter()
            .map(|row| row.into_iter().map(PyHyperlogExpr::from_native).collect())
            .collect())
    }
}

fn expression_matrix(matrix: &[Vec<RationalFunction>]) -> PyResult<Vec<Vec<PyExpr>>> {
    matrix
        .iter()
        .map(|row| {
            row.iter()
                .map(|entry| entry.to_expr().map(PyExpr::from_expr).map_err(symrs_error))
                .collect()
        })
        .collect()
}

fn fraction_matrix(py: Python<'_>, matrix: &[Vec<BigRational>]) -> PyResult<Vec<Vec<Py<PyAny>>>> {
    matrix
        .iter()
        .map(|row| row.iter().map(|value| rational_object(py, value)).collect())
        .collect()
}
