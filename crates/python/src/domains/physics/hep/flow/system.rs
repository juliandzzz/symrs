//! Exact univariate differential equations and their certified canonical form.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use num_complex::Complex64 as PythonComplex;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use symrs_algebra::high_precision::BinaryPrecision;
use symrs_algebra::{RationalFunction, Symbol};
use symrs_hep::SeedBounds;
use symrs_hep::flow::{
    CanonicalSystem, DifferentialEquationSystem, EvaluationOptions, FlowError, IntegralEvaluator,
    MpIntegralEvaluator,
};
use symrs_hep::ibp::CacheReductionOptions;

use crate::coerce::{fraction, strict_rationals};
use crate::core::PyExpr;
use crate::support::symrs_error;

use super::super::hyperlog::PyHyperlogExpr;
use super::super::ibp::{PyIbpReductionCache, PyIntegralFamily};

use super::{cache_stats_dict, integral_basis, python_complex, rational_function, rational_matrix};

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

    /// Inert coefficient symbols, ordered by name.
    #[getter]
    fn spectator_symbols(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        py.detach(|| {
            self.inner
                .spectator_symbols()
                .map(symbol_names)
                .map_err(symrs_error)
        })
    }

    /// Simultaneously replace inert symbols by rational functions independent of the flow.
    fn substitute(&self, py: Python<'_>, replacements: &Bound<'_, PyDict>) -> PyResult<Self> {
        let replacements = substitutions(replacements)?;
        let inner = py
            .detach(|| self.inner.substitute(&replacements))
            .map_err(symrs_error)?;
        Ok(Self { inner })
    }

    /// For I = T J, return the connection T^-1 (M T - dT/dx) of J.
    fn gauge_transform(&self, py: Python<'_>, gauge: &Bound<'_, PyAny>) -> PyResult<Self> {
        let gauge = rational_matrix(gauge)?;
        let inner = py
            .detach(|| self.inner.gauge_transform(gauge))
            .map_err(symrs_error)?;
        Ok(Self { inner })
    }

    /// Whether dividing the connection by epsilon removes its regulator dependence.
    fn is_epsilon_form(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.inner.is_epsilon_form())
            .map_err(symrs_error)
    }

    /// Exact finite poles in the flow variable, including moving poles.
    fn singular_points(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        py.detach(|| {
            self.inner
                .singular_points()
                .map_err(symrs_error)?
                .into_iter()
                .map(|point| point.to_expr().map(PyExpr::from_expr).map_err(symrs_error))
                .collect()
        })
    }

    /// Return the Laurent residue at a finite point of a real connection.
    fn residue_matrix(
        &self,
        py: Python<'_>,
        point: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<Vec<PyExpr>>> {
        let point = rational_function(point)?;
        py.detach(|| expression_matrix(&self.inner.residue_matrix(&point).map_err(symrs_error)?))
    }

    /// Poles of the connection matrix in the flow parameter.
    fn singular_poles(&self, py: Python<'_>) -> PyResult<Vec<PythonComplex>> {
        let poles = py
            .detach(|| self.inner.singular_poles())
            .map_err(symrs_error)?;
        Ok(poles.into_iter().map(python_complex).collect())
    }

    /// Reduce to epsilon form, trying one quadratic cover for half-integer offsets.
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
    /// The canonical coordinate, fresh if a quadratic cover was needed.
    #[getter]
    fn parameter(&self) -> String {
        self.inner.parameter().name().to_owned()
    }

    /// Original variable in the canonical coordinate, or None without a pullback.
    #[getter]
    fn variable_map(&self, py: Python<'_>) -> PyResult<Option<PyExpr>> {
        py.detach(|| {
            self.inner
                .variable_map()
                .map(|map| map.to_expr().map(PyExpr::from_expr))
                .transpose()
                .map_err(symrs_error)
        })
    }

    /// Original spectators expressed in the new rational coordinates, if needed.
    #[getter]
    fn spectator_map(&self, py: Python<'_>) -> PyResult<BTreeMap<String, PyExpr>> {
        py.detach(|| {
            self.inner
                .spectator_map()
                .iter()
                .map(|(symbol, value)| {
                    let expr = value.to_expr().map_err(symrs_error)?;
                    Ok((symbol.name().to_owned(), PyExpr::from_expr(expr)))
                })
                .collect()
        })
    }

    /// The regulator symbol.
    #[getter]
    fn epsilon(&self) -> String {
        self.inner.epsilon().name().to_owned()
    }

    /// Inert coefficient symbols, ordered by name.
    #[getter]
    fn spectator_symbols(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        py.detach(|| {
            self.inner
                .spectator_symbols()
                .map(symbol_names)
                .map_err(symrs_error)
        })
    }

    /// The rational gauge T mapping canonical solutions J to original solutions I = T J.
    #[getter]
    fn gauge(&self, py: Python<'_>) -> PyResult<Vec<Vec<PyExpr>>> {
        py.detach(|| expression_matrix(self.inner.gauge()))
    }

    /// Finite-pole residues. Constants are Fractions; spectator-dependent values are Expr.
    #[getter]
    fn residues(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let output = PyDict::new(py);
        for (pole, residue) in self.inner.residues() {
            output.set_item(
                coefficient_object(py, pole)?,
                coefficient_matrix(py, residue)?,
            )?;
        }
        Ok(output.unbind())
    }

    /// The residue matrix in the local coordinate 1/x.
    #[getter]
    fn infinity_residue(&self, py: Python<'_>) -> PyResult<Vec<Vec<Py<PyAny>>>> {
        let residue = py
            .detach(|| self.inner.infinity_residue())
            .map_err(symrs_error)?;
        coefficient_matrix(py, &residue)
    }

    /// The finite dlog letters x - a in residue order.
    fn dlog_letters(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        py.detach(|| {
            self.inner
                .dlog_letters()
                .map_err(symrs_error)?
                .into_iter()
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
            .map(|row| strict_rationals(&row?))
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

pub(super) fn expression_matrix(matrix: &[Vec<RationalFunction>]) -> PyResult<Vec<Vec<PyExpr>>> {
    matrix
        .iter()
        .map(|row| {
            row.iter()
                .map(|entry| entry.to_expr().map(PyExpr::from_expr).map_err(symrs_error))
                .collect()
        })
        .collect()
}

pub(super) fn symbol_names(symbols: BTreeSet<Symbol>) -> Vec<String> {
    let mut names: Vec<_> = symbols
        .iter()
        .map(|symbol| symbol.name().to_owned())
        .collect();
    names.sort();
    names
}

pub(super) fn substitutions(
    replacements: &Bound<'_, PyDict>,
) -> PyResult<HashMap<Symbol, RationalFunction>> {
    let mut values = HashMap::with_capacity(replacements.len());
    for (key, value) in replacements.iter() {
        let symbol = PyExpr::coerce_symbol(&key)?;
        if values.insert(symbol, rational_function(&value)?).is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "duplicate substitution for the same symbol",
            ));
        }
    }
    Ok(values)
}

fn coefficient_object(py: Python<'_>, value: &RationalFunction) -> PyResult<Py<PyAny>> {
    if let Some(constant) = value.as_rational() {
        return fraction(py, &constant);
    }
    let expression = PyExpr::from_expr(value.to_expr().map_err(symrs_error)?);
    Ok(Py::new(py, expression)?.into_any())
}

fn coefficient_matrix(
    py: Python<'_>,
    matrix: &[Vec<RationalFunction>],
) -> PyResult<Vec<Vec<Py<PyAny>>>> {
    matrix
        .iter()
        .map(|row| {
            row.iter()
                .map(|value| coefficient_object(py, value))
                .collect()
        })
        .collect()
}
