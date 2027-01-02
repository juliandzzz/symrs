//! Exact Pfaffian connections and their pullback along parameter paths.

use num_complex::Complex64 as PythonComplex;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use symrs_hep::SeedBounds;
use symrs_hep::flow::{
    Complex64, MultiParameterDifferentialEquation, ParameterPath, PathSegment,
    ThresholdPrescription,
};
use symrs_hep::ibp::CacheReductionOptions;

use crate::core::PyExpr;
use crate::domains::physics::hep::ibp::{PyIbpReductionCache, PyIntegralFamily};
use crate::support::symrs_error;

use super::{
    FlowEvaluation, PyDifferentialEquationSystem, PyEvaluationOptions, cache_stats_dict,
    flow_complex, integral_basis, python_complex, rational_matrix, series_output, series_sequence,
    system::{expression_matrix, substitutions, symbol_names},
    threshold_prescription,
};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyMultiParameterDifferentialEquation>()?;
    module.add_class::<PyParameterPath>()
}

/// One exact differential-equation matrix per kinematic parameter.
#[pyclass(
    frozen,
    name = "MultiParameterDifferentialEquation",
    module = "symrs.hep"
)]
struct PyMultiParameterDifferentialEquation {
    inner: MultiParameterDifferentialEquation,
}

#[pymethods]
impl PyMultiParameterDifferentialEquation {
    /// Wraps square rational matrices in the same order as the parameters.
    #[staticmethod]
    fn from_matrices(
        py: Python<'_>,
        parameters: &Bound<'_, PyAny>,
        epsilon: &Bound<'_, PyAny>,
        matrices: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let parameters = PyExpr::coerce_symbols(parameters)?;
        let epsilon = PyExpr::coerce_symbol(epsilon)?;
        let matrices = matrices
            .try_iter()?
            .map(|matrix| rational_matrix(&matrix?))
            .collect::<PyResult<Vec<_>>>()?;
        let inner = py
            .detach(|| {
                MultiParameterDifferentialEquation::from_matrices(parameters, epsilon, matrices)
            })
            .map_err(symrs_error)?;
        Ok(Self { inner })
    }

    /// Derives the connection in an IBP master basis.
    #[staticmethod]
    #[pyo3(signature = (family, basis, parameters, epsilon, r_max = 3, s_max = 1, *, cache = None))]
    #[allow(clippy::too_many_arguments)]
    fn from_family(
        py: Python<'_>,
        family: &PyIntegralFamily,
        basis: &Bound<'_, PyAny>,
        parameters: &Bound<'_, PyAny>,
        epsilon: &Bound<'_, PyAny>,
        r_max: u32,
        s_max: u32,
        cache: Option<&PyIbpReductionCache>,
    ) -> PyResult<Self> {
        let basis = integral_basis(&family.inner, basis)?;
        let parameters = PyExpr::coerce_symbols(parameters)?;
        let epsilon = PyExpr::coerce_symbol(epsilon)?;
        let bounds = SeedBounds::new(r_max, s_max);
        let inner = py
            .detach(|| match cache {
                Some(cache) => {
                    let options = CacheReductionOptions {
                        bounds,
                        ..CacheReductionOptions::default()
                    };
                    MultiParameterDifferentialEquation::from_family_cached(
                        &family.inner,
                        &basis,
                        parameters,
                        epsilon,
                        &cache.inner,
                        &options,
                    )
                }
                None => MultiParameterDifferentialEquation::from_family(
                    &family.inner,
                    &basis,
                    parameters,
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

    #[getter]
    fn parameters(&self) -> Vec<String> {
        self.inner
            .parameters()
            .iter()
            .map(|symbol| symbol.name().to_owned())
            .collect()
    }

    #[getter]
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    /// The regulator symbol.
    #[getter]
    fn epsilon(&self) -> String {
        self.inner.epsilon().name().to_owned()
    }

    /// The integral basis in matrix order, or `None` for raw matrices.
    #[getter]
    fn basis(&self) -> Option<Vec<Vec<i32>>> {
        self.inner
            .basis()
            .map(|basis| basis.iter().map(|id| id.powers().to_vec()).collect())
    }

    /// Real coefficient matrices, one per parameter in `parameters` order.
    #[getter]
    fn matrices(&self) -> PyResult<Vec<Vec<Vec<PyExpr>>>> {
        self.inner
            .matrices()
            .iter()
            .map(|matrix| expression_matrix(matrix))
            .collect()
    }

    /// Exact imaginary coefficient matrices in `parameters` order, or `None` if purely real.
    #[getter]
    fn imaginary_matrices(&self) -> PyResult<Option<Vec<Vec<Vec<PyExpr>>>>> {
        self.inner
            .imaginary_matrices()
            .map(|matrices| {
                matrices
                    .iter()
                    .map(|matrix| expression_matrix(matrix))
                    .collect()
            })
            .transpose()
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

    /// Select a single direction and leave other coordinates as inert spectators.
    fn project(
        &self,
        py: Python<'_>,
        parameter: &Bound<'_, PyAny>,
    ) -> PyResult<PyDifferentialEquationSystem> {
        let parameter = PyExpr::coerce_symbol(parameter)?;
        py.detach(|| self.inner.project(&parameter))
            .map(PyDifferentialEquationSystem::from)
            .map_err(symrs_error)
    }

    /// Real coefficient matrix for a single flow parameter (symbol or name).
    fn matrix(&self, parameter: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<PyExpr>>> {
        let symbol = PyExpr::coerce_symbol(parameter)?;
        let matrix = self.inner.matrix(&symbol).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "unknown flow parameter '{}'",
                symbol.name()
            ))
        })?;
        expression_matrix(matrix)
    }

    /// Exact imaginary coefficient matrix for a single flow parameter, or `None` if purely real.
    fn imaginary_matrix(&self, parameter: &Bound<'_, PyAny>) -> PyResult<Option<Vec<Vec<PyExpr>>>> {
        let symbol = PyExpr::coerce_symbol(parameter)?;
        if self.inner.matrix(&symbol).is_none() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unknown flow parameter '{}'",
                symbol.name()
            )));
        }
        self.inner
            .imaginary_matrix(&symbol)
            .map(expression_matrix)
            .transpose()
    }

    /// Checks exact flatness, raising ValueError if the connection is not integrable.
    fn verify_integrability(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.inner.verify_integrability())
            .map_err(symrs_error)
    }

    /// Substitutes the straight segment from `start` to `end` with local t in [0, 1].
    fn pullback_segment(
        &self,
        py: Python<'_>,
        start: Vec<PythonComplex>,
        end: Vec<PythonComplex>,
    ) -> PyResult<PyDifferentialEquationSystem> {
        let inner = py
            .detach(|| {
                let segment = PathSegment::linear(
                    flow_point(start),
                    flow_point(end),
                    ThresholdPrescription::Straight,
                )?;
                self.inner.pullback_along_segment(&segment)
            })
            .map_err(symrs_error)?;
        Ok(PyDifferentialEquationSystem::from(inner))
    }

    /// Transports one Laurent series per master from the first point to the last.
    #[pyo3(signature = (boundary, path, options = None))]
    fn evaluate_path(
        &self,
        py: Python<'_>,
        boundary: &Bound<'_, PyAny>,
        path: &PyParameterPath,
        options: Option<&PyEvaluationOptions>,
    ) -> PyResult<FlowEvaluation> {
        let boundary = series_sequence(boundary)?;
        let options = options.map_or_else(Default::default, |options| options.inner);
        let (values, errors) = py
            .detach(|| self.inner.evaluate_path(&boundary, &path.inner, options))
            .map_err(symrs_error)?;
        Ok((series_output(values), errors))
    }
}

/// Piecewise-linear path with equally spaced segment boundaries in [0, 1].
#[pyclass(frozen, name = "ParameterPath", module = "symrs.hep")]
struct PyParameterPath {
    inner: ParameterPath,
}

#[pymethods]
impl PyParameterPath {
    /// If supplied, `prescriptions` gives "straight" or "upper" for each segment.
    /// Otherwise all segments use "straight".
    #[new]
    #[pyo3(signature = (points, prescriptions = None))]
    fn new(points: Vec<Vec<PythonComplex>>, prescriptions: Option<Vec<String>>) -> PyResult<Self> {
        let points: Vec<_> = points.into_iter().map(flow_point).collect();
        let prescriptions: Vec<_> = match prescriptions {
            Some(names) => names
                .iter()
                .map(|name| threshold_prescription(name))
                .collect::<PyResult<_>>()?,
            None => points
                .windows(2)
                .map(|_| ThresholdPrescription::Straight)
                .collect(),
        };
        let inner = ParameterPath::linear(&points, &prescriptions).map_err(symrs_error)?;
        Ok(Self { inner })
    }

    #[getter]
    fn boundaries(&self) -> Vec<f64> {
        self.inner.boundaries().to_vec()
    }

    /// Evaluates all kinematic coordinates at global path coordinate t in [0, 1].
    fn evaluate(&self, t: f64) -> PyResult<Vec<PythonComplex>> {
        let point = self.inner.evaluate(t).map_err(symrs_error)?;
        Ok(point.into_iter().map(python_complex).collect())
    }
}

fn flow_point(point: Vec<PythonComplex>) -> Vec<Complex64> {
    point.into_iter().map(flow_complex).collect()
}
