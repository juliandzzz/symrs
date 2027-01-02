//! Differential-equation flow of dimensionally regulated master integrals.
//!
//! Wraps exact connections, boundary seeds, deterministic caches, and
//! DiffExp-style transport. Binary64 inputs use Python complex numbers;
//! certified matrix frames can start at exact rational poles.

mod mp;
mod multiparam;
mod system;

use std::path::PathBuf;

use num_complex::Complex64 as PythonComplex;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyModule};
use symrs_algebra::RationalFunction;
use symrs_hep::flow::amflow::{
    AuxiliaryMassFlow, equal_mass_bubble_seed as native_equal_mass_bubble_seed,
    factorized_vacuum_seed as native_factorized_vacuum_seed, tadpole_seed as native_tadpole_seed,
};
use symrs_hep::flow::{
    BoundaryCache, BoundarySeed, Complex64 as FlowComplex, EvaluationOptions, IntegralEvaluator,
    LaurentSeries, LogBranch, LogFrobeniusSeed, ThresholdPrescription,
};
use symrs_hep::ibp::CacheStats;
use symrs_hep::{IntegralFamily, IntegralId, SeedBounds};

use crate::algebra::matrix::PyMatrix;
use crate::core::PyExpr;
use crate::core::latex::inline_math;
use crate::support::{PyErrorMapping, symrs_error};

use self::system::PyDifferentialEquationSystem;
use super::ibp::{PyIntegralFamily, integral_id, rational_function, rational_vector};

/// Registers the differential-equation flow bindings on the `hep` submodule.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyLaurentSeries>()?;
    m.add_class::<PyEvaluationOptions>()?;
    m.add_class::<PyBoundarySeed>()?;
    m.add_class::<PyLogFrobeniusSeed>()?;
    m.add_class::<PyBoundaryCache>()?;
    system::register(m)?;
    m.add_class::<PyIntegralEvaluator>()?;
    m.add_class::<PyAuxiliaryMassFlow>()?;
    m.add_function(wrap_pyfunction!(equal_mass_bubble_seed, m)?)?;
    m.add_function(wrap_pyfunction!(tadpole_seed, m)?)?;
    m.add_function(wrap_pyfunction!(factorized_vacuum_seed, m)?)?;
    mp::register(m)?;
    multiparam::register(m)
}

/// A finite Laurent expansion in the regulator with complex coefficients.
#[pyclass(frozen, name = "LaurentSeries", module = "symrs.hep")]
#[derive(Clone)]
struct PyLaurentSeries {
    inner: LaurentSeries,
}

#[pymethods]
impl PyLaurentSeries {
    #[new]
    fn new(min_power: i32, coefficients: Vec<PythonComplex>) -> PyResult<Self> {
        let coefficients = coefficients.into_iter().map(flow_complex).collect();
        Ok(Self {
            inner: LaurentSeries::new(min_power, coefficients).map_err(symrs_error)?,
        })
    }

    /// Lowest power of epsilon stored in the expansion.
    #[getter]
    fn min_power(&self) -> i32 {
        self.inner.min_power()
    }

    /// Highest power of epsilon stored in the expansion.
    #[getter]
    fn max_power(&self) -> i32 {
        self.inner.max_power()
    }

    /// Contiguous coefficients from `min_power` to `max_power`.
    #[getter]
    fn coefficients(&self) -> Vec<PythonComplex> {
        self.inner
            .coefficients()
            .iter()
            .copied()
            .map(python_complex)
            .collect()
    }

    /// Coefficient of one regulator power, zero outside the stored window.
    fn coefficient(&self, power: i32) -> PythonComplex {
        python_complex(self.inner.coefficient(power))
    }

    fn __repr__(&self) -> String {
        format!(
            "LaurentSeries(min_power={}, max_power={})",
            self.inner.min_power(),
            self.inner.max_power()
        )
    }

    fn _repr_latex_(&self) -> String {
        let mut body = String::new();
        let powers = self.inner.min_power()..=self.inner.max_power();
        for (power, coefficient) in powers.zip(self.inner.coefficients()) {
            if coefficient.re == 0.0 && coefficient.im == 0.0 {
                continue;
            }
            let (negative, scalar) = laurent_coefficient_latex(coefficient, power != 0);
            body.push_str(match (body.is_empty(), negative) {
                (true, true) => "-",
                (true, false) => "",
                (false, true) => " - ",
                (false, false) => " + ",
            });
            body.push_str(&scalar);
            match power {
                0 => {}
                1 => body.push_str(r"\varepsilon"),
                power => body.push_str(&format!(r"\varepsilon^{{{power}}}")),
            }
        }
        inline_math(if body.is_empty() { "0" } else { &body })
    }
}

fn laurent_coefficient_latex(coefficient: &FlowComplex, with_regulator: bool) -> (bool, String) {
    let FlowComplex { re, im } = *coefficient;
    if im == 0.0 {
        let magnitude = re.abs();
        let scalar = if with_regulator && magnitude == 1.0 {
            String::new()
        } else {
            float_latex(magnitude)
        };
        return (re < 0.0, scalar);
    }

    let magnitude = im.abs();
    let imaginary = if magnitude == 1.0 {
        String::from(r"\mathrm{i}")
    } else {
        format!(r"{}\,\mathrm{{i}}", float_latex(magnitude))
    };
    if re == 0.0 {
        return (im < 0.0, imaginary);
    }

    let op = if im < 0.0 { "-" } else { "+" };
    let sum = format!("{} {op} {imaginary}", float_latex(re));
    (false, format!(r"\left({sum}\right)"))
}

fn float_latex(number: f64) -> String {
    if (1e-4..1e8).contains(&number.abs()) {
        return number.to_string();
    }
    let scientific = format!("{number:e}");
    let (mantissa, exponent) = scientific
        .split_once('e')
        .expect("finite LowerExp has an exponent");
    format!(r"{mantissa} \times 10^{{{exponent}}}")
}

/// Numerical continuation settings shared by binary64 and multiprecision flow.
#[pyclass(frozen, name = "EvaluationOptions", module = "symrs.hep")]
#[derive(Clone, Copy)]
struct PyEvaluationOptions {
    inner: EvaluationOptions,
}

#[pymethods]
impl PyEvaluationOptions {
    #[new]
    #[pyo3(signature = (series_order = 48, epsilon_order = 1, step_safety = 0.4, threads = 0, thresholds = "straight"))]
    fn new(
        series_order: usize,
        epsilon_order: i32,
        step_safety: f64,
        threads: usize,
        thresholds: &str,
    ) -> PyResult<Self> {
        if series_order < 4 || !(step_safety > 0.0 && step_safety < 1.0) {
            return Err(PyValueError::new_err(
                "expected series_order >= 4 and 0 < step_safety < 1",
            ));
        }
        Ok(Self {
            inner: EvaluationOptions {
                series_order,
                epsilon_order,
                step_safety,
                threads,
                thresholds: threshold_prescription(thresholds)?,
            },
        })
    }

    #[getter]
    fn series_order(&self) -> usize {
        self.inner.series_order
    }

    #[getter]
    fn epsilon_order(&self) -> i32 {
        self.inner.epsilon_order
    }

    #[getter]
    fn step_safety(&self) -> f64 {
        self.inner.step_safety
    }

    /// Zero uses the global Rayon pool; one evaluates in serial.
    #[getter]
    fn threads(&self) -> usize {
        self.inner.threads
    }

    #[getter]
    fn thresholds(&self) -> &'static str {
        threshold_name(self.inner.thresholds)
    }

    fn __repr__(&self) -> String {
        format!(
            "EvaluationOptions(series_order={}, epsilon_order={}, step_safety={}, threads={}, thresholds='{}')",
            self.inner.series_order,
            self.inner.epsilon_order,
            self.inner.step_safety,
            self.inner.threads,
            threshold_name(self.inner.thresholds)
        )
    }
}

/// Boundary values for a basis of master integrals at one complex coordinate.
#[pyclass(frozen, name = "BoundarySeed", module = "symrs.hep")]
#[derive(Clone)]
struct PyBoundarySeed {
    inner: BoundarySeed,
}

#[pymethods]
impl PyBoundarySeed {
    #[new]
    fn new(coordinate: PythonComplex, values: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: BoundarySeed::new(flow_complex(coordinate), series_sequence(values)?),
        })
    }

    /// Returns a copy carrying an absolute error estimate.
    fn with_abs_error(&self, abs_error: f64) -> Self {
        Self {
            inner: self.inner.clone().with_abs_error(abs_error),
        }
    }

    #[getter]
    fn coordinate(&self) -> PythonComplex {
        python_complex(self.inner.coordinate())
    }

    /// One Laurent series per master integral, in basis order.
    #[getter]
    fn values(&self) -> Vec<PyLaurentSeries> {
        series_output(self.inner.values().to_vec())
    }

    #[getter]
    fn abs_error(&self) -> Option<f64> {
        self.inner.abs_error()
    }

    fn __repr__(&self) -> String {
        format!(
            "BoundarySeed(coordinate=({}, {}), values={})",
            self.inner.coordinate().re,
            self.inner.coordinate().im,
            self.inner.values().len()
        )
    }
}

/// Leading log-free coefficient and branch of a regular-singular mode.
#[pyclass(frozen, name = "LogFrobeniusSeed", module = "symrs.hep")]
struct PyLogFrobeniusSeed {
    inner: LogFrobeniusSeed,
}

#[pymethods]
impl PyLogFrobeniusSeed {
    /// `boundary` specifies series coefficients, not point values at the pole.
    /// The initial logarithm uses the principal branch plus `2*pi*i*winding`.
    #[new]
    #[pyo3(signature = (boundary, exponent, winding = 0))]
    fn new(boundary: &PyBoundarySeed, exponent: &PyLaurentSeries, winding: i32) -> PyResult<Self> {
        if exponent.inner.min_power() != 0 {
            return Err(PyValueError::new_err(
                "Frobenius exponent must start at epsilon^0",
            ));
        }
        Ok(Self {
            inner: LogFrobeniusSeed::new(
                boundary.inner.clone(),
                exponent.inner.clone(),
                LogBranch::new(winding),
            ),
        })
    }

    #[getter]
    fn boundary(&self) -> PyBoundarySeed {
        PyBoundarySeed {
            inner: self.inner.boundary().clone(),
        }
    }

    #[getter]
    fn exponent(&self) -> PyLaurentSeries {
        PyLaurentSeries {
            inner: self.inner.exponent().clone(),
        }
    }

    #[getter]
    fn winding(&self) -> i32 {
        self.inner.branch().winding()
    }
}

/// Deterministic map from master key to transported boundary seed.
#[pyclass(name = "BoundaryCache", module = "symrs.hep")]
struct PyBoundaryCache {
    inner: BoundaryCache,
}

#[pymethods]
impl PyBoundaryCache {
    #[new]
    fn new() -> Self {
        Self {
            inner: BoundaryCache::new(),
        }
    }

    /// Inserts a seed, returning the seed it replaced.
    fn insert(&mut self, key: String, seed: &PyBoundarySeed) -> Option<PyBoundarySeed> {
        self.inner
            .insert(key, seed.inner.clone())
            .map(|inner| PyBoundarySeed { inner })
    }

    /// Returns the stored seed for `key`, or `None`.
    fn get(&self, key: &str) -> Option<PyBoundarySeed> {
        self.inner
            .get(key)
            .cloned()
            .map(|inner| PyBoundarySeed { inner })
    }

    /// Inserts a multiprecision seed, returning the seed it replaced.
    fn insert_mp(
        &mut self,
        key: String,
        seed: &mp::PyMpBoundarySeed,
    ) -> Option<mp::PyMpBoundarySeed> {
        self.inner
            .insert_mp(key, seed.inner.clone())
            .map(|inner| mp::PyMpBoundarySeed { inner })
    }

    /// Returns the multiprecision seed for `key`, or `None`.
    fn get_mp(&self, key: &str) -> Option<mp::PyMpBoundarySeed> {
        self.inner
            .get_mp(key)
            .cloned()
            .map(|inner| mp::PyMpBoundarySeed { inner })
    }

    /// Writes the cache in key order. Caches with multiprecision data use version 2.
    fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        py.detach(|| self.inner.save(path))
            .map_err(PyErrorMapping::into_py_err)
    }

    /// Reads a version 1 or 2 cache, rejecting corrupt or incompatible streams.
    #[staticmethod]
    fn load(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let inner = py
            .detach(|| BoundaryCache::load(path))
            .map_err(PyErrorMapping::into_py_err)?;
        Ok(Self { inner })
    }

    /// Returns the same deterministic versioned stream as `save`.
    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = py
            .detach(|| self.inner.to_bytes())
            .map_err(PyErrorMapping::into_py_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Decodes a version 1 or 2 stream from bytes.
    #[staticmethod]
    fn from_bytes(py: Python<'_>, data: &Bound<'_, PyBytes>) -> PyResult<Self> {
        let bytes = data.as_bytes();
        let inner = py
            .detach(|| BoundaryCache::from_bytes(bytes))
            .map_err(PyErrorMapping::into_py_err)?;
        Ok(Self { inner })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __bool__(&self) -> bool {
        !self.inner.is_empty()
    }

    fn __contains__(&self, key: &str) -> bool {
        self.inner.get(key).is_some() || self.inner.get_mp(key).is_some()
    }

    fn __repr__(&self) -> String {
        format!("BoundaryCache(entries={})", self.inner.len())
    }
}

/// Compiled connection for repeated transport from a boundary point.
#[pyclass(frozen, name = "IntegralEvaluator", module = "symrs.hep")]
struct PyIntegralEvaluator {
    inner: IntegralEvaluator,
}

#[pymethods]
impl PyIntegralEvaluator {
    #[new]
    #[pyo3(signature = (system, options = None))]
    fn new(
        system: &PyDifferentialEquationSystem,
        options: Option<&PyEvaluationOptions>,
    ) -> PyResult<Self> {
        let options = options.map_or_else(EvaluationOptions::default, |options| options.inner);
        Ok(Self {
            inner: system.compile_evaluator(options).map_err(symrs_error)?,
        })
    }

    /// Transports a regular boundary value to `destination`.
    fn evaluate(
        &self,
        py: Python<'_>,
        boundary: &PyBoundarySeed,
        destination: PythonComplex,
    ) -> PyResult<FlowEvaluation> {
        let destination = flow_complex(destination);
        let (values, errors) = py
            .detach(|| self.inner.evaluate(&boundary.inner, destination))
            .map_err(symrs_error)?;
        Ok((series_output(values), errors))
    }

    /// Continues a nonresonant Frobenius mode from a regular-singular point.
    fn evaluate_frobenius(
        &self,
        py: Python<'_>,
        boundary: &PyBoundarySeed,
        exponent: &PyLaurentSeries,
        destination: PythonComplex,
    ) -> PyResult<FlowEvaluation> {
        let destination = flow_complex(destination);
        let (values, errors) = py
            .detach(|| {
                self.inner
                    .evaluate_frobenius(&boundary.inner, &exponent.inner, destination)
            })
            .map_err(symrs_error)?;
        Ok((series_output(values), errors))
    }

    /// Continues a resonant Frobenius mode on the seed's logarithmic branch.
    fn evaluate_log_frobenius(
        &self,
        py: Python<'_>,
        seed: &PyLogFrobeniusSeed,
        destination: PythonComplex,
    ) -> PyResult<FlowEvaluation> {
        let destination = flow_complex(destination);
        let (values, errors) = py
            .detach(|| self.inner.evaluate_log_frobenius(&seed.inner, destination))
            .map_err(symrs_error)?;
        Ok((series_output(values), errors))
    }

    /// Evaluates independent destinations in input order using native Rayon.
    fn evaluate_many(
        &self,
        py: Python<'_>,
        boundary: &PyBoundarySeed,
        destinations: Vec<PythonComplex>,
    ) -> PyResult<Vec<FlowEvaluation>> {
        let destinations = destinations
            .into_iter()
            .map(flow_complex)
            .collect::<Vec<_>>();
        let results = crate::support::cancel::run_detach(py, || {
            self.inner
                .evaluate_many(&boundary.inner, &destinations)
                .map_err(symrs_error)
        })?;
        Ok(results
            .into_iter()
            .map(|(values, errors)| (series_output(values), errors))
            .collect())
    }
}

/// Auxiliary-mass differential equation with every shifted mass `m^2 + z`.
#[pyclass(frozen, name = "AuxiliaryMassFlow", module = "symrs.hep")]
struct PyAuxiliaryMassFlow {
    inner: AuxiliaryMassFlow,
}

#[pymethods]
impl PyAuxiliaryMassFlow {
    /// Derives the auxiliary DE of an already shifted family.
    #[staticmethod]
    #[pyo3(signature = (family, basis, z, epsilon, r_max = 3, s_max = 1))]
    fn from_shifted_family(
        py: Python<'_>,
        family: &PyIntegralFamily,
        basis: &Bound<'_, PyAny>,
        z: &Bound<'_, PyAny>,
        epsilon: &Bound<'_, PyAny>,
        r_max: u32,
        s_max: u32,
    ) -> PyResult<Self> {
        let basis = integral_basis(&family.inner, basis)?;
        let z = PyExpr::coerce_symbol(z)?;
        let epsilon = PyExpr::coerce_symbol(epsilon)?;
        let inner = py
            .detach(|| {
                AuxiliaryMassFlow::from_shifted_family(
                    &family.inner,
                    &basis,
                    z,
                    epsilon,
                    SeedBounds::new(r_max, s_max),
                )
            })
            .map_err(symrs_error)?;
        Ok(Self { inner })
    }

    /// Injects an auxiliary mass in both lines and derives the `[tadpole, bubble]` DE.
    #[staticmethod]
    #[pyo3(signature = (rho, mass_squared, z, epsilon, r_max = 3, s_max = 1))]
    fn equal_mass_bubble(
        py: Python<'_>,
        rho: &Bound<'_, PyAny>,
        mass_squared: &Bound<'_, PyAny>,
        z: &Bound<'_, PyAny>,
        epsilon: &Bound<'_, PyAny>,
        r_max: u32,
        s_max: u32,
    ) -> PyResult<Self> {
        let rho = rational_function(rho)?;
        let mass_squared = rational_function(mass_squared)?;
        let z = PyExpr::coerce_symbol(z)?;
        let epsilon = PyExpr::coerce_symbol(epsilon)?;
        let inner = py
            .detach(|| {
                AuxiliaryMassFlow::equal_mass_bubble(
                    rho,
                    mass_squared,
                    z,
                    epsilon,
                    SeedBounds::new(r_max, s_max),
                )
            })
            .map_err(symrs_error)?;
        Ok(Self { inner })
    }

    #[getter]
    fn system(&self) -> PyDifferentialEquationSystem {
        PyDifferentialEquationSystem::from(self.inner.system().clone())
    }

    /// Transports an analytic auxiliary seed to `z = 0` and retags it with `rho`.
    #[pyo3(signature = (auxiliary_seed, rho, options = None))]
    fn physical_boundary(
        &self,
        py: Python<'_>,
        auxiliary_seed: &PyBoundarySeed,
        rho: PythonComplex,
        options: Option<&PyEvaluationOptions>,
    ) -> PyResult<(PyBoundarySeed, Vec<f64>)> {
        let rho = flow_complex(rho);
        let options = options.map_or_else(EvaluationOptions::default, |options| options.inner);
        let (seed, errors) = py
            .detach(|| {
                self.inner
                    .physical_boundary(&auxiliary_seed.inner, rho, options)
            })
            .map_err(symrs_error)?;
        Ok((PyBoundarySeed { inner: seed }, errors))
    }
}

/// Large-mass `[tadpole, bubble]` seed for the equal-mass auxiliary flow.
#[pyfunction]
fn equal_mass_bubble_seed(
    rho: PythonComplex,
    mass_squared: f64,
    z: PythonComplex,
    epsilon_order: i32,
) -> PyResult<PyBoundarySeed> {
    let seed = native_equal_mass_bubble_seed(
        flow_complex(rho),
        mass_squared,
        flow_complex(z),
        epsilon_order,
    )
    .map_err(symrs_error)?;
    Ok(PyBoundarySeed { inner: seed })
}

/// One-loop vacuum with propagator power `a >= 1`.
#[pyfunction]
fn tadpole_seed(
    mass_squared: PythonComplex,
    power: u32,
    epsilon_order: i32,
) -> PyResult<PyLaurentSeries> {
    let series = native_tadpole_seed(flow_complex(mass_squared), power, epsilon_order)
        .map_err(symrs_error)?;
    Ok(PyLaurentSeries { inner: series })
}

/// Exact product expansion of a factorized equal-mass two-loop vacuum.
#[pyfunction]
fn factorized_vacuum_seed(
    mass_squared: PythonComplex,
    powers: Vec<u32>,
    epsilon_order: i32,
) -> PyResult<PyLaurentSeries> {
    let powers: [u32; 2] = powers
        .try_into()
        .map_err(|_| PyValueError::new_err("powers must contain exactly two entries"))?;
    let series = native_factorized_vacuum_seed(flow_complex(mass_squared), powers, epsilon_order)
        .map_err(symrs_error)?;
    Ok(PyLaurentSeries { inner: series })
}

/// Values and error estimates returned by transport, in basis order.
type FlowEvaluation = (Vec<PyLaurentSeries>, Vec<f64>);

fn series_output(values: Vec<LaurentSeries>) -> Vec<PyLaurentSeries> {
    values
        .into_iter()
        .map(|inner| PyLaurentSeries { inner })
        .collect()
}

fn series_sequence(value: &Bound<'_, PyAny>) -> PyResult<Vec<LaurentSeries>> {
    let mut values = Vec::new();
    for item in value.try_iter()? {
        let item = item?;
        let series = item
            .cast::<PyLaurentSeries>()
            .map_err(|_| PyValueError::new_err("values must contain LaurentSeries objects"))?;
        values.push(series.borrow().inner.clone());
    }
    Ok(values)
}

fn rational_matrix(value: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<RationalFunction>>> {
    if let Ok(native) = value.cast::<PyMatrix>() {
        let matrix = native.get().symbolic();
        return value.py().detach(|| {
            let (height, width) = matrix.shape();
            if height != width {
                return Err(PyValueError::new_err(
                    "flow matrix must be square with equal row lengths",
                ));
            }
            let mut rows = Vec::with_capacity(height);
            for _ in 0..height {
                symrs::check_cancelled().map_err(symrs_error)?;
                let mut row = Vec::new();
                row.try_reserve_exact(width)
                    .map_err(|error| pyo3::exceptions::PyMemoryError::new_err(error.to_string()))?;
                row.resize(width, RationalFunction::zero());
                rows.push(row);
            }
            for (i, j, entry) in matrix.iter_stored() {
                symrs::check_cancelled().map_err(symrs_error)?;
                rows[i][j] = RationalFunction::from_expr_algebraic(entry).map_err(symrs_error)?;
            }
            Ok(rows)
        });
    }
    value
        .try_iter()?
        .map(|row| rational_vector(&row?))
        .collect()
}

fn integral_basis(family: &IntegralFamily, value: &Bound<'_, PyAny>) -> PyResult<Vec<IntegralId>> {
    let mut basis = Vec::new();
    for integral in value.try_iter()? {
        let powers = integral_id(&integral?)?;
        basis.push(family.integral(&powers).map_err(symrs_error)?);
    }
    Ok(basis)
}

fn flow_complex(value: PythonComplex) -> FlowComplex {
    FlowComplex::new(value.re, value.im)
}

fn python_complex(value: FlowComplex) -> PythonComplex {
    PythonComplex::new(value.re, value.im)
}

fn threshold_prescription(name: &str) -> PyResult<ThresholdPrescription> {
    match name.trim().to_ascii_lowercase().as_str() {
        "straight" => Ok(ThresholdPrescription::Straight),
        "upper" => Ok(ThresholdPrescription::Upper),
        _ => Err(PyValueError::new_err(
            "thresholds must be 'straight' or 'upper'",
        )),
    }
}

fn threshold_name(prescription: ThresholdPrescription) -> &'static str {
    match prescription {
        ThresholdPrescription::Straight => "straight",
        ThresholdPrescription::Upper => "upper",
    }
}

fn cache_stats_dict(py: Python<'_>, stats: CacheStats) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("hits", stats.hits)?;
    dict.set_item("recurrence_hits", stats.recurrence_hits)?;
    dict.set_item("misses", stats.misses)?;
    dict.set_item("laporta_targets", stats.laporta_targets)?;
    Ok(dict.unbind())
}
