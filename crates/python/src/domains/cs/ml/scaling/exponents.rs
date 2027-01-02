//! Exact width-exponent analysis and constrained abc synthesis.

use std::num::NonZeroUsize;

use pyo3::prelude::*;
use symrs::math::LinearProgramLimits;
use symrs_ml::scaling::exponents::{
    AbcAnalysis, AbcError, AbcExponent, AbcGoal, AbcParameters, AbcRegime, HiddenScales,
    LayerExponents, ReadoutScales, WeightMatrix, solve_abc as rust_solve_abc,
};

use crate::coerce::{fraction, items, rational};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyLayerExponents>()?;
    module.add_class::<PyWeightMatrix>()?;
    module.add_class::<PyAbcExponent>()?;
    module.add_class::<PyAbcParameters>()?;
    module.add_class::<PyAbcAnalysis>()?;
    module.add_class::<PyAbcRegime>()?;
    module.add_class::<PyHiddenScales>()?;
    module.add_class::<PyReadoutScales>()?;
    module.add_class::<PyAbcGoal>()?;
    module.add_function(wrap_pyfunction!(solve_abc, module)?)
}

/// The multiplier and initialization-standard-deviation width exponents.
#[pyclass(
    frozen,
    eq,
    from_py_object,
    name = "LayerExponents",
    module = "symrs.ml.scaling"
)]
#[derive(Clone, PartialEq)]
struct PyLayerExponents(LayerExponents);

#[pymethods]
impl PyLayerExponents {
    #[new]
    fn new(multiplier: &Bound<'_, PyAny>, initialization_std: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(LayerExponents {
            multiplier: rational(multiplier)?,
            initialization_std: rational(initialization_std)?,
        }))
    }

    #[getter]
    fn multiplier(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.multiplier)
    }

    #[getter]
    fn initialization_std(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.initialization_std)
    }
}

/// A weight matrix in the network, with hidden layers numbered from zero.
#[pyclass(
    frozen,
    eq,
    from_py_object,
    name = "WeightMatrix",
    module = "symrs.ml.scaling"
)]
#[derive(Clone, Copy, PartialEq)]
struct PyWeightMatrix(WeightMatrix);

#[pymethods]
impl PyWeightMatrix {
    #[staticmethod]
    fn hidden(index: usize) -> Self {
        Self(WeightMatrix::Hidden(index))
    }

    #[staticmethod]
    fn readout() -> Self {
        Self(WeightMatrix::Readout)
    }
}

/// An exponent to pin during synthesis or inspect in a parametrization.
#[pyclass(
    frozen,
    eq,
    from_py_object,
    name = "AbcExponent",
    module = "symrs.ml.scaling"
)]
#[derive(Clone, Copy, PartialEq)]
struct PyAbcExponent(AbcExponent);

#[pymethods]
impl PyAbcExponent {
    #[staticmethod]
    fn multiplier(matrix: PyWeightMatrix) -> Self {
        Self(AbcExponent::Multiplier(matrix.0))
    }

    #[staticmethod]
    fn initialization_std(matrix: PyWeightMatrix) -> Self {
        Self(AbcExponent::InitializationStd(matrix.0))
    }

    #[staticmethod]
    fn learning_rate() -> Self {
        Self(AbcExponent::LearningRate)
    }
}

#[pyclass(frozen, eq, name = "AbcParameters", module = "symrs.ml.scaling")]
#[derive(PartialEq)]
struct PyAbcParameters(AbcParameters);

#[pymethods]
impl PyAbcParameters {
    #[new]
    fn new(
        hidden: Vec<PyLayerExponents>,
        readout: PyLayerExponents,
        learning_rate: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let hidden = hidden.into_iter().map(|layer| layer.0).collect();
        let rate = rational(learning_rate)?;
        learning_rate
            .py()
            .detach(|| AbcParameters::new(hidden, readout.0, rate))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn hidden_depth(&self) -> usize {
        self.0.hidden_depth().get()
    }

    fn exponent(&self, py: Python<'_>, exponent: PyAbcExponent) -> PyResult<Option<Py<PyAny>>> {
        self.0
            .exponent(exponent.0)
            .map(|value| fraction(py, value))
            .transpose()
    }

    fn analyze(&self, py: Python<'_>) -> PyAbcAnalysis {
        PyAbcAnalysis(py.detach(|| self.0.analyze()))
    }
}

#[pyclass(eq, frozen, name = "AbcRegime", module = "symrs.ml.scaling")]
#[derive(PartialEq)]
enum PyAbcRegime {
    Unstable,
    FrozenOutput,
    FeatureLearning,
    Kernel,
}

impl From<AbcRegime> for PyAbcRegime {
    fn from(value: AbcRegime) -> Self {
        match value {
            AbcRegime::Unstable => Self::Unstable,
            AbcRegime::FrozenOutput => Self::FrozenOutput,
            AbcRegime::FeatureLearning => Self::FeatureLearning,
            AbcRegime::Kernel => Self::Kernel,
        }
    }
}

#[pyclass(frozen, name = "AbcAnalysis", module = "symrs.ml.scaling")]
struct PyAbcAnalysis(AbcAnalysis);

#[pymethods]
impl PyAbcAnalysis {
    #[getter]
    fn regime(&self) -> PyAbcRegime {
        self.0.regime().into()
    }

    fn is_maximal_update(&self) -> bool {
        self.0.is_maximal_update()
    }

    #[getter]
    fn hidden(&self) -> Vec<PyHiddenScales> {
        self.0
            .hidden()
            .iter()
            .cloned()
            .map(PyHiddenScales)
            .collect()
    }

    #[getter]
    fn readout(&self) -> PyReadoutScales {
        PyReadoutScales(self.0.readout().clone())
    }
}

#[pyclass(frozen, name = "HiddenScales", module = "symrs.ml.scaling")]
struct PyHiddenScales(HiddenScales);

#[pymethods]
impl PyHiddenScales {
    #[getter]
    fn initial_preactivation(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.initial_preactivation)
    }

    #[getter]
    fn direct_update(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.direct_update)
    }
}

#[pyclass(frozen, name = "ReadoutScales", module = "symrs.ml.scaling")]
struct PyReadoutScales(ReadoutScales);

#[pymethods]
impl PyReadoutScales {
    #[getter]
    fn initial_rms(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.initial_rms)
    }

    #[getter]
    fn direct_update(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.direct_update)
    }

    #[getter]
    fn feature_update(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.feature_update)
    }
}

#[pyclass(
    eq,
    from_py_object,
    frozen,
    name = "AbcGoal",
    module = "symrs.ml.scaling"
)]
#[derive(Clone, Copy, PartialEq)]
enum PyAbcGoal {
    Stable,
    FrozenOutput,
    FeatureLearning,
    Kernel,
    MaximalUpdate,
}

impl From<PyAbcGoal> for AbcGoal {
    fn from(value: PyAbcGoal) -> Self {
        match value {
            PyAbcGoal::Stable => Self::Stable,
            PyAbcGoal::FrozenOutput => Self::FrozenOutput,
            PyAbcGoal::FeatureLearning => Self::FeatureLearning,
            PyAbcGoal::Kernel => Self::Kernel,
            PyAbcGoal::MaximalUpdate => Self::MaximalUpdate,
        }
    }
}

/// Synthesizes one exact solution using the default bounded simplex solver.
/// `None` means infeasible; an exhausted solver bound raises an error.
#[pyfunction]
#[pyo3(signature = (hidden_depth, goal, pins=None))]
fn solve_abc(
    py: Python<'_>,
    hidden_depth: usize,
    goal: PyAbcGoal,
    pins: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<PyAbcParameters>> {
    let depth =
        NonZeroUsize::new(hidden_depth).ok_or_else(|| symrs_error(AbcError::NoHiddenLayers))?;
    let pins = if let Some(pins) = pins {
        items(pins)?
            .map(|pin| {
                let (exponent, value): (PyAbcExponent, Bound<'_, PyAny>) = pin?.extract()?;
                Ok((exponent.0, rational(&value)?))
            })
            .collect::<PyResult<Vec<_>>>()?
    } else {
        Vec::new()
    };
    py.detach(|| rust_solve_abc(depth, goal.into(), &pins, LinearProgramLimits::default()))
        .map(|solution| solution.map(PyAbcParameters))
        .map_err(symrs_error)
}
