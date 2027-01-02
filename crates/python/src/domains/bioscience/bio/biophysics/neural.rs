//! Exact planar neural models, fast layers, and Hopf coefficients.

use pyo3::prelude::*;
use symrs_bio::biophysics::neural::{
    self, Conductance, FastCriticalManifold, FastState, Membrane, MorrisLecar, PlanarSystem,
    ReducedHodgkinHuxley, WilsonCowanPopulation,
};

use crate::coerce::{Scalar, Variable};
use crate::core::PyExpr;
use crate::domains::engineering::control::HopfResult;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyPlanarSystem>()?;
    module.add_class::<PyFastState>()?;
    module.add_class::<PyFastCriticalManifold>()?;
    module.add_class::<PyConductance>()?;
    module.add_class::<PyMembrane>()?;
    module.add_class::<PyMorrisLecar>()?;
    module.add_class::<PyWilsonCowanPopulation>()?;
    module.add_class::<PyReducedHodgkinHuxley>()?;
    module.add_function(wrap_pyfunction!(fitzhugh_nagumo, module)?)?;
    module.add_function(wrap_pyfunction!(wilson_cowan, module)?)
}

/// An exact two-dimensional vector field and its ordered state variables.
#[pyclass(frozen, name = "PlanarSystem", module = "symrs.bio.biophysics")]
struct PyPlanarSystem(PlanarSystem);

#[pymethods]
impl PyPlanarSystem {
    #[new]
    fn new(states: [Variable; 2], field: [Scalar; 2]) -> PyResult<Self> {
        PlanarSystem::new(states.map(|state| state.0), field.map(|value| value.0))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn states(&self) -> (String, String) {
        let [first, second] = self.0.states();
        (first.name().to_owned(), second.name().to_owned())
    }

    #[getter]
    fn nullcline_residuals(&self) -> (PyExpr, PyExpr) {
        let [first, second] = self.0.nullcline_residuals();
        (
            PyExpr::from_expr(first.clone()),
            PyExpr::from_expr(second.clone()),
        )
    }

    /// Freeze the other coordinate in the scalar fast layer.
    fn fast_critical_manifold(
        &self,
        py: Python<'_>,
        fast: PyFastState,
    ) -> PyResult<PyFastCriticalManifold> {
        let fast = match fast {
            PyFastState::First => FastState::First,
            PyFastState::Second => FastState::Second,
        };
        py.detach(|| self.0.fast_critical_manifold(fast))
            .map(PyFastCriticalManifold)
            .map_err(symrs_error)
    }

    /// First Lyapunov coefficient at a supplied equilibrium with a mode for +iω.
    /// Supply the eigenmode as real/imaginary pairs in state order.
    fn hopf_coefficient_at(
        &self,
        py: Python<'_>,
        equilibrium: [Scalar; 2],
        omega: Scalar,
        mode: [[Scalar; 2]; 2],
    ) -> PyResult<HopfResult> {
        let equilibrium = equilibrium.map(|value| value.0);
        let mode = mode.map(|pair| pair.map(|value| value.0));
        py.detach(|| self.0.hopf_coefficient_at(&equilibrium, &omega.0, &mode))
            .map(HopfResult::from)
            .map_err(symrs_error)
    }
}

/// Coordinate evolving in the fast layer.
#[pyclass(
    eq,
    from_py_object,
    frozen,
    name = "FastState",
    module = "symrs.bio.biophysics"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyFastState {
    First,
    Second,
}

/// The fast residual and the transverse eigenvalue along its zero set.
#[pyclass(frozen, name = "FastCriticalManifold", module = "symrs.bio.biophysics")]
struct PyFastCriticalManifold(FastCriticalManifold);

#[pymethods]
impl PyFastCriticalManifold {
    #[getter]
    fn residual(&self) -> PyExpr {
        PyExpr::from_expr(self.0.residual().clone())
    }

    #[getter]
    fn normal_eigenvalue(&self) -> PyExpr {
        PyExpr::from_expr(self.0.normal_eigenvalue().clone())
    }
}

/// Maximal conductance and reversal potential of one channel.
#[pyclass(frozen, name = "Conductance", module = "symrs.bio.biophysics")]
struct PyConductance(Conductance);

#[pymethods]
impl PyConductance {
    #[new]
    fn new(conductance: Scalar, reversal: Scalar) -> Self {
        Self(Conductance {
            conductance: conductance.0,
            reversal: reversal.0,
        })
    }

    #[getter]
    fn conductance(&self) -> PyExpr {
        PyExpr::from_expr(self.0.conductance.clone())
    }

    #[getter]
    fn reversal(&self) -> PyExpr {
        PyExpr::from_expr(self.0.reversal.clone())
    }
}

/// Applied current, capacitance, and the ungated leak channel.
#[pyclass(frozen, name = "Membrane", module = "symrs.bio.biophysics")]
struct PyMembrane(Membrane);

#[pymethods]
impl PyMembrane {
    #[new]
    fn new(drive: Scalar, capacitance: Scalar, leak: &PyConductance) -> Self {
        Self(Membrane {
            drive: drive.0,
            capacitance: capacitance.0,
            leak: leak.0.clone(),
        })
    }

    #[getter]
    fn drive(&self) -> PyExpr {
        PyExpr::from_expr(self.0.drive.clone())
    }

    #[getter]
    fn capacitance(&self) -> PyExpr {
        PyExpr::from_expr(self.0.capacitance.clone())
    }

    #[getter]
    fn leak(&self) -> PyConductance {
        PyConductance(self.0.leak.clone())
    }
}

/// Two-variable Morris–Lecar parameters. Each activation pair is (midpoint, width).
#[pyclass(frozen, name = "MorrisLecar", module = "symrs.bio.biophysics")]
struct PyMorrisLecar(MorrisLecar);

#[pymethods]
impl PyMorrisLecar {
    #[new]
    fn new(
        membrane: &PyMembrane,
        inward: &PyConductance,
        outward: &PyConductance,
        inward_activation: [Scalar; 2],
        outward_activation: [Scalar; 2],
        recovery_rate: Scalar,
    ) -> Self {
        let [inward_midpoint, inward_width] = inward_activation.map(|value| value.0);
        let [outward_midpoint, outward_width] = outward_activation.map(|value| value.0);
        Self(MorrisLecar {
            membrane: membrane.0.clone(),
            inward: inward.0.clone(),
            outward: outward.0.clone(),
            inward_midpoint,
            inward_width,
            outward_midpoint,
            outward_width,
            recovery_rate: recovery_rate.0,
        })
    }

    #[getter]
    fn membrane(&self) -> PyMembrane {
        PyMembrane(self.0.membrane.clone())
    }

    #[getter]
    fn inward(&self) -> PyConductance {
        PyConductance(self.0.inward.clone())
    }

    #[getter]
    fn outward(&self) -> PyConductance {
        PyConductance(self.0.outward.clone())
    }

    #[getter]
    fn inward_midpoint(&self) -> PyExpr {
        PyExpr::from_expr(self.0.inward_midpoint.clone())
    }

    #[getter]
    fn inward_width(&self) -> PyExpr {
        PyExpr::from_expr(self.0.inward_width.clone())
    }

    #[getter]
    fn outward_midpoint(&self) -> PyExpr {
        PyExpr::from_expr(self.0.outward_midpoint.clone())
    }

    #[getter]
    fn outward_width(&self) -> PyExpr {
        PyExpr::from_expr(self.0.outward_width.clone())
    }

    #[getter]
    fn recovery_rate(&self) -> PyExpr {
        PyExpr::from_expr(self.0.recovery_rate.clone())
    }

    /// Construct the planar field in the supplied state order.
    fn system(&self, py: Python<'_>, states: [Variable; 2]) -> PyResult<PyPlanarSystem> {
        py.detach(|| self.0.system(states.map(|state| state.0)))
            .map(PyPlanarSystem)
            .map_err(symrs_error)
    }
}

/// Reduced conductance-based parameters. The inactivation pair is (offset, slope).
#[pyclass(frozen, name = "ReducedHodgkinHuxley", module = "symrs.bio.biophysics")]
struct PyReducedHodgkinHuxley(ReducedHodgkinHuxley);

#[pymethods]
impl PyReducedHodgkinHuxley {
    #[new]
    fn new(
        membrane: &PyMembrane,
        inward: &PyConductance,
        outward: &PyConductance,
        inward_activation: Scalar,
        inactivation: [Scalar; 2],
        outward_opening: Scalar,
        outward_closing: Scalar,
    ) -> Self {
        let [inactivation_offset, inactivation_slope] = inactivation.map(|value| value.0);
        Self(ReducedHodgkinHuxley {
            membrane: membrane.0.clone(),
            inward: inward.0.clone(),
            outward: outward.0.clone(),
            inward_activation: inward_activation.0,
            inactivation_offset,
            inactivation_slope,
            outward_opening: outward_opening.0,
            outward_closing: outward_closing.0,
        })
    }

    #[getter]
    fn membrane(&self) -> PyMembrane {
        PyMembrane(self.0.membrane.clone())
    }

    #[getter]
    fn inward(&self) -> PyConductance {
        PyConductance(self.0.inward.clone())
    }

    #[getter]
    fn outward(&self) -> PyConductance {
        PyConductance(self.0.outward.clone())
    }

    #[getter]
    fn inward_activation(&self) -> PyExpr {
        PyExpr::from_expr(self.0.inward_activation.clone())
    }

    #[getter]
    fn inactivation_offset(&self) -> PyExpr {
        PyExpr::from_expr(self.0.inactivation_offset.clone())
    }

    #[getter]
    fn inactivation_slope(&self) -> PyExpr {
        PyExpr::from_expr(self.0.inactivation_slope.clone())
    }

    #[getter]
    fn outward_opening(&self) -> PyExpr {
        PyExpr::from_expr(self.0.outward_opening.clone())
    }

    #[getter]
    fn outward_closing(&self) -> PyExpr {
        PyExpr::from_expr(self.0.outward_closing.clone())
    }

    /// Construct the planar field in the supplied state order.
    fn system(&self, py: Python<'_>, states: [Variable; 2]) -> PyResult<PyPlanarSystem> {
        py.detach(|| self.0.system(states.map(|state| state.0)))
            .map(PyPlanarSystem)
            .map_err(symrs_error)
    }
}

/// Parameters of one population in the Wilson–Cowan model.
#[pyclass(
    frozen,
    name = "WilsonCowanPopulation",
    module = "symrs.bio.biophysics"
)]
struct PyWilsonCowanPopulation(WilsonCowanPopulation);

#[pymethods]
impl PyWilsonCowanPopulation {
    #[new]
    fn new(
        time_constant: Scalar,
        refractory: Scalar,
        excitatory_gain: Scalar,
        inhibitory_gain: Scalar,
        drive: Scalar,
        slope: Scalar,
        threshold: Scalar,
    ) -> Self {
        Self(WilsonCowanPopulation {
            time_constant: time_constant.0,
            refractory: refractory.0,
            excitatory_gain: excitatory_gain.0,
            inhibitory_gain: inhibitory_gain.0,
            drive: drive.0,
            slope: slope.0,
            threshold: threshold.0,
        })
    }

    #[getter]
    fn time_constant(&self) -> PyExpr {
        PyExpr::from_expr(self.0.time_constant.clone())
    }

    #[getter]
    fn refractory(&self) -> PyExpr {
        PyExpr::from_expr(self.0.refractory.clone())
    }

    #[getter]
    fn excitatory_gain(&self) -> PyExpr {
        PyExpr::from_expr(self.0.excitatory_gain.clone())
    }

    #[getter]
    fn inhibitory_gain(&self) -> PyExpr {
        PyExpr::from_expr(self.0.inhibitory_gain.clone())
    }

    #[getter]
    fn drive(&self) -> PyExpr {
        PyExpr::from_expr(self.0.drive.clone())
    }

    #[getter]
    fn slope(&self) -> PyExpr {
        PyExpr::from_expr(self.0.slope.clone())
    }

    #[getter]
    fn threshold(&self) -> PyExpr {
        PyExpr::from_expr(self.0.threshold.clone())
    }
}

/// FitzHugh–Nagumo in the normalization v′ = v − v³/3 − w + drive.
#[pyfunction]
fn fitzhugh_nagumo(
    py: Python<'_>,
    states: [Variable; 2],
    drive: Scalar,
    offset: Scalar,
    damping: Scalar,
    recovery_rate: Scalar,
) -> PyResult<PyPlanarSystem> {
    let states = states.map(|state| state.0);
    py.detach(|| neural::fitzhugh_nagumo(states, &drive.0, &offset.0, &damping.0, &recovery_rate.0))
        .map(PyPlanarSystem)
        .map_err(symrs_error)
}

/// Two-population Wilson–Cowan field with unshifted logistic response.
#[pyfunction]
fn wilson_cowan(
    py: Python<'_>,
    states: [Variable; 2],
    excitatory: &PyWilsonCowanPopulation,
    inhibitory: &PyWilsonCowanPopulation,
) -> PyResult<PyPlanarSystem> {
    let states = states.map(|state| state.0);
    py.detach(|| neural::wilson_cowan(states, &excitatory.0, &inhibitory.0))
        .map(PyPlanarSystem)
        .map_err(symrs_error)
}
