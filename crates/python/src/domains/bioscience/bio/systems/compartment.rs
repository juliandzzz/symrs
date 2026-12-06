//! Symbolic compartment realizations and exact scalar transfer metrics.

use num_rational::BigRational;
use pyo3::prelude::*;
use symrs::RationalFunction;
use symrs_bio::systems::compartment::{
    self, CentralImpulseMetrics, PositiveTwoCompartmentFiber, TwoCompartment,
};

use crate::coerce::{Scalar, Variable, fraction, rational};
use crate::core::PyExpr;
use crate::domains::engineering::control::StateSpace;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyTwoCompartment>()?;
    module.add_class::<PyPositiveTwoCompartmentFiber>()?;
    module.add_class::<PyCentralImpulseMetrics>()?;
    module.add_function(wrap_pyfunction!(one_compartment, module)?)?;
    module.add_function(wrap_pyfunction!(one_compartment_with_effect, module)?)
}

/// Coefficients of a two-compartment linear model with independent losses.
#[pyclass(frozen, name = "TwoCompartment", module = "symrs.bio.systems")]
struct PyTwoCompartment(TwoCompartment);

#[pymethods]
impl PyTwoCompartment {
    #[new]
    fn new(
        central_loss: Scalar,
        peripheral_loss: Scalar,
        central_to_peripheral: Scalar,
        peripheral_to_central: Scalar,
        gain: Scalar,
    ) -> Self {
        Self(TwoCompartment {
            central_loss: central_loss.0,
            peripheral_loss: peripheral_loss.0,
            central_to_peripheral: central_to_peripheral.0,
            peripheral_to_central: peripheral_to_central.0,
            gain: gain.0,
        })
    }

    #[getter]
    fn central_loss(&self) -> PyExpr {
        PyExpr::from_expr(self.0.central_loss.clone())
    }

    #[getter]
    fn peripheral_loss(&self) -> PyExpr {
        PyExpr::from_expr(self.0.peripheral_loss.clone())
    }

    #[getter]
    fn central_to_peripheral(&self) -> PyExpr {
        PyExpr::from_expr(self.0.central_to_peripheral.clone())
    }

    #[getter]
    fn peripheral_to_central(&self) -> PyExpr {
        PyExpr::from_expr(self.0.peripheral_to_central.clone())
    }

    #[getter]
    fn gain(&self) -> PyExpr {
        PyExpr::from_expr(self.0.gain.clone())
    }

    /// Returns the realization with input and output on the central compartment.
    fn realization(&self, py: Python<'_>) -> PyResult<StateSpace> {
        py.detach(|| self.0.clone().realization())
            .map(StateSpace::from_native)
            .map_err(symrs_error)
    }
}

/// The family of strictly positive models realizing the same central transfer.
#[pyclass(
    frozen,
    name = "PositiveTwoCompartmentFiber",
    module = "symrs.bio.systems"
)]
struct PyPositiveTwoCompartmentFiber(PositiveTwoCompartmentFiber);

#[pymethods]
impl PyPositiveTwoCompartmentFiber {
    /// Constructs the family from `[b1, b0]` and `[a1, a0]` of a monic transfer.
    #[staticmethod]
    fn from_monic_coefficients(
        py: Python<'_>,
        numerator: [Bound<'_, PyAny>; 2],
        denominator_tail: [Bound<'_, PyAny>; 2],
    ) -> PyResult<Self> {
        let numerator = rational_pair(numerator)?;
        let denominator_tail = rational_pair(denominator_tail)?;
        py.detach(|| {
            PositiveTwoCompartmentFiber::from_monic_coefficients(numerator, denominator_tail)
        })
        .map(Self)
        .map_err(symrs_error)
    }

    /// Returns the open bounds on the central-to-peripheral exchange coefficient.
    fn forward_exchange_bounds(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let (lower, upper) = self.0.forward_exchange_bounds();
        Ok((fraction(py, lower)?, fraction(py, upper)?))
    }

    fn at(
        &self,
        py: Python<'_>,
        forward_exchange: &Bound<'_, PyAny>,
    ) -> PyResult<PyTwoCompartment> {
        let forward_exchange = rational(forward_exchange)?;
        py.detach(|| self.0.at(forward_exchange))
            .map(PyTwoCompartment)
            .map_err(symrs_error)
    }

    /// Returns the model at the excluded lower endpoint with zero peripheral loss.
    fn without_peripheral_loss(&self, py: Python<'_>) -> PyTwoCompartment {
        PyTwoCompartment(py.detach(|| self.0.without_peripheral_loss()))
    }
}

/// Signed area and terminal half-life of a stable scalar impulse response.
#[pyclass(frozen, name = "CentralImpulseMetrics", module = "symrs.bio.systems")]
struct PyCentralImpulseMetrics(CentralImpulseMetrics);

#[pymethods]
impl PyCentralImpulseMetrics {
    /// Interprets a fully specialized scalar Laplace transfer as a rational
    /// function: common factors cancel and pointwise domain guards are not retained.
    #[staticmethod]
    fn from_transfer(py: Python<'_>, transfer: Scalar, variable: Variable) -> PyResult<Self> {
        py.detach(|| {
            let transfer =
                RationalFunction::from_expr_algebraic(&transfer.0).map_err(symrs_error)?;
            CentralImpulseMetrics::from_transfer(&transfer, &variable.0)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[getter]
    fn auc(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.auc())
    }

    #[getter]
    fn terminal_half_life(&self) -> Option<PyExpr> {
        self.0.terminal_half_life().map(PyExpr::from_expr)
    }
}

/// Returns the one-state realization with a central observation.
#[pyfunction]
fn one_compartment(py: Python<'_>, elimination: Scalar, gain: Scalar) -> PyResult<StateSpace> {
    py.detach(|| compartment::one_compartment(elimination.0, gain.0))
        .map(StateSpace::from_native)
        .map_err(symrs_error)
}

/// Adds an effect state as a second output without feedback into the central state.
#[pyfunction]
fn one_compartment_with_effect(
    py: Python<'_>,
    elimination: Scalar,
    gain: Scalar,
    equilibration: Scalar,
) -> PyResult<StateSpace> {
    py.detach(|| compartment::one_compartment_with_effect(elimination.0, gain.0, equilibration.0))
        .map(StateSpace::from_native)
        .map_err(symrs_error)
}

fn rational_pair([first, second]: [Bound<'_, PyAny>; 2]) -> PyResult<[BigRational; 2]> {
    Ok([rational(&first)?, rational(&second)?])
}
