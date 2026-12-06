//! Exact finite game equilibria, VCG payments, and replicator dynamics.

use pyo3::prelude::*;
use symrs::LinearProgramLimits;
use symrs_ml::info_geom::games::{
    BimatrixGame, EntropicMirrorDescentStep, GameError, NashEquilibrium, ReplicatorGame,
    VcgOutcome, VcgProfile, myerson_virtual_value as exact_virtual_value,
};

use super::{fractions, rational_rows, rationals};
use crate::coerce::{fraction, rational, wrap_exprs};
use crate::core::PyExpr;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyBimatrixGame>()?;
    module.add_class::<PyNashEquilibrium>()?;
    module.add_class::<PyVcgProfile>()?;
    module.add_class::<PyVcgOutcome>()?;
    module.add_class::<PyReplicatorGame>()?;
    module.add_class::<PyEntropicMirrorDescentStep>()?;
    module.add_function(wrap_pyfunction!(myerson_virtual_value, module)?)
}

/// An exact normal-form game with separate row and column payoffs.
#[pyclass(frozen, name = "BimatrixGame", module = "symrs.ml.info_geom")]
struct PyBimatrixGame(BimatrixGame);

#[pymethods]
impl PyBimatrixGame {
    #[new]
    fn new(
        py: Python<'_>,
        row_payoffs: &Bound<'_, PyAny>,
        column_payoffs: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let rows = rational_rows(row_payoffs)?;
        let columns = rational_rows(column_payoffs)?;
        py.detach(|| BimatrixGame::new(rows, columns))
            .map(Self)
            .map_err(symrs_error)
    }

    /// One exact Nash equilibrium per feasible nonempty support pair.
    fn nash_support_witnesses(
        &self,
        py: Python<'_>,
        max_support_pairs: usize,
    ) -> PyResult<Vec<PyNashEquilibrium>> {
        py.detach(|| {
            self.0
                .nash_support_witnesses(max_support_pairs, LinearProgramLimits::default())
                .map(|witnesses| witnesses.into_iter().map(PyNashEquilibrium).collect())
        })
        .map_err(symrs_error)
    }

    fn verify_nash(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let (x, y) = (rationals(x)?, rationals(y)?);
        Ok(py.detach(|| self.0.verify_nash(&x, &y)))
    }

    /// A flat row-major joint distribution maximizing total expected payoff.
    fn welfare_maximizing_correlated_equilibrium(
        &self,
        py: Python<'_>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let joint = py
            .detach(|| {
                self.0
                    .welfare_maximizing_correlated_equilibrium(LinearProgramLimits::default())
            })
            .map_err(symrs_error)?;
        fractions(py, &joint)
    }

    fn verify_correlated_equilibrium(
        &self,
        py: Python<'_>,
        joint: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let joint = rationals(joint)?;
        Ok(py.detach(|| self.0.verify_correlated_equilibrium(&joint)))
    }
}

/// A row and column mixed-strategy pair witnessing an exact Nash equilibrium.
#[pyclass(frozen, name = "NashEquilibrium", module = "symrs.ml.info_geom")]
struct PyNashEquilibrium(NashEquilibrium);

type FractionStrategies = (Vec<Py<PyAny>>, Vec<Py<PyAny>>);

#[pymethods]
impl PyNashEquilibrium {
    fn strategies(&self, py: Python<'_>) -> PyResult<FractionStrategies> {
        let (row, column) = self.0.strategies();
        Ok((fractions(py, row)?, fractions(py, column)?))
    }
}

/// Rational valuation reports for finitely many alternatives.
#[pyclass(frozen, name = "VcgProfile", module = "symrs.ml.info_geom")]
struct PyVcgProfile(VcgProfile);

#[pymethods]
impl PyVcgProfile {
    #[new]
    fn new(py: Python<'_>, reports: &Bound<'_, PyAny>) -> PyResult<Self> {
        let reports = rational_rows(reports)?;
        py.detach(|| VcgProfile::new(reports))
            .map(Self)
            .map_err(symrs_error)
    }

    fn pivot(&self, py: Python<'_>) -> PyVcgOutcome {
        PyVcgOutcome(py.detach(|| self.0.pivot()))
    }

    fn unilateral_incentive_margin(
        &self,
        py: Python<'_>,
        agent: usize,
        deviation: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let deviation = rationals(deviation)?;
        let result = py
            .detach(|| self.0.unilateral_incentive_margin(agent, &deviation))
            .map_err(symrs_error)?;
        fraction(py, &result)
    }
}

/// The welfare-maximizing alternative and its Clarke pivot payments.
#[pyclass(frozen, name = "VcgOutcome", module = "symrs.ml.info_geom")]
struct PyVcgOutcome(VcgOutcome);

#[pymethods]
impl PyVcgOutcome {
    #[getter]
    fn alternative(&self) -> usize {
        self.0.alternative()
    }

    #[getter]
    fn payments(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.payments())
    }
}

/// The exact replicator flow of a rational single-population game.
#[pyclass(frozen, name = "ReplicatorGame", module = "symrs.ml.info_geom")]
struct PyReplicatorGame(ReplicatorGame);

#[pymethods]
impl PyReplicatorGame {
    #[new]
    fn new(py: Python<'_>, payoffs: &Bound<'_, PyAny>) -> PyResult<Self> {
        let payoffs = rational_rows(payoffs)?;
        py.detach(|| ReplicatorGame::new(payoffs))
            .map(Self)
            .map_err(symrs_error)
    }

    fn field(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Vec<Py<PyAny>>> {
        let x = rationals(x)?;
        let result = py.detach(|| self.0.field(&x)).map_err(symrs_error)?;
        fractions(py, &result)
    }

    /// Verify the relative-entropy Lyapunov guarantee at the reference and return
    /// the exact potential and flow derivative at `x`.
    fn relative_entropy_lyapunov(
        &self,
        py: Python<'_>,
        reference: &Bound<'_, PyAny>,
        x: &Bound<'_, PyAny>,
    ) -> PyResult<(PyExpr, Py<PyAny>)> {
        let (reference, x) = (rationals(reference)?, rationals(x)?);
        let (value, derivative) = py
            .detach(|| -> Result<_, GameError> {
                let certificate = self.0.relative_entropy_lyapunov(&reference)?;
                Ok((certificate.value(&x)?, certificate.derivative(&x)?))
            })
            .map_err(symrs_error)?;
        Ok((PyExpr::from_expr(value), fraction(py, &derivative)?))
    }

    /// Take an entropic mirror-descent step with the verified reference.
    fn mirror_descent_step(
        &self,
        py: Python<'_>,
        reference: &Bound<'_, PyAny>,
        x: &Bound<'_, PyAny>,
        step_size: &Bound<'_, PyAny>,
    ) -> PyResult<PyEntropicMirrorDescentStep> {
        let (reference, x, step_size) =
            (rationals(reference)?, rationals(x)?, rational(step_size)?);
        py.detach(|| {
            self.0
                .relative_entropy_lyapunov(&reference)?
                .mirror_descent_step(&x, &step_size)
        })
        .map(PyEntropicMirrorDescentStep)
        .map_err(symrs_error)
    }
}

/// The updated simplex point and its certified change in relative entropy.
#[pyclass(
    frozen,
    name = "EntropicMirrorDescentStep",
    module = "symrs.ml.info_geom"
)]
struct PyEntropicMirrorDescentStep(EntropicMirrorDescentStep);

#[pymethods]
impl PyEntropicMirrorDescentStep {
    #[getter]
    fn strategy(&self) -> Vec<PyExpr> {
        wrap_exprs(self.0.strategy().iter().cloned())
    }

    #[getter]
    fn potential_change(&self) -> PyExpr {
        PyExpr::from_expr(self.0.potential_change().clone())
    }

    #[getter]
    fn potential_change_upper_bound(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.potential_change_upper_bound())
    }
}

#[pyfunction]
fn myerson_virtual_value(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    cdf: &Bound<'_, PyAny>,
    density: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let (value, cdf, density) = (rational(value)?, rational(cdf)?, rational(density)?);
    let result = py
        .detach(|| exact_virtual_value(&value, &cdf, &density))
        .map_err(symrs_error)?;
    fraction(py, &result)
}
