//! Stochastic thermodynamics and response actions derived from diffusions.

use pyo3::prelude::*;
use symrs::math::PredicateDecision;
use symrs_statmech::noneq::response;

use super::{markov, work};
use crate::coerce::{Scalar, Variable, scalars};
use crate::core::PyExpr;
use crate::display::html::card;
use crate::math::sde::SdeSystem;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<FdtCheck>()?;
    module.add_function(wrap_pyfunction!(msrjd_integrand, module)?)?;
    module.add_function(wrap_pyfunction!(check_equilibrium_fdt, module)?)?;
    markov::register(module)?;
    work::register(module)
}

/// A positive-lag equilibrium fluctuation–dissipation test.
#[pyclass(frozen, module = "symrs.statmech.noneq")]
struct FdtCheck(response::FdtCheck);

#[pymethods]
impl FdtCheck {
    #[getter]
    fn residual(&self) -> PyExpr {
        PyExpr::from_expr(self.0.residual().clone())
    }
    /// None means symbolic equality was not decided.
    #[getter]
    fn decision(&self) -> Option<bool> {
        match self.0.decision() {
            PredicateDecision::True => Some(true),
            PredicateDecision::False => Some(false),
            PredicateDecision::Unknown => None,
        }
    }
    fn _repr_html_(&self) -> String {
        card(
            "Fluctuation–dissipation check",
            "Exact residual test",
            &[
                (
                    "Status",
                    match self.0.decision() {
                        PredicateDecision::True => "Satisfied",
                        PredicateDecision::False => "Violated",
                        PredicateDecision::Unknown => "Undetermined",
                    }
                    .into(),
                ),
                ("Residual", self.0.residual().to_string()),
            ],
        )
    }

    fn __repr__(&self) -> String {
        format!("FdtCheck(residual={})", self.0.residual())
    }
}

/// Bulk Itô MSRJD action density in the exp(-S) convention.
#[pyfunction]
fn msrjd_integrand(
    py: Python<'_>,
    system: &SdeSystem,
    velocities: Vec<Scalar>,
    response_fields: Vec<Scalar>,
) -> PyResult<PyExpr> {
    py.detach(|| {
        response::msrjd_integrand(
            system.native(),
            &scalars(velocities),
            &scalars(response_fields),
        )
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
    })
}

/// Test thermal_energy * response + d(correlation)/d(lag) = 0 at positive lag.
#[pyfunction]
fn check_equilibrium_fdt(
    py: Python<'_>,
    lag: Variable,
    thermal_energy: Scalar,
    response: Scalar,
    correlation: Scalar,
) -> PyResult<FdtCheck> {
    py.detach(|| {
        response::check_equilibrium_fdt(&lag.0, &thermal_energy.0, &response.0, &correlation.0)
            .map(FdtCheck)
            .map_err(symrs_error)
    })
}
