//! Exact performance-estimation programs, primal witnesses, and upper certificates.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs_ml::optim::pep::{
    FixedStepMethod, LastIterateMeasure, MAX_PEP_STEPS, PepSdp, PepUpperBound,
};

use super::super::{rational_rows, rationals};
use super::PySmoothClass;
use crate::coerce::{Rows, expressions, fraction, guarded_matrix_rows, rational};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, rational_latex};
use crate::display::html;
use crate::support::symrs_error;

type OptimalOneStep = (Py<PyAny>, PyPepSdp, PyPepUpperBound);

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("MAX_PEP_STEPS", MAX_PEP_STEPS)?;
    module.add_class::<PyFixedStepMethod>()?;
    module.add_class::<PyPepUpperBound>()?;
    module.add_class::<PyPepSdp>()
}

#[pyclass(frozen, name = "FixedStepMethod", module = "symrs.ml.optim")]
struct PyFixedStepMethod(FixedStepMethod);

#[pymethods]
impl PyFixedStepMethod {
    #[staticmethod]
    fn gradient_descent(step: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(FixedStepMethod::GradientDescent {
            step: rational(step)?,
        }))
    }

    #[staticmethod]
    fn nesterov(step: &Bound<'_, PyAny>, momentum: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(FixedStepMethod::Nesterov {
            step: rational(step)?,
            momentum: rational(momentum)?,
        }))
    }

    #[staticmethod]
    fn heavy_ball(step: &Bound<'_, PyAny>, momentum: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(FixedStepMethod::HeavyBall {
            step: rational(step)?,
            momentum: rational(momentum)?,
        }))
    }
}

#[pyclass(frozen, name = "PepUpperBound", module = "symrs.ml.optim")]
struct PyPepUpperBound(PepUpperBound);

#[pymethods]
impl PyPepUpperBound {
    #[new]
    fn new(bound: &Bound<'_, PyAny>, multipliers: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(PepUpperBound::new(
            rational(bound)?,
            rationals(multipliers)?,
        )))
    }

    fn bound(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.bound())
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "PepUpperBound",
            "Candidate upper-bound certificate",
            &[("Bound", inline_math(&rational_latex(self.0.bound())))],
        )
    }
}

/// An exact Gram SDP; this API formulates problems and verifies supplied certificates.
#[pyclass(frozen, name = "PepSdp", module = "symrs.ml.optim")]
struct PyPepSdp(PepSdp);

#[pymethods]
impl PyPepSdp {
    #[staticmethod]
    fn for_method(
        py: Python<'_>,
        smooth_class: &PySmoothClass,
        method: &PyFixedStepMethod,
        steps: usize,
        radius_squared: &Bound<'_, PyAny>,
        measure: &str,
    ) -> PyResult<Self> {
        let (radius_squared, measure) = (rational(radius_squared)?, last_iterate_measure(measure)?);
        py.detach(|| PepSdp::for_method(&smooth_class.0, &method.0, steps, radius_squared, measure))
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn from_fixed_steps(
        py: Python<'_>,
        smooth_class: &PySmoothClass,
        coefficients: &Bound<'_, PyAny>,
        radius_squared: &Bound<'_, PyAny>,
        measure: &str,
    ) -> PyResult<Self> {
        let coefficients = rational_rows(coefficients)?;
        let (radius_squared, measure) = (rational(radius_squared)?, last_iterate_measure(measure)?);
        py.detach(|| {
            PepSdp::from_fixed_steps(&smooth_class.0, &coefficients, radius_squared, measure)
        })
        .map(Self)
        .map_err(symrs_error)
    }

    #[staticmethod]
    fn optimal_gradient_distance(
        py: Python<'_>,
        smooth_class: &PySmoothClass,
        steps: usize,
        radius_squared: &Bound<'_, PyAny>,
    ) -> PyResult<(Self, PyPepUpperBound)> {
        let radius_squared = rational(radius_squared)?;
        py.detach(|| PepSdp::optimal_gradient_distance(&smooth_class.0, steps, radius_squared))
            .map(|(sdp, proof)| (Self(sdp), PyPepUpperBound(proof)))
            .map_err(symrs_error)
    }

    #[staticmethod]
    #[pyo3(signature = (smoothness, steps, radius_squared, *, step=None))]
    fn smooth_convex_gradient_objective(
        py: Python<'_>,
        smoothness: &Bound<'_, PyAny>,
        steps: usize,
        radius_squared: &Bound<'_, PyAny>,
        step: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Self, PyPepUpperBound)> {
        let (smoothness, radius_squared) = (rational(smoothness)?, rational(radius_squared)?);
        let step = step.map(rational).transpose()?;
        py.detach(|| match step {
            Some(step) => PepSdp::smooth_convex_gradient_objective_with_step(
                smoothness,
                steps,
                radius_squared,
                step,
            ),
            None => PepSdp::smooth_convex_gradient_objective(smoothness, steps, radius_squared),
        })
        .map(|(sdp, proof)| (Self(sdp), PyPepUpperBound(proof)))
        .map_err(symrs_error)
    }

    #[staticmethod]
    fn optimal_one_step_gradient_objective(
        py: Python<'_>,
        smoothness: &Bound<'_, PyAny>,
        radius_squared: &Bound<'_, PyAny>,
    ) -> PyResult<OptimalOneStep> {
        let (smoothness, radius_squared) = (rational(smoothness)?, rational(radius_squared)?);
        let (step, sdp, proof) = py
            .detach(|| PepSdp::optimal_one_step_gradient_objective(smoothness, radius_squared))
            .map_err(symrs_error)?;
        Ok((fraction(py, &step)?, Self(sdp), PyPepUpperBound(proof)))
    }

    fn symbolic_gram(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| guarded_matrix_rows(&self.0.symbolic_gram().map_err(symrs_error)?))
    }

    fn inequalities(&self, py: Python<'_>) -> Vec<PyExpr> {
        py.detach(|| expressions(self.0.inequalities().iter().map(|form| form.expression())))
    }

    fn objective(&self, py: Python<'_>) -> PyExpr {
        py.detach(|| PyExpr::from_expr(self.0.objective().expression()))
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "PepSdp",
            "Performance estimation program",
            &[
                (
                    "Objective",
                    inline_math(&latex(&self.0.objective().expression())),
                ),
                ("Gram constraint", "G ⪰ 0".to_owned()),
                ("Inequalities", self.0.inequalities().len().to_string()),
            ],
        )
    }

    fn verify_upper_bound(&self, py: Python<'_>, candidate: &PyPepUpperBound) -> PyResult<bool> {
        py.detach(|| self.0.verify_upper_bound(&candidate.0))
            .map_err(symrs_error)
    }

    /// Returns None for an infeasible witness; malformed inputs raise ValueError.
    fn evaluate_feasible(
        &self,
        py: Python<'_>,
        gram: &Bound<'_, PyAny>,
        values: &Bound<'_, PyAny>,
    ) -> PyResult<Option<Py<PyAny>>> {
        let (gram, values) = (rational_rows(gram)?, rationals(values)?);
        py.detach(|| self.0.evaluate_feasible(&gram, &values))
            .map_err(symrs_error)?
            .map(|value| fraction(py, &value))
            .transpose()
    }
}

fn last_iterate_measure(value: &str) -> PyResult<LastIterateMeasure> {
    match value {
        "objective_gap" => Ok(LastIterateMeasure::ObjectiveGap),
        "squared_distance" => Ok(LastIterateMeasure::SquaredDistance),
        "squared_gradient" => Ok(LastIterateMeasure::SquaredGradient),
        _ => Err(PyValueError::new_err(
            "measure must be objective_gap, squared_distance, or squared_gradient",
        )),
    }
}
