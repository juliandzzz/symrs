use num_traits::Zero;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs::Symbol;
use symrs_ml::matrix_calc::order::spectral::{
    self, SingularValueInterval, SpectralDecision, SpectralTarget,
};
use symrs_verify::SmtLimits;

use super::super::matrix_calc::PyShape;
use crate::coerce::{Scalar, rational};
use crate::display::html;
use crate::math::real_geometry::PyRealAlgebraic;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySpectralDecision>()?;
    module.add_function(wrap_pyfunction!(verify_spectral_bound, module)?)?;
    module.add_function(wrap_pyfunction!(verify_von_neumann_bound, module)?)?;
    module.add_function(wrap_pyfunction!(
        verify_singular_perturbation_bound,
        module
    )?)
}

#[pyclass(frozen, name = "SpectralDecision", module = "symrs.ml.matrix_calc")]
struct PySpectralDecision(SpectralDecision);

#[pymethods]
impl PySpectralDecision {
    #[getter]
    fn status(&self) -> &'static str {
        match &self.0 {
            SpectralDecision::Verified => "verified",
            SpectralDecision::Counterexample(_) => "counterexample",
            SpectralDecision::Unknown(_) => "unknown",
        }
    }

    #[getter]
    fn counterexample(&self) -> Option<Vec<PyRealAlgebraic>> {
        if let SpectralDecision::Counterexample(values) = &self.0 {
            Some(values.iter().cloned().map(PyRealAlgebraic::from).collect())
        } else {
            None
        }
    }

    #[getter]
    fn reason(&self) -> Option<String> {
        if let SpectralDecision::Unknown(reason) = &self.0 {
            Some(reason.to_string())
        } else {
            None
        }
    }

    fn _repr_html_(&self) -> String {
        let mut rows = vec![("Status", self.status().into())];
        match &self.0 {
            SpectralDecision::Counterexample(values) => rows.push((
                "Spectral values",
                values
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", "),
            )),
            SpectralDecision::Unknown(reason) => rows.push(("Reason", reason.to_string())),
            SpectralDecision::Verified => {}
        }
        html::card("SpectralDecision", "Exact scalar CAD reduction", &rows)
    }
}

type PyBounds<'py> = (Bound<'py, PyAny>, Option<Bound<'py, PyAny>>);

#[pyfunction]
#[pyo3(signature = (shape, variable, lhs, rhs, *, bounds=None, dilation=false))]
fn verify_spectral_bound(
    py: Python<'_>,
    shape: &PyShape,
    variable: Scalar,
    lhs: Scalar,
    rhs: Scalar,
    bounds: Option<PyBounds<'_>>,
    dilation: bool,
) -> PyResult<PySpectralDecision> {
    let variable = symbol(&variable)?;
    let interval = singular_interval(bounds)?;
    let target = if dilation {
        SpectralTarget::SymmetricDilation
    } else {
        SpectralTarget::SingularValues
    };
    py.detach(|| {
        spectral::verify_spectral_bound(
            &shape.0,
            target,
            variable,
            &lhs.0,
            &rhs.0,
            &interval,
            SmtLimits::default(),
        )
    })
    .map(PySpectralDecision)
    .map_err(symrs_error)
}

#[pyfunction]
#[pyo3(signature = (left_variable, right_variable, bound, *, left_bounds=None, right_bounds=None))]
fn verify_von_neumann_bound(
    py: Python<'_>,
    left_variable: Scalar,
    right_variable: Scalar,
    bound: Scalar,
    left_bounds: Option<PyBounds<'_>>,
    right_bounds: Option<PyBounds<'_>>,
) -> PyResult<PySpectralDecision> {
    let variables = [
        symbol(&left_variable)?.clone(),
        symbol(&right_variable)?.clone(),
    ];
    let intervals = [
        singular_interval(left_bounds)?,
        singular_interval(right_bounds)?,
    ];
    py.detach(|| {
        spectral::verify_von_neumann_bound(&variables, &bound.0, &intervals, SmtLimits::default())
    })
    .map(PySpectralDecision)
    .map_err(symrs_error)
}

/// Verify a polynomial bound on signed singular-value gaps using Weyl or Mirsky.
#[pyfunction]
#[pyo3(signature = (variables, lhs, rhs, radius, *, norm="operator"))]
fn verify_singular_perturbation_bound(
    py: Python<'_>,
    variables: Vec<Scalar>,
    lhs: Scalar,
    rhs: Scalar,
    radius: &Bound<'_, PyAny>,
    norm: &str,
) -> PyResult<PySpectralDecision> {
    let variables = variables
        .iter()
        .map(|v| symbol(v).cloned())
        .collect::<PyResult<Vec<_>>>()?;
    let radius = rational(radius)?;
    let norm = match norm {
        "operator" => spectral::PerturbationNorm::Operator,
        "frobenius" => spectral::PerturbationNorm::Frobenius,
        _ => return Err(PyValueError::new_err("norm must be operator or frobenius")),
    };
    py.detach(|| {
        spectral::verify_singular_perturbation_bound(
            &variables,
            &lhs.0,
            &rhs.0,
            &radius,
            norm,
            SmtLimits::default(),
        )
    })
    .map(PySpectralDecision)
    .map_err(symrs_error)
}

fn singular_interval(bounds: Option<PyBounds<'_>>) -> PyResult<SingularValueInterval> {
    let (lower, upper) = match bounds {
        Some((lower, upper)) => (rational(&lower)?, upper.as_ref().map(rational).transpose()?),
        None => (num_rational::BigRational::zero(), None),
    };
    SingularValueInterval::new(lower, upper).map_err(symrs_error)
}

fn symbol(value: &Scalar) -> PyResult<&Symbol> {
    value
        .0
        .as_symbol()
        .filter(|_| value.0.domain_conditions().is_empty())
        .ok_or_else(|| PyValueError::new_err("spectral variable must be an unguarded symbol"))
}
