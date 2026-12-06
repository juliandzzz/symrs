//! Exact proof bounds for fixed points and polynomial initial-value problems.

use num_rational::BigRational;
use pyo3::prelude::*;
use symrs::math::radii_poly::{
    self, ChebyshevIvpCertificate, ChebyshevPolynomial, FiniteRootCertificate,
    RadiiPolynomialBounds, RadiiPolynomialCertificate, WeightedL1Space,
};
use symrs_algebra::UniPolynomial;

use super::ball::{PyRealBall, binary_precision};
use crate::coerce::{Scalar, Variable, fraction, polynomials, rational};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyRadiiPolynomialCertificate>()?;
    module.add_class::<PyFiniteRootCertificate>()?;
    module.add_class::<PyChebyshevIvpCertificate>()?;
    module.add_function(wrap_pyfunction!(certify_radii_polynomial, module)?)?;
    module.add_function(wrap_pyfunction!(certify_finite_fixed_point, module)?)?;
    module.add_function(wrap_pyfunction!(certify_polynomial_ivp, module)?)
}

/// Bounds witnessing the strict radii-polynomial inequality at a given radius.
#[pyclass(frozen, name = "RadiiPolynomialCertificate", module = "symrs.numerics")]
struct PyRadiiPolynomialCertificate(RadiiPolynomialCertificate);

#[pymethods]
impl PyRadiiPolynomialCertificate {
    #[getter]
    fn radius(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.radius())
    }

    #[getter]
    fn displacement_upper(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.displacement_upper())
    }

    #[getter]
    fn contraction_upper(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.contraction_upper())
    }

    #[getter]
    fn polynomial_at_radius(&self) -> PyRealBall {
        self.0.polynomial_at_radius().clone().into()
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            html::card(
                "Radii polynomial",
                "Strict negativity certified",
                &[
                    ("Radius", self.0.radius().to_string()),
                    (
                        "Displacement upper bound",
                        self.0.displacement_upper().to_string(),
                    ),
                    (
                        "Contraction upper bound",
                        self.0.contraction_upper().to_string(),
                    ),
                ],
            )
        })
    }
}

/// Certificate of a unique polynomial-system zero in a real box.
#[pyclass(frozen, name = "FiniteRootCertificate", module = "symrs.numerics")]
struct PyFiniteRootCertificate(FiniteRootCertificate);

#[pymethods]
impl PyFiniteRootCertificate {
    #[getter]
    fn center(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.center())
    }

    #[getter]
    fn proof(&self) -> PyRadiiPolynomialCertificate {
        PyRadiiPolynomialCertificate(self.0.proof().clone())
    }

    #[pyo3(signature = (*, precision=128))]
    fn enclosures(&self, py: Python<'_>, precision: u32) -> PyResult<Vec<PyRealBall>> {
        let precision = binary_precision(precision)?;
        Ok(py.detach(|| {
            self.0
                .enclosures(precision)
                .into_iter()
                .map(Into::into)
                .collect()
        }))
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            html::card(
                "Finite root",
                "Unique zero certified in a real box",
                &[
                    ("Dimension", self.0.center().len().to_string()),
                    ("Radius", self.0.proof().radius().to_string()),
                    (
                        "Contraction upper bound",
                        self.0.proof().contraction_upper().to_string(),
                    ),
                ],
            )
        })
    }
}

/// A certified analytic solution near a supplied Chebyshev approximation.
#[pyclass(frozen, name = "ChebyshevIvpCertificate", module = "symrs.numerics")]
struct PyChebyshevIvpCertificate(ChebyshevIvpCertificate);

#[pymethods]
impl PyChebyshevIvpCertificate {
    #[getter]
    fn candidate(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.candidate().coefficients())
    }

    #[getter]
    fn time_span(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let span = self.0.time_span();
        Ok((fraction(py, span.start())?, fraction(py, span.end())?))
    }

    #[getter]
    fn weight(&self) -> PyRealBall {
        self.0.space().nu().clone().into()
    }

    #[getter]
    fn proof(&self) -> PyRadiiPolynomialCertificate {
        PyRadiiPolynomialCertificate(self.0.proof().clone())
    }

    #[pyo3(signature = (time, *, precision=128))]
    fn evaluate(
        &self,
        py: Python<'_>,
        time: &Bound<'_, PyAny>,
        precision: u32,
    ) -> PyResult<PyRealBall> {
        let time = rational(time)?;
        let precision = binary_precision(precision)?;
        py.detach(|| self.0.evaluate(&time, precision))
            .map(Into::into)
            .map_err(symrs_error)
    }

    fn tail_upper_from(&self, py: Python<'_>, first_mode: usize) -> PyResult<Py<PyAny>> {
        fraction(py, &py.detach(|| self.0.tail_upper_from(first_mode)))
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            html::card(
                "Polynomial IVP",
                "Analytic solution certified",
                &[
                    (
                        "Time span",
                        format!(
                            "[{}, {}]",
                            self.0.time_span().start(),
                            self.0.time_span().end()
                        ),
                    ),
                    (
                        "Stored Chebyshev coefficients",
                        self.0.candidate().coefficients().len().to_string(),
                    ),
                    ("Weighted error bound", self.0.proof().radius().to_string()),
                ],
            )
        })
    }
}

/// Check strict negativity; the bounds must already hold uniformly on the proof ball.
#[pyfunction]
#[pyo3(signature = (y0, z0, z1, radius, *, z2=None))]
fn certify_radii_polynomial(
    py: Python<'_>,
    y0: &PyRealBall,
    z0: &PyRealBall,
    z1: &PyRealBall,
    radius: &Bound<'_, PyAny>,
    z2: Option<Vec<PyRef<'_, PyRealBall>>>,
) -> PyResult<PyRadiiPolynomialCertificate> {
    let radius = rational(radius)?;
    let z2: Vec<_> = z2
        .as_deref()
        .unwrap_or_default()
        .iter()
        .map(|ball| ball.as_ball())
        .collect();
    py.detach(|| {
        RadiiPolynomialBounds {
            y0: y0.as_ball().clone(),
            z0: z0.as_ball().clone(),
            z1: z1.as_ball().clone(),
            z2: z2.into_iter().cloned().collect(),
        }
        .certify(&radius)
    })
    .map(PyRadiiPolynomialCertificate)
    .map_err(symrs_error)
}

/// Certify a unique zero of a square real polynomial system near an exact center.
#[pyfunction]
#[pyo3(signature = (equations, variables, center, radius, *, precision=128))]
fn certify_finite_fixed_point(
    py: Python<'_>,
    equations: &Bound<'_, PyAny>,
    variables: Vec<Variable>,
    center: Vec<Scalar>,
    radius: &Bound<'_, PyAny>,
    precision: u32,
) -> PyResult<PyFiniteRootCertificate> {
    let equations = polynomials(equations)?;
    let radius = rational(radius)?;
    let precision = binary_precision(precision)?;
    py.detach(|| {
        let center = rationals(center)?;
        let variables: Vec<_> = variables.into_iter().map(|variable| variable.0).collect();
        radii_poly::certify_finite_fixed_point(&equations, &variables, &center, &radius, precision)
            .map_err(symrs_error)
    })
    .map(PyFiniteRootCertificate)
}

/// Certify y' = sum_j rhs[j](t) y**j on time_span, near the Chebyshev candidate.
///
/// Each rhs row stores increasing powers of physical time; candidate stores increasing
/// first-kind Chebyshev modes on normalized time [-1, 1].
#[pyfunction]
#[pyo3(signature = (rhs, initial, time_span, candidate, radius, *, weight))]
fn certify_polynomial_ivp(
    py: Python<'_>,
    rhs: Vec<Vec<Scalar>>,
    initial: &Bound<'_, PyAny>,
    time_span: (Bound<'_, PyAny>, Bound<'_, PyAny>),
    candidate: Vec<Scalar>,
    radius: &Bound<'_, PyAny>,
    weight: &PyRealBall,
) -> PyResult<PyChebyshevIvpCertificate> {
    let initial = rational(initial)?;
    let time_span = rational(&time_span.0)?..=rational(&time_span.1)?;
    let radius = rational(radius)?;
    py.detach(|| {
        let rhs: Vec<_> = rhs
            .into_iter()
            .map(|row| rationals(row).map(UniPolynomial::from_coefficients))
            .collect::<PyResult<_>>()?;
        let candidate = ChebyshevPolynomial::from_coefficients(rationals(candidate)?);
        let weight = WeightedL1Space::new(weight.as_ball().clone()).map_err(symrs_error)?;
        radii_poly::certify_polynomial_ivp(&rhs, &initial, &time_span, &candidate, &weight, &radius)
            .map_err(symrs_error)
    })
    .map(PyChebyshevIvpCertificate)
}

fn fractions(py: Python<'_>, values: &[BigRational]) -> PyResult<Vec<Py<PyAny>>> {
    values.iter().map(|value| fraction(py, value)).collect()
}

fn rationals(values: Vec<Scalar>) -> PyResult<Vec<BigRational>> {
    values
        .into_iter()
        .map(|value| {
            value
                .0
                .as_rational()
                .filter(|_| value.0.domain_conditions().is_empty())
                .cloned()
                .ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(
                        "expected an unconditional exact rational coefficient",
                    )
                })
        })
        .collect()
}
