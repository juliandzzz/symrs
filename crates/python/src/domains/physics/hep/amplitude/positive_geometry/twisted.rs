//! Twisted de Rham pairings in one dimension and in an affine fibration.

use pyo3::prelude::*;
use symrs_algebra::rational::univariate::UniPolynomial;

use super::{pg, rational_function, rational_pair};
use crate::coerce::{Scalar, expr_rational, fraction};
use crate::core::PyExpr;
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<RationalOneForm>()?;
    module.add_class::<LogarithmicTwist>()?;
    module.add_class::<AffineBetaFibration>()?;
    module.add_function(wrap_pyfunction!(product_twisted_intersection, module)?)?;
    Ok(())
}

type Product<'py> = (PyRef<'py, RationalOneForm>, PyRef<'py, RationalOneForm>);

#[pyclass(frozen, module = "symrs.hep")]
struct RationalOneForm(pg::RationalOneForm);

#[pymethods]
impl RationalOneForm {
    #[new]
    fn new(py: Python<'_>, numerator: Vec<Scalar>, denominator: Vec<Scalar>) -> PyResult<Self> {
        let numerator = polynomial(numerator)?;
        let denominator = polynomial(denominator)?;
        py.detach(|| pg::RationalOneForm::new(numerator, denominator))
            .map(Self)
            .map_err(symrs_error)
    }
    fn evaluate_coefficient(&self, py: Python<'_>, x: Scalar) -> PyResult<Option<Py<PyAny>>> {
        let x = expr_rational(&x.0)?;
        let value = py.detach(|| self.0.evaluate_coefficient(&x));
        value.as_ref().map(|value| fraction(py, value)).transpose()
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Rational one-form",
            "A reduced rational coefficient times the coordinate differential",
            &[],
        )
    }
}

#[pyclass(frozen, module = "symrs.hep")]
struct LogarithmicTwist(pg::LogarithmicTwist);

#[pymethods]
impl LogarithmicTwist {
    #[new]
    fn new(py: Python<'_>, residues: Vec<(Scalar, Scalar)>) -> PyResult<Self> {
        let residues = residues
            .into_iter()
            .map(|(pole, residue)| Ok((expr_rational(&pole.0)?, expr_rational(&residue.0)?)))
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| pg::LogarithmicTwist::new(residues))
            .map(Self)
            .map_err(symrs_error)
    }
    fn intersection(
        &self,
        py: Python<'_>,
        left: &RationalOneForm,
        right: &RationalOneForm,
    ) -> PyResult<Py<PyAny>> {
        let result = py
            .detach(|| self.0.intersection(&left.0, &right.0))
            .map_err(symrs_error)?;
        fraction(py, &result)
    }
    fn covariant_derivative(
        &self,
        py: Python<'_>,
        numerator: Vec<Scalar>,
        denominator: Vec<Scalar>,
    ) -> PyResult<RationalOneForm> {
        let numerator = polynomial(numerator)?;
        let denominator = polynomial(denominator)?;
        py.detach(|| self.0.covariant_derivative(&numerator, &denominator))
            .map(RationalOneForm)
            .map_err(symrs_error)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Logarithmic twist",
            "Nonresonant rational residues, including the residue at infinity",
            &[],
        )
    }
}

#[pyclass(frozen, module = "symrs.hep")]
struct AffineBetaFibration(pg::AffineBetaFibration);

#[pymethods]
impl AffineBetaFibration {
    #[new]
    fn new(
        py: Python<'_>,
        base: &LogarithmicTwist,
        left: [Scalar; 2],
        right: [Scalar; 2],
        residues: [Scalar; 2],
    ) -> PyResult<Self> {
        let (left, right, residues) = (
            rational_pair(left)?,
            rational_pair(right)?,
            rational_pair(residues)?,
        );
        py.detach(|| pg::AffineBetaFibration::new(base.0.clone(), left, right, residues))
            .map(Self)
            .map_err(symrs_error)
    }
    fn fiber_coordinate(&self, py: Python<'_>, x: Scalar, y: Scalar) -> PyResult<PyExpr> {
        let (x, y) = (rational_function(&x)?, rational_function(&y)?);
        let result = py
            .detach(|| self.0.fiber_coordinate(&x, &y))
            .map_err(symrs_error)?;
        result.to_expr().map(PyExpr::from_expr).map_err(symrs_error)
    }
    fn intersection(
        &self,
        py: Python<'_>,
        left: Vec<Product<'_>>,
        right: Vec<Product<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let left = product_forms(&left);
        let right = product_forms(&right);
        let result = py
            .detach(|| self.0.intersection(&left, &right))
            .map_err(symrs_error)?;
        fraction(py, &result)
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Affine beta fibration",
            "Two moving poles with a normalized fiber coordinate",
            &[],
        )
    }
}

#[pyfunction]
fn product_twisted_intersection(
    py: Python<'_>,
    base: &LogarithmicTwist,
    fiber: &LogarithmicTwist,
    left: Vec<Product<'_>>,
    right: Vec<Product<'_>>,
) -> PyResult<Py<PyAny>> {
    let left = product_forms(&left);
    let right = product_forms(&right);
    let result = py
        .detach(|| pg::product_twisted_intersection(&base.0, &fiber.0, &left, &right))
        .map_err(symrs_error)?;
    fraction(py, &result)
}

fn polynomial(values: Vec<Scalar>) -> PyResult<UniPolynomial> {
    let values = values
        .iter()
        .map(|value| expr_rational(&value.0))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(UniPolynomial::from_coefficients(values))
}

fn product_forms<'a>(
    forms: &'a [Product<'_>],
) -> Vec<(&'a pg::RationalOneForm, &'a pg::RationalOneForm)> {
    forms.iter().map(|(a, b)| (&a.0, &b.0)).collect()
}
