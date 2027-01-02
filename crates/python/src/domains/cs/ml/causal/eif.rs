//! Exact finite-support efficient influence functions and AIPW scores.

use std::collections::BTreeMap;

use num_rational::BigRational;
use pyo3::prelude::*;
use pyo3::types::{PyListMethods, PyMapping, PyMappingMethods};
use symrs_ml::causal::eif::{self, AipwNuisance, AteAtom, AteLaw};

use crate::coerce::{Scalar, Variable, expressions, fraction, rational, variables};
use crate::core::PyExpr;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyAteAtom>()?;
    module.add_class::<PyAipwNuisance>()?;
    module.add_class::<PyAteLaw>()?;
    module.add_function(wrap_pyfunction!(finite_support_eif, module)?)?;
    module.add_function(wrap_pyfunction!(aipw_score, module)?)
}

/// One atom `(stratum, treated, outcome)` and its exact mass.
#[pyclass(eq, frozen, name = "AteAtom", module = "symrs.ml.causal")]
#[derive(PartialEq)]
struct PyAteAtom(AteAtom);

#[pymethods]
impl PyAteAtom {
    #[new]
    fn new(
        stratum: usize,
        treated: bool,
        outcome: &Bound<'_, PyAny>,
        mass: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self(AteAtom {
            stratum,
            treated,
            outcome: rational(outcome)?,
            mass: rational(mass)?,
        }))
    }

    #[getter]
    fn stratum(&self) -> usize {
        self.0.stratum
    }

    #[getter]
    fn treated(&self) -> bool {
        self.0.treated
    }

    #[getter]
    fn outcome(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.outcome)
    }

    #[getter]
    fn mass(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.mass)
    }
}

/// Exact propensity and conditional control and treated means in one stratum.
#[pyclass(eq, frozen, name = "AipwNuisance", module = "symrs.ml.causal")]
#[derive(PartialEq)]
struct PyAipwNuisance(AipwNuisance<BigRational>);

#[pymethods]
impl PyAipwNuisance {
    #[new]
    fn new(
        propensity: &Bound<'_, PyAny>,
        control_mean: &Bound<'_, PyAny>,
        treated_mean: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self(AipwNuisance {
            propensity: rational(propensity)?,
            control_mean: rational(control_mean)?,
            treated_mean: rational(treated_mean)?,
        }))
    }

    #[getter]
    fn propensity(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.propensity)
    }

    #[getter]
    fn control_mean(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.control_mean)
    }

    #[getter]
    fn treated_mean(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.treated_mean)
    }
}

/// A normalized finite observational law with treatment overlap in every stratum.
#[pyclass(eq, frozen, name = "AteLaw", module = "symrs.ml.causal")]
#[derive(PartialEq)]
struct PyAteLaw(AteLaw);

#[pymethods]
impl PyAteLaw {
    #[new]
    fn new(py: Python<'_>, atoms: Vec<PyRef<'_, PyAteAtom>>) -> PyResult<Self> {
        let atoms = atoms.into_iter().map(|atom| atom.0.clone()).collect();
        py.detach(|| AteLaw::new(atoms))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Returns the standardized exact outcome contrast.
    fn ate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let target = py.detach(|| self.0.ate());
        fraction(py, &target)
    }

    fn true_nuisances(&self, py: Python<'_>) -> BTreeMap<usize, PyAipwNuisance> {
        py.detach(|| {
            self.0
                .true_nuisances()
                .into_iter()
                .map(|(s, n)| (s, PyAipwNuisance(n)))
                .collect()
        })
    }

    /// Returns the adjusted ATE influence function in atom order.
    fn efficient_influence(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        py.detach(|| self.0.efficient_influence().map(expressions))
            .map_err(symrs_error)
    }

    /// Differentiates the population AIPW moment along per-stratum
    /// `(propensity, control mean, treated mean)` nuisance directions.
    fn aipw_nuisance_derivative(
        &self,
        py: Python<'_>,
        direction: &Bound<'_, PyMapping>,
    ) -> PyResult<PyExpr> {
        let direction = direction
            .items()?
            .iter()
            .map(|item| {
                let (stratum, (e, m0, m1)) = item.extract::<(usize, (Scalar, Scalar, Scalar))>()?;
                Ok((
                    stratum,
                    AipwNuisance {
                        propensity: e.0,
                        control_mean: m0.0,
                        treated_mean: m1.0,
                    },
                ))
            })
            .collect::<PyResult<_>>()?;
        py.detach(|| self.0.aipw_nuisance_derivative(&direction))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
}

/// Differentiates the functional along each point-contamination path.
#[pyfunction]
fn finite_support_eif(
    py: Python<'_>,
    functional: Scalar,
    mass_symbols: Vec<Variable>,
) -> PyResult<Vec<PyExpr>> {
    py.detach(|| eif::finite_support_eif(&functional.0, &variables(mass_symbols)).map(expressions))
        .map_err(symrs_error)
}

/// Returns the centered augmented inverse-probability weighted score.
#[pyfunction]
fn aipw_score(
    py: Python<'_>,
    treated: bool,
    outcome: &Bound<'_, PyAny>,
    nuisance: &PyAipwNuisance,
    target: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    let (outcome, target) = (rational(outcome)?, rational(target)?);
    py.detach(|| eif::aipw_score(treated, &outcome, &nuisance.0, &target))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}
