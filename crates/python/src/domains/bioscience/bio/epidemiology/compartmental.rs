use std::collections::{BTreeMap, btree_map::Entry};

use num_rational::BigRational;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::sync::critical_section::with_critical_section;
use pyo3::types::PyDict;
use symrs::Symbol;
use symrs_bio::epidemiology::compartmental::{
    SeirRates, seir as native_seir, sir as native_sir, sis as native_sis,
};
use symrs_bio::epidemiology::{
    BackwardBifurcation, CompartmentalModel, DiseaseFreeLinearization, PerronRoot,
};

use crate::coerce::{
    Rows, Scalar, Variable, expressions, guarded_matrix_rows, rational, scalars, variables,
};
use crate::core::PyExpr;
use crate::math::real_geometry::{PyRealAlgebraic, PyRealFormula};
use crate::support::symrs_error;

use super::equilibrium::PyEquilibrium;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyCompartmentalModel>()?;
    module.add_class::<PyDiseaseFreeLinearization>()?;
    module.add_class::<PyPerronRoot>()?;
    module.add_class::<PyBackwardBifurcation>()?;
    module.add_class::<PySeirRates>()?;
    module.add_function(wrap_pyfunction!(sis, module)?)?;
    module.add_function(wrap_pyfunction!(sir, module)?)?;
    module.add_function(wrap_pyfunction!(seir, module)?)
}

/// An autonomous field with an explicit split of the infected block into new
/// infections minus net transitions.
#[pyclass(frozen, name = "CompartmentalModel", module = "symrs.bio.epidemiology")]
struct PyCompartmentalModel(CompartmentalModel);

#[pymethods]
impl PyCompartmentalModel {
    #[new]
    fn new(
        py: Python<'_>,
        uninfected: Vec<Variable>,
        infected: Vec<Variable>,
        uninfected_field: Vec<Scalar>,
        new_infections: Vec<Scalar>,
        net_transitions: Vec<Scalar>,
    ) -> PyResult<Self> {
        py.detach(|| {
            CompartmentalModel::new(
                &variables(uninfected),
                &variables(infected),
                &scalars(uninfected_field),
                &scalars(new_infections),
                &scalars(net_transitions),
            )
        })
        .map(Self)
        .map_err(symrs_error)
    }

    #[getter]
    fn states(&self) -> Vec<String> {
        self.0
            .states()
            .iter()
            .map(|state| state.name().to_owned())
            .collect()
    }

    #[getter]
    fn field(&self) -> Vec<PyExpr> {
        expressions(self.0.field().iter().cloned())
    }

    /// Return a new model with the additional equilibrium constraints.
    fn with_nonnegative_constraints(&self, py: Python<'_>, conditions: Vec<Scalar>) -> Self {
        py.detach(|| {
            Self(
                self.0
                    .clone()
                    .with_nonnegative_constraints(scalars(conditions)),
            )
        })
    }

    fn disease_free(
        &self,
        py: Python<'_>,
        uninfected_point: Vec<Scalar>,
    ) -> PyResult<PyDiseaseFreeLinearization> {
        py.detach(|| self.0.disease_free(&scalars(uninfected_point)))
            .map(PyDiseaseFreeLinearization)
            .map_err(symrs_error)
    }

    fn endemic(&self, py: Python<'_>, point: Vec<Scalar>) -> PyResult<PyEquilibrium> {
        py.detach(|| self.0.endemic(&scalars(point)))
            .map(PyEquilibrium::from)
            .map_err(symrs_error)
    }

    /// An exact semialgebraic set, not an enumeration of equilibria.
    fn endemic_locus(&self, py: Python<'_>) -> PyResult<PyRealFormula> {
        py.detach(|| self.0.endemic_locus().map(PyRealFormula::from))
            .map_err(symrs_error)
    }

    fn subthreshold_coexistence_region(
        &self,
        py: Python<'_>,
        uninfected_point: Vec<Scalar>,
        endemic_point: Vec<Scalar>,
    ) -> PyResult<PyRealFormula> {
        py.detach(|| {
            self.0
                .subthreshold_coexistence_region(
                    &scalars(uninfected_point),
                    &scalars(endemic_point),
                )
                .map(PyRealFormula::from)
        })
        .map_err(symrs_error)
    }

    fn backward_bifurcation(
        &self,
        py: Python<'_>,
        uninfected_path: Vec<Scalar>,
        parameter: Variable,
        critical: Scalar,
        right: Vec<Scalar>,
        left: Vec<Scalar>,
    ) -> PyResult<PyBackwardBifurcation> {
        py.detach(|| {
            self.0.backward_bifurcation(
                &scalars(uninfected_path),
                &parameter.0,
                &critical.0,
                &scalars(right),
                &scalars(left),
            )
        })
        .map(PyBackwardBifurcation)
        .map_err(symrs_error)
    }
}

/// A disease-free equilibrium and the exact next-generation construction.
#[pyclass(
    frozen,
    name = "DiseaseFreeLinearization",
    module = "symrs.bio.epidemiology"
)]
struct PyDiseaseFreeLinearization(DiseaseFreeLinearization);

#[pymethods]
impl PyDiseaseFreeLinearization {
    #[getter]
    fn equilibrium(&self, py: Python<'_>) -> PyEquilibrium {
        py.detach(|| PyEquilibrium::from(self.0.equilibrium().clone()))
    }

    #[getter]
    fn infection_jacobian(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| guarded_matrix_rows(self.0.infection_jacobian()))
    }

    #[getter]
    fn transition_jacobian(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| guarded_matrix_rows(self.0.transition_jacobian()))
    }

    #[getter]
    fn next_generation_matrix(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| guarded_matrix_rows(self.0.next_generation_matrix()))
    }

    #[getter]
    fn admissibility(&self, py: Python<'_>) -> PyRealFormula {
        py.detach(|| self.0.admissibility().clone().into())
    }

    fn characteristic_polynomial(&self, py: Python<'_>, variable: Variable) -> PyResult<PyExpr> {
        py.detach(|| self.0.characteristic_polynomial(&variable.0))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn perron_root_relation(&self, py: Python<'_>, variable: Variable) -> PyResult<PyRealFormula> {
        py.detach(|| {
            self.0
                .perron_root_relation(&variable.0)
                .map(PyRealFormula::from)
        })
        .map_err(symrs_error)
    }

    /// Isolate the Perron root at a complete exact rational sample.
    fn reproduction_number_at(
        &self,
        py: Python<'_>,
        sample: &Bound<'_, PyDict>,
    ) -> PyResult<PyPerronRoot> {
        let sample = rational_sample(sample)?;
        py.detach(|| self.0.reproduction_number_at(&sample))
            .map(PyPerronRoot)
            .map_err(symrs_error)
    }
}

/// A certified algebraic root and its algebraic multiplicity.
#[pyclass(frozen, name = "PerronRoot", module = "symrs.bio.epidemiology")]
struct PyPerronRoot(PerronRoot);

#[pymethods]
impl PyPerronRoot {
    #[getter]
    fn value(&self, py: Python<'_>) -> PyRealAlgebraic {
        py.detach(|| self.0.value().clone().into())
    }

    #[getter]
    fn multiplicity(&self) -> usize {
        self.0.multiplicity()
    }
}

/// Sufficient conditions for a local backward transcritical branch, not bistability.
#[pyclass(
    frozen,
    name = "BackwardBifurcation",
    module = "symrs.bio.epidemiology"
)]
struct PyBackwardBifurcation(BackwardBifurcation);

#[pymethods]
impl PyBackwardBifurcation {
    #[getter]
    fn crossing(&self) -> PyExpr {
        PyExpr::from_expr(self.0.crossing().clone())
    }

    #[getter]
    fn curvature(&self) -> PyExpr {
        PyExpr::from_expr(self.0.curvature().clone())
    }

    #[getter]
    fn region(&self, py: Python<'_>) -> PyRealFormula {
        py.detach(|| self.0.region().clone().into())
    }
}

/// Exact rates of the normalized SEIR model.
#[pyclass(frozen, name = "SeirRates", module = "symrs.bio.epidemiology")]
struct PySeirRates(SeirRates);

#[pymethods]
impl PySeirRates {
    #[new]
    fn new(contact: Scalar, progression: Scalar, recovery: Scalar, turnover: Scalar) -> Self {
        Self(SeirRates {
            contact: contact.0,
            progression: progression.0,
            recovery: recovery.0,
            turnover: turnover.0,
        })
    }

    #[getter]
    fn contact(&self) -> PyExpr {
        PyExpr::from_expr(self.0.contact.clone())
    }

    #[getter]
    fn progression(&self) -> PyExpr {
        PyExpr::from_expr(self.0.progression.clone())
    }

    #[getter]
    fn recovery(&self) -> PyExpr {
        PyExpr::from_expr(self.0.recovery.clone())
    }

    #[getter]
    fn turnover(&self) -> PyExpr {
        PyExpr::from_expr(self.0.turnover.clone())
    }
}

/// Closed normalized SIS dynamics with one independent state.
#[pyfunction]
fn sis(
    py: Python<'_>,
    infected: Variable,
    contact: Scalar,
    recovery: Scalar,
) -> PyResult<PyCompartmentalModel> {
    py.detach(|| native_sis(&infected.0, &contact.0, &recovery.0))
        .map(PyCompartmentalModel)
        .map_err(symrs_error)
}

/// Normalized SIR with balanced turnover, ordered `(recovered, infected)`.
#[pyfunction]
fn sir(
    py: Python<'_>,
    recovered: Variable,
    infected: Variable,
    contact: Scalar,
    recovery: Scalar,
    turnover: Scalar,
) -> PyResult<PyCompartmentalModel> {
    py.detach(|| {
        native_sir(
            &recovered.0,
            &infected.0,
            &contact.0,
            &recovery.0,
            &turnover.0,
        )
    })
    .map(PyCompartmentalModel)
    .map_err(symrs_error)
}

/// Normalized SEIR with balanced turnover, ordered `(recovered, exposed, infected)`.
#[pyfunction]
fn seir(
    py: Python<'_>,
    recovered: Variable,
    exposed: Variable,
    infected: Variable,
    rates: &PySeirRates,
) -> PyResult<PyCompartmentalModel> {
    py.detach(|| native_seir(&recovered.0, &exposed.0, &infected.0, &rates.0))
        .map(PyCompartmentalModel)
        .map_err(symrs_error)
}

fn rational_sample(sample: &Bound<'_, PyDict>) -> PyResult<BTreeMap<Symbol, BigRational>> {
    // Extracting a Fraction-like value can run Python code that mutates the input.
    let entries = with_critical_section(sample.as_any(), || sample.iter().collect::<Vec<_>>());
    let mut sample = BTreeMap::new();
    for (name, value) in entries {
        match sample.entry(name.extract::<Variable>()?.0) {
            Entry::Vacant(slot) => {
                slot.insert(rational(&value)?);
            }
            Entry::Occupied(slot) => {
                return Err(PyValueError::new_err(format!(
                    "duplicate sample coordinate {}",
                    slot.key().name()
                )));
            }
        }
    }
    Ok(sample)
}
