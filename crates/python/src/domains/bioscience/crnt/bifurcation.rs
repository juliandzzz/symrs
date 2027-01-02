//! Exact equilibrium fibers, fold regions, and spectral Hopf analysis.

use std::collections::{BTreeMap, BTreeSet};

use pyo3::prelude::*;
use symrs::math::SymbolicMatrixLimits;
use symrs::real_geometry::{CadLimits, formula::RealFormula};
use symrs::{Polynomial, RealAlgebraic, Symbol, SymbolicExprMatrix};
use symrs_crnt::{bifurcation as native, dynamics};

use super::{ReactionNetwork, rational_point};
use crate::coerce::{Rows, Scalar, Variable, expressions, matrix_rows, scalars};
use crate::core::{
    PyExpr,
    latex::{inline_math, latex},
};
use crate::display::html;
use crate::math::real_geometry::{PyRealAlgebraic, PyRealDecision, PyRealFormula};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<HurwitzAnalysis>()?;
    module.add_class::<BifurcationRegion>()?;
    module.add_class::<BifurcationWitness>()?;
    module.add_class::<PositiveSteadyStates>()?;
    module.add_function(wrap_pyfunction!(multistationarity_region, module)?)?;
    module.add_function(wrap_pyfunction!(saddle_node_region, module)?)?;
    module.add_function(wrap_pyfunction!(spectral_hopf_region, module)?)?;
    module.add_function(wrap_pyfunction!(positive_steady_states, module)?)
}

#[pymethods]
impl ReactionNetwork {
    /// Full mass-action Jacobian; rows and columns both follow species order.
    fn jacobian(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| matrix_rows(&self.as_native().jacobian().map_err(symrs_error)?))
    }

    fn reduced_jacobian(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| {
            matrix_rows(
                &dynamics::reduced_jacobian(self.as_native(), SymbolicMatrixLimits::default())
                    .map_err(symrs_error)?,
            )
        })
    }

    /// Decide whether a positive compatibility class has distinct positive equilibria
    /// at the same rates. Symbolic rates are existentially quantified over positive values.
    fn decide_multistationarity(&self, py: Python<'_>) -> PyResult<PyRealDecision> {
        py.detach(|| {
            self.as_native()
                .decide_multistationarity()
                .map(PyRealDecision::from)
                .map_err(symrs_error)
        })
    }

    /// Count distinct positive steady states of a single-species network with
    /// rational rates. Zero roots and multiplicities are excluded.
    fn count_positive_steady_states(&self, py: Python<'_>) -> PyResult<usize> {
        py.detach(|| {
            self.as_native()
                .steady_state_system()
                .map_err(symrs_error)?
                .count_positive_steady_states(CadLimits::default())
                .map_err(symrs_error)
        })
    }

    #[pyo3(signature = (lambda_=None))]
    fn hurwitz_hopf_analysis(
        &self,
        py: Python<'_>,
        lambda_: Option<Variable>,
    ) -> PyResult<HurwitzAnalysis> {
        py.detach(|| {
            let limits = SymbolicMatrixLimits::default();
            let jacobian =
                dynamics::reduced_jacobian(self.as_native(), limits).map_err(symrs_error)?;
            let lambda = lambda_
                .map(|x| x.0)
                .unwrap_or_else(|| fresh_spectral_symbol(&jacobian));
            dynamics::HurwitzAnalysis::from_jacobian(&jacobian, &lambda, limits)
                .map(HurwitzAnalysis)
                .map_err(symrs_error)
        })
    }

    /// Find a parameter region with at least two distinct positive equilibria in one class.
    #[pyo3(signature = (totals=Vec::new()))]
    fn multistationarity_region(
        &self,
        py: Python<'_>,
        totals: Vec<Scalar>,
    ) -> PyResult<BifurcationRegion> {
        multistationarity_region(py, self, totals)
    }

    /// Find simple equilibrium folds along a chosen rate, at fixed class totals.
    #[pyo3(signature = (varying_rate, totals=Vec::new()))]
    fn saddle_node_region(
        &self,
        py: Python<'_>,
        varying_rate: Variable,
        totals: Vec<Scalar>,
    ) -> PyResult<BifurcationRegion> {
        saddle_node_region(py, self, varying_rate, totals)
    }

    /// Find the locus of a simple imaginary pair with all other eigenvalues stable.
    #[pyo3(signature = (totals=Vec::new()))]
    fn spectral_hopf_region(
        &self,
        py: Python<'_>,
        totals: Vec<Scalar>,
    ) -> PyResult<BifurcationRegion> {
        spectral_hopf_region(py, self, totals)
    }

    /// Count and isolate positive equilibria at a complete exact parameter assignment.
    #[pyo3(signature = (parameters=None, totals=Vec::new()))]
    fn positive_steady_states(
        &self,
        py: Python<'_>,
        parameters: Option<BTreeMap<String, Scalar>>,
        totals: Vec<Scalar>,
    ) -> PyResult<PositiveSteadyStates> {
        positive_steady_states(py, self, parameters, totals)
    }
}

/// Find a parameter region with at least two distinct positive equilibria in one class.
#[pyfunction(signature = (network, totals=Vec::new()))]
fn multistationarity_region(
    py: Python<'_>,
    network: &ReactionNetwork,
    totals: Vec<Scalar>,
) -> PyResult<BifurcationRegion> {
    py.detach(|| {
        native::multistationarity_region(
            network.as_native(),
            &scalars(totals),
            native::BifurcationLimits::default(),
        )
        .map(|inner| BifurcationRegion {
            inner,
            kind: "multistationarity",
        })
        .map_err(symrs_error)
    })
}

/// Find simple equilibrium folds along a chosen rate, at fixed class totals.
#[pyfunction(signature = (network, varying_rate, totals=Vec::new()))]
fn saddle_node_region(
    py: Python<'_>,
    network: &ReactionNetwork,
    varying_rate: Variable,
    totals: Vec<Scalar>,
) -> PyResult<BifurcationRegion> {
    py.detach(|| {
        native::saddle_node_region(
            network.as_native(),
            &scalars(totals),
            &varying_rate.0,
            native::BifurcationLimits::default(),
        )
        .map(|inner| BifurcationRegion {
            inner,
            kind: "saddle_node",
        })
        .map_err(symrs_error)
    })
}

/// Find the locus of a simple imaginary pair with all other eigenvalues stable.
#[pyfunction(signature = (network, totals=Vec::new()))]
fn spectral_hopf_region(
    py: Python<'_>,
    network: &ReactionNetwork,
    totals: Vec<Scalar>,
) -> PyResult<BifurcationRegion> {
    py.detach(|| {
        native::spectral_hopf_region(
            network.as_native(),
            &scalars(totals),
            native::BifurcationLimits::default(),
        )
        .map(|inner| BifurcationRegion {
            inner,
            kind: "spectral_hopf",
        })
        .map_err(symrs_error)
    })
}

/// Count and isolate positive equilibria at a complete exact parameter assignment.
#[pyfunction(signature = (network, parameters=None, totals=Vec::new()))]
fn positive_steady_states(
    py: Python<'_>,
    network: &ReactionNetwork,
    parameters: Option<BTreeMap<String, Scalar>>,
    totals: Vec<Scalar>,
) -> PyResult<PositiveSteadyStates> {
    py.detach(|| {
        native::positive_steady_states(
            network.as_native(),
            &scalars(totals),
            &rational_point(parameters.unwrap_or_default())?,
            native::BifurcationLimits::default(),
        )
        .map(PositiveSteadyStates)
        .map_err(symrs_error)
    })
}

/// An exact existential projection onto rates and supplied symbolic class totals.
#[pyclass(frozen, module = "symrs.crnt")]
struct BifurcationRegion {
    inner: native::BifurcationRegion,
    kind: &'static str,
}

#[pymethods]
impl BifurcationRegion {
    #[getter]
    fn kind(&self) -> &'static str {
        self.kind
    }

    #[getter]
    fn parameters(&self) -> Vec<String> {
        self.inner
            .parameters()
            .map(|name| name.name().to_owned())
            .collect()
    }

    #[getter]
    fn lifted_locus(&self, py: Python<'_>) -> PyRealFormula {
        py.detach(|| self.inner.lifted_locus().clone().into())
    }

    #[getter]
    fn predicate(&self, py: Python<'_>) -> PyRealFormula {
        py.detach(|| self.inner.predicate().into())
    }

    /// Eliminate any remaining state quantifiers.
    fn quantifier_free(&self, py: Python<'_>) -> PyResult<PyRealFormula> {
        py.detach(|| {
            self.inner
                .quantifier_free(CadLimits::default())
                .map(Into::into)
                .map_err(symrs_error)
        })
    }

    /// Sample the joint parameter and state locus; None proves emptiness.
    fn witness(&self, py: Python<'_>) -> PyResult<Option<BifurcationWitness>> {
        py.detach(|| {
            self.inner
                .witness(CadLimits::default())
                .map(|value| value.map(BifurcationWitness))
                .map_err(symrs_error)
        })
    }

    /// Test membership and sample the positive state locus at rational parameters.
    fn witness_at(
        &self,
        py: Python<'_>,
        parameters: BTreeMap<String, Scalar>,
    ) -> PyResult<Option<BifurcationWitness>> {
        py.detach(|| {
            self.inner
                .witness_at(&rational_point(parameters)?, CadLimits::default())
                .map(|value| value.map(BifurcationWitness))
                .map_err(symrs_error)
        })
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Bifurcation region",
            "Exact semialgebraic parameter locus",
            &[
                ("Kind", self.kind.to_owned()),
                ("Parameters", self.parameters().join(", ")),
            ],
        )
    }
}

/// Exact algebraic sample of a bifurcation region in original species coordinates.
#[pyclass(frozen, module = "symrs.crnt")]
struct BifurcationWitness(native::BifurcationWitness);

#[pymethods]
impl BifurcationWitness {
    #[getter]
    fn parameters(&self) -> AlgebraicCoordinates {
        algebraic_coordinates(&self.0.parameters)
    }

    #[getter]
    fn states(&self, py: Python<'_>) -> Vec<AlgebraicCoordinates> {
        py.detach(|| self.0.states.iter().map(algebraic_coordinates).collect())
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let states = &self.0.states;
            let card = html::card(
                "Bifurcation witness",
                "Exact algebraic sample",
                &[("States", states.len().to_string())],
            );
            let rows =
                sample_rows("Parameters".to_owned(), &self.0.parameters)
                    .chain(states.iter().enumerate().flat_map(|(i, point)| {
                        sample_rows(format!("Equilibrium {}", i + 1), point)
                    }))
                    .collect::<Vec<_>>();
            format!(
                "{card}{}",
                html::table(&["Sample", "Coordinate", "Value"], &rows)
            )
        })
    }
}

/// Complete finite positive steady-state fiber, or an exact sample of a continuum.
#[pyclass(frozen, module = "symrs.crnt")]
struct PositiveSteadyStates(native::PositiveSteadyStates);

#[pymethods]
impl PositiveSteadyStates {
    #[getter]
    fn count(&self) -> Option<usize> {
        match &self.0 {
            native::PositiveSteadyStates::Finite(states) => Some(states.len()),
            native::PositiveSteadyStates::Infinite { .. } => None,
        }
    }

    #[getter]
    fn states(&self, py: Python<'_>) -> Option<Vec<AlgebraicCoordinates>> {
        py.detach(|| match &self.0 {
            native::PositiveSteadyStates::Finite(states) => {
                Some(states.iter().map(algebraic_coordinates).collect())
            }
            native::PositiveSteadyStates::Infinite { .. } => None,
        })
    }

    #[getter]
    fn sample(&self) -> Option<AlgebraicCoordinates> {
        match &self.0 {
            native::PositiveSteadyStates::Finite(_) => None,
            native::PositiveSteadyStates::Infinite { sample } => {
                Some(algebraic_coordinates(sample))
            }
        }
    }

    fn _repr_html_(&self) -> String {
        let count = self
            .count()
            .map_or_else(|| "Infinite".to_owned(), |count| count.to_string());
        html::card(
            "Positive steady states",
            "Exact positive equilibrium fiber",
            &[("Count", count)],
        )
    }
}

/// Characteristic polynomials and Hurwitz determinants on the stoichiometric subspace.
#[pyclass(frozen, module = "symrs.crnt")]
struct HurwitzAnalysis(dynamics::HurwitzAnalysis);

#[pymethods]
impl HurwitzAnalysis {
    #[getter]
    fn characteristic_polynomial(&self) -> PyExpr {
        PyExpr::from_expr(self.0.characteristic_polynomial().to_expr())
    }

    #[getter]
    fn coefficients(&self) -> Vec<PyExpr> {
        expressions(self.0.coefficients().map(Polynomial::to_expr))
    }

    #[getter]
    fn determinants(&self) -> Vec<PyExpr> {
        expressions(self.0.determinants().map(Polynomial::to_expr))
    }

    /// Checks the spectral conditions, not nonlinear nondegeneracy or transversality.
    fn is_spectral_hopf(&self, py: Python<'_>, point: BTreeMap<String, Scalar>) -> PyResult<bool> {
        py.detach(|| {
            let formula: RealFormula = self.0.spectral_hopf_conditions().map_err(symrs_error)?;
            let point = rational_point(point)?
                .into_iter()
                .map(|(name, value)| {
                    RealAlgebraic::from_rational(value)
                        .map(|value| (name, value))
                        .map_err(symrs_error)
                })
                .collect::<PyResult<Vec<_>>>()?;
            formula
                .evaluate(&point, CadLimits::default())
                .map_err(symrs_error)
        })
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| inline_math(&latex(&self.0.characteristic_polynomial().to_expr())))
    }
}

/// Species or parameters keyed by their original names.
type AlgebraicCoordinates = BTreeMap<String, PyRealAlgebraic>;

fn algebraic_coordinates(point: &native::EquilibriumPoint) -> AlgebraicCoordinates {
    point
        .iter()
        .map(|(name, value)| (name.name().to_owned(), value.clone().into()))
        .collect()
}

fn sample_rows(
    label: String,
    point: &native::EquilibriumPoint,
) -> impl Iterator<Item = Vec<String>> + '_ {
    point
        .iter()
        .map(move |(name, value)| vec![label.clone(), name.name().to_owned(), value.to_string()])
}

/// `lambda` when it is fresh, otherwise the first unused `s`, `s_`, ... name.
fn fresh_spectral_symbol(jacobian: &SymbolicExprMatrix) -> Symbol {
    let used: BTreeSet<_> = jacobian
        .iter_stored()
        .flat_map(|(_, _, entry)| entry.free_symbols_iter().cloned())
        .collect();
    let preferred = Symbol::new("lambda");
    if !used.contains(&preferred) {
        return preferred;
    }
    let mut name = String::from("s");
    while used.contains(&Symbol::new(&name)) {
        name.push('_');
    }
    Symbol::new(name)
}
