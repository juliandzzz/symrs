//! Exact assignments, interventions, and additive abduction in recursive SCMs.

use std::collections::BTreeMap;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyListMethods, PyMapping, PyMappingMethods};
use symrs::{Expr, Symbol};
use symrs_ml::causal::scm::{Assignment, EdgeInterventions, StructuralCausalModel};

use crate::coerce::{Scalar, Variable, variables};
use crate::core::PyExpr;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyStructuralCausalModel>()
}

/// An acyclic model of exact polynomial assignments with explicit variable roles.
#[pyclass(frozen, name = "StructuralCausalModel", module = "symrs.ml.causal")]
struct PyStructuralCausalModel(StructuralCausalModel);

type Values = BTreeMap<String, PyExpr>;

#[pymethods]
impl PyStructuralCausalModel {
    #[new]
    #[pyo3(signature = (equations, exogenous, coefficients=Vec::new()))]
    fn new(
        py: Python<'_>,
        equations: &Bound<'_, PyMapping>,
        exogenous: Vec<Variable>,
        coefficients: Vec<Variable>,
    ) -> PyResult<Self> {
        let equations = read_assignment(equations)?;
        py.detach(|| {
            StructuralCausalModel::new(
                equations,
                variables(exogenous).into_iter().collect(),
                variables(coefficients).into_iter().collect(),
            )
        })
        .map(Self)
        .map_err(symrs_error)
    }

    /// Endogenous parent names, or `None` for an unknown endogenous variable.
    fn parents(&self, target: Variable) -> Option<Vec<String>> {
        self.0.parents(&target.0).map(|parents| {
            parents
                .iter()
                .map(|symbol| symbol.name().to_owned())
                .collect()
        })
    }

    fn evaluate(&self, py: Python<'_>, exogenous: &Bound<'_, PyMapping>) -> PyResult<Values> {
        let exogenous = read_assignment(exogenous)?;
        py.detach(|| self.0.evaluate(&exogenous).map(wrap_assignment))
            .map_err(symrs_error)
    }

    /// Replaces the structural equations for each hard-intervened variable.
    fn intervene(
        &self,
        py: Python<'_>,
        exogenous: &Bound<'_, PyMapping>,
        hard: &Bound<'_, PyMapping>,
    ) -> PyResult<Values> {
        let exogenous = read_assignment(exogenous)?;
        let hard = read_assignment(hard)?;
        py.detach(|| self.0.intervene(&exogenous, &hard).map(wrap_assignment))
            .map_err(symrs_error)
    }

    /// Replaces only the inputs along the specified `(source, target)` edges.
    fn edge_intervene(
        &self,
        py: Python<'_>,
        exogenous: &Bound<'_, PyMapping>,
        edges: &Bound<'_, PyMapping>,
    ) -> PyResult<Values> {
        let exogenous = read_assignment(exogenous)?;
        let edges: EdgeInterventions = parse_assignment(edges, |key| {
            let (source, target) = key.extract::<(Variable, Variable)>()?;
            Ok((source.0, target.0))
        })?;
        py.detach(|| {
            self.0
                .edge_intervene(&exogenous, &edges)
                .map(wrap_assignment)
        })
        .map_err(symrs_error)
    }

    /// Returns factual and intervened assignments at the same exogenous state.
    fn counterfactual(
        &self,
        py: Python<'_>,
        exogenous: &Bound<'_, PyMapping>,
        hard: &Bound<'_, PyMapping>,
    ) -> PyResult<(Values, Values)> {
        let exogenous = read_assignment(exogenous)?;
        let hard = read_assignment(hard)?;
        py.detach(|| {
            self.0
                .counterfactual(&exogenous, &hard)
                .map(|(factual, intervened)| {
                    (wrap_assignment(factual), wrap_assignment(intervened))
                })
        })
        .map_err(symrs_error)
    }

    /// Recovers unique unit-coefficient additive noises from a complete observation.
    fn abduce_additive(&self, py: Python<'_>, observed: &Bound<'_, PyMapping>) -> PyResult<Values> {
        let observed = read_assignment(observed)?;
        py.detach(|| self.0.abduce_additive(&observed).map(wrap_assignment))
            .map_err(symrs_error)
    }

    /// Returns baseline and active responses at the end of one directed path.
    fn path_intervene(
        &self,
        py: Python<'_>,
        exogenous: &Bound<'_, PyMapping>,
        path: Vec<Variable>,
        baseline: Scalar,
        active: Scalar,
    ) -> PyResult<(PyExpr, PyExpr)> {
        let exogenous = read_assignment(exogenous)?;
        let path = variables(path);
        py.detach(|| {
            self.0
                .path_intervene(&exogenous, &path, &baseline.0, &active.0)
        })
        .map(|(baseline, active)| (PyExpr::from_expr(baseline), PyExpr::from_expr(active)))
        .map_err(symrs_error)
    }

    /// Multiplies the affine coefficients along one directed path.
    fn linear_path_coefficient(&self, py: Python<'_>, path: Vec<Variable>) -> PyResult<PyExpr> {
        py.detach(|| self.0.linear_path_coefficient(&variables(path)))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
}

fn read_assignment(values: &Bound<'_, PyMapping>) -> PyResult<Assignment> {
    parse_assignment(values, PyExpr::coerce_symbol)
}

fn parse_assignment<'py, K: Ord>(
    values: &Bound<'py, PyMapping>,
    key: impl Fn(&Bound<'py, PyAny>) -> PyResult<K>,
) -> PyResult<BTreeMap<K, Expr>> {
    let mut assignment = BTreeMap::new();
    for item in values.items()?.iter() {
        let (target, value) = item.extract::<(Bound<'py, PyAny>, Scalar)>()?;
        if assignment.insert(key(&target)?, value.0).is_some() {
            return Err(PyValueError::new_err(
                "duplicate target after symbol coercion",
            ));
        }
    }
    Ok(assignment)
}

fn wrap_assignment(values: BTreeMap<Symbol, Expr>) -> Values {
    values
        .into_iter()
        .map(|(key, value)| (key.name().to_owned(), PyExpr::from_expr(value)))
        .collect()
}
