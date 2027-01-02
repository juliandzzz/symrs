//! Certified mixed-integer optimization, min-cost flow and exact transport.

use crate::coerce::{
    Scalar, expr_rational, expr_rational_rows, expr_rationals, fraction, fraction_rows, fractions,
};
use crate::display::html;
use crate::support::symrs_error;
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Signed;
use pyo3::{exceptions::PyValueError, prelude::*};
use symrs::math::solving::ilp::{
    MilpOutcome, MixedIntegerLinearProgram,
    flow::{FlowEdge, FlowNetwork, FlowOptimality},
    total_unimodularity::{self, TotalUnimodularity, TuLimits, TuMethod},
};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyMilpResult>()?;
    module.add_class::<PyMinCostFlowResult>()?;
    module.add_function(wrap_pyfunction!(solve_milp, module)?)?;
    module.add_function(wrap_pyfunction!(is_totally_unimodular, module)?)?;
    module.add_function(wrap_pyfunction!(min_cost_flow, module)?)?;
    module.add_function(wrap_pyfunction!(kantorovich_transport, module)?)?;
    Ok(())
}

#[pyclass(frozen, name = "MilpResult", module = "symrs.solvers")]
struct PyMilpResult(MilpOutcome);

#[pymethods]
impl PyMilpResult {
    #[getter]
    fn status(&self) -> &'static str {
        match self.0 {
            MilpOutcome::Optimal(_) => "optimal",
            MilpOutcome::Infeasible(_) => "infeasible",
            MilpOutcome::Unbounded(_) => "unbounded",
        }
    }
    #[getter]
    fn primal(&self, py: Python<'_>) -> PyResult<Option<Vec<Py<PyAny>>>> {
        if let MilpOutcome::Optimal(result) = &self.0 {
            Ok(Some(fractions(py, &result.primal)?))
        } else {
            Ok(None)
        }
    }
    #[getter]
    fn objective_value(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        if let MilpOutcome::Optimal(result) = &self.0 {
            Ok(Some(fraction(py, &result.objective_value)?))
        } else {
            Ok(None)
        }
    }
    #[getter]
    fn dual_upper_bound(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        if let MilpOutcome::Optimal(result) = &self.0 {
            Ok(Some(fraction(py, &result.dual_upper_bound)?))
        } else {
            Ok(None)
        }
    }
    #[getter]
    fn proof_steps(&self) -> Option<usize> {
        match &self.0 {
            MilpOutcome::Optimal(r) => Some(r.proof.steps().len()),
            MilpOutcome::Infeasible(p) => Some(p.steps().len()),
            MilpOutcome::Unbounded(_) => None,
        }
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Mixed-integer optimization",
            "Exact branch-and-cut outcome",
            &[("Status", self.status().to_owned())],
        )
    }
}

#[pyfunction]
fn solve_milp(
    py: Python<'_>,
    matrix: Vec<Vec<Scalar>>,
    rhs: Vec<Scalar>,
    objective: Vec<Scalar>,
    integer: Vec<bool>,
) -> PyResult<PyMilpResult> {
    let (matrix, rhs, objective) = (
        expr_rational_rows(matrix)?,
        expr_rationals(rhs)?,
        expr_rationals(objective)?,
    );
    py.detach(|| {
        MixedIntegerLinearProgram::new(matrix, rhs, objective, integer).and_then(|p| p.solve())
    })
    .map(PyMilpResult)
    .map_err(symrs_error)
}
#[pyfunction]
fn is_totally_unimodular(py: Python<'_>, matrix: Vec<Vec<BigInt>>) -> PyResult<bool> {
    py.detach(|| {
        total_unimodularity::recognize_total_unimodularity(
            &matrix,
            TuMethod::AllMinors,
            TuLimits::default(),
        )
    })
    .map(|v| matches!(v, TotalUnimodularity::Yes))
    .map_err(symrs_error)
}

#[pyclass(frozen, name = "MinCostFlowResult", module = "symrs.solvers")]
struct PyMinCostFlowResult(FlowOptimality);

#[pymethods]
impl PyMinCostFlowResult {
    #[getter]
    fn cost(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.cost)
    }
    #[getter]
    fn value(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.value)
    }
    #[getter]
    fn cost_lower_bound(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.cost_lower_bound)
    }
    #[getter]
    fn edge_flows(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, &self.0.edge_flows)
    }
    #[getter]
    fn potentials(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, &self.0.potentials)
    }
    #[getter]
    fn source_side(&self) -> Vec<bool> {
        self.0.source_side.clone()
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Minimum-cost maximum flow",
            "Primal flow and reduced-cost certificate",
            &[
                ("Flow value", self.0.value.to_string()),
                ("Cost", self.0.cost.to_string()),
                ("Dual lower bound", self.0.cost_lower_bound.to_string()),
            ],
        )
    }
}

#[pyfunction]
fn min_cost_flow(
    py: Python<'_>,
    vertices: usize,
    source: usize,
    sink: usize,
    edges: Vec<(usize, usize, Scalar, Scalar)>,
) -> PyResult<PyMinCostFlowResult> {
    let edges: Vec<_> = edges
        .into_iter()
        .map(|(from, to, capacity, cost)| {
            Ok(FlowEdge {
                from,
                to,
                capacity: expr_rational(&capacity.0)?,
                cost: expr_rational(&cost.0)?,
            })
        })
        .collect::<PyResult<_>>()?;
    py.detach(|| FlowNetwork::new(vertices, source, sink, edges).and_then(|n| n.solve()))
        .map(PyMinCostFlowResult)
        .map_err(symrs_error)
}
#[pyfunction]
fn kantorovich_transport(
    py: Python<'_>,
    supply: Vec<Scalar>,
    demand: Vec<Scalar>,
    cost: Vec<Vec<Scalar>>,
) -> PyResult<TransportPlan> {
    let supply = expr_rationals(supply)?;
    let demand = expr_rationals(demand)?;
    let cost = expr_rational_rows(cost)?;
    let target: BigRational = supply.iter().sum();
    if supply.is_empty()
        || demand.is_empty()
        || supply.iter().chain(&demand).any(Signed::is_negative)
        || target != demand.iter().sum()
        || cost.len() != supply.len()
        || cost.iter().any(|row| row.len() != demand.len())
    {
        return Err(PyValueError::new_err(
            "transport requires balanced nonnegative marginals and a matching rectangular cost matrix",
        ));
    }
    let (m, n) = (supply.len(), demand.len());
    let solution = py
        .detach(|| {
            let source = m + n;
            let sink = source + 1;
            let shipments = (0..m)
                .flat_map(|i| (0..n).map(move |j| (i, j)))
                .map(|(i, j)| FlowEdge {
                    from: i,
                    to: m + j,
                    capacity: target.clone(),
                    cost: cost[i][j].clone(),
                });
            let inputs = supply
                .into_iter()
                .enumerate()
                .map(|(to, capacity)| FlowEdge {
                    from: source,
                    to,
                    capacity,
                    cost: BigRational::default(),
                });
            let outputs = demand
                .into_iter()
                .enumerate()
                .map(|(j, capacity)| FlowEdge {
                    from: m + j,
                    to: sink,
                    capacity,
                    cost: BigRational::default(),
                });
            FlowNetwork::new(
                sink + 1,
                source,
                sink,
                shipments.chain(inputs).chain(outputs).collect(),
            )
            .and_then(|n| n.solve())
        })
        .map_err(symrs_error)?;
    let plan = solution.edge_flows[..m * n]
        .chunks_exact(n)
        .map(<[_]>::to_vec)
        .collect::<Vec<_>>();
    Ok((fraction_rows(py, &plan)?, fraction(py, &solution.cost)?))
}

type TransportPlan = (Vec<Vec<Py<PyAny>>>, Py<PyAny>);
