//! Checked integer matrices, sparse solver reports and certificate exchange.

use num_bigint::BigInt;
use pyo3::prelude::*;
use symrs::io::interop::{self, SolverProblem};
use symrs_verify::certificates::ProofWitness;

use crate::support::symrs_error;

type Matrix = Vec<Vec<BigInt>>;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(export_fplll, module)?)?;
    module.add_function(wrap_pyfunction!(parse_fplll, module)?)?;
    module.add_function(wrap_pyfunction!(export_normaliz, module)?)?;
    module.add_function(wrap_pyfunction!(parse_normaliz, module)?)?;
    module.add_function(wrap_pyfunction!(export_polymake, module)?)?;
    module.add_function(wrap_pyfunction!(parse_polymake, module)?)?;
    module.add_function(wrap_pyfunction!(_solver_problem, module)?)?;
    module.add_function(wrap_pyfunction!(_solver_solution, module)?)?;
    module.add_function(wrap_pyfunction!(_proof_witness, module)?)?;
    module.add_function(wrap_pyfunction!(_proof_lean4, module)?)?;
    Ok(())
}

#[pyfunction]
fn export_fplll(py: Python<'_>, rows: Matrix) -> PyResult<String> {
    py.detach(|| interop::export_fplll(&rows))
        .map_err(symrs_error)
}

#[pyfunction]
fn parse_fplll(py: Python<'_>, text: &str) -> PyResult<Matrix> {
    py.detach(|| interop::parse_fplll(text))
        .map_err(symrs_error)
}

#[pyfunction]
fn export_normaliz(py: Python<'_>, kind: &str, rows: Matrix) -> PyResult<String> {
    py.detach(|| interop::export_normaliz(kind, &rows))
        .map_err(symrs_error)
}

#[pyfunction]
fn parse_normaliz(py: Python<'_>, text: &str) -> PyResult<(String, Matrix)> {
    py.detach(|| interop::parse_normaliz(text))
        .map_err(symrs_error)
}

#[pyfunction]
fn export_polymake(py: Python<'_>, kind: &str, rows: Matrix) -> PyResult<String> {
    py.detach(|| interop::export_polymake(kind, &rows))
        .map_err(symrs_error)
}

#[pyfunction]
fn parse_polymake(py: Python<'_>, text: &str) -> PyResult<(String, Matrix)> {
    py.detach(|| interop::parse_polymake(text))
        .map_err(symrs_error)
}

#[pyfunction]
fn _solver_problem(py: Python<'_>, text: &str) -> PyResult<String> {
    py.detach(|| SolverProblem::from_json(text)?.to_json())
        .map_err(symrs_error)
}

#[pyfunction]
fn _solver_solution(py: Python<'_>, problem: &str, text: &str) -> PyResult<String> {
    py.detach(|| {
        SolverProblem::from_json(problem)?
            .parse_solution(text)?
            .to_json()
    })
    .map_err(symrs_error)
}

#[pyfunction]
fn _proof_witness(py: Python<'_>, text: &str) -> PyResult<String> {
    py.detach(|| ProofWitness::from_json(text)?.to_json())
        .map_err(symrs_error)
}

#[pyfunction]
fn _proof_lean4(py: Python<'_>, text: &str) -> PyResult<String> {
    py.detach(|| ProofWitness::from_json(text)?.to_lean4())
        .map_err(symrs_error)
}
