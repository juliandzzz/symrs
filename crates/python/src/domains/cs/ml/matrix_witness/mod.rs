//! Native bindings for checked rational witnesses of small matrix constraints.

use std::collections::BTreeMap;

use num_rational::BigRational;
use pyo3::{exceptions::PyRuntimeError, prelude::*};
use symrs::{Expr, real_geometry::CadLimits};
use symrs_ml::matrix_calc::witness::{
    MatrixWitnessConstraint, MatrixWitnessError, find_matrix_witness as search,
};
use symrs_verify::smt::{RelationOp, SmtFormula, SmtLimits};

use crate::{
    algebra::matrix::PyMatrix, coerce::Scalar, display::html::card,
    math::real_geometry::PyRealFormula, support::symrs_error,
};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMatrixWitnessConstraint>()?;
    m.add_function(wrap_pyfunction!(find_matrix_witness, m)?)
}

/// An exact rank, principal-minor, or operator-norm constraint for a matrix template.
#[pyclass(
    frozen,
    name = "MatrixWitnessConstraint",
    module = "symrs.ml.matrix_calc"
)]
struct PyMatrixWitnessConstraint(MatrixWitnessConstraint);

#[pymethods]
impl PyMatrixWitnessConstraint {
    #[staticmethod]
    fn rank(matrix: &PyMatrix, rank: usize) -> Self {
        Self(MatrixWitnessConstraint::rank(
            matrix.symbolic().clone(),
            rank,
        ))
    }

    #[staticmethod]
    #[pyo3(signature = (matrix, indices, relation, bound=Scalar(Expr::integer(0))), text_signature = "(matrix, indices, relation, bound=0)")]
    fn principal_minor(
        matrix: &PyMatrix,
        indices: Vec<usize>,
        relation: &str,
        bound: Scalar,
    ) -> PyResult<Self> {
        MatrixWitnessConstraint::principal_minor(
            matrix.symbolic().clone(),
            indices,
            relation_op(relation)?,
            rational_bound(&bound.0)?,
        )
        .map(Self)
        .map_err(witness_error)
    }

    #[staticmethod]
    fn op_norm(matrix: &PyMatrix, relation: &str, bound: Scalar) -> PyResult<Self> {
        MatrixWitnessConstraint::op_norm(
            matrix.symbolic().clone(),
            relation_op(relation)?,
            rational_bound(&bound.0)?,
        )
        .map(Self)
        .map_err(witness_error)
    }

    fn __repr__(&self) -> String {
        format!("MatrixWitnessConstraint({})", self.0)
    }

    fn _repr_html_(&self) -> String {
        card(
            "Matrix witness constraint",
            "Exact rational search",
            &[("Constraint", self.0.to_string())],
        )
    }
}

/// Find independently checked exact rational matrices, or None for proven real infeasibility.
/// A solver limit or a sample without certifiably rational matrix coordinates raises RuntimeError.
#[pyfunction]
#[pyo3(signature = (matrices, constraints=Vec::new(), *, condition=None, max_cells=None))]
fn find_matrix_witness(
    py: Python<'_>,
    matrices: BTreeMap<String, PyRef<'_, PyMatrix>>,
    constraints: Vec<PyRef<'_, PyMatrixWitnessConstraint>>,
    condition: Option<&PyRealFormula>,
    max_cells: Option<usize>,
) -> PyResult<Option<BTreeMap<String, PyMatrix>>> {
    let matrices = matrices
        .into_iter()
        .map(|(name, matrix)| (name, matrix.symbolic().clone()))
        .collect();
    let constraints: Vec<_> = constraints
        .into_iter()
        .map(|constraint| constraint.0.clone())
        .collect();
    let condition = condition
        .map(PyRealFormula::to_smt_formula)
        .transpose()
        .map_err(symrs_error)?
        .unwrap_or(SmtFormula::True);
    let mut limits = SmtLimits::default();
    if let Some(maximum) = max_cells {
        limits = limits.with_cad_limits(CadLimits::default().with_max_cells(maximum));
    }
    let result = py
        .detach(|| search(&matrices, &constraints, &condition, limits))
        .map_err(witness_error)?;
    Ok(result.map(|matrices| {
        matrices
            .into_iter()
            .map(|(name, matrix)| (name, matrix.into()))
            .collect()
    }))
}

fn relation_op(relation: &str) -> PyResult<RelationOp> {
    match relation {
        "==" => Ok(RelationOp::Eq),
        "!=" => Ok(RelationOp::Ne),
        "<" => Ok(RelationOp::Lt),
        "<=" => Ok(RelationOp::Le),
        ">" => Ok(RelationOp::Gt),
        ">=" => Ok(RelationOp::Ge),
        _ => Err(symrs_error("relation must be ==, !=, <, <=, >, or >=")),
    }
}

fn rational_bound(value: &Expr) -> PyResult<BigRational> {
    value
        .as_rational()
        .filter(|_| value.domain_conditions().is_empty())
        .cloned()
        .ok_or_else(|| symrs_error("bound must be an unconditional exact rational constant"))
}

fn witness_error(error: MatrixWitnessError) -> PyErr {
    match error {
        MatrixWitnessError::NonRationalSample(_)
        | MatrixWitnessError::InvalidCandidate
        | MatrixWitnessError::Solver(_)
        | MatrixWitnessError::Model(_)
        | MatrixWitnessError::Factorization(_)
        | MatrixWitnessError::Evaluation(_) => PyRuntimeError::new_err(error.to_string()),
        _ => symrs_error(error),
    }
}
