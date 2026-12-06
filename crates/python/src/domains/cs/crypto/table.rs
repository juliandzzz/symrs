//! Local PlonKish and AIR table constraints and bounded witness classification.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs_algebra::modular::finite_field::PrimeField;
use symrs_crypto::boolean_gb::GroebnerLimits;
use symrs_crypto::zk::{
    ActiveRows, AirCircuit, PlonkishCircuit, TableAuditError, TableCell, TableColumn,
    TablePolynomial, TableQuery,
};

use super::groebner::{DEFAULT_GROEBNER_WORK, groebner_error};
use super::witness_examples;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyPlonkishCircuit>()?;
    module.add_class::<PyAirCircuit>()?;
    Ok(())
}

/// Local PlonKish gates, copies, and lookup constraints over a prime field.
/// Public instance and private advice assignments are flat, column-major buffers.
#[pyclass(name = "PlonkishCircuit", module = "symrs.crypto")]
struct PyPlonkishCircuit(PlonkishCircuit);

/// Local AIR transition and boundary constraints over a prime field.
/// Private trace assignments are flat, column-major buffers. Public inputs
/// are scalars in declared order; query them as instance columns.
#[pyclass(name = "AirCircuit", module = "symrs.crypto")]
pub(super) struct PyAirCircuit(pub(super) AirCircuit);

type Cell = (String, usize, usize);
type Query = (String, usize, i32);
type Polynomial = Vec<(u64, Vec<(Query, u64)>)>;

#[pymethods]
impl PyPlonkishCircuit {
    #[new]
    #[pyo3(signature = (characteristic, rows, advice_columns, fixed_columns=None, instance_columns=0))]
    fn new(
        py: Python<'_>,
        characteristic: u64,
        rows: usize,
        advice_columns: usize,
        fixed_columns: Option<Vec<Vec<u64>>>,
        instance_columns: usize,
    ) -> PyResult<Self> {
        let field = PrimeField::new(characteristic).map_err(symrs_error)?;
        py.detach(move || {
            PlonkishCircuit::new(
                field,
                rows,
                advice_columns,
                fixed_columns.unwrap_or_default(),
                instance_columns,
            )
        })
        .map(Self)
        .map_err(table_error)
    }

    /// Require the polynomial to vanish on the selected row indices (None means all).
    /// Terms are (coefficient, [(query, exponent), ...]); queries are
    /// ("advice" | "fixed" | "instance", column_index, signed_rotation).
    /// Rotations wrap within the table. An empty product denotes a constant.
    fn add_gate(
        &mut self,
        py: Python<'_>,
        rows: Option<Vec<usize>>,
        polynomial: Polynomial,
    ) -> PyResult<()> {
        py.detach(|| {
            self.0
                .add_gate(active_rows(rows), table_polynomial(polynomial)?)
                .map_err(table_error)
        })
    }

    /// Require equality between absolute cells (column_kind, column_index, row_index).
    fn add_copy(&mut self, py: Python<'_>, left: Cell, right: Cell) -> PyResult<()> {
        py.detach(|| {
            self.0
                .add_copy(table_cell(left)?, table_cell(right)?)
                .map_err(table_error)
        })
    }

    /// On each selected row, the ordered query polynomials must match one static tuple.
    /// Table entries are reusable; this checks membership, not multiset equality.
    fn add_lookup(
        &mut self,
        py: Python<'_>,
        rows: Option<Vec<usize>>,
        query: Vec<Polynomial>,
        table: Vec<Vec<u64>>,
    ) -> PyResult<()> {
        py.detach(|| {
            let query = query
                .into_iter()
                .map(table_polynomial)
                .collect::<PyResult<_>>()?;
            self.0
                .add_lookup(active_rows(rows), query, table)
                .map_err(table_error)
        })
    }

    fn is_satisfied(&self, py: Python<'_>, public: Vec<u64>, private: Vec<u64>) -> PyResult<bool> {
        py.detach(|| self.0.is_satisfied(&public, &private))
            .map_err(table_error)
    }

    /// Return zero, one, or two private witnesses for no solution, a unique
    /// solution, or nonuniqueness. Raise if the audit cannot classify the fiber.
    #[pyo3(signature = (public, *, max_work=DEFAULT_GROEBNER_WORK))]
    fn find_underconstrained_witnesses(
        &self,
        py: Python<'_>,
        public: Vec<u64>,
        max_work: usize,
    ) -> PyResult<Vec<Vec<u64>>> {
        py.detach(|| {
            self.0
                .find_underconstrained_witnesses(&public, GroebnerLimits::new(max_work))
        })
        .map(witness_examples)
        .map_err(table_error)
    }
}

#[pymethods]
impl PyAirCircuit {
    #[new]
    #[pyo3(signature = (characteristic, rows, trace_columns, public_inputs=0))]
    fn new(
        py: Python<'_>,
        characteristic: u64,
        rows: usize,
        trace_columns: usize,
        public_inputs: usize,
    ) -> PyResult<Self> {
        let field = PrimeField::new(characteristic).map_err(symrs_error)?;
        py.detach(|| AirCircuit::new(field, rows, trace_columns, public_inputs))
            .map(Self)
            .map_err(table_error)
    }

    /// Require the polynomial to vanish on adjacent row pairs, without wrapping.
    /// Terms are (coefficient, [(query, exponent), ...]); queries are
    /// ("advice" | "instance", column_index, rotation). Advice rotations are
    /// 0 or 1, and instance rotations are 0.
    fn add_transition(&mut self, py: Python<'_>, polynomial: Polynomial) -> PyResult<()> {
        py.detach(|| {
            self.0
                .add_transition(table_polynomial(polynomial)?)
                .map_err(table_error)
        })
    }

    /// Require the polynomial to vanish at the specified row. Use rotation zero.
    fn add_boundary(&mut self, py: Python<'_>, row: usize, polynomial: Polynomial) -> PyResult<()> {
        py.detach(|| {
            self.0
                .add_boundary(row, table_polynomial(polynomial)?)
                .map_err(table_error)
        })
    }

    fn is_satisfied(&self, py: Python<'_>, public: Vec<u64>, private: Vec<u64>) -> PyResult<bool> {
        py.detach(|| self.0.is_satisfied(&public, &private))
            .map_err(table_error)
    }

    /// Return zero, one, or two private traces for no solution, a unique
    /// solution, or nonuniqueness. Raise if the audit cannot classify the fiber.
    #[pyo3(signature = (public, *, max_work=DEFAULT_GROEBNER_WORK))]
    fn find_underconstrained_witnesses(
        &self,
        py: Python<'_>,
        public: Vec<u64>,
        max_work: usize,
    ) -> PyResult<Vec<Vec<u64>>> {
        py.detach(|| {
            self.0
                .find_underconstrained_witnesses(&public, GroebnerLimits::new(max_work))
        })
        .map(witness_examples)
        .map_err(table_error)
    }
}

fn active_rows(rows: Option<Vec<usize>>) -> ActiveRows {
    rows.map_or(ActiveRows::All, ActiveRows::Explicit)
}

fn table_polynomial(polynomial: Polynomial) -> PyResult<TablePolynomial> {
    let terms = polynomial
        .into_iter()
        .map(|(coefficient, powers)| {
            let powers = powers
                .into_iter()
                .map(|((kind, index, rotation), exponent)| {
                    Ok((
                        TableQuery::new(table_column(&kind, index)?, rotation),
                        exponent,
                    ))
                })
                .collect::<PyResult<_>>()?;
            Ok((coefficient, powers))
        })
        .collect::<PyResult<_>>()?;
    Ok(TablePolynomial::new(terms))
}

fn table_cell((kind, index, row): Cell) -> PyResult<TableCell> {
    Ok(TableCell::new(table_column(&kind, index)?, row))
}

fn table_column(kind: &str, index: usize) -> PyResult<TableColumn> {
    match kind {
        "advice" => Ok(TableColumn::Advice(index)),
        "fixed" => Ok(TableColumn::Fixed(index)),
        "instance" => Ok(TableColumn::Instance(index)),
        _ => Err(PyValueError::new_err(
            "column kind must be 'advice', 'fixed', or 'instance'",
        )),
    }
}

fn table_error(error: TableAuditError) -> PyErr {
    match error {
        TableAuditError::Groebner(error) => groebner_error(error),
        _ => symrs_error(error),
    }
}
