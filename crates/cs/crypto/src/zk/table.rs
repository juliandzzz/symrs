//! Exact witness diagnostics for local PlonKish and AIR table models.
//!
//! The audits classify the encoded relation for one supplied public assignment;
//! uniqueness does not establish that the relation specifies the intended
//! computation. A deterministic work budget covers lowering, solving, and
//! checking returned witnesses. It does not bound wall-clock time or bytes.

use std::ops::Range;

use symrs_algebra::modular::finite_field::PrimeField;
use thiserror::Error;

use crate::boolean_gb::{GroebnerError, GroebnerLimits};

use super::WitnessMultiplicity;
use layout::Geometry;
use model::TableModel;

mod layout;
mod lookup;
mod model;

/// Invalid table data or an audit that did not finish.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum TableAuditError {
    #[error("a circuit table needs at least one row")]
    EmptyTable,
    #[error("row and column counts exceed addressable table dimensions")]
    LayoutOverflow,
    #[error("column {column:?} is outside the circuit layout")]
    ColumnOutOfRange { column: TableColumn },
    #[error("row {row} is outside the {rows}-row circuit layout")]
    RowOutOfRange { row: usize, rows: usize },
    #[error("range {start}..{end} is not valid for a {rows}-row circuit layout")]
    InvalidRowRange {
        start: usize,
        end: usize,
        rows: usize,
    },
    #[error("rotation {rotation} is not allowed on {column:?} in this AIR constraint")]
    AirRotation { column: TableColumn, rotation: i32 },
    #[error("fixed column {column} must have {expected} values, got {actual}")]
    FixedColumnLength {
        column: usize,
        expected: usize,
        actual: usize,
    },
    #[error("expected {expected} public values, got {actual}")]
    PublicLength { expected: usize, actual: usize },
    #[error("expected {expected} private values, got {actual}")]
    PrivateLength { expected: usize, actual: usize },
    #[error("a lookup query must have at least one component")]
    EmptyLookupQuery,
    #[error("lookup tuple {tuple} must have {expected} components, got {actual}")]
    LookupTupleLength {
        tuple: usize,
        expected: usize,
        actual: usize,
    },
    #[error(transparent)]
    Groebner(#[from] GroebnerError),
}

/// Column indices are zero-based and local to their kind.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TableColumn {
    Advice(usize),
    Fixed(usize),
    Instance(usize),
}

/// An absolute cell in a PlonKish table.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TableCell {
    column: TableColumn,
    row: usize,
}

impl TableCell {
    pub const fn new(column: TableColumn, row: usize) -> Self {
        Self { column, row }
    }
}

/// A polynomial reference to a column at a signed offset from the active row.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TableQuery {
    column: TableColumn,
    rotation: i32,
}

impl TableQuery {
    pub const fn new(column: TableColumn, rotation: i32) -> Self {
        Self { column, rotation }
    }

    pub(super) const fn location(self) -> (TableColumn, i32) {
        (self.column, self.rotation)
    }
}

/// A sparse polynomial: a sum of coefficients times products of queried powers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TablePolynomial {
    terms: Vec<(u64, Vec<(TableQuery, u64)>)>,
}

impl TablePolynomial {
    /// Each term is `(coefficient, [(query, exponent), ...])`; an empty
    /// product is one. Coefficients are interpreted modulo the circuit field.
    pub fn new(terms: Vec<(u64, Vec<(TableQuery, u64)>)>) -> Self {
        Self { terms }
    }

    pub(super) fn terms(&self) -> impl Iterator<Item = (u64, &[(TableQuery, u64)])> {
        self.terms
            .iter()
            .map(|(coefficient, powers)| (*coefficient, powers.as_slice()))
    }
}

/// Activation independent of witness values. Explicit indices form a set.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ActiveRows {
    All,
    Range(Range<usize>),
    Explicit(Vec<usize>),
}

/// A local PlonKish constraint model, not a proof system.
///
/// Gate and lookup queries rotate cyclically within the declared table.
/// Advice and instance assignments are flat, column-major buffers: the cell
/// at `(column, row)` is at index `column * rows + row`. Every instance
/// cell must be supplied, and every advice cell is part of the private witness.
/// Values are interpreted modulo the field; returned witnesses are canonical.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlonkishCircuit {
    model: TableModel,
}

impl PlonkishCircuit {
    /// Constructs an initially unconstrained table with fixed columns supplied
    /// in column-major order (one vector per column).
    ///
    /// # Errors
    /// Rejects empty or unaddressable dimensions and ragged fixed columns.
    pub fn new(
        field: PrimeField,
        rows: usize,
        advice_columns: usize,
        fixed_columns: Vec<Vec<u64>>,
        instance_columns: usize,
    ) -> Result<Self, TableAuditError> {
        let model = TableModel::new(
            field,
            rows,
            advice_columns,
            fixed_columns,
            instance_columns,
            Geometry::Plonkish,
        )?;
        Ok(Self { model })
    }

    /// Requires the polynomial to vanish on the selected rows.
    ///
    /// # Errors
    /// Rejects invalid rows or column references.
    pub fn add_gate(
        &mut self,
        rows: ActiveRows,
        polynomial: TablePolynomial,
    ) -> Result<(), TableAuditError> {
        self.model.add_gate(rows, polynomial)
    }

    /// Requires equality between two absolute cells of any column kind.
    ///
    /// # Errors
    /// Rejects cells outside the layout.
    pub fn add_copy(&mut self, left: TableCell, right: TableCell) -> Result<(), TableAuditError> {
        self.model.add_copy(left, right)
    }

    /// Requires each active query tuple to belong to the supplied static set.
    /// Ordered components must match the same table tuple. Duplicates (even
    /// modulo the field) and repeated queries do not consume table entries.
    /// An empty set fails every active lookup; this is not multiset equality.
    ///
    /// # Errors
    /// Rejects invalid rows or columns, zero query arity, and ragged tuples.
    pub fn add_lookup(
        &mut self,
        rows: ActiveRows,
        query: Vec<TablePolynomial>,
        table: Vec<Vec<u64>>,
    ) -> Result<(), TableAuditError> {
        self.model.add_lookup(rows, query, table)
    }

    /// Evaluates the original gates, copies, and lookup predicates.
    ///
    /// # Errors
    /// Rejects an incorrectly sized public or private assignment.
    pub fn is_satisfied(&self, public: &[u64], private: &[u64]) -> Result<bool, TableAuditError> {
        self.model.is_satisfied(public, private)
    }

    /// Classifies the private fiber for the supplied instance assignment.
    /// Returned witnesses are checked against the original model and are
    /// intended only as local mathematical test diagnostics.
    ///
    /// # Errors
    /// Rejects an incorrect public length, more than 64 private cells, or an
    /// incomplete audit (such as work-budget exhaustion).
    pub fn find_underconstrained_witnesses(
        &self,
        public: &[u64],
        limits: GroebnerLimits,
    ) -> Result<WitnessMultiplicity, TableAuditError> {
        self.model.classify(public, limits)
    }
}

/// A local trace constraint model for AIR, not a proof system.
///
/// Advice columns are trace columns, in the same column-major layout as
/// [`PlonkishCircuit`]. Instance columns name public scalars supplied once in
/// declared order; query them at rotation zero on any row. Fixed columns
/// are not used; put field constants directly in the polynomial. Values are
/// interpreted modulo the field; returned traces are canonical.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AirCircuit {
    model: TableModel,
}

impl AirCircuit {
    /// Constructs a trace layout and its public scalar inputs.
    ///
    /// # Errors
    /// Rejects empty or unaddressable dimensions.
    pub fn new(
        field: PrimeField,
        rows: usize,
        trace_columns: usize,
        public_inputs: usize,
    ) -> Result<Self, TableAuditError> {
        let model = TableModel::new(
            field,
            rows,
            trace_columns,
            Vec::new(),
            public_inputs,
            Geometry::Air,
        )?;
        Ok(Self { model })
    }

    /// Requires the polynomial to vanish on each adjacent pair of trace rows.
    /// Trace rotations are zero and one; transitions never wrap. A one-row
    /// trace has no adjacent pair.
    ///
    /// # Errors
    /// Rejects invalid columns or rotations.
    pub fn add_transition(&mut self, polynomial: TablePolynomial) -> Result<(), TableAuditError> {
        self.model.add_transition(polynomial)
    }

    /// Requires the polynomial to vanish at the specified row (rotation zero).
    ///
    /// # Errors
    /// Rejects invalid rows, columns, or rotations.
    pub fn add_boundary(
        &mut self,
        row: usize,
        polynomial: TablePolynomial,
    ) -> Result<(), TableAuditError> {
        self.model
            .add_gate(ActiveRows::Explicit(vec![row]), polynomial)
    }

    /// Evaluates the original transitions and boundary constraints.
    ///
    /// # Errors
    /// Rejects an incorrectly sized public or private assignment.
    pub fn is_satisfied(&self, public: &[u64], private: &[u64]) -> Result<bool, TableAuditError> {
        self.model.is_satisfied(public, private)
    }

    pub(super) fn composition_layout(
        &self,
        public: &[u64],
        private: &[u64],
    ) -> Result<(PrimeField, usize), TableAuditError> {
        self.model.validate_assignments(public, private)
    }

    pub(super) fn composition_constraints(
        &self,
    ) -> impl Iterator<Item = (Vec<usize>, &TablePolynomial)> {
        self.model.active_constraints()
    }

    /// Classifies the private trace fiber for the supplied public scalars.
    /// Returned traces are checked against the original model and are intended
    /// only as local mathematical test diagnostics.
    ///
    /// # Errors
    /// Rejects an incorrect public length, more than 64 private cells, or an
    /// incomplete audit (such as work-budget exhaustion).
    pub fn find_underconstrained_witnesses(
        &self,
        public: &[u64],
        limits: GroebnerLimits,
    ) -> Result<WitnessMultiplicity, TableAuditError> {
        self.model.classify(public, limits)
    }
}

#[cfg(test)]
mod tests;
