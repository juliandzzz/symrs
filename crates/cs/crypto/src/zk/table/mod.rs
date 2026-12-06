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
mod tests {
    use symrs_algebra::modular::finite_field::PrimeField;

    use crate::boolean_gb::{GroebnerError, GroebnerLimits};

    use super::*;
    use TableColumn::{Advice, Fixed, Instance};

    const LIMITS: GroebnerLimits = GroebnerLimits::new(1_000_000);

    #[test]
    fn air_fibonacci_distinguishes_complete_missing_and_inconsistent_boundaries() {
        let field = PrimeField::new(5).unwrap();
        let mut air = AirCircuit::new(field, 6, 3, 3).unwrap();
        let (a, b, step) = (
            query(Advice(0), 0),
            query(Advice(1), 0),
            query(Advice(2), 0),
        );
        let (a_next, b_next, step_next) = (
            query(Advice(0), 1),
            query(Advice(1), 1),
            query(Advice(2), 1),
        );
        let [a_start, b_start, b_end] = [0, 1, 2].map(|i| query(Instance(i), 0));
        air.add_transition(linear(&[(1, a_next), (4, b)])).unwrap();
        air.add_transition(linear(&[(1, b_next), (4, a), (4, b)]))
            .unwrap();
        air.add_transition(poly([
            (1, vec![(step_next, 1)]),
            (4, vec![(step, 1)]),
            (4, vec![]),
        ]))
        .unwrap();
        air.add_boundary(0, linear(&[(1, b), (4, b_start)]))
            .unwrap();
        air.add_boundary(0, linear(&[(1, step)])).unwrap();
        air.add_boundary(5, linear(&[(1, b), (4, b_end)])).unwrap();
        let public = [2, 1, 3];
        let fiber = air
            .find_underconstrained_witnesses(&public, LIMITS)
            .unwrap();
        let WitnessMultiplicity::Underconstrained { first, second } = fiber else {
            panic!("expected a missing boundary: {fiber:?}")
        };
        assert_ne!(first[0], second[0]);
        for trace in [&first, &second] {
            assert!(air.is_satisfied(&public, trace).unwrap());
        }
        air.add_boundary(0, linear(&[(1, a), (4, a_start)]))
            .unwrap();
        let trace = vec![2, 1, 3, 4, 2, 1, 1, 3, 4, 2, 1, 3, 0, 1, 2, 3, 4, 0];
        assert!(air.is_satisfied(&public, &trace).unwrap());
        assert_eq!(
            air.find_underconstrained_witnesses(&public, LIMITS)
                .unwrap(),
            WitnessMultiplicity::Unique { witness: trace }
        );
        assert_eq!(
            air.find_underconstrained_witnesses(&[2, 1, 4], LIMITS)
                .unwrap(),
            WitnessMultiplicity::NoWitness
        );
    }

    #[test]
    fn plonkish_is_zero_audits_the_private_inverse_as_well_as_the_output() {
        let mut circuit =
            PlonkishCircuit::new(PrimeField::new(7).unwrap(), 1, 2, vec![], 1).unwrap();
        let (x, inverse, zero) = (
            query(Instance(0), 0),
            query(Advice(0), 0),
            query(Advice(1), 0),
        );
        circuit
            .add_gate(
                ActiveRows::All,
                poly([
                    (1, vec![(x, 1), (inverse, 1)]),
                    (1, vec![(zero, 1)]),
                    (6, vec![]),
                ]),
            )
            .unwrap();
        circuit
            .add_gate(ActiveRows::All, poly([(1, vec![(x, 1), (zero, 1)])]))
            .unwrap();
        let incomplete = circuit
            .find_underconstrained_witnesses(&[0], LIMITS)
            .unwrap();
        let WitnessMultiplicity::Underconstrained { first, second } = incomplete else {
            panic!("expected the inverse to be free: {incomplete:?}")
        };
        assert_ne!(first[0], second[0]);
        for witness in [&first, &second] {
            assert_eq!(witness[1], 1);
            assert!(circuit.is_satisfied(&[0], witness).unwrap());
        }
        circuit
            .add_gate(ActiveRows::All, poly([(1, vec![(zero, 1), (inverse, 1)])]))
            .unwrap();
        for (x, expected) in [(7, vec![0, 1]), (2, vec![4, 0])] {
            assert_eq!(
                circuit
                    .find_underconstrained_witnesses(&[x], LIMITS)
                    .unwrap(),
                WitnessMultiplicity::Unique { witness: expected }
            );
        }
    }

    #[test]
    fn plonkish_copy_binds_all_instances_and_rotations_wrap_on_selected_rows() {
        let mut circuit =
            PlonkishCircuit::new(PrimeField::new(7).unwrap(), 3, 2, vec![vec![3, 9, 5]], 1)
                .unwrap();
        let check = |advice_rot, source, source_rot| {
            linear(&[
                (1, query(Advice(0), advice_rot)),
                (6, query(source, source_rot)),
            ])
        };
        circuit
            .add_gate(ActiveRows::Explicit(vec![0, 0]), check(-1, Instance(0), 0))
            .unwrap();
        circuit
            .add_gate(ActiveRows::Range(2..3), check(1, Fixed(0), 2))
            .unwrap();
        circuit
            .add_gate(
                ActiveRows::Explicit(vec![0]),
                check(i32::MIN, Instance(0), i32::MAX),
            )
            .unwrap();
        for row in 0..3 {
            circuit
                .add_copy(
                    TableCell::new(Advice(1), row),
                    TableCell::new(Fixed(0), row),
                )
                .unwrap();
        }
        circuit
            .add_copy(TableCell::new(Fixed(0), 0), TableCell::new(Instance(0), 2))
            .unwrap();
        let public = [6, 4, 10];
        let witness = vec![2, 4, 6, 3, 2, 5];
        assert!(circuit.is_satisfied(&public, &witness).unwrap());
        assert!(!circuit.is_satisfied(&[6, 4, 0], &witness).unwrap());
        assert_eq!(
            circuit
                .find_underconstrained_witnesses(&public, LIMITS)
                .unwrap(),
            WitnessMultiplicity::Unique { witness }
        );
        assert_eq!(
            circuit
                .find_underconstrained_witnesses(&[6, 4, 0], LIMITS)
                .unwrap(),
            WitnessMultiplicity::NoWitness
        );
        assert_eq!(
            circuit
                .find_underconstrained_witnesses(&[6, 4], LIMITS)
                .unwrap_err(),
            TableAuditError::PublicLength {
                expected: 3,
                actual: 2
            }
        );
    }

    #[test]
    fn tuple_lookups_match_joint_membership_in_small_field() {
        let mut circuit =
            PlonkishCircuit::new(PrimeField::new(3).unwrap(), 1, 2, vec![], 1).unwrap();
        let (a, b, c) = (
            query(Advice(0), 0),
            query(Advice(1), 0),
            query(Instance(0), 0),
        );
        let table = [[0, 1, 0], [1, 0, 0], [2, 2, 1], [4, 0, 3]];
        circuit
            .add_lookup(
                ActiveRows::All,
                vec![linear(&[(1, a)]), linear(&[(1, b)]), linear(&[(1, c)])],
                table.map(Vec::from).to_vec(),
            )
            .unwrap();
        for c in 0..3 {
            let mut allowed = Vec::new();
            for a in 0..3 {
                for b in 0..3 {
                    let expected = table
                        .iter()
                        .any(|row| row.map(|value| value % 3) == [a, b, c]);
                    assert_eq!(circuit.is_satisfied(&[c], &[a, b]).unwrap(), expected);
                    if expected {
                        allowed.push(vec![a, b]);
                    }
                }
            }
            let fiber = circuit
                .find_underconstrained_witnesses(&[c], LIMITS)
                .unwrap();
            match (allowed.as_slice(), fiber) {
                ([], WitnessMultiplicity::NoWitness) => {}
                ([expected], WitnessMultiplicity::Unique { witness }) => {
                    assert_eq!(&witness, expected)
                }
                ([_, _], WitnessMultiplicity::Underconstrained { first, second }) => {
                    assert_ne!(first, second);
                    assert!(allowed.contains(&first) && allowed.contains(&second));
                }
                pair => panic!("wrong fiber for public {c}: {pair:?}"),
            }
        }
    }

    #[test]
    fn lookup_rows_do_not_consume_tuples_and_inactive_empty_lookup_is_vacuous() {
        let mut circuit =
            PlonkishCircuit::new(PrimeField::new(5).unwrap(), 2, 1, vec![vec![2, 2]], 0).unwrap();
        let advice = query(Advice(0), -1);
        let fixed = query(Fixed(0), 0);
        let lookup = poly([(1, vec![(advice, 1)]), (1, vec![(fixed, 1)])]);
        circuit
            .add_lookup(ActiveRows::All, vec![lookup.clone()], vec![vec![3]])
            .unwrap();
        circuit
            .add_lookup(ActiveRows::Explicit(vec![]), vec![lookup.clone()], vec![])
            .unwrap();
        assert!(circuit.is_satisfied(&[], &[1, 1]).unwrap());
        assert_eq!(
            circuit
                .find_underconstrained_witnesses(&[], LIMITS)
                .unwrap(),
            WitnessMultiplicity::Unique {
                witness: vec![1, 1]
            }
        );
        circuit
            .add_lookup(ActiveRows::Range(1..2), vec![lookup], vec![])
            .unwrap();
        assert!(!circuit.is_satisfied(&[], &[1, 1]).unwrap());
        assert_eq!(
            circuit
                .find_underconstrained_witnesses(&[], LIMITS)
                .unwrap(),
            WitnessMultiplicity::NoWitness
        );
    }

    #[test]
    fn large_powers_on_aliased_rotations_preserve_zero_and_nonzero_values() {
        let mut circuit =
            PlonkishCircuit::new(PrimeField::new(3).unwrap(), 1, 1, vec![], 1).unwrap();
        let x = query(Advice(0), 0);
        let x_wrapped = query(Advice(0), -42);
        let public = query(Instance(0), 0);
        circuit
            .add_gate(
                ActiveRows::All,
                poly([
                    (1, vec![(x, u64::MAX), (x_wrapped, u64::MAX)]),
                    (2, vec![(public, 1)]),
                ]),
            )
            .unwrap();
        assert_eq!(
            circuit
                .find_underconstrained_witnesses(&[0], LIMITS)
                .unwrap(),
            WitnessMultiplicity::Unique { witness: vec![0] }
        );
        assert_eq!(
            circuit
                .find_underconstrained_witnesses(&[1], LIMITS)
                .unwrap(),
            WitnessMultiplicity::Underconstrained {
                first: vec![1],
                second: vec![2]
            }
        );
    }

    #[test]
    fn row_and_assignment_validation_rejects_malformed_or_partial_input() {
        let field = PrimeField::new(3).unwrap();
        assert!(matches!(
            PlonkishCircuit::new(field, 2, 0, vec![vec![0]], 0),
            Err(TableAuditError::FixedColumnLength { .. })
        ));
        assert!(matches!(
            PlonkishCircuit::new(field, 0, 0, vec![], 0),
            Err(TableAuditError::EmptyTable)
        ));
        assert!(matches!(
            PlonkishCircuit::new(field, usize::MAX, 2, vec![], 0),
            Err(TableAuditError::LayoutOverflow)
        ));
        let mut circuit = PlonkishCircuit::new(field, 2, 1, vec![], 0).unwrap();
        assert!(matches!(
            circuit.add_gate(ActiveRows::Range(1..3), poly([])),
            Err(TableAuditError::InvalidRowRange { .. })
        ));
        assert!(matches!(
            circuit.add_gate(
                ActiveRows::Explicit(vec![]),
                linear(&[(0, query(Fixed(0), 0))])
            ),
            Err(TableAuditError::ColumnOutOfRange { .. })
        ));
        assert!(matches!(
            circuit.add_copy(TableCell::new(Advice(0), 0), TableCell::new(Advice(0), 2)),
            Err(TableAuditError::RowOutOfRange { .. })
        ));
        assert!(matches!(
            circuit.add_lookup(ActiveRows::All, vec![], vec![]),
            Err(TableAuditError::EmptyLookupQuery)
        ));
        assert!(matches!(
            circuit.add_lookup(ActiveRows::All, vec![poly([])], vec![vec![0, 0]]),
            Err(TableAuditError::LookupTupleLength { .. })
        ));
        assert!(matches!(
            circuit.is_satisfied(&[], &[0]),
            Err(TableAuditError::PrivateLength { .. })
        ));
        assert!(circuit.is_satisfied(&[], &[0, 0]).unwrap());

        let mut air = AirCircuit::new(field, 1, 1, 1).unwrap();
        assert!(matches!(
            air.add_transition(linear(&[(1, query(Instance(0), 1))])),
            Err(TableAuditError::AirRotation { .. })
        ));
        assert!(matches!(
            air.add_boundary(0, linear(&[(1, query(Advice(0), 1))])),
            Err(TableAuditError::AirRotation { .. })
        ));
        assert!(matches!(
            air.add_transition(linear(&[(1, query(Advice(0), -1))])),
            Err(TableAuditError::AirRotation { .. })
        ));
        air.add_transition(linear(&[(1, query(Advice(0), 1))]))
            .unwrap();
        assert!(air.is_satisfied(&[0], &[2]).unwrap());
        assert!(matches!(
            air.is_satisfied(&[], &[2]),
            Err(TableAuditError::PublicLength { .. })
        ));
    }

    #[test]
    fn audit_limits_fail_without_a_verdict_and_repeat_deterministically() {
        let field = PrimeField::new(3).unwrap();
        let mut circuit = PlonkishCircuit::new(field, 1, 1, vec![], 0).unwrap();
        circuit
            .add_lookup(
                ActiveRows::All,
                vec![linear(&[(1, query(Advice(0), 0))])],
                vec![vec![1], vec![2]],
            )
            .unwrap();
        for limit in [0, 5, 10] {
            for _ in 0..2 {
                assert_eq!(
                    circuit
                        .find_underconstrained_witnesses(&[], GroebnerLimits::new(limit))
                        .unwrap_err(),
                    TableAuditError::Groebner(GroebnerError::WorkLimit { max_work: limit })
                );
            }
        }
        let expected = WitnessMultiplicity::Underconstrained {
            first: vec![1],
            second: vec![2],
        };
        for _ in 0..2 {
            assert_eq!(
                circuit
                    .find_underconstrained_witnesses(&[], LIMITS)
                    .unwrap(),
                expected
            );
        }
        let wide = AirCircuit::new(field, 65, 1, 0).unwrap();
        assert!(wide.is_satisfied(&[], &[0; 65]).unwrap());
        assert_eq!(
            wide.find_underconstrained_witnesses(&[], LIMITS)
                .unwrap_err(),
            TableAuditError::Groebner(GroebnerError::VariableLimit {
                actual: 65,
                max: 64
            })
        );
        let public_only = AirCircuit::new(field, 65, 0, 68).unwrap();
        assert_eq!(
            public_only
                .find_underconstrained_witnesses(&[0; 68], LIMITS)
                .unwrap(),
            WitnessMultiplicity::Unique { witness: vec![] }
        );
    }

    #[test]
    fn large_prime_quadratic_audits_find_both_roots_with_the_default_budget() {
        use crate::zk::{R1csConstraint, R1csSystem};

        let p = 65_537;
        let field = PrimeField::new(p).unwrap();
        let square = R1csConstraint::new(vec![(1, 1)], vec![(1, 1)], vec![(0, 1)]);
        let r1cs = R1csSystem::new(field, 2, vec![square]).unwrap();
        let gate = poly([(1, vec![(query(Advice(0), 0), 2)]), (p - 1, vec![])]);
        let mut air = AirCircuit::new(field, 1, 1, 0).unwrap();
        air.add_boundary(0, gate.clone()).unwrap();
        let mut plonk = PlonkishCircuit::new(field, 1, 1, vec![], 0).unwrap();
        plonk.add_gate(ActiveRows::All, gate).unwrap();

        assert_eq!(
            r1cs.find_underconstrained_witnesses(&[], LIMITS).unwrap(),
            WitnessMultiplicity::Underconstrained {
                first: vec![1, 1],
                second: vec![1, p - 1],
            },
        );
        let expected = WitnessMultiplicity::Underconstrained {
            first: vec![1],
            second: vec![p - 1],
        };
        assert_eq!(
            air.find_underconstrained_witnesses(&[], LIMITS).unwrap(),
            expected
        );
        assert_eq!(
            plonk.find_underconstrained_witnesses(&[], LIMITS).unwrap(),
            expected
        );
    }

    fn poly(terms: impl IntoIterator<Item = (u64, Vec<(TableQuery, u64)>)>) -> TablePolynomial {
        TablePolynomial::new(terms.into_iter().collect())
    }

    fn linear(terms: &[(u64, TableQuery)]) -> TablePolynomial {
        poly(
            terms
                .iter()
                .map(|&(coefficient, query)| (coefficient, vec![(query, 1)])),
        )
    }

    fn query(column: TableColumn, rotation: i32) -> TableQuery {
        TableQuery::new(column, rotation)
    }
}
