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
    let mut circuit = PlonkishCircuit::new(PrimeField::new(7).unwrap(), 1, 2, vec![], 1).unwrap();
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
        PlonkishCircuit::new(PrimeField::new(7).unwrap(), 3, 2, vec![vec![3, 9, 5]], 1).unwrap();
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
    let mut circuit = PlonkishCircuit::new(PrimeField::new(3).unwrap(), 1, 2, vec![], 1).unwrap();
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
            ([expected], WitnessMultiplicity::Unique { witness }) => assert_eq!(&witness, expected),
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
    let mut circuit = PlonkishCircuit::new(PrimeField::new(3).unwrap(), 1, 1, vec![], 1).unwrap();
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
