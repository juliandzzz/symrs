use symrs_algebra::modular::finite_field::{FiniteFieldPolynomial, MAX_FINITE_FIELD_DEGREE};

use super::*;

const LIMITS: GroebnerLimits = GroebnerLimits::new(1_000_000);

#[test]
fn missing_output_equation_produces_two_witnesses_and_the_fix_is_unique() {
    let field = PrimeField::new(7).unwrap();
    let square = R1csConstraint::new(vec![(1, 1)], vec![(1, 1)], vec![(2, 1)]);
    let bind_output = R1csConstraint::new(vec![(2, 1)], vec![(0, 1)], vec![(3, 1)]);
    let buggy = R1csSystem::new(field, 4, vec![square.clone()]).unwrap();
    let fixed = R1csSystem::new(field, 4, vec![square, bind_output]).unwrap();
    let public_input = [(1, 10)];
    let WitnessMultiplicity::Underconstrained { first, second } = buggy
        .find_underconstrained_witnesses(&public_input, LIMITS)
        .unwrap()
    else {
        panic!("the missing output equality must yield two satisfying witnesses");
    };
    assert_eq!(&first[..3], &[1, 3, 2]);
    assert_eq!(&second[..3], &[1, 3, 2]);
    assert_ne!(first[3], second[3]);
    assert!(buggy.is_satisfied(&first).unwrap());
    assert!(buggy.is_satisfied(&second).unwrap());
    assert_eq!(
        fixed
            .find_underconstrained_witnesses(&public_input, LIMITS)
            .unwrap(),
        WitnessMultiplicity::Unique {
            witness: vec![1, 3, 2, 2]
        }
    );
    assert_eq!(
        fixed
            .find_underconstrained_witnesses(&[(1, 3), (3, 1)], LIMITS)
            .unwrap(),
        WitnessMultiplicity::NoWitness
    );
}

#[test]
fn field_equations_distinguish_no_rational_root_from_a_proper_ideal() {
    let field = PrimeField::new(3).unwrap();
    let square_equals_two = R1csConstraint::new(vec![(1, 1)], vec![(1, 1)], vec![(0, 2)]);
    let system = R1csSystem::new(field, 2, vec![square_equals_two]).unwrap();
    assert_eq!(
        system.find_underconstrained_witnesses(&[], LIMITS).unwrap(),
        WitnessMultiplicity::NoWitness
    );
}

#[test]
fn audits_agree_with_enumeration_with_dependent_wires_and_fixed_values() {
    let field = PrimeField::new(5).unwrap();
    let dependent = R1csConstraint::new(vec![(1, 1)], vec![(0, 1)], vec![(2, 1)]);
    for c in 0..5 {
        let product = R1csConstraint::new(vec![(1, 1)], vec![(2, 1)], vec![(0, c)]);
        let system = R1csSystem::new(field, 3, vec![dependent.clone(), product]).unwrap();
        let points: Vec<_> = (0..5)
            .flat_map(|x| (0..5).map(move |y| vec![1, x, y]))
            .collect();
        for fixed in [vec![], vec![(2, 2)], vec![(1, 2), (2, 2)]] {
            let expected: Vec<_> = points
                .iter()
                .filter(|w| {
                    fixed.iter().all(|&(i, x)| w[i] == x) && system.is_satisfied(w).unwrap()
                })
                .cloned()
                .collect();
            match system
                .find_underconstrained_witnesses(&fixed, LIMITS)
                .unwrap()
            {
                WitnessMultiplicity::NoWitness => assert!(expected.is_empty()),
                WitnessMultiplicity::Unique { witness } => assert_eq!(expected, [witness]),
                WitnessMultiplicity::Underconstrained { first, second } => {
                    assert_ne!(first, second);
                    assert!(expected.contains(&first) && expected.contains(&second));
                }
            }
        }
    }
}

#[test]
fn satisfaction_and_audit_validate_boundaries_and_never_report_on_exhaustion() {
    let field = PrimeField::new(5).unwrap();
    let malformed = R1csConstraint::new(vec![(3, 0)], vec![], vec![]);
    assert_eq!(
        R1csSystem::new(field, 2, vec![malformed]),
        Err(ZkError::WireOutOfRange {
            wire: 3,
            wire_count: 2
        })
    );
    let normalized = R1csConstraint::new(vec![(1, 2), (1, 4)], vec![(0, 1)], vec![(0, 2)]);
    let system = R1csSystem::new(field, 2, vec![normalized]).unwrap();
    assert!(system.is_satisfied(&[6, 12]).unwrap());
    assert_eq!(
        system.is_satisfied(&[0, 2]),
        Err(ZkError::InvalidConstantWire)
    );
    assert_eq!(
        system.is_satisfied(&[1]),
        Err(ZkError::WitnessLength {
            expected: 2,
            actual: 1
        })
    );
    assert_eq!(
        system.find_underconstrained_witnesses(&[(1, 2), (1, 7)], LIMITS),
        Err(ZkError::DuplicateFixedWire { wire: 1 })
    );
    assert_eq!(
        system.find_underconstrained_witnesses(&[(0, 1)], LIMITS),
        Err(ZkError::FixedConstantWire)
    );
    assert_eq!(
        system.find_underconstrained_witnesses(&[], GroebnerLimits::new(4)),
        Err(ZkError::Groebner(GroebnerError::WorkLimit { max_work: 4 }))
    );
    let empty = R1csSystem::new(field, 1, vec![]).unwrap();
    assert_eq!(
        empty.find_underconstrained_witnesses(&[], LIMITS).unwrap(),
        WitnessMultiplicity::Unique { witness: vec![1] }
    );
}

#[test]
fn qap_interpolates_rows_and_has_an_exact_nonzero_witness_quotient() {
    let field = PrimeField::new(7).unwrap();
    let square = R1csConstraint::new(vec![(1, 1)], vec![(1, 1)], vec![(2, 1)]);
    let bind_output = R1csConstraint::new(vec![(2, 1)], vec![(0, 1)], vec![(3, 1)]);
    let system = R1csSystem::new(field, 5, vec![square, bind_output]).unwrap();
    let qap = system.to_qap().unwrap();
    assert_eq!(qap.vanishing().coefficients(), &[0, 6, 1]);
    let input = qap.wire_polynomials(1).unwrap();
    assert_eq!(input.left().coefficients(), &[1, 6]);
    assert_eq!(input.right().coefficients(), &[1, 6]);
    assert!(input.output().is_zero());
    assert!(qap.wire_polynomials(4).unwrap().left().is_zero());
    let satisfying = [1, 3, 2, 2, 0];
    let residual = qap.witness_polynomials(&satisfying).unwrap();
    let numerator = residual
        .left()
        .multiply(residual.right())
        .unwrap()
        .subtract(residual.output())
        .unwrap();
    let quotient = qap.witness_quotient(&satisfying).unwrap().unwrap();
    assert_eq!(quotient.coefficients(), &[2]);
    assert_eq!(qap.vanishing().multiply(&quotient).unwrap(), numerator);
    assert!(qap.witness_quotient(&[1, 3, 2, 3, 0]).unwrap().is_none());
}

#[test]
fn qap_domain_validation_and_maximum_degree_are_exact() {
    let field = PrimeField::new(257).unwrap();
    assert_eq!(
        vanishing_polynomial(field, &[]).unwrap(),
        FiniteFieldPolynomial::one(field)
    );
    assert_eq!(
        vanishing_polynomial(field, &[1, 258]),
        Err(ZkError::DuplicateDomainPoint { point: 1 })
    );
    let zero = R1csConstraint::new(vec![], vec![], vec![]);
    let one = R1csConstraint::new(vec![(0, 1)], vec![(0, 1)], vec![(0, 1)]);
    let mut constraints = vec![zero.clone(); MAX_FINITE_FIELD_DEGREE];
    constraints[0] = one;
    let system = R1csSystem::new(field, 1, constraints).unwrap();
    let qap = Qap::from_r1cs(&system).unwrap();
    assert_eq!(qap.vanishing().degree(), Some(MAX_FINITE_FIELD_DEGREE));
    assert_eq!(
        qap.witness_quotient(&[1]).unwrap().unwrap().degree(),
        Some(MAX_FINITE_FIELD_DEGREE - 2)
    );
    let binary = R1csSystem::new(PrimeField::new(2).unwrap(), 1, vec![zero; 3]).unwrap();
    assert_eq!(
        Qap::from_r1cs(&binary),
        Err(ZkError::FieldDomainTooSmall {
            rows: 3,
            characteristic: 2
        })
    );
}
