use symrs_algebra::modular::finite_field::PrimeField;

use super::*;

const LIMITS: GroebnerLimits = GroebnerLimits::new(100_000);

#[test]
fn mobius_transform_roundtrips_a_three_bit_sbox_and_solves_its_mq_fiber() {
    let sbox = [0, 1, 3, 6, 7, 4, 5, 2];
    let output = 5;
    let fiber: Vec<_> = (0..3)
        .map(|bit| {
            let values = sbox.map(|value| (value ^ output) & (1 << bit) != 0);
            let coordinate = BooleanPoly::from_truth_table(3, &values).unwrap();
            assert!(
                coordinate
                    .algebraic_degree()
                    .is_some_and(|degree| degree <= 2)
            );
            for (point, value) in values.into_iter().enumerate() {
                assert_eq!(coordinate.evaluate(point as u64).unwrap(), value);
            }
            coordinate
        })
        .collect();
    let basis = BooleanGroebnerBasis::compute(3, &fiber, LIMITS).unwrap();
    assert!(!basis.is_unit());
    for bit in 0..3 {
        let variable = BooleanPoly::from_monomials(3, &[1 << bit]).unwrap();
        let normal = basis.reduce(&variable, LIMITS).unwrap();
        let expected = if 6 & (1 << bit) != 0 { vec![0] } else { vec![] };
        assert_eq!(normal.monomials().collect::<Vec<_>>(), expected);
    }
}

#[test]
fn implicit_field_pairs_find_consequences_of_a_single_squarefree_generator() {
    let row = BooleanPoly::from_monomials(2, &[3, 0]).unwrap();
    let basis = BooleanGroebnerBasis::compute(2, &[row], LIMITS).unwrap();
    for bit in [1, 2] {
        let difference = BooleanPoly::from_monomials(2, &[bit, 0]).unwrap();
        assert_eq!(
            basis.reduce(&difference, LIMITS).unwrap().monomials().len(),
            0
        );
    }
}

#[test]
fn quotient_normal_forms_agree_with_explicit_field_equations_for_all_two_bit_pairs() {
    let field = PrimeField::new(2).unwrap();
    let polynomials: Vec<_> = (0_u64..16)
        .map(|support| {
            let masks: Vec<_> = (0..4).filter(|mask| support & (1 << mask) != 0).collect();
            BooleanPoly::from_monomials(2, &masks).unwrap()
        })
        .collect();
    let lift = |polynomial: &BooleanPoly| {
        FqPolynomial::new(
            field,
            2,
            polynomial
                .monomials()
                .map(|mask| (vec![mask & 1, mask >> 1], 1)),
        )
        .unwrap()
    };
    let x_field = FqPolynomial::new(field, 2, [(vec![2, 0], 1), (vec![1, 0], 1)]).unwrap();
    let y_field = FqPolynomial::new(field, 2, [(vec![0, 2], 1), (vec![0, 1], 1)]).unwrap();
    let monomials: Vec<_> = (0..4)
        .map(|mask| BooleanPoly::from_monomials(2, &[mask]).unwrap())
        .collect();
    for a in &polynomials {
        for b in &polynomials {
            let quotient =
                BooleanGroebnerBasis::compute(2, &[a.clone(), b.clone()], LIMITS).unwrap();
            let lifted = FqGroebnerBasis::compute(
                field,
                2,
                &[lift(a), lift(b), x_field.clone(), y_field.clone()],
                LIMITS,
            )
            .unwrap();
            for term in &monomials {
                let actual = quotient.reduce(term, LIMITS).unwrap();
                assert_eq!(lift(&actual), lifted.reduce(&lift(term), LIMITS).unwrap());
            }
        }
    }
}

#[test]
fn exact_five_element_field_basis_uses_grevlex_and_cancels_nonmonic_rows() {
    let field = PrimeField::new(5).unwrap();
    let polynomial = |terms| FqPolynomial::new(field, 2, terms).unwrap();
    let left = polynomial([(vec![2, 0], 2), (vec![0, 1], 7)]);
    let right = polynomial([(vec![1, 1], 1), (vec![0, 0], 1)]);
    let implied = polynomial([(vec![0, 2], 1), (vec![1, 0], 4)]);
    let basis = FqGroebnerBasis::compute(field, 2, &[left, right], LIMITS).unwrap();
    assert_eq!(basis.polynomials().len(), 3);
    assert!(
        basis
            .polynomials()
            .all(|row| row.terms().next().unwrap().1 == 1)
    );
    assert_eq!(basis.reduce(&implied, LIMITS).unwrap().terms().len(), 0);
    let grevlex = FqPolynomial::new(field, 3, [(vec![1, 0, 1], 1), (vec![0, 2, 0], 1)]).unwrap();
    assert_eq!(grevlex.terms().next(), Some((&[0, 2, 0][..], 1)));
}

#[test]
fn ring_boundaries_and_budget_exhaustion_are_not_silent() {
    assert!(matches!(
        BooleanPoly::from_truth_table(2, &[false; 3]),
        Err(GroebnerError::TruthTableSize { .. })
    ));
    assert!(matches!(
        BooleanPoly::from_monomials(2, &[4]),
        Err(GroebnerError::MaskOutOfRange { .. })
    ));
    let bit63 = BooleanPoly::from_monomials(64, &[1 << 63]).unwrap();
    assert!(bit63.evaluate(1 << 63).unwrap());
    assert!(matches!(
        BooleanGroebnerBasis::compute(64, &[bit63], GroebnerLimits::new(1)),
        Err(GroebnerError::WorkLimit { max_work: 1 })
    ));
    let f3 = PrimeField::new(3).unwrap();
    let f5 = PrimeField::new(5).unwrap();
    let x = FqPolynomial::new(f3, 1, [(vec![1], 1)]).unwrap();
    assert!(matches!(
        FqGroebnerBasis::compute(f5, 1, std::slice::from_ref(&x), LIMITS),
        Err(GroebnerError::FieldMismatch)
    ));
    assert!(matches!(
        FqGroebnerBasis::compute(f3, 1, &[x], GroebnerLimits::new(1)),
        Err(GroebnerError::WorkLimit { max_work: 1 })
    ));
    assert!(matches!(
        FqPolynomial::new(f3, 2, [(vec![1], 1)]),
        Err(GroebnerError::VariableCount {
            expected: 2,
            actual: 1
        })
    ));
}
