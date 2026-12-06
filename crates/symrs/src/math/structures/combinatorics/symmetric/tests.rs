use super::*;
use SymmetricBasis::{Complete, Elementary, Monomial, PowerSum, Schur};

const BASES: [SymmetricBasis; 5] = [Monomial, PowerSum, Elementary, Complete, Schur];

fn element(basis: SymmetricBasis, index: &[usize]) -> SymmetricFunction {
    SymmetricFunction::basis_element(basis, index).unwrap()
}

fn expansion(basis: SymmetricBasis, terms: &[(&[usize], i64)]) -> SymmetricFunction {
    SymmetricFunction::from_terms(
        basis,
        terms
            .iter()
            .map(|(index, n)| (index.to_vec(), BigRational::from_integer((*n).into()))),
    )
    .unwrap()
}

#[test]
fn kostka_jacobi_trudi_and_character_values() {
    let s21 = element(Schur, &[2, 1]);
    assert_eq!(
        s21.convert(Monomial),
        expansion(Monomial, &[(&[2, 1], 1), (&[1, 1, 1], 2)])
    );
    for basis in [Complete, Elementary] {
        assert_eq!(
            s21.convert(basis),
            expansion(basis, &[(&[2, 1], 1), (&[3], -1)])
        );
    }
    assert_eq!(
        s21.convert(PowerSum),
        SymmetricFunction::from_terms(
            PowerSum,
            [
                (vec![1, 1, 1], BigRational::new(1.into(), 3.into())),
                (vec![3], BigRational::new((-1).into(), 3.into())),
            ]
        )
        .unwrap()
    );
    let s22 = element(Schur, &[2, 2]);
    assert_eq!(
        s22.convert(Complete),
        expansion(Complete, &[(&[2, 2], 1), (&[3, 1], -1)])
    );
    assert_eq!(
        s22.convert(PowerSum),
        SymmetricFunction::from_terms(
            PowerSum,
            [
                (vec![1, 1, 1, 1], BigRational::new(1.into(), 12.into())),
                (vec![2, 2], BigRational::new(1.into(), 4.into())),
                (vec![3, 1], BigRational::new((-1).into(), 3.into())),
            ]
        )
        .unwrap()
    );
}

#[test]
fn basis_changes_are_path_independent_through_degree_seven() {
    for degree in 0..=7 {
        for index in shapes(degree) {
            let schur = element(Schur, &index);
            let expansions = BASES.map(|basis| schur.convert(basis));
            for source in &expansions {
                for target in &expansions {
                    assert_eq!(
                        &source.convert(target.basis()),
                        target,
                        "index {index:?}, source {:?}",
                        source.basis()
                    );
                }
            }
        }
    }
}

#[test]
fn lattice_schur_products_agree_with_independent_jacobi_trudi_products() {
    for left_degree in 0..=7 {
        for right_degree in 0..=7 - left_degree {
            for left in shapes(left_degree) {
                let s_left = element(Schur, &left);
                let h_left = s_left.convert(Complete);
                for right in shapes(right_degree) {
                    let s_right = element(Schur, &right);
                    let h_right = s_right.convert(Complete);
                    let independent = h_left.multiply(&h_right).unwrap().convert(Schur);
                    assert_eq!(
                        s_left.multiply(&s_right).unwrap(),
                        independent,
                        "indices {left:?}, {right:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn skew_and_littlewood_richardson_multiplicities() {
    assert_eq!(
        littlewood_richardson(&[2, 1], &[2, 1], &[3, 2, 1]).unwrap(),
        BigInt::from(2)
    );
    assert_eq!(
        littlewood_richardson(&[2, 1], &[2, 1], &[6]).unwrap(),
        BigInt::zero()
    );
    assert_eq!(
        littlewood_richardson(&[2], &[1], &[4]).unwrap(),
        BigInt::zero()
    );
    assert_eq!(
        skew_schur(&[3, 2, 1], &[2, 1]).unwrap(),
        expansion(Schur, &[(&[3], 1), (&[2, 1], 2), (&[1, 1, 1], 1),])
    );
    assert_eq!(skew_schur(&[3, 1], &[2, 2]).unwrap(), expansion(Schur, &[]));
    assert_eq!(skew_schur(&[2, 2], &[2, 2]).unwrap(), element(Schur, &[]));
    let skew = skew_schur(&[4, 2, 1], &[2, 1]).unwrap();
    assert_eq!(skew.omega(), skew_schur(&[3, 2, 1, 1], &[2, 1]).unwrap());
}

#[test]
fn hall_orthogonality_duality_and_omega() {
    for degree in 0..=5 {
        let partitions = shapes(degree);
        for left in &partitions {
            for right in &partitions {
                let delta = BigRational::from_integer(u8::from(left == right).into());
                assert_eq!(
                    element(Schur, left).hall_pairing(&element(Schur, right)),
                    delta
                );
                assert_eq!(
                    element(Complete, left).hall_pairing(&element(Monomial, right)),
                    delta
                );
            }
        }
    }
    let p221 = element(PowerSum, &[2, 2, 1]);
    assert_eq!(
        p221.hall_pairing(&p221),
        BigRational::from_integer(8.into())
    );
    assert_eq!(
        p221.hall_pairing(&element(PowerSum, &[5])),
        BigRational::zero()
    );
    assert_eq!(
        element(PowerSum, &[2, 1]).omega(),
        expansion(PowerSum, &[(&[2, 1], -1)])
    );
    assert_eq!(
        element(Complete, &[3, 1]).omega().convert(Elementary),
        element(Elementary, &[3, 1])
    );
    assert_eq!(element(Schur, &[3, 2]).omega(), element(Schur, &[2, 2, 1]));
    let source = expansion(Schur, &[(&[], -2), (&[2], 3), (&[4, 1], 1)]);
    for basis in BASES {
        let in_basis = source.convert(basis);
        assert_eq!(in_basis.omega(), source.omega().convert(basis));
        assert_eq!(in_basis.omega().omega(), in_basis);
    }
}

#[test]
fn adams_and_schur_plethysm_include_scalars_and_mixed_degrees() {
    let s2 = element(Schur, &[2]);
    let e2 = element(Schur, &[1, 1]);
    assert_eq!(
        s2.plethysm(&s2).unwrap(),
        expansion(Schur, &[(&[4], 1), (&[2, 2], 1)])
    );
    assert_eq!(e2.plethysm(&s2).unwrap(), element(Schur, &[3, 1]));
    assert_eq!(
        s2.plethysm(&e2).unwrap(),
        expansion(Schur, &[(&[2, 2], 1), (&[1, 1, 1, 1], 1)])
    );
    let p2 = element(PowerSum, &[2]);
    assert_eq!(
        p2.plethysm(&s2).unwrap().convert(Schur),
        s2.adams(2).unwrap()
    );
    assert_eq!(
        s2.adams(2).unwrap().convert(PowerSum),
        SymmetricFunction::from_terms(
            PowerSum,
            [
                (vec![4], BigRational::new(1.into(), 2.into())),
                (vec![2, 2], BigRational::new(1.into(), 2.into())),
            ]
        )
        .unwrap()
    );
    let mixed = expansion(Schur, &[(&[], 1), (&[1], 1)]);
    assert_eq!(
        s2.plethysm(&mixed).unwrap(),
        expansion(Schur, &[(&[], 1), (&[1], 1), (&[2], 1)])
    );
    assert_eq!(
        s2.plethysm(&expansion(Schur, &[(&[], 2)])).unwrap(),
        expansion(Schur, &[(&[], 3)])
    );
    assert_eq!(
        p2.plethysm(&expansion(PowerSum, &[(&[1], -1)])).unwrap(),
        expansion(PowerSum, &[(&[2], -1)])
    );
    let unit = element(Schur, &[]);
    let zero = expansion(Schur, &[]);
    assert_eq!(unit.adams(usize::MAX).unwrap(), unit);
    assert_eq!(unit.plethysm(&zero).unwrap(), unit);
    assert_eq!(s2.plethysm(&zero).unwrap(), zero);
}

#[test]
fn degree_cap_preserves_exact_values_and_rejects_unrepresentable_requests() {
    let degree = MAX_SYMMETRIC_DEGREE;
    let row = element(Schur, &[degree]);
    let column = element(Schur, &vec![1; degree]);
    assert_eq!(row.convert(Complete), element(Complete, &[degree]));
    assert_eq!(column.convert(Elementary), element(Elementary, &[degree]));
    assert_eq!(row.convert(Elementary).convert(Schur), row);
    assert_eq!(column.convert(Complete).convert(Schur), column);
    let p_n = element(PowerSum, &[degree]).convert(Schur);
    assert_eq!(p_n.terms().count(), degree);
    for leg in 0..degree {
        let mut hook = vec![degree - leg];
        hook.extend(std::iter::repeat_n(1, leg));
        let sign = if leg.is_multiple_of(2) { 1 } else { -1 };
        assert_eq!(
            p_n.coefficient(&hook),
            BigRational::from_integer(sign.into())
        );
    }
    assert_eq!(
        element(Schur, &[6, 6])
            .convert(Monomial)
            .coefficient(&[1; 12]),
        BigRational::from_integer(132.into())
    );
    assert_eq!(
        row.multiply(&element(Schur, &[1])),
        Err(SymmetricError::DegreeLimitExceeded {
            requested: degree + 1
        })
    );
    assert_eq!(
        row.plethysm(&element(Schur, &[2])),
        Err(SymmetricError::DegreeLimitExceeded {
            requested: degree * 2
        })
    );
    assert_eq!(
        row.adams(usize::MAX),
        Err(SymmetricError::DegreeLimitExceeded {
            requested: usize::MAX
        })
    );
    assert_eq!(row.adams(0), Err(SymmetricError::InvalidAdamsOrder));
    assert_eq!(
        SymmetricFunction::basis_element(Schur, &[usize::MAX, 1]),
        Err(SymmetricError::DegreeLimitExceeded {
            requested: usize::MAX
        })
    );
    assert_eq!(
        SymmetricFunction::basis_element(Schur, &[1, 2]),
        Err(SymmetricError::InvalidPartition)
    );
    assert_eq!(
        skew_schur(&[2, 0], &[]),
        Err(SymmetricError::InvalidPartition)
    );
}

#[test]
fn sparse_fractional_input_is_canonical_and_multiplies_across_bases() {
    let left = SymmetricFunction::from_terms(
        Monomial,
        [
            (vec![2, 1], BigRational::new_raw(2.into(), (-4).into())),
            (vec![2, 1], BigRational::new(1.into(), 2.into())),
            (vec![1], BigRational::new_raw(2.into(), 4.into())),
        ],
    )
    .unwrap();
    assert_eq!(left.degree(), 1);
    assert_eq!(left.terms().count(), 1);
    let right = element(PowerSum, &[1]);
    let product = left.multiply(&right).unwrap();
    assert_eq!(product.basis(), Monomial);
    assert_eq!(
        product.coefficient(&[2]),
        BigRational::new(1.into(), 2.into())
    );
    assert_eq!(product.coefficient(&[1, 1]), BigRational::one());
    assert_eq!(
        SymmetricFunction::from_terms(
            Monomial,
            [(vec![1], BigRational::new_raw(1.into(), 0.into()))]
        ),
        Err(SymmetricError::ZeroDenominator { index: 0 })
    );
}
