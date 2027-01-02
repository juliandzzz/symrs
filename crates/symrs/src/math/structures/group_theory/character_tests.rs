use num_bigint::BigUint;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive};

use crate::math::permutation_group::Permutation;

use super::{BsgsGroup, CharacterTable, CharacterTableError, CharacterTableLimits, SpechtModule};

#[test]
fn every_specht_matrix_trace_through_s5_matches_an_exact_dixon_row() {
    for n in 0..=5 {
        let table = CharacterTable::new(&symmetric(n)).unwrap();
        let mut unmatched: Vec<_> = table
            .irreducibles()
            .iter()
            .map(|row| {
                row.iter()
                    .map(|entry| entry.as_rational().unwrap())
                    .collect::<Vec<_>>()
            })
            .collect();
        for partition in partitions(n, n) {
            let module = SpechtModule::new(&partition).unwrap();
            let traces: Vec<_> = table
                .classes()
                .iter()
                .map(|class| {
                    let representative = class.representative();
                    let matrix = module.seminormal_matrix(representative).unwrap();
                    let trace: BigRational =
                        matrix.iter().enumerate().map(|(i, row)| &row[i]).sum();
                    assert!(trace.is_integer());
                    assert_eq!(
                        trace.to_integer(),
                        module.character(representative).unwrap()
                    );
                    trace
                })
                .collect();
            let matched = unmatched
                .iter()
                .position(|row| row == &traces)
                .unwrap_or_else(|| panic!("no Dixon character of S_{n} matches {partition:?}"));
            unmatched.swap_remove(matched);
        }
        assert!(unmatched.is_empty());
    }
}

fn partitions(degree: usize, max_part: usize) -> Vec<Vec<usize>> {
    if degree == 0 {
        return vec![vec![]];
    }
    (1..=degree.min(max_part))
        .flat_map(|first| {
            partitions(degree - first, first)
                .into_iter()
                .map(move |tail| std::iter::once(first).chain(tail).collect())
        })
        .collect()
}

#[test]
fn specht_matrix_preserves_the_order_of_permutation_composition() {
    let left = cycle(4, &[0, 1, 2]);
    let right = cycle(4, &[1, 2, 3]);
    let composed = left.compose(&right).unwrap();
    assert_ne!(composed, right.compose(&left).unwrap());
    for partition in partitions(4, 4) {
        let module = SpechtModule::new(&partition).unwrap();
        let a = module.seminormal_matrix(&left).unwrap();
        let b = module.seminormal_matrix(&right).unwrap();
        let product = module.seminormal_matrix(&composed).unwrap();
        for (row, entries) in product.iter().enumerate() {
            for (column, entry) in entries.iter().enumerate() {
                let expected: BigRational =
                    a[row].iter().zip(&b).map(|(x, y)| x * &y[column]).sum();
                assert_eq!(entry, &expected);
            }
        }
    }
}

#[test]
fn dixon_tables_satisfy_both_orthogonality_relations_and_known_degrees() {
    let q8 = quaternion_group();
    let (a4, a5) = (alternating(4), alternating(5));
    let cases: [(BsgsGroup, &[usize]); 9] = [
        (BsgsGroup::new(0, &[]).unwrap(), &[1]),
        (cyclic(5), &[1, 1, 1, 1, 1]),
        (dihedral(5), &[1, 1, 2, 2]),
        (q8, &[1, 1, 1, 1, 2]),
        (symmetric(3), &[1, 1, 2]),
        (a4, &[1, 1, 1, 3]),
        (symmetric(4), &[1, 1, 2, 3, 3]),
        (a5, &[1, 3, 3, 4, 5]),
        (symmetric(5), &[1, 1, 4, 4, 5, 5, 6]),
    ];
    for (group, degrees) in cases {
        let table = CharacterTable::new(&group).unwrap();
        let actual: Vec<_> = table
            .irreducibles()
            .iter()
            .map(|row| {
                row[0]
                    .as_rational()
                    .unwrap()
                    .to_integer()
                    .to_usize()
                    .unwrap()
            })
            .collect();
        assert_eq!(actual, degrees);
        let sum_of_squares: usize = actual.iter().map(|degree| degree * degree).sum();
        assert_eq!(group.order(), &BigUint::from(sum_of_squares));
        assert!(table.verify_row_orthogonality());
        assert!(table.verify_column_orthogonality());
    }
}

#[test]
fn cyclotomic_lift_preserves_nonrational_a5_and_c5_entries() {
    let a5 = CharacterTable::new(&alternating(5)).unwrap();
    let five_cycle = a5.class_index(&cycle(5, &[0, 1, 2, 3, 4])).unwrap();
    let positive_or_negative = [
        &a5.irreducibles()[1][five_cycle],
        &a5.irreducibles()[2][five_cycle],
    ];
    assert_ne!(positive_or_negative[0], positive_or_negative[1]);
    for value in positive_or_negative {
        assert!(value.as_rational().is_none());
        assert_eq!(value.conjugate(), *value);
        let polynomial = value
            .checked_mul(value)
            .unwrap()
            .checked_add(&value.scale(&(-BigRational::one())))
            .unwrap();
        assert_eq!(polynomial.as_rational(), Some(BigRational::one()));
    }
    let c5 = CharacterTable::new(&cyclic(5)).unwrap();
    let generator = c5.class_index(&cycle(5, &[0, 1, 2, 3, 4])).unwrap();
    assert!(
        c5.irreducibles().iter().any(
            |row| row[generator].coefficients() == [BigRational::default(), BigRational::one()]
        )
    );
}

#[test]
fn tensor_product_and_frobenius_schur_detect_real_complex_and_quaternionic_types() {
    let s3 = CharacterTable::new(&symmetric(3)).unwrap();
    assert_eq!(s3.tensor_product(2, 2).unwrap(), vec![BigUint::ONE; 3]);
    assert_eq!(s3.frobenius_schur_indicator(2).unwrap(), 1);
    let q8 = CharacterTable::new(&quaternion_group()).unwrap();
    assert_eq!(q8.frobenius_schur_indicator(4).unwrap(), -1);
    assert_eq!(
        q8.tensor_product(4, 4).unwrap(),
        vec![
            1u32.into(),
            1u32.into(),
            1u32.into(),
            1u32.into(),
            0u32.into()
        ]
    );
    let c3 = CharacterTable::new(&cyclic(3)).unwrap();
    let mut indicators: Vec<_> = (0..3)
        .map(|row| c3.frobenius_schur_indicator(row).unwrap())
        .collect();
    indicators.sort_unstable();
    assert_eq!(indicators, [0, 0, 1]);
}

#[test]
fn induction_and_restriction_over_different_conductors_are_reciprocal() {
    let s3 = CharacterTable::new(&symmetric(3)).unwrap();
    let c3 = CharacterTable::new(&cyclic(3)).unwrap();
    let nontrivial = c3
        .irreducibles()
        .iter()
        .find(|row| row[1].as_rational().is_none())
        .unwrap();
    let induced = s3.induce_from(&c3, nontrivial).unwrap();
    assert_eq!(induced, s3.irreducibles()[2]);
    let restricted = s3.restrict_to(&induced, &c3).unwrap();
    assert_eq!(
        c3.inner_product(&restricted, nontrivial)
            .unwrap()
            .as_rational(),
        Some(BigRational::one())
    );
    assert!(s3.verify_frobenius_reciprocity(&c3).unwrap());
    assert!(matches!(
        c3.induce_from(&s3, &induced),
        Err(CharacterTableError::NotSubgroup)
    ));
    let a5 = CharacterTable::new(&alternating(5)).unwrap();
    let c5 = CharacterTable::new(&cyclic(5)).unwrap();
    assert!(a5.verify_frobenius_reciprocity(&c5).unwrap());
}

#[test]
fn configured_character_limits_and_indices_are_checked() {
    let s3 = symmetric(3);
    assert!(matches!(
        CharacterTable::with_limits(&s3, CharacterTableLimits::default().with_max_order(5)),
        Err(CharacterTableError::Bsgs(_))
    ));
    assert!(matches!(
        CharacterTable::with_limits(&s3, CharacterTableLimits::default().with_max_classes(2)),
        Err(CharacterTableError::ClassLimit {
            classes: 3,
            limit: 2
        })
    ));
    assert!(matches!(
        CharacterTable::with_limits(&s3, CharacterTableLimits::default().with_max_prime(5)),
        Err(CharacterTableError::SplittingPrimeLimit {
            order: 6,
            exponent: 6,
            limit: 5
        })
    ));
    let table = CharacterTable::new(&s3).unwrap();
    assert!(matches!(
        table.inner_product(&[], &table.irreducibles()[0]),
        Err(CharacterTableError::WrongClassCount { .. })
    ));
    assert_eq!(
        table.frobenius_schur_indicator(3),
        Err(CharacterTableError::CharacterIndex(3))
    );
}

fn cyclic(n: usize) -> BsgsGroup {
    BsgsGroup::new(n, &[cycle(n, &(0..n).collect::<Vec<_>>())]).unwrap()
}

fn dihedral(n: usize) -> BsgsGroup {
    BsgsGroup::new(
        n,
        &[
            cycle(n, &(0..n).collect::<Vec<_>>()),
            Permutation::new((0..n).map(|point| (n - point) % n).collect::<Vec<_>>()).unwrap(),
        ],
    )
    .unwrap()
}

fn symmetric(n: usize) -> BsgsGroup {
    let generators: Vec<_> = (1..n).map(|point| cycle(n, &[0, point])).collect();
    BsgsGroup::new(n, &generators).unwrap()
}

fn alternating(n: usize) -> BsgsGroup {
    let generators: Vec<_> = (2..n).map(|point| cycle(n, &[0, 1, point])).collect();
    BsgsGroup::new(n, &generators).unwrap()
}

fn quaternion_group() -> BsgsGroup {
    let i = Permutation::new(vec![2, 3, 1, 0, 6, 7, 5, 4]).unwrap();
    let j = Permutation::new(vec![4, 5, 7, 6, 1, 0, 2, 3]).unwrap();
    BsgsGroup::new(8, &[i, j]).unwrap()
}

fn cycle(n: usize, points: &[usize]) -> Permutation {
    let mut images: Vec<_> = (0..n).collect();
    for (&from, &to) in points.iter().zip(points.iter().cycle().skip(1)) {
        images[from] = to;
    }
    Permutation::new(images).unwrap()
}
