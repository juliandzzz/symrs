use std::collections::HashSet;

use super::*;
use crate::math::permutation_group::PermutationGroup;

#[test]
fn symmetric_groups_have_exact_orders_and_arbitrary_point_stabilizers() {
    let generators = [cycle(10, &[3, 4]), cycle(10, &(0..10).collect::<Vec<_>>())];
    let group = BsgsGroup::new(10, &generators).unwrap();
    assert_eq!(group.order(), &BigUint::from(3_628_800u32));
    assert_eq!(group.degree(), 10);
    assert_eq!(group.generators(), &generators);
    assert_eq!(group.transitivity_degree(), 10);
    assert!(group.is_primitive());
    assert_eq!(group.base().first(), Some(&3));
    for point in [3, 0] {
        let stabilizer = group.stabilizer(point).unwrap();
        assert_eq!(stabilizer.order(), &BigUint::from(362_880u32));
        assert!(
            stabilizer
                .strong_generators()
                .iter()
                .all(|g| g.images()[point] == point && group.contains(g))
        );
    }
    for depth in 0..=group.base().len() {
        let fixing_prefix = group
            .strong_generators()
            .iter()
            .filter(|g| {
                group.base()[..depth]
                    .iter()
                    .all(|&point| g.images()[point] == point)
            })
            .cloned()
            .collect::<Vec<_>>();
        let expected = (1..=10 - depth).product::<usize>();
        assert_eq!(
            BsgsGroup::new(10, &fixing_prefix).unwrap().order(),
            &BigUint::from(expected)
        );
    }
    let large = BsgsGroup::new(
        21,
        &[cycle(21, &[0, 1]), cycle(21, &(0..21).collect::<Vec<_>>())],
    )
    .unwrap();
    assert_eq!(
        large.order(),
        &(1u32..=21).map(BigUint::from).product::<BigUint>()
    );
    assert!(matches!(
        large.elements(usize::MAX),
        Err(BsgsError::OrderLimitExceeded { .. })
    ));
}

#[cfg(target_pointer_width = "64")]
#[test]
fn enumeration_rejects_vector_capacity_overflow() {
    let generators = [cycle(20, &[0, 1]), cycle(20, &(0..20).collect::<Vec<_>>())];
    let group = BsgsGroup::new(20, &generators).unwrap();
    let order = (1..=20).product::<usize>();
    assert_eq!(group.order(), &BigUint::from(order));
    assert!(
        matches!(group.elements(order), Err(BsgsError::EnumerationCapacity { order: failed, .. }) if failed == order)
    );
}

#[test]
fn alternating_and_mathieu_actions_have_expected_transitivity() {
    let generators = (2..8).map(|p| cycle(8, &[0, 1, p])).collect::<Vec<_>>();
    let alternating = BsgsGroup::new(8, &generators).unwrap();
    assert_eq!(alternating.order(), &BigUint::from(20_160u32));
    assert_eq!(alternating.transitivity_degree(), 6);
    assert!(alternating.contains(&cycle(8, &[3, 4, 5])));
    assert!(!alternating.contains(&cycle(8, &[3, 4])));

    let mathieu = BsgsGroup::new(
        11,
        &[
            cycle(11, &(0..11).collect::<Vec<_>>()),
            compose_same_degree(&cycle(11, &[2, 6, 10, 7]), &cycle(11, &[3, 9, 4, 5])),
        ],
    )
    .unwrap();
    assert_eq!(mathieu.order(), &BigUint::from(7_920u32));
    assert_eq!(mathieu.transitivity_degree(), 4);
    assert_eq!(
        mathieu.stabilizer(10).unwrap().order(),
        &BigUint::from(720u32)
    );
    assert!(mathieu.is_primitive());
}

#[test]
fn wreath_product_and_intransitive_blocks() {
    let swap = Permutation::new(vec![3, 4, 5, 0, 1, 2]).unwrap();
    let wreath = BsgsGroup::new(6, &[cycle(6, &[0, 1]), cycle(6, &[0, 1, 2]), swap]).unwrap();
    assert_eq!(wreath.order(), &BigUint::from(72u32));
    assert_eq!(wreath.transitivity_degree(), 1);
    assert!(!wreath.is_primitive());
    assert_eq!(wreath.minimal_block(&[1, 2, 1]).unwrap(), vec![0, 1, 2]);
    assert_eq!(
        wreath.minimal_block(&[1, 4]).unwrap(),
        (0..6).collect::<Vec<_>>()
    );

    let intransitive = BsgsGroup::new(5, &[cycle(5, &[0, 1]), cycle(5, &[2, 3])]).unwrap();
    assert_eq!(intransitive.orbits(), vec![vec![0, 1], vec![2, 3], vec![4]]);
    assert_eq!(intransitive.orbit(3).unwrap(), vec![2, 3]);
    assert_eq!(
        intransitive.minimal_block(&[0, 2]).unwrap(),
        vec![0, 1, 2, 3]
    );
    assert_eq!(intransitive.minimal_block(&[4]).unwrap(), vec![4]);
    assert!(!intransitive.is_transitive());
    assert!(!intransitive.is_primitive());
}

#[test]
fn small_groups_match_explicit_closure_and_stabilizers() {
    let all_permutations = PermutationGroup::symmetric_group(4).unwrap();
    let permutations = all_permutations.elements();
    let generator_pairs = permutations.iter().flat_map(|left| {
        permutations
            .iter()
            .map(move |right| [left.clone(), right.clone()])
    });
    for generators in generator_pairs {
        let explicit = PermutationGroup::generated(4, &generators).unwrap();
        let group = BsgsGroup::new(4, &generators).unwrap();
        let elements = group.elements(explicit.order()).unwrap();
        assert_eq!(elements[0], Permutation::identity(4));
        assert_eq!(
            elements,
            BsgsGroup::new(4, &generators)
                .unwrap()
                .elements(explicit.order())
                .unwrap()
        );
        assert_eq!(elements.len(), explicit.order());
        assert_eq!(
            elements.iter().collect::<HashSet<_>>(),
            explicit.elements().iter().collect()
        );
        assert!(matches!(
            group.elements(explicit.order() - 1),
            Err(BsgsError::OrderLimitExceeded { .. })
        ));
        for permutation in all_permutations.elements() {
            assert_eq!(group.contains(permutation), explicit.contains(permutation));
        }
        for point in 0..4 {
            let expected = explicit.stabilizer(point).unwrap();
            let actual = group.stabilizer(point).unwrap();
            assert_eq!(
                actual
                    .elements(expected.order())
                    .unwrap()
                    .iter()
                    .collect::<HashSet<_>>(),
                expected.elements().iter().collect()
            );
        }
        for seed in 1u8..16 {
            let intersection = (1u8..16)
                .filter(|block| block & seed == seed)
                .filter(|&block| {
                    explicit.elements().iter().all(|p| {
                        let image = (0..4)
                            .filter(|point| block & (1 << point) != 0)
                            .fold(0u8, |mask, point| mask | (1 << p.images()[point]));
                        block == image || block & image == 0
                    })
                })
                .fold(0b1111, |intersection, block| intersection & block);
            let points = (0..4)
                .filter(|point| seed & (1 << point) != 0)
                .collect::<Vec<_>>();
            let expected = (0..4)
                .filter(|point| intersection & (1 << point) != 0)
                .collect::<Vec<_>>();
            assert_eq!(group.minimal_block(&points).unwrap(), expected);
        }
    }
}

#[test]
fn random_digits_give_each_element_once_and_reject_biased_words() {
    let group = BsgsGroup::new(3, &[cycle(3, &[0, 1]), cycle(3, &[0, 1, 2])]).unwrap();
    let mut sampled = HashSet::new();
    for first in 3..6 {
        for second in 0..2 {
            let mut words = [first, second].into_iter();
            assert!(sampled.insert(group.random_element(|| words.next().unwrap())));
            assert_eq!(words.next(), None);
        }
    }
    assert_eq!(sampled, group.elements(6).unwrap().into_iter().collect());
    let mut words = [0, 3, 0].into_iter();
    assert_eq!(
        group.random_element(|| words.next().unwrap()),
        Permutation::identity(3)
    );
    assert_eq!(words.next(), None);
}

#[test]
fn validates_degrees_points_and_empty_seeds() {
    let empty = BsgsGroup::new(0, &[]).unwrap();
    assert_eq!(empty.elements(1).unwrap(), vec![Permutation::identity(0)]);
    assert_eq!(
        empty.random_element(|| panic!("the trivial group draws no random words")),
        Permutation::identity(0)
    );
    assert!(empty.base().is_empty());
    assert!(empty.orbits().is_empty());
    assert!(!empty.is_transitive());
    assert!(!empty.is_primitive());
    let singleton = BsgsGroup::new(1, &[Permutation::identity(1)]).unwrap();
    assert!(singleton.is_primitive());
    assert_eq!(singleton.transitivity_degree(), 1);
    assert!(!empty.contains(&Permutation::identity(1)));
    assert!(matches!(
        BsgsGroup::new(0, &[Permutation::identity(1)]),
        Err(BsgsError::GeneratorDegreeMismatch {
            index: 0,
            actual: 1,
            expected: 0
        })
    ));
    assert!(matches!(
        empty.stabilizer(0),
        Err(BsgsError::PointOutOfRange {
            point: 0,
            degree: 0
        })
    ));
    assert!(matches!(
        empty.orbit(0),
        Err(BsgsError::PointOutOfRange { .. })
    ));
    assert!(matches!(
        empty.minimal_block(&[]),
        Err(BsgsError::EmptyBlockSeed)
    ));
    assert!(matches!(
        singleton.minimal_block(&[0, 1]),
        Err(BsgsError::PointOutOfRange {
            point: 1,
            degree: 1
        })
    ));
}

fn cycle(degree: usize, points: &[usize]) -> Permutation {
    let mut images = (0..degree).collect::<Vec<_>>();
    for (&point, &next) in points.iter().zip(points.iter().cycle().skip(1)) {
        images[point] = next;
    }
    Permutation::new(images).unwrap()
}
