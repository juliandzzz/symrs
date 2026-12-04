use super::*;

#[test]
fn classes_partition_the_group_and_representatives_are_stable() {
    let group = alternating_four();
    let limits = GroupStructureLimits::default();
    let elements = group.elements(limits.max_order).unwrap();
    let partition = group.class_partition(limits.max_order).unwrap();
    let classes = partition.classes();
    let identity = Permutation::identity(4);
    assert_eq!(partition.class_index(&identity), Some(0));
    assert_eq!(classes[0].representative(), &identity);
    assert_eq!(classes[0].size(), 1);
    assert_eq!(partition.class_index(&cycle(4, &[0, 1])), None);
    assert!(
        classes
            .windows(2)
            .all(|pair| { pair[0].representative().images() < pair[1].representative().images() })
    );
    let size_profile = |classes: &[ConjugacyClass]| {
        let mut sizes: Vec<_> = classes.iter().map(ConjugacyClass::size).collect();
        sizes.sort_unstable();
        sizes
    };
    assert_eq!(size_profile(classes), [1, 3, 4, 4]);
    let mut assignments = vec![0; classes.len()];
    for element in &elements {
        let index = partition.class_index(element).unwrap();
        assignments[index] += 1;
        let representative = classes[index].representative();
        assert!(representative.images() <= element.images());
        assert!(
            elements
                .iter()
                .any(|g| &conjugate(g, representative, &g.inverse()) == element)
        );
    }
    assert_eq!(
        assignments,
        classes.iter().map(ConjugacyClass::size).collect::<Vec<_>>()
    );
    let reversed = group.generators().iter().rev().cloned().collect::<Vec<_>>();
    assert_eq!(
        BsgsGroup::new(4, &reversed)
            .unwrap()
            .conjugacy_classes(limits)
            .unwrap(),
        classes
    );
}

#[test]
fn centralizer_and_normalizer_differ_for_the_same_subgroup() {
    let limits = GroupStructureLimits::default();
    let (group, rotation) = dihedral_eight();
    let cyclic = BsgsGroup::new(4, std::slice::from_ref(&rotation)).unwrap();
    let center = group.center(limits).unwrap();
    let centralizer = group.centralizer(&rotation, limits).unwrap();
    let normalizer = group.normalizer(&cyclic, limits).unwrap();
    assert_eq!(
        orders(&[center.clone(), centralizer.clone(), normalizer]),
        [2, 4, 8]
    );
    assert!(center.contains(&power(&rotation, 2)));
    assert_eq!(
        group.subgroup_centralizer(&cyclic, limits).unwrap().order(),
        centralizer.order()
    );
    for g in group.elements(limits.max_order).unwrap() {
        let commutes =
            |a: &Permutation, b: &Permutation| a.compose(b).unwrap() == b.compose(a).unwrap();
        assert_eq!(centralizer.contains(&g), commutes(&g, &rotation));
        assert_eq!(
            center.contains(&g),
            group.generators().iter().all(|h| commutes(&g, h))
        );
    }
    let symmetric = symmetric_four();
    let swap = BsgsGroup::new(4, &[cycle(4, &[0, 1])]).unwrap();
    assert_eq!(
        symmetric.normalizer(&swap, limits).unwrap().order(),
        &BigUint::from(4u8)
    );
}

#[test]
fn commutator_subgroup_matches_all_element_pairs_for_a_nonnormal_subgroup() {
    let group = symmetric_four();
    let swap = cycle(4, &[0, 1]);
    let subgroup = BsgsGroup::new(4, std::slice::from_ref(&swap)).unwrap();
    let closure = group.normal_closure(&[swap]).unwrap();
    assert_eq!(closure.order(), group.order());
    let actual = group.commutator_subgroup(&subgroup).unwrap();
    let mut commutators = Vec::new();
    for g in group.elements(24).unwrap() {
        for h in subgroup.elements(2).unwrap() {
            commutators.push(
                g.compose(&h)
                    .unwrap()
                    .compose(&g.inverse())
                    .unwrap()
                    .compose(&h.inverse())
                    .unwrap(),
            );
        }
    }
    let expected = BsgsGroup::new(4, &commutators).unwrap();
    assert_eq!(actual.order(), expected.order());
    assert!(expected.generators().iter().all(|g| actual.contains(g)));
    assert_eq!(actual.order(), &BigUint::from(12u8));
}

#[test]
fn derived_and_lower_central_series_stop_at_the_first_fixed_subgroup() {
    let symmetric = symmetric_four();
    assert_eq!(orders(&symmetric.derived_series()), [24, 12, 4, 1]);
    assert_eq!(orders(&symmetric.lower_central_series()), [24, 12]);
    assert!(symmetric.is_solvable());
    assert!(!symmetric.is_nilpotent());
    let (dihedral, _) = dihedral_eight();
    assert_eq!(orders(&dihedral.lower_central_series()), [8, 2, 1]);
    assert!(dihedral.is_nilpotent());
    let simple = BsgsGroup::new(5, &[cycle(5, &[0, 1, 2]), cycle(5, &[0, 1, 2, 3, 4])]).unwrap();
    assert_eq!(orders(&simple.derived_series()), [60]);
    assert!(!simple.is_solvable());
    assert!(!simple.is_nilpotent());
}

#[test]
fn sylow_subgroup_orders_and_normalizer_indices_are_correct() {
    let limits = GroupStructureLimits::default();
    let symmetric = symmetric_four();
    for (prime, order) in [(2, 8), (3, 3), (5, 1)] {
        let sylow = symmetric.sylow_subgroup(prime, limits).unwrap();
        assert_eq!(orders(std::slice::from_ref(&sylow)), [order]);
        assert!(sylow.generators().iter().all(|g| symmetric.contains(g)));
        let normalizer = symmetric.normalizer(&sylow, limits).unwrap();
        let index = symmetric.order() / normalizer.order();
        assert_eq!((index % prime), BigUint::from(1u8));
    }
    // A₄ has no element of order four: its Sylow 2-subgroup requires extension.
    let alternating = alternating_four();
    let klein_four = alternating.sylow_subgroup(2, limits).unwrap();
    assert_eq!(orders(std::slice::from_ref(&klein_four)), [4]);
    assert!(
        klein_four
            .elements(4)
            .unwrap()
            .iter()
            .all(|g| power(g, 2) == Permutation::identity(4))
    );
    let (dihedral, _) = dihedral_eight();
    assert_eq!(
        dihedral
            .sylow_subgroup(2, limits.with_max_order(0))
            .unwrap()
            .order(),
        dihedral.order()
    );
    assert!(matches!(
        symmetric.sylow_subgroup(4, limits),
        Err(GroupStructureError::NotPrime { prime: 4 })
    ));
}

#[test]
fn quotient_uses_the_index_and_rejects_nonnormal_subgroups() {
    let symmetric = symmetric_four();
    let alternating = alternating_four();
    let limits = GroupStructureLimits::default();
    let sign = symmetric
        .quotient(&alternating, limits.with_max_order(2))
        .unwrap();
    assert_eq!(sign.degree(), 2);
    assert_eq!(sign.order(), &BigUint::from(2u8));
    let klein_four = alternating.derived_subgroup();
    let quotient = symmetric
        .quotient(&klein_four, limits.with_max_order(6))
        .unwrap();
    assert_eq!(quotient.degree(), 6);
    assert_eq!(orders(&quotient.derived_series()), [6, 3, 1]);
    assert!(
        matches!(symmetric.quotient(&klein_four, limits.with_max_order(5)),
        Err(GroupStructureError::QuotientIndexLimitExceeded { index, limit: 5 }) if index == BigUint::from(6u8))
    );
    let subgroup = BsgsGroup::new(4, &[cycle(4, &[0, 1])]).unwrap();
    assert!(matches!(
        symmetric.quotient(&subgroup, limits),
        Err(GroupStructureError::NotNormal)
    ));
}

#[test]
fn composition_series_has_simple_factors_including_a_nonabelian_simple_factor() {
    let limits = GroupStructureLimits::default();
    let series = symmetric_four().composition_series(limits).unwrap();
    assert_eq!(orders(&series), [24, 12, 4, 2, 1]);
    let factors: Vec<_> = series
        .windows(2)
        .map(|pair| pair[0].quotient(&pair[1], limits).unwrap())
        .collect();
    assert_eq!(orders(&factors), [2, 3, 2, 2]);
    let simple = BsgsGroup::new(5, &[cycle(5, &[0, 1, 2]), cycle(5, &[0, 1, 2, 3, 4])]).unwrap();
    assert_eq!(orders(&simple.composition_series(limits).unwrap()), [60, 1]);
    assert_eq!(
        orders(
            &BsgsGroup::new(0, &[])
                .unwrap()
                .composition_series(limits.with_max_order(0))
                .unwrap()
        ),
        [1]
    );
}

#[test]
fn bounded_algorithms_reject_larger_groups_and_validate_external_inputs() {
    let symmetric = symmetric_four();
    let limits = GroupStructureLimits::default().with_max_order(3);
    assert!(matches!(
        symmetric.conjugacy_classes(limits),
        Err(GroupStructureError::Enumeration(_))
    ));
    assert!(matches!(
        symmetric.center(limits),
        Err(GroupStructureError::Enumeration(_))
    ));
    assert!(matches!(
        symmetric.sylow_subgroup(2, limits),
        Err(GroupStructureError::Enumeration(_))
    ));
    assert!(matches!(
        symmetric.composition_series(limits),
        Err(GroupStructureError::Enumeration(_))
    ));
    let wrong_degree = BsgsGroup::new(3, &[]).unwrap();
    let not_an_element = cycle(4, &[0, 1]);
    let alternating = alternating_four();
    let not_a_subgroup = BsgsGroup::new(4, std::slice::from_ref(&not_an_element)).unwrap();
    assert!(matches!(
        symmetric.normalizer(&wrong_degree, limits),
        Err(GroupStructureError::NotASubgroup)
    ));
    assert!(matches!(
        alternating.normalizer(&not_a_subgroup, limits),
        Err(GroupStructureError::NotASubgroup)
    ));
    assert!(matches!(
        alternating.centralizer(&not_an_element, limits),
        Err(GroupStructureError::NotAnElement)
    ));
    assert!(matches!(
        alternating.normal_closure(&[not_an_element]),
        Err(GroupStructureError::NotAnElement)
    ));
}

fn symmetric_four() -> BsgsGroup {
    BsgsGroup::new(4, &[cycle(4, &[0, 1]), cycle(4, &[0, 1, 2, 3])]).unwrap()
}

fn alternating_four() -> BsgsGroup {
    BsgsGroup::new(4, &[cycle(4, &[0, 1, 2]), cycle(4, &[0, 1, 3])]).unwrap()
}

fn dihedral_eight() -> (BsgsGroup, Permutation) {
    let rotation = cycle(4, &[0, 1, 2, 3]);
    (
        BsgsGroup::new(4, &[rotation.clone(), cycle(4, &[1, 3])]).unwrap(),
        rotation,
    )
}

fn cycle(degree: usize, points: &[usize]) -> Permutation {
    let mut images: Vec<_> = (0..degree).collect();
    for (&point, &next) in points.iter().zip(points.iter().cycle().skip(1)) {
        images[point] = next;
    }
    Permutation::new(images).unwrap()
}

fn orders(groups: &[BsgsGroup]) -> Vec<usize> {
    groups
        .iter()
        .map(|g| g.order().to_usize().unwrap())
        .collect()
}
