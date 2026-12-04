use super::*;

#[test]
fn permutations_are_sets_of_cycles() {
    let permutations = Species::E
        .cycle_index(7)
        .unwrap()
        .compose(&Species::Cyc.cycle_index(7).unwrap())
        .unwrap();
    let labeled = permutations.egf().unwrap();
    let unlabeled = permutations.ogf().unwrap();
    assert_eq!(
        labeled.coefficients(),
        rational_counts([1, 1, 2, 6, 24, 120, 720, 5040])
    );
    assert_eq!(
        unlabeled.coefficients(),
        rational_counts([1, 1, 2, 3, 5, 7, 11, 15])
    );
}

#[test]
fn bell_and_fubini_from_distinct_outer_species() {
    let blocks = Species::EPlus.cycle_index(7).unwrap();
    let unordered = Species::E.cycle_index(7).unwrap().compose(&blocks).unwrap();
    let ordered = Species::L.cycle_index(7).unwrap().compose(&blocks).unwrap();
    assert_eq!(
        unordered.egf().unwrap().coefficients(),
        rational_counts([1, 1, 2, 5, 15, 52, 203, 877])
    );
    assert_eq!(
        ordered.egf().unwrap().coefficients(),
        rational_counts([1, 1, 3, 13, 75, 541, 4683, 47293])
    );
    assert_eq!(
        ordered.ogf().unwrap().coefficients(),
        rational_counts([1, 1, 2, 4, 8, 16, 32, 64])
    );
}

#[test]
fn cartesian_points_derivatives_and_truncation() {
    let sets = Species::E.cycle_index(4).unwrap();
    let pairs = Species::Ek(2).cycle_index(4).unwrap();
    let atom = Species::X.cycle_index(4).unwrap();
    let cycles = Species::Cyc.cycle_index(4).unwrap();
    let lists = Species::L.cycle_index(4).unwrap();
    assert_eq!(pairs.cartesian(&sets).unwrap(), pairs);
    assert_eq!(
        lists
            .cartesian(&lists)
            .unwrap()
            .egf()
            .unwrap()
            .coefficients(),
        rational_counts([1, 1, 4, 36, 576])
    );
    assert_eq!(sets.derivative().unwrap(), sets.truncate(3).unwrap());
    assert_eq!(cycles.derivative().unwrap(), lists.truncate(3).unwrap());
    assert_eq!(cycles.point().unwrap(), atom.times(&lists).unwrap());
    assert_eq!(
        pairs.egf().unwrap().coefficients(),
        rational_counts([0, 0, 1, 0, 0])
    );
    assert!(matches!(
        lists.plus(&sets.truncate(3).unwrap()),
        Err(SpeciesError::PrecisionMismatch { .. })
    ));
    assert_eq!(
        Species::Ek(usize::MAX).cycle_index(4).unwrap(),
        Species::Zero.cycle_index(4).unwrap()
    );
}

#[test]
fn composition_rejects_empty_label_structures_not_the_zero_species() {
    let sets = Species::E.cycle_index(3).unwrap();
    let one = Species::One.cycle_index(3).unwrap();
    let zero = Species::Zero.cycle_index(3).unwrap();
    assert_eq!(sets.compose(&one), Err(SpeciesError::NonemptyInnerSpecies));
    assert_eq!(sets.compose(&zero).unwrap(), one);
    assert_eq!(
        Species::EPlus.cycle_index(3).unwrap().plus(&one).unwrap(),
        sets
    );
    assert_eq!(Species::Ek(0).cycle_index(3).unwrap(), one);
    assert!(matches!(
        Species::One.cycle_index(0).unwrap().derivative(),
        Err(SpeciesError::InsufficientPrecision { .. })
    ));
    assert!(matches!(
        Species::E.cycle_index(MAX_SPECIES_ORDER + 1),
        Err(SpeciesError::OrderLimitExceeded { .. })
    ));
}

#[test]
fn exact_cycle_index_arithmetic_checks_both_resource_budgets() {
    let sets = Species::E.cycle_index(1).unwrap();
    assert_eq!(
        sets.multiply(&sets, &mut 1),
        Err(SpeciesError::ProductLimitExceeded)
    );

    let one = Species::One.cycle_index(0).unwrap();
    let mut power = one.plus(&one).unwrap();
    for _ in 0..11 {
        power = power.times(&power).unwrap();
    }
    assert_eq!(
        power.times(&power),
        Err(SpeciesError::CoefficientLimitExceeded)
    );
}

fn rational_counts<const N: usize>(counts: [i64; N]) -> [BigRational; N] {
    counts.map(|count| BigRational::from_integer(count.into()))
}
