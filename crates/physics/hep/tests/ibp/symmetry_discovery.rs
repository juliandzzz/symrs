//! Exact routing witnesses and their effect on Laporta row generation.

use symrs_algebra::{RationalFunction, Symbol};
use symrs_hep::ibp::{
    IbpGenerator, IbpRelation, IbpSystem, IntegralFamily, IntegralId, Propagator, ScalarProduct,
    SeedBounds,
};

#[test]
fn affine_bubble_reflection_identifies_integrals_and_prunes_rows() {
    let family = IntegralFamily::massless_bubble(variable("s")).unwrap();
    let targets = [IntegralId::new(vec![2, 1]), IntegralId::new(vec![1, 2])];
    assert!(family.symmetries().is_empty());
    let discovered = family.try_discover_symmetries().unwrap();
    assert_eq!(discovered.len(), 1);
    assert_eq!(discovered[0].permutation(), &[1, 0]);

    let discovered_family = family.try_with_discovered_symmetries().unwrap();
    let seed = family.integral(&[1, 1]).unwrap();
    let rows = IbpGenerator::new(&family)
        .unwrap()
        .identities(&seed)
        .unwrap();
    assert!(
        rows.iter()
            .flatten()
            .any(|(integral, _)| { discovered_family.canonical(integral) != *integral })
    );
    let projected: Vec<_> = rows
        .iter()
        .map(|row| project(row, &discovered_family))
        .collect();
    assert_eq!(
        IbpGenerator::new(&discovered_family)
            .unwrap()
            .identities(&seed)
            .unwrap(),
        projected
    );

    let bounds = SeedBounds::new(3, 0);
    let full = IbpSystem::generate_without_symmetry_discovery(&family, &targets, bounds).unwrap();
    let pruned = IbpSystem::generate(&family, &targets, bounds).unwrap();
    assert!(pruned.columns().len() < full.columns().len());
    assert!(pruned.relations().len() < full.relations().len());
    assert_eq!(
        full.reduce_direct(&targets).unwrap().solutions,
        pruned.reduce_direct(&targets).unwrap().solutions
    );
}

#[test]
fn shifted_multiloop_routing_can_mix_loop_coordinates() {
    let massless = RationalFunction::zero();
    let family = IntegralFamily::builder(2, vec![vec![variable("s")]])
        .base_propagator(square(&[true, false], &[false], massless.clone()))
        .base_propagator(square(&[false, true], &[false], massless.clone()))
        .base_propagator(square(&[true, true], &[true], massless.clone()))
        .base_propagator(square(&[true, false], &[true], massless.clone()))
        .base_propagator(square(&[true, true], &[false], massless))
        .build()
        .unwrap();
    let shifted_only = family.integral(&[0, 0, 1, 0, 0]).unwrap();
    assert!(!family.is_zero_sector(&shifted_only));
    // l1 -> -l1-l2-p, l2 -> l2 swaps D0 with D2 and D3 with D4.
    let family = family.try_with_discovered_symmetries().unwrap();
    let original = family.integral(&[1, 2, 3, -1, 0]).unwrap();
    let exchanged = family.integral(&[3, 2, 1, 0, -1]).unwrap();
    assert_eq!(family.canonical(&original), family.canonical(&exchanged));
    assert!(family.is_zero_sector(&shifted_only));
}

#[test]
fn routing_permutations_preserve_raw_numerator_slots() {
    let family = IntegralFamily::builder(2, vec![vec![variable("s")]])
        .base_propagator(square(&[true, false], &[false], variable("m")))
        .base_propagator(square(&[false, true], &[false], variable("m")))
        .base_scalar_product(ScalarProduct::loop_loop(0, 1))
        .base_scalar_product(ScalarProduct::loop_external(0, 0))
        .base_scalar_product(ScalarProduct::loop_external(1, 0))
        .build()
        .unwrap();
    assert_eq!(
        family.try_discover_symmetries().unwrap()[0].permutation(),
        &[1, 0, 2, 4, 3]
    );
    let family = family.try_with_discovered_symmetries().unwrap();
    let first = family.integral(&[2, 1, -3, -1, 0]).unwrap();
    let exchanged = family.integral(&[1, 2, -3, 0, -1]).unwrap();
    let wrong_numerator = family.integral(&[1, 2, -3, -1, 0]).unwrap();
    assert_eq!(family.canonical(&first), family.canonical(&exchanged));
    assert_ne!(family.canonical(&first), family.canonical(&wrong_numerator));
}

#[test]
fn routing_does_not_change_masses_external_invariants_or_numerator_definitions() {
    let unequal_mass = IntegralFamily::builder(1, vec![vec![variable("s")]])
        .base_propagator(square(&[true], &[false], variable("m1")))
        .base_propagator(square(&[true], &[true], variable("m2")))
        .build()
        .unwrap();
    assert!(unequal_mass.try_discover_symmetries().unwrap().is_empty());
    let box_family = IntegralFamily::massless_box(variable("s"), variable("t"))
        .unwrap()
        .try_with_discovered_symmetries()
        .unwrap();
    let s_channel = box_family.integral(&[1, 0, 1, 0]).unwrap();
    let t_channel = box_family.integral(&[0, 1, 0, 1]).unwrap();
    assert_ne!(
        box_family.canonical(&s_channel),
        box_family.canonical(&t_channel)
    );
    let sunrise = IntegralFamily::massless_sunrise(variable("s"))
        .unwrap()
        .try_with_discovered_symmetries()
        .unwrap();
    let first = sunrise.integral(&[2, 1, 1, -1, -1]).unwrap();
    let swapped = sunrise.integral(&[1, 2, 1, -1, -1]).unwrap();
    assert_ne!(sunrise.canonical(&first), sunrise.canonical(&swapped));
}

#[test]
fn discovered_transpositions_generate_unlisted_compositions() {
    let family = IntegralFamily::builder(3, Vec::new())
        .base_propagator(square(&[true, false, false], &[], variable("m")))
        .base_propagator(square(&[false, true, false], &[], variable("m")))
        .base_propagator(square(&[false, false, true], &[], variable("m")))
        .base_scalar_product(ScalarProduct::loop_loop(0, 1))
        .base_scalar_product(ScalarProduct::loop_loop(0, 2))
        .base_scalar_product(ScalarProduct::loop_loop(1, 2))
        .build()
        .unwrap()
        .try_with_discovered_symmetries()
        .unwrap();
    let first = family.integral(&[1, 2, 3, -1, -2, -3]).unwrap();
    let cycled = family.integral(&[2, 3, 1, -3, -1, -2]).unwrap();
    assert!(family.symmetries().len() < 5);
    assert_eq!(family.canonical(&first), first);
    assert_eq!(family.canonical(&cycled), first);
}

#[test]
fn identical_dependent_slots_canonicalize_without_enumerating_the_group() {
    let denominator = square(&[true], &[], variable("m"));
    let mut builder = IntegralFamily::builder(1, Vec::new()).base_propagator(denominator.clone());
    for _ in 1..13 {
        builder = builder.propagator(denominator.clone());
    }
    let family = builder
        .build()
        .unwrap()
        .try_with_discovered_symmetries()
        .unwrap();
    let original = family
        .integral(&[0, 8, 7, -4, 6, 5, -2, 4, 3, -3, 2, 1, -1])
        .unwrap();
    let expected = family
        .integral(&[1, 2, 3, 4, 5, 6, 7, 8, -4, -3, -2, -1, 0])
        .unwrap();
    assert_eq!(family.symmetries().len(), 12);
    assert_eq!(family.canonical(&original), expected);
}

fn project(row: &IbpRelation, family: &IntegralFamily) -> IbpRelation {
    let mut projected = IbpRelation::new();
    for (integral, coefficient) in row {
        let value = projected
            .entry(family.canonical(integral))
            .or_insert_with(RationalFunction::zero);
        *value = value.add(coefficient).unwrap();
    }
    projected.retain(|_, coefficient| !coefficient.is_zero());
    projected
}

fn square(loops: &[bool], externals: &[bool], mass: RationalFunction) -> Propagator {
    let coefficients = |bits: &[bool]| {
        bits.iter()
            .map(|bit| {
                if *bit {
                    RationalFunction::one()
                } else {
                    RationalFunction::zero()
                }
            })
            .collect()
    };
    Propagator::new(coefficients(loops), coefficients(externals), mass)
}

fn variable(name: &str) -> RationalFunction {
    RationalFunction::variable(Symbol::new(name))
}
