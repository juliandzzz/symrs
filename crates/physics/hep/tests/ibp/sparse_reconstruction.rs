use std::collections::BTreeMap;

use symrs_algebra::{RationalFunction, Symbol};
use symrs_hep::ibp::{
    IbpSystem, IntegralFamily, IntegralId, Propagator, ReconstructionOptions, SeedBounds,
};

#[test]
fn unequal_mass_bubble_reconstructs_four_unassigned_variables() {
    let scale = |name| RationalFunction::variable(Symbol::new(name));
    let first_mass = scale("m1_sq");
    let second_mass = scale("m2_sq");
    let invariant = scale("s");
    let family = IntegralFamily::builder(1, vec![vec![invariant]])
        .base_propagator(Propagator::new(
            vec![RationalFunction::one()],
            vec![RationalFunction::zero()],
            first_mass,
        ))
        .base_propagator(Propagator::new(
            vec![RationalFunction::one()],
            vec![RationalFunction::one()],
            second_mass,
        ))
        .build()
        .unwrap();
    let targets = [IntegralId::new(vec![2, 1])];
    let system = IbpSystem::generate(&family, &targets, SeedBounds::new(1, 0)).unwrap();
    let direct = system.reduce_direct(&targets).unwrap();
    let modular = system
        .reduce_modular_with_options(
            &targets,
            &BTreeMap::new(),
            2,
            &ReconstructionOptions {
                max_line_degree: 12,
                verification_probes: 3,
                ..ReconstructionOptions::default()
            },
        )
        .unwrap();
    assert!(modular.stats.certified);
    assert_eq!(modular.masters, direct.masters);
    assert_eq!(modular.solutions, direct.solutions);
    let coefficients = &modular.solutions[&targets[0]];
    assert!(!coefficients.is_empty());
    for symbol in [
        family.dimension(),
        Symbol::new("m1_sq"),
        Symbol::new("m2_sq"),
        Symbol::new("s"),
    ] {
        assert!(
            coefficients.values().any(|coefficient| {
                coefficient.numerator().variables().contains(&symbol)
                    || coefficient.denominator().variables().contains(&symbol)
            }),
            "missing symbolic dependence on {symbol:?}"
        );
    }
}
