use super::*;
use crate::ibp::IbpSystem;

fn rational(numerator: i64, denominator: i64) -> RationalFunction {
    RationalFunction::from_rational(BigRational::new(
        BigInt::from(numerator),
        BigInt::from(denominator),
    ))
}

#[test]
fn from_matrix_validates_shape_and_symbols() {
    let rho = Symbol::new("rho");
    let epsilon = Symbol::new("eps");
    assert!(
        DifferentialEquationSystem::from_matrix(
            rho.clone(),
            epsilon.clone(),
            vec![vec![rational(1, 2)]]
        )
        .is_ok()
    );
    assert!(
        DifferentialEquationSystem::from_matrix(
            rho.clone(),
            epsilon.clone(),
            vec![vec![rational(1, 2)], Vec::new()]
        )
        .is_err()
    );
    let extra = Symbol::new("m2");
    let entry = RationalFunction::variable(extra);
    assert!(DifferentialEquationSystem::from_matrix(rho, epsilon, vec![vec![entry]]).is_err());
}

#[test]
fn massless_bubble_flow_is_minus_epsilon_over_rho() {
    let rho = Symbol::new("rho");
    let epsilon = Symbol::new("eps");
    let family = IntegralFamily::massless_bubble(RationalFunction::variable(rho.clone()));
    let basis = [IntegralId::new(vec![1, 1])];
    let system = DifferentialEquationSystem::from_family(
        &family,
        &basis,
        rho.clone(),
        epsilon.clone(),
        SeedBounds::new(2, 0),
    )
    .expect("massless bubble flow");
    let expected = RationalFunction::variable(epsilon)
        .neg()
        .div(&RationalFunction::variable(rho))
        .unwrap();
    assert_eq!(system.matrix(), &[vec![expected]]);
}

#[test]
fn dotted_bubble_basis_flow_matches_analytic_derivative() {
    let rho = Symbol::new("rho");
    let epsilon = Symbol::new("eps");
    let family = IntegralFamily::massless_bubble(RationalFunction::variable(rho.clone()));
    let dotted = [IntegralId::new(vec![2, 1])];
    let bounds = SeedBounds::new(3, 0);
    // I(2,1) reduces to -(1 - 2 eps)/rho * I(1,1); the reduction
    // coefficient is rho-dependent, so the dotted flow is -(1 + eps)/rho.
    let expected = RationalFunction::one()
        .add(&RationalFunction::variable(epsilon.clone()))
        .unwrap()
        .neg()
        .div(&RationalFunction::variable(rho.clone()))
        .unwrap();
    let alternative =
        DifferentialEquationSystem::from_family(&family, &dotted, rho, epsilon, bounds)
            .expect("dotted bubble flow");
    assert_eq!(alternative.matrix(), &[vec![expected]]);
}

#[test]
fn equal_mass_bubble_flow_matches_closed_form() {
    let rho = Symbol::new("rho");
    let epsilon = Symbol::new("eps");
    let r = RationalFunction::variable(rho.clone());
    let e = RationalFunction::variable(epsilon.clone());
    let family = IntegralFamily::equal_mass_bubble(rational(1, 1), r.neg());
    let basis = [IntegralId::new(vec![1, 0]), IntegralId::new(vec![1, 1])];
    let system = DifferentialEquationSystem::from_family(
        &family,
        &basis,
        rho,
        epsilon,
        SeedBounds::new(2, 1),
    )
    .expect("equal-mass bubble flow");
    let denominator = r.mul(&r.add(&rational(4, 1)).unwrap()).unwrap();
    let tadpole = rational(2, 1)
        .sub(&rational(2, 1).mul(&e).unwrap())
        .unwrap()
        .div(&denominator)
        .unwrap();
    let bubble = e
        .mul(&r)
        .unwrap()
        .add(&rational(2, 1))
        .unwrap()
        .neg()
        .div(&denominator)
        .unwrap();
    assert_eq!(
        system.matrix(),
        &[
            vec![RationalFunction::zero(), RationalFunction::zero()],
            vec![tadpole, bubble]
        ]
    );
}

#[test]
fn massless_sunrise_flow_is_single_master() {
    let rho = Symbol::new("rho");
    let epsilon = Symbol::new("eps");
    let family = IntegralFamily::massless_sunrise(RationalFunction::variable(rho.clone()));
    let basis = [IntegralId::new(vec![1, 1, 1, 0, 0])];
    let expected = RationalFunction::one()
        .sub(
            &integer(2)
                .mul(&RationalFunction::variable(epsilon.clone()))
                .unwrap(),
        )
        .unwrap()
        .div(&RationalFunction::variable(rho.clone()))
        .unwrap();
    let system = DifferentialEquationSystem::from_family(
        &family,
        &basis,
        rho,
        epsilon,
        SeedBounds::new(2, 1),
    )
    .expect("massless sunrise flow");
    assert_eq!(system.dimension(), 1);
    assert_eq!(system.basis(), Some(&basis[..]));
    assert_eq!(system.matrix(), &[vec![expected]]);
}
#[test]
fn equal_mass_dotted_tadpole_basis_gives_same_flow() {
    let rho = Symbol::new("rho");
    let epsilon = Symbol::new("eps");
    let r = RationalFunction::variable(rho.clone());
    let family = IntegralFamily::equal_mass_bubble(rational(1, 1), r.neg());
    let canonical = [IntegralId::new(vec![1, 0]), IntegralId::new(vec![1, 1])];
    let dotted = [IntegralId::new(vec![2, 0]), IntegralId::new(vec![1, 1])];
    let bounds = SeedBounds::new(3, 1);
    let expected = DifferentialEquationSystem::from_family(
        &family,
        &canonical,
        rho.clone(),
        epsilon.clone(),
        bounds,
    )
    .expect("canonical equal-mass flow");
    let alternative =
        DifferentialEquationSystem::from_family(&family, &dotted, rho, epsilon.clone(), bounds)
            .expect("dotted equal-mass flow");
    let targets = [
        dotted[0].clone(),
        dotted[1].clone(),
        canonical[0].clone(),
        canonical[1].clone(),
    ];
    let system = IbpSystem::generate(&family, &targets, bounds).unwrap();
    let reduction = system.reduce_direct(&targets).unwrap();
    let coefficient = reduction.solutions[&dotted[0]][&canonical[0]].clone();
    let dimension = family.dimension();
    let replacement = integer(4)
        .sub(
            &integer(2)
                .mul(&RationalFunction::variable(epsilon))
                .unwrap(),
        )
        .unwrap();
    let replacements = HashMap::from([(dimension, replacement)]);
    let coefficient = coefficient.substitute(&replacements).unwrap();
    let zero = RationalFunction::zero();
    let transformation = vec![
        vec![coefficient, zero.clone()],
        vec![zero, RationalFunction::one()],
    ];
    let left = multiply_matrices(alternative.matrix(), &transformation, "dot test").unwrap();
    let right = multiply_matrices(&transformation, expected.matrix(), "dot test").unwrap();
    assert_eq!(left, right);
}

#[test]
fn cached_dotted_bubble_flow_matches_exact_uncached_matrix() {
    let rho = Symbol::new("rho");
    let epsilon = Symbol::new("eps");
    let family = IntegralFamily::massless_bubble(RationalFunction::variable(rho.clone()));
    let basis = [IntegralId::new(vec![2, 1])];
    let options = CacheReductionOptions {
        bounds: SeedBounds::new(3, 0),
        ..CacheReductionOptions::default()
    };
    let uncached = DifferentialEquationSystem::from_family(
        &family,
        &basis,
        rho.clone(),
        epsilon.clone(),
        options.bounds,
    )
    .unwrap();
    let cached = DifferentialEquationSystem::from_family_cached(
        &family,
        &basis,
        rho,
        epsilon,
        &IbpReductionCache::new(),
        &options,
    )
    .unwrap();
    assert_eq!(cached.matrix(), uncached.matrix());
    assert_eq!(cached.basis(), uncached.basis());
    assert_eq!(uncached.cache_stats(), None);
    assert!(cached.cache_stats().unwrap().laporta_targets > 0);
}

#[test]
fn cached_flow_specializes_the_derivative_as_well_as_ibp() {
    let scale = Symbol::new("scale");
    let rho = Symbol::new("rho");
    let epsilon = Symbol::new("eps");
    let flow = RationalFunction::variable(rho.clone());
    let mass = |scale: RationalFunction| scale.mul(&flow).unwrap().add(&rational(1, 1)).unwrap();
    let family = IntegralFamily::massive_tadpole(mass(RationalFunction::variable(scale.clone())));
    let fixed_family = IntegralFamily::massive_tadpole(mass(rational(3, 2)));
    let basis = [IntegralId::new(vec![1])];
    let options = CacheReductionOptions {
        bounds: SeedBounds::new(2, 0),
        specialization: BTreeMap::from([(scale, rational(3, 2))]),
        ..CacheReductionOptions::default()
    };
    let expected = DifferentialEquationSystem::from_family(
        &fixed_family,
        &basis,
        rho.clone(),
        epsilon.clone(),
        options.bounds,
    )
    .unwrap();
    let cached = DifferentialEquationSystem::from_family_cached(
        &family,
        &basis,
        rho,
        epsilon,
        &IbpReductionCache::new(),
        &options,
    )
    .unwrap();
    assert_eq!(cached.matrix(), expected.matrix());
}

#[test]
fn cached_flow_rejects_flow_dependent_specialization() {
    let rho = Symbol::new("rho");
    let flow = RationalFunction::variable(rho.clone());
    let family = IntegralFamily::massless_bubble(flow.clone());
    let options = CacheReductionOptions {
        specialization: BTreeMap::from([(Symbol::new("m2"), flow)]),
        ..CacheReductionOptions::default()
    };
    let cache = IbpReductionCache::new();
    let result = DifferentialEquationSystem::from_family_cached(
        &family,
        &[IntegralId::new(vec![1, 1])],
        rho,
        Symbol::new("eps"),
        &cache,
        &options,
    );
    assert!(matches!(result, Err(FlowError::InvalidInput(_))));
    assert!(cache.is_empty());
}
