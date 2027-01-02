use std::collections::HashMap;

use super::*;
use crate::network::Reaction;
use num_rational::BigRational;
use symrs::math::SymbolicMatrixLimits;
use symrs::real_geometry::formula::RelationOp;
use symrs::{DomainCondition, Polynomial, parse_expr};

#[test]
fn michaelis_menten_retains_only_the_correct_slow_limit_total() {
    let system = chart(
        &[("s", "-ka*s*(et-c)+kd*c"), ("p", "kc*c")],
        &[("c", "ka*s*(et-c)-(kd+kc)*c")],
        &["s", "p", "c", "et-c", "ka", "kd", "kc"],
    );
    let reduced = reduce(&system);
    assert_eq!(system.fast_equations()[0].1, expr("ka*s*(et-c)-(kd+kc)*c"));
    assert_eq!(
        reduced.fast_graph()[&key("c")],
        rf("ka*s*et*(ka*s+kd+kc)^-1")
    );
    assert_eq!(
        reduced.slow_odes()[&key("p")],
        rf("ka*kc*s*et*(ka*s+kd+kc)^-1")
    );
    assert_eq!(
        reduced.slow_odes()[&key("s")],
        reduced.slow_odes()[&key("p")].neg()
    );
    let [law] = reduced.conservation_laws() else {
        panic!("expected one substrate total")
    };
    assert_eq!(law.slow_limit_form(), expr("s+p"));
    assert_eq!(
        law.fast_weights(),
        &BTreeMap::from([(key("c"), ratio(1, 1))])
    );
    assert!(
        reduced
            .fast_hurwitz_at(
                &point(&[
                    ("s", 2, 1),
                    ("p", 1, 1),
                    ("et", 1, 1),
                    ("ka", 2, 1),
                    ("kd", 1, 1),
                    ("kc", 3, 1)
                ]),
                CadLimits::default()
            )
            .unwrap()
    );
}

#[test]
fn competitive_inhibition_solves_coupled_affine_complexes() {
    let system = chart(
        &[
            ("s", "-ka*s*(et-c-d)+kd*c"),
            ("i", "-ki*i*(et-c-d)+kr*d"),
            ("p", "kc*c"),
        ],
        &[
            ("c", "ka*s*(et-c-d)-(kd+kc)*c"),
            ("d", "ki*i*(et-c-d)-kr*d"),
        ],
        &[
            "s", "i", "p", "c", "d", "et-c-d", "ka", "kd", "kc", "ki", "kr",
        ],
    );
    let reduced = reduce(&system);
    assert_eq!(
        reduced.fast_graph()[&key("c")],
        rf("ka*s*kr*et*(ka*s*kr+(kd+kc)*(kr+ki*i))^-1")
    );
    assert_eq!(
        reduced.fast_graph()[&key("d")],
        rf("(kd+kc)*ki*i*et*(ka*s*kr+(kd+kc)*(kr+ki*i))^-1")
    );
    assert_eq!(reduced.slow_odes()[&key("i")], RationalFunction::zero());
    assert_eq!(
        reduced.slow_odes()[&key("p")],
        rf("kc*ka*s*kr*et*(ka*s*kr+(kd+kc)*(kr+ki*i))^-1")
    );
    let laws: Vec<_> = reduced
        .conservation_laws()
        .iter()
        .map(ScaledConservationLaw::slow_limit_form)
        .collect();
    assert_eq!(laws.len(), 2);
    assert!(laws.contains(&expr("s+p")) && laws.contains(&expr("i")));
    let sample = point(&[
        ("s", 1, 1),
        ("i", 3, 1),
        ("p", 1, 1),
        ("et", 1, 1),
        ("ka", 1, 1),
        ("kd", 1, 1),
        ("kc", 1, 1),
        ("ki", 1, 1),
        ("kr", 1, 1),
    ]);
    assert!(
        reduced
            .fast_hurwitz_at(&sample, CadLimits::default())
            .unwrap()
    );
}

#[test]
fn goldbeter_koshland_cycle_has_opposing_saturations_and_exact_steady_fraction() {
    let reduced = reduce(&chart(
        &[("s", "-s*(5-c)+c+d"), ("p", "c-p*(3-d)+d")],
        &[("c", "s*(5-c)-2*c"), ("d", "p*(3-d)-2*d")],
        &["s", "p", "c", "d", "5-c", "3-d"],
    ));
    assert_eq!(
        reduced.slow_odes()[&key("p")],
        rf("5*s*(s+2)^-1-3*p*(p+2)^-1")
    );
    assert_eq!(
        reduced.slow_odes()[&key("s")],
        reduced.slow_odes()[&key("p")].neg()
    );
    // For slow total 7/2, s=1 and p=5/2 balance the two opposing fluxes.
    let steady = HashMap::from([(key("s"), ratio(1, 1)), (key("p"), ratio(5, 2))]);
    assert_eq!(
        reduced.slow_odes()[&key("p")].evaluate(&steady).unwrap(),
        ratio(0, 1)
    );
    assert_eq!(
        &steady[&key("p")] / (&steady[&key("p")] + &steady[&key("s")]),
        ratio(5, 7)
    );
    assert!(
        reduced
            .fast_hurwitz_at(&point(&[("s", 1, 1), ("p", 5, 2)]), CadLimits::default())
            .unwrap()
    );
    let [law] = reduced.conservation_laws() else {
        panic!("expected one substrate total")
    };
    assert_eq!(law.slow_limit_form(), expr("s+p"));
    assert_eq!(
        law.fast_weights(),
        &BTreeMap::from([(key("c"), ratio(1, 1)), (key("d"), ratio(1, 1))])
    );
}

#[test]
fn network_partition_reuses_mass_action_rhs_and_rescales_the_total() {
    let network = ReactionNetwork::new([
        Reaction::parse("X -> Z", Expr::integer(2)).unwrap(),
        Reaction::parse("Z -> X", Expr::integer(3)).unwrap(),
    ])
    .unwrap();
    let z = Species::new("Z").unwrap();
    let system = FastSlowSystem::from_network(&network, std::slice::from_ref(&z)).unwrap();
    assert_eq!(system.fast_equations(), &[(key("Z"), expr("2*X-3*Z"))]);
    let reduced = reduce(&system);
    assert_eq!(reduced.fast_graph()[&key("Z")], rf("2/3*X"));
    assert!(reduced.slow_odes()[&key("X")].is_zero());
    let [law] = reduced.conservation_laws() else {
        panic!("expected one network total")
    };
    assert_eq!(law.slow_limit_form(), expr("X"));
    assert_eq!(
        law.fast_weights(),
        &BTreeMap::from([(key("Z"), ratio(1, 1))])
    );
    for invalid in [vec![], vec![Species::new("Y").unwrap()], vec![z.clone(), z]] {
        assert!(matches!(
            FastSlowSystem::from_network(&network, &invalid),
            Err(CrntError::InvalidReduction { .. })
        ));
    }
}

#[test]
fn signed_fast_denominators_are_respected_at_points_and_across_regions() {
    let reduced = reduce(&chart(&[], &[("z", "(1-z)*(z+a-1)^-1")], &[]));
    let limits = CadLimits::default();
    assert!(
        reduced
            .fast_hurwitz_at(&point(&[("a", 1, 1)]), limits)
            .unwrap()
    );
    assert!(
        !reduced
            .fast_hurwitz_at(&point(&[("a", -1, 1)]), limits)
            .unwrap()
    );
    assert!(matches!(
        reduced.fast_hurwitz_at(&point(&[("a", 0, 1)]), limits),
        Err(CrntError::InvalidReductionPoint { .. })
    ));
    let positive = RealFormula::atom(Polynomial::from_expr(&expr("a")).unwrap(), RelationOp::Gt);
    assert_eq!(
        reduced.fast_hurwitz_on(&positive, limits).unwrap(),
        FastStabilityCoverage::HurwitzEverywhere
    );
    assert_eq!(
        reduced.fast_hurwitz_on(&RealFormula::True, limits).unwrap(),
        FastStabilityCoverage::NotHurwitzEverywhere
    );
    let zero = RealFormula::atom(Polynomial::from_expr(&expr("a")).unwrap(), RelationOp::Eq);
    assert_eq!(
        reduced.fast_hurwitz_on(&zero, limits).unwrap(),
        FastStabilityCoverage::EmptyDomain
    );
    assert!(matches!(
        reduced.fast_hurwitz_on(&RealFormula::True, limits.with_max_steps(0)),
        Err(CrntError::Geometry(_))
    ));
}

#[test]
fn singular_specializations_survive_rational_cancellation_but_not_fake_pivot_holes() {
    let limits = CadLimits::default();
    let canceled = reduce(&chart(&[], &[("z", "a*(1-z)")], &[]));
    assert_eq!(canceled.fast_graph()[&key("z")], rf("1"));
    assert!(matches!(
        canceled.fast_hurwitz_at(&point(&[("a", 0, 1)]), limits),
        Err(CrntError::InvalidReductionPoint { .. })
    ));

    let pivot_free = reduce(&chart(&[], &[("u", "a*u+v-1"), ("v", "-u-2*v+3")], &[]));
    assert!(
        pivot_free
            .fast_hurwitz_at(&point(&[("a", 0, 1)]), limits)
            .unwrap()
    );
    assert!(matches!(
        pivot_free.fast_hurwitz_at(&point(&[("a", 1, 2)]), limits),
        Err(CrntError::InvalidReductionPoint { .. })
    ));
}

#[test]
fn cancelled_source_holes_and_positivity_are_part_of_the_graph_domain() {
    let reduced = reduce(&chart(
        &[("x", "(z-x)*(z-x)^-1")],
        &[("z", "1-z")],
        &["x", "z"],
    ));
    let limits = CadLimits::default();
    assert_eq!(reduced.slow_odes()[&key("x")], rf("1"));
    assert!(
        reduced
            .fast_hurwitz_at(&point(&[("x", 2, 1)]), limits)
            .unwrap()
    );
    for excluded in [1, -1] {
        assert!(matches!(
            reduced.fast_hurwitz_at(&point(&[("x", excluded, 1)]), limits),
            Err(CrntError::InvalidReductionPoint { .. })
        ));
    }
    let absent = chart(&[("x", "(z-1)^-1")], &[("z", "1-z")], &[]);
    assert!(matches!(
        absent.reduce(SymbolicMatrixLimits::default()),
        Err(CrntError::InvalidReduction { .. })
    ));
}

#[test]
fn structurally_singular_and_nonlinear_fast_systems_are_rejected() {
    let limits = SymbolicMatrixLimits::default();
    let singular = chart(&[], &[("u", "u+v"), ("v", "2*u+2*v")], &[]);
    assert!(matches!(
        singular.reduce(limits),
        Err(CrntError::SingularFastSubsystem)
    ));
    let nonlinear = chart(&[], &[("u", "1-u*v"), ("v", "1-v")], &[]);
    assert!(matches!(
        nonlinear.reduce(limits),
        Err(CrntError::UnsupportedReduction { .. })
    ));
    let opaque =
        expr("1-z").with_domain_condition(DomainCondition::predicate("example::opaque", []));
    let opaque = FastSlowSystem::new(vec![], vec![(key("z"), opaque)], vec![]).unwrap();
    assert!(matches!(
        opaque.reduce(limits),
        Err(CrntError::UnsupportedReduction { .. })
    ));
}

#[test]
fn a_nonsingular_imaginary_pair_is_not_hurwitz() {
    let reduced = reduce(&chart(&[], &[("u", "v"), ("v", "-u")], &[]));
    assert!(
        !reduced
            .fast_hurwitz_at(&BTreeMap::new(), CadLimits::default())
            .unwrap()
    );
}

#[test]
fn affine_hurwitz_regions_scale_with_the_retained_pool_without_cad() {
    let no_cad = CadLimits::default().with_max_variables(0);
    for count in [8, 24, 64] {
        let pool: Vec<_> = (0..count).map(|i| Expr::symbol(format!("x{i}"))).collect();
        let total = Expr::add(pool.clone());
        let system = FastSlowSystem::new(vec![], vec![(key("z"), expr("a*(1-z)"))], pool).unwrap();
        let reduced = reduce(&system);
        let fixed = RealFormula::expr_eq(&total, &Expr::integer(1)).unwrap();
        for (bound, expected) in [
            ("a", FastStabilityCoverage::HurwitzEverywhere),
            ("-a", FastStabilityCoverage::NotHurwitzEverywhere),
            ("a+1", FastStabilityCoverage::EmptyDomain),
        ] {
            let region = fixed.clone() & RealFormula::expr_eq(&total, &expr(bound)).unwrap();
            assert_eq!(reduced.fast_hurwitz_on(&region, no_cad).unwrap(), expected);
        }
    }
}

fn chart(slow: &[(&str, &str)], fast: &[(&str, &str)], positive: &[&str]) -> FastSlowSystem {
    let equations = |entries: &[(&str, &str)]| {
        entries
            .iter()
            .map(|(name, rhs)| (key(name), expr(rhs)))
            .collect()
    };
    FastSlowSystem::new(
        equations(slow),
        equations(fast),
        positive.iter().map(|value| expr(value)).collect(),
    )
    .unwrap()
}

fn reduce(system: &FastSlowSystem) -> ReducedSystem {
    system.reduce(SymbolicMatrixLimits::default()).unwrap()
}

fn point(values: &[(&str, i64, i64)]) -> BTreeMap<Symbol, RealAlgebraic> {
    values
        .iter()
        .map(|&(name, n, d)| {
            (
                key(name),
                RealAlgebraic::from_rational(ratio(n, d)).unwrap(),
            )
        })
        .collect()
}

fn ratio(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn key(name: &str) -> Symbol {
    Symbol::new(name)
}

fn expr(source: &str) -> Expr {
    parse_expr(source).unwrap_or_else(|error| panic!("invalid exact fixture {source:?}: {error}"))
}

fn rf(source: &str) -> RationalFunction {
    RationalFunction::from_expr_algebraic(&expr(source)).unwrap()
}
