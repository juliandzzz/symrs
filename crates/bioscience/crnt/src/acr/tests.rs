use std::collections::BTreeMap;

use num_rational::BigRational;
use symrs::{Expr, Polynomial, RationalFunction, Symbol};

use crate::CrntError;
use crate::network::{Reaction, ReactionNetwork, Species};

use super::{
    AcrLimits, AlgebraicAcrOutcome, certify_algebraic_acr, certify_shinar_feinberg,
    shinar_feinberg_candidates,
};

#[test]
fn full_envz_ompr_symbolic_acr_certified_at_an_exact_positive_state() {
    // Shinar & Feinberg, DOI:10.1016/j.mbs.2011.02.012, Eq. (8): the full
    // ADP-dependent model with fixed nucleotides absorbed into binding rates.
    let reactions = [
        "XD -> X",
        "X -> XD",
        "X -> XT",
        "XT -> X",
        "XT -> XP",
        "XP + Y -> XPY",
        "XPY -> XP + Y",
        "XPY -> X + YP",
        "XD + YP -> XDYP",
        "XDYP -> XD + YP",
        "XDYP -> XD + Y",
    ];
    let network = network(reactions.into_iter().zip((1..=11).map(k)));
    let yp = Species::new("YP").unwrap();
    let limits = AcrLimits::default();
    assert_eq!(network.species().len(), 8);
    assert_eq!(network.complex_count(), 10);
    assert_eq!(network.deficiency().unwrap(), 1);
    let candidates = shinar_feinberg_candidates(&network, limits).unwrap();
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].species(), &yp);
    let [low, high] = candidates[0].complex_indices();
    assert_eq!(network.complex(low).unwrap(), &"XD".parse().unwrap());
    assert_eq!(network.complex(high).unwrap(), &"XD + YP".parse().unwrap());

    let point = assignment([
        ("X", 1),
        ("XD", 1),
        ("XT", 1),
        ("XP", 2),
        ("Y", 1),
        ("YP", 2),
        ("XPY", 1),
        ("XDYP", 1),
    ])
    .into_iter()
    .chain((1..=11).map(|i| {
        (
            Symbol::new(format!("k{i}")),
            rational(if i == 3 { 2 } else { 1 }),
        )
    }))
    .collect();
    let certificate = certify_shinar_feinberg(&network, &yp, &point, limits)
        .unwrap()
        .unwrap();
    let expected = quotient(
        Expr::mul([k(1), k(3), k(5), Expr::add([k(10), k(11)])]),
        Expr::mul([k(2), Expr::add([k(4), k(5)]), k(9), k(11)]),
    );
    assert_eq!(certificate.candidate(), &candidates[0]);
    assert_eq!(certificate.invariant().value(), &expected);
    let verified = certificate.witness().point();
    assert_eq!(
        certificate.invariant().evaluate(verified).unwrap(),
        Some(rational(2))
    );
    assert_eq!(verified.get(yp.symbol()), Some(&rational(2)));
}

#[test]
fn structural_candidate_alone_does_not_certify_an_empty_positive_locus() {
    let network = network([("A -> 0", Expr::integer(1)), ("2 A -> 0", Expr::integer(1))]);
    let limits = AcrLimits::default();
    let candidates = shinar_feinberg_candidates(&network, limits).unwrap();
    let a = Species::new("A").unwrap();
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].species(), &a);
    assert!(matches!(
        certify_shinar_feinberg(&network, &a, &assignment([("A", 1)]), limits),
        Err(CrntError::InvalidSteadyStateWitness { .. })
    ));
    let AlgebraicAcrOutcome::Conditional(invariant) =
        certify_algebraic_acr(&network, &a, None, limits).unwrap()
    else {
        panic!("saturation leaves the negative root");
    };
    assert_eq!(
        invariant
            .evaluate(&std::collections::HashMap::new())
            .unwrap(),
        Some(BigRational::new((-1).into(), 2.into()))
    );
}

#[test]
fn saturation_can_prove_the_torus_is_empty() {
    let decay = network([("A -> 0", Expr::integer(1))]);
    assert!(matches!(
        certify_algebraic_acr(
            &decay,
            &Species::new("A").unwrap(),
            None,
            AcrLimits::default()
        )
        .unwrap(),
        AlgebraicAcrOutcome::EmptyTorus
    ));
}

#[test]
fn structural_search_requires_deficiency_one_nonterminal_unit_difference() {
    let cases = [
        (0, &["0 -> A", "A -> A + B"][..]),
        (1, &["0 -> A", "A -> 0", "A -> 2 A", "2 A -> A"][..]),
        (1, &["2 A + B -> A + 2 B", "B -> A"][..]),
        (1, &["A + B -> 2 B", "2 B -> A + B", "B -> A"][..]),
    ];
    for (delta, reactions) in cases {
        let network = network(
            reactions
                .iter()
                .map(|&reaction| (reaction, Expr::integer(1))),
        );
        assert_eq!(network.deficiency().unwrap(), delta);
        assert!(
            shinar_feinberg_candidates(&network, AcrLimits::default())
                .unwrap()
                .is_empty()
        );
    }
}

#[test]
fn algebraic_saturation_removes_the_boundary_and_proves_nontrivial_rate_ratio() {
    let network = network([("A + B -> 2 B", k(1)), ("B -> A", k(2))]);
    let a = Species::new("A").unwrap();
    let point = assignment([("A", 3), ("B", 2), ("k1", 2), ("k2", 6)]);
    let limits = AcrLimits::default();
    let AlgebraicAcrOutcome::Conditional(formula) =
        certify_algebraic_acr(&network, &a, None, limits).unwrap()
    else {
        panic!("expected a conditional invariant without a positive witness");
    };
    assert_eq!(formula.value(), &quotient(k(2), k(1)));
    let AlgebraicAcrOutcome::Certified(certificate) =
        certify_algebraic_acr(&network, &a, Some(&point), limits).unwrap()
    else {
        panic!("expected ACR value to certify with a positive witness");
    };
    assert_eq!(certificate.invariant().value(), formula.value());
    assert_eq!(
        certificate
            .invariant()
            .evaluate(certificate.witness().point())
            .unwrap(),
        Some(rational(3))
    );
}

#[test]
fn algebraic_elimination_removes_a_coupled_species_from_the_invariant() {
    let network = network([
        ("B -> A", k(1)),
        ("A -> B", k(2)),
        ("0 -> B", k(3)),
        ("B -> 0", k(4)),
    ]);
    let a = Species::new("A").unwrap();
    let point = assignment([
        ("A", 3),
        ("B", 2),
        ("k1", 3),
        ("k2", 2),
        ("k3", 8),
        ("k4", 4),
    ]);
    let AlgebraicAcrOutcome::Certified(certificate) =
        certify_algebraic_acr(&network, &a, Some(&point), AcrLimits::default()).unwrap()
    else {
        panic!("expected a linear consequence in A and the rates alone");
    };
    assert_eq!(
        certificate.invariant().value(),
        &quotient(Expr::mul([k(1), k(3)]), Expr::mul([k(2), k(4)])),
    );
    assert_eq!(
        certificate
            .invariant()
            .evaluate(certificate.witness().point())
            .unwrap(),
        Some(rational(3)),
    );
}

#[test]
fn canceled_parameter_factor_remains_a_guard_at_exceptional_positive_rates() {
    let network = network([
        ("A -> 2 A", k(1)),
        ("A -> 0", k(2)),
        ("2 A -> A", k(1)),
        ("2 A -> 3 A", k(2)),
    ]);
    let a = Species::new("A").unwrap();
    let limits = AcrLimits::default();
    let point = assignment([("A", 1), ("k1", 2), ("k2", 1)]);
    let AlgebraicAcrOutcome::Certified(certificate) =
        certify_algebraic_acr(&network, &a, Some(&point), limits).unwrap()
    else {
        panic!("expected certified ACR off k1 = k2");
    };
    assert_eq!(certificate.invariant().value(), &RationalFunction::one());
    assert_eq!(certificate.invariant().guard().variables().len(), 2);
    for concentration in [1, 2] {
        let point = assignment([("A", concentration), ("k1", 1), ("k2", 1)]);
        let AlgebraicAcrOutcome::ExceptionalWitness { invariant, witness } =
            certify_algebraic_acr(&network, &a, Some(&point), limits).unwrap()
        else {
            panic!("equal rates admit multiple positive equilibria; cannot certify ACR");
        };
        assert_eq!(invariant.value(), &RationalFunction::one());
        assert_eq!(invariant.evaluate(witness.point()).unwrap(), None);
    }
}

#[test]
fn no_linear_consequence_is_not_a_certificate_for_zero_or_nonlinear_ideals() {
    let a = Species::new("A").unwrap();
    for (state, reactions) in [
        (assignment([("A", 2)]), &["A -> A"][..]),
        (assignment([("A", 2), ("B", 2)]), &["A -> B", "B -> A"][..]),
        (
            assignment([("A", 1), ("B", 2)]),
            &["2 A + B -> A + 2 B", "B -> A"][..],
        ),
    ] {
        let network = network(
            reactions
                .iter()
                .map(|&reaction| (reaction, Expr::integer(1))),
        );
        assert!(matches!(
            certify_algebraic_acr(&network, &a, Some(&state), AcrLimits::default()).unwrap(),
            AlgebraicAcrOutcome::NoLinearInvariant
        ));
    }
}

#[test]
fn witness_and_structural_work_limits_are_reported_without_certification() {
    let network = network([("A + B -> 2 B", k(1)), ("B -> A", k(2))]);
    let a = Species::new("A").unwrap();
    let limits = AcrLimits::default();
    assert!(matches!(
        shinar_feinberg_candidates(&network, limits.with_max_complex_pairs(0)),
        Err(CrntError::AcrLimitExceeded { limit: 0, .. })
    ));
    let incomplete = assignment([("A", 3), ("B", 2), ("k2", 6)]);
    assert!(matches!(
        certify_shinar_feinberg(&network, &a, &incomplete, limits),
        Err(CrntError::MissingValue(symbol)) if symbol == Symbol::new("k1")
    ));
    let boundary = assignment([("A", 3), ("B", 0), ("k1", 2), ("k2", 6)]);
    assert!(matches!(
        certify_shinar_feinberg(&network, &a, &boundary, limits),
        Err(CrntError::NonPositiveValue(symbol)) if symbol == Symbol::new("B")
    ));
    let exact = assignment([("A", 3), ("B", 2), ("k1", 2), ("k2", 6)]);
    assert!(matches!(
        certify_shinar_feinberg(&network, &a, &exact, limits.with_max_witness_bits(1)),
        Err(CrntError::PointValueLimit { limit: 1, .. })
    ));
}

fn network<'a>(rules: impl IntoIterator<Item = (&'a str, Expr)>) -> ReactionNetwork {
    ReactionNetwork::new(
        rules
            .into_iter()
            .map(|(rule, rate)| Reaction::parse(rule, rate).unwrap()),
    )
    .unwrap()
}

fn assignment<const N: usize>(entries: [(&str, i32); N]) -> BTreeMap<Symbol, BigRational> {
    entries
        .into_iter()
        .map(|(name, value)| (Symbol::new(name), rational(value)))
        .collect()
}

fn rational(value: i32) -> BigRational {
    BigRational::from_integer(value.into())
}

fn k(index: usize) -> Expr {
    Expr::symbol(format!("k{index}"))
}

fn quotient(numerator: Expr, denominator: Expr) -> RationalFunction {
    RationalFunction::new(
        Polynomial::from_expr(&numerator).unwrap(),
        Polynomial::from_expr(&denominator).unwrap(),
    )
    .unwrap()
}
