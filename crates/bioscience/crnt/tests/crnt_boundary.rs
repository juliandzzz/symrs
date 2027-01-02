use symrs::math::SymbolicMatrixLimits;
use symrs::real_geometry::CadLimits;
use symrs::real_geometry::formula::{RealFormula, RelationOp};
use symrs::real_geometry::qe::decide_real_sentence;
use symrs::{Expr, Polynomial, RealAlgebraic, Symbol};
use symrs_crnt::CrntError;
use symrs_crnt::dynamics::{SteadyStateSystem, reduced_jacobian};
use symrs_crnt::network::{Reaction, ReactionNetwork, Species};

#[test]
fn minimal_siphons_agree_with_the_definition_for_every_subset() {
    let network = network(&["B + C -> A", "A -> B", "A -> C", "0 -> D"]);
    let species = network.species().cloned().collect::<Vec<_>>();
    let siphons = (1..(1 << species.len()))
        .map(|mask| {
            species
                .iter()
                .enumerate()
                .filter_map(|(i, s)| (mask & (1 << i) != 0).then_some(s.clone()))
                .collect::<Vec<_>>()
        })
        .filter(|candidate| {
            network.reactions().all(|reaction| {
                let (src, dst) = reaction.endpoints();
                !candidate.iter().any(|s| dst.coefficient(s) > 0)
                    || candidate.iter().any(|s| src.coefficient(s) > 0)
            })
        })
        .collect::<Vec<_>>();
    let mut minimal = siphons
        .iter()
        .filter(|candidate| {
            !siphons.iter().any(|other| {
                other.len() < candidate.len() && other.iter().all(|s| candidate.contains(s))
            })
        })
        .cloned()
        .collect::<Vec<_>>();
    minimal.sort_unstable();
    assert_eq!(
        minimal,
        vec![
            vec![species[0].clone(), species[1].clone()],
            vec![species[0].clone(), species[2].clone()]
        ]
    );
    assert_eq!(network.minimal_siphons().unwrap(), minimal);
    assert!(matches!(
        network.minimal_siphons_with_limit(4),
        Err(CrntError::SiphonSearchLimit { limit: 4 })
    ));
    assert!(
        ReactionNetwork::new([])
            .unwrap()
            .minimal_siphons_with_limit(0)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn boundary_trap_has_one_positive_root_and_an_unstable_boundary_root() {
    // A + B = 2 gives B' = B(2 − 2B): roots B=0 and B=1 have
    // opposite slopes ±2, and only B=1 lies in the positive locus.
    let network = network(&["A + B -> 2 B", "2 B -> A + B"]);
    let limits = SymbolicMatrixLimits::default();
    let state = SteadyStateSystem::new(&network, limits).unwrap();
    let a = species("A");
    let b = species("B");
    let cad = CadLimits::default();
    assert_eq!(network.minimal_siphons().unwrap(), vec![vec![b.clone()]]);
    assert!(
        state
            .decide_boundary_steady_state(&[Expr::integer(2)], std::slice::from_ref(&b), cad)
            .unwrap()
    );
    assert!(
        !state
            .decide_boundary_steady_state(&[Expr::integer(2)], std::slice::from_ref(&a), cad)
            .unwrap()
    );
    assert!(
        !state
            .decide_boundary_steady_state(&[Expr::integer(0)], &[a, b], cad)
            .unwrap()
    );
    let positive = state.positive_locus(&[Expr::integer(2)]).unwrap();
    let one = num_rational::BigRational::from_integer(1.into());
    let positive_point = ["A", "B"].map(|name| {
        (
            Symbol::new(name),
            RealAlgebraic::from_rational(one.clone()).unwrap(),
        )
    });
    assert!(positive.evaluate(&positive_point, cad).unwrap());
    let other = RealFormula::atom(
        Polynomial::from_expr(&Expr::add([Expr::symbol("B"), Expr::integer(-1)])).unwrap(),
        RelationOp::Ne,
    );
    let extra_positive_root = RealFormula::And(vec![positive, other]);
    let sentence = ["A", "B"]
        .into_iter()
        .fold(extra_positive_root, |body, variable| {
            RealFormula::Exists(Symbol::new(variable), Box::new(body))
        });
    assert!(!decide_real_sentence(&sentence, cad).unwrap().is_true());

    let reduced = reduced_jacobian(&network, limits).unwrap();
    let coefficient = reduced.get(0, 0).unwrap();
    let polynomial = Polynomial::from_expr(coefficient).unwrap();
    for (a, b, slope) in [(2, 0, 2), (1, 1, -2)] {
        let point = [(Symbol::new("A"), a.into()), (Symbol::new("B"), b.into())]
            .into_iter()
            .collect();
        assert_eq!(
            polynomial.evaluate(&point).unwrap(),
            num_rational::BigRational::from_integer(slope.into())
        );
    }
}

#[test]
fn steady_state_can_require_a_nonminimal_siphon() {
    let network = network(&["A -> 0", "B -> 0"]);
    let state = SteadyStateSystem::new(&network, SymbolicMatrixLimits::default()).unwrap();
    let a = species("A");
    let b = species("B");
    let cad = CadLimits::default();
    assert_eq!(
        network.minimal_siphons().unwrap(),
        vec![vec![a.clone()], vec![b.clone()]]
    );
    assert!(
        !state
            .decide_boundary_steady_state(&[], std::slice::from_ref(&a), cad)
            .unwrap()
    );
    assert!(
        state
            .decide_boundary_steady_state(&[], &[a, b], cad)
            .unwrap()
    );
}

#[test]
fn boundary_queries_validate_support_and_assume_positive_rates() {
    let rate = Expr::symbol("k");
    let network = ReactionNetwork::new([Reaction::parse("A -> B", rate).unwrap()]).unwrap();
    let state = SteadyStateSystem::new(&network, SymbolicMatrixLimits::default()).unwrap();
    let total = Expr::symbol("_crnt_other_0");
    let cad = CadLimits::default();
    assert!(
        state
            .decide_boundary_steady_state(std::slice::from_ref(&total), &[species("A")], cad)
            .unwrap()
    );
    assert!(
        !state
            .decide_boundary_steady_state(&[total], &[species("B")], cad)
            .unwrap()
    );
    assert!(matches!(
        state.decide_boundary_steady_state(&[], &[], cad),
        Err(CrntError::EmptyBoundaryFace)
    ));
    assert!(matches!(
        state.decide_boundary_steady_state(&[], &[species("C")], cad),
        Err(CrntError::UnknownBoundarySpecies(_))
    ));
}

#[test]
fn signed_totals_do_not_stand_in_for_class_positivity() {
    // The conserved form B − A can be negative even at a positive point.
    let network = network(&["A + B -> 0"]);
    let state = SteadyStateSystem::new(&network, SymbolicMatrixLimits::default()).unwrap();
    let cad = CadLimits::default();
    assert!(
        state
            .decide_boundary_steady_state(&[Expr::integer(-2)], &[species("B")], cad)
            .unwrap()
    );
    assert!(
        !state
            .decide_boundary_steady_state(&[Expr::integer(2)], &[species("B")], cad)
            .unwrap()
    );
}

fn network(reactions: &[&str]) -> ReactionNetwork {
    ReactionNetwork::new(
        reactions
            .iter()
            .map(|reaction| Reaction::parse(reaction, Expr::integer(1)).unwrap()),
    )
    .unwrap()
}

fn species(name: &str) -> Species {
    Species::new(name).unwrap()
}
