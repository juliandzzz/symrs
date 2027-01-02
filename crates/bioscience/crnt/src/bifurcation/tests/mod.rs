use std::cmp::Ordering;

use crate::network::Reaction;

use super::*;

mod multistationarity;
mod paths;

#[test]
fn schlogl_discriminant_counts_the_fold_but_not_the_cusp_as_multiple() {
    let limits = BifurcationLimits::default();
    let schlogl = schlogl(5, 7);
    let multi = multistationarity_region(&schlogl, &[], limits).unwrap();
    let fold = saddle_node_region(&schlogl, &[], &Symbol::new("c"), limits).unwrap();
    let multi_qf = multi.quantifier_free(limits.cad).unwrap();
    let fold_qf = fold.quantifier_free(limits.cad).unwrap();
    assert_eq!(
        multi_qf.free_variables(),
        BTreeSet::from([Symbol::new("c")])
    );
    for (c, count) in [(2, 3), (3, 2), (4, 1)] {
        let point = parameters([("c", c)]);
        assert_eq!(evaluate(&multi_qf, &point), count >= 2);
        assert_eq!(evaluate(&fold_qf, &point), c == 3);
        let PositiveSteadyStates::Finite(states) =
            positive_steady_states(&schlogl, &[], &point, limits).unwrap()
        else {
            panic!("expected a finite fiber")
        };
        assert_eq!(states.len(), count);
        for state in states {
            assert_positive_state(&schlogl, &[], &point, &state);
        }
        if count >= 2 {
            let witness = multi.witness_at(&point, limits.cad).unwrap().unwrap();
            assert_ne!(
                witness.states[0][&Symbol::new("X")]
                    .compare(&witness.states[1][&Symbol::new("X")])
                    .unwrap(),
                Ordering::Equal
            );
        }
    }
    let x = Symbol::new("X");
    let witness = fold
        .witness_at(&parameters([("c", 3)]), limits.cad)
        .unwrap()
        .unwrap();
    assert_eq!(
        witness.states[0][&x].compare(&algebraic(1)).unwrap(),
        Ordering::Equal
    );
    let cusp = self::schlogl(3, 3);
    assert!(
        multistationarity_region(&cusp, &[], limits)
            .unwrap()
            .witness_at(&parameters([("c", 1)]), limits.cad)
            .unwrap()
            .is_none()
    );
    assert!(!evaluate(
        &saddle_node_region(&cusp, &[], &Symbol::new("c"), limits)
            .unwrap()
            .quantifier_free(limits.cad)
            .unwrap(),
        &parameters([("c", 1)])
    ));
}

#[test]
fn brusselator_hopf_projection_agrees_with_the_exact_threshold() {
    let network = network([
        ("0 -> X", Expr::symbol("a")),
        ("X -> Y", Expr::symbol("b")),
        ("2X+Y -> 3X", Expr::integer(1)),
        ("X -> 0", Expr::integer(1)),
    ]);
    let limits = BifurcationLimits::default();
    let region = spectral_hopf_region(&network, &[], limits).unwrap();
    let qf = region.quantifier_free(limits.cad).unwrap();
    let a = Expr::symbol("a");
    let b = Expr::symbol("b");
    let expected = RealFormula::and_all([
        RealFormula::expr_gt(&a, &Expr::integer(0)).unwrap(),
        RealFormula::expr_eq(&b, &Expr::add([Expr::integer(1), Expr::pow(a, 2).unwrap()])).unwrap(),
    ]);
    let equivalent = RealFormula::and_all([
        RealFormula::Implies(Box::new(qf.clone()), Box::new(expected.clone())),
        RealFormula::Implies(Box::new(expected), Box::new(qf)),
    ]);
    let theorem = RealFormula::forall(
        Symbol::new("a"),
        RealFormula::forall(Symbol::new("b"), equivalent),
    );
    assert!(theorem.decide().unwrap().is_true());
    let parameters = parameters([("a", 2), ("b", 5)]);
    let witness = region.witness_at(&parameters, limits.cad).unwrap().unwrap();
    assert_positive_state(&network, &[], &parameters, &witness.states[0]);
    assert_eq!(
        witness.states[0][&Symbol::new("X")]
            .compare(&algebraic(2))
            .unwrap(),
        Ordering::Equal
    );
}

#[test]
fn fold_uses_conserved_class_tangent_and_rejects_nontransverse_rates() {
    let limits = BifurcationLimits::default();
    let catalyzed = network([
        ("2X+Y -> 3X+Y", Expr::integer(5)),
        ("3X+Y -> 2X+Y", Expr::integer(1)),
        ("Y -> X+Y", Expr::symbol("c")),
        ("X+Y -> Y", Expr::integer(7)),
    ]);
    let totals = [Expr::symbol("T")];
    let c = Symbol::new("c");
    let point = parameters([("c", 3), ("T", 2)]);
    let fold = saddle_node_region(&catalyzed, &totals, &c, limits).unwrap();
    let witness = fold.witness_at(&point, limits.cad).unwrap().unwrap();
    assert_positive_state(&catalyzed, &totals, &point, &witness.states[0]);
    assert_eq!(
        witness.states[0][&Symbol::new("X")]
            .compare(&algebraic(1))
            .unwrap(),
        Ordering::Equal
    );
    assert!(
        fold.witness_at(&parameters([("c", 3), ("T", 0)]), limits.cad)
            .unwrap()
            .is_none()
    );
    assert!(matches!(
        saddle_node_region(&catalyzed, &[Expr::symbol("c")], &c, limits),
        Err(CrntError::InvalidBifurcation { .. })
    ));

    let scaled = network(
        [
            ("2X -> 3X", 5),
            ("3X -> 2X", 1),
            ("0 -> X", 3),
            ("X -> 0", 7),
        ]
        .into_iter()
        .flat_map(|(reaction, copies)| std::iter::repeat_n((reaction, Expr::symbol("k")), copies)),
    );
    let region = saddle_node_region(&scaled, &[], &Symbol::new("k"), limits).unwrap();
    assert!(
        region
            .witness_at(&parameters([("k", 1)]), limits.cad)
            .unwrap()
            .is_none()
    );
}

#[test]
fn coupled_fold_has_one_simple_zero_eigenvalue() {
    let x_odes = [
        ("2X -> 3X", Expr::integer(5)),
        ("3X -> 2X", Expr::integer(1)),
        ("0 -> X", Expr::symbol("c")),
        ("X -> 0", Expr::integer(7)),
    ];
    let coupled = network(
        x_odes
            .clone()
            .into_iter()
            .chain([("X -> X+Y", Expr::integer(1)), ("Y -> 0", Expr::integer(1))]),
    );
    let singular_family = network(
        x_odes
            .into_iter()
            .chain([("Y -> 2Y", Expr::integer(1)), ("Y -> 0", Expr::integer(1))]),
    );
    let limits = BifurcationLimits::default();
    let rate = Symbol::new("c");
    let point = parameters([("c", 3)]);
    let witness = saddle_node_region(&coupled, &[], &rate, limits)
        .unwrap()
        .witness_at(&point, limits.cad)
        .unwrap()
        .unwrap();
    for species in ["X", "Y"] {
        assert_eq!(
            witness.states[0][&Symbol::new(species)]
                .compare(&algebraic(1))
                .unwrap(),
            Ordering::Equal
        );
    }
    assert!(
        saddle_node_region(&singular_family, &[], &rate, limits)
            .unwrap()
            .witness_at(&point, limits.cad)
            .unwrap()
            .is_none()
    );
}

#[test]
fn exact_fibers_distinguish_point_sets_continua_and_limit_errors() {
    let limits = BifurcationLimits::default();
    let equilibrium = network([("A -> B", Expr::integer(2)), ("B -> A", Expr::integer(1))]);
    let totals = [Expr::symbol("T")];
    let point = parameters([("T", 3)]);
    let PositiveSteadyStates::Finite(states) =
        positive_steady_states(&equilibrium, &totals, &point, limits).unwrap()
    else {
        panic!("expected a finite fiber")
    };
    assert_eq!(states.len(), 1);
    assert_positive_state(&equilibrium, &totals, &point, &states[0]);
    assert!(
        multistationarity_region(&equilibrium, &totals, limits)
            .unwrap()
            .witness_at(&point, limits.cad)
            .unwrap()
            .is_none()
    );
    let no_cad = limits.with_cad(limits.cad.with_max_variables(0));
    let result = positive_steady_states(&equilibrium, &totals, &point, no_cad).unwrap();
    assert!(matches!(result, PositiveSteadyStates::Finite(states) if states.len() == 1));
    assert!(matches!(
        positive_steady_states(&equilibrium, &totals, &BTreeMap::new(), limits),
        Err(CrntError::MissingValue(_))
    ));
    assert!(matches!(
        spectral_hopf_region(&equilibrium, &totals, limits),
        Err(CrntError::NoHopfPair)
    ));

    let continuum = network([
        ("X -> 2X", Expr::integer(1)),
        ("X -> 0", Expr::integer(1)),
        ("0 -> Y", Expr::integer(1)),
        ("Y -> 0", Expr::integer(1)),
    ]);
    assert!(matches!(
        positive_steady_states(&continuum, &[], &BTreeMap::new(), no_cad),
        Err(CrntError::Geometry(_))
    ));
    let PositiveSteadyStates::Infinite { sample } =
        positive_steady_states(&continuum, &[], &BTreeMap::new(), limits).unwrap()
    else {
        panic!("expected a positive-dimensional fiber")
    };
    assert_positive_state(&continuum, &[], &BTreeMap::new(), &sample);
    assert!(
        multistationarity_region(&continuum, &[], limits)
            .unwrap()
            .witness(limits.cad)
            .unwrap()
            .is_some()
    );
}

fn schlogl(a: i32, d: i32) -> ReactionNetwork {
    network([
        ("2X -> 3X", Expr::integer(a)),
        ("3X -> 2X", Expr::integer(1)),
        ("0 -> X", Expr::symbol("c")),
        ("X -> 0", Expr::integer(d)),
    ])
}

fn network(reactions: impl IntoIterator<Item = (&'static str, Expr)>) -> ReactionNetwork {
    ReactionNetwork::new(
        reactions
            .into_iter()
            .map(|(rule, rate)| Reaction::parse(rule, rate).unwrap()),
    )
    .unwrap()
}

fn parameters<const N: usize>(values: [(&str, i32); N]) -> BTreeMap<Symbol, BigRational> {
    values
        .into_iter()
        .map(|(x, q)| (Symbol::new(x), BigRational::from_integer(q.into())))
        .collect()
}

fn algebraic(integer: i32) -> RealAlgebraic {
    RealAlgebraic::from_rational(BigRational::from_integer(integer.into())).unwrap()
}

fn evaluate(formula: &RealFormula, parameters: &BTreeMap<Symbol, BigRational>) -> bool {
    let sample: Vec<_> = parameters
        .iter()
        .map(|(x, q)| (x.clone(), RealAlgebraic::from_rational(q.clone()).unwrap()))
        .collect();
    formula.evaluate(&sample, CadLimits::default()).unwrap()
}

fn assert_positive_state(
    network: &ReactionNetwork,
    totals: &[Expr],
    parameters: &BTreeMap<Symbol, BigRational>,
    state: &EquilibriumPoint,
) {
    let sample: Vec<_> = state
        .iter()
        .map(|(x, value)| (x.clone(), value.clone()))
        .chain(
            parameters
                .iter()
                .map(|(x, q)| (x.clone(), RealAlgebraic::from_rational(q.clone()).unwrap())),
        )
        .collect();
    assert!(
        network
            .steady_state_system()
            .unwrap()
            .positive_locus(totals)
            .unwrap()
            .evaluate(&sample, CadLimits::default())
            .unwrap()
    );
}
