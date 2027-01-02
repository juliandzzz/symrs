//! End-to-end positivity, projection and witness checks.

use std::collections::HashMap;

use symrs::solvers::polyhedra::PolyhedronLimits;
use symrs::{Polynomial, RationalFunction, parse_expr};

use crate::dynamics::{
    DeterminantSign, critical_polynomial, newton::orthant_sign, reduced_determinant_sign,
};

use super::*;

#[test]
fn dual_site_mapk_pair_has_a_strict_total_threshold() {
    // Symmetric distributive two-site model. Each intermediate has a reverse
    // and a forward exit. The two enzyme totals are both 6.
    let model = network(
        [
            ("S0+U -> C0", 4),
            ("C0 -> S0+U", 1),
            ("C0 -> S1+U", 1),
            ("S1+U -> C1", 3),
            ("C1 -> S1+U", 1),
            ("C1 -> S2+U", 2),
            ("S2+V -> D2", 4),
            ("D2 -> S2+V", 1),
            ("D2 -> S1+V", 1),
            ("S1+V -> D1", 3),
            ("D1 -> S1+V", 1),
            ("D1 -> S0+V", 2),
        ]
        .map(|(rule, k)| (rule, Expr::integer(k))),
    );
    let totals = [Expr::symbol("T"), Expr::integer(6), Expr::integer(6)];
    let system = model.steady_state_system().unwrap();
    let chart = system.eliminate_conservation_laws(&totals).unwrap();
    assert_eq!(chart.coordinates().len(), 6);
    assert_eq!(chart.equations().len(), 6);
    assert_eq!(chart.reconstruction().len(), 3);

    // U = t, V = 3-t; reflecting the chain swaps U and V. S2 and both
    // free enzyme coordinates are reconstructed, not supplied by the graphs.
    let left = graph([
        ("C0", "6-2*t"),
        ("C1", "t"),
        ("D1", "3-t"),
        ("D2", "2*t"),
        ("S0", "(3-t)*t^-1"),
        ("S1", "1"),
    ]);
    let right = graph([
        ("C0", "2*t"),
        ("C1", "3-t"),
        ("D1", "t"),
        ("D2", "6-2*t"),
        ("S0", "t*(3-t)^-1"),
        ("S1", "1"),
    ]);
    let locus = chart.rational_pair_locus([&left, &right]).unwrap();
    let total = Symbol::new("T");
    let t = Symbol::new("t");
    assert_eq!(
        locus.free_variables(),
        BTreeSet::from([total.clone(), t.clone()])
    );
    let sample = BTreeMap::from([
        (total.clone(), BigRational::new(25.into(), 2.into())),
        (t.clone(), BigRational::from_integer(2.into())),
    ]);
    assert!(evaluate(&locus, &sample));
    let mut states = Vec::new();
    let params = BTreeMap::from([(total.clone(), sample[&total].clone())]);
    let exact = BTreeMap::from([(
        total.clone(),
        RealAlgebraic::from_rational(sample[&total].clone()).unwrap(),
    )]);
    let binding = HashMap::from([(t.clone(), sample[&t].clone())]);
    for graph in [left, right] {
        let coordinates = graph
            .into_iter()
            .map(|(x, value)| {
                (
                    x,
                    RealAlgebraic::from_rational(value.evaluate(&binding).unwrap()).unwrap(),
                )
            })
            .collect();
        let state = chart
            .reconstruct(coordinates, &exact, RealAlgebraicLimits::default())
            .unwrap();
        assert_positive_state(&model, &totals, &params, &state);
        states.push(state);
    }
    let u = Symbol::new("U");
    assert_eq!(
        states[0][&u].compare(&states[1][&u]).unwrap(),
        Ordering::Greater
    );

    // T = 10 + U/V + V/U. At T=12 the two graphs meet, so equality
    // cannot count as two states. Check the entire projection, not a grid.
    let projected = RealFormula::exists(t, locus)
        .eliminate_quantifiers_with_limits(CadLimits::default().with_max_variables(2))
        .unwrap();
    let threshold = RealFormula::expr_gt(&Expr::symbol("T"), &Expr::integer(12)).unwrap();
    let iff = SmtFormula::Iff(
        Box::new(SmtFormula::from_real_formula(&projected).unwrap()),
        Box::new(SmtFormula::from_real_formula(&threshold).unwrap()),
    );
    assert!(smt::solve(&!iff, SmtLimits::default()).is_unsat());
}

fn graph<const N: usize>(entries: [(&str, &str); N]) -> HashMap<Symbol, RationalFunction> {
    entries
        .into_iter()
        .map(|(name, value)| {
            (
                Symbol::new(name),
                RationalFunction::from_expr_algebraic(&parse_expr(value).unwrap()).unwrap(),
            )
        })
        .collect()
}

#[test]
fn newton_vertices_facets_and_inconclusive_interiors_are_distinct() {
    let sign = |s: &str| {
        orthant_sign(
            &Polynomial::from_expr(&parse_expr(s).unwrap()).unwrap(),
            PolyhedronLimits::unbounded(),
        )
        .unwrap()
    };
    // Neither lexicographic extreme changes sign, and evaluation at one
    // is positive. Only the upper vertex (1,3) has negative coefficient.
    assert_eq!(sign("1+x^2-x*y^3"), Some(DeterminantSign::ChangesSign));
    // All vertices are positive; on x+y degree two the three coefficients
    // sum to -1. The face is oblique and its interior term is decisive.
    assert_eq!(sign("4+x^2-3*x*y+y^2"), Some(DeterminantSign::ChangesSign));
    assert_eq!(sign("4+x^2-2*x*y+y^2"), None);
    assert_eq!(sign("(x-y)^2"), None);
    assert_eq!(sign("0"), Some(DeterminantSign::IdenticallyZero));
    assert!(!sign("x^3+y").unwrap().has_positive_root());
    assert!(!sign("-x*y-1").unwrap().has_positive_root());
    assert!(DeterminantSign::Nonnegative.has_positive_root());
}

#[test]
fn fixed_rate_critical_face_sign_changes_without_cad() {
    // Y is a catalyst. On the one-dimensional tangent space -J =
    // 4 + 3 X² - 9 XY + 3 Y². A zero of this derivative need not be a steady state.
    let model = network([
        ("X -> 0", Expr::integer(4)),
        ("3X -> 2X", Expr::integer(1)),
        ("2X+Y -> 3X+Y", parse_expr("9/2").unwrap()),
        ("X+2Y -> 2Y", Expr::integer(3)),
    ]);
    let matrix = SymbolicMatrixLimits::default();
    let p = critical_polynomial(&model, matrix).unwrap();
    assert_eq!(
        p,
        Polynomial::from_expr(&parse_expr("4+3*X^2-9*X*Y+3*Y^2").unwrap()).unwrap()
    );
    let sign = reduced_determinant_sign(&model, matrix, CadLimits::default().with_max_variables(0))
        .unwrap();
    assert_eq!(sign, DeterminantSign::ChangesSign);
    assert!(sign.has_positive_root());
}

#[test]
fn conservation_rank_not_species_count_controls_pair_cad() {
    // A + B = T and H_i = 1. Restricted ODE: A (A (T-A) - 2).
    let t = Expr::symbol("T");
    let cad = CadLimits::default().with_max_variables(2);
    for n in [4usize, 32, 96] {
        let mut reactions = vec![Reaction::parse("2A+B -> 3A", Expr::integer(1)).unwrap()];
        let rate = Expr::from_normalized_rational(BigRational::new(2.into(), n.into()));
        for index in 0..n {
            reactions
                .push(Reaction::parse(&format!("A+H{index} -> B+H{index}"), rate.clone()).unwrap());
        }
        let model = ReactionNetwork::new(reactions).unwrap();
        let mut totals = vec![Expr::integer(1); n + 1];
        totals[0] = t.clone();
        let region =
            multistationarity_region(&model, &totals, BifurcationLimits::default()).unwrap();
        assert_eq!(
            region.lifted_locus().free_variables().len(),
            2 * (n + 2) + 1
        );
        assert_eq!(
            region.predicate().free_variables(),
            BTreeSet::from([Symbol::new("T")])
        );
        let point = parameters([("T", 3)]);
        let pair = region.witness_at(&point, cad).unwrap().unwrap();
        assert_eq!(pair.states.len(), 2);
        for state in &pair.states {
            assert_eq!(state.len(), n + 2);
            assert_positive_state(&model, &totals, &point, state);
        }
        let x = Symbol::new("A");
        assert_ne!(
            pair.states[0][&x].compare(&pair.states[1][&x]).unwrap(),
            Ordering::Equal
        );
        assert!(
            region
                .witness_at(&parameters([("T", 2)]), cad)
                .unwrap()
                .is_none()
        );
    }
}

#[test]
fn signed_totals_and_graph_poles_are_not_positive_species() {
    // A and B have identical velocities, so the total B-A may be negative.
    let model = network([
        ("0 -> A+B", Expr::symbol("k")),
        ("A+B -> 0", Expr::integer(1)),
    ]);
    let system = model.steady_state_system().unwrap();
    let chart = system
        .eliminate_conservation_laws(&[Expr::symbol("T")])
        .unwrap();
    let locus = chart.positive_locus().unwrap();
    assert!(evaluate(
        &locus,
        &parameters([("T", -1), ("A", 2), ("k", 2)])
    ));
    assert!(!evaluate(
        &locus,
        &parameters([("T", -2), ("A", 1), ("k", -1)])
    ));
    assert!(matches!(
        system.eliminate_conservation_laws(&[]),
        Err(CrntError::TotalCount { .. })
    ));
    assert!(matches!(
        system.eliminate_conservation_laws(&[Expr::symbol("B")]),
        Err(CrntError::SpeciesParameterConflict(_))
    ));

    let continuum = network([("A -> 2A", Expr::integer(1)), ("A -> 0", Expr::integer(1))]);
    let line = continuum
        .steady_state_system()
        .unwrap()
        .eliminate_conservation_laws(&[])
        .unwrap();
    let rational = graph([("A", "t^-1")]);
    let other = graph([("A", "2*t^-1")]);
    let pair = line.rational_pair_locus([&rational, &other]).unwrap();
    assert!(evaluate(&pair, &parameters([("t", 1)])));
    assert!(!evaluate(&pair, &parameters([("t", 0)])));
    assert!(!evaluate(&pair, &parameters([("t", -1)])));
    assert!(!evaluate(
        &line.rational_pair_locus([&other, &other]).unwrap(),
        &parameters([("t", 1)])
    ));
    let cancellation = network([
        ("A+B -> 0", Expr::integer(1)),
        ("A+B -> 2A+2B", Expr::integer(1)),
    ]);
    let constrained = cancellation
        .steady_state_system()
        .unwrap()
        .eliminate_conservation_laws(&[Expr::integer(-2)])
        .unwrap();
    let inside = graph([("A", "3")]);
    for a in ["1", "2"] {
        let outside = graph([("A", a)]);
        let locus = constrained
            .rational_pair_locus([&inside, &outside])
            .unwrap();
        assert!(!evaluate(&locus, &BTreeMap::new()));
    }
    let invalid = graph([("unknown", "1")]);
    assert!(chart.rational_pair_locus([&invalid, &invalid]).is_err());
}

#[test]
fn parameter_intersection_distinguishes_fold_disjointness_and_unknown() {
    let region =
        multistationarity_region(&schlogl(5, 7), &[], BifurcationLimits::default()).unwrap();
    let c = Expr::symbol("c");
    let fold = RealFormula::expr_eq(&c, &Expr::integer(3)).unwrap();
    let outside = RealFormula::expr_gt(&c, &Expr::integer(3)).unwrap();
    assert!(
        region
            .verify_intersection(&fold, SmtLimits::default())
            .unwrap()
            .is_sat()
    );
    assert!(
        region
            .verify_intersection(&outside, SmtLimits::default())
            .unwrap()
            .is_unsat()
    );
    assert!(
        region
            .verify_intersection(&fold, SmtLimits::default().with_max_formula_nodes(0))
            .unwrap()
            .is_unknown()
    );
    let wrong = RealFormula::expr_gt(&Expr::symbol("X"), &Expr::integer(0)).unwrap();
    assert!(
        region
            .verify_intersection(&wrong, SmtLimits::default())
            .is_err()
    );
}
