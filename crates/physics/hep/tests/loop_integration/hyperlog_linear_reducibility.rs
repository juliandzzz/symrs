use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_algebra::{Polynomial, RationalFunction};
use symrs_core::{Expr, ExprView, Symbol};
use symrs_hep::graph::{ExternalLeg, FeynmanGraph, InternalEdge};
use symrs_hep::hyperlog::algebra::{HyperlogExpr, HyperlogWord};
use symrs_hep::hyperlog::fibration::change_fibration_basis;
use symrs_hep::hyperlog::fubini::{
    LinearOrder, LinearReducibilityError, LinearReducibilityOptions,
    analyze_graph_linear_reducibility, find_linear_integration_order,
};
use symrs_hep::hyperlog::integrate::{
    GraphPeriodOptions, IntegrationError, IntegrationSettings, ParametricIntegrateOptions,
    integrate_graph_period, integrate_graph_period_with, integrate_parametric,
    integrate_parametric_with, integrate_projective_graph_period_with, integrate_zero_to_infinity,
};
use symrs_hep::hyperlog::kite::kite_period;
use symrs_hep::hyperlog::numeric::{Complex64, evaluate_real, polylog, zeta_real};
use symrs_hep::hyperlog::reduction::CompatibilityGraph;

#[test]
fn symanzik_alphabets_discover_orders_across_topologies() {
    let options = LinearReducibilityOptions::default();
    for graph in [
        FeynmanGraph::bubble([Expr::integer(0), Expr::integer(1)], Expr::integer(-2)),
        FeynmanGraph::massless_triangle(Expr::integer(-1)),
        FeynmanGraph::massless_box(),
        FeynmanGraph::massless_sunrise(Expr::integer(-1)),
        FeynmanGraph::massive_kite(Expr::integer(0), Expr::integer(-2)),
        kite_with_masses(1, 3),
        FeynmanGraph::massless_planar_triangle(Expr::integer(-1)),
        wheel_three(),
    ] {
        let report = analyze_graph_linear_reducibility(&graph, &options).unwrap();
        let LinearOrder::Reducible {
            order,
            stage_alphabets,
        } = report.order
        else {
            panic!("expected a linear order for {graph:?}: {:?}", report.order);
        };
        assert_eq!(order.len(), graph.internal_edge_count() - 1);
        assert_eq!(stage_alphabets.len(), order.len());
        for (variable, alphabet) in order.iter().zip(stage_alphabets) {
            assert!(alphabet.iter().all(|polynomial| {
                let Some(index) = polynomial.variables().iter().position(|v| v == variable) else {
                    return true;
                };
                polynomial.terms().all(|(powers, _)| powers[index] <= 1)
            }));
        }
    }
}

#[test]
fn compatibility_edges_require_a_common_origin_with_a_compatible_triangle() {
    let x = Expr::symbol("x");
    let [a, b, c, d] = ["a", "b", "c", "d"].map(Expr::symbol);
    let polynomials = [&a, &b, &c, &d]
        .map(|letter| Polynomial::from_expr(&Expr::add([x.clone(), letter.clone()])).unwrap());
    let options = LinearReducibilityOptions::default();
    let graph = CompatibilityGraph::complete(&polynomials, &options).unwrap();
    let projected = graph
        .project(x.as_symbol().unwrap(), &options)
        .unwrap()
        .unwrap();
    let difference = |left: Expr, right: Expr| {
        Polynomial::from_expr(&Expr::add([left, Expr::mul([Expr::integer(-1), right])])).unwrap()
    };
    let [ab, ac, cd] = [
        difference(a.clone(), b),
        difference(a, c.clone()),
        difference(c, d),
    ];
    for polynomial in [&ab, &ac, &cd] {
        assert!(projected.polynomials().any(|entry| entry == polynomial));
    }
    let has_edge = |left, right| {
        projected
            .edges()
            .any(|(a, b)| (a == left && b == right) || (a == right && b == left))
    };
    assert!(has_edge(&ab, &ac));
    assert!(!has_edge(&ab, &cd));
    assert_eq!(projected.intersection(&projected), projected);
}

#[test]
fn parallel_factorization_keeps_the_same_order_certificate() {
    let graph = FeynmanGraph::massless_box();
    let compute = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                analyze_graph_linear_reducibility(&graph, &LinearReducibilityOptions::default())
                    .unwrap()
            })
    };
    assert_eq!(compute(1), compute(4));
}

#[test]
fn budget_exhaustion_is_never_an_obstruction() {
    let options = LinearReducibilityOptions {
        max_search_states: 0,
        ..LinearReducibilityOptions::default()
    };
    let result = find_linear_integration_order(&[], &[Symbol::new("x")], &options);
    assert!(matches!(
        result,
        Err(LinearReducibilityError::SearchBudgetExhausted { limit: 0 })
    ));
}

#[test]
fn obstruction_identifies_the_actual_quadratic_after_a_valid_prefix() {
    let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
    let nonlinear = Expr::add([
        Expr::pow(x.clone(), 2).unwrap(),
        Expr::pow(y.clone(), 2).unwrap(),
        Expr::integer(1),
    ]);
    let polynomial = Polynomial::from_expr(&nonlinear).unwrap();
    let linear = Polynomial::from_expr(&Expr::add([z, Expr::integer(1)])).unwrap();
    let variables = ["x", "y", "z"].map(Symbol::new);
    let report = find_linear_integration_order(
        &[polynomial.clone(), linear],
        &variables,
        &LinearReducibilityOptions::default(),
    )
    .unwrap();
    let LinearOrder::Obstructed {
        best_prefix,
        remaining_variables,
        obstructing_polynomials,
    } = report.order
    else {
        panic!("irreducible quadratic produced a false certificate");
    };
    assert_eq!(best_prefix, [Symbol::new("z")]);
    assert_eq!(remaining_variables, [Symbol::new("x"), Symbol::new("y")]);
    assert_eq!(obstructing_polynomials, [polynomial]);

    let sunrise = FeynmanGraph::massive_sunrise(Expr::integer(1), Expr::integer(-1));
    let report =
        analyze_graph_linear_reducibility(&sunrise, &LinearReducibilityOptions::default()).unwrap();
    assert!(matches!(report.order, LinearOrder::Obstructed { .. }));
}

#[test]
fn moving_letters_agree_in_exact_differential_and_at_interior_points() {
    let x = Expr::symbol("x");
    let variable = x.as_symbol().unwrap();
    let moving_letter = Expr::mul([Expr::integer(-1), Expr::add([Expr::integer(1), x.clone()])]);
    let word = HyperlogWord::new([Expr::integer(0), moving_letter]);
    let terms = change_fibration_basis(&word, &x, variable).unwrap();
    let mut basis = HyperlogExpr::new();
    for term in &terms {
        assert!(term.constants.is_empty());
        basis
            .add_term(term.word.clone(), term.coefficient.to_expr().unwrap())
            .unwrap();
    }
    let derivative = basis.derivative(variable).unwrap();
    let x_rational = RationalFunction::variable(variable.clone());
    let kernel = x_rational
        .reciprocal()
        .unwrap()
        .sub(
            &x_rational
                .add(&RationalFunction::one())
                .unwrap()
                .reciprocal()
                .unwrap(),
        )
        .unwrap();
    let half = HyperlogWord::new([Expr::rational(-1, 2).unwrap()]);
    let one = HyperlogWord::new([Expr::integer(-1)]);
    let mut expected = HyperlogExpr::new();
    expected.add_term(half, kernel.to_expr().unwrap()).unwrap();
    expected
        .add_term(one, kernel.neg().to_expr().unwrap())
        .unwrap();
    assert_eq!(derivative.to_formal_expr(&x), expected.to_formal_expr(&x));

    for divisor in [16, 8, 4] {
        let point = BigRational::new(1.into(), divisor.into());
        let letter = -BigRational::one() - &point;
        let direct = evaluate_real(&[0.0, letter.to_f64().unwrap()], point.to_f64().unwrap())
            .unwrap()
            .value
            .re;
        let series = word_series(&[BigRational::zero(), letter], &point);
        let mut rebased = BigRational::zero();
        let mut as_float = 0.0;
        for term in &terms {
            let letters = term
                .word
                .letters()
                .iter()
                .map(|a| a.as_rational().unwrap().clone())
                .collect::<Vec<_>>();
            let floating_letters = letters
                .iter()
                .map(|a| a.to_f64().unwrap())
                .collect::<Vec<_>>();
            let coefficient = term.coefficient.as_rational().unwrap();
            as_float += coefficient.to_f64().unwrap()
                * evaluate_real(&floating_letters, point.to_f64().unwrap())
                    .unwrap()
                    .value
                    .re;
            rebased += coefficient * word_series(&letters, &point);
        }
        assert_near(as_float, direct, 2e-13);
        // All Taylor ratios are at most 1/2, so the 180-term tails are below 10^-45.
        assert!((rebased - series).abs() < BigRational::new(1.into(), 10_u32.into()).pow(45));
    }
}

#[test]
fn automatically_changes_a_nonlinear_input_order() {
    let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
    let denominator = Expr::add([
        Expr::mul([x.clone(), z.clone()]),
        Expr::mul([
            Expr::add([y.clone(), z.clone()]),
            Expr::add([y, Expr::mul([Expr::integer(2), z.clone()])]),
        ]),
    ]);
    let integrand = Expr::mul([z, Expr::pow(denominator, -2).unwrap()]);
    let variables = ["y", "x", "z"].map(Symbol::new);
    assert!(integrate_parametric(&integrand, &variables).is_err());
    let options =
        ParametricIntegrateOptions::default().with_search(LinearReducibilityOptions::default());
    assert_eq!(
        integrate_parametric_with(&integrand, &variables, &options).unwrap(),
        Expr::apply("Log", [Expr::integer(2)]),
    );
}

#[test]
fn automatic_integration_matches_a_nondiagonal_schwinger_quadrature() {
    let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
    let u = Expr::add([y.clone(), z.clone()]);
    let v = Expr::add([Expr::mul([Expr::integer(2), y]), z]);
    let integrand = Expr::pow(
        Expr::mul([u.clone(), Expr::add([x.clone(), u]), Expr::add([x, v])]),
        -1,
    )
    .unwrap();
    let result = integrate_parametric_with(
        &integrand,
        &["x", "y", "z"].map(Symbol::new),
        &ParametricIntegrateOptions::default().with_search(LinearReducibilityOptions::default()),
    )
    .unwrap();
    // x=(1+y)s/(1−s), y=t/(1−t) gives the unit-square kernel below.
    let numerical = simpson_unit(|t| simpson_unit(|s| 1.0 / (1.0 + (1.0 - s) * t)));
    assert_near(real(&result), numerical, 1e-11);
    assert_near(real(&result), std::f64::consts::PI.powi(2) / 12.0, 1e-11);
}

#[test]
fn strict_endpoint_certification_uses_exact_symbolic_log_products() {
    let [x, a, b] = ["x", "a", "b"].map(Expr::symbol);
    let p = Expr::add([a.clone(), b.clone()]);
    let q = Expr::add([a.clone(), Expr::mul([Expr::integer(2), b.clone()])]);
    let r = Expr::add([Expr::mul([Expr::integer(2), a]), b]);
    let log = |arg| Expr::apply("Log", [arg]);
    let difference = Expr::add([
        log(Expr::mul([p.clone(), q.clone()])),
        Expr::mul([Expr::integer(-1), log(Expr::mul([q, r.clone()]))]),
        Expr::mul([
            Expr::integer(-1),
            log(Expr::mul([p, Expr::pow(r, -1).unwrap()])),
        ]),
    ]);
    let pole = Expr::pow(x.clone(), -1).unwrap();
    let variable = x.as_symbol().unwrap();
    let canceled = Expr::mul([pole.clone(), difference.clone()]);
    assert_eq!(
        integrate_zero_to_infinity(&canceled, variable).unwrap(),
        Expr::integer(0)
    );
    let divergent = Expr::mul([pole, Expr::add([difference, log(Expr::integer(2))])]);
    assert!(matches!(
        integrate_zero_to_infinity(&divergent, variable),
        Err(IntegrationError::Divergence {
            power: 0,
            log_power: 1,
            ..
        }),
    ));
}

#[test]
fn graph_period_normalizes_both_finite_integrals_and_logarithmic_residues() {
    let graph = FeynmanGraph::bubble([Expr::integer(1), Expr::integer(2)], Expr::integer(0));
    let options = GraphPeriodOptions {
        dimension: 2,
        ..GraphPeriodOptions::default()
    };
    assert_eq!(
        integrate_graph_period_with(&graph, &options).unwrap(),
        Expr::apply("Log", [Expr::integer(2)])
    );
    assert_eq!(integrate_graph_period(&graph).unwrap(), Expr::integer(1));
}

#[test]
fn two_dimensional_bubble_integrates_algebraic_quadratic_exactly() {
    let options = GraphPeriodOptions {
        dimension: 2,
        ..GraphPeriodOptions::default()
    };
    let graph = |s| FeynmanGraph::equal_mass_bubble(Expr::integer(1), Expr::integer(s));
    let root = Expr::pow_rational(Expr::integer(5), BigRational::new(1.into(), 2.into())).unwrap();
    let ratio = Expr::mul([
        Expr::rational(1, 4).unwrap(),
        Expr::pow(Expr::add([Expr::integer(3), root.clone()]), 2).unwrap(),
    ]);
    let exact = integrate_graph_period_with(&graph(-1), &options).unwrap();
    assert_eq!(
        exact,
        Expr::mul([
            Expr::rational(1, 5).unwrap(),
            root,
            Expr::apply("Log", [ratio])
        ])
    );
    assert_near(real(&exact), 0.860_817_881_928_008, 1e-14);
    assert_eq!(
        integrate_graph_period_with(&graph(0), &options).unwrap(),
        Expr::integer(1)
    );
    let below_threshold = integrate_graph_period_with(&graph(1), &options).unwrap();
    assert_near(
        real(&below_threshold),
        2.0 * std::f64::consts::PI / (3.0 * 3.0_f64.sqrt()),
        1e-14,
    );
    assert!(matches!(
        integrate_graph_period_with(&graph(4), &options),
        Err(IntegrationError::InteriorPole(_))
    ));
    let spacelike = graph(-1);
    let symanzik = spacelike.symanzik(|_| Expr::integer(-1)).unwrap();
    let limited = GraphPeriodOptions {
        integration: IntegrationSettings {
            max_weight: 0,
            ..options.integration
        },
        ..options
    };
    assert!(matches!(
        integrate_projective_graph_period_with(&spacelike, &symanzik, &limited),
        Err(IntegrationError::WeightLimit)
    ));
}

#[test]
fn graph_period_uses_configured_multi_leg_cut_invariants() {
    let mut graph = FeynmanGraph::new();
    let a = graph.add_vertex();
    let b = graph.add_vertex();
    for (from, to) in [(a, b), (b, a)] {
        graph
            .add_internal_edge(InternalEdge::new(from, to, Expr::integer(1)))
            .unwrap();
    }
    for (vertex, name) in [(a, "p1"), (a, "p2"), (b, "p3"), (b, "p4")] {
        graph
            .attach_external_leg(ExternalLeg::new(vertex, name, Expr::integer(0)))
            .unwrap();
    }
    let options = GraphPeriodOptions {
        dimension: 2,
        ..GraphPeriodOptions::default()
    };
    let invariant = Expr::integer(-1);
    let configured = options.with_kinematics(|_| invariant.clone());
    let bubble = FeynmanGraph::equal_mass_bubble(Expr::integer(1), invariant.clone());
    assert_eq!(
        integrate_graph_period_with(&graph, &configured).unwrap(),
        integrate_graph_period_with(&bubble, &options).unwrap(),
    );
}

#[test]
fn positive_but_divergent_graph_does_not_get_a_convergence_certificate() {
    let graph = FeynmanGraph::massless_triangle(Expr::integer(-1));
    assert!(matches!(
        integrate_graph_period(&graph),
        Err(IntegrationError::Divergence { .. }),
    ));
}

#[test]
fn wheel_three_is_exactly_six_zeta_three() {
    let exact = integrate_graph_period(&wheel_three()).unwrap();
    let expected = Expr::mul([Expr::integer(6), Expr::apply("Zeta", [Expr::integer(3)])]);
    assert_eq!(exact, expected);
}

#[test]
fn general_graph_kite_matches_independent_exact_radial_period() {
    for (first, second) in [(0, 0), (1, 3)] {
        let graph = kite_with_masses(first, second);
        let result = integrate_graph_period(&graph).unwrap();
        let m1 = BigRational::from_integer(first.into());
        let m2 = BigRational::from_integer(second.into());
        let scale = BigRational::from_integer(2.into());
        let reference = kite_period(&scale, [&m1, &m2]).unwrap();
        if first == 0 && second == 0 {
            assert_eq!(result, reference);
        } else {
            assert_near(real(&result), real(&reference), 1e-10);
            assert_near(real(&result), 1.069_892_251_674_597, 1e-10);
        }
    }
}

fn kite_with_masses(first: i64, second: i64) -> FeynmanGraph {
    let mut graph = FeynmanGraph::new();
    let [a, b, c, d] = std::array::from_fn(|_| graph.add_vertex());
    for (from, to, m2) in [
        (a, b, first),
        (b, c, second),
        (c, d, 0),
        (d, a, 0),
        (b, d, 0),
    ] {
        graph
            .add_internal_edge(InternalEdge::new(from, to, Expr::integer(m2)))
            .unwrap();
    }
    for (vertex, name) in [(a, "p1"), (c, "p2")] {
        graph
            .attach_external_leg(ExternalLeg::new(vertex, name, Expr::integer(-2)))
            .unwrap();
    }
    graph
}

fn wheel_three() -> FeynmanGraph {
    let mut graph = FeynmanGraph::new();
    let [a, b, c, d] = std::array::from_fn(|_| graph.add_vertex());
    for (from, to) in [(a, b), (a, c), (a, d), (b, c), (b, d), (c, d)] {
        graph
            .add_internal_edge(InternalEdge::new(from, to, Expr::integer(0)))
            .unwrap();
    }
    graph
}

fn word_series(letters: &[BigRational], point: &BigRational) -> BigRational {
    const TERMS: usize = 180;
    let mut tail = vec![BigRational::zero(); TERMS + 1];
    tail[0] = BigRational::one();
    for letter in letters.iter().rev() {
        let mut next = vec![BigRational::zero(); TERMS + 1];
        if letter.is_zero() {
            assert!(tail[0].is_zero());
            for n in 1..=TERMS {
                next[n] = &tail[n] / BigRational::from_integer(n.into());
            }
        } else {
            let mut coefficient = BigRational::zero();
            for n in 1..=TERMS {
                coefficient = (&coefficient - &tail[n - 1]) / letter;
                next[n] = &coefficient / BigRational::from_integer(n.into());
            }
        }
        tail = next;
    }
    tail.into_iter()
        .rev()
        .fold(BigRational::zero(), |acc, c| acc * point + c)
}

fn simpson_unit(f: impl Fn(f64) -> f64) -> f64 {
    const INTERVALS: u32 = 512;
    let step = 1.0 / f64::from(INTERVALS);
    let interior = (1..INTERVALS)
        .map(|i| {
            let weight = if i.is_multiple_of(2) { 2.0 } else { 4.0 };
            weight * f(f64::from(i) * step)
        })
        .sum::<f64>();
    (f(0.0) + interior + f(1.0)) * step / 3.0
}

fn real(expression: &Expr) -> f64 {
    match expression.view() {
        ExprView::Rational(r) => r.to_f64().unwrap(),
        ExprView::Add(terms) => terms.iter().map(real).sum(),
        ExprView::Mul(factors) => factors.iter().map(real).product(),
        ExprView::Pow { base, exponent } => real(base).powi(exponent.to_i32().unwrap()),
        ExprView::RationalPow { base, exponent } => real(base).powf(exponent.to_f64().unwrap()),
        ExprView::Function { function, args } => match (function.name(), args) {
            ("Pi", []) => std::f64::consts::PI,
            ("Log", [argument]) => real(argument).ln(),
            ("ArcTan", [argument]) => real(argument).atan(),
            ("PolyLog", [order, argument]) => {
                polylog(
                    order.as_rational().unwrap().to_u32().unwrap(),
                    Complex64::from_real(real(argument)),
                )
                .unwrap()
                .value
                .re
            }
            ("Zeta", [order]) => zeta_real(real(order)).unwrap().value.re,
            ("G", _) => {
                let (point, letters) = args.split_last().unwrap();
                let letters = letters.iter().map(real).collect::<Vec<_>>();
                let result = evaluate_real(&letters, real(point))
                    .unwrap_or_else(|error| panic!("{expression}: {error}"));
                assert!(result.value.im.abs() < 1e-12);
                result.value.re
            }
            _ => panic!("cannot evaluate {expression}"),
        },
        _ => panic!("cannot evaluate {expression}"),
    }
}

fn assert_near(value: f64, expected: f64, tolerance: f64) {
    assert!(
        (value - expected).abs() < tolerance,
        "got {value:.16}, expected {expected:.16}"
    );
}
