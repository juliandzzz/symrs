//! Local chart selection, singularity, tearing and scaling contracts.

use std::collections::BTreeMap;

use symrs::{CancellationToken, DomainCondition, Expr, Symbol, with_cancellation};

use super::*;

fn model(rows: Vec<Expr>, chains: &[&[&str]]) -> DaeSystem {
    DaeSystem::new(
        rows,
        chains
            .iter()
            .map(|chain| chain.iter().map(Symbol::new).collect())
            .collect(),
        Symbol::new("t"),
    )
    .unwrap()
}

fn at(data: &[(&str, f64)]) -> BTreeMap<Symbol, f64> {
    data.iter().map(|(x, v)| (Symbol::new(x), *v)).collect()
}

#[test]
fn scaled_alias_forest_recovers_every_variable_and_keeps_guards() {
    let [a, b, c, t] = ["a", "b", "c", "t"].map(Expr::symbol);
    let dae = model(
        vec![a + 2 * &b, b - 3 * &c, c - t.pow_i64(-1).unwrap()],
        &[&["a"], &["b"], &["c"]],
    );
    let mut point = at(&[("t", 2.0)]);
    let chart = dae.reduce_at(&point, PantelidesLimits::default()).unwrap();
    assert_eq!(chart.aliases().len(), 2);
    assert_eq!(chart.unknowns().len(), 1);
    chart.solve(&mut point, 1e-12).unwrap();
    for (x, expected) in [("a", -3.0), ("b", 1.5), ("c", 0.5)] {
        assert!((point[&Symbol::new(x)] - expected).abs() < 1e-12);
    }
    point.insert(Symbol::new("t"), 0.0);
    let before = point.clone();
    assert!(chart.solve(&mut point, 1e-12).is_err());
    assert_eq!(point, before);
}

#[test]
fn pure_rate_alias_needs_no_solver_rows() {
    let dae = model(
        vec![Expr::symbol("dx") + 3 * Expr::symbol("x")],
        &[&["x", "dx"]],
    );
    let mut point = at(&[("x", 1.25)]);
    let chart = dae.reduce_at(&point, PantelidesLimits::default()).unwrap();
    assert_eq!((chart.structural_index(), chart.reduced_index()), (0, 0));
    assert!(chart.residuals().is_empty());
    chart.solve(&mut point, 1e-12).unwrap();
    assert!((point[&Symbol::new("dx")] + 3.75).abs() < 1e-12);
}

#[test]
fn nonlinear_cycle_uses_a_scalar_schur_complement_and_handles_implicit_singletons() {
    let [x, y, z, w] = ["x", "y", "z", "w"].map(Expr::symbol);
    let dae = model(
        vec![&x * &x + &y - 5, &y - &x - 1, &z - &x * &y, &w * &w - &z],
        &[&["x"], &["y"], &["z"], &["w"]],
    );
    let mut point = at(&[("x", 1.0), ("y", 2.0), ("w", 0.01)]);
    let chart = dae.reduce_at(&point, PantelidesLimits::default()).unwrap();
    let blocks = chart.blt().blocks();
    assert_eq!(blocks.len(), 3);
    assert_eq!(blocks[0].tear_residuals().len(), 1);
    assert_eq!(blocks[0].evaluation_order().len(), 1);
    assert_eq!(blocks[2].tear_residuals().len(), 1);
    chart.solve(&mut point, 1e-12).unwrap();
    let root = (17f64.sqrt() - 1.0) / 2.0;
    for (x, expected) in [("x", root), ("y", root + 1.0), ("z", 4.0), ("w", 2.0)] {
        assert!((point[&Symbol::new(x)] - expected).abs() < 1e-12);
    }
}

#[test]
fn guards_on_a_matched_variable_are_not_tested_at_an_artificial_zero() {
    let x = Expr::symbol("x");
    let residual = (&x - 2).with_domain_condition(DomainCondition::NonZero(x));
    let mut point = at(&[("x", 1.0)]);
    let chart = model(vec![residual], &[&["x"]])
        .reduce_at(&point, PantelidesLimits::default())
        .unwrap();
    chart.solve(&mut point, 1e-12).unwrap();
    assert!((point[&Symbol::new("x")] - 2.0).abs() < 1e-12);
}

#[test]
fn dummy_choice_follows_the_live_pendulum_minor_not_symbol_order() {
    let [x, y, l] = ["x", "y", "l"].map(Expr::symbol);
    let dae = model(
        vec![
            Expr::symbol("ddx") + &l * &x,
            Expr::symbol("ddy") + &l * &y + 1,
            &x * &x + &y * &y - 4,
        ],
        &[&["x", "dx", "ddx"], &["y", "dy", "ddy"], &["l"]],
    );
    let mut point = at(&[("x", 0.0), ("y", 2.0), ("dx", 3.0)]);
    let chart = dae.reduce_at(&point, PantelidesLimits::default()).unwrap();
    let states = chart
        .state_derivatives()
        .iter()
        .map(|(s, _)| s.name())
        .collect::<Vec<_>>();
    assert_eq!(states, ["x", "dx"]);
    chart.solve(&mut point, 1e-12).unwrap();
    assert!((point[&Symbol::new("ddy")] + 4.5).abs() < 1e-12);
    point.insert(Symbol::new("x"), 1.0);
    chart.solve(&mut point, 1e-12).unwrap();
    assert!((point[&Symbol::new("y")] - 3f64.sqrt()).abs() < 1e-12);
    assert!((point[&Symbol::new("dy")] + 3f64.sqrt()).abs() < 1e-12);
    assert!(matches!(
        dae.reduce_at(&BTreeMap::new(), PantelidesLimits::default()),
        Err(PantelidesError::SingularChart(0))
    ));
}

#[test]
fn large_offsets_are_not_an_implicit_derivative_budget() {
    let jets = (0..=160)
        .map(|k| Symbol::new(format!("x{k}")))
        .collect::<Vec<_>>();
    let rows = vec![
        Expr::from(&jets[160]) - Expr::symbol("lambda"),
        Expr::from(&jets[0]) - Expr::symbol("t").pow_i64(4).unwrap(),
    ];
    let dae = DaeSystem::new(
        rows,
        vec![jets, vec![Symbol::new("lambda")]],
        Symbol::new("t"),
    )
    .unwrap();
    let mut point = at(&[("t", 2.0)]);
    let chart = dae.reduce_at(&point, PantelidesLimits::default()).unwrap();
    assert_eq!(chart.structural_index(), 161);
    assert_eq!(chart.dummy_derivatives().len(), 160);
    assert!(chart.state_derivatives().is_empty());
    chart.solve(&mut point, 1e-12).unwrap();
    for (k, v) in [16.0, 32.0, 48.0, 48.0, 24.0, 0.0].into_iter().enumerate() {
        assert!((point[&Symbol::new(format!("x{k}"))] - v).abs() < 1e-12);
    }
}

#[test]
fn hall_failure_numeric_rank_loss_and_cancellation_remain_distinct() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let missing = model(vec![&x - 1, &x - 2], &[&["x"], &["y"]]);
    let limits = PantelidesLimits::unbounded().with_derivative_steps(0);
    assert!(matches!(
        pantelides_reduce(&missing, limits),
        Err(PantelidesError::StructurallySingular(_))
    ));
    let singular = model(vec![&x + &y - 3, 2 * x + 2 * y - 6], &[&["x"], &["y"]]);
    assert!(matches!(
        singular.reduce_at(&BTreeMap::new(), limits),
        Err(PantelidesError::SingularChart(0))
    ));
    let token = CancellationToken::new();
    token.cancel();
    assert!(matches!(
        with_cancellation(&token, || pantelides_reduce(&singular, limits)),
        Err(PantelidesError::Cancelled(_))
    ));
}

#[test]
fn thousands_of_sparse_feedback_pairs_keep_one_tear_each() {
    let n = 8192;
    let edges = (0..n).flat_map(|i| [(i, i), (i, i ^ 1)]);
    let graph = IncidenceGraph::new(n, n, edges, StructuralLimits::default()).unwrap();
    let blt = graph.decompose();
    assert_eq!(blt.blocks().len(), n / 2);
    assert!(
        blt.blocks()
            .iter()
            .all(|block| block.tear_residuals().len() == 1 && block.evaluation_order().len() == 1)
    );
    assert!(matches!(
        IncidenceGraph::new(usize::MAX, 0, [], StructuralLimits::unbounded()),
        Err(StructuralError::Capacity)
    ));
}

#[test]
fn elimination_revisits_sums_only_when_their_symbols_merge() {
    let [a, b, c, t] = ["a", "b", "c", "t"].map(Expr::symbol);
    let dae = model(
        vec![&a + &b - &c, &a - &b, c - t],
        &[&["a"], &["b"], &["c"]],
    );
    let mut point = at(&[("t", 10.0)]);
    let chart = dae.reduce_at(&point, PantelidesLimits::default()).unwrap();
    assert!(chart.unknowns().is_empty());
    chart.solve(&mut point, 1e-12).unwrap();
    assert!((point[&Symbol::new("b")] - 5.0).abs() < 1e-12);
}

#[test]
fn generated_derivatives_do_not_capture_parameters() {
    let [x, v, a, l, t, p] = ["x", "v", "a", "l", "t", "__dae_0_2"].map(Expr::symbol);
    let dae = model(
        vec![Expr::symbol("dx") - v, a - l, x - p * t.pow_i64(2).unwrap()],
        &[&["x", "dx"], &["v", "a"], &["l"]],
    );
    let mut point = at(&[("t", 3.0), ("__dae_0_2", 2.0)]);
    let chart = dae.reduce_at(&point, PantelidesLimits::default()).unwrap();
    chart.solve(&mut point, 1e-12).unwrap();
    for (name, expected) in [("x", 18.0), ("v", 12.0), ("l", 4.0), ("__dae_0_2", 2.0)] {
        assert!((point[&Symbol::new(name)] - expected).abs() < 1e-12);
    }
}
