//! Exact Mellin transforms, projective graphs and concurrent evaluation.

use std::time::{Duration, Instant};

use rayon::prelude::*;
use symrs_core::{ExactConstant, with_timeout};

use super::*;
use crate::graph::InternalEdge;

fn factor(base: Expr, power: i32, slope: i32) -> EulerFactor {
    EulerFactor {
        polynomial: Polynomial::from_expr(&base).unwrap(),
        power: power.into(),
        slope: slope.into(),
    }
}

fn beta(shift: i32, scale: i32) -> TropicalSubtraction {
    let x = Expr::symbol("x");
    let base = Expr::add([
        Expr::integer(1),
        Expr::mul([Expr::integer(scale), x.clone()]),
    ]);
    TropicalSubtraction::new(
        &[Symbol::new("x")],
        &[factor(x, shift, 1), factor(base, -1, 0)],
    )
    .unwrap()
}

#[test]
fn regulated_beta_has_the_right_residue_and_finite_part_at_both_ends() {
    // ∫ x^(a+ε)/(1+cx) dlog x = c^(-a-ε) π/sin(π(a+ε)).
    let log_two = Expr::apply("Log", [Expr::integer(2)]);
    for a in [-2, -1, 0, 1, 2] {
        let integral = beta(a, 2);
        let residue = Expr::pow(Expr::integer(-2), -a).unwrap();
        assert_eq!(integral.integrate_coefficient(-1).unwrap(), residue);
        assert_eq!(
            integral.integrate_coefficient(0).unwrap(),
            Expr::mul([Expr::integer(-1), residue, log_two.clone()])
        );
    }
    let pi_squared = Expr::pow(Expr::exact_constant(ExactConstant::Pi), 2).unwrap();
    assert_eq!(
        beta(0, 1).integrate_coefficient(1).unwrap(),
        Expr::mul([Expr::rational(1, 6).unwrap(), pi_squared])
    );
}

#[test]
fn non_coordinate_facet_detects_the_weighted_blow_up() {
    // arXiv:2604.20954, §3: x² and y tie at (-1,-2); direct substitution
    // in the displayed tropical polynomial gives -ε, not +ε.
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let p = Expr::add([
        Expr::pow(x.clone(), 2).unwrap(),
        y.clone(),
        Expr::mul([x.clone(), y.clone()]),
    ]);
    let input = TropicalSubtraction::new(
        &["x", "y"].map(Symbol::new),
        &[factor(x, 2, 1), factor(y, 1, 1), factor(p, -2, -1)],
    )
    .unwrap();
    let normals: Vec<_> = input.facets().iter().map(|f| f.normal.clone()).collect();
    assert_eq!(
        normals,
        [[-1, -2], [0, 1], [1, 1]].map(|r| r.map(BigInt::from).to_vec())
    );
    assert!(input.facets()[0].degree.is_zero());
    assert_eq!(input.facets()[0].slope, BigInt::from(-1));
    assert_eq!(input.integrate_coefficient(-1).unwrap(), Expr::integer(1));
}

#[test]
fn nonunit_minor_and_projected_monomial_survive_localization() {
    // Same weighted blow-up in reversed coordinates: first pivot is -2,
    // whereas the integral dual lives on the unpinned variable x.
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let square = Expr::pow(x.clone(), 2).unwrap();
    let p = Expr::add([square.clone(), y.clone(), Expr::mul([x.clone(), y.clone()])]);
    let input = TropicalSubtraction::new(
        &["y", "x"].map(Symbol::new),
        &[factor(x.clone(), 2, 1), factor(y, 1, 1), factor(p, -2, -1)],
    )
    .unwrap();
    let residue = input.coefficient(-1).unwrap();
    assert_eq!(residue.len(), 1);
    assert_eq!(residue[0].variables, [Symbol::new("x")]);
    let base = Expr::add([Expr::integer(1), square]);
    let expected = Expr::mul([Expr::integer(2), x, Expr::pow(base.clone(), -2).unwrap()]);
    // The dlog measure retains x ≠ 0 on this open orthant.
    assert_eq!(
        residue[0].integrand.without_conditions(),
        expected.without_conditions()
    );
    let finite = input.coefficient(0).unwrap();
    let local = finite.iter().find(|f| f.variables.len() == 1).unwrap();
    assert_eq!(
        local.integrand.without_conditions(),
        Expr::mul([Expr::integer(-1), expected, Expr::apply("Log", [base])]).without_conditions()
    );
}

#[test]
fn positive_but_nonlinear_chart_reports_an_order_obstruction() {
    let x = Expr::symbol("x");
    let p = Expr::add([Expr::integer(1), Expr::pow(x.clone(), 2).unwrap()]);
    let plan = TropicalSubtraction::new(&[Symbol::new("x")], &[factor(x, 1, 0), factor(p, -1, 0)])
        .unwrap();
    let terms = plan.coefficient(0).unwrap();
    assert!(matches!(
        terms[0].linear_order(),
        Ok(LinearOrder::Obstructed { .. })
    ));
    assert!(matches!(
        plan.integrate_coefficient(0),
        Err(TropicalError::Integration(
            IntegrationError::ObstructedOrder(_)
        ))
    ));
}

#[test]
fn on_shell_triangle_finite_part_uses_all_counterterms() {
    // Γ(-ε)^2/Γ(1-2ε) for unit Euclidean momentum, without Γ(1+ε).
    let plan = kernel(&FeynmanGraph::massless_triangle(Expr::integer(-1)), 4);
    let pi_squared = Expr::pow(Expr::exact_constant(ExactConstant::Pi), 2).unwrap();
    assert_eq!(
        plan.integrate_coefficient(0).unwrap(),
        Expr::mul([Expr::rational(-1, 6).unwrap(), pi_squared])
    );
}

fn two_loop_vacuum(m: i32, n: i32) -> FeynmanGraph {
    let mut graph = FeynmanGraph::new();
    let [a, b, c] = std::array::from_fn(|_| graph.add_vertex());
    for (u, v, mass) in [(a, b, m), (b, a, m), (b, c, n), (c, b, n)] {
        graph
            .add_internal_edge(InternalEdge::new(u, v, Expr::integer(mass)))
            .unwrap();
    }
    graph
}

#[test]
fn two_loop_vacuum_matches_factorized_euclidean_bubbles() {
    let graph = two_loop_vacuum(2, 3);
    // The two momentum loops decouple at the common vertex. Γ(4−2)=1.
    let input = kernel(&graph, 2);
    assert_eq!(
        input.integrate_coefficient(0).unwrap(),
        Expr::rational(1, 6).unwrap()
    );
}

#[test]
fn incompatible_duals_trigger_continuation_before_subtraction() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let sum = Expr::add([Expr::integer(1), x.clone(), y.clone()]);
    let input = TropicalSubtraction::new(
        &["x", "y"].map(Symbol::new),
        &[factor(x, 0, 1), factor(y, 0, 1), factor(sum, 0, -3)],
    )
    .unwrap();
    assert!(
        input
            .facets()
            .iter()
            .all(|f| f.degree.is_zero() && f.slope == BigInt::from(-1))
    );
    // The paper’s example is Γ(ε)^3/Γ(3ε). Continuing along (1,1)
    // leaves two independent logarithmic rays, not a triple pole.
    assert!(input.coefficient(-3).unwrap().is_empty());
    assert_eq!(input.integrate_coefficient(-2).unwrap(), Expr::integer(3));
    assert_eq!(input.integrate_coefficient(-1).unwrap(), Expr::integer(0));
    let mut dimensions: Vec<_> = input
        .coefficient(0)
        .unwrap()
        .iter()
        .map(|f| f.variables.len())
        .collect();
    dimensions.sort_unstable();
    assert_eq!(dimensions, [0, 1, 1, 2]);
}

#[test]
fn minkowski_sum_requires_joint_not_just_individual_facets() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let p = Expr::add([Expr::integer(1), x.clone()]);
    let q = Expr::add([Expr::integer(1), y.clone()]);
    let input = TropicalSubtraction::new(
        &["y", "x"].map(Symbol::new),
        &[
            factor(x, 0, 1),
            factor(y, 0, 2),
            factor(p, -1, 0),
            factor(q, -1, 0),
        ],
    )
    .unwrap();
    assert_eq!(input.facets().len(), 4);
    assert_eq!(input.facets()[0].slope, BigInt::from(-2));
    assert_eq!(
        input.integrate_coefficient(-2).unwrap(),
        Expr::rational(1, 2).unwrap()
    );
}

#[test]
fn invalid_domains_and_cancellation_remain_distinct() {
    let x = Expr::symbol("x");
    let variables = [Symbol::new("x")];
    let bad = Expr::add([Expr::integer(-1), x.clone()]);
    assert!(matches!(
        TropicalSubtraction::new(&variables, &[factor(bad, -1, 0)]),
        Err(TropicalError::InvalidInput)
    ));
    assert!(matches!(
        TropicalSubtraction::new(&variables, &[factor(x.clone(), 1, 0)]),
        Err(TropicalError::Scaleless)
    ));
    let positive = factor(Expr::add([Expr::integer(1), x]), -1, 0);
    assert!(matches!(
        TropicalSubtraction::new(
            &["x", "x"].map(Symbol::new),
            std::slice::from_ref(&positive)
        ),
        Err(TropicalError::InvalidInput)
    ));
    let input = TropicalSubtraction::new(&variables, &[positive]).unwrap();
    assert!(matches!(
        input.coefficient(0),
        Err(TropicalError::Unregulated(_))
    ));
    assert!(
        matches!(with_timeout(Duration::ZERO, || input.coefficient(0)), Err(TropicalError::Cancelled(e)) if e.is_timeout())
    );
}

fn massive_cycle(edges: usize) -> FeynmanGraph {
    let mut graph = FeynmanGraph::new();
    let vertices: Vec<_> = (0..edges).map(|_| graph.add_vertex()).collect();
    for i in 0..edges {
        graph
            .add_internal_edge(InternalEdge::new(
                vertices[i],
                vertices[(i + 1) % edges],
                Expr::integer(1),
            ))
            .unwrap();
    }
    graph
}

fn kernel(graph: &FeynmanGraph, dimension: u32) -> TropicalSubtraction {
    TropicalSubtraction::from_graph(graph, dimension, |_| Expr::integer(0)).unwrap()
}

#[test]
fn rayon_workers_share_read_only_plans_and_reproduce_graph_periods() {
    // broadcast runs a task on each worker. This tests deterministic task-local
    // arithmetic, not lock freedom of Rayon, allocators or symbol interning.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let jobs = [
        (
            kernel(&FeynmanGraph::massless_triangle(Expr::integer(-2)), 4),
            -2,
        ),
        (
            kernel(&FeynmanGraph::massless_triangle(Expr::integer(-3)), 4),
            -1,
        ),
        (
            kernel(
                &FeynmanGraph::equal_mass_bubble(Expr::integer(5), Expr::integer(0)),
                2,
            ),
            0,
        ),
        (kernel(&massive_cycle(3), 2), 0),
        (kernel(&two_loop_vacuum(2, 3), 2), 0),
    ];
    let evaluate =
        |(plan, order): &(TropicalSubtraction, i32)| plan.integrate_coefficient(*order).unwrap();
    let serial = jobs.iter().map(evaluate).collect::<Vec<_>>();
    assert_eq!(
        serial,
        [
            Expr::rational(1, 2).unwrap(),
            Expr::mul([
                Expr::rational(-1, 3).unwrap(),
                Expr::apply("Log", [Expr::integer(3)])
            ]),
            Expr::rational(1, 5).unwrap(),
            Expr::rational(1, 2).unwrap(),
            Expr::rational(1, 6).unwrap(),
        ]
    );
    let results = pool.broadcast(|ctx| {
        (0..jobs.len())
            .map(|i| {
                let j = (ctx.index() + i) % jobs.len();
                (j, evaluate(&jobs[j]))
            })
            .collect::<Vec<_>>()
    });
    for (i, result) in results.into_iter().flatten() {
        assert_eq!(result, serial[i]);
    }
}

#[test]
fn leading_simplex_pole_prunes_lower_faces_without_a_bitmask_limit() {
    // Γ(ε)^n Γ(1−nε) has a unit leading coefficient. A full fan would
    // contain 2^n faces, but only the maximal cone contributes to ε^(-n).
    for n in [8, 24, 72] {
        let variables: Vec<_> = (0..n).map(|i| Symbol::new(format!("t{i}"))).collect();
        let mut factors: Vec<_> = variables
            .iter()
            .map(|x| factor(Expr::from(x), 0, 1))
            .collect();
        let sum =
            Expr::add(std::iter::once(Expr::integer(1)).chain(variables.iter().map(Expr::from)));
        factors.push(factor(sum, -1, 0));
        let input = TropicalSubtraction::new(&variables, &factors).unwrap();
        let result = input.coefficient(-n).unwrap();
        assert_eq!(
            result,
            [FaceIntegral {
                variables: vec![],
                integrand: Expr::integer(1)
            }]
        );
    }
}

#[test]
fn massive_cycle_simplex_matches_exact_hull_then_scales_to_large_charts() {
    for n in [3, 4, 5, 8, 16, 24] {
        let plan = kernel(&massive_cycle(n), 2);
        assert_eq!(plan.facets().len(), n);
        assert!(plan.facets().iter().all(|f| f.degree == BigInt::from(-1)));
        if n <= 5 {
            let supports: Vec<_> = plan.factors.iter().map(|p| p.support.as_slice()).collect();
            let mut reference = geometry::hull_normals(&supports, n - 1).unwrap();
            reference.sort_unstable();
            assert!(reference.iter().eq(plan.facets().iter().map(|f| &f.normal)));
        }
    }
}

#[test]
#[ignore = "manual raw timings for Newton analysis and graph integration"]
fn tropical_chart_timings() {
    for n in [3, 4, 5, 6] {
        let graph = massive_cycle(n);
        let plan = kernel(&graph, 2);
        let supports: Vec<_> = plan.factors.iter().map(|p| p.support.as_slice()).collect();
        let start = Instant::now();
        let mut reference = geometry::hull_normals(&supports, n - 1).unwrap();
        let generic = start.elapsed();
        reference.sort_unstable();
        let start = Instant::now();
        let facets = geometry::analyze(&plan.factors, &plan.shift).unwrap();
        let simplex = start.elapsed();
        assert!(reference.iter().eq(facets.iter().map(|f| &f.normal)));
        eprintln!(
            "massive cycle n={n}: generic hull={generic:?}, simplex including degrees={simplex:?}, facets={}",
            facets.len()
        );
    }
    let samples: Vec<_> = (1..=12)
        .map(|m| {
            kernel(
                &FeynmanGraph::equal_mass_bubble(Expr::integer(m), Expr::integer(0)),
                2,
            )
        })
        .collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let heavier: Vec<_> = (1..=12)
        .map(|m| kernel(&two_loop_vacuum(m, m + 1), 2))
        .collect();
    for (name, samples) in [("massive bubbles", samples), ("two-loop vacua", heavier)] {
        let integrate = |input: &TropicalSubtraction| input.integrate_coefficient(0).unwrap();
        let start = Instant::now();
        let serial = samples.iter().map(integrate).collect::<Vec<_>>();
        let elapsed = start.elapsed();
        let start = Instant::now();
        let parallel = pool.install(|| samples.par_iter().map(integrate).collect::<Vec<_>>());
        eprintln!(
            "12 {name}: serial={elapsed:?}, Rayon(4)={:?}",
            start.elapsed()
        );
        assert_eq!(serial, parallel);
    }
}
