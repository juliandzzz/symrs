use std::collections::BTreeMap;

use symrs_algebra::{RationalFunction, Symbol};
use symrs_hep::ibp::IntegralFamilyError;
use symrs_hep::{
    Expr, FeynmanGraph, GraphError, GraphIbpError, IbpSystem, IntegralId, InternalEdge, Propagator,
    SeedBounds,
};

#[path = "fixtures/graph_ibp.rs"]
mod fixtures;
use fixtures::{assert_same_reduction, symbolic_box_system};

#[test]
fn graph_reduction_short_circuits_scaleless_components_before_ibp() {
    let mut graph = FeynmanGraph::tadpole(Expr::integer(0));
    let vertex = graph.vertices().next().unwrap();
    graph
        .add_internal_edge(InternalEdge::new(vertex, vertex, Expr::integer(2)))
        .unwrap();
    let polynomials = graph.symanzik(|_| unreachable!()).unwrap();
    assert!(!polynomials.f().is_zero());
    assert!(polynomials.is_scaleless());
    assert!(
        graph
            .to_ibp_family(vec![], vec![], Symbol::new("d"))
            .unwrap()
            .is_none()
    );
    let reduction = graph
        .reduce_graph_integral(
            vec![],
            vec![],
            Symbol::new("d"),
            &[1, 1],
            SeedBounds::default(),
        )
        .unwrap();
    assert!(reduction.stats.certified);
    assert_eq!(reduction.stats.identities, 0);
    assert_eq!(reduction.stats.primes, 0);
    assert!(reduction.masters.is_empty());
    assert!(reduction.solutions[&IntegralId::new(vec![1, 1, 0])].is_empty());
}

#[test]
fn sunrise_completion_accepts_a_user_numerator_and_fills_the_rest() {
    let graph = FeynmanGraph::sunrise(
        [Expr::integer(2), Expr::integer(3), Expr::integer(5)],
        Expr::symbol("s"),
    );
    let gram = graph.external_gram(None).unwrap();
    let custom = Propagator::massless(
        vec![RationalFunction::one(), RationalFunction::zero()],
        vec![RationalFunction::one()],
    );
    let dimension = Symbol::new("D");
    let family = graph
        .to_ibp_family(gram.clone(), vec![custom], dimension.clone())
        .unwrap()
        .unwrap();
    assert_eq!(family.loop_count(), 2);
    assert_eq!(family.external_count(), 1);
    assert_eq!(family.line_count(), 5);
    assert_eq!(family.dimension(), dimension);
    for line in 0..5 {
        assert_eq!(family.is_scalar_product_line(line), line >= 3);
    }
    assert!(matches!(
        graph.reduce_graph_integral(
            gram,
            vec![],
            dimension,
            &[1, 1, 1, 0, 1],
            SeedBounds::default()
        ),
        Err(GraphIbpError::PositiveNumerator(4))
    ));
}

#[test]
fn graph_pipeline_rejects_bad_topology_and_inconsistent_gram_matrices() {
    let dim = Symbol::new("d");
    assert!(matches!(
        FeynmanGraph::new().to_ibp_family(vec![], vec![], dim.clone()),
        Err(GraphIbpError::Graph(GraphError::DisconnectedRouting))
    ));
    let mut tree = FeynmanGraph::new();
    tree.add_vertex();
    assert!(matches!(
        tree.to_ibp_family(vec![], vec![], dim.clone()),
        Err(GraphIbpError::NoLoops)
    ));
    let graph = FeynmanGraph::massless_triangle(Expr::integer(1));
    assert!(matches!(
        graph.to_ibp_family(vec![], vec![], dim.clone()),
        Err(GraphIbpError::Family(
            IntegralFamilyError::ExternalProductShape { expected: 2 }
        ))
    ));
    let mut gram = graph.external_gram(None).unwrap();
    gram[0][1] = Expr::integer(0);
    assert!(matches!(
        graph.to_ibp_family(gram.clone(), vec![], dim.clone()),
        Err(GraphIbpError::Family(
            IntegralFamilyError::ExternalProductNotSymmetric
        ))
    ));
    gram[1][0] = Expr::integer(0);
    assert!(
        matches!(graph.to_ibp_family(gram, vec![], dim), Err(GraphIbpError::ExternalSquare(momentum)) if momentum == "p3")
    );
}

#[test]
fn graph_convenience_reduces_a_dotted_bubble_and_accepts_a_rational_scale() {
    let scale = Expr::pow(Expr::symbol("s"), -1).unwrap();
    let graph = FeynmanGraph::massless_bubble(scale);
    let gram = graph.external_gram(None).unwrap();
    let result = graph
        .reduce_graph_integral(
            gram,
            vec![],
            Symbol::new("D"),
            &[2, 1],
            SeedBounds::new(1, 0),
        )
        .unwrap();
    let master = IntegralId::new(vec![1, 1]);
    let dotted = IntegralId::new(vec![2, 1]);
    let expected = Expr::mul([
        Expr::symbol("s"),
        Expr::add([
            Expr::integer(3),
            Expr::mul([Expr::integer(-1), Expr::symbol("D")]),
        ]),
    ]);
    assert!(result.stats.certified);
    assert_eq!(result.masters, vec![master.clone()]);
    assert_eq!(
        result.solutions[&dotted][&master],
        RationalFunction::from_expr_algebraic(&expected).unwrap()
    );
}

#[test]
fn symbolic_graph_box_reduction_agrees_with_direct_in_d_and_t_over_s() {
    let (system, targets) = symbolic_box_system();
    let direct = system.reduce_direct(&targets).unwrap();
    let modular = system
        .reduce_modular_with_threads(&targets, &BTreeMap::new(), 2, 4)
        .unwrap();
    assert_same_reduction(&modular, &direct);
    assert_eq!(modular.masters.len(), 3);
    let expected = Expr::mul([
        Expr::add([
            Expr::integer(5),
            Expr::mul([Expr::integer(-1), Expr::symbol("d")]),
        ]),
        Expr::pow(Expr::symbol("x"), -1).unwrap(),
    ]);
    assert_eq!(
        modular.solutions[&targets[1]][&targets[2]],
        RationalFunction::from_expr_algebraic(&expected).unwrap()
    );
}

#[test]
fn two_loop_graph_triangle_dot_agrees_with_direct() {
    let graph = FeynmanGraph::massless_planar_triangle(Expr::integer(1));
    let family = graph
        .to_ibp_family(graph.external_gram(None).unwrap(), vec![], Symbol::new("d"))
        .unwrap()
        .unwrap();
    assert_eq!(family.line_count(), 7);
    let dotted = family.integral(&[2, 1, 1, 1, 1, 1, 0]).unwrap();
    let targets = std::slice::from_ref(&dotted);
    let system = IbpSystem::generate(&family, targets, SeedBounds::new(1, 0)).unwrap();
    let direct = system.reduce_direct(targets).unwrap();
    let modular = system
        .reduce_modular_with_threads(targets, &BTreeMap::new(), 2, 4)
        .unwrap();
    assert_same_reduction(&modular, &direct);
    assert!(!modular.solutions[&dotted].is_empty());
    assert!(!modular.masters.contains(&dotted));
}

#[test]
fn double_boxes_complete_two_numerator_lines_each() {
    for graph in [
        FeynmanGraph::planar_double_box(),
        FeynmanGraph::crossed_double_box(),
    ] {
        let gram = graph
            .external_gram(Some([Expr::symbol("s"), Expr::symbol("t")]))
            .unwrap();
        let family = graph
            .to_ibp_family(gram, vec![], Symbol::new("d"))
            .unwrap()
            .unwrap();
        assert_eq!(family.loop_count(), 2);
        assert_eq!(family.external_count(), 3);
        assert_eq!(family.line_count(), 9);
        assert!((0..7).all(|line| !family.is_scalar_product_line(line)));
        assert!((7..9).all(|line| family.is_scalar_product_line(line)));
    }
}
