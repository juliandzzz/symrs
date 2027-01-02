use num_bigint::BigUint;
use symrs_hep::{ExternalLeg, FeynmanGraph, GraphError, InternalEdge};

use super::support::*;

#[test]
fn benchmark_graph_topology_and_symmetry() {
    let s = sym("s");
    let m = sym("m2");
    let [m1, m3] = ["m1", "m3"].map(sym);
    let cases = [
        (FeynmanGraph::tadpole(m.clone()), (1, 1, 0, 1), 2),
        (FeynmanGraph::massless_bubble(s.clone()), (2, 2, 2, 1), 2),
        (
            FeynmanGraph::equal_mass_bubble(m.clone(), s.clone()),
            (2, 2, 2, 1),
            2,
        ),
        (
            FeynmanGraph::bubble([m.clone(), z()], s.clone()),
            (2, 2, 2, 1),
            1,
        ),
        (FeynmanGraph::massless_triangle(s.clone()), (3, 3, 3, 1), 1),
        (FeynmanGraph::massless_box(), (4, 4, 4, 1), 1),
        (FeynmanGraph::massless_sunrise(s.clone()), (2, 3, 2, 2), 6),
        (
            FeynmanGraph::massive_sunrise(m.clone(), s.clone()),
            (2, 3, 2, 2),
            6,
        ),
        (FeynmanGraph::crossed_double_box(), (6, 7, 4, 2), 1),
        (
            FeynmanGraph::massless_planar_triangle(s.clone()),
            (5, 6, 3, 2),
            1,
        ),
        (FeynmanGraph::massive_box(m.clone()), (4, 4, 4, 1), 1),
        (
            FeynmanGraph::sunrise([m1, m.clone(), m3], s.clone()),
            (2, 3, 2, 2),
            1,
        ),
        (FeynmanGraph::massive_kite(m, s), (4, 5, 2, 2), 2),
        (FeynmanGraph::planar_double_box(), (6, 7, 4, 2), 1),
    ];
    for (graph, sizes, symmetry) in cases {
        assert_eq!(
            (
                graph.vertex_count(),
                graph.internal_edge_count(),
                graph.external_leg_count(),
                graph.loop_number()
            ),
            sizes
        );
        assert_eq!(graph.has_tadpole(), sizes.0 == 1);
        assert!(graph.is_connected());
        assert!(graph.is_one_particle_irreducible());
        assert!(graph.bridges().is_empty());
        assert_eq!(graph.symmetry_factor(), symmetry);
        let routing = graph.route_momenta().unwrap();
        assert_eq!(routing.loop_count(), sizes.3);
        assert_eq!(routing.external_momenta().len(), sizes.2.saturating_sub(1));
        assert!(graph.conserves_momentum(&routing));
    }
}

#[test]
fn bridges_and_kept_edge_subtopologies_preserve_incidence() {
    let mut graph = FeynmanGraph::massless_bubble(sym("s"));
    let a = graph.vertices().next().unwrap();
    let c = graph.add_vertex();
    let bridge = graph
        .add_internal_edge(InternalEdge::new(c, a, z()))
        .unwrap();
    let loop_edge = graph
        .add_internal_edge(InternalEdge::new(c, c, z()))
        .unwrap();
    assert_eq!(graph.bridges(), [bridge]);
    assert_eq!(graph.loop_number(), 2);
    assert!(!graph.is_one_particle_irreducible());
    let cut = graph.subtopology(&[loop_edge]).unwrap();
    assert_eq!(cut.connected_components().len(), 3);
    assert_eq!(cut.loop_number(), 1);
    assert_eq!(cut.external_leg_count(), 2);
    assert!(matches!(
        cut.route_momenta(),
        Err(GraphError::DisconnectedRouting)
    ));
    assert!(matches!(
        cut.subtopology(&[bridge]),
        Err(GraphError::UnknownEdge(_))
    ));
    assert!(matches!(
        cut.clone()
            .attach_external_leg(ExternalLeg::new(a, "p1", z())),
        Err(GraphError::DuplicateExternalMomentum(_))
    ));
    let empty = FeynmanGraph::new();
    assert_eq!(empty.loop_number(), 0);
    assert!(!empty.is_connected());
    assert!(matches!(
        FeynmanGraph::new().add_internal_edge(InternalEdge::new(a, c, z())),
        Err(GraphError::UnknownVertex(_))
    ));
}

#[test]
fn canonical_certificate_preserves_all_half_edge_colors() {
    let graph = |relabel, swapped_masses, swapped_legs, altered_tag| {
        let mut graph = FeynmanGraph::new();
        let [a, b, c] = std::array::from_fn(|_| graph.add_vertex());
        let (a, c) = if relabel { (c, a) } else { (a, c) };
        let [m1, m2] = if swapped_masses {
            [sym("m2"), sym("m1")]
        } else {
            [sym("m1"), sym("m2")]
        };
        let edges = [
            (a, b, m1, "scalar"),
            (a, b, z(), "vector"),
            (b, c, m2, "scalar"),
            (b, b, z(), if altered_tag { "scalar" } else { "vector" }),
        ];
        let order = if relabel { [3, 2, 0, 1] } else { [0, 1, 2, 3] };
        for i in order {
            let (u, v, mass, flavor) = &edges[i];
            let (tail, head) = if relabel { (*v, *u) } else { (*u, *v) };
            graph
                .add_internal_edge(
                    InternalEdge::new(tail, head, mass.clone()).with_particle(*flavor),
                )
                .unwrap();
        }
        let (p1, p2) = if swapped_legs { (c, a) } else { (a, c) };
        let legs = [
            ExternalLeg::new(p1, "p1", sym("s")),
            ExternalLeg::new(p2, "p2", sym("s")),
        ];
        let ordering = if relabel { [1, 0] } else { [0, 1] };
        for i in ordering {
            graph.attach_external_leg(legs[i].clone()).unwrap();
        }
        graph
    };
    let original = graph(false, false, false, false);
    assert!(original.is_isomorphic(&graph(true, false, false, false)));
    assert!(!original.is_isomorphic(&graph(true, true, false, false)));
    assert!(!original.is_isomorphic(&graph(true, false, true, false)));
    assert!(!original.is_isomorphic(&graph(true, false, false, true)));
    assert_eq!(original.symmetry_factor(), 2);

    let mut loops = FeynmanGraph::tadpole(z());
    let v = loops.vertices().next().unwrap();
    loops
        .add_internal_edge(InternalEdge::new(v, v, z()))
        .unwrap();
    loops
        .add_internal_edge(InternalEdge::new(v, v, z()).with_particle("flavored"))
        .unwrap();
    assert_eq!(loops.symmetry_factor(), 16); // 2^3 loop flips, 2! identical edge permutations.
}

#[test]
fn canonical_search_resolves_regular_graphs_and_component_permutations() {
    let prism = simple_graph(
        6,
        &[
            (0, 1),
            (1, 2),
            (2, 0),
            (3, 4),
            (4, 5),
            (5, 3),
            (0, 3),
            (1, 4),
            (2, 5),
        ],
    );
    let bipartite = simple_graph(
        6,
        &[
            (0, 3),
            (0, 4),
            (0, 5),
            (1, 3),
            (1, 4),
            (1, 5),
            (2, 3),
            (2, 4),
            (2, 5),
        ],
    );
    assert!(!prism.is_isomorphic(&bipartite));
    assert_eq!(prism.symmetry_factor(), 12);
    assert_eq!(bipartite.symmetry_factor(), 72);
    let disjoint = simple_graph(4, &[(0, 1), (2, 3)]);
    assert_eq!(disjoint.symmetry_factor(), 8);
    assert!(disjoint.is_isomorphic(&simple_graph(4, &[(0, 3), (2, 1)])));
    let isolated = simple_graph(21, &[]);
    assert_eq!(
        isolated.automorphism_count(),
        (1u32..=21).map(BigUint::from).product()
    );
}

#[test]
fn crossed_and_planar_double_boxes_are_not_isomorphic() {
    let crossed = FeynmanGraph::crossed_double_box();
    let planar = FeynmanGraph::planar_double_box();
    assert_eq!(crossed.vertex_count(), planar.vertex_count());
    assert_eq!(crossed.internal_edge_count(), planar.internal_edge_count());
    assert_eq!(crossed.external_leg_count(), planar.external_leg_count());
    assert!(!crossed.is_isomorphic(&planar));
    assert!(!planar.is_isomorphic(&crossed));
    assert_eq!(
        crossed
            .symanzik(four_point_square)
            .unwrap()
            .u()
            .term_count(),
        16
    );
    assert_tree_count(crossed.symanzik(four_point_square).unwrap().u(), 16);
    assert_eq!(
        planar.symanzik(four_point_square).unwrap().u().term_count(),
        15
    );
    assert_tree_count(planar.symanzik(four_point_square).unwrap().u(), 15);
}

#[test]
fn constructor_relabelings_preserve_isomorphism_and_symanzik() {
    let mass = sym("m2");
    let off_shell = sym("off_shell");
    let [m1, m2, m3] = ["m1", "m2", "m3"].map(sym);
    let s = sym("s");

    let crossed_edges = [
        (0, 2, z()),
        (0, 3, z()),
        (0, 4, z()),
        (4, 5, z()),
        (5, 1, z()),
        (2, 1, z()),
        (3, 1, z()),
    ];
    let crossed_legs = [
        (2, "p1", z()),
        (3, "p2", z()),
        (5, "p3", z()),
        (4, "p4", z()),
    ];
    assert_relabel_invariance(
        FeynmanGraph::crossed_double_box(),
        build_topology(6, &crossed_edges, &crossed_legs, &[2, 5, 0, 3, 1, 4]),
        four_point_square,
    );

    let ladder_edges = [
        (0, 1, z()),
        (0, 2, z()),
        (2, 1, z()),
        (0, 3, z()),
        (3, 4, z()),
        (4, 1, z()),
    ];
    let ladder_legs = [(2, "p1", off_shell.clone()), (3, "p2", z()), (4, "p3", z())];
    assert_relabel_invariance(
        FeynmanGraph::massless_planar_triangle(off_shell),
        build_topology(5, &ladder_edges, &ladder_legs, &[4, 0, 3, 1, 2]),
        no_multi_leg,
    );

    let box_edges = [
        (0, 1, mass.clone()),
        (1, 2, mass.clone()),
        (2, 3, mass.clone()),
        (3, 0, mass.clone()),
    ];
    let box_legs = [
        (1, "p1", z()),
        (2, "p2", z()),
        (0, "p3", z()),
        (3, "p4", z()),
    ];
    assert_relabel_invariance(
        FeynmanGraph::massive_box(mass),
        build_topology(4, &box_edges, &box_legs, &[2, 0, 3, 1]),
        four_point_square,
    );

    let sunrise_edges = [(1, 0, m1.clone()), (1, 0, m2.clone()), (0, 1, m3.clone())];
    let sunrise_legs = [(0, "p1", s.clone()), (1, "p2", s.clone())];
    assert_relabel_invariance(
        FeynmanGraph::sunrise([m1, m2, m3], s),
        build_topology(2, &sunrise_edges, &sunrise_legs, &[1, 0]),
        no_multi_leg,
    );
}
