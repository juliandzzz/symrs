use symrs_hep::{Expr, FeynmanGraph, GraphError};

const MERCEDES: &str = r#"
digraph Mercedes {
    // Three loop-basis chords; edge IDs fix the denominator order.
    B -> A [id=0, particle="phi", lmb_id=0];
    A -> C [id=1, particle="phi", lmb_id=1];
    C -> B [id=2, particle="phi", lmb_id=2];
    D -> B [id=3, particle="phi"];
    A -> D [id=4, particle="phi"];
    C -> D [id=5, particle="phi"];
}
"#;

fn parse(dot: &str) -> FeynmanGraph {
    FeynmanGraph::from_dot(dot).unwrap_or_else(|error| panic!("DOT import failed: {error:?}"))
}

fn dot_error(dot: &str) -> GraphError {
    FeynmanGraph::from_dot(dot).expect_err("expected the DOT import to fail")
}

#[test]
fn parses_three_loop_mercedes_in_edge_id_order() {
    let graph = parse(MERCEDES);
    assert_eq!(
        (
            graph.vertex_count(),
            graph.internal_edge_count(),
            graph.external_leg_count(),
            graph.loop_number()
        ),
        (4, 6, 0, 3)
    );
    assert!(graph.is_connected());
    assert!(graph.is_one_particle_irreducible());
    assert!(!graph.has_tadpole());
    assert_eq!(graph.symmetry_factor(), 24);

    // Vertices are numbered in first-mention order: B=0, A=1, C=2, D=3.
    let edges: Vec<_> = graph
        .internal_edges()
        .map(|(id, edge)| {
            (
                id.index(),
                (edge.endpoints().0.index(), edge.endpoints().1.index()),
                edge.particle().map(str::to_owned),
                edge.loop_momentum_id(),
                edge.is_directed(),
            )
        })
        .collect();
    assert_eq!(
        edges,
        [
            (0, (0, 1), Some("phi".to_owned()), Some(0), false),
            (1, (1, 2), Some("phi".to_owned()), Some(1), false),
            (2, (2, 0), Some("phi".to_owned()), Some(2), false),
            (3, (3, 0), Some("phi".to_owned()), None, false),
            (4, (1, 3), Some("phi".to_owned()), None, false),
            (5, (2, 3), Some("phi".to_owned()), None, false),
        ]
    );

    let routing = graph
        .route_momenta()
        .expect("a connected vacuum graph routes");
    assert_eq!(routing.loop_count(), 3);
    assert_eq!(routing.external_momenta().count(), 0);
    assert!(graph.conserves_momentum(&routing));
}

#[test]
fn mercedes_canonical_key_ignores_labels_and_routing_hints() {
    let shuffled = parse(
        r#"
        strict digraph Other {
            node [shape=circle];
            C -> D [id=5, particle="phi"];
            A -> D [id=4, particle="phi"];
            D -> B [id=3, particle="phi"];
            C -> B [id=2, particle="phi", lmb_id=1];
            A -> C [id=1, particle="phi", lmb_id=0];
            B -> A [id=0, particle="phi", lmb_id=2];
        }
        "#,
    );
    let original = parse(MERCEDES);
    assert!(original.is_isomorphic(&shuffled));
    assert_eq!(original.canonical_key(), shuffled.canonical_key());
    assert_eq!(original.symmetry_factor(), shuffled.symmetry_factor());
}

#[test]
fn vertex_rule_colors_are_part_of_the_canonical_key() {
    let plain = parse(MERCEDES);
    let colored = parse(
        r#"
        digraph Mercedes {
            A [int_id=2];
            B -> A [id=0, particle="phi", lmb_id=0];
            A -> C [id=1, particle="phi", lmb_id=1];
            C -> B [id=2, particle="phi", lmb_id=2];
            D -> B [id=3, particle="phi"];
            A -> D [id=4, particle="phi"];
            C -> D [id=5, particle="phi"];
        }
        "#,
    );
    assert!(!plain.is_isomorphic(&colored));
    assert_ne!(plain.canonical_key(), colored.canonical_key());
}

#[test]
fn parses_external_legs_from_and_to_invisible_vertices() {
    let graph = parse(
        r#"
        digraph Bubble {
            ext1 [style=invis];
            ext2 [style=invis, momentum="p2"];
            ext1 -> v1 [id=7, particle="phi"];
            v1 -> v2 [id=1, particle="phi", mass=4];
            v2 -> ext2 [id=9, particle="phi"];
        }
        "#,
    );
    assert_eq!(
        (
            graph.vertex_count(),
            graph.internal_edge_count(),
            graph.external_leg_count(),
            graph.loop_number()
        ),
        (2, 1, 2, 0)
    );
    let legs: Vec<_> = graph
        .external_legs()
        .map(|leg| {
            (
                leg.momentum_name().to_owned(),
                leg.particle().map(str::to_owned),
                leg.is_outgoing(),
            )
        })
        .collect();
    assert_eq!(
        legs,
        [
            ("ext1".to_owned(), Some("phi".to_owned()), false),
            ("p2".to_owned(), Some("phi".to_owned()), true),
        ]
    );
    let (_, edge) = graph.internal_edges().next().expect("one internal edge");
    assert_eq!(edge.mass_squared(), &Expr::integer(4));
    assert_eq!(edge.endpoints().0.index(), 0);
    let routing = graph.route_momenta().expect("a connected graph routes");
    assert_eq!(routing.loop_count(), 0);
    assert!(graph.conserves_momentum(&routing));
}

#[test]
fn merges_defaults_and_parses_chains_ports_and_comments() {
    let graph = parse(
        r#"
        digraph "quoted graph" {
            graph [overall_factor="1"];
            node [shape=circle];
            edge [particle="phi"];
            "v 1":0 -> v2:1 -> v3:2;
            /* block comment */
            v3:0 -> "v 1":2 [mass="1/2", dir=forward]; # sharp comment
        }
        "#,
    );
    assert_eq!((graph.vertex_count(), graph.internal_edge_count()), (3, 3));
    let edges: Vec<_> = graph.internal_edges().map(|(_, edge)| edge).collect();
    assert_eq!(edges[0].particle(), Some("phi"));
    assert_eq!(edges[1].particle(), Some("phi"));
    assert_eq!(edges[2].mass_squared(), &Expr::rational(1, 2).unwrap());
    assert!(edges[2].is_directed());
    assert_eq!(graph.loop_number(), 1);
}

#[test]
fn directed_and_reversed_edges_reach_the_same_endpoint_order() {
    let forward = parse(
        r#"
        digraph {
            a -> b [id=0, dir=forward];
            b -> c [id=1, dir=back];
            c -> a [id=2];
        }
        "#,
    );
    let rewritten = parse(
        r#"
        digraph {
            a -> b [id=0, dir=forward];
            c -> b [id=1, dir=forward];
            c -> a [id=2];
        }
        "#,
    );
    let directed: Vec<_> = forward
        .internal_edges()
        .map(|(_, edge)| {
            (
                (edge.endpoints().0.index(), edge.endpoints().1.index()),
                edge.is_directed(),
            )
        })
        .collect();
    assert_eq!(directed[0], ((0, 1), true));
    assert_eq!(directed[1], ((2, 1), true));
    assert_eq!(directed[2], ((2, 0), false));
    assert!(forward.is_isomorphic(&rewritten));
}

#[test]
fn rejects_syntactically_malformed_dot() {
    for bad in [
        "graph { a -> b; }",
        r#"digraph { "unterminated; }"#,
        "digraph { a -> b; } trailing",
        "digraph { subgraph cluster { a -> b; } }",
        "digraph { a => b; }",
    ] {
        assert!(
            matches!(dot_error(bad), GraphError::DotSyntax { line, column, .. } if line >= 1 && column >= 1),
            "expected a DOT syntax error for {bad:?}"
        );
    }
}

#[test]
fn accepts_disconnected_diagrams_and_per_component_bases() {
    let plain =
        parse(r#"digraph { a -> b [id=0, particle="phi"]; c -> d [id=1, particle="phi"]; }"#);
    assert_eq!(
        (
            plain.vertex_count(),
            plain.internal_edge_count(),
            plain.connected_components().len(),
            plain.loop_number(),
        ),
        (4, 2, 2, 0)
    );
    assert!(!plain.is_connected());
    assert!(matches!(
        plain.route_momenta(),
        Err(GraphError::DisconnectedRouting)
    ));

    let loops = parse(
        r#"
        digraph {
            a -> b [id=0, lmb_id=0];
            b -> c [id=1];
            c -> a [id=2];
            d -> e [id=3, lmb_id=1];
            e -> f [id=4];
            f -> d [id=5];
        }
        "#,
    );
    assert_eq!(
        (
            loops.vertex_count(),
            loops.internal_edge_count(),
            loops.connected_components().len(),
            loops.loop_number(),
        ),
        (6, 6, 2, 2)
    );
}

#[test]
fn rejects_structurally_invalid_graphs() {
    let cases = [
        "digraph Empty {}",
        "digraph { e1 [style=invis]; e2 [style=invis]; a -> b; e1 -> e2; }",
        "digraph { e [style=invis]; a -> b; }",
        "digraph { e [style=invis]; a -> e; b -> e; a -> b; }",
        "digraph { a -> b [id=0]; b -> c [id=0]; }",
        "digraph { a -> b [id=0]; b -> c; }",
        "digraph { a -> b [id=-1]; }",
        "digraph { a -> b [dir=both]; }",
        r#"digraph { a -> b [mass="m + 1"]; }"#,
    ];
    for bad in cases {
        assert!(
            matches!(dot_error(bad), GraphError::DotGraph { .. }),
            "expected a DOT graph error for {bad:?}"
        );
    }
}

#[test]
fn validates_a_supplied_loop_momentum_basis() {
    let incomplete = r#"
        digraph Mercedes {
            B -> A [id=0, particle="phi", lmb_id=0];
            A -> C [id=1, particle="phi", lmb_id=1];
            C -> B [id=2, particle="phi"];
            D -> B [id=3, particle="phi"];
            A -> D [id=4, particle="phi"];
            C -> D [id=5, particle="phi"];
        }
        "#;
    assert!(matches!(dot_error(incomplete), GraphError::DotGraph { .. }));

    let duplicate = MERCEDES.replace("lmb_id=1", "lmb_id=0");
    assert!(matches!(dot_error(&duplicate), GraphError::DotGraph { .. }));
    let out_of_range = MERCEDES.replace("lmb_id=2", "lmb_id=9");
    assert!(matches!(
        dot_error(&out_of_range),
        GraphError::DotGraph { .. }
    ));

    let tree_labelled = r#"
        digraph Mercedes {
            B -> A [id=0, particle="phi"];
            A -> C [id=1, particle="phi"];
            C -> B [id=2, particle="phi"];
            D -> B [id=3, particle="phi", lmb_id=0];
            A -> D [id=4, particle="phi", lmb_id=1];
            C -> D [id=5, particle="phi", lmb_id=2];
        }
        "#;
    assert!(matches!(
        dot_error(tree_labelled),
        GraphError::DotGraph { .. }
    ));
}

#[test]
fn mass_labels_accept_integers_rationals_symbols_and_powers() {
    let graph = parse(
        r#"
        digraph {
            a -> b [id=0, mass=3];
            b -> c [id=1, mass="m2"];
            c -> a [id=2, mass_squared="-1/2"];
        }
        "#,
    );
    let masses: Vec<_> = graph
        .internal_edges()
        .map(|(_, edge)| edge.mass_squared().clone())
        .collect();
    assert_eq!(masses[0], Expr::integer(3));
    assert_eq!(masses[1], Expr::symbol("m2"));
    assert_eq!(masses[2], Expr::rational(-1, 2).unwrap());

    let power = parse(r#"digraph { a -> b [mass="m^2"]; }"#);
    let mass = power
        .internal_edges()
        .next()
        .expect("one edge")
        .1
        .mass_squared();
    assert_eq!(mass, &Expr::pow(Expr::symbol("m"), 2).unwrap());
}
