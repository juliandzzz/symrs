use std::collections::{BTreeMap, BTreeSet};

use symrs_hep::graph::{ExternalLeg, FeynmanGraph, InternalEdge};

use num_rational::BigRational;
use symrs_hep::{DiagramGenOptions, Expr, Model, ModelError, Process};

fn one_particle_irreducible() -> DiagramGenOptions {
    DiagramGenOptions {
        one_particle_irreducible: true,
        ..Default::default()
    }
}

fn tree_count(model: Model, incoming: [&str; 2], outgoing: [&str; 2]) -> usize {
    let diagrams =
        Process::new(model, incoming, outgoing).generate_diagrams(0, &Default::default());
    assert!(diagrams.iter().all(|d| d.graph().loop_number() == 0
        && *d.symmetry_factor() == BigRational::from_integer(1.into())));
    for diagram in &diagrams {
        for (i, (leg, particle)) in diagram
            .graph()
            .external_legs()
            .zip(incoming.into_iter().chain(outgoing))
            .enumerate()
        {
            assert_eq!(leg.momentum_name(), format!("p{i}"));
            assert_eq!(leg.particle(), Some(particle));
            assert_eq!(leg.is_outgoing(), i >= incoming.len());
        }
    }
    diagrams.len()
}

#[test]
fn textbook_tree_channel_counts() {
    assert_eq!(tree_count(Model::qed(), ["e-", "e+"], ["a", "a"]), 2);
    assert_eq!(tree_count(Model::qed(), ["e-", "a"], ["e-", "a"]), 2);
    assert_eq!(tree_count(Model::qed(), ["e-", "e+"], ["mu-", "mu+"]), 1);
    assert_eq!(tree_count(Model::qcd(), ["g", "g"], ["g", "g"]), 4);
    assert_eq!(tree_count(Model::qcd(), ["q", "q~"], ["g", "g"]), 3);
    assert_eq!(
        tree_count(Model::standard_model(), ["u", "u~"], ["a", "a"]),
        2
    );
    assert_eq!(tree_count(Model::qed(), ["e-", "e-"], ["mu-", "mu-"]), 0);
}

#[test]
fn scalar_two_loop_topologies_and_identical_line_factors() {
    let cubic = Process::new(Model::phi3(), ["phi"], ["phi"]);
    let all = cubic.generate_diagrams(2, &Default::default());
    assert_eq!(all.len(), 10);
    assert_eq!(all.iter().filter(|d| d.graph().has_tadpole()).count(), 6);
    let no_tadpoles = DiagramGenOptions {
        allow_self_loops: false,
        ..Default::default()
    };
    assert_eq!(cubic.generate_diagrams(2, &no_tadpoles).len(), 4);
    let selected = DiagramGenOptions {
        one_particle_irreducible: true,
        ..no_tadpoles
    };
    let diagrams = cubic.generate_diagrams(2, &selected);
    assert_eq!(diagrams.len(), 2);
    let mut bundles = BTreeSet::new();
    for diagram in diagrams {
        let graph = diagram.graph();
        assert_eq!((graph.vertex_count(), graph.internal_edge_count()), (4, 5));
        let mut multiplicities = BTreeMap::<_, usize>::new();
        for (_, edge) in graph.internal_edges() {
            let (a, b) = edge.endpoints();
            *multiplicities.entry((a.min(b), a.max(b))).or_default() += 1;
        }
        // The kite is simple, the bubble correction has one parallel pair.
        bundles.insert(*multiplicities.values().max().unwrap());
        assert_eq!(
            diagram.symmetry_factor(),
            &BigRational::new(1.into(), 2.into())
        );
    }
    assert_eq!(bundles, BTreeSet::from([1, 2]));

    let mixed = Process::new(Model::phi_3_4(), ["phi"], ["phi"]);
    let sunrise = mixed.generate_diagrams(
        2,
        &DiagramGenOptions {
            max_vertices: Some(2),
            ..selected
        },
    );
    assert_eq!(sunrise.len(), 1);
    let graph = sunrise[0].graph();
    assert_eq!((graph.vertex_count(), graph.internal_edge_count()), (2, 3));
    assert_eq!(
        sunrise[0].symmetry_factor(),
        &BigRational::new(1.into(), 6.into())
    );
}

#[test]
fn self_energies_include_fermion_and_ghost_loop_signs() {
    let options = one_particle_irreducible();
    let photon = Process::new(Model::qed(), ["a"], ["a"]);
    let one_loop = photon.generate_diagrams(1, &options);
    assert_eq!(one_loop.len(), 2);
    assert!(
        one_loop
            .iter()
            .all(|d| *d.symmetry_factor() == BigRational::from_integer((-1).into()))
    );
    let two_loop = photon.generate_diagrams(2, &options);
    assert_eq!(two_loop.len(), 6);
    assert!(
        two_loop
            .iter()
            .all(|d| *d.symmetry_factor() == BigRational::from_integer((-1).into()))
    );
    let electron = Process::new(Model::qed(), ["e-"], ["e-"]);
    assert_eq!(electron.generate_diagrams(1, &options).len(), 1);
    assert_eq!(electron.generate_diagrams(2, &options).len(), 4);

    let gluon = Process::new(Model::qcd(), ["g"], ["g"]);
    let one_loop = gluon.generate_diagrams(1, &options);
    assert_eq!(one_loop.len(), 4);
    let gluonic = one_loop.iter().filter(|d| {
        d.graph()
            .internal_edges()
            .all(|(_, e)| e.particle() == Some("g"))
    });
    assert!(
        gluonic
            .clone()
            .all(|d| *d.symmetry_factor() == BigRational::new(1.into(), 2.into()))
    );
    assert_eq!(gluonic.count(), 2);
    assert!(
        one_loop
            .iter()
            .filter(|d| d
                .graph()
                .internal_edges()
                .any(|(_, e)| e.particle() != Some("g")))
            .all(|d| *d.symmetry_factor() == BigRational::from_integer((-1).into()))
    );
    let two_loop = gluon.generate_diagrams(2, &options);
    assert!(two_loop.iter().all(|d| d.graph().loop_number() == 2));
    // Nine purely gluonic graphs and seven each with a closed quark/ghost line.
    assert_eq!(two_loop.len(), 23);
    assert_eq!(
        two_loop.iter().filter(|d| !d.graph().has_tadpole()).count(),
        21
    );
    let mut sectors = BTreeMap::<_, usize>::new();
    for diagram in two_loop {
        let matter: BTreeSet<_> = diagram
            .graph()
            .internal_edges()
            .filter_map(|(_, edge)| edge.particle().filter(|&p| p != "g"))
            .collect();
        assert!(matter.len() <= 1);
        let sector = matter.first().copied().unwrap_or("g");
        let zero = BigRational::from_integer(0.into());
        assert_eq!(diagram.symmetry_factor() < &zero, sector != "g");
        *sectors.entry(sector.to_owned()).or_default() += 1;
    }
    assert_eq!(
        sectors,
        BTreeMap::from([
            ("g".to_owned(), 9),
            ("ghG".to_owned(), 7),
            ("q".to_owned(), 7)
        ])
    );
    let quark = Process::new(Model::qcd(), ["q"], ["q"]);
    assert_eq!(quark.generate_diagrams(1, &options).len(), 1);
    assert_eq!(quark.generate_diagrams(2, &options).len(), 7);
}

#[test]
fn crossed_external_states_and_topology_filters() {
    let process = Process::new(Model::qcd(), ["q", "q~"], ["g", "g"]);
    let no_quark_lines = DiagramGenOptions {
        particle_veto: BTreeSet::from(["q~".to_owned()]),
        ..Default::default()
    };
    let only_s_channel = process.generate_diagrams(0, &no_quark_lines);
    assert_eq!(only_s_channel.len(), 1);
    assert_eq!(
        only_s_channel[0]
            .graph()
            .internal_edges()
            .next()
            .unwrap()
            .1
            .particle(),
        Some("g")
    );
    let quark_rule = process
        .model()
        .vertices()
        .iter()
        .position(|v| v.coupling == Expr::symbol("g_s") && v.particles.iter().any(|p| p == "q"))
        .unwrap();
    let only_quark_vertices = DiagramGenOptions {
        vertex_allow: Some(BTreeSet::from([quark_rule])),
        ..Default::default()
    };
    assert_eq!(process.generate_diagrams(0, &only_quark_vertices).len(), 2);
    assert!(
        process
            .generate_diagrams(
                0,
                &DiagramGenOptions {
                    max_bridges: Some(0),
                    ..Default::default()
                }
            )
            .is_empty()
    );
}

#[test]
fn canonicalization_fixes_vertex_rules_and_particle_flow() {
    let cubic = Model::phi3();
    let first = cubic.vertices()[0].clone();
    let mut second = first.clone();
    second.coupling = Expr::symbol("g_other");
    let two_rules =
        Model::new("two rules", cubic.particles().to_vec(), vec![first, second]).unwrap();
    let distinct =
        Process::new(two_rules, ["phi"], ["phi", "phi"]).generate_diagrams(0, &Default::default());
    assert_eq!(distinct.len(), 2);
    assert_ne!(
        distinct[0].graph().canonical_key(),
        distinct[1].graph().canonical_key()
    );

    fn flow_graph(reverse: bool, directed: bool) -> FeynmanGraph {
        let mut graph = FeynmanGraph::new();
        let [a, b] = [graph.add_vertex(), graph.add_vertex()];
        for (v, p) in [(a, "p0"), (b, "p1")] {
            graph
                .attach_external_leg(ExternalLeg::new(v, p, Expr::integer(0)))
                .unwrap();
        }
        let (from, to) = if reverse { (b, a) } else { (a, b) };
        let edge = InternalEdge::new(from, to, Expr::integer(0)).with_particle("q");
        graph
            .add_internal_edge(if directed { edge.directed() } else { edge })
            .unwrap();
        let loop_edge = InternalEdge::new(a, a, Expr::integer(0)).with_particle("q");
        graph
            .add_internal_edge(if directed {
                loop_edge.directed()
            } else {
                loop_edge
            })
            .unwrap();
        graph
    }
    let directed = flow_graph(false, true);
    assert_ne!(
        directed.canonical_key(),
        flow_graph(true, true).canonical_key()
    );
    assert_eq!(directed.symmetry_factor(), 1);
    let undirected = flow_graph(false, false);
    assert_eq!(
        undirected.canonical_key(),
        flow_graph(true, false).canonical_key()
    );
    assert_eq!(undirected.symmetry_factor(), 2);
}

#[test]
fn invalid_fermion_flow_is_rejected_at_model_boundary() {
    let qed = Model::qed();
    let mut invalid = qed.vertices()[0].clone();
    invalid.particles = vec!["e-".into(), "e-".into(), "a".into()];
    let model = Model::new("invalid", qed.particles().to_vec(), vec![invalid]);
    assert!(matches!(model, Err(ModelError::FermionFlow(0))));
}
