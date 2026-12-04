use super::*;
use crate::qinfo::circuit::{Circuit, Gate};
use symrs_core::DomainCondition;

#[test]
fn circuit_and_rewrite_scalars_survive_exact_roundtrips() {
    let mut circuit = Circuit::new(2).unwrap();
    for gate in [
        Gate::H(0),
        Gate::Cnot(0, 1),
        Gate::Cz(1, 0),
        Gate::Rz(0, Phase::pi(2, 7).to_expr()),
    ] {
        circuit.push(gate).unwrap();
    }
    circuit.add_global_phase(Phase::pi(1, 4).to_expr()).unwrap();
    let lowered = circuit.to_zx().unwrap();
    let before = lowered.to_pyzx_json();
    assert!(before.contains(r#""power2":2"#));
    assert_eq!(
        ZxDiagram::from_pyzx_json(&before)
            .unwrap()
            .to_matrix()
            .unwrap(),
        circuit.unitary().unwrap()
    );

    let mut cancel = Circuit::new(2).unwrap();
    for _ in 0..2 {
        cancel.push(Gate::Cnot(1, 0)).unwrap();
    }
    let mut rewritten = cancel.to_zx().unwrap();
    assert!(rewritten.to_pyzx_json().contains(r#""power2":2"#));
    assert!(rewritten.simplify().unwrap() > 0);
    let after = rewritten.to_pyzx_json();
    assert!(after.contains(r#""power2":0"#));
    assert_eq!(
        ZxDiagram::from_pyzx_json(&after)
            .unwrap()
            .to_matrix()
            .unwrap(),
        cancel.unitary().unwrap()
    );
}

#[test]
fn quantomatic_fixture_uses_port_annotations_not_names_or_positions() {
    let fixture = r#"{
        "wire_vertices": {
            "a": {"annotation":{"boundary":true,"coord":[0,-30],"input":11}},
            "z": {"annotation":{"boundary":true,"coord":[0,-90],"input":5}},
            "a_out": {"annotation":{"boundary":true,"coord":[3,2],"output":1}},
            "z_out": {"annotation":{"boundary":true,"coord":[3,3],"output":0}}
        },
        "node_vertices": {
            "spider \ud83d\udd78": {"annotation":{"coord":[1,1e1]},"data":{"type":"Z","value":"\u03c0/7"}},
            "H": {"annotation":{"coord":[2,0]},"data":{"type":"hadamard","is_edge":"true"}}
        },
        "undir_edges": {
            "e1": {"src":"a","tgt":"spider 🕸"},
            "e2": {"src":"H","tgt":"spider 🕸"},
            "e3": {"src":"H","tgt":"z_out"},
            "e4": {"src":"z","tgt":"a_out"}
        },
        "scalar": "{\"power2\":0,\"phase\":\"1/4\"}"
    }"#;
    let mut expected = Circuit::new(2).unwrap();
    for gate in [
        Gate::Phase(1, Phase::pi(1, 7).to_expr()),
        Gate::H(1),
        Gate::Cnot(0, 1),
        Gate::Cnot(1, 0),
        Gate::Cnot(0, 1),
    ] {
        expected.push(gate).unwrap();
    }
    expected
        .add_global_phase(Phase::pi(1, 4).to_expr())
        .unwrap();
    let imported = ZxDiagram::from_pyzx_json(fixture).unwrap();
    assert_eq!(imported.to_matrix().unwrap(), expected.unitary().unwrap());
}

#[test]
fn v2_multigraph_preserves_parallel_edges_and_hadamard_loops() {
    let fixture = r#"{
        "version":2,"backend":"multigraph","auto_simplify":false,
        "inputs":[91],"outputs":[7],
        "vertices":[{"id":7,"t":0,"pos":[4,0]}, {"id":91,"t":0,"pos":[0,0]},
            {"id":56,"t":1,"pos":[1,0]}, {"id":13,"t":1,"pos":[2,0]}],
        "edges":[[91,56,1],[56,13,1],[56,13,1],[56,56,2],[13,7,1]],
        "scalar":{"power2":1,"phase":"0"}
    }"#;
    let parsed = ZxDiagram::from_pyzx_json(fixture).unwrap();
    let mut expected = Circuit::new(1).unwrap();
    expected.push(Gate::Z(0)).unwrap();
    assert_eq!(parsed.to_matrix().unwrap(), expected.unitary().unwrap());
    let serialized = parsed.to_pyzx_json();
    assert_eq!(serialized.matches(r#""is_edge":"true""#).count(), 3);
    let roundtrip = ZxDiagram::from_pyzx_json(&serialized).unwrap();
    assert_eq!(roundtrip.edges.len(), 5);
    assert_eq!(roundtrip.to_matrix().unwrap(), expected.unitary().unwrap());
    assert!(ZxDiagram::from_pyzx_json(&fixture.replace("false", "true")).is_err());
}

#[test]
fn legacy_caps_and_cups_roundtrip() {
    for input in [true, false] {
        for kind in [EdgeKind::Plain, EdgeKind::Hadamard] {
            let mut diagram =
                ZxDiagram::new(if input { 2 } else { 0 }, if input { 0 } else { 2 }).unwrap();
            let endpoints = if input {
                [diagram.input(0).unwrap(), diagram.input(1).unwrap()]
            } else {
                [diagram.output(0).unwrap(), diagram.output(1).unwrap()]
            };
            diagram.connect(endpoints[0], endpoints[1], kind).unwrap();
            let raw = diagram.to_pyzx_json();
            assert_eq!(
                raw.matches(r#""is_edge":"true""#).count(),
                2 * usize::from(input) + usize::from(kind == EdgeKind::Hadamard)
            );
            assert_eq!(
                raw.matches(r#""coord":[-2,"#).count(),
                2 * usize::from(input)
            );
            let parsed = ZxDiagram::from_pyzx_json(&raw).unwrap();
            assert_eq!(parsed.to_matrix().unwrap(), diagram.to_matrix().unwrap());
        }
    }
}

#[test]
fn scalar_phase_nodes_and_zero_have_exact_tensor_semantics() {
    let source =
        r#"{"wire_vertices":{},"scalar":{"power2":-1,"phase":"-1/4","phasenodes":["1/2"]}}"#;
    let diagram = ZxDiagram::from_pyzx_json(source).unwrap();
    assert_eq!(
        diagram.to_matrix().unwrap(),
        ZxDiagram::new(0, 0).unwrap().to_matrix().unwrap()
    );
    let source = source.replace(r#""phasenodes""#, r#""is_zero":true,"phasenodes""#);
    let zero = ZxDiagram::from_pyzx_json(&source).unwrap();
    assert_eq!(
        zero.to_matrix().unwrap(),
        symrs::SymbolicExprMatrix::from_triplets(1, 1, []).unwrap()
    );
}

#[test]
fn refuses_unsupported_and_malformed_input_instead_of_dropping_data() {
    let minimal = r#"{"node_vertices":{"v":{"annotation":{"coord":[0,0]},"data":{"type":"Z","value":"2/3"}}}}"#;
    assert!(ZxDiagram::from_pyzx_json(minimal).is_ok());
    for phase in ["1/0", "x", "0.5", "1\\pi2"] {
        assert!(
            ZxDiagram::from_pyzx_json(&minimal.replace("2/3", phase)).is_err(),
            "{phase}"
        );
    }
    assert!(
        ZxDiagram::from_pyzx_json(&minimal.replace(r#""type":"Z""#, r#""type":"Z","ground":true"#))
            .is_err()
    );
    assert!(
        ZxDiagram::from_pyzx_json(&minimal.replace(r#""type":"Z""#, r#""type":"Z_box""#)).is_err()
    );
    for value in [
        r#""floatfactor":"0.5""#,
        r#""sum_of_phases":{"1/3":2}"#,
        r#""is_unknown":[true]"#,
    ] {
        let malformed =
            format!(r#"{{"node_vertices":{{}},"scalar":{{"power2":0,"phase":"0",{value}}}}}"#);
        assert!(matches!(
            ZxDiagram::from_pyzx_json(&malformed),
            Err(PyzxError::Unsupported(_))
        ));
    }
    for json in [
        r#"{"wire_vertices":{},}"#,
        r#"{"wire_vertices":{},"wire_vertices":{}}"#,
        r#"{"wire_vertices":{}}x"#,
        r#"{"wire_vertices":{},"annotation":{"num":01}}"#,
        r#"{"wire_vertices":{},"annotation":{"bad":"\ud800"}}"#,
    ] {
        assert!(
            matches!(ZxDiagram::from_pyzx_json(json), Err(PyzxError::Json { .. })),
            "{json}"
        );
    }
    assert!(matches!(
        ZxDiagram::from_pyzx_json(&"[".repeat(65)),
        Err(PyzxError::Json {
            reason: "nesting limit exceeded",
            ..
        })
    ));
}

#[test]
fn rejects_non_pyzx_export_conditions() {
    let mut symbolic = ZxDiagram::new(0, 0).unwrap();
    symbolic
        .add_spider(SpiderColor::Z, Expr::symbol("angle"))
        .unwrap();
    assert!(matches!(
        symbolic.try_to_pyzx_json(),
        Err(PyzxError::Unsupported(_))
    ));
    let mut conditional = ZxDiagram::new(0, 0).unwrap();
    let angle = Phase::pi(1, 3)
        .to_expr()
        .with_conditions([DomainCondition::NonZero(Expr::symbol("x"))]);
    conditional.add_spider(SpiderColor::X, angle).unwrap();
    assert!(matches!(
        conditional.try_to_pyzx_json(),
        Err(PyzxError::Unsupported("diagram domain conditions"))
    ));
    let dangling = ZxDiagram::new(1, 0).unwrap();
    assert!(matches!(
        dangling.try_to_pyzx_json(),
        Err(PyzxError::Diagram(ZxError::BoundaryDegree(_)))
    ));
}
