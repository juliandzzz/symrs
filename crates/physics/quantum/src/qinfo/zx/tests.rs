use super::*;
use crate::qinfo::circuit::{Circuit, Gate};
use symrs::SymbolicExprMatrix;

fn build(qubits: usize, gates: impl IntoIterator<Item = Gate>) -> Circuit {
    let mut circuit = Circuit::new(qubits).unwrap();
    for gate in gates {
        circuit.push(gate).unwrap();
    }
    circuit
}

fn link(diagram: &mut ZxDiagram, a: VertexId, b: VertexId, kind: EdgeKind) {
    diagram.connect(a, b, kind).unwrap();
}

fn z(diagram: &mut ZxDiagram, n: i32, d: i32) -> VertexId {
    diagram
        .add_pi_spider(SpiderColor::Z, BigRational::new(n.into(), d.into()))
        .unwrap()
}

fn x(diagram: &mut ZxDiagram, n: i32, d: i32) -> VertexId {
    diagram
        .add_pi_spider(SpiderColor::X, BigRational::new(n.into(), d.into()))
        .unwrap()
}

fn preserved(diagram: &mut ZxDiagram, rule: ZxRule) {
    let before = diagram.to_matrix().unwrap();
    assert!(
        diagram.apply_rule(rule).unwrap(),
        "rule did not match: {rule:?}"
    );
    assert_eq!(
        diagram.to_matrix().unwrap(),
        before,
        "rule changed tensor: {rule:?}"
    );
}

#[test]
fn circuit_form_round_trips_every_gate_with_exact_global_scalars() {
    let theta = Expr::add([Expr::symbol("theta"), Phase::pi(1, 3).to_expr()]);
    let cases = [
        Gate::H(0),
        Gate::X(1),
        Gate::Y(0),
        Gate::Z(1),
        Gate::Cnot(0, 1),
        Gate::Cz(1, 0),
        Gate::Rx(0, theta.clone()),
        Gate::Ry(1, theta.clone()),
        Gate::Rz(0, theta.clone()),
        Gate::Phase(1, theta.clone()),
        Gate::CRz(1, 0, theta),
    ];
    for gate in cases {
        let mut circuit = build(2, [Gate::H(0), gate.clone(), Gate::H(1)]);
        circuit.add_global_phase(Phase::pi(1, 4).to_expr()).unwrap();
        let diagram = circuit.to_zx().unwrap();
        let expected = circuit.unitary().unwrap();
        assert_eq!(
            diagram.to_matrix().unwrap(),
            expected,
            "lowering mismatch for {gate:?}"
        );
        assert_eq!(
            diagram.to_circuit().unwrap().unitary().unwrap(),
            expected,
            "extraction mismatch for {gate:?}"
        );
    }
}

#[test]
fn cnot_squared_reduces_to_wires_without_losing_scalars() {
    let circuit = build(2, [Gate::Cnot(0, 1), Gate::Cnot(0, 1)]);
    let mut diagram = ZxDiagram::from_circuit(&circuit).unwrap();
    let identity = SymbolicExprMatrix::identity(4).unwrap();
    assert_eq!(diagram.to_matrix().unwrap(), identity);
    assert_eq!(diagram.simplify_zx(0), Err(ZxError::RewriteLimit(0)));
    assert_eq!(diagram.vertex_count(), 8);
    assert!(diagram.simplify().unwrap() >= 4);
    assert_eq!(diagram.vertex_count(), 4);
    assert_eq!(diagram.to_matrix().unwrap(), identity);
    assert_eq!(diagram.to_circuit().unwrap().gates().len(), 0);
}

#[test]
fn zx_conversion_and_default_simplification_fail_without_partial_results() {
    let circuit = build(1, std::iter::repeat_n(Gate::X(0), MAX_VERTICES - 1));
    assert!(matches!(circuit.to_zx(), Err(ZxError::VertexLimit)));
    let mut diagram = ZxDiagram::new(0, 0).unwrap();
    let spider = z(&mut diagram, 0, 1);
    for _ in 0..101 {
        link(&mut diagram, spider, spider, EdgeKind::Plain);
    }
    assert_eq!(diagram.simplify(), Err(ZxError::RewriteLimit(100)));
    assert_eq!(diagram.edges.len(), 101);
}

#[test]
fn euler_hadamard_and_color_change_agree_exactly() {
    let quarter_turn = Phase::pi(1, 2).to_expr();
    let euler = build(
        1,
        [
            Gate::Phase(0, quarter_turn.clone()),
            Gate::Rx(0, quarter_turn.clone()),
            Gate::Phase(0, quarter_turn),
        ],
    );
    let mut diagram = ZxDiagram::from_circuit(&euler).unwrap();
    let expected = build(1, [Gate::H(0)]).unitary().unwrap();
    assert_eq!(diagram.to_matrix().unwrap(), expected);
    let red = diagram
        .active_spiders()
        .find(|(_, s)| s.color == SpiderColor::X)
        .unwrap()
        .0;
    diagram.color_change(red).unwrap();
    assert_eq!(diagram.to_matrix().unwrap(), expected);
    diagram.simplify_zx(16).unwrap();
    assert_eq!(diagram.to_matrix().unwrap(), expected);
}

#[test]
fn fuses_symbolic_phases_and_removes_hadamard_identities() {
    let mut diagram = ZxDiagram::new(1, 1).unwrap();
    let i = diagram.input(0).unwrap();
    let o = diagram.output(0).unwrap();
    let a = diagram
        .add_spider(SpiderColor::Z, Expr::symbol("alpha"))
        .unwrap();
    let b = z(&mut diagram, 5, 2);
    let middle = x(&mut diagram, 4, 1);
    link(&mut diagram, i, a, EdgeKind::Plain);
    link(&mut diagram, a, b, EdgeKind::Plain);
    link(&mut diagram, b, middle, EdgeKind::Hadamard);
    link(&mut diagram, middle, o, EdgeKind::Hadamard);
    let expected = diagram.to_matrix().unwrap();
    assert!(diagram.fuse_spiders().unwrap());
    assert!(diagram.remove_identities().unwrap());
    assert_eq!(diagram.to_matrix().unwrap(), expected);
}

#[test]
fn graph_inspection_preserves_dangling_ports_symbolic_phases_and_edge_kinds() {
    let mut diagram = ZxDiagram::new(2, 1).unwrap();
    let source = diagram.input(0).unwrap();
    let dangling = diagram.input(1).unwrap();
    let target = diagram.output(0).unwrap();
    let angle = Expr::symbol("theta");
    let green = diagram.add_spider(SpiderColor::Z, angle.clone()).unwrap();
    let red = x(&mut diagram, 0, 1);
    link(&mut diagram, source, green, EdgeKind::Plain);
    link(&mut diagram, target, red, EdgeKind::Plain);
    link(&mut diagram, green, red, EdgeKind::Plain);
    link(&mut diagram, green, red, EdgeKind::Hadamard);
    link(&mut diagram, red, red, EdgeKind::Hadamard);

    assert_eq!(
        diagram.input_vertices().collect::<Vec<_>>(),
        [source, dangling]
    );
    assert_eq!(diagram.output_vertices().collect::<Vec<_>>(), [target]);
    assert_eq!(
        diagram.spiders().collect::<Vec<_>>(),
        [
            (green, SpiderColor::Z, angle),
            (red, SpiderColor::X, Expr::integer(0))
        ],
    );
    assert_eq!(
        diagram.edges().collect::<Vec<_>>(),
        [
            ([source, green], EdgeKind::Plain),
            ([target, red], EdgeKind::Plain),
            ([green, red], EdgeKind::Plain),
            ([green, red], EdgeKind::Hadamard),
            ([red, red], EdgeKind::Hadamard),
        ],
    );
    assert_eq!(diagram.global_scalar(), (0, Expr::integer(0)));
}

#[test]
fn both_copy_rules_preserve_the_normalized_boundary_tensor() {
    for bit in [0, 1] {
        let mut diagram = ZxDiagram::new(0, 2).unwrap();
        let state = z(&mut diagram, bit, 1);
        let center = diagram
            .add_spider(SpiderColor::X, Expr::symbol("gamma"))
            .unwrap();
        let a = diagram.output(0).unwrap();
        let b = diagram.output(1).unwrap();
        link(&mut diagram, center, state, EdgeKind::Plain);
        link(&mut diagram, center, a, EdgeKind::Plain);
        link(&mut diagram, center, b, EdgeKind::Hadamard);
        preserved(&mut diagram, ZxRule::Copy);
    }
}

#[test]
fn hopf_cancels_parallel_overlap_factors() {
    let mut diagram = ZxDiagram::new(1, 1).unwrap();
    let i = diagram.input(0).unwrap();
    let o = diagram.output(0).unwrap();
    let a = z(&mut diagram, 1, 7);
    let b = x(&mut diagram, 1, 3);
    link(&mut diagram, i, a, EdgeKind::Plain);
    link(&mut diagram, b, o, EdgeKind::Plain);
    link(&mut diagram, a, b, EdgeKind::Plain);
    link(&mut diagram, a, b, EdgeKind::Plain);
    preserved(&mut diagram, ZxRule::Hopf);
}

#[test]
fn bialgebra_contracts_a_square_with_mixed_exterior_wires() {
    let mut diagram = ZxDiagram::new(2, 2).unwrap();
    let green = [z(&mut diagram, 0, 1), z(&mut diagram, 0, 1)];
    let red = [x(&mut diagram, 0, 1), x(&mut diagram, 0, 1)];
    for a in green {
        for b in red {
            link(&mut diagram, a, b, EdgeKind::Plain);
        }
    }
    for (q, kind) in [EdgeKind::Plain, EdgeKind::Hadamard]
        .into_iter()
        .enumerate()
    {
        let input = diagram.input(q).unwrap();
        let output = diagram.output(q).unwrap();
        link(&mut diagram, input, green[q], kind);
        link(&mut diagram, red[q], output, kind.toggled());
    }
    preserved(&mut diagram, ZxRule::Bialgebra);
}

#[test]
fn local_complementation_handles_both_signs_and_existing_edges() {
    for sign in [1, -1] {
        let mut diagram = ZxDiagram::new(0, 3).unwrap();
        let c = z(&mut diagram, sign, 2);
        let neighbors = [
            z(&mut diagram, 0, 1),
            z(&mut diagram, 1, 3),
            z(&mut diagram, 1, 1),
        ];
        for (index, n) in neighbors.into_iter().enumerate() {
            let port = diagram.output(index).unwrap();
            link(&mut diagram, c, n, EdgeKind::Hadamard);
            link(&mut diagram, n, port, EdgeKind::Plain);
        }
        link(&mut diagram, neighbors[0], neighbors[1], EdgeKind::Hadamard);
        preserved(&mut diagram, ZxRule::LocalComplementation);
    }
}

#[test]
fn pivot_handles_shared_neighbors_and_nontrivial_pauli_signs() {
    for (p, q) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
        let mut diagram = ZxDiagram::new(0, 3).unwrap();
        let a = z(&mut diagram, p, 1);
        let b = z(&mut diagram, q, 1);
        let neighbors = [
            z(&mut diagram, 0, 1),
            z(&mut diagram, 1, 3),
            z(&mut diagram, 1, 1),
        ];
        link(&mut diagram, a, b, EdgeKind::Hadamard);
        for (control, ports) in [
            (a, [neighbors[0], neighbors[1]]),
            (b, [neighbors[1], neighbors[2]]),
        ] {
            for port in ports {
                link(&mut diagram, control, port, EdgeKind::Hadamard);
            }
        }
        for (index, n) in neighbors.into_iter().enumerate() {
            let port = diagram.output(index).unwrap();
            link(&mut diagram, n, port, EdgeKind::Plain);
        }
        preserved(&mut diagram, ZxRule::Pivot);
    }
}

#[test]
fn incomplete_and_nonunitary_diagrams_have_typed_errors() {
    let mut diagram = ZxDiagram::new(0, 1).unwrap();
    let output = diagram.output(0).unwrap();
    assert_eq!(diagram.to_matrix(), Err(ZxError::BoundaryDegree(output)));
    let state = z(&mut diagram, 0, 1);
    link(&mut diagram, state, output, EdgeKind::Plain);
    assert!(matches!(diagram.to_circuit(), Err(ZxError::NotCircuitForm)));
    assert_eq!(diagram.to_matrix().unwrap().shape(), (2, 1));
}

#[test]
fn t_optimizer_reduces_a_clifford_t_circuit_with_global_phase() {
    let t = Phase::pi(1, 4).to_expr();
    let mut circuit = build(
        2,
        [
            Gate::H(0),
            Gate::Cnot(0, 1),
            Gate::Phase(1, t.clone()),
            Gate::Cnot(0, 1),
            Gate::Cnot(0, 1),
            Gate::Phase(1, t),
            Gate::Cnot(0, 1),
            Gate::H(0),
        ],
    );
    circuit.add_global_phase(Phase::pi(3, 4).to_expr()).unwrap();
    let mut diagram = circuit.to_zx().unwrap();
    let before = diagram.clone();
    let result = diagram.optimize_t_count(100).unwrap();
    assert_eq!((result.t_before, result.t_after), (2, 0));
    assert_eq!(diagram.t_count().unwrap(), 0);
    assert!(diagram.clifford_t_tensor_eq(&before).unwrap());
    assert_eq!(diagram.to_matrix().unwrap(), circuit.unitary().unwrap());
}

#[test]
fn t_optimizer_combines_phases_across_pauli_with_exact_global_phase() {
    for sign in [1, -1] {
        let mut circuit = Circuit::new(1).unwrap();
        circuit
            .push(Gate::Phase(0, Phase::pi(1, 4).to_expr()))
            .unwrap();
        circuit.push(Gate::X(0)).unwrap();
        circuit
            .push(Gate::Phase(0, Phase::pi(sign, 4).to_expr()))
            .unwrap();
        let original = ZxDiagram::from_circuit(&circuit).unwrap();
        let mut optimized = original.clone();
        let result = optimized.optimize_t_count(128).unwrap();
        assert_eq!((result.t_before, result.t_after), (2, 0));

        let mut expected = Circuit::new(1).unwrap();
        expected.push(Gate::X(0)).unwrap();
        if sign == -1 {
            expected
                .push(Gate::Phase(0, Phase::pi(-1, 2).to_expr()))
                .unwrap();
        }
        let without_phase = ZxDiagram::from_circuit(&expected).unwrap();
        assert!(!optimized.clifford_t_tensor_eq(&without_phase).unwrap());
        expected
            .add_global_phase(Phase::pi(1, 4).to_expr())
            .unwrap();
        assert!(
            optimized
                .clifford_t_tensor_eq(&ZxDiagram::from_circuit(&expected).unwrap())
                .unwrap()
        );
    }
}

#[test]
fn t_optimizer_preserves_the_global_phase_of_rz_followed_by_inverse_t() {
    let circuit = build(
        1,
        [
            Gate::Rz(0, Phase::pi(1, 4).to_expr()),
            Gate::Phase(0, Phase::pi(-1, 4).to_expr()),
        ],
    );
    let mut diagram = circuit.to_zx().unwrap();
    let before = diagram.clone();
    assert_eq!(diagram.t_count().unwrap(), 2);
    let result = diagram.optimize_t_count(100).unwrap();
    assert_eq!((result.t_before, result.t_after), (2, 0));
    assert!(diagram.clifford_t_tensor_eq(&before).unwrap());

    let mut expected = build(1, []);
    expected
        .add_global_phase(Phase::pi(-1, 8).to_expr())
        .unwrap();
    assert_eq!(diagram.to_matrix().unwrap(), expected.unitary().unwrap());
}

#[test]
fn t_optimizer_changes_color_to_expose_t_fusion() {
    let mut diagram = ZxDiagram::new(1, 1).unwrap();
    let a = x(&mut diagram, 1, 4);
    let b = z(&mut diagram, -1, 4);
    let input = diagram.input(0).unwrap();
    let output = diagram.output(0).unwrap();
    link(&mut diagram, input, a, EdgeKind::Plain);
    link(&mut diagram, a, b, EdgeKind::Hadamard);
    link(&mut diagram, b, output, EdgeKind::Plain);

    let result = diagram.optimize_t_count(3).unwrap();
    assert_eq!(
        (result.t_before, result.t_after, result.rewrite_steps),
        (2, 0, 3)
    );
    assert_eq!(
        diagram.to_matrix().unwrap(),
        build(1, [Gate::H(0)]).unitary().unwrap()
    );
}

#[test]
fn t_optimizer_fuses_nonadjacent_equal_support_parity_gadgets() {
    for (phase, odd_parity) in [
        (-1, Expr::integer(1)),
        (1, Expr::exact_constant(ExactConstant::ImaginaryUnit)),
    ] {
        let mut diagram = ZxDiagram::new(2, 2).unwrap();
        let support = [wire_spider(&mut diagram, 0), wire_spider(&mut diagram, 1)];
        for k in [1, phase] {
            add_t_parity_gadget(&mut diagram, k, &support);
        }
        let before = diagram.clone();
        let mut legacy = before.clone();
        assert_eq!(legacy.simplify().unwrap(), 0);
        assert_eq!(legacy.t_count().unwrap(), 2);

        let result = diagram.optimize_t_count(100).unwrap();
        assert_eq!((result.t_before, result.t_after), (2, 0));
        assert!(diagram.clifford_t_tensor_eq(&before).unwrap());
        let half = Expr::from_rational(BigRational::new(1.into(), 2.into())).unwrap();
        let odd = Expr::mul([half.clone(), odd_parity]);
        let matrix_entries = [half.clone(), odd.clone(), odd, half];
        let expected = SymbolicExprMatrix::from_triplets(
            4,
            4,
            matrix_entries
                .into_iter()
                .enumerate()
                .map(|(i, value)| (i, i, value)),
        )
        .unwrap();
        assert_eq!(diagram.to_matrix().unwrap(), expected);
    }
}

#[test]
fn t_optimizer_does_not_fuse_distinct_support_parity_gadgets() {
    let mut diagram = ZxDiagram::new(3, 3).unwrap();
    let [a, b, c] = std::array::from_fn(|i| wire_spider(&mut diagram, i));
    add_t_parity_gadget(&mut diagram, 3, &[a, b]);
    add_t_parity_gadget(&mut diagram, 5, &[b, c]);
    let before = diagram.clone();

    let result = diagram.optimize_t_count(0).unwrap();
    assert_eq!(
        (result.t_before, result.t_after, result.rewrite_steps),
        (2, 2, 0)
    );
    assert!(diagram.clifford_t_tensor_eq(&before).unwrap());
}

#[test]
fn t_optimizer_certifies_graph_state_complementation_and_pivot() {
    for p in [1, -1] {
        let mut diagram = ZxDiagram::new(0, 3).unwrap();
        diagram.scalar.multiply(0, &Phase::pi(1, 8)).unwrap();
        let center = z(&mut diagram, p, 2);
        let leaves = std::array::from_fn::<_, 3, _>(|i| {
            let leaf = z(&mut diagram, 1 + 2 * i as i32, 4);
            let output = diagram.output(i).unwrap();
            link(&mut diagram, leaf, output, EdgeKind::Plain);
            link(&mut diagram, center, leaf, EdgeKind::Hadamard);
            leaf
        });
        link(&mut diagram, leaves[0], leaves[1], EdgeKind::Hadamard);
        let before = diagram.clone();
        let result = diagram.optimize_t_count(1).unwrap();
        assert_eq!(
            (result.t_before, result.t_after, result.rewrite_steps),
            (3, 3, 1)
        );
        assert!(diagram.spider(center).is_none());
        assert!(diagram.clifford_t_tensor_eq(&before).unwrap());
    }

    let mut diagram = ZxDiagram::new(0, 3).unwrap();
    let [left, right] = [z(&mut diagram, 1, 1), z(&mut diagram, 1, 1)];
    link(&mut diagram, left, right, EdgeKind::Hadamard);
    for (i, attachments) in [&[left][..], &[left, right], &[right]]
        .into_iter()
        .enumerate()
    {
        let leaf = z(&mut diagram, -1, 4);
        let output = diagram.output(i).unwrap();
        link(&mut diagram, leaf, output, EdgeKind::Plain);
        for &hub in attachments {
            link(&mut diagram, hub, leaf, EdgeKind::Hadamard);
        }
    }
    let before = diagram.clone();
    let result = diagram.optimize_t_count(1).unwrap();
    assert_eq!(
        (result.t_before, result.t_after, result.rewrite_steps),
        (3, 3, 1)
    );
    assert!(diagram.spider(left).is_none() && diagram.spider(right).is_none());
    assert!(diagram.clifford_t_tensor_eq(&before).unwrap());
}

#[test]
fn exact_clifford_t_comparison_distinguishes_global_scalars_and_boundary_shapes() {
    let mut circuit = build(1, []);
    circuit.add_global_phase(Phase::pi(1, 8).to_expr()).unwrap();
    let diagram = circuit.to_zx().unwrap();
    let mut rotated = circuit;
    rotated.add_global_phase(Phase::pi(1, 4).to_expr()).unwrap();
    let rotated = rotated.to_zx().unwrap();
    assert!(!diagram.clifford_t_tensor_eq(&rotated).unwrap());
    assert!(!rotated.clifford_t_tensor_eq(&diagram).unwrap());

    let mut unnormalized = diagram.clone();
    z(&mut unnormalized, 0, 1);
    assert!(!diagram.clifford_t_tensor_eq(&unnormalized).unwrap());

    let mut state = ZxDiagram::new(0, 2).unwrap();
    state.scalar.multiply(0, &Phase::pi(1, 8)).unwrap();
    let [a, b] = [state.output(0).unwrap(), state.output(1).unwrap()];
    link(&mut state, a, b, EdgeKind::Plain);
    assert!(!diagram.clifford_t_tensor_eq(&state).unwrap());
}

#[test]
fn t_optimizer_refuses_unsupported_phases_without_modifying_input() {
    let mut diagram = ZxDiagram::new(0, 0).unwrap();
    for angle in [Phase::pi(1, 8).to_expr(), Expr::symbol("theta")] {
        let id = diagram.add_spider(SpiderColor::Z, angle).unwrap();
        let matrix = diagram.to_matrix().unwrap();
        assert_eq!(
            diagram.optimize_t_count(100),
            Err(ZxCliffordTError::UnsupportedSpiderPhase(id))
        );
        assert_eq!(diagram.to_matrix().unwrap(), matrix);
        diagram.remove_spider(id);
    }
}

#[test]
fn exact_clifford_t_comparison_rejects_an_unsupported_relative_global_phase() {
    let mut circuit = build(1, []);
    let left = circuit.to_zx().unwrap();
    circuit.add_global_phase(Phase::pi(1, 8).to_expr()).unwrap();
    let right = circuit.to_zx().unwrap();
    for (a, b) in [(&left, &right), (&right, &left)] {
        assert_eq!(
            a.clifford_t_tensor_eq(b),
            Err(ZxCliffordTError::UnsupportedRelativeScalarPhase)
        );
    }
}

#[test]
fn t_optimizer_is_atomic_when_rewrite_or_exact_work_budget_is_exhausted() {
    let mut diagram = build(
        1,
        [
            Gate::Phase(0, Phase::pi(1, 4).to_expr()),
            Gate::Phase(0, Phase::pi(-1, 4).to_expr()),
        ],
    )
    .to_zx()
    .unwrap();
    assert_eq!(
        diagram.optimize_t_count(0),
        Err(ZxError::RewriteLimit(0).into())
    );
    assert_eq!(diagram.t_count().unwrap(), 2);

    for _ in 0..20 {
        z(&mut diagram, 0, 1);
    }
    assert_eq!(
        diagram.optimize_t_count(100),
        Err(ZxError::ContractionLimit.into())
    );
    assert_eq!(diagram.t_count().unwrap(), 2);
}

#[test]
fn t_optimizer_rejects_incomplete_and_too_wide_tensors() {
    let mut incomplete = ZxDiagram::new(0, 1).unwrap();
    assert_eq!(
        incomplete.optimize_t_count(0),
        Err(ZxError::BoundaryDegree(incomplete.output(0).unwrap()).into())
    );

    let mut too_wide = build(7, []).to_zx().unwrap();
    assert_eq!(
        too_wide.optimize_t_count(0),
        Err(ZxError::ContractionLimit.into())
    );
}

fn wire_spider(diagram: &mut ZxDiagram, wire: usize) -> VertexId {
    let spider = z(diagram, 0, 1);
    let input = diagram.input(wire).unwrap();
    let output = diagram.output(wire).unwrap();
    link(diagram, input, spider, EdgeKind::Plain);
    link(diagram, output, spider, EdgeKind::Plain);
    spider
}

fn add_t_parity_gadget(diagram: &mut ZxDiagram, k: i32, support: &[VertexId]) {
    let hub = z(diagram, 0, 1);
    let leaf = z(diagram, k, 4);
    link(diagram, hub, leaf, EdgeKind::Hadamard);
    for &target in support {
        link(diagram, hub, target, EdgeKind::Hadamard);
    }
}
