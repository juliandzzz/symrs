use super::*;
use symrs_core::DomainCondition;

#[test]
fn standard_gates_and_symbolic_global_phase_round_trip() {
    let mut circuit = Circuit::new(2).unwrap();
    let theta = Expr::symbol("theta");
    let affine = Expr::add([theta.clone(), pi_fraction(8)]);
    let angle = Expr::pow(affine, 2).unwrap();
    for gate in [
        Gate::H(0),
        Gate::X(1),
        Gate::Y(0),
        Gate::Z(1),
        Gate::Rx(0, angle),
        Gate::Ry(1, Expr::rational(-2, 5).unwrap()),
        Gate::Rz(0, pi_fraction(3)),
        Gate::Phase(1, Expr::rational(7, 11).unwrap()),
        Gate::Phase(0, pi_fraction(2)),
        Gate::Phase(1, pi_fraction(-2)),
        Gate::Phase(0, pi_fraction(4)),
        Gate::Phase(1, pi_fraction(-4)),
        Gate::Cnot(0, 1),
        Gate::Cz(1, 0),
        Gate::CRz(0, 1, pi_fraction(7)),
        Gate::Cnot(1, 0),
        Gate::Cnot(0, 1),
        Gate::Cnot(1, 0),
    ] {
        circuit.push(gate).unwrap();
    }
    circuit
        .add_global_phase(Expr::add([theta, pi_fraction(6)]))
        .unwrap();
    let source = circuit.to_openqasm3().unwrap();
    for expected in [
        "input float[64] theta;",
        "gphase(",
        "qubit[2] q;",
        "p(",
        "s q[0];",
        "sdg q[1];",
        "t q[0];",
        "tdg q[1];",
        "swap q[1], q[0];",
    ] {
        assert!(source.contains(expected), "{source} lacks {expected}");
    }
    assert_eq!(Circuit::from_openqasm3(&source), Ok(circuit));
}

#[test]
fn legacy_registers_broadcast_and_preserve_qelib1_phase_conventions() {
    let source = r#"
        OPENQASM 2.0; include "qelib1.inc";
        qreg left[2]; /* offsets follow declaration order */ qreg right[2];
        h left; CX left,right; swap right[1],left[0]; // lower to three flips
        rz(pi/2) right[0]; crz(pi/3) left[1],right[1]; rx(1/2) left[0];
    "#;
    let circuit = Circuit::from_openqasm3(source).unwrap();
    assert_eq!(circuit.qubit_count(), 4);
    assert_eq!(
        circuit.gates().cloned().collect::<Vec<_>>(),
        [
            Gate::H(0),
            Gate::H(1),
            Gate::Cnot(0, 2),
            Gate::Cnot(1, 3),
            Gate::Cnot(3, 0),
            Gate::Cnot(0, 3),
            Gate::Cnot(3, 0),
            Gate::Phase(2, pi_fraction(2)),
            Gate::CRz(1, 3, pi_fraction(3)),
            Gate::Rx(0, Expr::rational(1, 2).unwrap()),
        ]
    );
    assert_eq!(
        Circuit::from_openqasm3(&circuit.to_openqasm3().unwrap()),
        Ok(circuit)
    );
}

#[test]
fn real_and_integer_arithmetic_match_openqasm3_and_stay_exact() {
    let source = r#"
        OPENQASM 3.1; input float q; qubit wire; qubit[1] target;
        rx(-.12e+1 + 1/2 + 5.0/3 + π/4 + (q - 3.0)**2) wire;
        ctrl @ rz(-2.0**2) wire, target[0];
        ctrl @ gphase(pi/4) wire; gphase(tau); gphase(pi/2);
    "#;
    let circuit = Circuit::from_openqasm3(source).unwrap();
    let angle = Expr::add([
        Expr::rational(7, 15).unwrap(),
        pi_fraction(4),
        Expr::pow(Expr::add([Expr::symbol("q"), Expr::integer(-3)]), 2).unwrap(),
    ]);
    assert_eq!(
        circuit.gates().cloned().collect::<Vec<_>>(),
        [
            Gate::Rx(0, angle),
            Gate::CRz(0, 1, Expr::integer(-4)),
            Gate::Phase(0, pi_fraction(4)),
        ]
    );
    assert_eq!(circuit.global_phase_expression(), pi_fraction(2));
    let output = circuit.to_openqasm3().unwrap();
    assert!(output.contains("input float[64] q;"));
    assert!(output.contains("qubit[2] q_0;"));
    assert_eq!(Circuit::from_openqasm3(&output), Ok(circuit));
}

#[test]
fn zero_and_idle_widths_and_global_phase_survive_round_trip() {
    for width in [0, 64] {
        let mut circuit = Circuit::new(width).unwrap();
        circuit.add_global_phase(pi_fraction(8)).unwrap();
        let output = circuit.to_openqasm3().unwrap();
        assert!(!output.contains("qubit[0]"));
        assert_eq!(Circuit::from_openqasm3(&output), Ok(circuit));
    }
}

#[test]
fn unsupported_or_invalid_source_is_not_partially_interpreted() {
    for source in [
        "OPENQASM 4.0;",
        r#"include "vendor.inc"; qubit r;"#,
        "qubit[0] r;",
        "qubit[65] r;",
        "qubit[1] r; x r[1];",
        "qubit r; cx r,r;",
        "qubit r; y r",
        "qubit r; measure r;",
        "qubit r; h r; reset r;",
        "qubit r; y no_such_register;",
        "qubit r; y r; /*",
        "qubit r; rx(theta) r;",
        "qubit r; rx(1/0) r;",
        "qubit r; rx(1e+) r;",
        "qubit[1] a; qubit[2] b; cz a,b;",
        "input float[32] theta; qubit r; rx(theta) r;",
        "input angle theta; qubit r; rx(theta) r;",
        "qubit r; ctrl @ gphase(pi/4);",
    ] {
        assert!(
            Circuit::from_openqasm3(source).is_err(),
            "accepted {source}"
        );
    }
}

#[test]
fn export_refuses_to_drop_detached_guards_or_rename_symbols() {
    let mut circuit = Circuit::new(1).unwrap();
    let guarded_zero =
        Expr::integer(0).with_domain_condition(DomainCondition::NonZero(Expr::symbol("theta")));
    circuit.add_global_phase(guarded_zero).unwrap();
    assert!(matches!(
        circuit.to_openqasm3(),
        Err(QasmError::Angle { .. })
    ));
    for unsupported in [
        Expr::symbol("angle"),
        Expr::symbol("a-b"),
        Expr::apply("f", [Expr::symbol("a")]),
    ] {
        let mut circuit = Circuit::new(1).unwrap();
        circuit.push(Gate::Rx(0, unsupported)).unwrap();
        assert!(matches!(
            circuit.to_openqasm3(),
            Err(QasmError::Angle { .. })
        ));
    }
}

#[test]
fn import_keeps_circuit_limits_after_gate_lowering() {
    let source = format!("qubit[2] r; {}", "swap r[0],r[1];".repeat(1366));
    assert!(matches!(
        Circuit::from_openqasm3(&source),
        Err(QasmError::Circuit(CircuitError::GateLimit))
    ));
    let source = format!("qubit r; rx({}1{}) r;", "(".repeat(257), ")".repeat(257));
    assert!(matches!(
        Circuit::from_openqasm3(&source),
        Err(QasmError::Limit {
            resource: "angle nesting"
        })
    ));
}
