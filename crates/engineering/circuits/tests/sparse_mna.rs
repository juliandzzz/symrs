//! Public MNA residual, kernel and layout contracts.

use symrs_algebra::RationalFunction;
use symrs_circuits::{prelude::*, sparse::MnaError};
use symrs_core::{ExactConstant, Expr, Symbol};
use symrs_sparse_ad::{
    ad::SparseAdError,
    kernel::{KernelError, KernelLanguage, SparseStorage},
};

fn grounded(n: u32) -> Port {
    Port::grounded(Node::new(n))
}

fn equal(actual: &Expr, expected: &Expr) {
    assert_eq!(
        RationalFunction::from_expr_algebraic(actual).unwrap(),
        RationalFunction::from_expr_algebraic(expected).unwrap(),
        "{actual} != {expected}"
    );
}

#[test]
fn nonlinear_two_terminal_current_and_capacitor_history_share_the_nominal_stamps() {
    let port = Port::new(Node::new(1), Node::new(7));
    let [v1, v7, i, g, u, c, s, initial] =
        ["v1", "v7", "i", "g", "u", "c", "s", "initial"].map(Expr::symbol);
    let source = Symbol::new("V");
    let circuit = Netlist::new(
        &Symbol::new("s"),
        [
            (
                source.clone(),
                Component::VoltageSource(grounded(1), u.clone()),
            ),
            (
                Symbol::new("R"),
                Component::Resistor(port, Expr::integer(1)),
            ),
            (
                Symbol::new("C"),
                Component::Capacitor {
                    port: grounded(7),
                    capacitance: c.clone(),
                    initial_voltage: initial.clone(),
                },
            ),
        ],
    )
    .unwrap();
    assert!(circuit.mna_unknowns().eq([
        Probe::Voltage(grounded(1)),
        Probe::Voltage(grounded(7)),
        Probe::Current(&source)
    ]));
    let drop = &v1 - &v7;
    let cube = Expr::pow(drop.clone(), 3).unwrap();
    let current = &g * &cube;
    let states = ["v1", "v7", "i"].map(Symbol::new);
    let parameters = ["g", "u", "c"].map(Symbol::new);
    let mna = circuit
        .sparse_mna(&states, &parameters, &[(port, current.clone())])
        .unwrap();
    let total = &drop + &current;
    equal(&mna.residuals()[0], &(&total + &i));
    equal(&mna.residuals()[1], &(&c * (&s * &v7 - &initial) - &total));
    equal(&mna.residuals()[2], &(&v1 - &u));
    assert_eq!(
        mna.inputs(),
        ["v1", "v7", "i", "g", "u", "c", "initial", "s"].map(Symbol::new)
    );
    let jac = mna.jacobian();
    assert_eq!(jac.pattern().row_offsets(), [0, 4, 8, 10]);
    assert_eq!(
        jac.pattern().column_indices(),
        [0, 1, 2, 3, 0, 1, 3, 5, 0, 4]
    );
    let one = Expr::integer(1);
    let slope = &one + Expr::integer(3) * &g * &drop * &drop;
    let expected = [
        slope.clone(),
        -&slope,
        one.clone(),
        cube.clone(),
        -&slope,
        slope + &c * &s,
        -cube,
        &s * &v7 - &initial,
        one.clone(),
        -one,
    ];
    for (actual, expected) in jac.values().iter().zip(expected) {
        equal(actual, &expected);
    }
    let c = mna
        .emit_kernel("circuit", KernelLanguage::C99, SparseStorage::Csr)
        .unwrap();
    assert!(c.source().contains("symrs_sparse_circuit_cols = 6"));
    assert!(c.source().contains("symrs_sparse_circuit_row_offsets"));
    let rust = mna
        .emit_kernel("circuit", KernelLanguage::Rust, SparseStorage::Coo)
        .unwrap();
    assert!(rust.source().contains("pub const NNZ: usize = 10;"));
    assert!(rust.source().contains("ROW_INDICES"));
}

#[test]
fn sensed_passive_current_remains_an_independent_coordinate() {
    let r = Symbol::new("R");
    let circuit = Netlist::new(
        &Symbol::new("s"),
        [
            (
                r.clone(),
                Component::Resistor(grounded(1), Expr::integer(2)),
            ),
            (
                Symbol::new("F"),
                Component::Cccs {
                    output: grounded(2),
                    control: r.clone(),
                    gain: Expr::integer(3),
                },
            ),
        ],
    )
    .unwrap();
    assert_eq!(circuit.mna_unknowns().last(), Some(Probe::Current(&r)));
    let states = ["a", "b", "i"].map(Symbol::new);
    let mna = circuit.sparse_mna(&states, &[], &[]).unwrap();
    let i = Expr::symbol("i");
    assert_eq!(mna.residuals()[0], i);
    equal(&mna.residuals()[1], &(Expr::integer(3) * &i));
    equal(
        &mna.residuals()[2],
        &(&i - Expr::symbol("a") * Expr::pow(Expr::integer(2), -1).unwrap()),
    );
}

#[test]
fn ladder_stays_tridiagonal_through_the_component_limit() {
    for n in [8, 64, symrs_circuits::MAX_COMPONENTS] {
        let branches = (1..=n).map(|k| {
            let port = Port::new(Node::new(k as u32), Node::new((k - 1) as u32));
            (
                Symbol::new(format!("R{k}")),
                Component::Resistor(port, Expr::integer(1)),
            )
        });
        let circuit = Netlist::new(&Symbol::new("s"), branches).unwrap();
        let states: Vec<_> = (1..=n).map(|k| Symbol::new(format!("v{k}"))).collect();
        let mna = circuit.sparse_mna(&states, &[], &[]).unwrap();
        let jac = mna.jacobian();
        assert_eq!(jac.values().len(), 3 * n - 2);
        assert_eq!(jac.pattern().color_columns().unwrap().color_count(), 3);
        assert_eq!(jac.values().last(), Some(&Expr::integer(1)));
    }
}

#[test]
fn invalid_coordinates_ports_and_nonreal_drives_are_rejected() {
    let circuit = Netlist::new(
        &Symbol::new("s"),
        [(
            Symbol::new("R"),
            Component::Resistor(grounded(1), Expr::symbol("r")),
        )],
    )
    .unwrap();
    let state = [Symbol::new("v")];
    assert!(matches!(
        circuit.sparse_mna(&[], &[], &[]),
        Err(MnaError::StateCount { .. })
    ));
    for name in ["r", "s"] {
        assert!(matches!(
            circuit.sparse_mna(&[Symbol::new(name)], &[], &[]),
            Err(MnaError::StateCollision(_))
        ));
    }
    assert!(matches!(
        circuit.sparse_mna(&state, &state, &[]),
        Err(MnaError::Differentiation(SparseAdError::DuplicateVariable(
            _
        )))
    ));
    let extra = |port, value| circuit.sparse_mna(&state, &[], &[(port, value)]);
    assert!(matches!(
        extra(grounded(9), Expr::integer(1)),
        Err(MnaError::Circuit(CircuitError::UnknownNode(_)))
    ));
    assert!(matches!(
        extra(grounded(0), Expr::integer(1)),
        Err(MnaError::CoincidentTerminals)
    ));
    assert!(matches!(
        extra(
            grounded(1),
            Expr::exact_constant(ExactConstant::ImaginaryUnit)
        ),
        Err(MnaError::NonRealDrive)
    ));
}

#[test]
fn kernel_enforces_direct_guards_and_refuses_compound_denominators() {
    let build = |r| {
        Netlist::new(
            &Symbol::new("s"),
            [(Symbol::new("R"), Component::Resistor(grounded(1), r))],
        )
        .unwrap()
        .sparse_mna(&[Symbol::new("v")], &[Symbol::new("r")], &[])
        .unwrap()
    };
    let r = Expr::symbol("r");
    let direct = build(r.clone());
    assert!(
        direct
            .jacobian()
            .values()
            .iter()
            .all(|v| !v.domain_conditions().is_empty())
    );
    direct
        .emit_kernel("direct", KernelLanguage::C99, SparseStorage::Csr)
        .unwrap();
    let compound = build(r + Expr::integer(1));
    assert!(matches!(
        compound.emit_kernel("compound", KernelLanguage::Rust, SparseStorage::Csr),
        Err(KernelError::Codegen { .. })
    ));
}
