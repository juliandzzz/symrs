//! Real-parameter AC sweeps over reduced rational circuit responses.

use symrs_algebra::RationalFunction;
use symrs_circuits::{SensitivityError, prelude::*, sweep::SweepError};
use symrs_core::{Expr, Symbol};

#[test]
fn swept_rc_transfer_tracks_frequency_and_resistance_in_point_order() {
    let [s, w, r, source] = ["s", "w", "R", "Vin"].map(Symbol::new);
    let (a, b) = (Node::new(1), Node::new(2));
    let netlist = Netlist::new(
        &s,
        [
            (
                source.clone(),
                Component::VoltageSource(Port::grounded(a), Expr::integer(1)),
            ),
            (
                Symbol::new("R1"),
                Component::Resistor(Port::new(a, b), Expr::from(r.clone())),
            ),
            (
                Symbol::new("C1"),
                Component::Capacitor {
                    port: Port::grounded(b),
                    capacitance: Expr::integer(2),
                    initial_voltage: Expr::integer(0),
                },
            ),
        ],
    )
    .unwrap();
    let transfer = netlist
        .transfer_function(&source, Probe::Voltage(Port::grounded(b)))
        .unwrap();
    let h = RationalFunction::from_expr_algebraic(&transfer).unwrap();
    let vars = [r, w.clone()];
    for n in [0, 3, 1024, 65536] {
        let freq: Vec<_> = (0..n).map(|i| (i % 71) as f64 / 8.0).collect();
        let resistance: Vec<_> = (0..n).map(|i| 1.0 + (i % 17) as f64).collect();
        let results = bode_sweep(&h, &s, &w, &vars, &[&resistance, &freq]).unwrap();
        assert_eq!(results.len(), n);
        for (i, sample) in results.iter().enumerate() {
            let z = 2.0 * resistance[i] * freq[i];
            assert!((sample.magnitude - 1.0 / (1.0 + z * z).sqrt()).abs() < 1e-14);
            assert!((sample.phase_radians.unwrap() + z.atan()).abs() < 1e-14);
        }
    }
}

#[test]
fn response_zero_has_no_phase_and_a_pole_reports_its_first_index() {
    let [s, w] = ["s", "w"].map(Symbol::new);
    let z = Expr::from(s.clone());
    let sweep = |expr: &Expr, freq: &[f64]| {
        let response = RationalFunction::from_expr_algebraic(expr).unwrap();
        bode_sweep(&response, &s, &w, std::slice::from_ref(&w), &[freq])
    };
    let highpass = sweep(&z, &[0.0, 1.0]).unwrap();
    assert_eq!(
        highpass[0],
        BodePoint {
            magnitude: 0.0,
            phase_radians: None
        }
    );
    assert_eq!(highpass[1].phase_radians, Some(std::f64::consts::FRAC_PI_2));
    let resonator = Expr::pow(Expr::integer(1) + &z * &z, -1).unwrap();
    assert!(matches!(
        sweep(&resonator, &[0.0, 1.0, 2.0, 1.0]),
        Err(SweepError::Pole { point: 1 })
    ));
    assert!(matches!(
        sweep(&resonator, &[f64::MAX]),
        Err(SweepError::NonFinite { point: 0 })
    ));
    assert!(matches!(
        sweep(&z, &[0.0, f64::NAN]),
        Err(SweepError::NonFinite { point: 1 })
    ));
}

#[test]
fn constant_broadcast_and_invalid_bindings_follow_sweep_contracts() {
    let [s, w] = ["s", "w"].map(Symbol::new);
    let h = RationalFunction::from_expr_algebraic(&Expr::integer(3)).unwrap();
    let samples = bode_sweep(&h, &s, &w, &[], &[]).unwrap();
    assert_eq!(
        samples,
        [BodePoint {
            magnitude: 3.0,
            phase_radians: Some(0.0)
        }]
    );
    assert!(matches!(
        bode_sweep(&h, &s, &s, &[], &[]),
        Err(SweepError::Frequency(SensitivityError::FrequencyCollision(
            _
        )))
    ));
    let vars = [Symbol::new("r"), w.clone()];
    assert!(matches!(
        bode_sweep(&h, &s, &w, &vars, &[&[1.0], &[]]),
        Err(SweepError::Batch(_))
    ));
    let h = RationalFunction::from_expr_algebraic(&Expr::symbol("r")).unwrap();
    assert!(matches!(
        bode_sweep(&h, &s, &w, &[], &[]),
        Err(SweepError::Batch(_))
    ));
}
