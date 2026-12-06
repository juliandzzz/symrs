use symrs_algebra::RationalFunction;
use symrs_core::DomainCondition;

use super::*;

#[test]
fn rc_low_pass_solves_voltages_currents_and_both_impedance_ports() {
    let r = x("R");
    let c = x("C");
    let vin = x("Vin");
    let network = circuit([
        ("V", Component::VoltageSource(g(1), vin.clone())),
        ("R", Component::Resistor(p(1, 2), r.clone())),
        ("C", capacitor(g(2), c.clone())),
    ]);
    let sc = prod([x("s"), c.clone()]);
    let h = inverse(sum([n(1), prod([r.clone(), sc.clone()])]));
    let admittance = prod([sc.clone(), h.clone()]);
    let solution = network.solve().unwrap();
    eq(
        &solution.measure(v(2)).unwrap(),
        &prod([vin.clone(), h.clone()]),
    );
    eq(
        &solution.measure(Probe::Voltage(p(0, 1))).unwrap(),
        &prod([n(-1), vin.clone()]),
    );
    eq(
        &solution.measure(Probe::Current(&sym("R"))).unwrap(),
        &prod([vin.clone(), admittance.clone()]),
    );
    eq(
        &solution.measure(Probe::Current(&sym("C"))).unwrap(),
        &prod([vin.clone(), admittance.clone()]),
    );
    eq(
        &solution.measure(Probe::Current(&sym("V"))).unwrap(),
        &prod([n(-1), vin, admittance.clone()]),
    );
    eq(&network.transfer_function(&sym("V"), v(2)).unwrap(), &h);
    eq(
        &network
            .transfer_function(&sym("V"), Probe::Current(&sym("C")))
            .unwrap(),
        &admittance,
    );
    eq(&network.impedance(g(2)).unwrap(), &prod([r.clone(), h]));
    eq(&network.impedance(g(1)).unwrap(), &n(0));

    let passive = circuit([
        ("R", Component::Resistor(p(1, 2), r.clone())),
        ("C", capacitor(g(2), c)),
    ]);
    eq(
        &passive.impedance(g(1)).unwrap(),
        &sum([r.clone(), inverse(sc)]),
    );
    eq(&passive.impedance(p(1, 2)).unwrap(), &r);
}

#[test]
fn series_rlc_bandpass_has_the_expected_transfer_and_sensitivity_sums() {
    let (r, l, c, s) = (x("R"), x("L"), x("C"), x("s"));
    let network = circuit([
        ("V", Component::VoltageSource(g(1), n(0))),
        ("L", inductor(p(1, 2), l.clone())),
        ("C", capacitor(p(2, 3), c.clone())),
        ("R", Component::Resistor(g(3), r.clone())),
    ]);
    let numerator = prod([s.clone(), r, c.clone()]);
    let denominator = sum([n(1), numerator.clone(), prod([pow(s, 2), l, c])]);
    let h = network.transfer_function(&sym("V"), v(3)).unwrap();
    eq(&h, &prod([numerator, inverse(denominator)]));
    let h = rational(&h);
    let s_h = |name| normalized_sensitivity(&h, &sym(name)).unwrap();
    eq(&sum([s_h("R"), s_h("L"), prod([n(-1), s_h("C")])]), &n(0));
}

#[test]
fn inverting_ideal_op_amp_has_virtual_ground_and_no_input_current() {
    let (ri, rf) = (x("Ri"), x("Rf"));
    let network = circuit([
        ("V", Component::VoltageSource(g(1), n(4))),
        ("Ri", Component::Resistor(p(1, 2), ri.clone())),
        ("Rf", Component::Resistor(p(2, 3), rf.clone())),
        (
            "A",
            Component::IdealOpAmp {
                output: g(3),
                input: p(0, 2),
            },
        ),
    ]);
    let solution = network.solve().unwrap();
    eq(&solution.measure(v(2)).unwrap(), &n(0));
    eq(
        &solution.measure(Probe::Current(&sym("Ri"))).unwrap(),
        &solution.measure(Probe::Current(&sym("Rf"))).unwrap(),
    );
    eq(
        &solution.measure(Probe::Current(&sym("A"))).unwrap(),
        &prod([n(4), inverse(ri.clone())]),
    );
    eq(
        &network.transfer_function(&sym("V"), v(3)).unwrap(),
        &prod([n(-1), rf, inverse(ri)]),
    );
    eq(&network.impedance(g(3)).unwrap(), &n(0));
}

#[test]
fn sallen_key_low_pass_has_the_expected_quadratic_and_homogeneity() {
    let (r1, r2, c1, c2, k, s) = (x("R1"), x("R2"), x("C1"), x("C2"), x("K"), x("s"));
    let network = circuit([
        ("V", Component::VoltageSource(g(1), n(1))),
        ("R1", Component::Resistor(p(1, 2), r1.clone())),
        ("R2", Component::Resistor(p(2, 3), r2.clone())),
        ("C1", capacitor(p(2, 4), c1.clone())),
        ("C2", capacitor(g(3), c2.clone())),
        (
            "A",
            Component::Vcvs {
                output: g(4),
                control: g(3),
                gain: k.clone(),
            },
        ),
    ]);
    let linear = sum([
        prod([c2.clone(), sum([r1.clone(), r2.clone()])]),
        prod([
            c1.clone(),
            r1.clone(),
            sum([n(1), prod([n(-1), k.clone()])]),
        ]),
    ]);
    let denominator = sum([
        n(1),
        prod([s.clone(), linear]),
        prod([pow(s, 2), r1, r2, c1, c2]),
    ]);
    let h = network.transfer_function(&sym("V"), v(4)).unwrap();
    eq(&h, &prod([k, inverse(denominator)]));
    let h = rational(&h);
    let sensitivity = |name| normalized_sensitivity(&h, &sym(name)).unwrap();
    let frequency = sensitivity("s");
    eq(&sum([sensitivity("R1"), sensitivity("R2")]), &frequency);
    eq(&sum([sensitivity("C1"), sensitivity("C2")]), &frequency);
}

#[test]
fn controlled_sources_can_sense_passive_and_dependent_branch_currents() {
    let network = circuit([
        (
            "F",
            Component::Cccs {
                output: g(2),
                control: sym("R1"),
                gain: n(4),
            },
        ),
        (
            "H",
            Component::Ccvs {
                output: g(3),
                control: sym("F"),
                gain: n(7),
            },
        ),
        (
            "G",
            Component::Vccs {
                output: g(4),
                control: p(3, 2),
                gain: n(2),
            },
        ),
        ("V", Component::VoltageSource(g(1), n(6))),
        ("R1", Component::Resistor(g(1), n(2))),
        ("R2", Component::Resistor(g(2), n(5))),
        ("R4", Component::Resistor(g(4), n(3))),
    ]);
    let solution = network.solve().unwrap();
    for (probe, expected) in [
        (Probe::Current(&sym("F")), 12),
        (v(2), -60),
        (v(3), 84),
        (v(4), -864),
    ] {
        eq(&solution.measure(probe).unwrap(), &n(expected));
    }
    eq(
        &network.transfer_function(&sym("V"), v(4)).unwrap(),
        &n(-144),
    );
}

#[test]
fn current_sources_superpose_and_are_opened_for_impedance() {
    let network = circuit([
        ("I1", Component::CurrentSource(p(0, 1), n(4))),
        ("I2", Component::CurrentSource(g(1), n(1))),
        ("R", Component::Resistor(g(1), n(7))),
        ("L", inductor(g(2), x("L"))),
    ]);
    eq(&network.solve().unwrap().measure(v(1)).unwrap(), &n(21));
    eq(&network.transfer_function(&sym("I1"), v(1)).unwrap(), &n(7));
    eq(
        &network.transfer_function(&sym("I2"), v(1)).unwrap(),
        &n(-7),
    );
    eq(
        &network
            .transfer_function(&sym("I1"), Probe::Current(&sym("I2")))
            .unwrap(),
        &n(0),
    );
    eq(
        &network
            .transfer_function(&sym("I1"), Probe::Current(&sym("I1")))
            .unwrap(),
        &n(1),
    );
    eq(&network.impedance(g(1)).unwrap(), &n(7));
    let z_inductor = network.impedance(g(2)).unwrap();
    eq(&z_inductor, &prod([x("s"), x("L")]));
    assert!(z_inductor.domain_conditions().is_empty());
}

#[test]
fn bode_sensitivity_matches_rc_and_cubic_quadratures() {
    let (r, c, omega) = (x("R"), x("C"), x("w"));
    let h = rational(&inverse(sum([n(1), prod([x("s"), r.clone(), c.clone()])])));
    let bode = |h, parameter| {
        BodeSensitivity::from_response(h, &sym("s"), &sym("w"), &sym(parameter)).unwrap()
    };
    let r_sensitivity = bode(&h, "R");
    let c_sensitivity = bode(&h, "C");
    let rcw = prod([r, c, omega.clone()]);
    let denom = inverse(sum([n(1), pow(rcw.clone(), 2)]));
    eq(
        r_sensitivity.log_magnitude(),
        &prod([n(-1), pow(rcw.clone(), 2), denom.clone()]),
    );
    eq(r_sensitivity.phase_radians(), &prod([n(-1), rcw, denom]));
    eq(r_sensitivity.log_magnitude(), c_sensitivity.log_magnitude());
    eq(r_sensitivity.phase_radians(), c_sensitivity.phase_radians());

    let cubic = rational(&sum([n(1), prod([x("P"), pow(x("s"), 3)])]));
    let sensitivity = bode(&cubic, "P");
    let b = prod([x("P"), pow(omega, 3)]);
    let denom = inverse(sum([n(1), pow(b.clone(), 2)]));
    eq(
        sensitivity.log_magnitude(),
        &prod([pow(b.clone(), 2), denom.clone()]),
    );
    eq(sensitivity.phase_radians(), &prod([n(-1), b, denom]));
}

#[test]
fn guarded_results_preserve_source_domains_and_bode_excludes_zeros() {
    let expression = inverse(x("a"));
    let network = circuit([("V", Component::VoltageSource(g(1), expression.clone()))]);
    let solution = network.solve().unwrap();
    let voltage = solution.measure(v(1)).unwrap();
    assert!(
        voltage
            .domain_conditions()
            .contains(&DomainCondition::NonZero(x("a")))
    );
    let small_signal = network.transfer_function(&sym("V"), v(1)).unwrap();
    eq(&small_signal, &n(1));
    assert!(small_signal.domain_conditions().is_empty());

    let response = rational(&prod([x("p"), x("s")]));
    let sensitivity =
        BodeSensitivity::from_response(&response, &sym("s"), &sym("w"), &sym("p")).unwrap();
    eq(sensitivity.log_magnitude(), &n(1));
    eq(sensitivity.phase_radians(), &n(0));
    assert!(!sensitivity.log_magnitude().domain_conditions().is_empty());
    assert!(!sensitivity.phase_radians().domain_conditions().is_empty());
}

#[test]
fn invalid_inputs_and_non_unique_circuit_solutions_are_typed() {
    let res = Component::Resistor(g(1), n(1));
    let net = |components| Netlist::new(&sym("s"), components);
    assert!(matches!(
        net(vec![(sym("R"), res.clone()), (sym("R"), res.clone())]),
        Err(CircuitError::DuplicateBranch(_))
    ));
    assert!(matches!(
        net(vec![(
            sym("F"),
            Component::Cccs {
                output: g(1),
                control: sym("missing"),
                gain: n(1)
            }
        )]),
        Err(CircuitError::UnknownBranch(_))
    ));
    assert!(matches!(
        net(vec![(sym("V"), Component::VoltageSource(p(1, 1), n(0)))]),
        Err(CircuitError::CoincidentTerminals(_))
    ));
    assert!(matches!(
        net(vec![(
            sym("A"),
            Component::IdealOpAmp {
                output: g(1),
                input: g(0)
            }
        )]),
        Err(CircuitError::CoincidentTerminals(_))
    ));
    assert!(matches!(
        net(vec![(sym("R"), Component::Resistor(g(1), n(0)))]),
        Err(CircuitError::Expression(_))
    ));
    assert!(matches!(
        Netlist::new(
            &sym("s"),
            (0..=MAX_COMPONENTS).map(|name| (sym(&name.to_string()), res.clone()))
        ),
        Err(CircuitError::ComponentLimit)
    ));
    let good = circuit([("R", res)]);
    assert!(matches!(
        good.impedance(g(2)),
        Err(CircuitError::UnknownNode(_))
    ));
    assert!(matches!(
        good.transfer_function(&sym("R"), v(1)),
        Err(CircuitError::NotIndependentSource(_))
    ));
    let floating = circuit([("R", Component::Resistor(p(1, 2), n(1)))]);
    assert!(matches!(
        floating.solve(),
        Err(CircuitError::Matrix(SymbolicMatrixError::Underdetermined))
    ));
    let contradictory = circuit([
        ("V1", Component::VoltageSource(g(1), n(1))),
        ("V2", Component::VoltageSource(g(1), n(2))),
    ]);
    assert!(matches!(
        contradictory.solve(),
        Err(CircuitError::Matrix(SymbolicMatrixError::Inconsistent))
    ));
    let nonlinear = circuit([(
        "V",
        Component::VoltageSource(g(1), Expr::apply("Sin", [x("s")])),
    )]);
    assert!(matches!(nonlinear.solve(), Err(CircuitError::Matrix(_))));
    assert!(matches!(
        normalized_sensitivity(&RationalFunction::zero(), &sym("p")),
        Err(SensitivityError::ZeroResponse)
    ));
    let h = rational(&x("q"));
    assert!(matches!(
        BodeSensitivity::from_response(&h, &sym("s"), &sym("q"), &sym("p")),
        Err(SensitivityError::FrequencyCollision(_))
    ));
    assert!(matches!(
        BodeSensitivity::from_response(&h, &sym("s"), &sym("w"), &sym("s")),
        Err(SensitivityError::LaplaceParameter(_))
    ));
}

#[test]
fn spice_rc_resolves_forward_parameters_and_preserves_a_named_deck() {
    let input = concat!(
        "RC low-pass\n",
        "* next comment\n",
        "Vin Input gNd DC\n",
        "+ 1.5 ; nominal amplitude\n",
        "R1 INPUT OuT {RBase}\n",
        "C1 out 0 CBase\n",
        ".PaRaM Rbase = {RRef}\n",
        "+ CBase=.5U\n",
        ".param rref=2K\n",
        ".eNd\n",
        "* trailing comment\n",
    );
    let deck = Circuit::from_spice(input).unwrap();
    assert_eq!(deck.title(), "RC low-pass");
    assert_eq!(deck.laplace(), &sym("s"));
    assert_eq!(deck.source("VIN"), Some(&sym("Vin")));
    assert_eq!(deck.source("R1"), None);
    assert_eq!(deck.node("GND"), Some(Node::GROUND));
    assert_eq!(deck.node_name(Node::GROUND), Some("0"));
    let output = deck.node("out").unwrap();
    assert_eq!(deck.node_name(Node::new(output.label())), Some("OuT"));
    assert_eq!(deck.node("missing"), None);
    assert_eq!(deck.node_name(Node::new(u32::MAX)), None);
    assert_eq!(deck.params()["rbase"], x("RRef"));
    assert_eq!(
        deck.params()["cbase"],
        Expr::rational(1, 2_000_000).unwrap()
    );
    assert_eq!(deck.params()["rref"], n(2_000));

    let expected = inverse(sum([
        n(1),
        prod([Expr::rational(1, 1000).unwrap(), x("s")]),
    ]));
    eq(&spice_transfer(&deck, "vin", "Out"), &expected);
    eq(
        &deck
            .netlist()
            .solve()
            .unwrap()
            .measure(v(output.label()))
            .unwrap(),
        &prod([Expr::rational(3, 2).unwrap(), expected.clone()]),
    );

    let exported = deck.to_spice("new title\r\nfrom caller");
    assert!(exported.starts_with("* new title from caller\n"));
    assert!(exported.contains("Vin Input gNd DC 1.5\n"));
    assert!(!exported.contains("nominal amplitude"));
    let reimported = Circuit::from_spice(&exported).unwrap();
    assert_eq!(
        reimported.node_name(reimported.node("OUT").unwrap()),
        Some("OuT")
    );
    assert_eq!(deck.params(), reimported.params());
    eq(&spice_transfer(&reimported, "Vin", "out"), &expected);
}

#[test]
fn spice_rlc_and_unbound_parameter_alias_have_exact_transfers_after_export() {
    let deck = Circuit::from_spice(concat!(
        "V1 1 0 1\nR1 1 2 {Resistance}\nL1 2 3 3\nC1 3 0 {1/5}\n",
        ".PARAM resistance=RExternal\n",
    ))
    .unwrap();
    assert_eq!(deck.title(), "");
    let s = x("s");
    let expected = inverse(sum([
        n(1),
        prod([Expr::rational(1, 5).unwrap(), x("RExternal"), s.clone()]),
        prod([Expr::rational(3, 5).unwrap(), pow(s, 2)]),
    ]));
    eq(&spice_transfer(&deck, "v1", "3"), &expected);
    let exported = deck.into_netlist().to_spice("resolved RLC");
    assert!(exported.contains("{1/5}"));
    assert!(exported.contains("{RExternal}"));
    let reimported = Netlist::from_spice(&exported).unwrap();
    assert!(reimported.params().is_empty());
    eq(&spice_transfer(&reimported, "V1", "3"), &expected);
}

#[test]
fn spice_controlled_sources_keep_polarity_and_forward_case_insensitive_sensing() {
    let deck = Netlist::from_spice(concat!(
        "* Controlled source network\n",
        "Eamp e 0 in 0 2\n",
        "Gcopy 0 g in 0 3\n",
        "Fcopy 0 f VIN 3\n",
        "Hcopy h 0 vin 8\n",
        "Vin in 0 1\nRin in 0 2\nRf f 0 4\nRg g 0 5\n.END\n",
    ))
    .unwrap();
    let reimported = Netlist::from_spice(&deck.to_spice(deck.title())).unwrap();
    for (node, gain) in [("e", 2), ("g", 15), ("f", -6), ("h", -4)] {
        eq(&spice_transfer(&deck, "VIN", node), &n(gain));
        eq(&spice_transfer(&reimported, "vin", node), &n(gain));
    }
}

#[test]
fn spice_metric_values_and_signed_scientific_notation_are_exact() {
    let deck = Netlist::from_spice(concat!(
        ".PARAM a=1T b=1g c=1MEG d=1k e=1M f=1U g=1n h=1P i=1f\n",
        ".PARAM j=-.125e+2m k=+2.5e-2 l={-2 / 3}\n",
        "I1 0 Out +.125e-1\nR1 Out 0 8\n",
    ))
    .unwrap();
    for (name, exponent) in [
        ("a", 12),
        ("b", 9),
        ("c", 6),
        ("d", 3),
        ("e", -3),
        ("f", -6),
        ("g", -9),
        ("h", -12),
        ("i", -15),
    ] {
        assert_eq!(deck.params()[name], pow(n(10), exponent), "{name}");
    }
    assert_eq!(deck.params()["j"], Expr::rational(-1, 80).unwrap());
    assert_eq!(deck.params()["k"], Expr::rational(1, 40).unwrap());
    assert_eq!(deck.params()["l"], Expr::rational(-2, 3).unwrap());
    let output = deck.node("OUT").unwrap();
    eq(
        &deck
            .netlist()
            .solve()
            .unwrap()
            .measure(v(output.label()))
            .unwrap(),
        &Expr::rational(1, 10).unwrap(),
    );
}

#[test]
fn spice_ac_sources_match_exact_mna_drives_and_keep_their_declarations() {
    let deck = Netlist::from_spice(concat!(
        "* AC source deck\n",
        "Vin In 0 aC {Amplitude}\n",
        "Iload 0 Load AC +.5m\n",
        "Rload Load 0 2K\n",
        ".PARAM amplitude=2.5\n",
    ))
    .unwrap();
    let exported = deck.to_spice(deck.title());
    assert!(exported.contains("Vin In 0 aC {Amplitude}\n"));
    assert!(exported.contains("Iload 0 Load AC +.5m\n"));
    let round_trip = Netlist::from_spice(&exported).unwrap();
    for deck in [&deck, &round_trip] {
        let solution = deck.netlist().solve().unwrap();
        let vin = v(deck.node("in").unwrap().label());
        let load = v(deck.node("load").unwrap().label());
        eq(
            &solution.measure(vin).unwrap(),
            &Expr::rational(5, 2).unwrap(),
        );
        eq(&solution.measure(load).unwrap(), &n(1));
        eq(&spice_transfer(deck, "vin", "in"), &n(1));
        eq(&spice_transfer(deck, "iload", "load"), &n(2_000));
    }
}

#[test]
fn spice_rejects_unsupported_or_malformed_input_without_dropping_semantics() {
    for (input, line) in [
        ("+ R1 1 0 1", 1),
        ("D1 1 0 Dmodel", 1),
        ("R1 1 0", 1),
        ("Rshort 1 0", 1),
        ("Rsolo in 0", 1),
        (".include file.cir", 1),
        ("R1 1 0 1kOhm", 1),
        ("R1 1 0 1e1000000000", 1),
        ("R1 1 0 {1/0}", 1),
        ("R1 1 0 {1+2}", 1),
        ("R1 1 0 {s}", 1),
        ("R1 1 0 1\nr1 2 0 2", 2),
        ("V1 1 0 AC", 1),
        ("V1 1 0 1 AC 1", 1),
        ("V1 1 0 DC 1 AC 1", 1),
        ("I1 1 0 AC 1 DC 1", 1),
        ("V1 1 0 AC 1 45", 1),
        ("C1 1 0 1n IC", 1),
        ("V1 1 0 PULSE(0 1 0 1n 1n 1m 2m)", 1),
        ("V1 1 0 SIN(0 1 10k)", 1),
        ("V1 1 0 SIN", 1),
        ("C1 1 0 1n IC=1 extra", 1),
        ("F1 1 0 Vmissing 1", 1),
        ("R1 1 0 1\nF1 2 0 R1 1", 2),
        (".PARAM val=1 VAL=2", 1),
        (".PARAM val={Name}other=2", 1),
        ("R1 1 0 1\n.END\nR2 2 0 1", 2),
        (".END junk", 1),
    ] {
        assert!(
            matches!(Netlist::from_spice(input), Err(SpiceError::Syntax { line: actual, .. }) if actual == line),
            "{input:?}"
        );
    }
    assert!(matches!(
        Netlist::from_spice(".param X={Y} y=x"),
        Err(SpiceError::ParameterCycle(_))
    ));
    assert!(matches!(
        Netlist::from_spice("R1 GND 0 1"),
        Err(SpiceError::Circuit(CircuitError::CoincidentTerminals(_)))
    ));
    let too_many = (0..=MAX_COMPONENTS)
        .map(|id| format!("R{id} 1 0 1\n"))
        .collect::<String>();
    assert!(matches!(
        Netlist::from_spice(&too_many),
        Err(SpiceError::Circuit(CircuitError::ComponentLimit))
    ));
}

#[test]
fn spice_programmatic_export_renames_controls_and_rejects_lossy_output() {
    let netlist = circuit([
        ("!supply", Component::VoltageSource(g(1), n(1))),
        ("V1", Component::VoltageSource(g(3), n(1))),
        ("R1", Component::Resistor(g(1), n(2))),
        (
            "ccvs",
            Component::Ccvs {
                output: g(2),
                control: sym("!supply"),
                gain: n(8),
            },
        ),
    ]);
    let reimported =
        Netlist::from_spice(&netlist.try_to_spice("renamed branches").unwrap()).unwrap();
    assert_eq!(reimported.source("v1"), Some(&sym("V1")));
    eq(&spice_transfer(&reimported, "V2", "2"), &n(-4));
    let unsupported = [
        circuit([("R1", Component::Resistor(g(1), sum([x("P"), n(1)])))]),
        circuit([("R1", Component::Resistor(g(1), x("S")))]),
        circuit([
            ("R1", Component::Resistor(g(1), x("R"))),
            ("R2", Component::Resistor(g(2), x("r"))),
        ]),
        circuit([
            ("R1", Component::Resistor(g(1), n(1))),
            (
                "F1",
                Component::Cccs {
                    output: g(2),
                    control: sym("R1"),
                    gain: n(1),
                },
            ),
        ]),
    ];
    for netlist in unsupported {
        assert!(matches!(
            netlist.try_to_spice("cannot serialize"),
            Err(SpiceError::Unrepresentable(_))
        ));
    }
}

#[test]
fn spice_title_modes_do_not_confuse_free_form_titles_and_components() {
    let standard = Netlist::from_spice("2nd-order active low-pass filter\nR1 In 0 1").unwrap();
    assert_eq!(standard.title(), "2nd-order active low-pass filter");
    assert!(standard.node("in").is_some());
    let explicit = Netlist::from_spice("* RLC bandpass filter example\nR1 In 0 1").unwrap();
    assert_eq!(explicit.title(), "RLC bandpass filter example");
    let headerless = Netlist::from_spice("\nRload input output Resistance").unwrap();
    assert_eq!(headerless.title(), "");
    assert!(headerless.node("input").is_some());
    for input in [
        "RLC bandpass filter example\nR1 In 0 1",
        "Dfoo anode cathode Model\nR1 In 0 1",
        "\nDfoo anode cathode Model\nR1 In 0 1",
    ] {
        assert!(matches!(
            Netlist::from_spice(input),
            Err(SpiceError::Syntax { .. })
        ));
    }
}

#[test]
fn spice_capacitor_and_inductor_initial_conditions_follow_unilateral_laplace_laws() {
    let s = x("s");
    let rc = Netlist::from_spice("* RC discharge\nR1 out 0 1\nC1 out 0 1 IC=1\n.END\n").unwrap();
    let output = rc.node("out").unwrap().label();
    eq(
        &rc.netlist().solve_probes(&[v(output)]).unwrap()[0],
        &inverse(sum([n(1), s.clone()])),
    );

    let exported = rc.netlist().try_to_spice("RC discharge").unwrap();
    assert!(exported.contains("C1 1 0 1 IC=1\n"), "{exported}");
    let reimported = Netlist::from_spice(&exported).unwrap();
    let output = reimported.node("1").unwrap().label();
    eq(
        &reimported.netlist().solve_probes(&[v(output)]).unwrap()[0],
        &inverse(sum([n(1), s.clone()])),
    );

    let rl = Netlist::from_spice("* RL decay\nR1 out 0 1\nL1 out 0 1 IC=1\n").unwrap();
    let output = rl.node("out").unwrap().label();
    eq(
        &rl.netlist().solve_probes(&[v(output)]).unwrap()[0],
        &prod([n(-1), inverse(sum([n(1), s.clone()]))]),
    );
    eq(
        &rl.netlist()
            .solve_probes(&[Probe::Current(&sym("L1"))])
            .unwrap()[0],
        &inverse(sum([n(1), s])),
    );
}

#[test]
fn spice_ac_phase_is_an_exact_gaussian_rational_phasor() {
    let s = x("s");
    let deck = Netlist::from_spice("* RC phase\nV1 in 0 AC 1 90\nR1 in out 1\nC1 out 0 1\n.END\n")
        .unwrap();
    let output = deck.node("out").unwrap().label();
    let value = deck.netlist().solve_probes(&[v(output)]).unwrap().remove(0);
    let (real, imaginary) = split_complex(&value).expect("Gaussian-rational solution");
    eq(&real, &n(0));
    eq(&imaginary, &inverse(sum([n(1), s.clone()])));

    let kept = deck.to_spice(deck.title());
    assert!(kept.contains("V1 in 0 AC 1 90\n"), "{kept}");
    let round_trip = Netlist::from_spice(&kept).unwrap();
    let output = round_trip.node("out").unwrap().label();
    let (real, imaginary) = split_complex(
        &round_trip
            .netlist()
            .solve_probes(&[v(output)])
            .unwrap()
            .remove(0),
    )
    .expect("Gaussian-rational solution");
    eq(&real, &n(0));
    eq(&imaginary, &inverse(sum([n(1), s])));

    let phasor = circuit([
        ("V", Component::VoltageSource(g(1), imaginary_unit())),
        ("R", Component::Resistor(g(1), n(1))),
    ]);
    let exported = phasor.try_to_spice("phasor source").unwrap();
    assert!(exported.contains("AC 1 90\n"), "{exported}");
    let reimported = Netlist::from_spice(&exported).unwrap();
    let output = reimported.node("1").unwrap().label();
    let (real, imaginary) = split_complex(
        &reimported
            .netlist()
            .solve_probes(&[v(output)])
            .unwrap()
            .remove(0),
    )
    .expect("Gaussian-rational solution");
    eq(&real, &n(0));
    eq(&imaginary, &n(1));
}

#[test]
fn probe_scoped_solve_accepts_only_determined_singular_observables() {
    let supply = Component::VoltageSource(g(1), n(1));
    let redundant = circuit([("V1", supply.clone()), ("V2", supply)]);
    eq(&redundant.solve_probes(&[v(1)]).unwrap()[0], &n(1));
    assert!(matches!(
        redundant.solve_probes(&[Probe::Current(&sym("V1"))]),
        Err(CircuitError::NonUniqueProbe)
    ));
    assert!(matches!(
        redundant.solve(),
        Err(CircuitError::Matrix(SymbolicMatrixError::Underdetermined))
    ));

    let floating = circuit([
        ("I1", Component::CurrentSource(p(0, 1), n(1))),
        ("R", Component::Resistor(p(1, 2), n(1))),
        ("I2", Component::CurrentSource(p(2, 0), n(1))),
    ]);
    eq(
        &floating.solve_probes(&[Probe::Voltage(p(1, 2))]).unwrap()[0],
        &n(1),
    );
    assert!(matches!(
        floating.solve_probes(&[v(1)]),
        Err(CircuitError::NonUniqueProbe)
    ));
}

#[test]
fn ideal_opamp_export_uses_exact_two_source_nullor_encoding() {
    let follower = circuit([
        ("V1", Component::VoltageSource(g(1), n(1))),
        (
            "O1",
            Component::IdealOpAmp {
                output: g(2),
                input: p(1, 2),
            },
        ),
    ]);
    eq(&follower.solve_probes(&[v(2)]).unwrap()[0], &n(1));
    let deck = follower.try_to_spice("follower").unwrap();
    assert_eq!(deck.lines().filter(|line| line.starts_with('E')).count(), 2);
    let reimported = Netlist::from_spice(&deck).unwrap();
    let output = reimported.node("2").unwrap().label();
    eq(
        &reimported.netlist().solve_probes(&[v(output)]).unwrap()[0],
        &n(1),
    );

    let (ri, rf) = (x("Ri"), x("Rf"));
    let inverting = circuit([
        ("V", Component::VoltageSource(g(1), n(4))),
        ("Ri", Component::Resistor(p(1, 2), ri.clone())),
        ("Rf", Component::Resistor(p(2, 3), rf.clone())),
        (
            "A",
            Component::IdealOpAmp {
                output: g(3),
                input: p(0, 2),
            },
        ),
    ]);
    let expected = inverting.solve_probes(&[v(3)]).unwrap()[0].clone();
    eq(&expected, &prod([n(-4), rf, inverse(ri)]));
    let deck = inverting.try_to_spice("inverting").unwrap();
    let reimported = Netlist::from_spice(&deck).unwrap();
    let output = reimported.node("3").unwrap().label();
    eq(
        &reimported.netlist().solve_probes(&[v(output)]).unwrap()[0],
        &expected,
    );

    let collision = circuit([
        (
            "E1",
            Component::Vcvs {
                output: g(1),
                control: g(2),
                gain: n(2),
            },
        ),
        ("V", Component::VoltageSource(g(2), n(1))),
        (
            "O",
            Component::IdealOpAmp {
                output: g(3),
                input: p(2, 3),
            },
        ),
    ]);
    let deck = collision.try_to_spice("name collision").unwrap();
    assert_eq!(deck.lines().filter(|line| line.starts_with('E')).count(), 3);
    assert!(deck.contains("E2 ") && deck.contains("E3 "), "{deck}");
    let restored = Netlist::from_spice(&deck).unwrap();
    let output = restored.node("3").unwrap().label();
    eq(
        &restored.netlist().solve_probes(&[v(output)]).unwrap()[0],
        &n(1),
    );

    let opamp_control = circuit([
        ("V", Component::VoltageSource(g(1), n(1))),
        (
            "A",
            Component::IdealOpAmp {
                output: g(2),
                input: p(1, 2),
            },
        ),
        (
            "F",
            Component::Cccs {
                output: g(3),
                control: sym("A"),
                gain: n(1),
            },
        ),
    ]);
    assert!(matches!(
        opamp_control.try_to_spice("op-amp control"),
        Err(SpiceError::Unrepresentable(_))
    ));

    let floating_output = circuit([
        ("V1", Component::VoltageSource(g(1), n(1))),
        ("R2", Component::Resistor(g(2), n(1))),
        ("Rf", Component::Resistor(p(3, 2), n(1))),
        (
            "O",
            Component::IdealOpAmp {
                output: p(3, 2),
                input: p(1, 3),
            },
        ),
    ]);
    eq(&floating_output.solve_probes(&[v(3)]).unwrap()[0], &n(1));
    let deck = floating_output.try_to_spice("floating output").unwrap();
    let reimported = Netlist::from_spice(&deck).unwrap();
    let output = reimported.node("3").unwrap().label();
    eq(
        &reimported.netlist().solve_probes(&[v(output)]).unwrap()[0],
        &n(1),
    );
}

#[test]
fn complex_parameters_and_non_quadrantal_phases_are_rejected() {
    assert!(matches!(
        Netlist::new(
            &sym("s"),
            [(sym("R"), Component::Resistor(g(1), imaginary_unit()),)],
        ),
        Err(CircuitError::NonRealParameter(_))
    ));
    assert!(matches!(
        Netlist::new(
            &sym("s"),
            [(
                sym("C"),
                Component::Capacitor {
                    port: g(1),
                    capacitance: n(1),
                    initial_voltage: imaginary_unit(),
                },
            )],
        ),
        Err(CircuitError::NonRealParameter(_))
    ));
    assert!(matches!(
        Netlist::from_spice("V1 1 0 AC 1 45"),
        Err(SpiceError::Syntax { line: 1, .. })
    ));
    assert!(matches!(
        Netlist::from_spice("V1 1 0 AC 1 90 extra"),
        Err(SpiceError::Syntax { line: 1, .. })
    ));
}

fn spice_transfer(deck: &SpiceNetlist, source: &str, output: &str) -> Expr {
    deck.netlist()
        .transfer_function(
            deck.source(source).unwrap(),
            v(deck.node(output).unwrap().label()),
        )
        .unwrap()
}

fn circuit<const N: usize>(branches: [(&str, Component); N]) -> Netlist {
    Netlist::new(
        &sym("s"),
        branches.map(|(name, branch)| (sym(name), branch)),
    )
    .unwrap()
}

fn eq(actual: &Expr, expected: &Expr) {
    assert_eq!(
        rational(actual),
        rational(expected),
        "{actual} != {expected}"
    );
}

fn rational(expression: &Expr) -> RationalFunction {
    RationalFunction::from_expr_algebraic(expression).unwrap()
}

fn g(node: u32) -> Port {
    Port::grounded(Node::new(node))
}

fn p(positive: u32, negative: u32) -> Port {
    Port::new(Node::new(positive), Node::new(negative))
}

fn capacitor(port: Port, capacitance: Expr) -> Component {
    Component::Capacitor {
        port,
        capacitance,
        initial_voltage: n(0),
    }
}

fn inductor(port: Port, inductance: Expr) -> Component {
    Component::Inductor {
        port,
        inductance,
        initial_current: n(0),
    }
}

fn v(node: u32) -> Probe<'static> {
    Probe::Voltage(g(node))
}

fn sym(name: &str) -> Symbol {
    Symbol::new(name)
}

fn x(name: &str) -> Expr {
    Expr::symbol(name)
}

fn n(value: i32) -> Expr {
    Expr::integer(value)
}

fn sum<const N: usize>(terms: [Expr; N]) -> Expr {
    Expr::add(terms)
}

fn prod<const N: usize>(terms: [Expr; N]) -> Expr {
    Expr::mul(terms)
}

fn pow(base: Expr, exponent: i32) -> Expr {
    Expr::pow(base, exponent).unwrap()
}

fn inverse(expr: Expr) -> Expr {
    pow(expr, -1)
}
