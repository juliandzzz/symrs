import pytest
from symrs import E, circuits


def test_rc_mna_transfer_impedance_and_bode_sensitivity():
    netlist = circuits.Netlist(
        [
            ("V", circuits.Component.voltage_source((1, 0), 2)),
            ("R", circuits.Component.resistor((1, 2), "resistance")),
            ("C", circuits.Component.capacitor((2, 0), 1)),
        ]
    )
    output = circuits.Probe.voltage(2)
    laplace = {E("s"): 1, E("resistance"): 1}
    voltage, current = netlist.solve([output, circuits.Probe.current("R")])
    assert voltage.eval_f64(laplace) == pytest.approx(1)
    assert current.eval_f64(laplace) == pytest.approx(1)
    assert netlist.transfer_function("V", output).eval_f64(laplace) == pytest.approx(0.5)
    assert netlist.port_impedance((2, 0)).eval_f64(laplace) == pytest.approx(0.5)
    magnitude, phase = netlist.bode_sensitivity("V", output, "omega", "resistance")
    point = {E("omega"): 1, E("resistance"): 1}
    assert magnitude.eval_f64(point) == pytest.approx(-0.5)
    assert phase.eval_f64(point) == pytest.approx(-0.5)


def test_controlled_source_and_ideal_opamp_mna():
    netlist = circuits.Netlist(
        [
            ("V", circuits.Component.voltage_source((1, 0), 3)),
            ("E", circuits.Component.vcvs((2, 0), (1, 0), 2)),
            ("op", circuits.Component.ideal_opamp((3, 0), (2, 3))),
            ("L", circuits.Component.inductor((3, 0), 1)),
        ]
    )
    assert netlist.transfer_function("V", circuits.Probe.voltage(3)).eval_f64(
        {E("s"): 1}
    ) == pytest.approx(2)
