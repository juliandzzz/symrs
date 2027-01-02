"""Exact robotics and linear circuit interchange through the Python facades."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest
from symrs import E, trigsimp
from symrs import circuits as c
from symrs import mechanics as m

RR_URDF = """<?xml version="1.0"?>
<robot name="planar-rr">
  <link name="base"/>
  <link name="first">
    <inertial>
      <origin xyz="0.5 0 0"/>
      <mass value="3"/>
      <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
    </inertial>
  </link>
  <link name="second">
    <inertial>
      <origin xyz="7.5e-1 0 0"/>
      <mass value="2"/>
      <inertia ixx="0.2" ixy="0" ixz="0" iyy="0.2" iyz="0" izz="0.2"/>
    </inertial>
  </link>
  <link name="tool"/>
  <joint name="elbow" type="continuous">
    <parent link="first"/><child link="second"/>
    <axis xyz="0 0 1"/><origin xyz="2 0 0"/>
  </joint>
  <joint name="shoulder" type="revolute">
    <parent link="base"/><child link="first"/>
    <axis xyz="0 0 1"/><limit lower="-3.14" upper="3.14" effort="10" velocity="1"/>
  </joint>
  <joint name="tool_mount" type="fixed">
    <parent link="second"/><child link="tool"/><origin xyz="1.5 0 0"/>
  </joint>
</robot>
"""

RC_SPICE = """RC low-pass
* Exact time constant of 1 millisecond.
.PARAM Rbase = 2k Cbase=500n
Vin In 0 DC 1
R1 in OUT {Rbase}
C1 out GND
+ Cbase ; continuing across physical lines
.END
"""


@pytest.fixture
def rr_chain() -> m.UrdfSerialChain:
    return m.UrdfModel.from_xml(RR_URDF).to_serial_chain()


def test_urdf_file_and_exact_planar_forward_kinematics(tmp_path: Path) -> None:
    path = tmp_path / "robot.urdf"
    path.write_text(RR_URDF, encoding="utf-8")
    robot = m.UrdfModel.from_file(path)
    assert robot.name == "planar-rr"
    limits = robot.joint_limits("shoulder")
    assert limits is not None
    assert limits.position == (Fraction(-157, 50), Fraction(157, 50))
    assert limits.max_effort == Fraction(10)
    assert limits.max_velocity == Fraction(1)
    chain = robot.to_serial_chain()
    assert chain.coordinate_names == ["shoulder", "elbow"]

    position = chain.forward_kinematics(["q1", "q2"]).apply_point((0, 0, 0))
    expected = [
        E("2*cos(q1) + 3/2*(cos(q1)*cos(q2) - sin(q1)*sin(q2))"),
        E("2*sin(q1) + 3/2*(sin(q1)*cos(q2) + cos(q1)*sin(q2))"),
        E(0),
    ]
    assert len(position) == len(expected)
    for actual, ref in zip(position, expected):
        assert trigsimp((actual - ref).expand()).is_zero()
    assert chain.jacobian([0, 0]) == [
        [E(0), E(0)],
        [E(0), E(0)],
        [E(1), E(1)],
        [E(0), E(0)],
        [E("7/2"), E("3/2")],
        [E(0), E(0)],
    ]


def test_urdf_euler_lagrange_mass_matrix_matches_planar_rr(rr_chain: m.UrdfSerialChain) -> None:
    system = rr_chain.lagrangian_system([("q1", "dq1", "ddq1"), ("q2", "dq2", "ddq2")])
    mass, _, gravity = system.manipulator_equations()
    expected = [
        [E("407/40 + 6*cos(q2)"), E("53/40 + 3*cos(q2)")],
        [E("53/40 + 3*cos(q2)"), E("53/40")],
    ]
    assert [len(row) for row in mass] == [2, 2]
    for actual_row, ref_row in zip(mass, expected):
        for actual, ref in zip(actual_row, ref_row):
            assert trigsimp((actual - ref).expand()).is_zero()
    assert gravity == [[E(0)], [E(0)]]

    efforts = rr_chain.inverse_dynamics([0, 0], [0, 0], ["ddq1", "ddq2"])
    expected_efforts = [E("647/40*ddq1 + 173/40*ddq2"), E("173/40*ddq1 + 53/40*ddq2")]
    assert [effort.expand() for effort in efforts] == expected_efforts
    residuals = system.euler_lagrange([0, 0])
    rest = {"q1": 0, "q2": 0, "dq1": 0, "dq2": 0}
    assert [res.subs(rest).expand().simplify() for res in residuals] == expected_efforts


def test_urdf_rejects_mismatched_xml_tags() -> None:
    with pytest.raises(ValueError):
        m.UrdfModel.from_xml('<robot name="invalid"><link name="base"></robot>')


def test_spice_rc_metadata_and_named_round_trip() -> None:
    deck = c.Netlist.from_spice(RC_SPICE)
    assert deck.title == "RC low-pass"
    assert deck.laplace == "s"
    assert deck.params == {"rbase": E(2000), "cbase": E("1/2000000")}
    assert deck.node("0") == deck.node("gnd") == 0
    assert deck.node_name(deck.node("OUT")) == "OUT"
    assert deck.source("VIN") == "Vin"
    with pytest.raises(KeyError):
        deck.node("absent")

    round_trip = c.Netlist.from_spice(deck.to_spice())
    assert round_trip.params == deck.params
    for parsed in (deck, round_trip):
        actual = parsed.netlist.transfer_function(
            parsed.source("vin"), c.Probe.voltage(parsed.node("out"))
        )
        assert (actual - E("1000/(1000+s)")).cancel().is_zero()


@pytest.mark.parametrize(
    ("netlist", "transfer"),
    [
        (
            "RLC band-pass\nVin in 0 AC 1\nL1 in center 2\nC1 center out 0.25\nR1 out 0 10\n.end",
            "5*s/(s**2+5*s+2)",
        ),
        (
            "Inverting op-amp\nVin in 0 1\nRin in n 1k\nRf out n 2k\nEamp out 0 0 n 1Meg\n.end",
            "-2000000/1000003",
        ),
        ("Transconductance amplifier\nVin in 0 1\nG1 out 0 in 0 3m\nRload out 0 2k\n.end", "-6"),
    ],
)
def test_spice_compiled_circuit_round_trip_preserves_exact_transfer(
    netlist: str, transfer: str
) -> None:
    deck = c.Netlist.from_spice(netlist)
    circuit = deck.netlist
    output = deck.node("out")
    compiled = c.Netlist.from_spice(circuit.to_spice("Exported circuit"))
    assert compiled.title == "Exported circuit"
    actual = circuit.transfer_function(deck.source("vin"), c.Probe.voltage(output))
    imported = compiled.netlist.transfer_function(
        compiled.source("vin"), c.Probe.voltage(compiled.node(str(output)))
    )
    assert (actual - E(transfer)).cancel().is_zero()
    assert (imported - E(transfer)).cancel().is_zero()


def test_spice_symbolic_parameter_gives_bode_sensitivity() -> None:
    deck = c.Netlist.from_spice(
        "Symbolic RC\nVin in 0 1\n.param resistance={Rs}\nR1 in out resistance\nC1 out 0 1m\n.end"
    )
    magnitude, phase = deck.netlist.bode_sensitivity(
        deck.source("vin"), c.Probe.voltage(deck.node("out")), "omega", "Rs"
    )
    assert magnitude.subs({"omega": 1000, "Rs": 1}).as_rational() == Fraction(-1, 2)
    assert phase.subs({"omega": 1000, "Rs": 1}).as_rational() == Fraction(-1, 2)


def test_spice_rejects_unsupported_element() -> None:
    with pytest.raises(ValueError):
        c.Netlist.from_spice("Unsupported diode\nD1 in 0 diode_model\n.end")


def test_spice_export_roundtrips_an_ideal_opamp_via_two_vcvs() -> None:
    circuit = c.Netlist([
        ("V1", c.Component.voltage_source((1, 0), "Vin")),
        ("A1", c.Component.ideal_opamp((2, 0), (1, 2))),
    ])
    spice = circuit.to_spice("Voltage follower")
    roundtrip = c.Netlist.from_spice(spice)
    v2 = roundtrip.netlist.solve([c.Probe.voltage(roundtrip.node("2"))])[0]
    assert (v2 - E("Vin")).cancel().is_zero()
