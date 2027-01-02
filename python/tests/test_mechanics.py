from fractions import Fraction
from math import pi

import pytest
from symrs import E, Expr
from symrs import mechanics as m


def test_lagrangian_euler_lagrange_manipulator_and_hamiltonian():
    system = m.LagrangianSystem("dq**2 - 3*q**2", [("q", E("dq"), "ddq")], "t")
    assert system.euler_lagrange([0]) == [E("2*ddq + 6*q")]
    mass, coriolis, gravity = system.manipulator_equations()
    assert (mass, coriolis, gravity) == ([[E(2)]], [[E(0)]], [[E("6*q")]])
    h = system.hamiltonian(["p"])
    assert isinstance(h, Expr)
    assert h.eval_f64({E("p"): 4, E("q"): 2}) == pytest.approx(16)


def test_legendre_transform_returns_a_hamiltonian_and_ordered_canonical_rates():
    system = m.LagrangianSystem.from_lagrangian(
        "dq1**2 + dq2**2 - 3*q1**2 - 5*q2**2",
        [("q1", "dq1", "ddq1"), ("q2", "dq2", "ddq2")],
        "t",
    )
    momenta = ["p1", E("p2")]

    hamiltonian = system.to_hamiltonian(momenta)

    assert isinstance(hamiltonian, m.HamiltonianSystem)
    energy = hamiltonian.hamiltonian()
    assert energy == system.hamiltonian(momenta)
    phase_point = {"q1": 1, "q2": 2, "p1": 1, "p2": 3}
    assert energy.subs(phase_point).as_rational() == Fraction(51, 2)
    rates = [
        [rate.subs(phase_point).as_rational() for rate in row] for row in hamiltonian.equations()
    ]
    assert rates == [[Fraction(1, 2)], [Fraction(3, 2)], [-6], [-20]]
    with pytest.raises(ValueError, match="canonical momenta: expected 2 entries, got 1"):
        system.to_hamiltonian(["p1"])


def test_kane_and_newton_euler_for_single_prismatic_joint():
    inertia = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    body = m.KaneBody(2, inertia, ("u", 0, 0), (0, 0, 0), (0, 0, 0), ("f", 0, 0))
    equations = m.kane_equations(["q"], ["u"], [("u", "du")], [body], "t")
    assert equations.active == [E("f")]
    assert equations.inertia == [E("-2*du")]
    assert equations.residuals == [E("f - 2*du")]

    axis = m.ScrewAxis.prismatic((1, 0, 0))
    link = m.SerialLink(axis, m.RigidTransform.identity(), 2, (0, 0, 0), inertia)
    effort = m.newton_euler_inverse_dynamics([link], [0], [0], ["a"], (0, 0, 0))
    assert effort == [E("2*a")]


def test_quaternion_and_product_of_exponentials_jacobians():
    rotation = m.UnitQuaternion(1, (0, 0, 0)).rotation()
    home = m.RigidTransform(rotation, (0, 2, 0))
    chain = m.KinematicChain([m.ScrewAxis.prismatic((1, 0, 0))], home)
    assert chain.forward(["q"]).apply_point((0, 0, 0)) == [E("q"), E(2), E(0)]
    expected = [[E(i)] for i in (0, 0, 0, 1, 0, 0)]
    assert chain.spatial_jacobian([0]) == expected
    assert chain.body_jacobian([0]) == expected


def test_kinematic_chain_from_joints_uses_the_home_pose():
    axes = [m.ScrewAxis.prismatic((1, 0, 0)), m.ScrewAxis.prismatic((0, 0, 1))]
    home = m.RigidTransform(m.Rotation.identity(), (0, 2, 0))

    chain = m.KinematicChain.from_joints(axes, home)

    assert chain.forward([3, 5]).apply_point((0, 0, 0)) == [E(3), E(2), E(5)]


def test_planar_inverse_kinematics_and_reachability():
    for result in (m.planar_2r_ik((1, 1), (1, 1)), m.planar_3r_ik((2, 1, 0), (1, 1, 1))):
        assert [angle.eval_f64({}) for angle in result[:2]] == pytest.approx([0, pi / 2])
    with pytest.raises(ValueError):
        m.planar_2r_ik((3, 0), (1, 1))


def test_spherical_wrist_recovers_zyz_angles():
    rotation = m.Rotation.from_matrix([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    angles = m.spherical_wrist_ik(rotation)
    assert [angle.eval_f64({}) for angle in angles] == pytest.approx([0, pi / 2, 0])


def test_blt_blocks_and_cartesian_pendulum_index_reduction():
    graph = m.IncidenceGraph(2, 2, [(0, 0), (1, 0), (1, 1)])
    assert graph.maximum_matching() == [(0, 0), (1, 1)]
    assert [block.evaluation_order for block in m.blt_decompose(graph).blocks] == [
        [(0, 0)],
        [(1, 1)],
    ]

    reduced = m.pantelides_reduce(
        ["ddx + lambda*x", "ddy + lambda*y + g", "x**2 + y**2 - l**2"],
        [["x", "dx", "ddx"], ["y", "dy", "ddy"], ["lambda"]],
        E("t"),
    )
    assert (reduced.structural_index, reduced.reduced_index) == (3, 1)
    consistency = reduced.consistency_residuals(2)
    assert consistency is not None
    assert consistency[0] == E("x**2 + y**2 - l**2")
    assert consistency[1] == E("2*x*dx + 2*y*dy")
    assert reduced.consistency_residuals(0) == []
    assert len(reduced.residuals) == 3
