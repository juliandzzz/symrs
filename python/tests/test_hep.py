"""Behavioural tests for the exact HEP bindings."""

from __future__ import annotations

import math
from fractions import Fraction

import pytest
import symrs
import symrs.hep as hep
from symrs import E, S


def equivalent(left, right) -> bool:
    """True when two expressions agree after SymPy simplification."""
    sympy = pytest.importorskip("sympy")
    if isinstance(right, symrs.Expr):
        right = symrs.to_sympy(right)
    difference = symrs.to_sympy(left) - sympy.sympify(right)
    return sympy.simplify(difference) == 0


def test_dirac_trace_normalization_and_odd_traces() -> None:
    assert hep.dirac_trace([]).to_expr() == 4
    assert hep.dirac_trace(["mu"]).to_expr() == 0
    assert equivalent(
        hep.dirac_trace(["mu", "nu"]).to_expr(), 4 * hep.metric_tensor("mu", "nu").to_expr()
    )


def test_dirac_four_gamma_trace_is_the_textbook_combination() -> None:
    trace = hep.dirac_trace(["mu", "nu", "rho", "sigma"]).to_expr()
    def metric(left, right):
        return hep.metric_tensor(left, right).to_expr()
    expected = 4 * (
        metric("mu", "nu") * metric("rho", "sigma")
        - metric("mu", "rho") * metric("nu", "sigma")
        + metric("mu", "sigma") * metric("nu", "rho")
    )
    assert equivalent(trace, expected)


def test_dirac_trace_with_slashed_momenta_and_symbolic_dimension() -> None:
    trace = hep.dirac_trace([("slash", "p1"), "mu", ("slash", "p2"), "nu"])
    assert trace.to_expr() is not None
    two_momentum = hep.dirac_trace([("slash", "p1"), ("slash", "p2")]).contract().to_expr()
    dot = hep.Momentum("p1").dot(hep.Momentum("p2"))
    assert equivalent(two_momentum, 4 * dot)


def test_dirac_trace_dimension_argument() -> None:
    four = hep.dirac_trace(["mu", "nu"], dimension=4).contract().to_expr()
    symbolic = hep.dirac_trace(["mu", "nu"]).contract().to_expr()
    assert four == symbolic


def test_kinematics_mandelstam_reduction() -> None:
    kinematics = hep.Kinematics()
    s, t, u = S("s", "t", "u")
    assert kinematics.s == s
    assert kinematics.t == t
    assert kinematics.u == u
    assert equivalent(kinematics.mandelstam_relation(), s + t + u)
    momentum = hep.Momentum("p1")
    other = hep.Momentum("p2")
    assert equivalent(kinematics.reduce(momentum.dot(other)), s / 2)
    assert equivalent(kinematics.dot("p1", "p3"), -t / 2)
    assert equivalent(kinematics.dot("p1", "p4"), -u / 2)


def test_massive_kinematics_keeps_masses() -> None:
    m2 = symrs.Symbol("m2")
    kinematics = hep.Kinematics([m2, m2, m2, m2])
    assert kinematics.masses[0] == m2
    reduced = kinematics.reduce(hep.Momentum("p1").dot(hep.Momentum("p2")))
    assert equivalent(reduced, (kinematics.s - 2 * m2**2) / 2)


def test_qed_electron_positron_to_muon_pair_amplitude() -> None:
    left = hep.dirac_trace(
        [("gamma", "mu", "up"), ("slash", "p1"), ("gamma", "nu", "up"), ("slash", "p2")],
        dimension=4,
    )
    right = hep.dirac_trace(
        [("gamma", "mu", "down"), ("slash", "p3"), ("gamma", "nu", "down"), ("slash", "p4")],
        dimension=4,
    )
    amplitude = (left * right).contract().scalar_value()
    kinematics = hep.Kinematics()
    reduced = kinematics.reduce(amplitude)
    s, t, u = S("s", "t", "u")
    assert equivalent(reduced, 8 * (t**2 + u**2))
    assert reduced.eval_f64({s: -5.0, t: -3.0, u: 8.0}) == pytest.approx(8 * (9 + 64))


def test_qed_amplitude_keeps_the_symbolic_dimension() -> None:
    left = hep.dirac_trace(
        [("gamma", "mu", "up"), ("slash", "p1"), ("gamma", "nu", "up"), ("slash", "p2")]
    )
    right = hep.dirac_trace(
        [("gamma", "mu", "down"), ("slash", "p3"), ("gamma", "nu", "down"), ("slash", "p4")]
    )
    amplitude = (left * right).contract().scalar_value()
    reduced = hep.Kinematics().reduce(amplitude)
    d = S("d")
    assert d in reduced.free_symbols()
    t, u = S("t", "u")
    assert equivalent(reduced.replace(d, 4), 8 * (t**2 + u**2))


def test_su_n_color_traces_at_three_colors() -> None:
    nc = symrs.Symbol("Nc")
    assert hep.t_f() == symrs.rational(1, 2)
    assert equivalent(hep.c_f(), (nc**2 - 1) / (2 * nc))
    assert equivalent(hep.c_a(), nc)

    trace_two = hep.Color.trace(["a", "b"]).contract().to_expr()
    expected = symrs.rational(1, 2) * hep.Color.delta("adjoint", "a", "b").to_expr()
    assert equivalent(trace_two, expected)

    squared = (
        hep.Color.structure_constant("a", "b", "c")
        * hep.Color.structure_constant("a", "b", "c")
    )
    assert equivalent(squared.contract().scalar_value(), nc * (nc**2 - 1))

    alternating = hep.Color.trace(["a", "b", "a", "b"]).contract().scalar_value()
    assert equivalent(alternating.replace(nc, 3), symrs.rational(-2, 3))

    nested = hep.Color.trace(["a", "b", "b", "a"]).contract().scalar_value()
    assert equivalent(nested.replace(nc, 3), symrs.rational(16, 3))


def test_color_generator_trace_is_the_fundamental_normalization() -> None:
    nc = symrs.Symbol("Nc")
    generator = hep.Color.generator("a", "i", "j")
    product = generator * hep.Color.generator("a", "j", "i")
    assert equivalent(product.contract().scalar_value(), hep.t_f() * (nc**2 - 1))


def test_one_loop_massless_bubble_reduction() -> None:
    family = hep.IntegralFamily.massless_bubble(E("s"))
    assert family.loop_count == 1
    assert family.dimension == "d"
    targets = [(2, 1), (1, 1)]
    reductions = family.reduce(targets, r_max=3, s_max=0, modular=False)
    assert set(reductions) == {(2, 1), (1, 1)}
    assert reductions[(1, 1)] == {(1, 1): symrs.integer(1)}
    coefficient = reductions[(2, 1)][(1, 1)]
    s, d = S("s", "d")
    assert equivalent(coefficient, (3 - d) / s)


def test_two_loop_massless_sunrise_reduction() -> None:
    s, d = S("s", "d")
    family = hep.IntegralFamily.massless_sunrise(s)
    assert family.loop_count == 2
    targets = [(2, 1, 1, 0, 0), (1, 1, 1, 0, 0)]
    symbolic = family.reduce(targets, r_max=2, s_max=1, modular=True)
    reductions = family.reduce(
        targets, r_max=2, s_max=1, modular=True, specialization={"s": 1}
    )
    master_id = (1, 1, 1, 0, 0)
    assert reductions[master_id] == {master_id: symrs.integer(1)}
    coefficient = reductions[(2, 1, 1, 0, 0)][master_id]
    expected = -(d - 3) * (3 * d - 8) / (d - 4)
    assert equivalent(coefficient, expected)
    assert symbolic[master_id] == {master_id: symrs.integer(1)}
    assert equivalent(symbolic[targets[0]][master_id], expected / s)


def test_massive_tadpole_reduction_matches_the_recursion() -> None:
    m2 = symrs.Symbol("m2")
    family = hep.IntegralFamily.massive_tadpole(m2)
    reductions = family.reduce([(2,), (1,)], r_max=4, s_max=0, modular=False)
    d = S("d")
    assert reductions[(1,)][(1,)] == symrs.integer(1)
    assert equivalent(reductions[(2,)][(1,)], (d - 2) / (2 * m2))


def test_reduction_specialization_is_configurable() -> None:
    family = hep.IntegralFamily.massless_sunrise(E("s"))
    reductions = family.reduce(
        [(1, 1, 1, 0, 0)],
        r_max=2,
        s_max=1,
        modular=True,
        specialization={"s": Fraction(7, 5)},
    )
    assert reductions[(1, 1, 1, 0, 0)] == {(1, 1, 1, 0, 0): symrs.integer(1)}


@pytest.mark.parametrize(
    ("constructor", "args", "counts", "symmetry"),
    [
        ("tadpole", (2,), (1, 1, 1), 2),
        ("massless_bubble", (3,), (2, 2, 1), 2),
        ("equal_mass_bubble", (3, 2), (2, 2, 1), 2),
        ("massless_triangle", (3,), (3, 3, 1), 1),
        ("massless_box", (3, 4), (4, 4, 1), 1),
        ("massless_sunrise", (3,), (2, 3, 2), 6),
        ("massive_sunrise", (3, 2), (2, 3, 2), 6),
        ("massive_kite", (3, 2), (4, 5, 2), 2),
        ("planar_double_box", (3, 4), (6, 7, 2), 1),
    ],
)
def test_graph_topology(constructor, args, counts, symmetry) -> None:
    graph = getattr(hep.FeynmanGraph, constructor)(*args)
    assert (graph.vertex_count(), graph.internal_edge_count(), graph.loop_number()) == counts
    assert graph.is_connected()
    assert graph.is_one_particle_irreducible()
    assert graph.symmetry_factor() == symmetry


def test_custom_graph_isomorphism_and_routing() -> None:
    s, m = S("s", "m2")
    graph = hep.FeynmanGraph.equal_mass_bubble(s, m)
    relabeled = hep.FeynmanGraph.from_edges(
        2, [(0, 1, m), (1, 0, m)], [(1, "p1", s), (0, "p2", s)]
    )
    assert graph.is_isomorphic(relabeled)
    assert not graph.is_isomorphic(hep.FeynmanGraph.massless_bubble(s))
    assert graph.route_propagators() == [([1], [0], m), ([1], [1], m)]
    assert hep.FeynmanGraph.tadpole(m).route_propagators() == [([1], [], m)]

    with pytest.raises(ValueError, match="vertex 2 does not exist"):
        hep.FeynmanGraph.from_edges(2, [(0, 2, 0)], [])
    bridge = hep.FeynmanGraph.from_edges(2, [(0, 1, 0)], [])
    assert bridge.is_connected()
    assert not bridge.is_one_particle_irreducible()
    disconnected = hep.FeynmanGraph.from_edges(2, [], [])
    assert not disconnected.is_connected()
    with pytest.raises(ValueError, match="connected graph"):
        disconnected.route_propagators()


def test_graph_symmetry_factor_is_an_unbounded_python_integer() -> None:
    graph = hep.FeynmanGraph.from_edges(1, [(0, 0, 0)] * 18, [])
    assert graph.symmetry_factor() == 2**18 * math.factorial(18)


def test_custom_four_point_cut_invariants_accept_either_side() -> None:
    s, t = S("s", "t")
    edges = [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 0, 0)]
    legs = [(1, "p1", 0), (2, "p2", 0), (0, "p3", 0), (3, "p4", 0)]
    custom = hep.FeynmanGraph.from_edges(
        4, edges, legs, {("p4", "p3"): s, ("p2", "p4"): t}
    )
    box = hep.FeynmanGraph.massless_box(s, t)
    a, b, c, d = box.symanzik().parameters
    assert equivalent(custom.symanzik().f, -s * a * c - t * b * d)
    assert custom.symanzik().f == box.symanzik().f
    with pytest.raises(ValueError, match="missing cut invariant"):
        hep.FeynmanGraph.from_edges(4, edges, legs).symanzik()


def test_kite_symanzik_polynomials() -> None:
    s, m = S("s", "m2")
    polynomials = hep.FeynmanGraph.massive_kite(s, m).symanzik()
    assert isinstance(polynomials, hep.SymanzikPolynomials)
    a, b, c, d, e = polynomials.parameters
    assert [a, b, c, d, e] == list(S("x1", "x2", "x3", "x4", "x5"))
    u = (a + d) * (b + c) + e * (a + b + c + d)
    cut = e * (a + b) * (c + d) + c * d * (a + b) + a * b * (c + d)
    assert equivalent(polynomials.u, u)
    assert equivalent(polynomials.f, m * u * (a + b + c + d + e) - s * cut)


def test_double_box_symanzik_polynomials() -> None:
    s, t = S("s", "t")
    polynomials = hep.FeynmanGraph.planar_double_box(s, t).symanzik()
    a, b, c, d, e, f, g = polynomials.parameters
    left, right = a + e + f, b + c + d
    u = left * right + g * (left + right)
    s_cut = b * d * (left + g) + a * e * (right + g) + g * (b * e + a * d)
    assert equivalent(polynomials.u, u)
    assert equivalent(polynomials.f, -s * s_cut - t * c * f * g)


@pytest.mark.parametrize("constructor", ["tadpole", "massless_bubble", "massless_sunrise"])
def test_lee_pomeransky_scalelessness(constructor) -> None:
    graph = getattr(hep.FeynmanGraph, constructor)
    assert graph(0).symanzik().is_scaleless()
    assert not graph(S("scale")).symanzik().is_scaleless()


def test_massless_box_ibp_thread_determinism() -> None:
    s, t = Fraction(7, 5), Fraction(11, 7)
    box = hep.IntegralFamily.massless_box(S("s"), S("t"))
    master, dotted, t_bubble = (1, 1, 1, 1), (2, 1, 1, 1), (0, 1, 0, 1)
    assert (box.loop_count, box.line_count) == (1, 4)
    serial = box.reduce([master, dotted], r_max=1, s_max=0, specialization={"s": s, "t": t}, threads=1)
    parallel = box.reduce([master, dotted], r_max=1, s_max=0, specialization={"s": s, "t": t}, threads=2)
    assert serial == parallel
    assert parallel[master] == {master: symrs.integer(1)}
    assert set(parallel[dotted]) == {master, t_bubble}
    d = S("d")
    assert equivalent(parallel[dotted][master], (5 - d) / s)
    assert equivalent(parallel[dotted][t_bubble], 4 * (d - 3) * (d - 5) / ((d - 6) * s * t**2))


def test_massive_kite_ibp_thread_determinism() -> None:
    s, m = Fraction(7, 5), Fraction(2, 3)
    family = hep.IntegralFamily.massive_kite(s, m)
    assert (family.loop_count, family.line_count) == (2, 5)
    kite, dotted = (1, 1, 1, 1, 1), (2, 1, 1, 1, 1)
    tadpoles, dotted_tadpoles = (1, 0, 0, 1, 0), (2, 0, 0, 1, 0)
    targets = [kite, dotted, dotted_tadpoles]
    serial = family.reduce(targets, r_max=1, s_max=0, threads=1)
    parallel = family.reduce(targets, r_max=1, s_max=0, threads=2)
    assert serial == parallel
    d = S("d")
    assert parallel[kite] == {kite: symrs.integer(1)}
    assert equivalent(parallel[dotted][kite], (s - 3 * m) * (d - 4) / (2 * m * (s - 2 * m)))
    assert set(parallel[dotted_tadpoles]) == {tadpoles}
    assert equivalent(parallel[dotted_tadpoles][tadpoles], (d - 2) / (2 * m))


def test_crossed_double_box_and_massive_box_optional_kinematics_symanzik() -> None:
    s, t, m2 = S("s", "t", "m2")
    cdb = hep.FeynmanGraph.crossed_double_box(s, t).symanzik()
    assert len(cdb.parameters) == 7
    assert not cdb.is_scaleless()
    mbox = hep.FeynmanGraph.massive_box(m2, s, t).symanzik()
    assert len(mbox.parameters) == 4
    assert not mbox.is_scaleless()


def test_integral_family_from_propagators_with_symbolic_coefficients_and_completion() -> None:
    s = symrs.Symbol("s")
    u = symrs.Symbol("u")
    bubble = hep.IntegralFamily.from_propagators(
        1,
        [[s]],
        [hep.Propagator([1], [0], 1), hep.Propagator([1], [-1], 1)],
    )
    preset = hep.IntegralFamily.equal_mass_bubble(1, s)
    assert bubble.reduce([(2, 1)], r_max=3, s_max=0) == preset.reduce([(2, 1)], r_max=3, s_max=0)

    # Three-loop family with symbolic u-dependent external coefficients and 8 physical + 4 ISP lines
    three_loop = hep.IntegralFamily.from_propagators(
        3,
        [[0, s / 2], [s / 2, 0]],
        [
            hep.Propagator([1, 0, 0], [0, 0], 0),
            hep.Propagator([0, 1, 0], [1 - u, 0], 0),
            hep.Propagator([1, 1, 0], [0, 0], 0),
            hep.Propagator([1, 1, 0], [0, 1], 0),
            hep.Propagator([0, 0, 1], [0, 0], 0),
            hep.Propagator([0, 1, 1], [-u, 1], 0),
            hep.Propagator([0, 0, 1], [-1, 1], 0),
            hep.Propagator([1, 0, -1], [u, 0], 0),
        ],
        completion=[
            hep.Propagator([0, 0, 1], [1, 0], 0),
            hep.Propagator([1, 0, 0], [u, 0], 0),
            hep.Propagator([0, 1, 1], [0, 0], 0),
            hep.Propagator([0, 1, 0], [0, 0], 0),
        ],
        dimension="d",
    )
    assert (three_loop.loop_count, three_loop.external_count, three_loop.line_count) == (3, 2, 12)
    assert three_loop.dimension == "d"
    fam_yaml, kin_yaml = bubble.to_kira_yaml("custom_bubble")
    assert "custom_bubble" in fam_yaml and "kinematics" in kin_yaml
    with pytest.raises(ValueError, match="constant coefficients"):
        three_loop.to_kira_yaml("canon_3l")

    with pytest.raises(ValueError):
        hep.IntegralFamily.from_propagators(1, [[1, 0], [2, 1]], [hep.Propagator([1], [0, 0], 0)])
