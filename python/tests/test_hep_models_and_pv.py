"""Behavioural tests for the M4/M5 HEP bindings."""

from __future__ import annotations

from fractions import Fraction

import pytest
import symrs
import symrs.hep as hep
from symrs import E, S


def equivalent(left, right) -> bool:
    """True when two exact expressions agree after SymPy simplification."""
    sympy = pytest.importorskip("sympy")
    if isinstance(left, symrs.Expr):
        left = symrs.to_sympy(left.without_conditions())
    if isinstance(right, symrs.Expr):
        right = symrs.to_sympy(right.without_conditions())
    return sympy.simplify(left - sympy.sympify(right)) == 0


MERCEDES = """
digraph Mercedes {
    B -> A [id=0, particle="phi", lmb_id=0];
    A -> C [id=1, particle="phi", lmb_id=1];
    C -> B [id=2, particle="phi", lmb_id=2];
    D -> B [id=3, particle="phi"];
    A -> D [id=4, particle="phi"];
    C -> D [id=5, particle="phi"];
}
"""


def test_empty_graph_and_dot_import() -> None:
    empty = hep.FeynmanGraph()
    assert (empty.vertex_count(), empty.internal_edge_count()) == (0, 0)

    graph = hep.FeynmanGraph.from_dot(MERCEDES)
    assert (
        graph.vertex_count(),
        graph.internal_edge_count(),
        graph.external_leg_count(),
        graph.loop_number(),
    ) == (4, 6, 0, 3)
    assert graph.is_connected()
    assert graph.is_one_particle_irreducible()
    assert not graph.has_tadpole()
    assert graph.symmetry_factor() == 24

    with pytest.raises(ValueError, match="invalid DOT"):
        hep.FeynmanGraph.from_dot("digraph Broken { A -> }")


@pytest.mark.parametrize(
    ("constructor", "args", "counts", "legs"),
    [
        ("crossed_double_box", (), (6, 7, 2), 4),
        ("massless_planar_triangle", (E("s"),), (5, 6, 2), 3),
        ("massive_box", (E("m2"),), (4, 4, 1), 4),
    ],
)
def test_new_topology_constructors(constructor, args, counts, legs) -> None:
    graph = getattr(hep.FeynmanGraph, constructor)(*args)
    assert (graph.vertex_count(), graph.internal_edge_count(), graph.loop_number()) == counts
    assert graph.external_leg_count() == legs
    assert graph.is_connected()
    assert graph.is_one_particle_irreducible()


def test_external_gram_conventions() -> None:
    s, t = E("s"), E("t")
    bubble = hep.FeynmanGraph.massless_bubble(s)
    assert bubble.external_gram() == [[s]]

    box = hep.FeynmanGraph.massless_box(s, t)
    assert box.external_gram([s, t]) == [
        [0, s / 2, t / 2],
        [s / 2, 0, -s / 2 - t / 2],
        [t / 2, -s / 2 - t / 2, 0],
    ]

    with pytest.raises(ValueError, match="exactly two"):
        box.external_gram([s])


def test_graph_to_ibp_family_and_line_counts() -> None:
    s = E("s")
    bubble = hep.FeynmanGraph.massless_bubble(s)
    family = bubble.to_ibp_family(bubble.external_gram())
    assert family is not None
    assert (family.loop_count, family.external_count, family.line_count) == (1, 1, 2)
    assert family.dimension == "d"

    triangle = hep.FeynmanGraph.massless_planar_triangle(E("s"))
    triangle_family = triangle.to_ibp_family(triangle.external_gram())
    assert triangle_family is not None
    assert (triangle_family.loop_count, triangle_family.line_count) == (2, 7)

    t = E("t")
    for graph in (
        hep.FeynmanGraph.planar_double_box(s, t),
        hep.FeynmanGraph.crossed_double_box(),
    ):
        gram = graph.external_gram([s, t])
        family = graph.to_ibp_family(gram)
        assert family is not None
        assert (family.loop_count, family.external_count, family.line_count) == (2, 3, 9)


def test_scaleless_graph_short_circuits() -> None:
    tadpole = hep.FeynmanGraph.tadpole(0)
    assert tadpole.to_ibp_family(tadpole.external_gram()) is None
    reduction = tadpole.reduce_graph_integral(tadpole.external_gram(), [1])
    assert reduction == {(1,): {}}


def test_graph_reduction_matches_ibp_recursion() -> None:
    s, d = S("s"), S("D")
    graph = hep.FeynmanGraph.massless_bubble(1 / s)
    reduction = graph.reduce_graph_integral(
        graph.external_gram(), [2, 1], dimension="D", r_max=1, s_max=0
    )
    master, dotted = (1, 1), (2, 1)
    assert set(reduction) == {dotted}
    assert set(reduction[dotted]) == {master}
    assert equivalent(reduction[dotted][master], s * (3 - d))


def test_graph_family_rejects_bad_topologies() -> None:
    with pytest.raises(ValueError, match="connected graph"):
        hep.FeynmanGraph().to_ibp_family([])
    tree = hep.FeynmanGraph.from_edges(2, [(0, 1, 0)], [])
    with pytest.raises(ValueError, match="at least one loop"):
        tree.to_ibp_family([])
    triangle = hep.FeynmanGraph.massless_triangle(E("s"))
    with pytest.raises(ValueError):
        triangle.to_ibp_family([])


def test_propagator_completion_reaches_graph_family() -> None:
    s = E("s")
    graph = hep.FeynmanGraph.massless_sunrise(s)
    completion = [hep.Propagator.massless([1, 0], [1])]
    family = graph.to_ibp_family(graph.external_gram(), completion)
    assert family is not None
    assert (family.loop_count, family.line_count) == (2, 5)

    massive = hep.Propagator([1, 0], [0], 3)
    assert repr(massive).startswith("Propagator")
    with pytest.raises(ValueError, match="Propagator"):
        graph.to_ibp_family(graph.external_gram(), [(1, 0, 1)])


@pytest.mark.parametrize(
    "name",
    ["phi3", "phi_3_4", "qed", "qcd", "standard_model"],
)
def test_builtin_model_json_roundtrip(name) -> None:
    model = getattr(hep.Model, name)()
    text = model.to_json()
    assert text.endswith("\n")
    assert model.to_json() == text
    decoded = hep.Model.from_json(text)
    assert decoded.to_json() == text
    assert decoded.name == model.name
    assert repr(model) == f'Model("{model.name}")'


def test_model_json_rejects_malformed_documents() -> None:
    with pytest.raises(ValueError, match="model JSON"):
        hep.Model.from_json("{}")


def test_diagram_generation_counts_and_weights() -> None:
    qed = hep.Process(hep.Model.qed(), ["e-", "e+"], ["mu-", "mu+"])
    assert qed.incoming == ["e-", "e+"]
    assert qed.outgoing == ["mu-", "mu+"]
    assert len(qed.generate_diagrams()) == 1

    qcd = hep.Process(hep.Model.qcd(), ["g", "g"], ["g", "g"])
    assert len(qcd.generate_diagrams()) == 4

    phi_tree = hep.Process(hep.Model.phi3(), ["phi", "phi"], ["phi", "phi"])
    tree = phi_tree.generate_diagrams()
    assert len(tree) == 3
    assert all(diagram.graph.loop_number() == 0 for diagram in tree)
    assert all(diagram.weight == Fraction(1) for diagram in tree)
    assert isinstance(tree[0].graph, hep.FeynmanGraph)

    phi_loops = hep.Process(hep.Model.phi3(), ["phi"], ["phi"])
    loops = phi_loops.generate_diagrams(2)
    assert len(loops) == 10
    assert sum(diagram.graph.has_tadpole() for diagram in loops) == 6
    for diagram in loops:
        assert diagram.graph.loop_number() == 2
        assert isinstance(diagram.weight, Fraction)
        assert diagram.weight == Fraction(1, diagram.graph.symmetry_factor())


def test_tree_amplitude_squared_phi3_matches_channels() -> None:
    s, t, u = S("s", "t", "u")
    m2 = S("m_phi") ** 2
    process = hep.Process(hep.Model.phi3(), ["phi", "phi"], ["phi", "phi"])
    amplitude = hep.tree_amplitude_squared(process, dimension=4)
    g3 = S("g_3")
    expected = g3**4 * (1 / (s - m2) + 1 / (t - m2) + 1 / (u - m2)) ** 2
    assert equivalent(amplitude, expected)


def test_kinematics_flux_for_massless_and_massive_states() -> None:
    s = S("s")
    massless = hep.Kinematics()
    assert equivalent(massless.flux("p1", "p2") ** 2, 4 * s**2)

    m2 = S("m2")
    massive = hep.Kinematics([m2, m2, m2, m2])
    flux = massive.flux(hep.Momentum("p1"), "p2")
    assert equivalent(flux**2, 4 * (s**2 - 4 * s * m2**2))


def test_tensor_reducer_vacuum_projection() -> None:
    d = S("d")
    k = hep.Momentum("k")
    rank_two = hep.Tensor.momentum(k, "mu") * hep.Tensor.momentum(k, "nu")
    reduced = hep.TensorReducer(d, ["k"]).reduce(rank_two)
    with pytest.raises(ValueError, match="free indices"):
        reduced.scalar_value()

    metric = hep.Tensor.metric("mu", "nu", "down")
    scalar = (reduced * metric).contract().scalar_value()
    assert equivalent(scalar, k.dot(k))

    unchanged = hep.TensorReducer(d, ["k"]).reduce(metric)
    assert unchanged == metric

    four = hep.TensorReducer(4, [k]).reduce(rank_two)
    four_scalar = (four * hep.Tensor.metric("mu", "nu", "down")).contract().scalar_value()
    assert equivalent(four_scalar, k.dot(k))


def test_tensor_reducer_external_basis_and_rejections() -> None:
    d = S("d")
    k, p = hep.Momentum("k"), hep.Momentum("p")
    rank_two = hep.Tensor.momentum(k, "mu") * hep.Tensor.momentum(k, "nu")
    reducer = hep.TensorReducer(d, ["k"]).with_external_momenta(["p"])
    projected = reducer.reduce(rank_two)
    probe = hep.Tensor.momentum(p, "mu", "down") * hep.Tensor.momentum(p, "nu", "down")
    actual = (projected * probe).contract().scalar_value()
    assert equivalent(actual, k.dot(p) ** 2)

    with pytest.raises(ValueError, match="also integrated"):
        hep.TensorReducer(d, ["k"]).with_external_momenta(["k"]).reduce(rank_two)

    rank_five = hep.Tensor.momentum("k", "m0")
    for label in ("m1", "m2", "m3", "m4"):
        rank_five = rank_five * hep.Tensor.momentum("k", label)
    assert hep.TensorReducer(d, [k]).reduce(rank_five).is_zero()

    loop = hep.Momentum("l")
    mixed = hep.Tensor.momentum(k, "mu") * hep.Tensor.momentum(loop, "nu")
    projected_mixed = hep.TensorReducer(d, [k, loop]).reduce(mixed)
    trace = (projected_mixed * hep.Tensor.metric("mu", "nu", "down")).contract()
    assert equivalent(trace.scalar_value(), k.dot(loop))

    with pytest.raises(ValueError, match="Lorentz index"):
        hep.Tensor.momentum("k", hep.Index("spinor", "alpha"))


def test_python_facade_exposes_every_new_name() -> None:
    for name in (
        "GeneratedDiagram",
        "Model",
        "Process",
        "Propagator",
        "TensorReducer",
        "tree_amplitude_squared",
    ):
        assert name in hep.__all__
        assert getattr(hep, name) is not None
