"""Exact identities and numerical benchmarks for the advanced HEP bindings."""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import reduce
from itertools import product
from operator import mul
from typing import Literal

import pytest
from symrs import E, Expr, I, S, Symbol, _symrs, groebner, hep, rational


def test_hep_facade_matches_the_extension() -> None:
    public = sorted(name for name in dir(_symrs.hep) if not name.startswith("_"))
    assert hep.__all__ == public
    assert all(getattr(hep, name) is getattr(_symrs.hep, name) for name in public)


@pytest.mark.parametrize("scheme", ["four_dim", "ndr", "larin", "bmhv"])
def test_chiral_va_trace_in_four_dimensions(scheme) -> None:
    p, q = map(hep.Momentum, ["p", "q"])
    component = hep.Tensor.momentum
    symmetric = 2 * (
        component(p, "mu") * component(q, "nu")
        + component(p, "nu") * component(q, "mu")
        + (-p.dot(q)) * hep.Tensor.metric("mu", "nu")
    )
    a, b = map(hep.Index.lorentz4, ["a", "b"])
    antisymmetric = (
        (2 * I)
        * hep.Tensor.levi_civita([a, "mu", b, "nu"])
        * component(p, hep.Index.lorentz4("a", "down"))
        * component(q, hep.Index.lorentz4("b", "down"))
    )
    trace = hep.dirac_trace(["proj_l", p, "mu", q, "nu"], dimension=4, scheme=scheme)
    expected = (symmetric + antisymmetric).contract().to_expr()
    assert (trace.contract().to_expr() - expected).expand() == 0
    assert hep.dirac_trace_with_scheme(["gamma5", "gamma5"], scheme, 4).scalar_value() == 4


def test_gamma5_dimensional_prescriptions() -> None:
    eps = Symbol("eps")
    physical = [hep.Index.lorentz4(label) for label in ("a", "b", "c", "d")]
    axial = ["gamma5", *physical]
    base = -4 * I * hep.Tensor.levi_civita(physical).to_expr()
    assert hep.dirac_trace_with_scheme(axial, "four_dim").to_expr() == base
    with pytest.raises(ValueError, match="gamma5"):
        hep.dirac_trace(axial, dimension=4)
    with pytest.raises(ValueError, match="ambiguous NDR trace"):
        hep.dirac_trace_with_scheme(axial, "ndr")

    lower = ("gamma", "r", "down")
    ndr = hep.dirac_trace_with_scheme(["gamma5", "r", "gamma5", lower], "ndr")
    assert ndr.contract().scalar_value() == -4 * S("d")

    sandwich = ["r", "gamma5", lower, *physical]
    larin = hep.dirac_trace_with_scheme(sandwich, "larin", 4 - 2 * eps).contract().to_expr()
    bmhv = hep.dirac_trace_with_scheme(sandwich, "bmhv", 4 - 2 * eps).contract().to_expr()
    assert (larin + 4 * base).expand() == 0
    assert (bmhv - larin + 2 * eps * base).expand() == 0

    evanescent = hep.Index.lorentz_eps("r")
    evanescent_lower = hep.Index.lorentz_eps("r", "down")
    trace = hep.dirac_trace_with_scheme([evanescent, "gamma5", evanescent_lower, *physical], "bmhv")
    assert (trace.contract().to_expr() - (S("d") - 4) * base).expand() == 0


def test_levi_civita_and_schouten_in_the_physical_subspace() -> None:
    labels = ["a", "b", "c", "d", "e"]
    upper = [hep.Index.lorentz4(label) for label in labels]
    lower = [hep.Index.lorentz4(label, "down") for label in labels]
    epsilon = hep.Tensor.levi_civita
    assert upper[0].space == "lorentz4"
    evanescent = hep.Index.lorentz_eps("a")
    assert evanescent.space == "lorentz_eps"
    assert epsilon([evanescent, *upper[1:4]]).is_zero()
    assert (epsilon(upper[:4]) * epsilon(lower[:4])).contract().scalar_value() == -24

    sectors: list[tuple[Literal["lorentz4", "lorentz_eps"], int | Expr]] = [
        ("lorentz4", 4),
        ("lorentz_eps", S("d") - 4),
    ]
    for sector, dim in sectors:
        metric = hep.Tensor.projected_metric(sector, (sector, "mu"), (sector, "mu", "down"))
        assert metric.contract().scalar_value() == dim
    assert hep.Tensor.projected_momentum("lorentz_eps", "p", upper[0]).is_zero()

    pseudoscalar = hep.Tensor.levi_civita_momenta(["p", "q", "r", "s"])
    swapped = hep.Tensor.levi_civita_momenta(["q", "p", "r", "s"])
    assert not pseudoscalar.is_zero()
    assert (pseudoscalar + swapped).contract().is_zero()
    assert hep.Tensor.levi_civita_momenta(["p", "q", "r", "p"]).is_zero()

    # The Schouten rewrite replaces g(a,x) epsilon(b,c,d,e); tracing x against a gives 4 epsilon.
    schouten = hep.Tensor.schouten(upper, lower[0]).contract()
    assert schouten.to_expr() == 4 * epsilon(upper[1:]).to_expr()


@pytest.mark.parametrize(
    ("constructor", "n", "dim_adj", "c_f", "c_a"),
    [
        (hep.GaugeGroup.su, 4, 15, Fraction(15, 8), 4),
        (hep.GaugeGroup.so, 6, 15, Fraction(5, 4), 2),
        (hep.GaugeGroup.sp, 4, 10, Fraction(5, 4), 3),
    ],
)
def test_classical_gauge_group_casimirs_and_color_contractions(
    constructor, n, dim_adj, c_f, c_a
) -> None:
    group = constructor(n)
    assert (group.dim_fund(), group.dim_adj(), group.c_f(), group.c_a()) == (n, dim_adj, c_f, c_a)
    assert group.t_f() == Fraction(1, 2)
    assert group.c_f() * group.dim_fund() == group.t_f() * group.dim_adj()

    generators = hep.Color.generator("a", "i", "j") * hep.Color.generator("a", "j", "i")
    assert generators.contract_with_group(group).scalar_value() == Fraction(dim_adj, 2)
    f_abc = hep.Color.structure_constant("a", "b", "c")
    assert (f_abc * f_abc).contract_with_group(group).scalar_value() == c_a * dim_adj


def test_rank_one_lie_algebra_isomorphisms_respect_trace_normalization() -> None:
    su2, so3, sp2 = hep.GaugeGroup.su(2), hep.GaugeGroup.so(3), hep.GaugeGroup.sp(2)
    assert su2.dim_adj() == so3.dim_adj() == sp2.dim_adj() == 3
    assert su2.c_a() == sp2.c_a() == 4 * so3.c_a()
    assert su2.c_f() == sp2.c_f() == Fraction(3, 4)
    assert so3.c_f() == so3.c_a()  # The defining SO(3) representation is its adjoint.


@pytest.mark.parametrize(("leg_count", "basis_count"), [(3, 0), (4, 2), (5, 5), (6, 9)])
def test_multi_point_on_shell_and_momentum_conservation(leg_count, basis_count) -> None:
    masses = list(range(leg_count))
    signs = [-1, -1, *([1] * (leg_count - 2))]
    momenta = [hep.Momentum(f"q{i}") for i in range(leg_count)]
    kinematics = hep.MultiPointKinematics(masses, signs=signs, momenta=momenta)
    assert len(kinematics.basis()) == basis_count
    assert kinematics.mass_squares == masses
    assert [p.name for p in kinematics.momenta] == [p.name for p in momenta]
    assert kinematics.signs == signs
    for i, p in enumerate(momenta):
        assert kinematics.dot_indexed(i, i) == masses[i]
        assert kinematics.reduce(p.dot(p)) == masses[i]
        conservation = sum(
            (sign * kinematics.dot(p, q) for sign, q in zip(signs, momenta, strict=True)),
            E(0),
        )
        assert conservation.expand() == 0
    cross = kinematics.invariant(0, 2)
    assert (cross - (masses[0] + masses[2] - 2 * kinematics.dot_indexed(0, 2))).expand() == 0


def test_five_point_cyclic_basis_and_gram_matrix() -> None:
    kinematics = hep.MultiPointKinematics([0] * 5)
    s12 = Symbol("s12")
    assert kinematics.basis() == [
        ((0, 1), s12),
        ((1, 2), S("s23")),
        ((2, 3), S("s34")),
        ((3, 4), S("s45")),
        ((4, 0), S("s51")),
    ]
    assert kinematics.gram_matrix([0, 1]) == [[0, s12 / 2], [s12 / 2, 0]]
    assert kinematics.gram_determinant([0, 1]) == -(s12**2) / 4
    assert kinematics.gram_determinant(list(range(5))) == 0
    assert kinematics.check_gram_4d({}) == "satisfied"


def test_six_point_gram_distinguishes_rank_four_and_five() -> None:
    momenta = [
        (2, 0, 0, 0),
        (0, 1, 0, 0),
        (0, 0, 1, 0),
        (0, 0, 0, 1),
        (3, 0, 1, 1),
        (-5, -1, -2, -2),
    ]

    def dot(i, j):
        p, q = momenta[i], momenta[j]
        return p[0] * q[0] - sum(a * b for a, b in zip(p[1:], q[1:], strict=True))

    masses = [dot(i, i) for i in range(6)]
    physical = hep.MultiPointKinematics(masses)
    assert physical.check_gram_4d({}) == "unresolved"
    point = {var: masses[i] + masses[j] + 2 * dot(i, j) for (i, j), var in physical.basis()}
    subset = list(range(5))
    gram = physical.gram_matrix(subset)
    assert [[v.replace_multiple(point.items()) for v in row] for row in gram] == [
        [dot(i, j) for j in subset] for i in subset
    ]
    assert physical.gram_determinant(subset).replace_multiple(point.items()) == 0
    assert physical.check_gram_4d(point) == "satisfied"

    # Five mutually orthogonal Euclidean unit vectors and their negative sum require rank five.
    rank_five = hep.MultiPointKinematics([1, 1, 1, 1, 1, 5])
    nonphysical = {var: 2 for _, var in rank_five.basis()}
    assert rank_five.gram_determinant(subset).replace_multiple(nonphysical.items()) == 1
    assert rank_five.check_gram_4d(nonphysical) == "violated"


@pytest.mark.parametrize("rank", [5, 6])
def test_high_rank_tensor_reduction_reproduces_complete_contractions(rank) -> None:
    k, p = map(hep.Momentum, ["k", "p"])
    d = S("d")
    labels = [f"mu{i}" for i in range(rank)]
    component = hep.Tensor.momentum
    numerator = reduce(mul, (component(k, label) for label in labels))
    reducer = hep.TensorReducer(d, [k]).with_external_gram([p], [[2]])
    assert reducer.gram_determinant() == 2
    projected = reducer.reduce(numerator)
    for contractions in range(rank // 2 + 1):
        probes = [
            hep.Tensor.metric(labels[i], labels[i + 1], "down")
            for i in range(0, 2 * contractions, 2)
        ]
        probes.extend(component(p, label, "down") for label in labels[2 * contractions :])
        actual = (projected * reduce(mul, probes)).contract().scalar_value().replace(p.dot(p), 2)
        expected = k.dot(k) ** contractions * k.dot(p) ** (rank - 2 * contractions)
        # Projection coefficients are rational in d; compare on their nonsingular domain.
        assert (actual - expected).cancel().without_conditions() == 0


def test_two_loop_rank_four_reduction_preserves_independent_index_pairings() -> None:
    k, ell = map(hep.Momentum, ["k", "l"])
    indices = ["a", "b", "c", "d"]
    numerator = reduce(
        mul, (hep.Tensor.momentum(p, i) for p, i in zip([k, k, ell, ell], indices, strict=True))
    )
    reducer = hep.TensorReducer(S("d"), [k, ell])
    projected = reducer.reduce(numerator)
    for pairing, expected in [("abcd", k.dot(k) * ell.dot(ell)), ("acbd", k.dot(ell) ** 2)]:
        a, b, c, d = pairing
        probe = hep.Tensor.metric(a, b, "down") * hep.Tensor.metric(c, d, "down")
        actual = (projected * probe).contract().scalar_value()
        assert (actual - expected).cancel().without_conditions() == 0


def test_dimension_shifted_pv_reduces_a_singular_gram_without_poles() -> None:
    k, p = map(hep.Momentum, ["k", "p"])
    component = hep.Tensor.momentum
    reducer = hep.TensorReducer(S("d"), [k]).with_external_gram([p], [[0]])
    numerator = component(k, "mu") * component(k, "nu")
    assert reducer.gram_determinant() == 0
    with pytest.raises(ValueError, match="singular"):
        reducer.reduce(numerator)
    terms = reducer.reduce_dimension_shifted(numerator, [None, p], [2, 3])
    by_shift = {
        term.dimension_shift: (term.propagator_powers, term.tensor.to_expr()) for term in terms
    }
    metric = hep.Tensor.metric("mu", "nu").to_expr()
    vector = (component(p, "mu") * component(p, "nu")).to_expr()
    assert by_shift == {2: ([2, 3], -metric / 2), 4: ([2, 5], 12 * vector)}


_HEP_ADVANCED_SPINORS = (
    ((13, 0), (-13, 0)),
    ((0, 13), (0, -13)),
    ((5, 12), (5, 12)),
    ((-12, 5), (-12, 5)),
)


@pytest.fixture(scope="module")
def hep_advanced_ufo_qed() -> hep.UfoModel:
    return hep.Model.from_ufo_sources(
        "two_flavor_qed",
        {
            "particles.py": (
                'a = Particle(name="photon", antiname="photon", pdg_code=22, spin=3, color=1, mass=0)\n'
                'e = Particle(name="e-", antiname="e+", pdg_code=11, spin=2, color=1, mass=0)\n'
                'm = Particle(name="mu-", antiname="mu+", pdg_code=13, spin=2, color=1, mass=0)\n'
                "ep = e.anti()\n"
                "mp = m.anti()\n"
            ),
            "parameters.py": 'ee = Parameter(name="ee", nature="external", type="real", value=0.3)',
            "lorentz.py": 'J = Lorentz(name="J", spins=[2,2,3], structure="Gamma(3,2,1)")',
            "couplings.py": 'G = Coupling(name="G", value="complex(0,1)*ee", order={"QED":1})',
            "vertices.py": (
                "from . import particles as P\n"
                "from .lorentz import J\n"
                "from .couplings import G\n"
                'Electron = Vertex(name="Electron", particles=[P.ep,P.e,P.a], color=["1"], lorentz=[J], couplings={(0,0):G})\n'
                'Muon = Vertex(name="Muon", particles=[P.mp,P.m,P.a], color=["1"], lorentz=[J], couplings={(0,0):G})'
            ),
        },
    )


def _hep_advanced_assert_event(
    point: hep.PhaseSpacePoint, energy: float, masses: list[float]
) -> None:
    momenta = point.momenta
    assert [p.mass_squared() for p in momenta] == pytest.approx([m**2 for m in masses], abs=1e-12)
    assert sum(p.energy for p in momenta) == pytest.approx(energy, rel=1e-13)
    assert [sum(axis) for axis in zip(*(p.spatial for p in momenta), strict=True)] == pytest.approx(
        [0.0, 0.0, 0.0], abs=1e-12
    )


def _hep_advanced_two_body_volume(s: float, a: float, b: float) -> float:
    return math.sqrt((s - (a + b) ** 2) * (s - (a - b) ** 2)) / (8 * math.pi * s)


@pytest.mark.parametrize("bracket", [hep.AngleBracket, hep.SquareBracket])
def test_hep_advanced_bracket_straightens_schouten(
    bracket: type[hep.AngleBracket] | type[hep.SquareBracket],
) -> None:
    assert (bracket(0, 1) + bracket(1, 0)).is_zero()
    assert bracket(2, 2).as_polynomial().is_zero()
    oriented = bracket(3, 0)
    assert oriented.legs == (3, 0)
    assert oriented.conjugate().legs == (0, 3)
    assert oriented.conjugate().conjugate().legs == oriented.legs

    independent = bracket(0, 1) * bracket(2, 3)
    crossing = bracket(0, 2) * bracket(1, 3)
    nested = bracket(0, 3) * bracket(1, 2)
    assert not independent.is_zero()
    assert not crossing.is_zero()
    assert (crossing - independent - nested).is_zero()


def test_hep_advanced_mixed_brackets_reduce_momentum_conservation() -> None:
    angle, square = hep.AngleBracket, hep.SquareBracket
    a, b = angle(0, 2), square(2, 3)
    assert type(a.conjugate()) is square
    assert type(b.conjugate()) is angle
    polynomial = a * b
    ((coefficient, angles, squares),) = (Fraction(3, 7) * polynomial).terms()
    assert (coefficient, [v.legs for v in angles], [v.legs for v in squares]) == (
        Fraction(3, 7),
        [(0, 2)],
        [(2, 3)],
    )
    legs = [0, 1, 2, 3]
    chain = hep.angle_square_chain(0, legs, 3)
    assert (chain - polynomial - angle(0, 1) * square(1, 3)).is_zero()
    assert not chain.is_zero()
    assert chain.reduce_momentum_conservation(legs, 2).is_zero()
    assert (polynomial.reduce_momentum_conservation(legs, 2) + angle(0, 1) * square(1, 3)).is_zero()


def test_hep_advanced_rational_spinors_and_parke_taylor() -> None:
    point = hep.SpinorKinematics.from_spinors_rational(_HEP_ADVANCED_SPINORS)
    assert (point.field, point.prime) == ("rational", None)
    assert point.legs == list(_HEP_ADVANCED_SPINORS)
    momenta = [point.momentum(leg) for leg in range(4)]
    assert momenta[2] == ((25, 60), (60, 144))
    assert [sum(p[i][j] for p in momenta) for i, j in product(range(2), repeat=2)] == [0] * 4
    assert (point.mandelstam(0, 1), point.mandelstam(0, 2), point.mandelstam(0, 3)) == (
        169**2,
        -((13 * 12) ** 2),
        -((13 * 5) ** 2),
    )
    assert point.evaluate_polynomial(hep.angle_square_chain(0, [0, 1, 2, 3], 3)) == 0
    weighted_channel = hep.BracketPolynomial(Fraction(3, 7)) * hep.mandelstam_bracket(0, 2)
    assert point.evaluate_polynomial(weighted_channel) == Fraction(-3 * 156**2, 7)

    order = [0, 1, 2, 3]
    formula = hep.parke_taylor(order, [0, 2])
    assert [bracket.legs for bracket in formula.denominator] == [(0, 1), (0, 3), (1, 2), (2, 3)]
    assert (formula.numerator + hep.AngleBracket(0, 2) ** 4).is_zero()
    analytic = Fraction(156**4, 169**2 * 65**2)
    assert point.evaluate_parke_taylor_reduced(formula) == analytic
    assert hep.gluon_amplitude(point, order, [-1, 1, -1, 1]) == analytic
    assert hep.gluon_amplitude(point, order, [1, 1, 1, 1]) == 0


def test_hep_advanced_complex_little_group_phase_and_gluon_amplitude() -> None:
    spinors: list[tuple[tuple[int | complex, int | complex], tuple[int | complex, int | complex]]] = list(_HEP_ADVANCED_SPINORS)
    # The opposite phases leave the momentum unchanged but transform each chiral bracket.
    spinors[2] = ((5j, 12j), (-5j, -12j))
    point = hep.SpinorKinematics.from_spinors_complex(spinors)
    assert (point.field, point.prime) == ("complex", None)
    assert point.angle(0, 2) == 156j
    assert point.square(2, 0) == 156j
    assert point.momentum(2) == ((25, 60), (60, 144))
    assert point.mandelstam(0, 2) == -(156**2)

    order = [0, 1, 2, 3]
    formula = hep.parke_taylor(order, [0, 2])
    phased = -(156**4) / (169**2 * 65**2)
    assert point.evaluate_parke_taylor(formula) == pytest.approx(1j * phased, rel=1e-13)
    assert hep.gluon_amplitude(point, order, ["-", "+", "-", "+"]) == pytest.approx(
        phased, rel=1e-13
    )


def test_hep_advanced_modular_quark_line_matches_mhv_in_two_gauges() -> None:
    prime = 101
    point = hep.SpinorKinematics.from_spinors_modular(prime, _HEP_ADVANCED_SPINORS)
    assert (point.field, point.prime) == ("modular", prime)
    assert point.angle(0, 2) == 156 % prime
    assert point.square(2, 0) == -156 % prime
    assert point.mandelstam(0, 2) == -(156**2) % prime
    assert point.evaluate_polynomial(hep.angle_square_chain(0, [0, 1, 2, 3], 3)) == 0

    order = [0, 1, 2, 3]
    helicities = [-1, -1, 1, 1]
    first = [((1, 1), (1, 2))] * 4
    second = [((1, 3), (1, -1))] * 4
    inverse_denominator = pow(169**2 * 65**2, -1, prime)
    gluon = (169**4 * inverse_denominator) % prime
    quark = (-156 * 169**3 * inverse_denominator) % prime
    assert hep.gluon_gauge_invariant(point, order, helicities, first, second, tolerance=0.0)
    for references in (first, second):
        assert hep.gluon_amplitude(point, order, helicities, references) == gluon
        assert hep.quark_gluon_amplitude(point, order, helicities, references) == quark


@pytest.mark.parametrize("colors", [2, 3])
def test_hep_advanced_ddm_helicity_sum_matches_covariant_gg_tree(colors: int) -> None:
    point = hep.SpinorKinematics.from_spinors_complex(_HEP_ADVANCED_SPINORS)
    metric = hep.DdmColorMetric(4, hep.GaugeGroup.su(colors))
    assert metric.orders() == [[0, 1, 2, 3], [0, 2, 1, 3]]
    diagonal = colors**2 * (colors**2 - 1)
    assert metric.entry(0, 0) == metric.entry(1, 1) == E(diagonal)
    assert metric.entry(0, 1) == metric.entry(1, 0) == E(diagonal // 2)

    process = hep.Process(hep.Model.qcd(), ["g", "g"], ["g", "g"])
    s, t, u, nc, g = S("s", "t", "u", "Nc", "g_s")
    ss, tt, uu = map(Fraction, (169**2, -((13 * 12) ** 2), -((13 * 5) ** 2)))
    covariant = hep.tree_amplitude_squared(process, dimension=4).subs(
        {s: ss, t: tt, u: uu, nc: colors, g: 1}
    )
    exact = 16 * diagonal * (3 - tt * uu / ss**2 - ss * uu / tt**2 - ss * tt / uu**2)
    assert covariant.as_rational() == exact
    helicity_sum = math.fsum(
        metric.gluon_squared(point, signs) for signs in product((-1, 1), repeat=4)
    )
    assert helicity_sum == pytest.approx(float(exact), rel=1e-12)


def test_hep_advanced_ufo_qed_import_yields_exact_muon_pair_tree(
    hep_advanced_ufo_qed: hep.UfoModel,
) -> None:
    imported = hep_advanced_ufo_qed
    assert imported.unsupported_vertices() == []
    assert imported.particles()["mp"]["pdg"] == -13
    process = hep.Process(imported.model, ["e-", "e+"], ["mu-", "mu+"])
    assert len(process.generate_diagrams(0)) == 1

    s, t, u, charge = S("s", "t", "u", "ee")
    actual = hep.tree_amplitude_squared(process, dimension=4)
    expected = 8 * charge**4 * (t**2 + u**2) / s**2
    assert (actual - expected).subs({u: -s - t}).cancel().without_conditions() == E(0)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_hep_advanced_massless_rambo_matches_phase_space_volume(n: int) -> None:
    energy = 7.0
    s = energy**2
    volume = s ** (n - 2) / (
        2 * (4 * math.pi) ** (2 * n - 3) * math.factorial(n - 1) * math.factorial(n - 2)
    )
    assert hep.massless_phase_space_volume(s, n) == pytest.approx(volume, rel=1e-14)
    rambo = hep.Rambo(energy, [0.0] * n)
    coordinates = [(k + 1) / (rambo.dimensions + 2) for k in range(rambo.dimensions)]
    points = rambo.generate_batch([coordinates, coordinates[::-1]])
    assert len(points) == 2
    assert points[0].momenta[0].spatial != points[1].momenta[0].spatial
    for point, inputs in zip(points, (coordinates, coordinates[::-1]), strict=True):
        _hep_advanced_assert_event(point, energy, [0.0] * n)
        assert point.weight == pytest.approx(volume, rel=1e-14)
        assert point.momenta[0].spatial == rambo.generate(inputs).momenta[0].spatial


def test_hep_advanced_massive_breit_wigner_maps_invariant_and_weight() -> None:
    energy, pole, width = 8.0, 2.5, 0.3
    masses = [0.25, 0.75, 1.0]
    channel = hep.BreitWignerChannel(energy, masses, (2, 0), pole, width)
    scale = pole * width
    low = math.atan(((masses[0] + masses[2]) ** 2 - pole**2) / scale)
    high = math.atan(((energy - masses[1]) ** 2 - pole**2) / scale)
    mass_coordinate = 0.37
    angle = low + (high - low) * mass_coordinate
    pair_s = pole**2 + scale * math.tan(angle)
    jacobian = (high - low) * scale / math.cos(angle) ** 2

    point = channel.generate([mass_coordinate, 0.17, 0.39, 0.71, 0.22])
    _hep_advanced_assert_event(point, energy, masses)
    p0, _, p2 = point.momenta
    assert (p2 + p0).mass_squared() == pytest.approx(pair_s, rel=1e-13)
    parent_volume = _hep_advanced_two_body_volume(energy**2, math.sqrt(pair_s), masses[1])
    decay_volume = _hep_advanced_two_body_volume(pair_s, masses[2], masses[0])
    assert point.weight == pytest.approx(
        jacobian * parent_volume * decay_volume / math.tau, rel=1e-13
    )


def test_hep_advanced_histogram_handles_signed_weights_and_edges() -> None:
    histogram = hep.Histogram1D([-1.0, 0.0, 1.0])
    assert not histogram.fill(-1.1, 100.0)
    assert not histogram.fill(1.1, 100.0)
    assert histogram.fill(-1.0, 3.0)
    assert histogram.fill(-0.25, -4.0)
    assert histogram.fill(0.0, 5.0)
    assert histogram.fill(1.0, 12.0)
    assert histogram.bins() == [(-1.0, 0.0, -1.0, 5.0), (0.0, 1.0, 17.0, 13.0)]


def test_hep_advanced_integrate_qed_total_and_angular_cross_sections(
    hep_advanced_ufo_qed: hep.UfoModel,
) -> None:
    energy, alpha = 9.0, 1 / 137
    process = hep.Process(hep_advanced_ufo_qed.model, ["e-", "e+"], ["mu-", "mu+"])
    spin_average = hep.tree_amplitude_squared(process, dimension=4) / 4
    s, t, u, charge = S("s", "t", "u", "ee")
    charge_value = math.sqrt(4 * math.pi * alpha)
    incoming = hep.FourMomentum(energy / 2, [0.0, 0.0, energy / 2])

    def squared_matrix_element(point: hep.PhaseSpacePoint) -> float:
        muon, antimuon = point.momenta
        return spin_average.eval_f64(
            {
                s: energy**2,
                t: -2 * incoming.dot(muon),
                u: -2 * incoming.dot(antimuon),
                charge: charge_value,
            }
        )

    def cosine(point: hep.PhaseSpacePoint) -> float:
        return 2 * point.momenta[0].spatial[2] / energy

    result = hep.integrate_cross_section(
        hep.Rambo(energy, [0.0, 0.0]),
        squared_matrix_element,
        samples=16384,
        seed=1729,
        observables=[([-1.0, -0.5, 0.0, 0.5, 1.0], cosine)],
    )
    exact = 4 * math.pi * alpha**2 / (3 * energy**2)
    assert 0 < result.standard_error < 0.005 * exact
    assert abs(result.value - exact) <= 5 * result.standard_error
    (angular,) = result.histograms
    bins = angular.bins()
    assert len(bins) == 4
    for lower, upper, weight, error in bins:
        expected_bin = exact * 3 / 8 * ((upper - lower) + (upper**3 - lower**3) / 3)
        assert 0 < error < 0.025 * expected_bin
        assert abs(weight - expected_bin) <= 5 * error
    assert math.fsum(weight for _, _, weight, _ in bins) == pytest.approx(result.value, rel=1e-14)


def test_sparse_modular_ibp_reconstructs_four_unassigned_variables() -> None:
    m1_sq, m2_sq, s, d = S("m1_sq", "m2_sq", "s", "d")
    graph = _advanced_loop_bubble(s, m1_sq, m2_sq)
    family = graph.to_ibp_family(graph.external_gram())
    assert family is not None
    assert family.discover_symmetries() == []
    target = (2, 1)
    options = hep.ReconstructionOptions(
        max_line_degree=12, max_samples_per_prime=5_000, max_primes=2, verification_probes=3
    )

    direct = family.reduce_result([target], bounds=(1, 0), modular=False)
    modular = family.reduce_result(
        [target], bounds=(1, 0), modular=True, primes=2, threads=2, reconstruction=options
    )

    # The two bubble IBPs have dot matrix [[2*m1_sq, c], [c, 2*m2_sq]].
    # Eliminate the other dot and use the single-scale tadpole recurrence on each pinch.
    c = m1_sq + m2_sq - s
    determinant = 4 * m1_sq * m2_sq - c**2
    expected = {
        (1, 0): c * (d - 2) / (2 * m1_sq * determinant),
        (0, 1): -(d - 2) / determinant,
        (1, 1): (2 * m2_sq - c) * (d - 3) / determinant,
    }
    assert direct.certification_kind == "exact"
    assert direct.is_exact_certified
    assert direct.verification_probes is None
    assert modular.certification_kind == "modular_probes"
    assert not modular.is_exact_certified
    assert modular.verification_probes == 3
    assert modular.masters == direct.masters
    assert set(modular.masters) == set(expected)
    assert modular.solutions == direct.solutions
    assert modular.solutions.keys() == {target}
    expansion = modular.solutions[target]
    assert expansion.keys() == expected.keys()
    actual_symbols = {
        symbol for coefficient in expansion.values() for symbol in coefficient.free_symbols()
    }
    assert actual_symbols == {m1_sq, m2_sq, s, d}
    for master, coefficient in expansion.items():
        # Compare over the rational function field; the direct check above includes domain guards.
        assert (
            coefficient.without_conditions().to_rational_polynomial()
            == expected[(master[0], master[1])].without_conditions().to_rational_polynomial()
        )


def test_ibp_rejects_seed_box_exceeding_seed_budget() -> None:
    family = hep.IntegralFamily.massless_bubble(S("s"))
    seeds = hep.SeedOptions(r_max=1, s_max=0, max_seeds=1)
    assert (seeds.r_max, seeds.s_max, seeds.max_seeds) == (1, 0, 1)
    with pytest.raises(ValueError, match="seed budget"):
        family.reduce_result([(2, 1)], bounds=(seeds.r_max, seeds.s_max), max_seeds=seeds.max_seeds)


def test_modular_ibp_rejects_prime_budget_smaller_than_requested_count() -> None:
    family = hep.IntegralFamily.massless_bubble(S("s"))
    options = hep.ReconstructionOptions(max_primes=1)
    with pytest.raises(ValueError, match="modular rational reconstruction failed"):
        family.reduce_result([(2, 1)], bounds=(1, 0), primes=2, reconstruction=options)


def test_ibp_bubble_routing_reflection_identifies_the_two_dots() -> None:
    s, d = S("s", "d")
    family = hep.IntegralFamily.massless_bubble(s)
    assert family.discover_symmetries() == [[1, 0]]

    targets = [(2, 1), (1, 2)]
    master = (1, 1)
    expected = {target: {master: (3 - d) / s} for target in targets}
    discovered = family.reduce_result(targets, bounds=(2, 0), modular=False)
    undiscovered = family.reduce_result(
        targets, bounds=(2, 0), modular=False, discover_symmetries=False
    )

    assert discovered.masters == undiscovered.masters == [master]
    assert discovered.solutions == undiscovered.solutions == expected


def test_syzygy_ibp_preserves_only_the_selected_power_and_reduces_the_dot() -> None:
    s, d = S("s", "d")
    family = hep.IntegralFamily.massless_bubble(s)
    seed, master = (2, 1), (1, 1)
    mask = 0b01
    generator = hep.SyzygyIbpGenerator(family, protected_mask=mask, max_degree=1)

    rows = generator.identities(seed)
    powers = {powers for row in rows for powers in row}
    assert generator.vector_fields_count > 0
    assert all(power1 <= seed[0] for power1, _ in powers)
    assert any(power2 > seed[1] for _, power2 in powers)

    result = family.reduce_result(
        [seed],
        bounds=(2, 0),
        modular=False,
        discover_symmetries=False,
        syzygy_mask=mask,
        syzygy_degree=1,
    )
    assert result.masters == [master]
    assert result.solutions == {seed: {master: (3 - d) / s}}


def test_baikov_bubble_determinant_and_full_cut() -> None:
    m_sq, s, d = S("m_sq", "s", "d")
    family = hep.IntegralFamily.equal_mass_bubble(m_sq, s)
    representation = hep.BaikovRepresentation.from_family(family)
    z1, z2 = representation.coordinates
    dot = (z2 - z1 - s) / 2

    assert representation.polynomial == (s * (z1 + m_sq) - dot**2).expand()
    assert representation.external_gram == s
    assert representation.inverse_jacobian == rational(1, 2)
    assert representation.polynomial_exponent == (d - 3) / 2
    assert representation.external_gram_exponent == (2 - d) / 2

    cut = representation.maximal_cut(0b11)
    assert isinstance(cut, hep.MaximalCut)
    assert cut.sector == 0b11
    assert cut.active_coordinates == [z1, z2]
    assert cut.remaining_coordinates == []
    assert cut.polynomial == (s * (m_sq - s / 4)).expand()
    assert not cut.is_zero
    assert hep.CriticalPointSystem.from_baikov(cut, {"m_sq": 2, "s": Fraction(7, 5)}).count() == 1


def test_baikov_scaleless_cut_can_have_nonzero_polynomial() -> None:
    s = S("s")
    family = hep.IntegralFamily.massless_bubble(s)
    representation = hep.BaikovRepresentation.from_family(family)
    z1, z2 = representation.coordinates
    cut = representation.maximal_cut(0b01)

    dot = (z2 - s) / 2
    assert cut.active_coordinates == [z1]
    assert cut.remaining_coordinates == [z2]
    assert cut.polynomial == (-(dot**2)).expand()
    assert cut.is_scaleless and cut.is_zero and not cut.is_identically_zero
    assert hep.CriticalPointSystem.from_baikov(cut, {"s": 2}).count() == 0
    with pytest.raises(ValueError, match="not a mask"):
        representation.maximal_cut(0b100)


@pytest.mark.parametrize("inner_loop", [0, 1])
def test_loop_by_loop_sunrise_stage_gram_determinants(inner_loop: int) -> None:
    s, d = S("s", "d")
    family = hep.IntegralFamily.massless_sunrise(s)
    representation = hep.BaikovRepresentation.from_family(family)
    outer_loop = 1 - inner_loop
    solution = representation.loop_by_loop([inner_loop, outer_loop])
    z1, z2, z3, u = solution.coordinates
    inner, outer = solution.stages

    # u = ell_inner · (ell_outer + p); the third line is (ell_inner + ell_outer + p)^2.
    z_inner = (z1, z2)[inner_loop]
    z_outer = (z1, z2)[outer_loop]
    shifted_outer_square = z3 - z_inner - 2 * u
    outer_dot = (shifted_outer_square - z_outer - s) / 2
    assert isinstance(solution, hep.LoopByLoopRepresentation)
    assert len(representation.coordinates) == 5
    assert solution.propagator_lines == [0, 1, 2]
    assert [z1, z2, z3] == representation.coordinates[:3]
    assert solution.inverse_jacobian == rational(1 - 2 * inner_loop, 2)
    assert solution.isps == [{"loop_index": inner_loop, "direction": [inner_loop, outer_loop, 1]}]
    assert inner["loop_index"] == inner_loop
    assert inner["directions"] == [[inner_loop, outer_loop, 1]]
    assert inner["gram"] == shifted_outer_square
    assert inner["polynomial"] == (z_inner * shifted_outer_square - u**2).expand()
    assert outer["loop_index"] == outer_loop
    assert outer["directions"] == [[0, 0, 1]]
    assert outer["gram"] == s
    assert outer["polynomial"] == (z_outer * s - outer_dot**2).expand()
    for stage in (inner, outer):
        assert stage["polynomial_exponent"] == (d - 3) / 2
        assert stage["gram_exponent"] == (2 - d) / 2


def test_critical_point_scheme_counts_multiplicity_and_symmetry_invariants() -> None:
    x, y = S("x", "y")
    system = hep.CriticalPointSystem.from_polynomial(1 + x**3 + y**3, [x, "y"], {})
    # The critical ideal is (x^2, y^2); the exchange fixes 1 and xy and pairs x with y.
    assert system.count() == 4
    assert system.count_symmetry_invariants([[1, 0]]) == 3
    with pytest.raises(ValueError, match="not a permutation"):
        system.count_symmetry_invariants([[0, 0]])


def test_critical_point_scheme_excludes_the_zero_locus_and_requires_finite_length() -> None:
    x, y = S("x", "y")
    assert hep.CriticalPointSystem.from_polynomial(x**2, [x], {}).count() == 0
    system = hep.CriticalPointSystem.from_polynomial(1 + x**2, [x, y], {})
    with pytest.raises(ValueError, match="positive dimension"):
        system.count()


def test_lee_pomeransky_sunrise_counts_top_and_family_sector_orbits() -> None:
    s, m_sq = S("s", "m_sq")
    symanzik = hep.FeynmanGraph.massive_sunrise(s, m_sq).symanzik()
    x1, x2, x3 = symanzik.parameters
    u = x1 * x2 + x1 * x3 + x2 * x3
    expected = u * (1 + m_sq * (x1 + x2 + x3)) - s * x1 * x2 * x3
    assert hep.lee_pomeransky_polynomial(symanzik) == expected.expand()

    point = {"s": Fraction(7, 5), "m_sq": 2}
    permutations = [[1, 0, 2], [0, 2, 1]]
    top = hep.CriticalPointSystem.from_lee_pomeransky(symanzik, 0b111, point)
    assert top.count() == 4
    assert top.count_symmetry_invariants(permutations) == 2
    assert hep.count_lee_pomeransky_masters(symanzik, point) == 4 + 3
    assert hep.count_lee_pomeransky_masters(symanzik, point, symmetries=permutations) == 2 + 1


def test_landau_bubble_distinguishes_normal_pseudo_and_second_type_loci() -> None:
    s, m1, m2 = S("s", "m1", "m2")
    graph = _advanced_loop_bubble(s, m1**2, m2**2)
    loci = hep.landau_singularities(graph.symanzik())

    # Equations for a hypersurface may be rescaled; make each one monic in its indicated variable.
    normalized = set()
    for locus in loci:
        assert isinstance(locus, hep.LandauSingularity)
        assert locus.locus_kind == "hypersurface"
        (equation,) = locus.locus_polynomials
        active = tuple(locus.active_indices)
        variable = {(0,): m1, (1,): m2, (0, 1): s}[active]
        monic = (equation / equation.diff(variable)).expand()
        normalized.add((locus.kind, active, monic))
    assert len(loci) == len(normalized) == 5
    assert normalized == {
        ("leading", (0, 1), (s - (m1 + m2) ** 2).expand()),
        ("leading", (0, 1), (s - (m1 - m2) ** 2).expand()),
        ("subleading", (0,), m1),
        ("subleading", (1,), m2),
        ("second_type", (0, 1), s),
    }


def test_landau_massless_box_keeps_leading_constraints_joint() -> None:
    s, t = S("s", "t")
    loci = hep.landau_singularities(hep.FeynmanGraph.massless_box(s, t).symanzik())
    (leading,) = [locus for locus in loci if locus.kind == "leading"]
    (second_type,) = [
        locus
        for locus in loci
        if locus.kind == "second_type" and locus.active_indices == [0, 1, 2, 3]
    ]

    assert leading.active_indices == [0, 1, 2, 3]
    assert leading.locus_kind == "joint_zero_set"
    assert set(groebner(leading.locus_polynomials, [s, t])) == {s, t}
    assert second_type.locus_kind == "hypersurface"
    assert second_type.locus_polynomials == [s + t]


def _advanced_loop_bubble(s: Expr, mass1_sq: Expr, mass2_sq: Expr) -> hep.FeynmanGraph:
    return hep.FeynmanGraph.from_edges(
        2, [(0, 1, mass1_sq), (0, 1, mass2_sq)], [(0, "p", s), (1, "q", s)]
    )


def test_canonicalize_removes_integer_residues_by_an_exact_gauge() -> None:
    x, eps = S("x", "eps")
    original = (2 + eps / 2) / x + (-1 + 3 * eps / 2) / (x - 2)
    canonical = hep.DifferentialEquationSystem.from_matrix(x, eps, [[original]]).canonicalize()

    assert canonical.residues == {Fraction(0): [[Fraction(1, 2)]], Fraction(2): [[Fraction(3, 2)]]}
    assert canonical.infinity_residue == [[Fraction(-2)]]
    assert canonical.dlog_letters() == [x, x - 2]

    ([gauge],) = canonical.gauge
    assert gauge.diff(x).cancel() != E(0)
    canonical_connection = eps * (1 / (2 * x) + 3 / (2 * (x - 2)))
    assert (gauge.diff(x) + gauge * canonical_connection - original * gauge).cancel().without_conditions() == E(0)


def test_canonical_expansion_keeps_noncommuting_residues_in_word_order() -> None:
    x, eps = S("x", "eps")
    canonical = hep.DifferentialEquationSystem.from_matrix(
        x, eps, [[0, eps / x], [eps / (2 * (x - 2)), 0]]
    ).canonicalize()
    half, minus_third = Fraction(1, 2), Fraction(-1, 3)

    expansion = canonical.expand_hyperlogs(-1, [[2, 3], [half, minus_third]], 2)

    a, b = E(1), E(3)
    assert [
        [{tuple(word.letters): coefficient for word, coefficient in entry.terms} for entry in row]
        for row in expansion
    ] == [
        [{(): E(2)}, {(): E(3)}],
        [{(): E(Fraction(1, 2)), (a,): E(3)}, {(): E(Fraction(-1, 3)), (b,): E(1)}],
        [
            {(a,): E(Fraction(-1, 3)), (a, b): E(1)},
            {(b,): E(Fraction(1, 4)), (b, a): E(Fraction(3, 2))},
        ],
    ]
    with pytest.raises(ValueError, match="base point 2 is a pole"):
        canonical.expand_hyperlogs(2, [[2, 3]], 2)


def test_mp_feynman_flow_transports_graph_bubble_masters_in_destination_order() -> None:
    rho, eps = S("rho", "eps")
    graph = hep.FeynmanGraph.equal_mass_bubble(-rho, 1)
    basis = [[1, 0], [1, 1]]
    bits = 192
    flow = hep.MpFeynmanFlow.from_graph(
        graph,
        graph.external_gram(),
        rho,
        eps,
        basis,
        precision_bits=bits,
        r_max=2,
        s_max=1,
        options=hep.EvaluationOptions(series_order=120, epsilon_order=0, threads=1),
    )
    assert flow is not None and flow.basis == basis

    # The bubble finite part is -gamma_E - integral_0^1 log(1 + rho*t*(1-t)) dt.
    gamma = Decimal("0.5772156649015328606065120900824024310421593359399235988057672348848677")

    def bubble_finite(point: Decimal) -> Decimal:
        r = (point / (point + 4)).sqrt()
        return 2 - gamma - ((1 + r) / (1 - r)).ln() / r

    with localcontext() as context:
        context.prec = 80
        tadpole_finite = 1 - gamma
        seed = hep.MpBoundarySeed(
            "2",
            [
                hep.MpLaurentSeries(-1, ["1", str(tadpole_finite)], precision_bits=bits),
                hep.MpLaurentSeries(-1, ["1", str(bubble_finite(Decimal(2)))], precision_bits=bits),
            ],
            precision_bits=bits,
        )

        forward, backward = flow.evaluate_many(seed, ["5", "1"])

        for point, (masters, errors) in [(Decimal(5), forward), (Decimal(1), backward)]:
            tadpole, bubble = masters
            assert len(errors) == len(basis)
            assert all(0 <= Decimal(error) < Decimal("1e-45") for error in errors)
            for series, expected in [(tadpole, tadpole_finite), (bubble, bubble_finite(point))]:
                assert series.precision_bits == bits
                assert tuple(map(Decimal, series.coefficient(-1))) == (1, 0)
                real, imag = map(Decimal, series.coefficient(0))
                assert abs(real - expected) + abs(imag) < Decimal("1e-45")


def test_mp_feynman_flow_removes_auxiliary_mass_from_a_tadpole() -> None:
    z, eps = S("z", "eps")
    family = hep.IntegralFamily.massive_tadpole(1 + z)
    bits = 160
    flow = hep.MpFeynmanFlow.from_shifted_family(
        family,
        z,
        eps,
        [[1]],
        precision_bits=bits,
        options=hep.EvaluationOptions(series_order=100, epsilon_order=0, threads=1),
    )
    boundary = hep.MpLaurentSeries(-1, ["2", "0"], precision_bits=bits)
    seed = hep.MpBoundarySeed("1", [boundary], precision_bits=bits)

    [tadpole], _ = flow.evaluate(seed, "0")

    # The normalized series is (2/eps) * ((1+z)/2)**(1-eps).
    assert tuple(map(Decimal, tadpole.coefficient(-1))) == (1, 0)
    with localcontext() as context:
        context.prec = 60
        real, imag = map(Decimal, tadpole.coefficient(0))
        assert abs(real - Decimal(2).ln()) + abs(imag) < Decimal("1e-36")


def test_integration_settings_allow_a_weight_eleven_integrand() -> None:
    x = S("x")
    word = hep.HyperlogWord([-1] * 11)
    integrand = word.to_expr(x) / (1 + x) ** 2
    settings = hep.IntegrationSettings(max_weight=12)

    assert hep.IntegrationSettings().max_weight == 10
    assert settings.max_weight == 12
    with pytest.raises(ValueError, match="weight exceeds the configured limit"):
        hep.integrate_zero_to_infinity(integrand, x)

    # u = log(1+x) gives integral_0^infinity exp(-u) u**11 / 11! du = 1.
    assert hep.integrate_zero_to_infinity(integrand, x, max_weight=settings.max_weight) == E(1)


def test_integration_settings_opt_in_to_a_contour_rationalization() -> None:
    x = S("x")
    root = (1 + x**2) ** Fraction(1, 2)
    integrand = 1 / (root * (x + root) ** 2)
    settings = hep.IntegrationSettings(rationalize=True)

    with pytest.raises(ValueError, match="cannot rebase"):
        hep.integrate_zero_to_infinity(integrand, x)

    # x = sinh(u) sends the integrand and measure to exp(-2*u) du.
    result = hep.integrate_zero_to_infinity(integrand, x, rationalize=settings.rationalize)
    assert result == E(Fraction(1, 2))


def test_threshold_rationalization_certifies_the_signed_root_and_jacobian() -> None:
    x, t, m = S("x", "t", "m")
    chart = hep.QuadraticRationalization.threshold(x, t, 0, 4 * m**2)
    radicand = x * (x - 4 * m**2)

    assert (chart.variable_map + m**2 * (1 - t) ** 2 / t).cancel().without_conditions() == E(0)
    assert (chart.root_map - m**2 * (1 / t - t)).cancel().without_conditions() == E(0)
    assert (chart.pullback(radicand) - chart.root_map**2).cancel().without_conditions() == E(0)
    assert (chart.jacobian - chart.variable_map.diff(t)).cancel().without_conditions() == E(0)


def test_quadratic_rationalization_discovers_a_nonconstant_exact_conic_chart() -> None:
    x, t = S("x", "t")
    radicand = 1 + x**2

    chart = hep.QuadraticRationalization.discover(radicand, x, t)

    assert (chart.pullback(radicand) - chart.root_map**2).cancel().without_conditions() == E(0)
    assert (chart.jacobian - chart.variable_map.diff(t)).cancel().without_conditions() == E(0)
    assert chart.jacobian.cancel() != E(0)


@pytest.mark.parametrize("weight", [2, 3])
def test_classical_polylog_symbol_has_the_threshold_in_the_first_slot(weight: int) -> None:
    z = S("z")
    word = hep.SymbolWord([1 - z] + [z] * (weight - 1))

    symbol = hep.classical_polylog_symbol(weight, z)

    assert word.weight == weight
    assert word.factors == [z - 1] + [z] * (weight - 1)
    assert symbol.terms() == [(word, Fraction(-1))]
    assert symbol.first_entries_allowed([1 - z])
    assert not symbol.first_entries_allowed([z])
    assert hep.HyperlogWord([0] * (weight - 1) + [1]).symbol(z).terms() == [(word, Fraction(1))]


def test_abel_five_term_dilogarithm_identity_cancels_as_a_symbol() -> None:
    x, y = S("x", "y")
    u, v = (1 - x) / (1 - x * y), (1 - y) / (1 - x * y)
    log_product = hep.SymbolExpr.from_tensor([u]).shuffle(hep.SymbolExpr.from_tensor([v]))
    assert not log_product.is_zero()

    # The five dilogarithms sum to log(u) log(v) with these signs.
    relation = hep.SymbolExpr((word, -c) for word, c in log_product.terms())
    for argument, sign in [(x, 1), (y, 1), (x * y, -1), (x * v, -1), (y * u, -1)]:
        symbol = hep.classical_polylog_symbol(2, argument)
        relation += hep.SymbolExpr((word, sign * c) for word, c in symbol.terms())

    assert relation.is_zero()


def test_symbol_integrability_checks_adjacent_wedges_at_fixed_residual_word() -> None:
    x, y = S("x", "y")
    tensor = hep.SymbolExpr.from_tensor
    xy, yx = tensor([x, y]), tensor([y, x])

    assert xy.is_integrable([x])
    assert not xy.is_integrable([x, y])
    assert (xy + yx).is_integrable([x, y])
    assert not (tensor([x, y, x]) + tensor([y, x, y])).is_integrable([x, y])


def test_symbol_shuffle_preserves_multiplicity_of_equal_words() -> None:
    x, y = S("x", "y")
    left = hep.SymbolExpr([(hep.SymbolWord([x, y]), Fraction(1, 3))])
    right = hep.SymbolExpr.from_tensor([y])
    expected = {
        hep.SymbolWord([x, y, y]): Fraction(2, 3),
        hep.SymbolWord([y, x, y]): Fraction(1, 3),
    }

    assert dict(left.shuffle(right).terms()) == expected
    assert dict((left * right).terms()) == expected


def test_goncharov_coproduct_cuts_noncontiguous_chen_subsequences() -> None:
    a, b, c, z = S("a", "b", "c", "z")
    zero = E(0)
    word = hep.HyperlogWord([a, b, c])
    delta = word.coproduct(z)

    assert isinstance(delta, hep.GoncharovCoproduct)
    assert len(delta.terms()) == 8
    full_integral = (zero, [c, b, a], z)
    assert delta.project(0, 3).terms() == [(None, [full_integral], Fraction(1))]
    assert delta.project(3, 0).terms() == [(full_integral, [], Fraction(1))]
    projected = delta.project(1, 2).terms()
    expected = [
        ((zero, [a], z), [(zero, [c, b], a)], Fraction(1)),
        ((zero, [b], z), [(zero, [c], b), (b, [a], z)], Fraction(1)),
        ((zero, [c], z), [(c, [b, a], z)], Fraction(1)),
    ]
    assert len(projected) == len(expected)
    assert all(term in projected for term in expected)


@pytest.mark.parametrize("mass_sq", [0, 1], ids=["massless", "equal-mass"])
def test_sector_bubble_matches_gamma_normalized_pole_and_finite_part(mass_sq: int) -> None:
    s = S("s")
    graph = (
        hep.FeynmanGraph.equal_mass_bubble(s, mass_sq)
        if mass_sq
        else hep.FeynmanGraph.massless_bubble(s)
    )
    decomposition = hep.SectorDecomposition.from_symanzik(graph.symanzik(), [1, 1])

    assert {sector.primary_parameter for sector in decomposition.sectors} == {0, 1}
    laurent = decomposition.laurent(0)
    assert set(laurent.coefficients) == {-1, 0}

    # At s=-2 the finite term is -integral_0^1 log(m^2 + 2*t*(1-t)) dt.
    r = math.sqrt(3)
    finite = 2 - (r * math.log((r + 1) / (r - 1)) if mass_sq else math.log(2))
    assert laurent.evaluate({"s": -2.0}, quadrature_order=64) == pytest.approx(
        {-1: 1.0, 0: finite}, abs=5e-9, rel=0
    )


def test_sector_massless_box_matches_both_poles_and_finite_part() -> None:
    s, t = S("s", "t")
    graph = hep.FeynmanGraph.massless_box(s, t)
    decomposition = hep.SectorDecomposition.from_symanzik(graph.symanzik(), [1] * 4)

    assert len(decomposition.sectors) > 4
    laurent = decomposition.laurent(0)
    values = laurent.evaluate({"s": -2.0, "t": -3.0}, quadrature_order=64)

    assert set(laurent.coefficients) == set(values) == {-2, -1, 0}
    assert values[-2] == pytest.approx(4 / 6, abs=1e-12, rel=0)
    assert values[-1] == pytest.approx(-2 * math.log(6) / 6, abs=1e-8, rel=0)
    # In the e^(gamma_E*eps) convention, the finite part includes the gamma prefactor.
    finite = (2 * math.log(2) * math.log(3) - 4 * math.pi**2 / 3) / 6
    assert values[0] == pytest.approx(finite, abs=5e-8, rel=0)
