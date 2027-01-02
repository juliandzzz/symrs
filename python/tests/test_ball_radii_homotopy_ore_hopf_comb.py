"""Cross-domain contracts for ball, radii-polynomial, homotopy, Ore, Hopf, and combinatorics bindings."""

from __future__ import annotations

from fractions import Fraction as Q
from itertools import combinations
from operator import add, mul, sub, truediv

import pytest
import symrs as sr
from symrs.algebra import (
    BSeries,
    DecoratedTree,
    HopfRootedTree,
    RungeKuttaTableau,
    birkhoff_decompose,
    shuffle_product,
)
from symrs.holonomic import OreAlgebra
from symrs.numerics import (
    ComplexBall,
    RealBall,
    certify_finite_fixed_point,
    certify_polynomial_ivp,
    certify_radii_polynomial,
    evaluate_ball,
    interval_newton_step,
)


def test_ball_evaluation_preserves_exact_enclosures_and_domain_guards() -> None:
    x = sr.Symbol("x")
    domain = RealBall.from_bounds(Q(1, 3), Q(2, 3), precision=80)
    image = evaluate_ball(x**2 + 1, {x: domain}, precision=80)
    assert Q(10, 9) in image and Q(13, 9) in image
    assert domain.lower == Q(1, 3) and domain.upper == Q(2, 3)
    assert domain.rounded(16).encloses(domain)
    assert domain.intersect(RealBall(2)) is None
    assert domain.hull(RealBall(2)).contains(2)
    assert (domain**2 + RealBall(1)).encloses(image)
    assert (RealBall(1) / domain).contains(3)
    assert RealBall(2).sqrt().lower ** 2 <= 2 <= RealBall(2).sqrt().upper ** 2
    assert RealBall(0).exp().contains(1)
    assert RealBall(1).ln().contains(0)
    assert RealBall(0).atan().contains(0)
    assert RealBall(0).sinh().contains(0)
    assert RealBall(0).cosh().contains(1)
    assert domain._repr_latex_().startswith("$")
    assert "Certified closed interval" in domain._repr_html_()
    with pytest.raises(ValueError):
        evaluate_ball(1 / x, {x: RealBall(0, 1)})
    with pytest.raises(ValueError, match="radius"):
        RealBall(0, -1)


@pytest.mark.parametrize("degree", [4, 8, 16])
def test_polynomial_ball_probes_share_powers_and_preserve_exact_values(degree: int) -> None:
    h, u = sr.S("h", "u")
    poly = ((h - 2 * u + Q(1, 7)) ** degree).to_polynomial([u, h])
    for i in range(-4, 5):
        z, v = Q(i, 9), Q(i - 2, 17)
        result = evaluate_ball(poly, {h: RealBall(z), u: RealBall(v, precision=96)})
        assert result.precision == 96
        assert (z - 2 * v + Q(1, 7)) ** degree in result
        assert result.width <= Q(1, 2**94)
    with pytest.raises(ValueError, match="unbound symbol"):
        evaluate_ball(poly, {h: RealBall(1)})


def test_polynomial_ball_handles_zero_and_nonsingleton_boxes() -> None:
    x, y = sr.S("x", "y")
    zero = (x - x).to_polynomial([x, y])
    assert evaluate_ball(zero) == RealBall(0)
    poly = (x**2 * y + x / 3).to_polynomial([x, y])
    result = evaluate_ball(
        poly, {x: RealBall(0, 2), y: RealBall.from_bounds(Q(-3, 5), Q(4, 7))}, precision=72
    )
    for a in (-2, 0, 2):
        for b in (Q(-3, 5), 0, Q(4, 7)):
            assert a**2 * b + Q(a, 3) in result


def test_complex_ball_uses_complex_rectangles_not_rounded_complex_values() -> None:
    z = ComplexBall.from_exact(Q(3, 5), Q(4, 5))
    assert z.midpoint == (Q(3, 5), Q(4, 5))
    assert (z * z.conjugate()).contains(1, 0)
    assert (z / z).contains(1)
    assert z.norm_squared().contains(1)
    assert abs(z).contains(1)
    assert ComplexBall.from_exact(-1).sqrt().contains(0, 1)
    assert z._repr_latex_().startswith("$")
    assert "Certified closed rectangle" in z._repr_html_()


@pytest.mark.parametrize("scalar", [2, Q(-7, 11), 2**257 + 1])
def test_ball_scalars_on_both_sides(scalar: int | Q) -> None:
    a = RealBall(Q(3, 5), precision=224)
    z = ComplexBall.from_exact(3, 4, precision=224)
    q = Q(scalar)
    assert (a + scalar).contains(Q(3, 5) + q)
    assert (a - scalar).contains(Q(3, 5) - q)
    assert (a * scalar).contains(Q(3, 5) * q)
    assert (a / scalar).contains(Q(3, 5) / q)
    assert scalar + a == a + scalar
    assert (scalar - a).contains(q - Q(3, 5))
    assert scalar * a == a * scalar
    assert (scalar / a).contains(q * Q(5, 3))
    assert (z + scalar).contains(3 + q, 4)
    assert (z - scalar).contains(3 - q, 4)
    assert (z * scalar).contains(3 * q, 4 * q)
    assert (z / scalar).contains(3 / q, 4 / q)
    assert scalar + z == z + scalar
    assert (scalar - z).contains(q - 3, -4)
    assert scalar * z == z * scalar
    assert (scalar / z).contains(3 * q / 25, -4 * q / 25)
    assert (z * scalar).precision == (scalar / a).precision == 224
    assert (z / scalar).real.width <= Q(1, 2**224)
    assert (scalar - a).width <= Q(1, 2**224)


def test_mixed_ball_arithmetic_preserves_intervals_and_rejects_zero_divisors() -> None:
    r = RealBall.from_bounds(1, 2, precision=96)
    z = ComplexBall.from_exact(3, 4, precision=180)
    for op in (add, sub, mul, truediv):
        assert op(r, z) == op(ComplexBall(r), z)
        assert op(z, r) == op(z, ComplexBall(r))
        assert op(r, z).precision == op(z, r).precision == 180
    for zero in (RealBall(0, 1), ComplexBall.from_exact(0)):
        with pytest.raises(ValueError, match="zero"):
            _ = Q(1, 3) / zero
    with pytest.raises(ValueError, match="zero"):
        _ = z / 0


@pytest.mark.parametrize("operand", [0.5, 0.5j, "1/2"])
def test_ball_arithmetic_rejects_inexact_or_text_operands(operand) -> None:
    for op in (add, sub, mul, truediv):
        for ball in (RealBall(1), ComplexBall.from_exact(1, 2)):
            with pytest.raises(TypeError):
                op(ball, operand)
            with pytest.raises(TypeError):
                op(operand, ball)


def test_interval_newton_and_radii_polynomial_certify_real_root() -> None:
    x = sr.Symbol("x")
    equation = x**2 - 2
    center = Q(3, 2)
    radius = Q(1, 4)
    region = RealBall(center, radius)
    derivative = evaluate_ball(sr.diff(equation, x), {x: region})
    image = interval_newton_step(region, evaluate_ball(equation, {x: RealBall(center)}), derivative)
    assert region.encloses(image)
    certificate = certify_finite_fixed_point([equation], [x], [center], radius)
    (enclosure,) = certificate.enclosures()
    assert enclosure.lower**2 < 2 < enclosure.upper**2
    assert certificate.proof.contraction_upper < 1
    assert certificate.proof.polynomial_at_radius.upper < 0
    bounds = certify_radii_polynomial(
        RealBall(Q(1, 32)), RealBall(0), RealBall(0), radius, z2=[RealBall(1)]
    )
    assert bounds.polynomial_at_radius.upper < 0
    with pytest.raises(ValueError, match="sufficient root conditions"):
        certify_radii_polynomial(RealBall(1), RealBall(0), RealBall(0), 1)


def test_polynomial_ivp_certifies_nonlinear_time_dependent_solution() -> None:
    # y' = 1 + t(y - (1+t))², y(1) = 2, with y(t) = 1 + t.
    rhs = [[1, 1, 2, 1], [0, -2, -2], [0, 1]]
    certificate = certify_polynomial_ivp(
        rhs, 2, (1, Q(17, 16)), [Q(65, 32), Q(1, 32)], Q(1, 20), weight=RealBall(Q(3, 2))
    )
    t = sr.Symbol("t")
    time = Q(33, 32)
    enclosure = certificate.evaluate(time)
    assert isinstance(enclosure, RealBall)
    assert enclosure.encloses(evaluate_ball(1 + t, {t: RealBall(time)}))
    assert certificate.proof.displacement_upper == 0
    assert 0 < certificate.proof.contraction_upper < 1
    assert certificate.tail_upper_from(2) == Q(1, 45)
    assert "Analytic solution certified" in certificate._repr_html_()
    with pytest.raises(ValueError, match="outside the certified IVP interval"):
        certificate.evaluate(2)


def test_risch_distinguishes_elementary_and_non_elementary() -> None:
    x = sr.Symbol("x")
    integrand = sr.exp(x)
    elementary = sr.risch(integrand, x)
    assert elementary.status == "elementary"
    assert elementary.antiderivative is not None
    assert sr.diff(elementary.antiderivative, x) == integrand
    assert elementary.certificate is None

    gaussian = sr.exp(-(x**2))
    non_elementary = sr.risch(gaussian, x)
    assert non_elementary.status == "non_elementary"
    assert non_elementary.antiderivative is None
    assert non_elementary.certificate is not None
    assert non_elementary.certificate.reason == "hyperexponential_rde"
    assert non_elementary.certificate.verify()
    assert "Non-elementarity certificate" in non_elementary.certificate._repr_html_()


@pytest.mark.parametrize("special", [False, True])
def test_risch_honors_explicit_limits(special: bool) -> None:
    x = sr.Symbol("x")
    unsupported = sr.risch(expr=sr.exp(x), var=x, special=special, max_extensions=0)
    assert unsupported.status == "unsupported"
    assert unsupported.unsupported_reason is not None
    assert unsupported.certificate is None


def test_certified_sparse_roots() -> None:
    from symrs import symbols
    from symrs.solvers import CertifiedRoot, polyhedral_homotopy

    x, y = symbols("x y")
    roots = polyhedral_homotopy([x**2 + y**2 - 5, x**2 - y**2 - 3], [y, x])
    assert len(roots) == 4 and all(isinstance(root, CertifiedRoot) for root in roots)
    assert all(a.disjoint(b) for a, b in combinations(roots, 2))
    boxes = [root.coordinates for root in roots]
    assert all(isinstance(c, ComplexBall) for box in boxes for c in box)
    for exact_y in (-1, 1):
        for exact_x in (-2, 2):
            assert any(by.contains(exact_y, 0) and bx.contains(exact_x, 0) for by, bx in boxes)
    assert "Exactly one nonsingular root" in roots[0]._repr_html_()
    with pytest.raises(OverflowError, match="paths"):
        polyhedral_homotopy([x**2 + y**2 - 5, x**2 - y**2 - 3], [y, x], max_paths=3)


def test_exact_eds_cartan_flag() -> None:
    from symrs.ode import ExteriorDifferentialSystem, PolynomialForm

    eds = ExteriorDifferentialSystem.cauchy_riemann()
    point = [0] * 4
    flag = [[1, 0, 2, 3], [0, 1, -3, 2]]
    polar = eds.polar_space(point, flag[:1])
    assert polar.codimension == len(polar.basis) == 2
    for a, b, c, d in polar.basis:
        assert all(isinstance(x, Q) for x in (a, b, c, d))
        assert (c, d) == (2 * a - 3 * b, 2 * b + 3 * a)
    report = eds.cartan_test(point, flag, [0, 1])
    assert report.polar_codimensions == [0, 2]
    assert report.characters == [0, 2, 0]
    assert report.codimension == report.cartan_bound == 2
    assert report.verdict == "ordinary"
    assert "Cartan test" in report._repr_html_()
    contact = ExteriorDifferentialSystem(
        ["x", "y", "z"], [PolynomialForm(1, [([2], 1), ([1], "-x")])]
    )
    assert [form.degree for form in contact.generators] == [1, 2]
    with pytest.raises(ValueError, match="integral element"):
        contact.cartan_test([0, 0, 0], [[1, 0, 0], [0, 1, 0]], [0, 1])


def test_differential_decomposition_retains_clairaut_envelope() -> None:
    from symrs.ode import DifferentialRing, characteristic_set, decompose

    x = sr.Symbol("x")
    ring = DifferentialRing([x], ["y"])
    y = ring.coordinate("y", [0])
    p = ring.coordinate("y", [1])
    q = ring.coordinate("y", [2])
    equation = y - x * p - p**2
    chain = characteristic_set(ring, [equation])
    assert chain.non_degeneracy_conditions and chain.reduce(equation) == sr.E(0)
    components = decompose(ring, [equation])
    assert len(components) == 2
    regular = next(c for c in components if c.inequations)
    singular = next(c for c in components if not c.inequations)
    assert regular.chain.reduce(q) == sr.E(0)
    assert regular.chain.reduce(2 * p + x) != sr.E(0)
    assert singular.chain.reduce(2 * p + x) == sr.E(0)
    assert singular.chain.reduce(4 * y + x**2) == sr.E(0)


def test_hopf_rk4_first_failure() -> None:
    half = Q(1, 2)
    tableau = RungeKuttaTableau(
        [[0, 0, 0, 0], [half, 0, 0, 0], [0, half, 0, 0], [0, 0, 1, 0]],
        [Q(1, 6), Q(1, 3), Q(1, 3), Q(1, 6)],
        [0, half, half, 1],
    )
    order_four = tableau.b_series(4)
    assert order_four == BSeries.exact_flow(4)
    assert order_four.order_conditions() == {}
    chain = HopfRootedTree()
    for _ in range(4):
        chain = HopfRootedTree([chain])
    assert chain.order == 5 and chain.tree_factorial == 120
    order_five = tableau.b_series(5)
    residuals = order_five.order_conditions()
    assert residuals[chain] == sr.E("-1/120")
    assert all(tree.order == 5 for tree in residuals)
    assert order_four.coefficient(chain) is None
    assert order_five.coefficient(chain) == sr.E(0)
    assert "<svg" in chain._repr_svg_()


def test_shuffle_multiplicity_and_decorated_birkhoff() -> None:
    assert shuffle_product([0], [0, 1], alphabet_size=2) == {
        (0, 0, 1): Q(2),
        (0, 1, 0): Q(1),
    }
    x = DecoratedTree("X")
    y = DecoratedTree("Y")
    child = DecoratedTree("X", [("kernel", y)])
    decomposition = birkhoff_decompose(
        child,
        {
            x: {-1: 2, 0: 3},
            y: {-1: 5, 0: 7},
            child: {-2: 11, -1: 13, 0: 17},
        },
    )
    assert decomposition.preparation == {-2: Q(1), -1: Q(-2), 0: Q(17)}
    assert decomposition.counterterm == {-2: Q(-1), -1: Q(2)}
    assert decomposition.renormalized == {0: Q(17)}
    assert "<section" in decomposition._repr_html_()


def test_differential_ore_quotient_preserves_leibniz_relation_and_rank() -> None:
    ring = OreAlgebra(["x"], [("differential", "x")])
    d = ring.generator(0)
    x = ring.scalar("x")
    one = ring.scalar(1)
    assert (d * x - x * d - one).is_zero
    basis = ring.groebner_basis([d * d + one])
    assert basis.dimension() == 0
    assert basis.rank() == 2
    assert basis.standard_monomials() == [[0], [1]]
    assert basis.normal_form(d * d * d + d).is_zero
    assert basis._repr_latex_().startswith("$")


def test_localized_d_module_dimension_distinguishes_finite_rank() -> None:
    ring = OreAlgebra(["x", "y"], [("differential", "x"), ("differential", "y")], order="pot")
    dx, dy = ring.generator(0), ring.generator(1)
    infinite = ring.groebner_basis([dx * dy])
    assert infinite.dimension() == 1 and infinite.rank() is None
    assert infinite.standard_monomials() is None
    finite = ring.groebner_basis([dx * dx - dy, dx * dy])
    assert finite.dimension() == 0 and finite.rank() == 3
    standard = finite.standard_monomials()
    assert standard is not None
    assert {tuple(powers) for powers in standard} == {(0, 0), (1, 0), (0, 1)}
    assert finite.normal_form(dy * dy).is_zero


def test_multivariate_ore_telescoper_replays_binomial_square_identity() -> None:
    ring = OreAlgebra(["n", "k"], [("shift", "n"), ("shift", "k")])
    sn, sk = ring.generator(0), ring.generator(1)
    basis = ring.groebner_basis(
        [
            sn - ring.scalar("(n+1)^2/(n-k+1)^2"),
            sk - ring.scalar("(n-k)^2/(k+1)^2"),
        ]
    )
    assert basis.rank() == 1
    certificate = basis.creative_telescoping([(1, "(n-k+1)^2")], max_order=1)
    assert certificate is not None and certificate.verify(basis)
    [(index, flux)] = certificate.delta_parts
    assert index == 1 and not flux.is_zero
    assert basis.normal_form(certificate.operator - (sk - ring.scalar(1)) * flux).is_zero
    coeffs = {tuple(powers): coeff for powers, coeff in certificate.operator.terms}
    assert coeffs.keys() == {(1, 0), (0, 0)}
    expected = ring.polynomial([([1, 0], "n+1"), ([0, 0], "-4*n-2")])
    assert (
        ring.scalar("n+1") * certificate.operator - ring.scalar(coeffs[(1, 0)]) * expected
    ).is_zero
    assert "Ore telescoping certificate" in certificate._repr_html_()


def test_ore_q_shift_action() -> None:
    ring = OreAlgebra(["K", "q"], [("q_shift", "K", "q")], order=[0])
    shift = ring.generator(0)
    assert (shift * ring.scalar("K") - ring.scalar("q*K") * shift).is_zero


def test_macdonald_specializations_recover_schur_and_hall_littlewood() -> None:
    from symrs.algebra import (
        SymmetricFunction,
        hall_littlewood_p,
        littlewood_richardson,
        macdonald_p,
        skew_schur,
    )

    schur = SymmetricFunction("schur", [2, 1])
    macdonald = macdonald_p([2, 1])
    parameter = Q(2, 3)
    assert macdonald.evaluate(parameter, parameter) == schur.convert("monomial")
    assert macdonald.evaluate(0, parameter) == hall_littlewood_p([2, 1]).evaluate(1, parameter)
    assert littlewood_richardson([2, 1], [2, 1], [3, 2, 1]) == 2
    assert skew_schur([3, 2, 1], [2, 1]).coefficient([2, 1]) == 2
    assert schur.hall_pairing(schur) == Q(1)
    assert "s_{2,1}" in schur._repr_latex_()


def test_quasisymmetric_product_is_dual_to_noncommutative_coproduct() -> None:
    from symrs.algebra import NSym, QSym

    product = QSym([1]).multiply(QSym([1]))
    assert product.pair(NSym([1, 1])) == Q(2)
    assert product.pair(NSym([2])) == Q(1)
    assert QSym.from_terms(product.fundamental_terms(), basis="fundamental") == product
    assert ([1], [1], Q(2)) in NSym([1, 1]).coproduct()


def test_type_a3_hecke_reports_nontrivial_kazhdan_lusztig_polynomial() -> None:
    from symrs.algebra import CoxeterGroup, HeckeAlgebra

    group = CoxeterGroup.of_type("A", 3)
    assert len(group.elements()) == 24
    identity, singular = group.identity(), group.element([1, 0, 2, 1])
    assert group.bruhat_leq(identity, singular)
    hecke = HeckeAlgebra(group)
    assert hecke.kazhdan_lusztig_polynomial(identity, singular) == sr.E("1 + q")
    canonical = hecke.canonical_basis(singular)
    assert hecke.bar(canonical) == canonical
    simple = hecke.basis(group.generator(0))
    assert hecke.multiply(simple, hecke.bar(simple)) == hecke.one()


def test_type_a3_cluster_graph_matches_associahedron() -> None:
    from symrs.algebra import Associahedron, ClusterSeed, ExchangeGraph, ExchangeMatrix

    seed = ClusterSeed(ExchangeMatrix.type_a(3))
    assert seed.mutate(0).mutate(0) == seed
    graph, associahedron = ExchangeGraph.enumerate(seed), Associahedron.type_a(3)
    assert graph.vertex_count == associahedron.vertex_count == 14
    assert associahedron.polygon_vertices == 6
    assert associahedron.triangulation(0) == [(0, 2), (0, 3), (0, 4)]
    for direction, (target, reverse) in enumerate(graph.mutations(0)):
        assert graph.mutations(target)[reverse] == (0, direction)
    principal = ClusterSeed(ExchangeMatrix.type_a(2), principal=True).mutate(0)
    assert principal.c_vector(0) == [-1, 0]
    assert principal.g_vector(0) == [-1, 1]
    f = principal.f_polynomial(0)
    assert f is not None
    assert f.terms == [([0, 0], 1), ([1, 0], 1)]
    assert f.to_expr(["x", "y"]) == sr.E("1 + x")
    assert "<svg" in graph._repr_svg_() and "<svg" in associahedron._repr_svg_()
    assert "<table" in graph._repr_html_() and "<table" in associahedron._repr_html_()
