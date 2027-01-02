"""Mathematical contracts of the native algebraic number theory bindings."""

from __future__ import annotations

import math
from fractions import Fraction

import pytest
from symrs import ant


def test_quadratic_maximal_order_and_field_arithmetic() -> None:
    field = ant.NumberField([-5, 0, 1])
    generator = field.generator
    golden = field.element([Fraction(1, 2), Fraction(1, 2)])

    assert field.degree == 2
    assert field.signature == (2, 0)
    assert field.discriminant == 5
    assert field.index == 2
    assert len(field.integral_basis) == 2
    assert field.integral_element(field.integral_coordinates(golden)) == golden
    assert (generator * generator).coefficients == [5, 0]
    assert generator.norm() == -5
    assert golden.norm() == -1
    assert golden.trace() == 1
    assert golden * golden.inverse() == field.element([1])
    assert "mathbb" in field._repr_latex_()
    assert "frac" in golden._repr_latex_()


def test_class_unit_and_prime_decomposition_reports() -> None:
    field = ant.NumberField([5, 0, 1])
    group = field.class_group()
    units = field.unit_group()
    decomposition = field.prime_decomposition(2)

    assert group.invariant_factors == [2]
    assert group.class_number == 2
    assert units.rank == field.unit_rank == 0
    assert units.torsion_order == 2
    assert units.regulator() == 1
    assert decomposition.factors == [(2, 1, 2)]
    assert len(decomposition.ideal_bases[0]) == field.degree
    assert "Class number" in group._repr_html_()
    assert "Roots of unity" in units._repr_html_()
    assert "Ramification index" in decomposition._repr_html_()
    assert float(ant.NumberField([-5, 0, 1]).unit_group().regulator()) == pytest.approx(
        math.log((1 + math.sqrt(5)) / 2)
    )
    with pytest.raises(ValueError):
        field.prime_decomposition(4)
    with pytest.raises(ValueError):
        ant.NumberField([-1, 0, 1])


def test_padic_precision_and_series() -> None:
    q5 = ant.Qp(5)
    x = q5(Fraction(3, 25), 6)
    unresolved = x - x
    exact_zero = q5(0)

    assert x.valuation() == ("exact", -2)
    assert x.precision == 4
    assert x.unit_residue == 3
    assert unresolved.valuation() == ("at_least", 4)
    assert exact_zero.valuation() == ("infinity", None)
    assert q5(5, 8).exp(8).log() == q5(5, 7)
    root = q5(4, 8).sqrt()
    assert root * root == q5(4, 8)
    assert "O(5" in x._repr_latex_()
    assert "mathbb" in q5._repr_latex_()
    with pytest.raises(ValueError):
        ant.Qp(25)


def test_padic_hensel_and_teichmuller_lifts() -> None:
    q7 = ant.Qp(7)
    modulus = 7**6
    root = q7.hensel_lift_root([-2, 0, 1], 3, 6)
    unit = root.unit_residue
    assert unit is not None
    assert unit % 7 == 3
    assert (unit**2 - 2) % modulus == 0
    first, second = q7.hensel_lift_factors([-2, 0, 1], [4, 1], [3, 1], 6)
    assert (first[0] * second[0]) % modulus == modulus - 2
    assert (first[0] + second[0]) % modulus == 0
    assert q7.newton_slopes([49, 0, 1]) == [(2, Fraction(1))]

    representative = q7.teichmuller(3, 6)
    assert representative.pow(7, 6) == representative
    assert representative.truncate(1) == q7(3, 1)
    assert q7.teichmuller(7, 6) == q7(0)
    with pytest.raises(ValueError):
        q7.hensel_lift_root([-2, 0, 1], 1, 6)


def test_galois_groups_splitting_and_cyclotomic_roots() -> None:
    cubic = [-2, 0, 0, 1]
    group = ant.galois_group(cubic)
    splitting = ant.splitting_field(cubic)

    assert (group.name, group.order, group.is_solvable) == ("S3", 6, True)
    assert splitting.degree == group.order
    assert [multiplicity for _, multiplicity in splitting.roots] == [1, 1, 1]
    permutations = {tuple(p) for p in splitting.automorphism_permutations()}
    assert permutations == {(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)}
    assert "Solvable by radicals" in group._repr_html_()
    assert "Distinct roots" in splitting._repr_html_()

    cyclotomic = ant.cyclotomic_radicals(8)
    assert len(cyclotomic.roots) == 4
    assert len(cyclotomic.definitions) == 1
    _, order, radicand = cyclotomic.definitions[0]
    assert (order, radicand) == (8, None)
    assert len(ant.radical_roots([-2, 0, 1]).roots) == 2


def test_elliptic_torsion_conductor_and_point_counts() -> None:
    curve = ant.EllipticCurveQ([0, 0, 0, -1, 0])
    torsion = curve.torsion_subgroup()
    assert curve.discriminant == 64
    assert curve.j_invariant == 1728
    assert curve.conductor() == 32
    assert curve.count_points(5) == 8
    assert curve.a_p(5) == -2
    assert curve.a_p(2) == 0
    assert torsion.invariant_factors == [2, 2]
    assert set(torsion.points) == {None, (0, 0), (1, 0), (-1, 0)}
    assert curve.add((1, 0), (0, 0)) == (-1, 0)
    assert curve.canonical_height((1, 0)) == (0.0, 0.0)
    assert "y^2=x^{3}-x" in curve._repr_latex_()
    assert "Rational torsion" in torsion._repr_html_()
    with pytest.raises(ValueError, match="good reduction"):
        curve.count_points(2)
    with pytest.raises(ValueError):
        ant.EllipticCurveQ([0, 0, 0, 0, 0])


def test_two_isogeny_descent_proves_positive_rank() -> None:
    curve = ant.EllipticCurveQ([0, 0, 0, -2, 0])
    descent = curve.two_isogeny_descent()
    assert descent.rank_bounds == (1, 1)
    assert descent.exact_rank == 1
    assert any(status == "witness" for _, status, _, _ in descent.curve_classes)
    assert "Two-isogeny descent" in descent._repr_html_()


@pytest.mark.parametrize(
    ("coefficients", "rank", "generators", "leading", "torsion"),
    [
        ([0, -1, 1, -10, -20], 0, [], 0.2538418608559107, 5),
        ([0, 0, 1, -1, 0], 1, [(0, 0)], 0.3059997738340523, 1),
        ([0, 1, 1, -2, 0], 2, [(0, 0), (-1, 1)], 0.7593165002884268, 1),
    ],
)
def test_analytic_rank_and_bsd(
    coefficients: list[int],
    rank: int,
    generators: list[tuple[int, int]],
    leading: float,
    torsion: int,
) -> None:
    curve = ant.EllipticCurveQ(coefficients)
    report = curve.bsd_invariants(generators, max_order=rank)
    assert report.analytic_rank.rank == rank
    assert report.analytic_rank.root_number == (-1) ** rank
    assert all(r.value == r.error_bound == 0 for r in report.analytic_rank.derivatives[:rank])
    assert report.torsion_order == torsion
    coefficient = report.leading_coefficient
    assert coefficient is not None
    assert math.isclose(coefficient.value, leading, rel_tol=1e-13)
    assert coefficient.error_bound <= Fraction(1, 2**56)
    sha = report.predicted_sha
    assert sha is not None and abs(sha.value - 1) <= sha.error_bound
    assert "Conditional numerical comparison" in report._repr_html_()
    assert coefficient._repr_latex_().startswith("$")


def test_elliptic_l_value_and_derivative_limits() -> None:
    curve = ant.EllipticCurveQ([0, 0, 1, -1, 0])
    assert curve.l_value().value == 0
    assert curve.l_value(-2).value == 0
    assert math.isclose(curve.l_derivative_at_one().value, 0.3059997738340523, rel_tol=1e-13)
    with pytest.raises(RuntimeError, match="coefficient cutoff"):
        curve.l_value(max_terms=1)


@pytest.mark.parametrize(
    ("coefficients", "rank", "torsion", "regulator"),
    [
        ([0, -1, 1, -10, -20], 0, 1, 1.0),
        ([0, 0, 1, -1, 0], 1, 0, 0.0511114082399688),
        ([0, 1, 1, -2, 0], 2, 0, 0.152460177943144),
        ([0, 0, 0, -1, 0], 0, 2, 1.0),
    ],
)
def test_mordell_weil_basis(
    coefficients: list[int], rank: int, torsion: int, regulator: float
) -> None:
    curve = ant.EllipticCurveQ(coefficients)
    basis = curve.mordell_weil_basis()
    assert basis.is_rank_certified and basis.is_saturated
    assert basis.rank_lower_bound == basis.rank_upper_bound == rank
    assert all(curve.contains(point) for point in basis.free_generators)
    assert len(basis.torsion_generators) == torsion
    assert math.isclose(basis.regulator, regulator, rel_tol=1e-13)
    assert "Certified rank" in basis._repr_html_()


def test_certified_rank_does_not_imply_saturation() -> None:
    curve = ant.EllipticCurveQ([0, 1, 1, -2, 0])
    basis = curve.mordell_weil_basis(max_prime_saturation=0)
    assert basis.is_rank_certified and not basis.is_saturated
    assert basis.saturation_index_bound == 2 and basis.saturation_primes_checked == []


def test_delta_hecke_and_exact_series_arithmetic() -> None:
    cusp = ant.ModularFormSpace(12, cusp=True)
    delta = ant.delta(8)
    e4 = ant.eisenstein_series(4, 8)
    e6 = ant.eisenstein_series(6, 8)

    assert ant.ModularFormSpace(12).dimension == 2
    assert cusp.dimension == 1
    assert cusp.sturm_bound() == 1
    assert cusp.cusp_basis(8) == [delta]
    assert delta.coefficients[:4] == [0, 1, -24, 252]
    assert (e4 * e4 * e4).coefficients[1] - (e6 * e6).coefficients[1] == 1728
    assert cusp.hecke(2, delta) == delta.scale(-24).truncate(4)
    assert delta.coefficient(8) is None
    assert "O(q" in delta._repr_latex_()
    assert "Dimension" in cusp._repr_html_()
    with pytest.raises(ValueError):
        ant.eisenstein_series(2, 8)
