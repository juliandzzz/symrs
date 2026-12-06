"""Python contracts for exact modular symbols, class fields, and arithmetic solvers."""

from fractions import Fraction

import pytest
from symrs import ant


def test_level_11_cuspidal_hecke_eigenvalues():
    symbols = ant.ModularSymbols(11)
    assert len(symbols.cuspidal_basis()) == symbols.cuspidal_dimension == 1
    assert len(symbols.hecke_matrix(2)) == symbols.dimension == 2
    for prime, expected in [(2, -2), (3, -1), (5, 1)]:
        assert symbols.hecke_matrix(prime, cuspidal=True) == [[Fraction(expected)]]
    assert "Cuspidal dimension" in symbols._repr_html_()


def test_level_23_has_one_quadratic_newform_component():
    symbols = ant.ModularSymbols(23)
    assert len(symbols.cuspidal_basis()) == symbols.cuspidal_dimension == 2
    (component,) = symbols.newform_decomposition([(2, 1)])
    assert component.eigenpolynomial == [-1, 1, 1]
    assert len(component.basis) == 2
    assert all(len(row) == symbols.dimension for row in component.basis)
    assert "X^{2}+X-1" in component._repr_latex_()


def test_hilbert_class_polynomial_minus_23_has_exact_coefficients():
    coefficients = ant.hilbert_class_polynomial(-23)
    assert coefficients == [12_771_880_859_375, -5_151_296_875, 3_491_750, 1]
    assert all(isinstance(value, int) for value in coefficients)


def test_ray_group_over_rationals_has_conductor_and_artin_map():
    rationals = ant.NumberField([0, 1])
    ray = ant.RayClassGroup(rationals, [[40]], real_places=[0])
    assert ray.modulus == ray.conductor == ([[40]], [0])
    assert ray.order == 16
    assert ray.invariant_factors == [2, 2, 4]
    assert ray.artin([[3]]) == ray.frobenius(3)
    assert ray.residue_degree(3) == 4
    assert ray.splits_completely(41)
    assert "Finite conductor norm" in ray._repr_html_()
    with pytest.raises(ValueError, match="coprime to the conductor"):
        ray.frobenius(2)


def test_kedlaya_genus_two_point_count_and_weil_functional_equation():
    prime = 5
    curve = ant.HyperellipticCurve(prime, [1, 0, -4, 0, 0, 1])
    zeta = ant.kedlaya_zeta(curve)
    brute_count = 1 + sum(
        (y * y - (x**5 + x**2 + 1)) % prime == 0 for x in range(prime) for y in range(prime)
    )
    assert curve.genus == 2 and zeta.field_size == prime
    assert ant.kedlaya_point_count(curve) == zeta.point_count == brute_count == 5
    assert zeta.numerator == [1, -1, 0, -5, 25]
    for j in range(curve.genus + 1):
        assert zeta.numerator[2 * curve.genus - j] == prime ** (curve.genus - j) * zeta.numerator[j]
    assert [len(row) for row in zeta.frobenius_residues] == [4] * 4
    assert zeta.frobenius_precision > zeta.frobenius_scale >= 0
    assert "g(C)=2" in curve._repr_latex_()
    assert "Z(T)" in zeta._repr_latex_()
    assert "Projective point count" in zeta._repr_html_()


def test_kedlaya_uses_field_size_frobenius_over_a_quadratic_extension():
    # The field generator a has nonsquare norm 2, so a Q(x) is a quadratic twist.
    curve = ant.HyperellipticCurve.over_extension(
        5, [2, 0, 1], [[0, 1], [], [0, 1], [], [], [0, 1]]
    )
    zeta = ant.kedlaya_zeta(curve)
    assert (curve.prime, curve.extension_degree, curve.field_size) == (5, 2, 25)
    assert zeta.numerator == [1, 1, 40, 25, 625]
    assert zeta.point_count == 27


def test_thue_cubic_has_both_integral_solutions():
    assert ant.solve_thue([-2, 0, 0, 1], 1) == [(-1, -1), (1, 0)]


def test_s_unit_two_and_three_returns_all_21_ordered_solutions():
    expected = set()
    for a, b, c in [(1, 1, 2), (1, 2, 3), (1, 3, 4), (1, 8, 9)]:
        for u in (Fraction(a, c), Fraction(c, a), Fraction(c, b)):
            v = 1 - u
            expected.update(((u, v), (v, u)))
    actual = ant.solve_s_unit([2, 3])
    assert len(actual) == 21 and set(actual) == expected
