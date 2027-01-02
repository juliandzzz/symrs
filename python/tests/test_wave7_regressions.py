"""End-to-end Python regressions for Wave 7 algebraic, HEP, ANT, and gravity fixes."""

from fractions import Fraction

import pytest
import symrs as sr
from symrs import ComplexBall, Expr, Matrix, S, algebra, ant, commutative, hep, ntheory, sqrt


def test_g45_lifted_resultant_plane_curve_and_parametric_groebner() -> None:
    x, y, s, t = S("x", "y", "s", "t")
    # G45a: algebraic resultant preserves standard Sylvester sign
    res = ntheory.resultant(x - sqrt(3), x**2 - s, x)
    assert (res - (3 - s)).expand() == 0

    # G45b: algebraic PlaneCurve singularities and Puiseux branches
    curve = algebra.PlaneCurve((y - sqrt(3)) ** 2 - x**3, x, y)
    sings = curve.singularities()
    assert len(sings) == 1
    assert sings[0].multiplicity == 2 and sings[0].delta == 1
    a = S("a")
    modulus, coords = sings[0].residue_representation(a)
    # Relative residue degree 1 over Q(sqrt(3)); substituting the root recovers (0, sqrt(3)).
    root = -modulus.subs({a: 0})
    assert coords[0].subs({a: root}).expand() == 0
    assert (coords[1].subs({a: root}) - sqrt(3)).expand() == 0
    branches = curve.puiseux_branches((0, sqrt(3)), 4)
    assert len(branches) == 1 and branches[0].ramification_index == 2

    # G45c: parametric groebner over Q(sqrt(3))(t)
    basis = algebra.groebner([x - sqrt(3) * t, y - x**2], [x, y], parameters=[t])
    assert any((g - (y - 3 * t**2)).cancel() == 0 for g in basis)


def test_g46a_indexed_root_binds_dummy_variable_and_lifts_in_groebner() -> None:
    x, y = S("x", "y")
    alpha = Expr("Root(x^4 + x - 1, 0)")
    beta = Expr("ComplexRoot(x^4 + x + 1, 0)")
    assert alpha.free_symbols() == [] and beta.free_symbols() == []
    assert alpha.subs({x: 7}) == alpha and beta.subs({x: 7}) == beta
    basis_real = algebra.groebner([y - alpha, y**4 + y - 1], [y])
    assert len(basis_real) == 1 and (basis_real[0] - (y - alpha)).expand() == 0
    basis_complex = algebra.groebner([y - beta, y**4 + y + 1], [y])
    assert len(basis_complex) == 1 and (basis_complex[0] - (y - beta)).expand() == 0


def test_g46b_polynomial_ideal_uses_grevlex_and_fast_univariate_saturation() -> None:
    x, y, z = S("x", "y", "z")
    ideal = commutative.PolynomialIdeal([x**2 + y**2 - 5, x * y - 2], [x, y])
    assert ideal.generators == ideal.groebner_basis("grevlex")
    sat = commutative.PolynomialIdeal([x**2 * y], [x, y]).saturate(x)
    assert sat.equals(commutative.PolynomialIdeal([y], [x, y]))
    assert commutative.PolynomialIdeal([x**2, x * y, z**2], [x, y, z]).krull_dimension() == 1


def test_g47b_guarded_complex_polylog_evaluates_inside_unit_disk() -> None:
    z = S("z")
    expr = sr.polylog(2, sr.Q(1, 3) + sr.I * sr.Q(1, 5))
    val = sr.evaluate_complex_ball(expr, precision=256)
    assert float(val.real.radius) < 1e-70 and float(val.imaginary.radius) < 1e-70
    sym_expr = sr.polylog(2, z + sr.I * sr.Q(1, 5))
    inside = ComplexBall.from_exact(Fraction(1, 4), 0, precision=128)
    val_sym = sr.evaluate_complex_ball(sym_expr, {z: inside}, precision=128)
    assert float(val_sym.real.radius) < 1e-30
    outside = ComplexBall.from_exact(Fraction(5, 4), 0, precision=128)
    with pytest.raises(ValueError):
        sr.evaluate_complex_ball(sym_expr, {z: outside}, precision=128)


def test_g48a_and_g48b_ray_class_group_and_parametric_frobenius() -> None:
    nf = ant.NumberField([6, 0, 1])
    assert ant.RayClassGroup(nf, [[12, 0]]).order == 48
    assert ant.RayClassGroup(nf, [[24, 0]]).order == 192

    u, m = S("u", "m")
    osc = hep.PicardFuchsOperator(u, [m, 0, 1])
    basis = osc.frobenius(0, 4)
    assert basis.first.coefficients[:3] == [1, 0, -m / 2]
    assert basis.second.coefficients[:3] == [1, 0, -m / 6]
    log_basis = hep.PicardFuchsOperator(u, [-m, 1, u]).frobenius(0, 3)
    assert log_basis.is_logarithmic
    assert log_basis.first.coefficients[:2] == [1, m]
    assert log_basis.second.coefficients[:2] == [0, -2 * m]
    assert log_basis.nome(1)[2] == -2 * m


def test_g49_matrix_determinant_jet_and_mp_exact_rational_input() -> None:
    t = S("t")
    mat = Matrix([[1 / (1 - t), t], [t**2, 1 + t]])
    jet = mat.determinant_jet(t, 4)
    # det = (1+t)/(1-t) - t^3 = 1 + 2t + 2t^2 + t^3 + O(t^4), preserving nonzero(-1 + t)
    assert (jet.without_conditions() - (1 + 2 * t + 2 * t**2 + t**3)).expand() == 0
    assert "nonzero(-1 + t)" in jet.conditions
    series = hep.MpLaurentSeries(0, [Fraction(1, 8), ('-1/4', '3/8')], 128)
    assert series.coefficients == [("0.125", "0"), ("-0.25", "0.375")]
