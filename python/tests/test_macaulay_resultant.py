"""Exact projective resultants over the rationals and polynomial parameter rings."""

from __future__ import annotations

import pytest
import symrs as sr
from symrs import macaulay_resultant, symbols


@pytest.mark.parametrize("parameter", [0, 1, 2])
def test_hesse_cubic_gradient(parameter: int) -> None:
    x, y, z = coords = symbols("x y z")
    cubic = x**3 + y**3 + z**3 - 3 * parameter * x * y * z
    gradient = (cubic.diff(v) for v in coords)
    result = macaulay_resultant(polys=gradient, vars=coords)
    assert isinstance(result, sr.Expr)
    assert result == 3**12 * (1 - parameter**3) ** 3


def test_parametric_cubic_powers_and_coordinate_order() -> None:
    a, b, c, v = symbols("a b c v")
    forms = [a**3, b**3, sr.polynomial(v * c**3)]
    assert macaulay_resultant(forms, [a, b, c]) == v**9
    assert macaulay_resultant(forms, [b, a, c]) == -(v**9)
    assert macaulay_resultant(["a*x", "y"], ["x", "y"]) == a


def test_hesse_quadrics_with_polynomial_parameters() -> None:
    x, y, z, p, q = symbols("x y z p q")
    u = (p**2 + q) / 2
    forms = [x**2 - u * y * z, y**2 - q * x * z, z**2 - p * x * y]
    result = macaulay_resultant(forms, [x, y, z])
    assert result == ((1 - u * p * q) ** 3).expand()


def test_cubic_determinant_ratio_at_singular_and_regular_fibers() -> None:
    x, y, z = coords = symbols("x y z")
    p, q = symbols("p q")
    # The extraneous minor vanishes at p=0. The polynomial quotient does not.
    forms = [p * x**3 - y**3, q * y**3 - z**3, z**3 - x**3 / 2]
    result = macaulay_resultant(forms, coords)
    assert result.conditions == []
    assert result == ((p * q - sr.Q(1, 2)) ** 9).expand()
    for fiber in ({p: 0, q: 2}, {p: 1, q: sr.Q(1, 2)}, {p: sr.Q(-2, 3), q: 5}):
        assert result.subs(fiber) == macaulay_resultant([f.subs(fiber) for f in forms], coords)


def test_identically_singular_parametric_minor() -> None:
    x, y, z, p, q = symbols("x y z p q")
    coords = [x, y, z]
    forms = [(p + q) * y**2, z**2 - q * y**2]
    assert macaulay_resultant([*forms, x**2], coords) == ((p + q) ** 4).expand()
    assert macaulay_resultant([*forms, x * z], coords) == 0


def test_symbolic_coefficient_must_be_an_unconditional_polynomial() -> None:
    x, y, p = symbols("x y p")
    with pytest.raises(ValueError, match="domain"):
        macaulay_resultant([x * (p / p), y], [x, y])


def test_exact_coefficients_and_ordered_coordinates() -> None:
    x, y = symbols("x y")
    forms = [sr.polynomial(x / 2 + y), "3*y"]
    assert sr.ntheory.macaulay_resultant(forms, ["x", "y"]) == sr.Q(3, 2)
    assert macaulay_resultant(forms, [y, x]) == sr.Q(-3, 2)


def test_singular_extraneous_minor_does_not_decide_the_resultant() -> None:
    x, y, z = coords = symbols("x y z")
    # Both determinant quotients specialize to 0/0. Only the second system
    # vanishes at [1:0:0], a common root outside the chart z = 1.
    assert macaulay_resultant([y**2, z**2, x**2], coords) == 1
    assert macaulay_resultant([y**2, z**2, x * z], coords) == 0


@pytest.mark.parametrize(
    ("forms", "coords", "reason"),
    [
        ([], [], "one form per coordinate"),
        (["x"], ["x", "y"], "one form per coordinate"),
        (["x", "y"], ["x", "x"], "distinct"),
        (["p*x + y^2", "y"], ["x", "y"], "homogeneous"),
        (["p", "y"], ["x", "y"], "positive degree"),
        (["x/p", "y"], ["x", "y"], "domain|polynomial"),
        (["x+x^2", "y"], ["x", "y"], "homogeneous"),
        ([0], ["x"], "nonzero"),
        ([1], ["x"], "positive degree"),
        (["1/x"], ["x"], "polynomial"),
    ],
)
def test_invalid_forms_and_coordinates(forms, coords, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        macaulay_resultant(forms, coords)


def test_cancellation_reaches_the_resultant() -> None:
    x, y = symbols("x y")
    forms = [sr.polynomial(x), sr.polynomial(y)]
    token = sr.CancellationToken()
    with sr.with_cancellation(token):
        token.cancel()
        with pytest.raises(RuntimeError, match="cancelled"):
            macaulay_resultant(forms, [x, y])
