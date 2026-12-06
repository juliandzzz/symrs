"""Behavioural tests for the Goncharov hyperlogarithm bindings."""

from __future__ import annotations

import cmath
import math
from fractions import Fraction

import pytest
import symrs
import symrs.hep as hep
from symrs import S

LNI2 = math.log(2.0)
ZETA3 = 1.2020569031595943


def rational_tuple(expression: symrs.Expr) -> tuple[int, int]:
    """Returns an exact rational as a Python integer pair."""
    value = expression.as_rational()
    assert value is not None, f"expected a rational expression, got {expression}"
    return (int(value[0]), int(value[1]))


def word_letters(word: hep.HyperlogWord) -> list[tuple[int, int]]:
    """Returns the rational letters of a word."""
    return [rational_tuple(letter) for letter in word.letters]


def test_word_construction_and_metadata() -> None:
    word = hep.HyperlogWord([0, 1, symrs.rational(1, 2)])
    assert word.weight == 3
    assert not word.is_empty
    assert word_letters(word) == [(0, 1), (1, 1), (1, 2)]
    assert hep.HyperlogWord().is_empty
    assert hep.HyperlogWord([]) == hep.HyperlogWord()
    assert hep.HyperlogWord([0]) != hep.HyperlogWord([1])


def test_word_to_expr_recognizes_classical_forms() -> None:
    x = S("x")
    assert rational_tuple(hep.HyperlogWord().to_expr(x)) == (1, 1)

    logarithm = hep.HyperlogWord([0]).to_expr(x)
    assert logarithm.function_name() == "Log"
    assert logarithm.function_args()[0].symbol_name() == "x"

    dilogarithm = hep.HyperlogWord([0, 1]).to_expr(x)
    assert dilogarithm.kind() == "mul"
    factors = dilogarithm.operands()
    rationals = [factor for factor in factors if factor.kind() == "rational"]
    polylogs = [factor for factor in factors if factor.function_name() == "PolyLog"]
    assert [rational_tuple(factor) for factor in rationals] == [(-1, 1)]
    assert len(polylogs) == 1
    order, argument = polylogs[0].function_args()
    assert rational_tuple(order) == (2, 1)
    assert argument.symbol_name() == "x"

    formal = hep.HyperlogWord([0, 1, 0]).to_expr(x)
    assert formal.function_name() == "G"
    assert [rational_tuple(argument) for argument in formal.function_args()[:3]] == [
        (0, 1),
        (1, 1),
        (0, 1),
    ]
    assert formal.function_args()[3].symbol_name() == "x"


def test_shuffle_enumerates_interleavings() -> None:
    left = hep.HyperlogWord([1])
    right = hep.HyperlogWord([0])
    shuffled = left.shuffle(right)
    assert len(shuffled) == 2
    assert hep.HyperlogWord([1, 0]) in shuffled
    assert hep.HyperlogWord([0, 1]) in shuffled
    assert left.shuffle(hep.HyperlogWord()) == [left]


def test_shuffle_product_keeps_equal_word_multiplicity() -> None:
    word = hep.HyperlogWord([0])
    product = word * word
    assert len(product.terms) == 1
    shuffled, coefficient = product.terms[0]
    assert shuffled == hep.HyperlogWord([0, 0])
    assert rational_tuple(coefficient) == (2, 1)

    expression = hep.HyperlogExpr.from_word(word)
    assert expression * expression == product


def test_shuffle_product_matches_pointwise_product() -> None:
    point = 0.37
    left = hep.HyperlogWord([0, 1])
    right = hep.HyperlogWord([2, 1])
    product = left * right
    assert product.evaluate_real(point) == pytest.approx(
        left.evaluate_real(point) * right.evaluate_real(point),
        rel=1.0e-11,
    )
    assert product == right * left


def test_expression_construction_and_terms() -> None:
    word = hep.HyperlogWord([0, 1])
    expression = hep.HyperlogExpr.from_word(word)
    assert len(expression.terms) == 1
    term_word, coefficient = expression.terms[0]
    assert term_word == word
    assert rational_tuple(coefficient) == (1, 1)
    assert hep.HyperlogExpr(word) == expression
    assert hep.HyperlogExpr([(word, 2)]) == hep.HyperlogExpr([(word, 2)])
    assert hep.HyperlogExpr([(word, 2)]) != expression


def test_expression_addition_and_evaluation() -> None:
    zero = hep.HyperlogWord([0])
    one = hep.HyperlogWord([1])
    combined = hep.HyperlogExpr.from_word(zero) + hep.HyperlogExpr.from_word(one)
    point = 0.5
    assert len(combined.terms) == 2
    assert combined.evaluate_real(point) == pytest.approx(2.0 * math.log(point))

    weighted = hep.HyperlogExpr([(zero, 2), (one, 3)])
    assert weighted.evaluate_real(point) == pytest.approx(5.0 * math.log(point))
    complex_point = complex(0.4, 0.1)
    assert weighted.evaluate_complex(complex_point) == pytest.approx(
        2.0 * cmath.log(complex_point) + 3.0 * cmath.log(1.0 - complex_point),
        rel=1.0e-12,
    )


def test_regularization_reconstructs_the_word() -> None:
    word = hep.HyperlogWord([1, 0, 0])
    terms = word.regularize()
    assert [(power, word_letters(term_word), rational_tuple(coefficient)) for power, term_word, coefficient in terms] == [
        (0, [(0, 1), (0, 1), (1, 1)], (1, 1)),
        (1, [(0, 1), (1, 1)], (-1, 1)),
        (2, [(1, 1)], (1, 1)),
    ]

    point = 0.41
    reconstructed = 0.0
    for power, term_word, coefficient in terms:
        factor = coefficient.eval_f64({})
        reconstructed += (
            factor
            * math.log(point) ** power
            / math.factorial(power)
            * term_word.evaluate_real(point)
        )
    assert reconstructed == pytest.approx(word.evaluate_real(point), rel=1.0e-11)


def test_normalize_to_one_scales_letters() -> None:
    assert hep.HyperlogWord([0, 4]).normalize_to_one(2) == hep.HyperlogWord([0, 2])
    assert hep.HyperlogWord([0, 4]).normalize_to_one(Fraction(2, 1)) == hep.HyperlogWord([0, 2])
    with pytest.raises(ValueError):
        hep.HyperlogWord([1, 0]).normalize_to_one(2)
    with pytest.raises(ValueError):
        hep.HyperlogWord([1]).normalize_to_one(0)


def test_differentiation_matches_the_word_derivative() -> None:
    x = S("x")
    derivative = hep.HyperlogWord([1, 2]).differentiate(x)
    assert len(derivative.terms) == 1
    term_word, _ = derivative.terms[0]
    assert term_word == hep.HyperlogWord([2])

    point = 0.5
    expected = math.log(1.0 - point / 2.0) / (point - 1.0)
    assert derivative.evaluate_real(point, variable=x) == pytest.approx(expected, rel=1.0e-11)

    complex_point = complex(0.4, 0.1)
    expected_complex = hep.HyperlogWord([2]).evaluate_complex(complex_point) / (
        complex_point - 1.0
    )
    assert derivative.evaluate_complex(complex_point, variable=x) == pytest.approx(
        expected_complex, rel=1.0e-11
    )
    with pytest.raises(ValueError):
        hep.HyperlogWord([x]).differentiate("x")


def test_word_evaluates_logarithms_and_dilogarithms() -> None:
    assert hep.HyperlogWord([0]).evaluate_real(0.5) == pytest.approx(-LNI2)
    assert hep.HyperlogWord([0, 1]).evaluate_real(0.5) == pytest.approx(
        -(math.pi**2 / 12.0 - 0.5 * LNI2**2)
    )
    assert hep.HyperlogWord([0, 1]).evaluate_real(1.0) == pytest.approx(-(math.pi**2) / 6.0)
    point = complex(0.3, 0.2)
    assert hep.HyperlogWord([0]).evaluate_complex(point) == pytest.approx(cmath.log(point))


def test_word_evaluates_complex_letters() -> None:
    letter = 2 + symrs.I
    word = hep.HyperlogWord([letter])
    point = complex(0.3, 0.2)
    expected = cmath.log(1.0 - point / (2.0 + 1.0j))
    assert word.evaluate_complex(point) == pytest.approx(expected, rel=1.0e-12)
    with pytest.raises(ValueError):
        word.evaluate_real(0.5)


def test_expression_rejects_symbolic_coefficients() -> None:
    word = hep.HyperlogWord([0])
    expression = hep.HyperlogExpr([(word, S("a"))])
    with pytest.raises(ValueError):
        expression.evaluate_real(0.5)


def test_integration_zero_to_infinity() -> None:
    x = S("x")
    logarithm = symrs.func("G", -1, x)
    integrand = logarithm * (1 + x) ** -2
    assert rational_tuple(hep.integrate_zero_to_infinity(integrand, "x")) == (1, 1)


def test_integration_divergence_checks() -> None:
    x = S("x")
    inverse = x**-1
    with pytest.raises(ValueError, match="uncanceled"):
        hep.integrate_zero_to_infinity(inverse, "x")
    assert rational_tuple(
        hep.integrate_zero_to_infinity(inverse, "x", check_divergences=False)
    ) == (0, 1)
    with pytest.raises(ValueError, match="pole"):
        hep.integrate_zero_to_infinity((x - 1) ** -1, "x")


def test_integration_parametric_cheng_wu_projection() -> None:
    w, x, y, z = S("w", "x", "y", "z")
    integrand = (w + x + y + z) ** -4
    result = hep.integrate_parametric(integrand, ["w", "x", "y", "z"])
    assert rational_tuple(result) == (1, 6)
    with pytest.raises(ValueError):
        hep.integrate_parametric(integrand, [])


def test_kite_period_massless_and_validation() -> None:
    massless = hep.kite_period(2)
    assert massless.kind() == "mul"
    factors = massless.operands()
    rationals = [factor for factor in factors if factor.kind() == "rational"]
    zetas = [factor for factor in factors if factor.function_name() == "Zeta"]
    assert [rational_tuple(factor) for factor in rationals] == [(3, 1)]
    assert len(zetas) == 1
    assert rational_tuple(zetas[0].function_args()[0]) == (3, 1)
    assert hep.kite_period(Fraction(2, 1), Fraction(0, 1), Fraction(0, 1)).kind() == "mul"
    with pytest.raises(ValueError):
        hep.kite_period(0)
    with pytest.raises(ValueError):
        hep.kite_period(2, -1)


def numeric_value(expression: symrs.Expr):
    """Evaluates a kite expression with the native hyperlogarithm bindings."""
    kind = expression.kind()
    if kind == "rational":
        numerator, denominator = expression.as_rational()
        return int(numerator) / int(denominator)
    if kind == "add":
        return sum(numeric_value(operand) for operand in expression.operands())
    if kind == "mul":
        product = 1.0
        for operand in expression.operands():
            product *= numeric_value(operand)
        return product
    if kind == "pow":
        base, exponent = expression.power()
        return numeric_value(base) ** int(exponent)
    if kind == "function":
        name = expression.function_name()
        arguments = expression.function_args()
        if name == "Pi" and not arguments:
            return math.pi
        if name == "Log":
            return cmath.log(numeric_value(arguments[0]))
        if name == "PolyLog":
            numerator, denominator = arguments[0].as_rational()
            weight = int(numerator) // int(denominator)
            return hep.polylog(weight, numeric_value(arguments[1]))
        if name == "Zeta":
            numerator, denominator = arguments[0].as_rational()
            order = int(numerator) // int(denominator)
            return hep.zeta_real(float(order))
        if name == "G":
            endpoint = numeric_value(arguments[-1])
            letters = arguments[:-1]
            if isinstance(endpoint, complex):
                return hep.HyperlogWord(letters).evaluate_complex(endpoint)
            return hep.HyperlogWord(letters).evaluate_real(float(endpoint))
        raise AssertionError(f"unsupported kite function {name}")
    raise AssertionError(f"unsupported kite expression kind {kind}")


def test_kite_period_massive_matches_independent_quadrature() -> None:
    value = numeric_value(hep.kite_period(2, 1, 3))
    if isinstance(value, complex):
        assert abs(value.imag) < 1.0e-9
        value = value.real
    assert value == pytest.approx(1.069892251674597, abs=1.0e-9)


def test_batch_evaluation_preserves_order_and_determinism() -> None:
    weights = [0.0, 1.0]
    points = [complex(0.05 + 0.009 * index, 0.0) for index in range(96)]
    batch = hep.evaluate_hyperlog_points_parallel(weights, points)
    assert len(batch) == len(points)
    word = hep.HyperlogWord([0, 1])
    for value, point in zip(batch, points):
        assert value == pytest.approx(word.evaluate_complex(point), rel=1.0e-12, abs=1.0e-14)
    assert hep.evaluate_hyperlog_points_parallel(weights, points) == batch
    assert hep.evaluate_hyperlog_points_parallel([0, 1], [0.25, 0.5]) == pytest.approx(
        [word.evaluate_complex(0.25), word.evaluate_complex(0.5)]
    )


def test_batch_evaluation_names_the_failing_point() -> None:
    with pytest.raises(ValueError, match="point 2"):
        hep.evaluate_hyperlog_points_parallel([0.5], [0.25, 0.4, 0.75])


def test_numeric_polylog_and_zeta() -> None:
    assert hep.polylog(1, 0.5) == pytest.approx(LNI2)
    assert hep.polylog(2, 0.5) == pytest.approx(math.pi**2 / 12.0 - 0.5 * LNI2**2)
    assert hep.polylog(3, 1.0) == pytest.approx(ZETA3)
    assert hep.zeta_real(2.0) == pytest.approx(math.pi**2 / 6.0)
    assert hep.zeta_real(0.5) == pytest.approx(-1.4603545088095868)
    assert hep.polylog(4, 0.5) == pytest.approx(0.5174790616738994)
    with pytest.raises(ValueError):
        hep.polylog(5, 0.5)
    with pytest.raises(ValueError):
        hep.zeta_real(1.0)
    with pytest.raises(ValueError):
        hep.zeta_real(-1.0)


def test_expression_regularization_folds_coefficients() -> None:
    expression = hep.HyperlogExpr(
        [
            (hep.HyperlogWord([1, 0]), 2),
            (hep.HyperlogWord([0]), 1),
        ]
    )
    terms = expression.regularize()
    got = sorted(
        (power, tuple(word_letters(term_word)), rational_tuple(coefficient))
        for power, term_word, coefficient in terms
    )
    assert got == sorted(
        [
            (0, ((0, 1), (1, 1)), (-2, 1)),
            (1, ((1, 1),), (2, 1)),
            (1, (), (1, 1)),
        ]
    )

    point = 0.43
    reconstructed = 0.0
    for power, term_word, coefficient in terms:
        reconstructed += (
            coefficient.eval_f64({})
            * math.log(point) ** power
            / math.factorial(power)
            * term_word.evaluate_real(point)
        )
    assert reconstructed == pytest.approx(expression.evaluate_real(point), rel=1.0e-11)


def test_expression_normalize_to_one_scales_every_word() -> None:
    expression = hep.HyperlogExpr(
        [
            (hep.HyperlogWord([0, 4]), 2),
            (hep.HyperlogWord([2]), 3),
        ]
    )
    normalized = expression.normalize_to_one(2)
    assert len(normalized.terms) == 2
    first_word, first_coefficient = normalized.terms[0]
    second_word, second_coefficient = normalized.terms[1]
    assert first_word == hep.HyperlogWord([0, 2])
    assert rational_tuple(first_coefficient) == (2, 1)
    assert second_word == hep.HyperlogWord([1])
    assert rational_tuple(second_coefficient) == (3, 1)
    assert hep.HyperlogExpr().normalize_to_one(2).terms == []
    with pytest.raises(ValueError):
        hep.HyperlogExpr([(hep.HyperlogWord([1, 0]), 1)]).normalize_to_one(2)