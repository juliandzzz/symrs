"""Exact rational polynomials, algebraic roots, and extension factorization."""

from fractions import Fraction

import pytest
import symrs as sr


def rational_polynomial(text, variables):
    return sr.RationalPolynomial.parse(text, variables)


def test_parse_normalizes_and_exposes_components():
    rational = rational_polynomial("(3/4*x^2 + y + 4*y)/(1 + x)", ["x", "y"])

    assert rational.variables == ["x", "y"]
    assert rational.numerator == sr.polynomial("3/4*x^2 + 5*y", ["x", "y"])
    assert rational.denominator == sr.polynomial("1 + x", ["x", "y"])
    assert rational.to_expr().to_rational_polynomial(["x", "y"]) == rational


def test_parse_accepts_symbol_and_name_variables():
    x = sr.Symbol("x")

    assert sr.RationalPolynomial.parse("1/(x + 1)", [x]) == rational_polynomial(
        "1/(x + 1)", ["x"]
    )
    assert sr.RationalPolynomial.parse("(x^2 - 1)/(x - 1)", [x]) == rational_polynomial(
        "x + 1", ["x"]
    )


@pytest.mark.parametrize("count", [0, 1, 31, 32, 129])
def test_parse_batch_preserves_order_and_reduces_over_shared_variables(count):
    x = sr.Symbol("x")
    texts = [f"(x^2-{i * i})/(x+{i})" for i in range(1, count + 1)]
    results = sr.RationalPolynomial.parse_batch(iter(texts), iter(["y", x]))

    assert results == [sr.RationalPolynomial.parse(text, ["y", x]) for text in texts]
    assert all(r.variables == ["y", "x"] for r in results)
    assert all(r.denominator.to_expr() == 1 for r in results)
    assert [r.numerator.to_expr() for r in results] == [x - i for i in range(1, count + 1)]


@pytest.mark.parametrize("count", [4, 80])
@pytest.mark.parametrize("bad", ["x +", "y", "sin(x)"])
def test_parse_batch_reports_first_invalid_expression(count, bad):
    texts = ["x"] * count
    texts[2], texts[-1] = bad, "z"
    with pytest.raises(ValueError, match=r"texts\[2\]"):
        sr.RationalPolynomial.parse_batch(texts, ["x"])


def test_parse_batch_validates_variables_before_consuming_texts():
    texts = iter(["x"])
    with pytest.raises(ValueError, match="duplicate variable"):
        sr.RationalPolynomial.parse_batch(texts, ["x", sr.Symbol("x")])
    assert next(texts) == "x"


@pytest.mark.parametrize("bad", [5, None, b"x"])
def test_parse_batch_rejects_non_strings_with_index(bad):
    with pytest.raises(TypeError, match=r"texts\[1\]"):
        sr.RationalPolynomial.parse_batch(["x", bad], ["x"])


def test_cancel_removes_common_factors():
    rational = rational_polynomial("(x^2 - 1)/(x - 1)", ["x"])

    assert rational.numerator == sr.polynomial("x + 1", ["x"])
    assert rational.denominator == sr.polynomial("1", ["x"])
    assert rational.cancel() == rational


def test_constructor_cancels_numerator_and_denominator():
    numerator = sr.polynomial("x^2 - 1", ["x"])
    denominator = sr.polynomial("x - 1", ["x"])

    assert sr.RationalPolynomial(numerator, denominator) == rational_polynomial("x + 1", ["x"])


def test_arithmetic_is_exact_and_normalized():
    left = rational_polynomial("1/(x + 1)", ["x"])
    right = rational_polynomial("1/(x - 1)", ["x"])

    assert left + right == rational_polynomial("2*x/(x^2 - 1)", ["x"])
    assert left - right == rational_polynomial("-2/(x^2 - 1)", ["x"])
    assert left * right == rational_polynomial("1/(x^2 - 1)", ["x"])
    assert left / right == rational_polynomial("(x - 1)/(x + 1)", ["x"])
    assert left**2 == rational_polynomial("1/(x + 1)^2", ["x"])
    assert left**-1 == rational_polynomial("x + 1", ["x"])
    assert left**0 == rational_polynomial("1", ["x"])

    assert left + 1 == rational_polynomial("(x + 2)/(x + 1)", ["x"])
    assert 1 - left == rational_polynomial("x/(x + 1)", ["x"])
    assert 2 * left == rational_polynomial("2/(x + 1)", ["x"])
    assert 1 / left == rational_polynomial("x + 1", ["x"])


def test_expression_to_rational_polynomial_infers_or_uses_declared_variables():
    x = sr.Symbol("x")
    y = sr.Symbol("y")

    inferred = (x * y + 1).to_rational_polynomial()
    assert inferred.variables == ["x", "y"]

    declared = (x + y).to_rational_polynomial(["y", "x"])
    assert declared.variables == ["y", "x"]
    assert declared == rational_polynomial("x + y", ["y", "x"])

    with pytest.raises(ValueError, match="outside the declared variables"):
        (x + y).to_rational_polynomial(["x"])


def test_parse_and_conversion_reject_invalid_inputs():
    x = sr.Symbol("x")

    with pytest.raises(TypeError):
        sr.RationalPolynomial.parse("x")  # ty: ignore[missing-argument]
    with pytest.raises(ValueError, match="duplicate variable"):
        sr.RationalPolynomial.parse("x", ["x", "x"])
    with pytest.raises(ValueError, match="outside the declared variables"):
        sr.RationalPolynomial.parse("x + y", ["x"])
    with pytest.raises(ValueError, match="unsupported rational-function expression"):
        sr.func("sin", x).to_rational_polynomial(["x"])
    with pytest.raises(ValueError, match="zero polynomial"):
        rational_polynomial("1/(x + 1)", ["x"]) / rational_polynomial("0", ["x"])


def test_expression_root_certifies_cube_root_of_two():
    t = sr.Symbol("t")
    root = (t**3 - 2).root(0)

    assert isinstance(root, sr.AlgebraicRoot)
    assert root.index == 0
    assert root.minimal_polynomial == [Fraction(-2), Fraction(0), Fraction(0), Fraction(1)]
    assert root.to_expr().function_name() == "Root"

    approximation = root.evaluate({}, decimal_digit_precision=30)
    assert approximation.decimal_digits == 30
    assert float(approximation.real) == pytest.approx(2.0 ** (1.0 / 3.0), rel=1e-14)
    assert complex(approximation).real == pytest.approx(2.0 ** (1.0 / 3.0), rel=1e-14)

    default = root.evaluate({})
    assert default.decimal_digits == 32
    assert float(default.real) == pytest.approx(2.0 ** (1.0 / 3.0), rel=1e-14)


def test_root_uses_the_selected_polynomial_variable():
    x = sr.Symbol("x")
    root = (x**3 - 2).root(0, variable=x)

    expression = root.to_expr()
    assert expression.function_name() == "Root"
    assert expression.function_args()[0].free_symbols() == [x]


def test_root_rejects_unsupported_polynomials():
    x = sr.Symbol("x")
    a = sr.Symbol("a")

    with pytest.raises(ValueError, match="multiple variables"):
        (x**2 - a).root(0)
    with pytest.raises(ValueError, match="rational coefficients"):
        (x**2 - a).root(0, variable=x)
    with pytest.raises(ValueError, match="reducible"):
        (x**2 - 1).root(0)
    with pytest.raises(ValueError, match="outside the"):
        (x**3 - 2).root(1)
    with pytest.raises(ValueError, match="constant expression"):
        sr.Expr("2").root(0)


def test_root_evaluate_requires_empty_bindings_and_valid_precision():
    t = sr.Symbol("t")
    root = (t**3 - 2).root(0)

    with pytest.raises(ValueError, match="no free symbols"):
        root.evaluate({t: 1})
    with pytest.raises(ValueError, match="digits"):
        root.evaluate({}, decimal_digit_precision=0)


def test_expression_factor_over_algebraic_extension():
    x = sr.Symbol("x")
    extension = sr.AlgebraicExtension.sqrt(2)
    factored = (x**2 - 2).factor(extension=[extension])

    alpha = extension.generator
    assert factored == (x - alpha) * (x + alpha)
    for point in (-1.5, 0.5, 2.5):
        actual = complex(factored.evalf({x: point}))
        expected = complex((x**2 - 2).evalf({x: point}))
        assert actual == pytest.approx(expected, rel=1e-12)

    single = (x**2 - 2).factor(extension=extension)
    assert single == factored
    assert sr.factor(x**2 - 2, extension=extension) == factored
    with pytest.raises(TypeError):
        sr.factor(x**2 - 2, x, extension)  # ty: ignore[too-many-positional-arguments]


def test_polynomial_factor_over_algebraic_extension():
    x = sr.Symbol("x")
    polynomial = sr.polynomial(x**2 - 2, [x])
    extension = sr.AlgebraicExtension.sqrt(2)
    factored = polynomial.factor(extension=[extension])

    alpha = extension.generator
    assert factored == (x - alpha) * (x + alpha)
    for point in (-1.5, 0.5, 2.5):
        actual = complex(factored.evalf({x: point}))
        expected = complex((x**2 - 2).evalf({x: point}))
        assert actual == pytest.approx(expected, rel=1e-12)


def test_factor_without_extension_keeps_existing_contracts():
    x = sr.Symbol("x")

    assert (x**2 - 1).factor().expand() == x**2 - 1
    assert (x**2 - 1).factor(x).expand() == x**2 - 1
    assert sr.polynomial(x**2 - 1, [x]).factor().expand() == x**2 - 1


def test_factor_extension_rejects_parameters_and_unsupported_labels():
    x = sr.Symbol("x")
    y = sr.Symbol("y")

    with pytest.raises(ValueError, match="factor expects a polynomial in x"):
        (x**2 - y**2).factor(variable=x, extension=[sr.AlgebraicExtension.sqrt(2)])
    with pytest.raises(ValueError, match="unsupported extension label"):
        sr.factor(x**2 - 2, extension=[sr.func("sin", 2)])
    with pytest.raises(TypeError, match="extensions must be"):
        sr.factor(x**2 - 2, extension=[object()])  # ty: ignore[invalid-argument-type]
