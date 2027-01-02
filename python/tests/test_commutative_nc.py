from fractions import Fraction

import pytest
from symrs import E, Expr, Symbol
from symrs.commutative import (
    NcGroebnerLimits,
    NcPolynomial,
    PolynomialIdeal,
    affine_hilbert_polynomial,
    eliminate_variables,
    graded_betti_table,
    hilbert_polynomial,
    hilbert_series,
    ideal_quotient,
    ideal_saturation,
    ideal_saturation_ideal,
    krull_dimension,
    multivariate_syzygy_generators,
    nc_groebner_basis,
    nc_normal_form,
    primary_decomposition,
    radical_contains,
    schreyer_resolution,
    zero_dimensional_primary_decomposition,
    zero_dimensional_radical,
)


def test_ideal_quotient_and_saturation_distinguish_one_power_from_all() -> None:
    x = Symbol("x")
    y = Symbol("y")
    ideal = PolynomialIdeal([x**2 * y], [y, x])
    divisor = PolynomialIdeal([x], [x, y])

    assert ideal_quotient(ideal, divisor).equals(PolynomialIdeal([x * y], [x, y]))
    saturated = PolynomialIdeal([y], [x, y])
    assert ideal_saturation(ideal, x).equals(saturated)
    assert ideal_saturation_ideal(ideal, divisor).equals(saturated)


def test_elimination_contracts_the_ring() -> None:
    ideal = PolynomialIdeal(["x - y", "y^2 - 1"], ["x", "y"])

    result = eliminate_variables(ideal, ["x"])

    assert result.variables == ["y"]
    assert result.equals(PolynomialIdeal(["y^2 - 1"], ["y"]))
    assert result.normal_form("y^3") == Symbol("y")


def test_zero_dimensional_radical_removes_multiplicity() -> None:
    ring = ["x", "y"]
    ideal = PolynomialIdeal(["(x - 1)^2", "y^2"], ring)

    assert not ideal.contains("x - 1")
    assert radical_contains(ideal, "x - 1")
    assert not radical_contains(ideal, "x")
    assert zero_dimensional_radical(ideal).equals(PolynomialIdeal(["x - 1", "y"], ring))


def test_hilbert_series_and_polynomials_keep_exact_coefficients() -> None:
    ring = ["x", "y", "z"]
    ideal = PolynomialIdeal(["x^2"], ring)
    series = hilbert_series(ideal)

    assert series.numerator == [1, 0, -1]
    assert series.denominator_exponent == 3
    assert series.degree == 2
    assert series.krull_dimension == krull_dimension(ideal) == 2
    assert hilbert_polynomial(ideal).coefficients == [Fraction(1), Fraction(2)]
    assert affine_hilbert_polynomial(ideal).evaluate(10**30) == Fraction((10**30 + 1) ** 2)
    unrestricted = hilbert_polynomial(PolynomialIdeal([], ring))
    assert unrestricted.coefficients == [Fraction(1), Fraction(3, 2), Fraction(1, 2)]
    assert krull_dimension(PolynomialIdeal([1], ring)) is None


def test_gtz_preserves_an_embedded_associated_prime() -> None:
    ring = ["x", "y"]
    ideal = PolynomialIdeal(["x^2", "x*y"], ring)
    prime_line = PolynomialIdeal(["x"], ring)
    prime_origin = PolynomialIdeal(["x", "y"], ring)

    components = primary_decomposition(ideal)

    assert len(components) == 2
    assert any(
        part.associated_prime.equals(prime_line) and part.primary.equals(prime_line)
        for part in components
    )
    embedded = next(part for part in components if part.associated_prime.equals(prime_origin))
    assert embedded.primary.contains("x^2")
    assert not embedded.primary.contains("x")


def test_zero_dimensional_primary_decomposition_preserves_multiplicity() -> None:
    ideal = PolynomialIdeal(["(x - 1)^2*(x + 1)"], ["x"])
    components = zero_dimensional_primary_decomposition(ideal)

    assert len(components) == 2
    doubled = next(part for part in components if part.associated_prime.contains("x - 1"))
    assert doubled.primary.contains("(x - 1)^2")
    assert not doubled.primary.contains("x - 1")


def test_syzygies_preserve_the_original_generator_coordinates() -> None:
    x = Symbol("x")
    y = Symbol("y")
    syzygies = multivariate_syzygy_generators([x, y, 0], [x, y])

    assert len(syzygies) == 2
    assert [Expr(0), Expr(0), Expr(1)] in syzygies
    for a, b, _ in syzygies:
        assert (a * x + b * y).expand() == 0


def test_schreyer_differentials_and_minimal_betti_numbers() -> None:
    generators = ["x^2", "x*y", "y^2"]
    variables = ["x", "y"]

    resolution = schreyer_resolution(generators, variables)
    presentation, relations = resolution.differentials
    assert (presentation.shape, relations.shape) == ((1, 3), (3, 2))
    assert resolution.shifts == [[0], [2, 2, 2], [3, 3]]
    for relation in relations.columns:
        composed = sum((col[0] * entry for col, entry in zip(presentation.columns, relation)), E(0))
        assert composed.expand() == 0

    table = graded_betti_table(generators, variables)
    assert table.projective_dimension == 2
    assert [table.get(0, 0), table.get(1, 2), table.get(2, 3), table.get(3, 4)] == [1, 3, 2, 0]
    assert resolution.betti_table is not None
    assert resolution.betti_table.column(2) == {3: 2}


def test_ideal_rejects_values_outside_the_declared_ring() -> None:
    with pytest.raises(ValueError, match="undeclared ring variable"):
        PolynomialIdeal(["x"], ["y"])
    with pytest.raises(ValueError, match="identical declared variable lists"):
        ideal_quotient(PolynomialIdeal(["x"], ["x"]), PolynomialIdeal(["y"], ["y"]))
    with pytest.raises(ValueError, match="zero-dimensional"):
        zero_dimensional_radical(PolynomialIdeal(["x"], ["x", "y"]))


def test_nc_polynomial_keeps_word_order_and_arbitrary_rationals() -> None:
    coefficient = Fraction(10**120 + 1, 3)
    a = NcPolynomial([(("alpha",), coefficient)])
    b = NcPolynomial([((Symbol("beta"),), 1)])

    assert (a * b).terms == [(("alpha", "beta"), coefficient)]
    assert a * b != b * a
    assert not (a + a.scale(-1))
    with pytest.raises(TypeError, match="word must be an iterable of letters"):
        NcPolynomial([("alpha", 1)])


def test_weyl_algebra_has_the_ordered_pbw_normal_forms() -> None:
    x = NcPolynomial([(("x",), 1)])
    y = NcPolynomial([(("y",), 1)])
    one = NcPolynomial([((), 1)])
    relation = x * y - y * x - one

    basis = nc_groebner_basis(iter([relation]))
    assert nc_normal_form(y * y * x * x, basis) == x * x * y * y - (x * y).scale(4) + one.scale(2)
    assert basis.contains(x * relation * y)
    assert not basis.contains(one)

    reverse_basis = nc_groebner_basis([relation], order="degree_right_lex")
    assert reverse_basis.normal_form(x * x * y * y) == y * y * x * x + (y * x).scale(4) + one.scale(
        2
    )


def test_universal_enveloping_sl2_resolves_the_cubic_overlap() -> None:
    e, f, h = [NcPolynomial([((letter,), 1)]) for letter in "efh"]
    relations = [e * f - f * e - h, h * e - e * h - e.scale(2), h * f - f * h + f.scale(2)]

    basis = nc_groebner_basis(relations)

    assert len(basis.polynomials) == 3
    assert basis.normal_form(h * f * e) == e * f * h - h * h
    assert basis.contains(e * e * f - f * e * e - (e * h).scale(2) - e.scale(2))


def test_nc_groebner_limits_do_not_return_a_partial_basis() -> None:
    relation = NcPolynomial([(("y", "x"), 1), (("x", "y"), -1)])
    with pytest.raises(ValueError, match="word degree"):
        nc_groebner_basis([relation], limits=NcGroebnerLimits(1, 8, 100))


def test_fluent_ideal_arithmetic_and_positive_dimensional_radical() -> None:
    ring = ["x", "y"]
    x = PolynomialIdeal(["x"], ring)
    y = PolynomialIdeal(["y"], ring)
    product = x & y
    repeated = PolynomialIdeal(["x^2*y"], ring)

    assert (x + y).equals(PolynomialIdeal(ring, ring))
    assert product.equals(PolynomialIdeal(["x*y"], ring))
    assert (product / x).equals(y)
    assert repeated.saturate("x").equals(y)
    assert repeated.saturate_ideal(x).equals(y)
    assert product.eliminate(["x"]).is_zero
    assert repeated.radical_contains("x*y")
    assert repeated.radical().equals(product)


def test_fluent_ideal_groebner_orders_and_invariants() -> None:
    ideal = PolynomialIdeal(["x - y^2", "y^3 - 1"], ["x", "y"])

    assert ideal.groebner_basis("grevlex") == ideal.generators
    lex = ideal.groebner_basis("lex")
    assert lex != ideal.generators
    assert PolynomialIdeal(lex, ideal.variables).equals(ideal)
    with pytest.raises(ValueError, match="order must be"):
        ideal.groebner_basis("bad")

    homogeneous = PolynomialIdeal(["x^2", "x*y"], ["x", "y"])
    assert homogeneous.krull_dimension() == 1
    assert homogeneous.hilbert_series().krull_dimension == 1
    assert homogeneous.hilbert_polynomial().evaluate(4) == Fraction(1)
    assert homogeneous.affine_hilbert_polynomial().evaluate(4) == Fraction(6)
    assert len(homogeneous.primary_decomposition()) == 2
    assert len(homogeneous.syzygies()) == 1
    assert len(homogeneous.schreyer_resolution().differentials) >= 2
    assert homogeneous.betti_table().get(1, 2) == 2
