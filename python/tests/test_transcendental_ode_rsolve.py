"""Python contracts for exact real transcendental, ODE, and recurrence solvers."""

from fractions import Fraction
from math import sin

import pytest
import symrs as sr
from symrs import ode, solvers


@pytest.mark.parametrize(
    ("module", "name"),
    [
        (solvers, "solve_transcendental"),
        (ode, "dsolve"),
        (ode, "ode_series"),
        (solvers, "rsolve"),
    ],
)
def test_solver_is_exported_from_domain_and_package(module, name):
    assert name in module.__all__
    assert name in sr.__all__
    assert getattr(sr, name) is getattr(module, name)


def test_transcendental_finite_set_has_tristate_membership():
    result = sr.solve_transcendental(sr.interop.parse_mathematica("Equal[Exp[x], 1]"), "x")

    assert isinstance(result, sr.SymbolicSet)
    assert result.as_dict() == {"kind": "finite", "elements": [sr.Expr(0)]}
    assert result.contains(0) is True
    assert result.contains(Fraction(1, 2)) is False
    assert result.contains(sr.Symbol("a")) is None


def test_empty_transcendental_set_differs_from_unsupported_equation():
    result = sr.solve_transcendental(sr.interop.parse_mathematica("Cos[x] - 2"), "x")

    assert result.as_dict() == {"kind": "empty"}
    assert result.contains(0) is False
    with pytest.raises(NotImplementedError, match="unsupported transcendental equation form"):
        sr.solve_transcendental(sr.interop.parse_mathematica("Unknown[x]"), "x")


def test_periodic_transcendental_set_keeps_integer_image_parameters():
    x = sr.Symbol("x")
    result = sr.solve_transcendental(sr.interop.parse_mathematica("Sin[x]^2 - 1"), x)
    snapshot = result.as_dict()

    assert snapshot["kind"] == "union"
    assert len(snapshot["sets"]) == 2
    for image in snapshot["sets"]:
        assert image["kind"] == "image"
        assert image["domain"] == "integers"
        assert isinstance(image["param"], sr.Expr)
        for index in (-1, 0, 1):
            value = image["expr"].eval_f64({image["param"]: index})
            assert abs(sin(value)) == pytest.approx(1)


def test_canceling_logarithm_keeps_open_real_domain():
    equation = sr.interop.parse_mathematica("Equal[Log[x], Log[x]]")
    result = sr.solve_transcendental(equation, "x")

    snapshot = result.as_dict()
    assert snapshot["kind"] == "intersection"
    components = {part["kind"]: part for part in snapshot["sets"]}
    assert set(components) == {"domain", "interval"}
    domain, positive = components["domain"], components["interval"]
    assert domain == {"kind": "domain", "domain": "reals"}
    assert positive == {
        "kind": "interval",
        "lower": sr.Expr(0),
        "upper": None,
        "left_open": True,
        "right_open": True,
    }
    assert result.contains(0) is False
    assert result.contains(Fraction(1, 2)) is True


def test_canceling_transcendental_terms_preserves_composite_domains():
    equation = sr.interop.parse_mathematica("Equal[Log[x]*Tan[x], Log[x]*Tan[x]]")
    result = sr.solve_transcendental(equation, "x")
    snapshot = result.as_dict()

    assert snapshot["kind"] == "intersection"
    sets = {part["kind"]: part for part in snapshot["sets"]}
    assert set(sets) == {"domain", "interval", "complement"}
    assert sets["domain"]["domain"] == "reals"
    assert result.contains(0) is False
    complement = sets["complement"]
    assert complement["universe"] == {"kind": "domain", "domain": "reals"}
    assert complement["excluded"]["kind"] == "image"
    assert complement["excluded"]["domain"] == "integers"
    assert result.contains(sr.interop.parse_mathematica("Pi/2")) is False


def test_nth_order_ode_preserves_particular_basis_and_fresh_constants():
    x = sr.Symbol("x")
    coeffs = iter([0, 0, 0, Fraction(1, 2)])
    result = sr.dsolve(coeffs, 1, func="C1", var=x)

    assert isinstance(result, sr.NthOrderOdeSolution)
    assert result.particular_solution == x**3 / 3
    assert result.homogeneous_basis == [sr.Expr(1), x, x**2]
    assert result.integration_constants == [
        sr.Symbol(name) for name in ("C2", "C3", "C4")
    ]
    assert result.expr.diff(x).diff(x).diff(x) == 2


def test_nth_order_ode_rejects_colliding_symbols():
    with pytest.raises(ValueError, match="must be distinct"):
        sr.dsolve([0, 1], 0, "x", "x")


def test_nth_order_ode_rejects_unsupported_forcing():
    with pytest.raises(NotImplementedError, match="forcing is outside"):
        sr.dsolve([0, 1], sr.parse("unknown(x)"), "y", "x")


def test_ode_power_series_keeps_center_and_terms_from_each_base_exponent():
    x = sr.Symbol("x")
    center = Fraction(1, 2)
    t = x - center
    result = sr.ode_series([-t, 0, 1], x, x0=center, order=4)

    assert isinstance(result, sr.OdePowerSeriesSolution)
    assert result.base_exponents == [sr.Expr(0), sr.Expr(1)]
    assert [basis.expand() for basis in result.basis] == [
        (1 + t**3 / 6).expand(),
        (t + t**4 / 12).expand(),
    ]


def test_ode_power_series_handles_high_order_without_artificial_cap():
    result = sr.ode_series([0, 0, 1], "x", 0, 513)
    assert result.base_exponents == [sr.Expr(0), sr.Expr(1)]
    assert result.basis == [sr.Expr(1), sr.Symbol("x")]


def test_linear_recurrence_passes_nonconsecutive_initial_conditions():
    result = sr.rsolve([-1, -1, 1], 0, "n", initial_conditions={2: 1, 0: 0})

    assert isinstance(result, sr.LinearRecurrenceSolution)
    assert result.arbitrary_constants == []
    assert result.value_at(1) == 1
    assert result.value_at(10) == 55
    assert result.value_at(-1) == 1


def test_linear_recurrence_retains_free_constants_without_initial_conditions():
    result = sr.rsolve(coeffs=iter([-2, 1]), forcing=0, var="n")
    (constant,) = result.arbitrary_constants

    assert isinstance(constant, sr.Expr)
    assert result.value_at(3) == 8 * constant
    assert result.value_at(-1) == constant / 2
    assert result.expr == constant * sr.func("Power", 2, sr.Symbol("n"))


def test_linear_recurrence_rejects_inconsistent_initial_conditions():
    with pytest.raises(ValueError, match="inconsistent"):
        sr.rsolve([-2, 1], 0, "n", initial_conditions=[(0, 1), (0, 2)])


def test_linear_recurrence_checks_integer_initial_indices():
    with pytest.raises(TypeError):
        sr.rsolve([-2, 1], 0, "n", initial_conditions=[(0.5, 1)])  # ty: ignore[invalid-argument-type]


def test_linear_recurrence_propagates_degree_limit():
    with pytest.raises(OverflowError, match="degree limit"):
        sr.rsolve([0] * 129 + [1], 0, "n")


def test_rational_recurrence_exposes_gosper_and_exact_evaluation():
    n = sr.Symbol("n")
    result = sr.rsolve(1, -2, n, var=n, a0=3)

    assert isinstance(result, sr.FirstOrderRecurrenceSolution)
    assert result.uses_gosper is True
    assert result.value_at(0) == 3
    assert result.value_at(2) == 13
    assert isinstance(result.expr, sr.Expr)


def test_rational_recurrence_evaluates_finite_forcing_sum_exactly():
    n = sr.Symbol("n")
    result = sr.rsolve(1, -1, 1 / (n + 1), n, a0=0)

    assert result.uses_gosper is False
    assert result.value_at(3) == Fraction(11, 6)


def test_rational_recurrence_without_a0_keeps_a_free_initial_value():
    result = sr.rsolve(p_next=1, p_curr=-2, rhs=0, var="n")
    initial = result.value_at(0)

    assert initial == sr.Symbol("C1")
    assert result.value_at(3) == 8 * initial


def test_rational_recurrence_preserves_singular_step_and_index_boundary():
    n = sr.Symbol("n")
    result = sr.rsolve(n - 1, -1, 0, n, a0=2)

    assert result.value_at(1) == -2
    with pytest.raises(ValueError, match="cannot propagate at index 1"):
        result.value_at(2)
    with pytest.raises(OverflowError):
        result.value_at(-1)
