"""Python contracts for exact matrix, vector calculus, and simplification bindings."""

import math
from fractions import Fraction

import pytest
from symrs import (
    Assumptions,
    CoordSystem,
    E,
    Matrix,
    S,
    apart,
    combsimp,
    cse,
    curl,
    divergence,
    gammasimp,
    gradient,
    hessian,
    jacobian,
    laplacian,
    nsimplify,
    powdenest,
    sqrt,
    wronskian,
)


def test_lu_uses_zero_based_row_permutation() -> None:
    rows = [[0, 1], [1, 2], [3, 5]]
    lower, upper, permutation = Matrix(rows).lu()

    assert isinstance(permutation, tuple)
    assert sorted(permutation) == [0, 1, 2]
    assert permutation[0] != 0
    assert lower.shape == (3, 3)
    assert upper.shape == (3, 2)
    assert (lower @ upper).to_list() == [rows[i] for i in permutation]


def test_qr_is_thin_for_dependent_columns() -> None:
    matrix = Matrix([[1, 2], [0, 0], [0, 0]])
    q, r = matrix.qr()

    assert q.shape == (3, 1)
    assert r.shape == (1, 2)
    assert (q.T @ q).to_list() == [[1]]
    assert (q @ r).to_list() == matrix.to_list()


def test_cholesky_returns_the_lower_factor() -> None:
    matrix = Matrix([[1, 2], [2, 5]])
    lower = matrix.cholesky()

    assert lower.to_list() == [[1, 0], [2, 1]]
    assert (lower @ lower.T).to_list() == matrix.to_list()


def test_cholesky_rejects_nonpositive_pivot() -> None:
    with pytest.raises(ValueError, match="not positive definite"):
        Matrix([[1, 1], [1, 1]]).cholesky()


def test_smith_normal_form_returns_both_unimodular_transforms() -> None:
    matrix = Matrix([[6, 0], [0, -10], [0, 0]])
    u, s, v = matrix.smith_normal_form()

    assert s.to_list() == [[2, 0], [0, 30], [0, 0]]
    assert (u @ matrix @ v).to_list() == s.to_list()
    assert u.determinant() ** 2 == 1
    assert v.determinant() ** 2 == 1


def test_smith_normal_form_rejects_nonintegers() -> None:
    with pytest.raises(ValueError, match="requires integer entries"):
        Matrix([[Fraction(1, 2)]]).smith_normal_form()


def test_jordan_form_returns_change_of_basis_and_normalized_block() -> None:
    matrix = Matrix([[2, 0], [1, 2]])
    p, j = matrix.jordan_form()

    assert j.to_list() == [[2, 1], [0, 2]]
    assert p.determinant() != 0
    assert (matrix @ p).to_list() == (p @ j).to_list()


@pytest.mark.parametrize("param", [None, "t", S("t")])
def test_matrix_exp_nilpotent_with_optional_time(param) -> None:
    matrix = Matrix([[0, 2], [0, 0]])
    result = matrix.exp(param=param)

    assert result.to_list() == [[1, 2 if param is None else 2 * S("t")], [0, 1]]


def test_matrix_exp_rejects_a_parameter_already_in_the_matrix() -> None:
    with pytest.raises(ValueError, match="parameter t must not occur"):
        Matrix([[S("t")]]).exp("t")


def test_cartesian_gradient_and_divergence() -> None:
    x, y, z = S("x", "y", "z")

    assert gradient(x * y + z**2, iter((x, "y", z))) == (y, x, 2 * z)
    assert divergence((x, x * y, x * y * z), (x, y, z)) == 1 + x + x * y


def test_cylindrical_curl_uses_local_components() -> None:
    r = S("r")
    components = curl([0, r, 0], [r, "theta", "z"], CoordSystem.Cylindrical)

    assert tuple(value.eval_f64({"r": 2}) for value in components) == (0, 0, 2)


def test_spherical_gradient_retains_the_chart_condition() -> None:
    phi = S("phi")
    _, _, azimuth = gradient(phi, ["r", "theta", phi], CoordSystem.Spherical)

    assert azimuth.without_conditions() == E("1/r * 1/sin(theta)").without_conditions()
    assert "nonzero(sin(theta))" in azimuth.conditions
    with pytest.raises(ValueError, match="condition is false"):
        azimuth.eval_f64({"r": 0, "theta": 1})


@pytest.mark.parametrize(
    ("chart", "expected"),
    [
        (CoordSystem.Cartesian, 2),
        (CoordSystem.Cylindrical, 4),
        (CoordSystem.Spherical, 6),
    ],
)
def test_radial_laplacian_depends_on_coordinate_system(chart, expected) -> None:
    r = S("r")
    value = laplacian(r**2, ["r", "theta", "phi"], system=chart)

    assert value.without_conditions() == expected


@pytest.mark.parametrize("coords", [("x", "y"), ("x", "y", "z", "w")])
def test_vector_calculus_requires_three_coordinates(coords) -> None:
    with pytest.raises(ValueError, match="coords must contain exactly three items"):
        gradient(1, iter(coords))


def test_vector_calculus_requires_three_field_components() -> None:
    with pytest.raises(ValueError, match="field must contain exactly three items"):
        divergence([1, 2], ["x", "y", "z"])


def test_vector_calculus_rejects_duplicate_coordinates() -> None:
    with pytest.raises(ValueError, match="coordinate symbol x is repeated"):
        gradient(1, ["x", "y", "x"])


def test_jacobian_preserves_function_and_variable_order() -> None:
    x, y, z = S("x", "y", "z")
    result = jacobian([x**2 * y, y * z], [z, y, x])

    assert isinstance(result, Matrix)
    assert result.to_list() == [[0, x**2, 2 * x * y], [y, z, 0]]
    assert jacobian([], [x, y]).shape == (0, 2)


def test_hessian_returns_second_partials() -> None:
    x, y = S("x", "y")
    assert hessian(x**2 * y, [x, y]).to_list() == [[2 * y, 2 * x], [2 * x, 0]]


def test_wronskian_returns_the_derivative_matrix_not_its_determinant() -> None:
    x = S("x")
    result = wronskian([1, x, x**2], "x")

    assert result.to_list() == [[1, x, x**2], [0, 1, 2 * x], [0, 0, 2]]


@pytest.mark.parametrize(
    ("transform", "denominator", "shift", "expected"),
    [
        (combsimp, "factorial", 1, "x + 1"),
        (gammasimp, "gamma", 2, "x*(x + 1)"),
    ],
)
def test_gamma_and_factorial_shifts_retain_their_poles(
    transform, denominator, shift, expected
) -> None:
    value = transform(E(f"{denominator}(x + {shift})/{denominator}(x)"))

    assert value.without_conditions() == E(expected).without_conditions()
    assert f"nonzero({denominator}(x))" in value.conditions
    assert any("real_gamma_domain" in guard for guard in value.conditions)


def test_powdenest_respects_assumptions_and_guards_forced_positivity() -> None:
    x = S("x")
    source = sqrt(x**2)
    positive = Assumptions()
    positive.positive(x)

    assert powdenest(source) == source
    assert powdenest(source, assumptions=positive).without_conditions() == x
    forced = powdenest(source, force=True)
    assert forced.without_conditions() == x
    assert "symrs::math::real_positive(x)" in forced.conditions


def test_cse_fresh_bindings_round_trip_in_reverse_order() -> None:
    inner = E("m8_inner(x)")
    outer = E("m8_outer(m8_inner(x))")
    sources = [E("m8_left(m8_outer(m8_inner(x)), m8_inner(x), tmp0)"), outer]
    bindings, reduced = cse(iter(sources), prefix="tmp")

    first, second = S("tmp1", "tmp2")
    assert bindings == [(first, inner), (second, E("m8_outer(tmp1)"))]
    assert reduced != sources
    for symbol, value in reversed(bindings):
        reduced = [expression.subs({symbol: value}) for expression in reduced]
    assert reduced == sources


def test_nsimplify_recognizes_exact_rationals_and_named_constants() -> None:
    assert nsimplify(1 / 7) == Fraction(1, 7)
    assert nsimplify(math.pi, ["pi"], tolerance=1e-14) == E("Pi()")
    assert nsimplify(math.pi, tolerance=1e-24) is None


@pytest.mark.parametrize(
    ("value", "constants", "tolerance", "message"),
    [
        (math.inf, None, 1e-12, "value must be finite"),
        (0.5, None, 0.0, "tolerance must be finite and positive"),
        (0.5, ["tau"], 1e-12, "unsupported named constant"),
    ],
)
def test_nsimplify_validates_external_values(
    value, constants, tolerance, message
) -> None:
    with pytest.raises(ValueError, match=message):
        nsimplify(value, constants=constants, tolerance=tolerance)


def test_apart_splits_both_variables_and_retains_guards() -> None:
    x, y = S("x", "y")
    source = 1 / (x * (x + 1) * y * (y + 1))
    value = apart(source, [x, "y"])
    assert source.apart(iter((x, "y"))) == value

    assert value != source
    assert (value - source).cancel().eval_f64({"x": 2, "y": 3}) == 0
    with pytest.raises(ValueError):
        value.eval_f64({"x": 2, "y": 0})


def test_apart_distinguishes_symbols_from_iterables() -> None:
    theta, y = S("theta", "y")
    source = 1 / (theta * (theta + 1))
    assert apart(source, "theta") == source.apart(theta)
    with pytest.raises(TypeError, match="symbol expression"):
        source.apart(theta + y)
    with pytest.raises(ValueError, match="single variable"):
        apart(source, [theta, y], extension=sqrt(2))


def test_determinant_jet_truncates_exact_taylor_series() -> None:
    x = S("x")
    m = Matrix([[1 + x, x**2], [x, 1 + 2 * x]])
    assert m.determinant_jet(x, 0) == 0
    assert (m.determinant_jet(x, 3) - (1 + 3 * x + 2 * x**2)).expand() == 0
    assert (m.determinant_jet(x, 4) - (1 + 3 * x + 2 * x**2 - x**3)).expand() == 0
