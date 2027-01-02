"""Exact rational witnesses for low-dimensional matrix rank and norm constraints."""

from fractions import Fraction
from math import isqrt

import pytest
import symrs as sr
from symrs.ml import matrix_calc as _mc
from symrs.real_geometry import RealFormula as F

C = _mc.MatrixWitnessConstraint
find_matrix_witness = _mc.find_matrix_witness


def test_projector_rank_principal_minor_and_norm() -> None:
    x = sr.Symbol("x")
    projector = sr.Matrix([[0, x], [0, 1]])
    residual = projector @ projector - projector
    constraints = [
        C.rank(residual, 0),
        C.rank(projector, 1),
        C.principal_minor(projector, [0, 1], "=="),
        C.op_norm(projector, "==", Fraction(5, 4)),
    ]
    result = find_matrix_witness({"P": projector}, constraints, condition=F.gt(x))
    assert result is not None
    p = result["P"]
    assert p[0, 1].as_rational() == Fraction(3, 4)
    assert (p @ p - p).rank() == 0
    assert "principal minor" in constraints[2]._repr_html_()


def test_non_rational_and_exhausted_are_not_unsat() -> None:
    x = sr.Symbol("x")
    template = {"x": sr.Matrix([[x]])}
    irrational = F.eq(x**2, 2)
    with pytest.raises(RuntimeError, match="rational"):
        find_matrix_witness(template, condition=irrational)
    with pytest.raises(RuntimeError, match=r"(cell count|budget)"):
        find_matrix_witness(template, condition=F.eq(x**4, 2), max_cells=0)
    assert find_matrix_witness(template, condition=F.eq(x**2, -1)) is None
    with pytest.raises(ValueError, match="domain-restricted"):
        find_matrix_witness({"A": sr.Matrix([[1 / x]])})
    with pytest.raises(ValueError, match="unconditional exact rational"):
        C.op_norm(template["x"], "<=", sr.sqrt(2))  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("ell", [Fraction(1), Fraction(51, 50), Fraction(6, 5)])
def test_fair_sign_2x2_phase_diagram_lower_bound(ell: Fraction) -> None:
    # Exact 2x2 rank-one perturbation witness with a rational point on the unit circle.
    x = Fraction(400, 40001)
    rho = x * x
    eps = (ell * ell - 1) / 4
    y, d = sr.symbols("y d")
    signal = sr.Matrix([[0, 0], [x, y]])
    perturbation = sr.Matrix([[ell, 0], [0, 0]])
    discriminant_sq = 16 * eps * eps + 4 * ell * ell * rho
    clipping_radius = 1 + eps
    target = Fraction(7, 128) * rho / (eps + x)
    sigma_sq = 1 + 2 * eps + d / 2
    delta = d - 4 * eps
    # For delta > 0, the positive loss comparison is equivalent to
    # sigma_sq*delta - 2*target*d >= clipping_radius*sqrt(sigma_sq)*delta.
    # Guard the sign before squaring; d is a scalar-only algebraic auxiliary.
    lhs = sigma_sq * delta - 2 * target * d
    condition = (
        F.gt(y)
        & F.eq(d**2, discriminant_sq)
        & F.gt(delta)
        & F.ge(lhs)
        & F.ge(lhs**2, clipping_radius**2 * sigma_sq * delta**2)
    )
    result = find_matrix_witness(
        {"G": signal, "S": perturbation},
        [C.op_norm(signal, "==", 1), C.rank(perturbation, 1)],
        condition=condition,
    )
    assert result is not None
    assert result["G"][1, 0].as_rational() == x
    assert result["G"][1, 1].as_rational() == Fraction(39999, 40001)
    assert result["S"][0, 0].as_rational() == ell

    # Check the loss bound with outward rational square-root bounds.
    d_low, d_high = _sqrt_bounds(discriminant_sq)
    sigma_low, _ = _sqrt_bounds(1 + 2 * eps + d_low / 2)
    assert d_low > 4 * eps and sigma_low > 1 + eps
    loss_lower = (sigma_low - (1 + eps)) * sigma_low * (d_low - 4 * eps) / (2 * d_high)
    assert loss_lower >= Fraction(7, 128) * rho / (eps + x)


def test_hard_rejection_has_negative_alignment() -> None:
    # For isotropic signed coordinate perturbations in dimension 25, only disjoint and
    # fully overlapping coordinates contribute after hard rejection at radius 1.
    s = sr.Symbol("s")
    p = Fraction(1, 25)
    signal = sr.Matrix([[s, 0], [0, 0]])
    disjoint = sr.Matrix([[s, 0], [0, 1]])
    overlap = sr.Matrix([[s, 1], [0, 0]])
    full_plus = sr.Matrix([[s + 1, 0], [0, 0]])
    full_minus = sr.Matrix([[s - 1, 0], [0, 0]])
    aligned_mean = (1 - p) ** 2 * s - (p**2 / 2) * (1 - s)
    admissible = F.gt(s) & F.le(s, Fraction(1, 10000))
    result = find_matrix_witness(
        {"G": signal},
        [
            C.op_norm(disjoint, "<=", 1),
            C.op_norm(overlap, ">", 1),
            C.op_norm(full_plus, ">", 1),
            C.op_norm(full_minus, "<=", 1),
        ],
        condition=admissible & F.lt(aligned_mean),
    )
    assert result is not None
    result_s = result["G"][0, 0].as_rational()
    assert result_s is not None
    assert 0 < result_s <= Fraction(1, 10000)
    assert (24 * 24 * 2 * result_s + (result_s - 1)) / (25 * 25 * 2) < 0


def test_cauchy_redescending_alignment() -> None:
    s = sr.Symbol("s")
    ell = s + 1
    p = Fraction(1, 25)
    d0 = 1 + s**2
    d1 = d0 + ell**2
    dp, dm = 1 + (s + ell) ** 2, 1 + (s - ell) ** 2
    # All four denominators are positive, so this preserves the strict comparison.
    numerator = (
        (1 - p) ** 2 * s * d1 * dp * dm
        + 2 * p * (1 - p) * s * d0 * dp * dm
        + (p**2 / 2) * d0 * d1 * ((s + ell) * dm + (s - ell) * dp)
    )
    matrices = {"G": sr.Matrix([[s, 0], [0, 0]]), "S": sr.Matrix([[ell, 0], [0, 0]])}
    result = find_matrix_witness(
        matrices, condition=F.gt(s, 2999) & F.le(s, 3000) & F.lt(numerator)
    )
    assert result is not None
    a = result["G"][0, 0].as_rational()
    b = result["S"][0, 0].as_rational()
    assert a is not None and b is not None
    assert b == a + 1 and 2999 < a <= 3000
    assert (
        (1 - p) ** 2 * _cauchy(a)
        + 2 * p * (1 - p) * a / (1 + a * a + b * b)
        + (p**2 / 2) * (_cauchy(a + b) + _cauchy(a - b))
    ) < 0


def test_k4_nuclear_median_strict_dual_hierarchy() -> None:
    # Row-major unit rank-one polar matrices from a 2x2, K=4 dual hierarchy example.
    s_rows = [
        [Fraction(x, 25) for x in row]
        for row in ((-16, 12, -12, 9), (-12, -16, 9, 12), (9, 12, 12, 16), (0, 0, -20, -15))
    ]
    t_rows = [[d, -c, -b, a] for a, b, c, d in s_rows]
    b4 = sr.Matrix([[sum((t[i] * t[j] for t in t_rows), Fraction(0)) / 4 for j in range(4)] for i in range(4)])
    z4 = sr.Matrix([[sum((s[i] for s in s_rows), Fraction(0)) / 4] for i in range(4)])
    tail = sr.Symbol("tail")
    # Eliminate three linear coordinates using the constant leading submatrix,
    # leaving a single free coordinate while retaining all four equations below.
    head = b4[:3, :3].solve(z4[:3, :] - b4[:3, 3] * tail)
    flat = [head[0, 0], head[1, 0], head[2, 0], tail]
    x4 = sr.Matrix([flat[:2], flat[2:]])
    residual = b4 @ sr.Matrix([[x] for x in flat]) - z4
    condition = (
        F.eq(residual[0, 0]) & F.eq(residual[1, 0]) & F.eq(residual[2, 0]) & F.eq(residual[3, 0])
    )
    constraints = [C.rank(b4, 4), C.op_norm(x4, ">", 1)]
    for s, t in zip(s_rows, t_rows, strict=True):
        polar = sr.Matrix([s[:2], s[2:]])
        normal_projection = sr.Matrix([t[:2], t[2:]]) * sum(
            t_j * x_j for t_j, x_j in zip(t, flat, strict=True)
        )
        constraints.extend(
            [C.rank(polar, 1), C.op_norm(polar, "==", 1), C.op_norm(normal_projection, "<", 1)]
        )
    result = find_matrix_witness({"X": x4}, constraints, condition=condition)
    assert result is not None
    raw_candidate = [entry.as_rational() for entry in result["X"][:]]
    assert all(val is not None for val in raw_candidate)
    candidate: list[Fraction] = [val for val in raw_candidate if val is not None]
    weights = [sum(t_j * x_j for t_j, x_j in zip(t, candidate, strict=True)) for t in t_rows]
    assert all(
        sum(t[i] * w for t, w in zip(t_rows, weights, strict=True)) == sum(s[i] for s in s_rows)
        for i in range(4)
    )
    assert max(map(abs, weights)) == Fraction(802, 875) < 1
    assert candidate[3] == Fraction(3293, 2450) > 1


def _sqrt_bounds(value: Fraction) -> tuple[Fraction, Fraction]:
    scale = 10**10
    lower = isqrt(value.numerator * scale**2 // value.denominator)
    return Fraction(lower, scale), Fraction(lower + 1, scale)


def _cauchy(value: Fraction) -> Fraction:
    return value / (1 + value * value)
