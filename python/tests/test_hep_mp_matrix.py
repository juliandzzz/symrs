"""Certified matrix transport including singular starts and connection matching."""

from fractions import Fraction

import pytest
from symrs import S, hep
from symrs.numerics import ComplexBall, RealBall


def test_regular_jet_propagates_seed_intervals_across_legs() -> None:
    x, eps = S("x", "eps")
    system = hep.DifferentialEquationSystem.from_matrix(x, eps, [[0, eps], [0, 0]])
    evaluator = hep.MpIntegralEvaluator(system, 96, hep.EvaluationOptions(epsilon_order=2))
    frame = evaluator.fundamental_matrix("0", "1")
    assert frame[1][0][1].contains(1)
    frame[1][1][0] = ComplexBall(RealBall.from_bounds(2, 3))
    result = evaluator.evaluate_matrix(frame, "1", "3")
    assert result[1][0][1].contains(3)
    assert result[2][0][0].real.encloses(RealBall.from_bounds(4, 6))
    assert result[2][1][1].contains(0) and result[2][1][1].real.radius == 0
    with pytest.raises(ValueError, match="square boundary"):
        evaluator.evaluate_matrix(frame[:1], "1", "2")


def test_singular_frame_keeps_jordan_logs_and_analytic_tail() -> None:
    x, eps = S("x", "eps")
    r = 1 / (1 - eps)
    system = hep.DifferentialEquationSystem.from_matrix(
        x, eps, [[-r / (1 - x), r / x], [(1 - r * x) / (1 - x) ** 2, r / (1 - x)]]
    )
    evaluator = hep.MpIntegralEvaluator(system, 96, hep.EvaluationOptions(epsilon_order=2))
    initial = evaluator.evaluate_frobenius_matrix("0", "0.25")
    continued = evaluator.evaluate_matrix(initial, "0.25", "0.5")
    log_half = RealBall(Fraction(1, 2), precision=150).ln()
    for p, block in enumerate(continued):
        for i, row in enumerate(block):
            assert row[0].contains(int(p == 0))
            assert row[1].real.encloses(log_half + RealBall(int(p == 0 and i == 1)))
            assert row[1].imaginary.contains(0)
            assert row[1].real.width < Fraction(1, 2**80)


def test_branch_and_matching_orientation() -> None:
    x, eps = S("x", "eps")
    system = hep.DifferentialEquationSystem.from_matrix(x, eps, [[eps / x + eps / (x - 1)]])
    evaluator = hep.MpIntegralEvaluator(system, 96, hep.EvaluationOptions(epsilon_order=2))
    upper = evaluator.evaluate_frobenius_matrix("1", "0.5")
    lower = evaluator.evaluate_frobenius_matrix("1", "0.5", winding=-1)
    connection = evaluator.connection_matrix("0", "1", "0.5")
    assert upper[1][0][0].imaginary.lower > 3
    assert upper[1][0][0].conjugate().overlaps(lower[1][0][0])
    assert connection[0][0][0].contains(1)
    assert connection[1][0][0].imaginary.overlaps(lower[1][0][0].imaginary)
    assert connection[1][0][0].real.contains(0)
    assert connection[2][0][0].real.upper < -4
    assert connection[2][0][0].real.width < Fraction(1, 2**80)


def test_singular_frame_refuses_uncertifiable_start() -> None:
    x, eps = S("x", "eps")
    for entry in (1 / x**2, 1 / (x + eps)):
        system = hep.DifferentialEquationSystem.from_matrix(x, eps, [[entry, 0], [0, 0]])
        with pytest.raises(ValueError, match=r"simple pole|regulator-independent"):
            hep.MpIntegralEvaluator(system, 96).evaluate_frobenius_matrix("0", "1")
    resonant = hep.DifferentialEquationSystem.from_matrix(x, eps, [[1 / x, 0], [0, 0]])
    mat = hep.MpIntegralEvaluator(resonant, 96).evaluate_frobenius_matrix("0", "1")[0]
    assert mat[0][0].contains(1) and mat[1][1].contains(1)
    assert mat[0][1].contains(0) and mat[1][0].contains(0)


def test_lacunary_singular_tail_beyond_the_coefficient_window() -> None:
    # For E12² = 0 the exact upper-right entry is log(x) + x^41.
    # The first nonconstant analytic term is invisible at local order 16.
    x, eps = S("x", "eps")
    system = hep.DifferentialEquationSystem.from_matrix(x, eps, [[0, 1 / x + 41 * x**40], [0, 0]])
    solver = hep.MpIntegralEvaluator(system, 64, hep.EvaluationOptions(series_order=16, epsilon_order=0))
    entry = solver.evaluate_frobenius_matrix("0", "1")[0][0][1]
    assert entry.contains(1)
    assert entry.real.width < Fraction(1, 2**50)
