import math

import symrs as sr


def test_improper_algebraic_tail_definite_integrals_and_eval_f64() -> None:
    t, x = sr.symbols("t x", positive=True)
    expr = 3 / t * (1 + t**2) ** sr.Q(-5, 2)

    i_1 = sr.integrate(expr, (t, 1, sr.oo))
    i_x = sr.integrate(expr, (t, x, sr.oo))

    z_1 = 1.0 / math.sqrt(2.0)
    expected_1 = 3.0 * (math.atanh(z_1) - z_1 - (z_1**3) / 3.0)
    assert abs(i_1.eval_f64({}) - expected_1) < 1e-12
    assert abs(i_x.eval_f64({"x": 1.0}) - expected_1) < 1e-12

    z_2 = 1.0 / math.sqrt(5.0)
    expected_2 = 3.0 * (math.atanh(z_2) - z_2 - (z_2**3) / 3.0)
    assert abs(i_x.eval_f64({"x": 2.0}) - expected_2) < 1e-12

    fn = sr.lambdify(x, i_x)
    assert abs(float(fn(1.0)) - expected_1) < 1e-12


def test_algebraic_atanh_eval_f64() -> None:
    val = sr.special.atanh(1 / sr.sqrt(2)).eval_f64({})
    assert abs(val - math.atanh(1.0 / math.sqrt(2.0))) < 1e-12


def test_atanh_to_float_and_i2_symbolic_equivalence() -> None:
    val = sr.Float(sr.special.atanh(sr.Q(4, 5)), 30)
    assert abs(float(val) - math.atanh(0.8)) < 1e-14
    assert abs(float(sr.E("asinh(3/4)")) - math.asinh(0.75)) < 1e-14
    assert abs(float(sr.E("acosh(5/4)")) - math.acosh(1.25)) < 1e-14

    t, x = sr.symbols("t x", positive=True)
    z = (1 + x**2) ** sr.Q(-1, 2)
    i2_int = sr.integrate(3 / t * (1 + t**2) ** sr.Q(-5, 2), (t, x, sr.oo))
    i2_atanh = 3 * (sr.special.atanh(z) - z - z**3 / 3)
    i2_log = 3 * (sr.log((1 + sr.sqrt(1 + x**2)) / x) - z - z**3 / 3)
    assert i2_int.equals(i2_atanh)
    assert i2_int.equals(i2_log)
    assert i2_atanh.equals(i2_log)


def test_smooth_radical_quotient_limit_and_rational_factor() -> None:
    eps = sr.Symbol("eps", positive=True)
    s0 = sr.sqrt(1 + 4 * eps)
    expr = (1 + 4 * eps) * s0 * (2 - eps) / (16 * (s0 + 1 + eps))
    assert sr.limit(expr, eps, 0) == sr.Q(1, 16)

    m, r = sr.symbols("m r")
    rational = sr.cancel((m - r) * (m - r - 1) / (m * (m - 1)))
    factored = sr.factor(rational)
    assert factored.equals((m - r) * (m - r - 1) / (m * (m - 1)))
    factors = factored.without_conditions().operands()
    assert m - r in factors and m - r - 1 in factors


def test_positive_quadratic_radical_series_and_zero_over_zero_limit() -> None:
    a, eps = sr.symbols("a eps")
    fa = (3 * sr.sqrt(3) / 2) * a * (1 + a) / (1 + a + a**2) ** sr.Q(3, 2)
    expansion = sr.series(1 - fa.subs(a, 1 - eps), eps, 0, 4)
    assert expansion.equals(sr.Q(3, 8) * eps**2 + sr.Q(3, 8) * eps**3 + sr.Q(91, 384) * eps**4)
    assert sr.limit((1 - fa) / (1 - a) ** 2, a, 1) == sr.Q(3, 8)
