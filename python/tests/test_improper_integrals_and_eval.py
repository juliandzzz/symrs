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


def test_ln_alias_and_algebraic_atanh_eval_f64() -> None:
    assert sr.ln is sr.log
    x = sr.Symbol("x")
    assert sr.ln(x) == sr.log(x)
    val = sr.atanh(1 / sr.sqrt(2)).eval_f64({})
    assert abs(val - math.atanh(1.0 / math.sqrt(2.0))) < 1e-12


def test_atanh_to_float_and_i2_symbolic_equivalence() -> None:
    val = sr.atanh(sr.Q(4, 5)).to_float(30)
    assert abs(float(val) - math.atanh(0.8)) < 1e-14
    assert abs(float(sr.E("asinh(3/4)").to_float(30)) - math.asinh(0.75)) < 1e-14
    assert abs(float(sr.E("acosh(5/4)").to_float(30)) - math.acosh(1.25)) < 1e-14

    t, x = sr.symbols("t x", positive=True)
    z = (1 + x**2) ** sr.Q(-1, 2)
    i2_int = sr.integrate(3 / t * (1 + t**2) ** sr.Q(-5, 2), (t, x, sr.oo))
    i2_atanh = 3 * (sr.atanh(z) - z - z**3 / 3)
    i2_ln = 3 * (sr.ln((1 + sr.sqrt(1 + x**2)) / x) - z - z**3 / 3)
    assert i2_int.equals(i2_atanh)
    assert i2_int.equals(i2_ln)
    assert i2_atanh.equals(i2_ln)


def test_smooth_radical_quotient_limit_and_rational_factor() -> None:
    eps = sr.S("eps", positive=True)
    s0 = sr.sqrt(1 + 4 * eps)
    expr = (1 + 4 * eps) * s0 * (2 - eps) / (16 * (s0 + 1 + eps))
    assert sr.limit(expr, eps, 0) == sr.Q(1, 16)

    m, r = sr.S("m r")
    rational = sr.cancel((m - r) * (m - r - 1) / (m * (m - 1)))
    factored = sr.factor(rational)
    assert factored.equals((m - r) * (m - r - 1) / (m * (m - 1)))
    assert "m - r" in str(factored) and "-1 + m - r" in str(factored)


def test_positive_quadratic_radical_series_and_zero_over_zero_limit() -> None:
    a, eps = sr.S("a eps")
    fa = (3 * sr.sqrt(3) / 2) * a * (1 + a) / (1 + a + a**2) ** sr.Q(3, 2)
    expansion = sr.series(1 - fa.subs(a, 1 - eps), eps, 0, 4)
    assert expansion.equals(sr.Q(3, 8) * eps**2 + sr.Q(3, 8) * eps**3 + sr.Q(91, 384) * eps**4)
    assert sr.limit((1 - fa) / (1 - a) ** 2, a, 1) == sr.Q(3, 8)


def test_float_format_supports_standard_numeric_specifiers() -> None:
    val = sr.Q(1, 3).to_float(8)
    assert f"{val:.4f}" == "0.3333"
    assert f"{val:10.3f}" == "     0.333"
    assert f"{val:.4e}" == "3.3333e-01"
    assert f"{val:.4g}" == "0.3333"
    assert f"{val:.2%}" == "33.33%"
    assert f"{val}" == str(val)
    hi = sr.Q(1, 3).to_float(40)
    assert f"{hi:.30f}" == "0.333333333333333333333333333333"
    assert f"{sr.Float('12345.678'):,.2f}" == "12,345.68"
    try:
        format(val, "bad")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for invalid format spec")
