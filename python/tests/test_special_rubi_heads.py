"""RUBI special-head construction, calculus, and numerical parity."""

import cmath
from fractions import Fraction

import pytest
import symrs as sr

UNARY_HEADS = [
    ("product_log", "ProductLog", "LambertW"),
    ("log_gamma", "LogGamma", "loggamma"),
    ("fresnel_s", "FresnelS", "fresnels"),
    ("fresnel_c", "FresnelC", "fresnelc"),
    ("exp_integral_ei", "ExpIntegralEi", "Ei"),
    ("sin_integral", "SinIntegral", "Si"),
    ("cos_integral", "CosIntegral", "Ci"),
    ("sinh_integral", "SinhIntegral", "Shi"),
    ("cosh_integral", "CoshIntegral", "Chi"),
    ("log_integral", "LogIntegral", "li"),
    ("acot", "ArcCot", "acot"),
    ("asec", "ArcSec", "asec"),
    ("acsc", "ArcCsc", "acsc"),
    ("acoth", "ArcCoth", "acoth"),
    ("asech", "ArcSech", "asech"),
    ("acsch", "ArcCsch", "acsch"),
]

PARAMETRIC_HEADS = [
    ("exp_integral_e", "ExpIntegralE", "expint", (3,), ()),
    ("upper_gamma", "Gamma", "uppergamma", (Fraction(4, 3),), ()),
    ("hurwitz_zeta", "Zeta", "zeta", (2,), ()),
    ("appell_f1", "AppellF1", "appellf1", (2, 3, 4, 5), (Fraction(1, 4),)),
    (
        "elliptic_f",
        "symrs::math::EllipticFParameter",
        "elliptic_f",
        (),
        (Fraction(1, 3),),
    ),
    (
        "elliptic_pi",
        "symrs::math::EllipticPiParameter",
        "elliptic_pi",
        (Fraction(1, 5),),
        (Fraction(-1, 3),),
    ),
]


@pytest.fixture(scope="module")
def sympy():
    return pytest.importorskip("sympy")


@pytest.mark.parametrize("name,head,reference_name", UNARY_HEADS)
def test_unary_special_heads_round_trip(sympy, name, head, reference_name):
    x = sr.Symbol("rubi_x")
    reference = getattr(sympy, reference_name)(sympy.Symbol("rubi_x"))

    constructed = getattr(sr, name)(x)

    assert (constructed.function_name(), constructed.function_args()) == (head, [x])
    imported = sr.from_sympy(reference)
    assert (imported.function_name(), imported.function_args()) == (head, [x])
    assert sr.to_sympy(constructed.without_conditions()) == sr.to_sympy(imported.without_conditions()) == reference


@pytest.mark.parametrize("name,head,reference_name,prefix,suffix", PARAMETRIC_HEADS)
def test_parametric_special_heads_round_trip(
    sympy, name, head, reference_name, prefix, suffix
):
    x = sr.Symbol("rubi_x")
    arguments = (*prefix, x, *suffix)

    constructed = getattr(sr, name)(*arguments)

    assert constructed.function_name() == head
    assert constructed.function_args() == [sr.Expr(argument) for argument in arguments]
    reference_function = getattr(sympy, reference_name, None)
    if reference_function is None:
        assert reference_name == "appellf1"
        return
    reference = reference_function(
        *map(sympy.sympify, prefix), sympy.Symbol("rubi_x"), *map(sympy.sympify, suffix)
    )
    imported = sr.from_sympy(reference)
    assert imported.function_name() == head
    assert sr.to_sympy(constructed) == sr.to_sympy(imported) == reference


def test_product_log_principal_and_nonprincipal_branches(sympy):
    x = sr.Symbol("rubi_x")
    sx = sympy.Symbol("rubi_x")

    assert sr.product_log(x, branch=0) == sr.product_log(x)
    constructed = sr.product_log(x, branch=-1)
    reference = sympy.LambertW(sx, -1)
    imported = sr.from_sympy(reference)
    assert constructed.function_name() == imported.function_name() == "ProductLog"
    assert constructed.function_args() == imported.function_args() == [sr.Expr(-1), x]
    assert sr.to_sympy(constructed) == sr.to_sympy(imported) == reference


def test_complete_elliptic_pi_round_trip(sympy):
    n, m = sympy.symbols("rubi_n rubi_m")
    expression = sympy.elliptic_pi(n, m)

    imported = sr.from_sympy(expression)

    assert imported.function_name() == "symrs::math::EllipticPiParameter"
    assert sr.to_sympy(imported) == expression


@pytest.mark.parametrize("name,_,reference_name", UNARY_HEADS[1:])
def test_unary_special_derivatives_match_sympy(sympy, name, _, reference_name):
    x = sr.Symbol("rubi_positive_x", positive=True)
    sx = sympy.Symbol("rubi_positive_x", positive=True)

    raw = sr.to_sympy(getattr(sr, name)(x).diff(x))
    actual = raw.args[0].expr if isinstance(raw, sympy.Piecewise) else raw
    expected = sympy.diff(getattr(sympy, reference_name)(sx), sx)
    assert sympy.simplify(actual - expected) == 0


@pytest.mark.parametrize("name,_,reference_name,prefix,suffix", PARAMETRIC_HEADS)
def test_parametric_special_derivatives_match_sympy(
    sympy, name, _, reference_name, prefix, suffix
):
    reference_function = getattr(sympy, reference_name, None)
    if reference_function is None:
        pytest.skip(f"SymPy does not provide {reference_name}")
    x = sr.Symbol("rubi_positive_x", positive=True)
    sx = sympy.Symbol("rubi_positive_x", positive=True)
    reference_arguments = (*map(sympy.sympify, prefix), sx, *map(sympy.sympify, suffix))

    raw = sr.to_sympy(getattr(sr, name)(*prefix, x, *suffix).diff(x))
    actual = raw.args[0].expr if isinstance(raw, sympy.Piecewise) else raw
    expected = sympy.diff(reference_function(*reference_arguments), sx)
    assert sympy.simplify(actual - expected) == 0

def test_product_log_derivative_removes_the_apparent_singularity_at_zero(sympy):
    x = sr.Symbol("rubi_x")
    derivative = sr.product_log(x).diff(x)

    assert sr.to_sympy(derivative).subs(sympy.Symbol("rubi_x"), 0) == 1
    positive_argument = sympy.Rational(3, 5)
    sx = sympy.Symbol("rubi_x")
    expected = sympy.diff(sympy.LambertW(sx), sx).subs(sx, positive_argument)
    actual = sr.to_sympy(derivative).subs(sx, positive_argument)
    assert float(actual.evalf(30)) == pytest.approx(
        float(expected.evalf(30)), rel=2e-13
    )


@pytest.mark.parametrize("argument", [Fraction(-1, 4), Fraction(1, 8), 0, 5, 100])
def test_product_log_numerics(sympy, argument):
    expected = float(sympy.LambertW(sympy.sympify(argument)).evalf(30))

    assert sr.eval_special("product_log", float(argument)) == pytest.approx(
        expected, rel=2e-13
    )
    assert float(sr.product_log(argument)) == pytest.approx(
        expected, rel=2e-13
    )


@pytest.mark.parametrize(
    "order,argument", [(0, 2), (1, Fraction(1, 8)), (2, 3), (6, 12), (2, 100)]
)
def test_exponential_integral_numerics(sympy, order, argument):
    expected = float(sympy.expint(order, sympy.sympify(argument)).evalf(30))

    assert sr.eval_special("exp_integral_e", float(argument), order) == pytest.approx(
        expected, rel=2e-13
    )
    assert float(sr.exp_integral_e(order, argument)) == pytest.approx(
        expected, rel=2e-13
    )


def test_special_numeric_batch_preserves_input_order(sympy):
    points = [3.0, 0.125, 1.0]
    expected = [float(sympy.expint(2, point).evalf(30)) for point in points]

    assert sr.eval_special_batch("exp_integral_e", points, 2) == pytest.approx(
        expected
    )


def test_nonprincipal_product_log_supports_minus_one_and_rejects_complex_branches():
    assert sr.eval_special("product_log", -0.25, -1) == pytest.approx(-2.1532923641103496)
    assert float(sr.product_log(Fraction(-1, 4), branch=-1)) == pytest.approx(-2.1532923641103496)
    with pytest.raises(TypeError, match="complex"):
        float(sr.product_log(Fraction(-1, 4), branch=1))
    w1 = complex(sr.product_log(Fraction(-1, 4), branch=1))
    assert w1.imag > 0
    assert w1 * cmath.exp(w1) == pytest.approx(-0.25, rel=1e-12, abs=1e-12)
    with pytest.raises(ValueError, match="branches 0 and -1"):
        sr.eval_special("product_log", -0.25, 1)


def test_exponential_integral_expression_keeps_its_positive_domain():
    assert sr.eval_special("exp_integral_e", 0.0, 2) == 1.0
    with pytest.raises(ValueError):
        float(sr.exp_integral_e(2, 0))


def test_product_log_supports_high_precision_while_exp_integral_e_stays_binary64():
    omega = sr.Float(sr.product_log(1), 30)
    reference = Fraction("0.567143290409783872999968662210")
    assert abs(omega.as_rational() - reference) < Fraction(1, 10**29)
    with pytest.raises(ValueError, match="binary64"):
        sr.Float(sr.exp_integral_e(2, 1), 30)
