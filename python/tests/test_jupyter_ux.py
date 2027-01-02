"""Contracts for the interactive Python APIs and their optional dependencies."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from fractions import Fraction
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import symrs as sr


def test_latex_uses_native_renderers_and_removes_math_delimiters() -> None:
    x = sr.Symbol("x")
    polynomial = sr.polynomial(x**2 - 1, [x])
    quotient = sr.RationalPolynomial.parse("(x + 1)/(x^2 + 1)", [x])
    matrix = sr.M([[x, 1], [2, x**2]])

    assert sr.latex(x**2) == "x^{2}"
    assert sr.latex(polynomial) == sr.latex(polynomial.to_expr())
    assert sr.latex(quotient).startswith(r"\frac{")
    assert sr.latex(matrix) == matrix.to_latex()
    assert sr.latex(sr.Le(x, 2)) == r"x \le 2"
    assert sr.latex(sr.forall(x, sr.Le(x, 2) & sr.Ne(x, 0))) == (
        r"\forall x\,\left(\left(x \le 2 \land x \neq 0\right)\right)"
    )


def test_latex_recurses_into_mixed_python_containers() -> None:
    x = sr.Symbol("x")
    assert sr.latex([x, {x: (Fraction(-2, 3), True)}]) == (
        r"\left[x, \left\{x: \left(\frac{-2}{3}, \mathrm{True}\right)\right\}\right]"
    )
    assert sr.latex({3, 1}) == r"\left\{1, 3\right\}"
    assert sr.latex((x,)) == r"\left(x,\right)"
    assert sr.latex("cost_%") == r"\text{cost\_\%}"


@pytest.mark.parametrize("rendered", ["x", "$x$", "$$x$$", r"\(x\)", r"\[x\]"])
def test_latex_accepts_foreign_rich_display_protocols(rendered: str) -> None:
    assert sr.latex(SimpleNamespace(to_latex=lambda: rendered)) == "x"
    assert sr.latex(SimpleNamespace(_repr_latex_=lambda: rendered)) == "x"


def test_recursive_containers_do_not_recurse_forever() -> None:
    result: list[object] = [sr.Symbol("x")]
    result.append(result)

    assert sr.latex(result) == r"\left[x, \ldots\right]"
    assert sr.pretty(result) == "[x, ...]"


def test_pretty_uses_native_expression_structure_for_unicode() -> None:
    alpha, beta = sr.symbols("alpha", "beta")
    assert sr.pretty(alpha**2) == "α²"
    assert sr.pretty(2 * beta**3) == "2 · β³"
    assert sr.pretty(alpha ** sr.Symbol("n")) == "αⁿ"
    assert sr.pretty(sr.sqrt(alpha)) == "√\N{GREEK SMALL LETTER ALPHA}"
    assert sr.pretty(sr.pi) == "π"
    assert sr.pretty(sr.oo) == "∞"
    assert sr.pretty(sr.Le(alpha, beta)) == "\N{GREEK SMALL LETTER ALPHA} ≤ β"
    assert sr.pretty(sr.Ge(alpha, beta)) == "\N{GREEK SMALL LETTER ALPHA} ≥ β"
    assert sr.pretty(sr.Ne(alpha, beta)) == "\N{GREEK SMALL LETTER ALPHA} ≠ β"
    assert sr.pretty(sr.Symbol("Omega")) == "Ω"
    assert sr.pretty(alpha**2, use_unicode=False) == "alpha^2"


def test_pretty_matrix_and_fractions_have_two_dimensional_layout() -> None:
    x = sr.Symbol("x")
    matrix = sr.M([[x, 1], [2, 10]])
    assert sr.pretty(matrix).splitlines() == ["┌───────┐", "│ x   1 │", "│ 2  10 │", "└───────┘"]
    assert sr.pretty(matrix, use_unicode=False).splitlines()[0] == "+-------+"
    assert sr.pretty(Fraction(3, 7)).splitlines() == ["3", "─", "7"]
    lines = sr.pretty(1 / (x + 1)).splitlines()
    assert lines[0].strip() == "1"
    assert lines[1] == "─" * len(lines[2])
    assert lines[2] == "1 + x"


def test_pprint_forwards_unicode_option(capsys: pytest.CaptureFixture[str]) -> None:
    sr.pprint(sr.Symbol("beta") ** 4)
    sr.pprint(sr.Symbol("beta") ** 4, use_unicode=False)

    assert capsys.readouterr().out == "β⁴\nbeta^4\n"


class _Formatter:
    def __init__(self) -> None:
        self.handlers: dict[type, Any] = {}

    def for_type(self, cls: type, handler: Any = None) -> Any:
        current = self.handlers.get(cls)
        if handler is not None:
            self.handlers[cls] = handler
        return current


def test_init_printing_registers_only_requested_mime_types() -> None:
    latex_formatter, plain_formatter = _Formatter(), _Formatter()
    ip = SimpleNamespace(
        display_formatter=SimpleNamespace(
            formatters={
                "text/latex": latex_formatter,
                "text/plain": plain_formatter,
            }
        )
    )

    assert not sr.init_printing(use_latex=False, use_unicode=False, ip=ip)
    assert sr.init_printing(use_unicode=False, ip=ip)
    assert set(latex_formatter.handlers) == {list, tuple, dict, set}
    assert not plain_formatter.handlers
    assert latex_formatter.handlers[list]([1, 2, 3]) is None
    assert (
        latex_formatter.handlers[dict]({sr.Symbol("x"): [1]})
        == r"$\left\{x: \left[1\right]\right\}$"
    )


def test_init_printing_preserves_previously_registered_container_formatters() -> None:
    formatter = _Formatter()
    formatter.for_type(list, lambda value: f"${len(value)}\\text{{ items}}$")
    ip = SimpleNamespace(display_formatter=SimpleNamespace(formatters={"text/latex": formatter}))

    assert sr.init_printing(ip=ip)
    assert sr.init_printing(ip=ip)
    assert formatter.handlers[list]([1, 2]) == r"$2\text{ items}$"
    assert formatter.handlers[list]([sr.Symbol("x")]) == r"$\left[x\right]$"


def test_ipython_keeps_plain_values_and_formats_nested_symbolic_results() -> None:
    shell_type = pytest.importorskip("IPython.core.interactiveshell").InteractiveShell
    shell = shell_type()
    formatter = shell.display_formatter
    assert sr.init_printing(ip=shell)
    assert sr.init_printing(ip=shell)
    assert formatter.format([1, 2, 3])[0] == {"text/plain": "[1, 2, 3]"}
    assert formatter.format({"a": [1, 2, 3]})[0] == {"text/plain": "{'a': [1, 2, 3]}"}
    alpha = sr.Symbol("alpha")
    mime, _ = formatter.format([{"answer": alpha**2}])
    assert mime["text/plain"] == "[{'answer': α²}]"
    assert mime["text/latex"] == r"$\left[\left\{\text{answer}: \alpha^{2}\right\}\right]$"
    assert formatter.format(alpha**2)[0]["text/plain"] == "α²"


def _subprocess(source: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(source)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_import_symrs_is_lightweight_and_lazy_attributes_are_cached() -> None:
    _subprocess(
        """
        import sys
        import symrs

        for name in symrs._LAZY_SUBMODULES:
            assert f"symrs.{name}" not in sys.modules, name
            assert name in dir(symrs) and name in symrs.__all__, name
        assert not {"IPython", "matplotlib", "numpy", "sympy"}.intersection(sys.modules)
        x = symrs.S("x")
        assert symrs.diff(x**2, "x") == 2 * x
        assert symrs.is_prime(7)
        assert symrs.ntheory is sys.modules["symrs.ntheory"]
        assert vars(symrs)["ntheory"] is symrs.ntheory
        from symrs import plot, plotting
        assert vars(symrs)["plotting"] is plotting
        assert plot is plotting.plot
        assert not {"IPython", "matplotlib", "numpy", "sympy"}.intersection(sys.modules)
        assert not hasattr(symrs, "not_a_public_name")
        """
    )


def test_core_and_display_work_without_ipython_or_sympy() -> None:
    _subprocess(
        """
        import sys
        sys.modules["IPython"] = None
        sys.modules["sympy"] = None
        import symrs

        assert not symrs.init_printing()
        assert symrs.to_sympy is None
        assert symrs.latex(symrs.S("x")**2) == "x^{2}"
        """
    )


def test_lambdify_preserves_scalar_and_broadcast_shapes_for_multiple_outputs() -> None:
    x, y = sr.symbols("x", "y")
    f = sr.lambdify([x, y], [x**2 + y, sr.cos(x), sr.E(7)])
    assert f(2.0, 3.0) == pytest.approx([7.0, np.cos(2.0), 7.0])

    x_values = np.array([0.0, 1.0, 2.0])
    y_values = np.array([[10.0], [20.0]])
    values, cosine, constant = f(x_values, y_values)
    assert values.shape == cosine.shape == constant.shape == (2, 3)
    np.testing.assert_allclose(values, x_values**2 + y_values)
    np.testing.assert_allclose(cosine, np.broadcast_to(np.cos(x_values), (2, 3)))
    np.testing.assert_allclose(constant, 7.0)
    np.testing.assert_allclose(sr.lambdify(x, x**2)(x_values[::2]), [0, 4])


@pytest.mark.parametrize("import_sympy", [True, False])
def test_lambdify_fractional_power_on_both_fallbacks(
    import_sympy: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if import_sympy:
        pytest.importorskip("sympy")
    else:
        monkeypatch.setitem(sys.modules, "sympy", None)
    s = sr.Symbol("s")
    magnetization = sr.lambdify(s, (1 - s ** (-4)) ** Fraction(1, 8))

    values = np.array([[1.0], [1.01], [2.0]])
    result = magnetization(values)
    assert result.shape == values.shape
    np.testing.assert_allclose(result, (1 - values ** (-4)) ** (1 / 8))
    assert magnetization(1.5) == pytest.approx((1 - 1.5 ** (-4)) ** (1 / 8))

    t = sr.Symbol("t")
    powers = sr.lambdify([s, t], [(1 - s ** (-4)) ** Fraction(1, 8), sr.E(7)])
    broadcast, constant = powers(values, np.array([10.0, 20.0]))
    assert broadcast.shape == constant.shape == (3, 2)
    np.testing.assert_allclose(broadcast, np.broadcast_to(result, (3, 2)))
    np.testing.assert_allclose(constant, 7.0)


@pytest.mark.parametrize("import_sympy", [True, False])
def test_lambdify_special_functions_vectorize_on_both_fallbacks(
    import_sympy: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if import_sympy:
        pytest.importorskip("sympy")
    else:
        monkeypatch.setitem(sys.modules, "sympy", None)
    x = sr.Symbol("x")
    gamma = sr.lambdify(x, sr.gamma(x))
    samples = np.array([[0.5, 1.0], [2.0, 3.0]])
    np.testing.assert_allclose(gamma(samples), [[np.sqrt(np.pi), 1.0], [1.0, 2.0]])


def test_lambdify_respects_custom_backend_mappings() -> None:
    pytest.importorskip("sympy")
    x = sr.Symbol("x")
    evaluate = sr.lambdify(x, sr.sin(x), modules=[{"sin": lambda value: 9.0}, "numpy"])
    np.testing.assert_allclose(evaluate(np.array([1.0, 2.0])), [9.0, 9.0])


@pytest.mark.parametrize("import_sympy", [True, False])
def test_lambdify_real_rational_powers_use_the_real_branch(
    import_sympy: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if import_sympy:
        pytest.importorskip("sympy")
    else:
        monkeypatch.setitem(sys.modules, "sympy", None)
    x = sr.Symbol("x")

    cube_root = sr.lambdify(x, sr.pow_rational(x, 1, 3))
    assert cube_root(-8.0) == pytest.approx(-2.0)
    np.testing.assert_allclose(cube_root(np.array([-8.0, 0.0, 8.0])), [-2.0, 0.0, 2.0])
    assert cube_root(-8.0) == pytest.approx(float(cube_root(np.array([-8.0]))[0]))

    squared_cube_root = sr.lambdify(x, sr.pow_rational(x, 2, 3))
    assert squared_cube_root(-8.0) == pytest.approx(4.0)
    np.testing.assert_allclose(squared_cube_root(np.array([-8.0, 8.0])), [4.0, 4.0])

    assert sr.lambdify(x, sr.pow_rational(x, -1, 3))(-8.0) == pytest.approx(-0.5)
    assert sr.lambdify(x, sr.pow_rational(x, -2, 3))(-8.0) == pytest.approx(0.25)
    assert sr.lambdify(x, sr.pow_rational(x, 1, 3), modules="math")(-8.0) == pytest.approx(-2.0)

    square_root = sr.lambdify(x, sr.pow_rational(x, 1, 2))
    assert np.isnan(square_root(-4.0))
    assert np.isnan(square_root(np.array([-4.0]))[0])

    forced = sr.lambdify(x, sr.pow_rational(x, 1, 2) + sr.heaviside(x))
    assert np.isnan(forced(-4.0))
    assert forced(4.0) == pytest.approx(3.0)


def test_lambdify_principal_power_keeps_the_complex_branch() -> None:
    x = sr.Symbol("x")
    principal = sr.lambdify(x, sr.func("principal_power", x, Fraction(1, 3)))

    scalar = complex(principal(-8.0))
    assert scalar.real == pytest.approx(1.0)
    assert scalar.imag == pytest.approx(np.sqrt(3.0))
    np.testing.assert_allclose(
        principal(np.array([-8.0, 8.0])),
        [1.0 + 1j * np.sqrt(3.0), 2.0 + 0.0j],
    )


@pytest.mark.parametrize("import_sympy", [True, False])
def test_lambdify_besselj_uses_binary64_special_evaluation(
    import_sympy: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if import_sympy:
        pytest.importorskip("sympy")
    else:
        monkeypatch.setitem(sys.modules, "sympy", None)
    x = sr.Symbol("x")
    j0 = sr.lambdify(x, sr.besselj(0, x))

    assert j0(1.0) == pytest.approx(0.7651976865579666)
    np.testing.assert_allclose(
        j0(np.array([[0.0, 1.0], [2.0, 3.5]])),
        [[1.0, 0.7651976865579666], [0.22389077914123567, -0.3801277399872634]],
    )
    assert sr.lambdify(x, sr.besselj(2, x))(3.5) == pytest.approx(0.4586291841943075)


@pytest.mark.parametrize("import_sympy", [True, False])
def test_lambdify_heaviside_uses_the_midpoint(
    import_sympy: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if import_sympy:
        pytest.importorskip("sympy")
    else:
        monkeypatch.setitem(sys.modules, "sympy", None)
    x = sr.Symbol("x")
    step = sr.lambdify(x, sr.heaviside(x))

    assert step(-1.0) == 0.0
    assert step(0.0) == 0.5
    assert step(1.0) == 1.0
    np.testing.assert_allclose(step(np.array([-1.0, 0.0, 1.0])), [0.0, 0.5, 1.0])
    np.testing.assert_allclose(
        sr.lambdify(x, sr.heaviside(x - 2))(np.array([1.0, 2.0, 3.0])),
        [0.0, 0.5, 1.0],
    )
    assert sr.lambdify(x, sr.heaviside(x) * sr.besselj(0, x))(0.0) == pytest.approx(0.5)


@pytest.mark.parametrize("modules", ["math", "numpy"])
@pytest.mark.parametrize(
    ("heads", "order", "point"),
    [
        (("digamma",), None, 0.5),
        (("polygamma", "PolyGamma"), 1, 0.5),
        (("si", "Si", "SinIntegral"), None, 0.5),
        (("ci", "Ci", "CosIntegral"), None, 0.5),
        (("ei", "Ei", "ExpIntegralEi"), None, 0.5),
        pytest.param(("li", "LogIntegral"), None, 0.5, id="log_integral"),
        (("erfi", "Erfi"), None, 0.5),
        (("fresnels", "FresnelS"), None, 0.5),
        (("fresnelc", "FresnelC"), None, 0.5),
        (("polylog", "PolyLog"), 2, 0.5),
        (("li2", "Li2"), None, 0.5),
        (("elliptic_k", "EllipticK"), None, 0.25),
        (("elliptic_e", "EllipticE"), None, 0.25),
        (("bessely", "BesselY"), 1, 0.5),
        (("besseli", "BesselI"), 1, 0.5),
        (("besselk", "BesselK"), 1, 0.5),
        (("zeta", "Zeta"), None, 2.0),
    ],
)
def test_lambdify_special_heads_without_sympy(
    heads: tuple[str, ...],
    order: int | None,
    point: float,
    modules: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "sympy", None)
    x = sr.Symbol("x")
    arguments = (x,) if order is None else (order, x)
    expressions = [sr.func(head, *arguments) for head in heads]
    evaluate = sr.lambdify(x, expressions, modules=modules)
    assert evaluate(point) == pytest.approx([sr.eval_special(heads[0], point, order)] * len(heads))
    if modules == "numpy":
        points = np.array([[point], [point + 0.125]])
        expected = np.array(sr.eval_special_batch(heads[0], points.ravel().tolist(), order))
        for value in evaluate(points):
            assert value.shape == points.shape
            np.testing.assert_allclose(value, expected.reshape(points.shape))


@pytest.mark.parametrize("modules", ["math", "numpy"])
def test_lambdify_complete_elliptic_constructors_without_sympy(
    modules: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "sympy", None)
    m = sr.Symbol("m")
    evaluate = sr.lambdify(m, [sr.elliptic_k(m), sr.elliptic_e(m)], modules=modules)
    assert evaluate(0.25) == pytest.approx([1.685750354812596, 1.4674622093394272])
    near_pole = float(np.nextafter(1.0, 0.0))
    assert evaluate(near_pole)[0] == sr.eval_special("elliptic_k", near_pole)


def test_lambdify_product_log_branches_broadcast_with_log_abs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "sympy", None)
    branch, x = sr.symbols("branch", "x")
    expressions = [sr.func("ProductLog", branch, x), sr.func("LambertW", x, branch)]
    evaluate = sr.lambdify([branch, x], [*expressions, sr.func("log_abs", x)])
    branches = np.array([[0], [-1]])
    points = np.array([-0.25, -0.3])
    w, alias, logarithm = evaluate(branches, points)
    assert w.shape == alias.shape == logarithm.shape == (2, 2)
    assert np.all(w[0] > -1) and np.all(w[1] < -1)
    np.testing.assert_allclose(w * np.exp(w), np.broadcast_to(points, w.shape))
    np.testing.assert_array_equal(alias, w)
    np.testing.assert_allclose(logarithm, np.broadcast_to(np.log(-points), w.shape))
    scalar = sr.lambdify([branch, x], expressions, modules="math")
    assert scalar(-1, -0.25) == pytest.approx([w[1, 0], w[1, 0]])


def test_plot_helpers_run_headlessly_and_use_requested_axes() -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x, y = sr.symbols("x", "y")
    fig, ax = plt.subplots()
    figures = [fig]
    try:
        returned, axes = sr.plot(
            [x**2, sr.E(3)], (x, -2, 2), points=11, labels=["square", "constant"], ax=ax
        )
        assert returned is fig and axes is ax
        assert ax.get_title().startswith("$") and ax.get_xlabel() == "$x$"
        assert [line.get_label() for line in ax.lines] == ["square", "constant"]
        np.testing.assert_allclose(ax.lines[0].get_ydata(), np.linspace(-2, 2, 11) ** 2)
        np.testing.assert_allclose(ax.lines[1].get_ydata(), np.full(11, 3.0))
        fig.canvas.draw()

        circle, parametric = sr.plot_parametric(sr.cos(x), sr.sin(x), (x, 0, 2 * np.pi), points=17)
        figures.append(circle)
        px, py = parametric.lines[0].get_data()
        np.testing.assert_allclose(px**2 + py**2, np.ones(17))

        surface, contour = sr.plot_contour(
            x**2 + y**2, (x, -2, 2), (y, -1, 1), grid=16, levels=[1, 2], filled=False
        )
        figures.append(surface)
        assert contour.collections
        assert contour.get_xlabel() == "$x$" and contour.get_ylabel() == "$y$"
    finally:
        for figure in figures:
            plt.close(figure)
