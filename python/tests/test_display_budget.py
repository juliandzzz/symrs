"""Bound automatic notebook rendering without changing exact conversion APIs."""

from __future__ import annotations

from collections.abc import Iterator
from time import perf_counter
from types import SimpleNamespace
from typing import Any

import pytest
import symrs as sr


@pytest.fixture(autouse=True)
def reset_display() -> Iterator[None]:
    yield
    sr.init_printing(use_latex=False, use_unicode=False)


def _shared_expression(depth: int) -> sr.Expr:
    e = sr.S("x")
    for _ in range(depth):
        e = sr.sin(e) + e * e
    return e


@pytest.mark.parametrize("depth", [40, 60])
def test_display_does_not_expand_shared_dag(depth: int) -> None:
    expr = _shared_expression(depth)
    start = perf_counter()
    representations = [repr(expr), expr._repr_latex_(), expr._repr_html_()]
    elapsed = perf_counter() - start
    assert elapsed < 0.05
    for text in representations:
        assert text is not None and len(text) <= 4096
        assert "DAG nodes" in text and ".latex()" in text


def test_large_arrays_and_polynomials_use_metadata_before_conversion() -> None:
    x = sr.S("x")
    polynomial = sr.polynomial(" + ".join(f"x^{i}" for i in range(10_000)), [x])
    matrix = sr.M([[x] * 100] * 100)
    for obj, summary in (
        (polynomial, "10000 terms"),
        (matrix, "100 \N{MULTIPLICATION SIGN} 100 matrix"),
    ):
        for text in (repr(obj), obj._repr_html_(), obj._repr_latex_()):
            assert text is not None and summary in text and len(text) <= 4096


def test_small_matrix_can_still_contain_an_exponential_expression() -> None:
    matrix = sr.M([[_shared_expression(40)]])
    assert "1 \N{MULTIPLICATION SIGN} 1 matrix" in repr(matrix)
    assert "1 \N{MULTIPLICATION SIGN} 1 matrix" in matrix._repr_latex_()


def test_configuring_limits_without_ipython_preserves_explicit_outputs() -> None:
    x = sr.S("x")
    expr = _shared_expression(6)
    poly = sr.polynomial((1 + x) ** 20, [x])
    ratio = sr.RationalPolynomial.parse("(1 + x)^20 / (x + 2)", [x])
    matrix = sr.M([[x, 1]])
    objects = (expr, poly, ratio, matrix)
    exact = [(str(value), value.to_latex(), repr(value)) for value in objects]
    assert not sr.init_printing(
        use_latex=False, use_unicode=False, max_display_chars=40, max_matrix_dim=1
    )
    for value, (text, tex, _) in zip(objects, exact):
        assert len(repr(value)) <= 40
        assert len(value._repr_latex_()) <= 40
        assert value.latex() == sr.latex(value) == tex
        assert str(value) == text
    assert "1 \N{MULTIPLICATION SIGN} 2 matrix" in repr(matrix)

    sr.init_printing(
        use_latex=False, use_unicode=False, max_display_chars=None, max_matrix_dim=None
    )
    for value, (_, tex, plain) in zip(objects, exact):
        assert repr(value) == plain
        assert value._repr_latex_() == f"${tex}$"
        assert value._repr_html_() is None


def test_ipython_checks_the_whole_container_before_mathml_or_latex() -> None:
    plain: dict[type, Any] = {}
    math: dict[type, Any] = {}

    def formatter(handlers: dict[type, Any]) -> SimpleNamespace:
        def register(cls: type, handler: Any = None) -> Any:
            if handler is not None:
                handlers[cls] = handler
            return handlers.get(cls)

        return SimpleNamespace(for_type=register)

    formats = {"text/plain": formatter(plain), "text/latex": formatter(math)}
    shell = SimpleNamespace(display_formatter=SimpleNamespace(formatters=formats))
    assert sr.init_printing(ip=shell, max_display_chars=80)
    expr = _shared_expression(40)
    output: list[str] = []
    printer = SimpleNamespace(text=output.append)
    plain[sr.Expr](expr, printer, False)
    assert "DAG nodes" in output.pop()
    for value in ([{"answer": expr}], [sr.S("x")] * 100_000, [sr.Eq(expr, 1)]):
        plain[list](value, printer, False)
        for display in (output.pop(), math[list](value)):
            assert f"{len(value)} item" in display and len(display) <= 80


@pytest.mark.parametrize("limit", [1, 8, 24, 80])
def test_literal_width_is_checked_before_formatting(limit: int) -> None:
    sr.init_printing(use_latex=False, use_unicode=False, max_display_chars=limit)
    for obj in (sr.E(10**30_000), sr.S("y" * 10_000)):
        for text in (repr(obj), obj._repr_html_(), obj._repr_latex_()):
            assert text is not None and 0 < len(text) <= limit


def test_generic_unary_head_renders_each_argument_once() -> None:
    expr = sr.S("x")
    for _ in range(40):
        expr = sr.func("f", expr)
    assert expr._repr_latex_().count("operatorname") == 40
