"""LaTeX and terminal display for symbolic results and Python containers."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fractions import Fraction
from importlib import import_module
from itertools import chain
from math import isinf
from typing import TYPE_CHECKING, Any, Union

from ._symrs import Expr, Matrix, Polynomial, RationalPolynomial
from .core import _Infinity
from .formula import Formula, Relational, _Binary, _Negated, _Quantified

if TYPE_CHECKING:
    from xml.etree.ElementTree import Element

__all__ = ["init_printing", "latex", "pprint", "pretty"]

_CONTAINERS = (list, tuple, dict, set)
_Container = Union[list[object], tuple[object, ...], dict[object, object], set[object]]
_PLAIN_TYPES = (Expr, Matrix, Polynomial, RationalPolynomial, Formula, _Infinity)


def latex(obj: object) -> str:
    """Return LaTeX math source without surrounding math delimiters.

    Objects can supply ``to_latex()`` or ``_repr_latex_()``. Lists,
    tuples, dictionaries, and sets are rendered recursively; unrecognized
    objects are rendered as escaped text.
    """
    return _latex(obj, set())


def pretty(obj: object, *, use_unicode: bool = True) -> str:
    """Format a symbolic result as terminal text, with aligned fractions and matrices.

    The Unicode layout shows expression values (not domain conditions).
    Pass ``use_unicode=False`` for native expression strings and ASCII borders.
    """
    return "\n".join(row.rstrip() for row in _pretty(obj, use_unicode, set()).rows)


def pprint(obj: object, *, use_unicode: bool = True) -> None:
    """Print the terminal representation of a symbolic result."""
    print(pretty(obj, use_unicode=use_unicode))


def init_printing(*, use_latex: bool = True, use_unicode: bool = True, ip: Any = None) -> bool:
    """Install rich display formatters in the supplied or current IPython shell.

    Containers are formatted only when they contain SymRS values. Native
    HTML and SVG representations are unaffected. Return whether any formatter
    was registered; outside IPython, use :func:`pretty` or :func:`pprint`.
    """
    if not (use_latex or use_unicode):
        return False
    if ip is None:
        try:
            ipython = import_module("IPython")
        except ModuleNotFoundError as exc:
            if exc.name != "IPython":
                raise
            return False
        ip = ipython.get_ipython()
    if ip is None:
        return False

    formatters = ip.display_formatter.formatters
    registered = False
    if use_latex and (formatter := formatters.get("text/latex")) is not None:
        for container in _CONTAINERS:
            default = formatter.for_type(container)
            if not isinstance(default, _LatexContainer):
                formatter.for_type(container, _LatexContainer(default))
        registered = True
    if use_unicode and (formatter := formatters.get("text/plain")) is not None:
        for cls in _PLAIN_TYPES:
            formatter.for_type(cls, _plain_math)
        for container in _CONTAINERS:
            default = formatter.for_type(container)
            if not isinstance(default, _PlainContainer):
                formatter.for_type(container, _PlainContainer(default))
        registered = True
    return registered


def _latex(obj: object, active: set[int]) -> str:
    for method in ("to_latex", "_repr_latex_"):
        render = getattr(obj, method, None)
        if callable(render):
            result = render()
            if isinstance(result, tuple) and method == "_repr_latex_":
                result, _metadata = result
            if isinstance(result, str):
                return _math_body(result)
    if isinstance(obj, Fraction):
        return rf"\frac{{{obj.numerator}}}{{{obj.denominator}}}"
    if isinstance(obj, bool):
        return rf"\mathrm{{{obj}}}"
    if isinstance(obj, int):
        return str(obj)
    if isinstance(obj, _Infinity) or (isinstance(obj, float) and isinf(obj)):
        negative = obj.negative if isinstance(obj, _Infinity) else obj < 0
        return ("-" if negative else "") + r"\infty"
    if isinstance(obj, float):
        return str(obj)
    if isinstance(obj, _Binary):
        op = r"\land" if obj.kind == "and" else r"\lor"
        return rf"\left({_latex(obj.left, active)} {op} {_latex(obj.right, active)}\right)"
    if isinstance(obj, _Negated):
        return rf"\neg\left({_latex(obj.body, active)}\right)"
    if isinstance(obj, _Quantified):
        return rf"\{obj.kind} {_latex(obj.var, active)}\,\left({_latex(obj.body, active)}\right)"
    if isinstance(obj, (Polynomial, RationalPolynomial)):
        return obj.to_expr().to_latex()
    if isinstance(obj, _CONTAINERS):
        if id(obj) in active:
            return r"\ldots"
        active = active | {id(obj)}
        left, right = _delimiters(obj)
        if left == "{":
            left, right = r"\{", r"\}"
        content = ", ".join(
            ": ".join(_latex(item, active) for item in entry) for entry in _entries(obj)
        )
        if isinstance(obj, tuple) and len(obj) == 1:
            content += ","
        return rf"\left{left}{content}\right{right}"
    return rf"\text{{{str(obj).translate(_LATEX_ESCAPE)}}}"


_LATEX_ESCAPE = str.maketrans(
    {
        "\\": r"\textbackslash{}",
        "^": r"\textasciicircum{}",
        "~": r"\textasciitilde{}",
        **{c: "\\" + c for c in "#$%&_{}"},
    }
)


def _math_body(rendered: str) -> str:
    rendered = rendered.strip()
    for left, right in (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
        if (
            len(rendered) >= len(left) + len(right)
            and rendered.startswith(left)
            and rendered.endswith(right)
        ):
            return rendered[len(left) : -len(right)].strip()
    return rendered


def _delimiters(obj: _Container) -> tuple[str, str]:
    if isinstance(obj, list):
        return "[", "]"
    if isinstance(obj, tuple):
        return "(", ")"
    return "{", "}"


def _entries(obj: _Container) -> Iterable[tuple[object, ...]]:
    if isinstance(obj, dict):
        yield from obj.items()
    else:
        items = sorted(obj, key=repr) if isinstance(obj, set) else obj
        yield from ((item,) for item in items)


@dataclass(frozen=True)
class _Box:
    rows: tuple[str, ...]
    baseline: int = 0

    @property
    def width(self) -> int:
        return max(map(len, self.rows))


def _text(text: str) -> _Box:
    return _Box(tuple(text.split("\n")))


def _beside(*boxes: _Box) -> _Box:
    if not boxes:
        return _text("")
    above = max(box.baseline for box in boxes)
    below = max(len(box.rows) - box.baseline - 1 for box in boxes)
    columns = [
        (" " * box.width,) * (above - box.baseline)
        + tuple(row.ljust(box.width) for row in box.rows)
        + (" " * box.width,) * (below + box.baseline + 1 - len(box.rows))
        for box in boxes
    ]
    return _Box(tuple("".join(row) for row in zip(*columns)), above)


def _join(boxes: Iterable[_Box], separator: str) -> _Box:
    parts: list[_Box] = []
    for box in boxes:
        if parts:
            parts.append(_text(separator))
        parts.append(box)
    return _beside(*parts)


def _fraction(top: _Box, bottom: _Box) -> _Box:
    width = max(top.width, bottom.width)
    return _Box(
        (
            *(row.center(width) for row in top.rows),
            "─" * width,
            *(row.center(width) for row in bottom.rows),
        ),
        len(top.rows),
    )


def _pretty(obj: object, unicode: bool, active: set[int]) -> _Box:
    if isinstance(obj, Expr):
        if unicode:
            from xml.etree.ElementTree import fromstring

            return _mathml_box(fromstring(obj.to_mathml()))
        return _text(str(obj))
    if isinstance(obj, Matrix):
        return _matrix(obj, unicode, active)
    if isinstance(obj, (Polynomial, RationalPolynomial)):
        return _pretty(obj.to_expr(), unicode, active)
    if isinstance(obj, _Infinity):
        return _text((_MINUS if obj.negative else "") + "∞" if unicode else str(obj))
    if isinstance(obj, float) and unicode and isinf(obj):
        return _text(f"{_MINUS}∞" if obj < 0 else "∞")
    if isinstance(obj, Fraction) and unicode:
        numerator = _text(str(obj.numerator).replace("-", _MINUS))
        if obj.denominator == 1:
            return numerator
        return _fraction(numerator, _text(str(obj.denominator)))
    if isinstance(obj, Formula):
        return _pretty_formula(obj, unicode, active)
    if isinstance(obj, _CONTAINERS):
        if id(obj) in active:
            return _text("...")
        active = active | {id(obj)}
        if isinstance(obj, set) and not obj:
            return _text("set()")
        left, right = _delimiters(obj)
        if isinstance(obj, tuple) and len(obj) == 1:
            right = ",)"
        body = _join(
            (
                _join((_pretty(item, unicode, active) for item in entry), ": ")
                for entry in _entries(obj)
            ),
            ", ",
        )
        return _beside(_text(left), body, _text(right))
    return _text(repr(obj))


def _pretty_formula(obj: Formula, unicode: bool, active: set[int]) -> _Box:
    def render(part: object) -> _Box:
        return _pretty(part, unicode, active)

    if isinstance(obj, Relational):
        op = _RELATIONS.get(obj.op, obj.op) if unicode else obj.op
        return _beside(render(obj.lhs), _text(f" {op} "), render(obj.rhs))
    if isinstance(obj, _Binary):
        op = ("∧" if obj.kind == "and" else "\N{LOGICAL OR}") if unicode else obj.kind
        return _beside(
            _text("("), render(obj.left), _text(f" {op} "), render(obj.right), _text(")")
        )
    if isinstance(obj, _Negated):
        return _beside(_text("¬(" if unicode else "not ("), render(obj.body), _text(")"))
    if isinstance(obj, _Quantified):
        op = ("∀" if obj.kind == "forall" else "∃") if unicode else obj.kind
        return _beside(_text(f"{op} "), render(obj.var), _text(": "), render(obj.body))
    return _text(str(obj))


def _matrix(obj: Matrix, unicode: bool, active: set[int]) -> _Box:
    cells = [[_pretty(value, unicode, active) for value in row] for row in obj.to_list()]
    widths = [max(cell.width for cell in column) for column in zip(*cells)]
    rows = [
        line
        for row in cells
        for line in _join(
            (
                _Box(tuple(text.rjust(width) for text in cell.rows), cell.baseline)
                for cell, width in zip(row, widths)
            ),
            "  ",
        ).rows
    ]
    width = max(map(len, rows), default=0)
    tl, tr, bl, br, vertical, horizontal = "┌┐└┘│─" if unicode else "++++|-"
    return _Box(
        (
            tl + horizontal * (width + 2) + tr,
            *(f"{vertical} {row.ljust(width)} {vertical}" for row in rows),
            bl + horizontal * (width + 2) + br,
        ),
        (len(rows) + 1) // 2,
    )


_GREEK = dict(
    zip(
        [
            "alpha",
            "beta",
            "gamma",
            "delta",
            "epsilon",
            "zeta",
            "eta",
            "theta",
            "iota",
            "kappa",
            "lambda",
            "mu",
            "nu",
            "xi",
            "omicron",
            "pi",
            "rho",
            "sigma",
            "tau",
            "upsilon",
            "phi",
            "chi",
            "psi",
            "omega",
            "Gamma",
            "Delta",
            "Theta",
            "Lambda",
            "Xi",
            "Pi",
            "Sigma",
            "Upsilon",
            "Phi",
            "Psi",
            "Omega",
        ],
        "αβγδεζηθικλμνξοπρστυφχψωΓΔΘΛΞΠΣΥΦΨΩ",
    )
)
_MINUS = "\N{MINUS SIGN}"
_SUPERSCRIPTS = str.maketrans(f"0123456789+-{_MINUS}=()in", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁼⁽⁾ⁱⁿ")
_RELATIONS = {"==": "=", "<=": "≤", ">=": "≥", "!=": "≠"}


def _mathml_box(node: Element) -> _Box:
    tag = node.tag.rsplit("}", 1)[-1]
    if tag == "mi":
        name = node.text or ""
        return _text(_GREEK.get(name, name))
    if tag == "mn":
        return _text((node.text or "").replace("-", _MINUS))
    if tag == "mo":
        operator = node.text or ""
        return _text(
            {"\N{MULTIPLICATION SIGN}": " · ", "\u2061": "", ",": ", "}.get(operator, operator)
        )
    children = [_mathml_box(child) for child in node]
    if tag == "mfrac":
        return _fraction(*children)
    if tag == "msqrt":
        root = _beside(*children)
        if len(root.rows) == 1:
            value = root.rows[0]
            return _text(f"√({value})" if (" " in value or _MINUS in value) else f"√{value}")
        return _Box(
            (
                " " + "─" * root.width,
                *(
                    ("√" if index == root.baseline else " ") + row
                    for index, row in enumerate(root.rows)
                ),
            ),
            root.baseline + 1,
        )
    if tag == "msup":
        base, power = children
        if len(power.rows) == 1 and all(ord(c) in _SUPERSCRIPTS for c in power.rows[0]):
            return _beside(base, _text(power.rows[0].translate(_SUPERSCRIPTS)))
        return _beside(base, _Box((*power.rows, ""), len(power.rows)))
    for index, child in enumerate(node):
        if index and child.tag.endswith("}mo") and child.text in ("+", _MINUS, "±"):
            children[index] = _text(f" {child.text} ")
    return _beside(*children)


def _contains_symrs(obj: object, seen: set[int]) -> bool:
    if isinstance(obj, _CONTAINERS):
        if id(obj) in seen:
            return False
        seen.add(id(obj))
        items = chain(obj, obj.values()) if isinstance(obj, dict) else obj
        return any(_contains_symrs(item, seen) for item in items)
    return any(base.__module__.partition(".")[0] == "symrs" for base in type(obj).__mro__)


@dataclass(frozen=True)
class _LatexContainer:
    default: Callable[[object], Any] | None

    def __call__(self, value: object) -> Any:
        if _contains_symrs(value, set()):
            return f"${latex(value)}$"
        return self.default(value) if self.default is not None else None


def _plain_math(value: object, printer: Any, cycle: bool) -> None:
    printer.text("..." if cycle else pretty(value))


@dataclass(frozen=True)
class _PlainContainer:
    default: Callable[[object, Any, bool], None] | None

    def __call__(self, value: object, printer: Any, cycle: bool) -> None:
        if not cycle and _contains_symrs(value, set()):
            printer.text(pretty(value))
        elif self.default is not None:
            self.default(value, printer, cycle)
        else:
            printer.text(repr(value))
