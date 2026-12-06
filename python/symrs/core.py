"""Exact expression construction, arithmetic, and assumptions.

Use `symbols` to declare symbolic variables and `E` to coerce exact
values or parse expression strings. Expressions and assumptions are
distinct from symbolic comparisons in `symrs.formula`.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Any, TypeVar, Union, overload

from ._symrs import (
    AtomType,
    ComplexFloat,
    Expr,
    Float,
    FormatOptions,
    I,
    Max,
    Min,
    ParseMode,
    Piecewise,
    PrintMode,
    SymbolAttribute,
    SymbolAttributes,
    SymbolRegistry,
    _apply_symbol,
    _assume,
    _assumption_decide,
    _Assumptions,
    _register_symbol,
    _symbol_name,
    abs,
    atanh,
    complex_expand,
    conjugate,
    disable_tracing,
    enable_tracing,
    func,
    im,
    integer,
    parse,
    parse_ergonomic,
    parse_expr,
    parse_mathematica,
    pow_rational,
    rational,
    re,
    set_namespace,
    to_mathematica,
    to_mathml,
)
from ._symrs import (
    Polynomial as _Polynomial,
)
from ._symrs import (
    RationalPolynomial as _RationalPolynomial,
)
from ._symrs import (
    register_numeric_callback as _register_numeric_callback,
)
from ._symrs import (
    symbol as _symbol,
)
from .formula import (
    And,
    Eq,
    Formula,
    Ge,
    Gt,
    Le,
    Lt,
    Ne,
    Not,
    Or,
    Relational,
    between,
    exists,
    forall,
    iff,
)

__all__ = [
    "And",
    "Assumptions",
    "AtomType",
    "ComplexFloat",
    "E",
    "Eq",
    "Expr",
    "Expression",
    "Float",
    "FormatOptions",
    "Formula",
    "Ge",
    "Gt",
    "I",
    "Integer",
    "Le",
    "Lt",
    "Max",
    "Min",
    "N",
    "Ne",
    "Not",
    "Or",
    "ParseMode",
    "Piecewise",
    "PrintMode",
    "Q",
    "Rational",
    "Relational",
    "S",
    "Symbol",
    "SymbolAttribute",
    "SymbolAttributes",
    "SymbolRegistry",
    "abs",
    "atanh",
    "between",
    "complex_expand",
    "conjugate",
    "disable_tracing",
    "enable_tracing",
    "exists",
    "forall",
    "func",
    "iff",
    "im",
    "integer",
    "oo",
    "parse",
    "parse_ergonomic",
    "parse_expr",
    "parse_mathematica",
    "pi",
    "pow_rational",
    "rational",
    "re",
    "set_namespace",
    "subs",
    "symbols",
    "to_mathematica",
    "to_mathml",
    "trace_debug",
]


Expression = Expr
Integer = integer
Rational = rational
ExprLike = Union[Expr, int, Fraction, str, Decimal, Float, _Polynomial, _RationalPolynomial]
_SymbolKey = TypeVar("_SymbolKey", bound=Union[Expr, str])


@dataclass(frozen=True)
class _Infinity:
    """Signed real infinity for calculus endpoints, not an expression node."""

    __slots__ = ("negative",)

    negative: bool

    def __repr__(self) -> str:
        return "-oo" if self.negative else "oo"

    def __pos__(self) -> _Infinity:
        return self

    def __neg__(self) -> _Infinity:
        return oo if self.negative else _negative_infinity

    def __abs__(self) -> _Infinity:
        return oo


pi: Expr = parse_mathematica("Pi")
oo = _Infinity(negative=False)
_negative_infinity = _Infinity(negative=True)


class Assumptions(_Assumptions):
    """A local set of exact sign and equality facts.

    Add facts to an instance and pass it to operations that accept an
    assumptions context. Adding a contradictory fact raises `ValueError`.

    Examples
    --------
    >>> from symrs import Assumptions, symbols
    >>> x, y = symbols("x y")
    >>> facts = Assumptions()
    >>> facts.positive(x)
    >>> facts.decide("nonnegative", x)
    True
    >>> facts.decide("negative", x)
    False
    >>> facts.decide("positive", y) is None
    True
    """

    def positive(self, expr: ExprLike) -> None:
        """Record that `expr` is strictly positive."""
        _assume(self, "positive", E(expr))

    def nonnegative(self, expr: ExprLike) -> None:
        """Record that `expr` is greater than or equal to zero."""
        _assume(self, "nonnegative", E(expr))

    def negative(self, expr: ExprLike) -> None:
        """Record that `expr` is strictly negative."""
        _assume(self, "negative", E(expr))

    def nonpositive(self, expr: ExprLike) -> None:
        """Record that `expr` is less than or equal to zero."""
        _assume(self, "nonpositive", E(expr))

    def equal(self, left: ExprLike, right: ExprLike) -> None:
        """Record that `left` and `right` have the same value."""
        _assume(self, "equal", E(left), E(right))

    def not_equal(self, left: ExprLike, right: ExprLike) -> None:
        """Record that `left` and `right` have different values."""
        _assume(self, "not_equal", E(left), E(right))

    def decide(self, predicate: str, left: ExprLike, right: ExprLike | None = None) -> bool | None:
        """Decide a predicate using the facts and the input symbol declarations.

        Parameters
        ----------
        predicate : str
            One of ``"positive"``, ``"nonnegative"``, ``"negative"``,
            ``"nonpositive"``, ``"nonzero"``, ``"real"``, ``"integer"``,
            ``"equal"``, or ``"not_equal"``.
        left : ExprLike
            The operand of a unary predicate or the left operand of an equality
            predicate.
        right : ExprLike, optional
            Required only for ``"equal"`` and ``"not_equal"``.

        Returns
        -------
        bool or None
            ``True`` if the predicate holds, ``False`` if it is refuted, or
            ``None`` if it cannot be decided.

        Examples
        --------
        >>> from symrs import Assumptions
        >>> Assumptions().decide("equal", "x + x", "2*x")
        True
        """
        return _assumption_decide(self, predicate, E(left), None if right is None else E(right))

    ask = decide


class Symbol(Expr):
    """An exact symbol with local assumptions and optional registered behavior.

    Structural attributes, metadata, and hooks are shared by qualified name.
    Assumptions are carried by the returned expression instead.

    Parameters
    ----------
    name : str
        Symbol name, optionally qualified with a namespace.
    eval : dict, optional
        Numeric callbacks keyed by ``"float"``, ``"complex"``,
        ``"decimal"``, or ``"decimal_complex"``; each takes the function
        arguments positionally. The optional ``"constant"`` hook instead
        receives the arguments as a tuple and the requested decimal digits.
    aliases, tags : list of str, optional
        Alternate names and labels to register for the symbol.
    data : dict, optional
        User metadata associated with the symbol.
    normalization : callable, optional
        Map an applied expression to another expression after structural
        canonicalization.
    print : callable, optional
        Custom display hook called with the expression and the keyword
        argument ``mode``. Returning ``None`` keeps the default display.
    derivative : callable, optional
        Return the partial derivative of an application with respect to the
        argument at the given zero-based index.
    series : callable, optional
        Map a tuple of arguments to a pair of the available order and a
        series expression.
    **assumptions : bool
        Explicit facts such as ``real=True`` or ``positive=True``. Keywords
        such as ``is_symmetric=True`` register structural attributes.

    Examples
    --------
    >>> from symrs import Symbol
    >>> x = Symbol("x", positive=True)
    >>> x.assumptions
    {'positive': True}
    >>> str(Symbol("f")(Symbol("x")))
    'f(x)'
    >>> twice = Symbol("doc_double", normalization=lambda expr: 2 * expr[0])
    >>> str(twice(3))
    '6'
    """

    def __new__(
        cls,
        name: str,
        eval: dict[str, Callable[..., Any]] | None = None,
        *,
        aliases: list[str] | None = None,
        tags: list[str] | None = None,
        data: dict[Any, Any] | None = None,
        normalization: Callable[[Expr], Expr] | None = None,
        print: Callable[..., str | None] | None = None,
        derivative: Callable[[Expr, int], Expr] | None = None,
        series: Callable[[tuple[Expr, ...]], tuple[int, Expr]] | None = None,
        **assumptions: bool,
    ) -> Symbol:
        """Construct a symbol and register options for its qualified name."""
        canonical = _symbol_name(name)
        attributes = _symbol_attributes(assumptions)
        instance = super().__new__(cls, _symbol(canonical, **assumptions))
        if eval is not None and not isinstance(eval, dict):
            raise TypeError("eval must be a dict of numeric callbacks")
        if data is not None and not isinstance(data, dict):
            raise TypeError("data must be a dict of symbol metadata")
        numeric = dict(eval) if eval is not None else {}
        callbacks = {
            key: hook
            for key, hook in (
                ("normalization", normalization),
                ("print", print),
                ("derivative", derivative),
                ("series", series),
            )
            if hook is not None
        }
        if "constant" in numeric:
            callbacks["constant"] = numeric.pop("constant")
        _register_symbol(
            canonical,
            attributes,
            [] if aliases is None else aliases,
            [] if tags is None else tags,
            None if data is None else data.copy(),
            callbacks,
        )
        if eval is not None:
            _register_numeric_callback(canonical, numeric)
        return instance

    @property
    def assumptions(self) -> dict[str, bool]:
        """The explicitly declared assumptions, excluding inferred facts."""
        return self._symbol_assumptions().get(self.symbol_name(), {})

    def __call__(self, *args: ExprLike) -> Expr:
        """Apply this symbol as a function to the given arguments.

        Arguments are converted to expressions. The resulting application
        uses the symbol's registered structural attributes and normalization.

        Examples
        --------
        >>> from symrs import Symbol
        >>> str(Symbol("f")(1, 2))
        'f(1, 2)'
        """
        return _apply_symbol(self, *(E(argument) for argument in args))


@overload
def S(
    *,
    eval: dict[str, Callable[..., Any]] | None = None,
    **options: Any,
) -> tuple[()]:
    """Return an empty tuple when no names are supplied."""
    ...


@overload
def S(
    names: str,
    /,
    *,
    eval: dict[str, Callable[..., Any]] | None = None,
    **options: Any,
) -> Symbol | tuple[Symbol, ...]:
    """Create one or more symbols from a name or separated string."""
    ...


@overload
def S(
    first: str,
    second: str,
    /,
    *rest: str,
    eval: dict[str, Callable[..., Any]] | None = None,
    **options: Any,
) -> tuple[Symbol, ...]:
    """Create a tuple of symbols from multiple arguments."""
    ...


def S(
    *names: str,
    eval: dict[str, Callable[..., Any]] | None = None,
    **options: Any,
) -> Symbol | tuple[Symbol, ...]:
    """Create symbols with shared options and hooks (interactive shorthand).

    Accepts separate names (`S('x', 'y')`) or whitespace/comma-separated
    strings (`S('x y')`, `S('x, y')`), forwarding assumptions, attributes,
    metadata, and callbacks to `Symbol`. Use `Symbol('literal name')` if
    you need a symbol whose name literally contains spaces.

    Parameters
    ----------
    *names : str
        Symbol names or whitespace/comma-separated name groups.
    eval : dict, optional
        Numeric callbacks forwarded to each `Symbol`.
    **options
        Assumptions, structural attributes, metadata, or hooks accepted by
        `Symbol`.

    Returns
    -------
    Symbol or tuple of Symbol
        A single symbol for one parsed name, or a tuple for zero or
        multiple parsed names.

    Examples
    --------
    >>> from symrs import S
    >>> str(S("x"))
    'x'
    >>> tuple(map(str, S("u v")))
    ('u', 'v')
    >>> tuple(map(str, S("u", "v")))
    ('u', 'v')
    >>> S()
    ()
    """
    if not names:
        return ()
    groups = [name.replace(",", " ").split() for name in names]
    if any(not group for group in groups):
        raise ValueError("S requires at least one symbol name in each argument")
    parsed = [name for group in groups for name in group]
    if len(parsed) == 1:
        return Symbol(parsed[0], eval=eval, **options)
    return tuple(Symbol(name, eval=eval, **options) for name in parsed)


def Q(numerator: int, denominator: int = 1) -> Expr:
    """Construct an exact rational expression ``numerator / denominator`` (shorthand for `rational`).

    Parameters
    ----------
    numerator : int
        Exact integer numerator.
    denominator : int, default=1
        Nonzero exact integer denominator.

    Returns
    -------
    Expr
        Exact reduced rational expression.

    Examples
    --------
    >>> from symrs import Q
    >>> str(Q(1, 3) + Q(1, 6))
    '1/2'
    >>> str(Q(5))
    '5'
    """
    return rational(numerator, denominator)


@overload
def symbols(names: str, /, **assumptions: bool) -> Symbol | tuple[Symbol, ...]:
    """Parse a group of one or more symbol names."""
    ...


@overload
def symbols(first: str, second: str, /, *rest: str, **assumptions: bool) -> tuple[Symbol, ...]:
    """Parse two or more groups of symbol names."""
    ...


def symbols(*names: str, **assumptions: bool) -> Symbol | tuple[Symbol, ...]:
    """Create symbols from comma- or whitespace-separated names.

    Parameters
    ----------
    *names : str
        One or more nonempty groups of symbol names. Each group can be a
        single name or a comma- or whitespace-separated string.
    **assumptions : bool
        Facts such as ``integer=True`` to declare for every returned symbol.

    Returns
    -------
    Symbol or tuple of Symbol
        A single symbol for one parsed name, otherwise a tuple in input order.

    Examples
    --------
    >>> from symrs import symbols
    >>> x, y = symbols("x, y")
    >>> str(x + y)
    'x + y'
    >>> symbols("n", integer=True).assumptions
    {'integer': True}
    """
    groups = [name.replace(",", " ").split() for name in names]
    if not groups or any(not group for group in groups):
        raise ValueError("symbols requires a name in each argument")
    parsed = [name for group in groups for name in group]
    if len(parsed) == 1:
        return S(parsed[0], eval=None, **assumptions)
    return S(parsed[0], parsed[1], *parsed[2:], eval=None, **assumptions)


def _symbol_attributes(assumptions: dict[str, bool]) -> dict[str, bool]:
    attributes = {}
    structural = ("symmetric", "antisymmetric", "cyclesymmetric", "flat", "linear", "scalar")
    inferred = ("real", "integer", "positive")
    for attribute in (*structural, *inferred):
        alias = f"is_{attribute}"
        if alias not in assumptions:
            continue
        enabled = assumptions.pop(alias)
        attributes[attribute] = enabled
        if attribute in inferred:
            if attribute in assumptions and assumptions[attribute] != enabled:
                raise ValueError(f"conflicting {attribute} and {alias} declarations")
            assumptions[attribute] = enabled
    return attributes


def E(value: ExprLike) -> Expr:
    """Convert an exact value or a string to a symbolic expression.

    Parameters
    ----------
    value : ExprLike
        An expression, integer, `fractions.Fraction`, `decimal.Decimal`,
        `Float`, polynomial, or expression string. Strings are parsed with
        the ergonomic expression grammar.

    Returns
    -------
    Expr
        The exact expression, or `value` itself if already an expression.

    Examples
    --------
    >>> from fractions import Fraction
    >>> from symrs import E
    >>> str(E(Fraction(3, 5)))
    '3/5'
    >>> str(E("x^2 + 1"))
    '1 + x^2'
    """
    if isinstance(value, Expr):
        return value
    if isinstance(value, (_Polynomial, _RationalPolynomial)):
        return value.to_expr()
    if isinstance(value, str):
        return parse_ergonomic(value)
    if isinstance(value, Fraction):
        return rational(value.numerator, value.denominator)
    if isinstance(value, Float):
        return rational(value.numerator, value.denominator)
    if isinstance(value, Decimal):
        return rational(*value.as_integer_ratio())
    if isinstance(value, bool):
        return integer(int(value))
    if isinstance(value, int):
        return integer(value)
    raise TypeError(f"cannot convert {type(value).__name__} to an expression")


def N(value: ExprLike | float) -> Expr:
    """Convert a number or other expression-like value to an exact expression.

    A Python `float` is converted using its exact binary ratio, not the
    decimal text shown when it is printed. Other inputs are handled by `E`.

    Parameters
    ----------
    value : ExprLike or float
        Value to convert. Python complex numbers are not supported.

    Returns
    -------
    Expr
        An exact symbolic expression.

    Examples
    --------
    >>> from symrs import N
    >>> str(N(0.5))
    '1/2'
    >>> str(N("0.1"))
    '1/10'
    """
    if isinstance(value, float):
        ratio = value.as_integer_ratio()
        return rational(ratio[0], ratio[1])
    if isinstance(value, complex):
        raise TypeError("use ComplexFloat for complex numeric values")
    return E(value)


def subs(
    expr: ExprLike,
    mapping: Mapping[_SymbolKey, ExprLike] | Expr | str | None = None,
    new: ExprLike | None = None,
    **kwargs: ExprLike,
) -> Expr:
    """Substitute symbols simultaneously in an exact expression.

    Accepts ``subs(expr, {x: 2})``, ``subs(expr, x, 2)``, or ``subs(expr, x=2)``.

    Parameters
    ----------
    expr : ExprLike
        Expression in which to replace symbols.
    mapping : mapping or symbol, optional
        Mapping of replacements, or a single symbol when ``new`` is provided.
    new : ExprLike, optional
        Replacement value for a single-symbol substitution.
    **kwargs : ExprLike
        Keyword symbol replacements.

    Returns
    -------
    Expr
        Expression after all replacements.

    Examples
    --------
    >>> from symrs import subs, symbols
    >>> x, y = symbols("x y")
    >>> str(subs(x + 2*y, {x: y, y: x}))
    'y + 2*x'
    >>> subs(x**2 + 1, x, 3) == 10
    True
    """
    coerced_kwargs: dict[str, Expr] = {name: E(val) for name, val in kwargs.items()}
    if isinstance(mapping, Mapping):
        if new is not None:
            raise TypeError("subs cannot combine a mapping with a positional replacement value")
        replacements: dict[Expr | str, Expr] = {
            symbol: E(value) for symbol, value in mapping.items()
        }
        return E(expr).subs(replacements, **coerced_kwargs)
    if mapping is not None:
        if new is None:
            raise TypeError("subs expects a mapping or (symbol, value) pair")
        return E(expr).subs(mapping, E(new), **coerced_kwargs)
    if new is not None:
        raise TypeError("subs received replacement value without a symbol")
    return E(expr).subs(**coerced_kwargs)


@contextmanager
def trace_debug(filter: str = "symrs=debug,symrs_python=debug") -> Generator[None, None, None]:
    """Temporarily enable Rust debug tracing to stderr for a block."""
    enable_tracing(filter)
    try:
        yield
    finally:
        disable_tracing()
