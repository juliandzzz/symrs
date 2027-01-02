"""Bidirectional conversion between :mod:`symrs` and :mod:`sympy`."""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from typing import Any, overload

import sympy

from . import _symrs
from .core import Symbol, _Infinity, oo, pi

__all__ = ["from_sympy", "to_sympy"]

_SYMPY_TO_SYMRS: dict[type, str] = {
    sympy.sin: "sin",
    sympy.cos: "cos",
    sympy.tan: "tan",
    sympy.exp: "exp",
    sympy.log: "log",
    sympy.atan: "ArcTan",
    sympy.asin: "ArcSin",
    sympy.acos: "ArcCos",
    sympy.acot: "ArcCot",
    sympy.asec: "ArcSec",
    sympy.acsc: "ArcCsc",
    sympy.sinh: "sinh",
    sympy.cosh: "cosh",
    sympy.tanh: "tanh",
    sympy.asinh: "ArcSinh",
    sympy.acosh: "ArcCosh",
    sympy.atanh: "ArcTanh",
    sympy.acoth: "ArcCoth",
    sympy.asech: "ArcSech",
    sympy.acsch: "ArcCsch",
    sympy.Abs: "Abs",
    sympy.re: "re",
    sympy.im: "im",
    sympy.conjugate: "conjugate",
    sympy.cot: "cot",
    sympy.sec: "sec",
    sympy.csc: "csc",
    sympy.coth: "coth",
    sympy.sech: "sech",
    sympy.csch: "csch",
    sympy.gamma: "gamma",
    sympy.polygamma: "PolyGamma",
    sympy.zeta: "zeta",
    sympy.uppergamma: "Gamma",
    sympy.loggamma: "LogGamma",
    sympy.LambertW: "ProductLog",
    sympy.expint: "ExpIntegralE",
    sympy.fresnels: "FresnelS",
    sympy.fresnelc: "FresnelC",
    sympy.Ei: "ExpIntegralEi",
    sympy.Si: "SinIntegral",
    sympy.Ci: "CosIntegral",
    sympy.Shi: "SinhIntegral",
    sympy.Chi: "CoshIntegral",
    sympy.li: "LogIntegral",
    sympy.erf: "erf",
    sympy.erfc: "Erfc",
    sympy.erfi: "Erfi",
    sympy.airyai: "AiryAi",
    sympy.airybi: "AiryBi",
    sympy.airyaiprime: "AiryAiPrime",
    sympy.airybiprime: "AiryBiPrime",
    sympy.digamma: "digamma",
    sympy.trigamma: "trigamma",
    sympy.besselj: "BesselJ",
    sympy.bessely: "BesselY",
    sympy.besseli: "BesselI",
    sympy.besselk: "BesselK",
    sympy.polylog: "PolyLog",
    sympy.elliptic_k: "elliptic_k",
    sympy.elliptic_e: "elliptic_e",
    sympy.elliptic_f: "symrs::math::EllipticFParameter",
    sympy.elliptic_pi: "symrs::math::EllipticPiParameter",
    sympy.legendre: "legendre",
    sympy.chebyshevt: "chebyshevt",
    sympy.hermite: "hermite",
    sympy.laguerre: "laguerre",
}
if hasattr(sympy, "appellf1"):
    _SYMPY_TO_SYMRS[sympy.appellf1] = "AppellF1"


def _sqrt(argument: sympy.Expr) -> sympy.Expr:
    return sympy.sqrt(argument)


def _log_abs(argument: sympy.Expr) -> sympy.Expr:
    return sympy.log(sympy.Abs(argument))


def _real_power(base: sympy.Expr, exponent: sympy.Expr) -> sympy.Expr:
    return base**exponent


def _elliptic_f(amplitude: sympy.Expr, modulus: sympy.Expr) -> sympy.Expr:
    if amplitude == sympy.pi / 2:
        return sympy.elliptic_k(modulus**2)
    return sympy.elliptic_f(amplitude, modulus**2)


def _elliptic_e(amplitude: sympy.Expr, modulus: sympy.Expr) -> sympy.Expr:
    if amplitude == sympy.pi / 2:
        return sympy.elliptic_e(modulus**2)
    return sympy.elliptic_e(amplitude, modulus**2)


def _product_log(first: sympy.Expr, second: sympy.Expr | None = None) -> sympy.Expr:
    if second is None:
        return sympy.LambertW(first)
    return sympy.LambertW(second, first)


def _hyper(*arguments: sympy.Expr) -> sympy.Expr:
    if len(arguments) < 3:
        raise ValueError("malformed HypergeometricPFQ arguments")
    upper_count, lower_count, *parameters, argument = arguments
    if (
        not isinstance(upper_count, sympy.Integer)
        or not isinstance(lower_count, sympy.Integer)
        or upper_count < 0
        or lower_count < 0
        or upper_count + lower_count != len(parameters)
    ):
        raise ValueError("malformed HypergeometricPFQ parameter counts")
    split = int(upper_count)
    return sympy.hyper(parameters[:split], parameters[split:], argument)


_SYMRS_TO_SYMPY: dict[str, Callable[..., sympy.Expr]] = {
    **{name: function for function, name in _SYMPY_TO_SYMRS.items()},
    "Power": sympy.Pow,
    "sqrt": _sqrt,
    "log_abs": _log_abs,
    "real_power": _real_power,
    "principal_power": sympy.Pow,
    "Integrate": sympy.Integral,
    "abs": sympy.Abs,
    "digamma": sympy.digamma,
    "Erf": sympy.erf,
    "Zeta": sympy.zeta,
    "ProductLog": _product_log,
    "elliptic_f": sympy.elliptic_f,
    "EllipticF": _elliptic_f,
    "EllipticE": _elliptic_e,
    "HypergeometricPFQ": _hyper,
    "EllipticK": sympy.elliptic_k,
    "Hypergeometric0F1": lambda b, z: sympy.hyper([], [b], z),
    "Hypergeometric1F1": lambda a, b, z: sympy.hyper([a], [b], z),
    "Hypergeometric2F1": lambda a, b, c, z: sympy.hyper([a, b], [c], z),
    "I": lambda: sympy.I,
    "Pi": lambda: sympy.pi,
    "E": lambda: sympy.E,
}


def _symrs_rational(expr: sympy.Rational) -> _symrs.Expr:
    return _symrs.rational(int(expr.p), int(expr.q))


@overload
def from_sympy(expr: sympy.Symbol) -> Symbol: ...


@overload
def from_sympy(expr: sympy.Piecewise) -> _symrs.Piecewise: ...


@overload
def from_sympy(expr: sympy.Expr) -> _symrs.Expr | _symrs.Piecewise | _Infinity: ...


def from_sympy(expr: sympy.Expr) -> _symrs.Expr | _symrs.Piecewise | _Infinity:
    """Convert a supported SymPy expression to an exact SymRS expression or signed infinity.

    Parameters
    ----------
    expr : sympy.Expr
        Supported symbolic expression, exact number, or signed infinity.
        Floating-point literals are unsupported.

    Returns
    -------
    symrs.Expr, symrs.Piecewise, or signed infinity
        Exact converted expression, an ordered real piecewise expression, or signed `symrs.oo`.

    Notes
    -----
    Named applications are translated structurally. Use native special
    function constructors for evaluation or real-domain validation.

    Examples
    --------
    >>> import sympy
    >>> from symrs.sympy_bridge import from_sympy
    >>> print(from_sympy(sympy.Rational(2, 3)))
    2/3
    """
    if expr is sympy.oo:
        return oo
    if expr is sympy.S.NegativeInfinity:
        return -oo
    symbols: dict[str, sympy.Symbol] = {}
    if isinstance(expr, sympy.Piecewise):
        guarded = _from_guarded_piecewise(expr, symbols)
        if guarded is not None:
            return guarded
        return _from_piecewise(expr, symbols)
    return _from_sympy(expr, symbols)


def _from_piecewise(
    expr: sympy.Piecewise, symbols: dict[str, sympy.Symbol]
) -> _symrs.Piecewise:
    branches = []
    default = None
    for pair in expr.args:
        value, condition = pair.args
        converted = _from_sympy(value, symbols)
        if condition is sympy.true:
            default = converted
            break
        operators = {
            sympy.Eq: "eq",
            sympy.Ne: "ne",
            sympy.Gt: "gt",
            sympy.Ge: "ge",
            sympy.Lt: "lt",
            sympy.Le: "le",
        }
        rel = operators.get(type(condition))
        if not isinstance(condition, sympy.core.relational.Relational) or rel is None:
            raise TypeError(f"unsupported SymPy Piecewise condition: {condition!r}")
        branches.append((
            converted,
            rel,
            _from_sympy(condition.lhs, symbols),
            _from_sympy(condition.rhs, symbols),
        ))
    return _symrs.Piecewise(branches, default)


def _from_sympy(expr: sympy.Basic, symbols: dict[str, sympy.Symbol]) -> _symrs.Expr:
    if isinstance(expr, sympy.Integer):
        return _symrs.integer(int(expr))
    if isinstance(expr, sympy.Rational):
        return _symrs_rational(expr)
    if isinstance(expr, sympy.Symbol):
        if isinstance(expr, sympy.Dummy):
            raise TypeError("SymPy Dummy symbols cannot be represented by name")
        existing = symbols.setdefault(expr.name, expr)
        if existing != expr:
            raise TypeError(f"distinct SymPy symbols share the name {expr.name!r}")
        assumptions = {
            flag: value
            for flag, value in expr._assumptions_orig.items()
            if (flag, value) != ("commutative", True)
        }
        return Symbol(expr.name, **assumptions) if assumptions else _symrs.symbol(expr.name)
    if isinstance(expr, sympy.Add):
        result = _symrs.integer(0)
        for term in expr.args:
            result = result + _from_sympy(term, symbols)
        return result
    if isinstance(expr, sympy.Mul):
        result = _symrs.integer(1)
        for factor in expr.args:
            result = result * _from_sympy(factor, symbols)
        return result
    if isinstance(expr, sympy.Piecewise):
        guarded = _from_guarded_piecewise(expr, symbols)
        if guarded is not None:
            return guarded
        raise TypeError("nested SymPy Piecewise expressions are unsupported")
    if isinstance(expr, sympy.Pow):
        base = _from_sympy(expr.base, symbols)
        exponent = expr.exp
        if isinstance(exponent, sympy.Integer):
            return base ** int(exponent)
        if isinstance(exponent, sympy.Rational):
            if exponent.q % 2 and expr.base.is_nonnegative is not True:
                return _symrs.func("Power", base, _symrs_rational(exponent))
            return _symrs.pow_rational(base, int(exponent.p), int(exponent.q))
        return base ** _from_sympy(exponent, symbols)
    if isinstance(expr, sympy.hyper):
        return _symrs.hyper(
            (_from_sympy(parameter, symbols) for parameter in expr.ap),
            (_from_sympy(parameter, symbols) for parameter in expr.bq),
            _from_sympy(expr.argument, symbols),
        )
    if isinstance(expr, sympy.Function):
        return _from_sympy_function(expr, symbols)
    if expr is sympy.pi:
        return pi
    if expr is sympy.E:
        return _symrs.func("E")
    if expr is sympy.I:
        return _symrs.I
    raise TypeError(f"unsupported SymPy object: {expr!r}")


def _from_guarded_piecewise(
    expr: sympy.Piecewise, symbols: dict[str, sympy.Symbol]
) -> _symrs.Expr | None:
    if len(expr.args) != 2:
        return None
    fallback, otherwise = expr.args[1].args
    if fallback is not sympy.nan or otherwise is not sympy.true:
        return None
    value, condition = expr.args[0].args
    guards = condition.args if isinstance(condition, sympy.And) else (condition,)
    operands = []
    for guard in guards:
        if not isinstance(guard, sympy.Unequality) or guard.rhs != 0:
            return None
        operands.append(_from_sympy(guard.lhs, symbols))
    return _from_sympy(value, symbols)._with_nonzero_guards(operands)


def _from_sympy_function(expr: sympy.Function, symbols: dict[str, sympy.Symbol]) -> _symrs.Expr:
    symrs_name = _SYMPY_TO_SYMRS.get(type(expr))
    if symrs_name is None:
        raise TypeError(f"unsupported SymPy function: {type(expr).__name__}")
    arguments = expr.args
    if expr.func is sympy.LambertW and len(arguments) == 2:
        # SymRS uses the Mathematica order, ProductLog(branch, z).
        arguments = arguments[::-1]
    elif expr.func is sympy.zeta and len(arguments) == 2:
        symrs_name = "Zeta"
    elif expr.func is sympy.elliptic_pi and len(arguments) == 2:
        n, m = arguments
        arguments = (n, sympy.pi / 2, m)
    return _symrs.func(symrs_name, *(_from_sympy(argument, symbols) for argument in arguments))


def to_sympy(expr: _symrs.Expr | _symrs.Piecewise | _Infinity) -> sympy.Expr:
    """Convert an exact expression, ordered piecewise expression, or signed infinity.

    Parameters
    ----------
    expr : symrs.Expr, symrs.Piecewise, or signed infinity
        Exact expression, ordered real piecewise expression, or signed infinity to translate.

    Returns
    -------
    sympy.Expr
        Converted expression, retaining declared symbol assumptions and explicit
        nonzero conditions. Other SymRS domain predicates are not exported.

    Examples
    --------
    >>> from symrs import S
    >>> from symrs.sympy_bridge import to_sympy
    >>> to_sympy(S("x") ** 2)
    x**2
    """
    if isinstance(expr, _Infinity):
        return -sympy.oo if expr.negative else sympy.oo
    if isinstance(expr, _symrs.Piecewise):
        predicates = {
            "==": sympy.Eq, "!=": sympy.Ne, ">": sympy.Gt, ">=": sympy.Ge,
            "<": sympy.Lt, "<=": sympy.Le,
        }
        branches: list[tuple[sympy.Expr, sympy.Basic]] = [
            (to_sympy(value), predicates[relation](to_sympy(left), to_sympy(right)))
            for value, relation, left, right in expr._sympy_branches()
        ]
        default = expr._sympy_default()
        if default is not None:
            branches.append((to_sympy(default), sympy.true))
        return sympy.Piecewise(*branches)
    if not isinstance(expr, _symrs.Expr):
        raise TypeError(f"expected a SymRS expression, Piecewise, or signed infinity, got {type(expr).__name__}")
    assumptions = expr._symbol_assumptions()
    converted = _to_sympy(expr, assumptions)
    guards = [sympy.Ne(_to_sympy(arg, assumptions), 0) for arg in expr._nonzero_guards()]
    if guards:
        return sympy.Piecewise((converted, sympy.And(*guards)), (sympy.nan, True))
    return converted


def _to_sympy(expr: _symrs.Expr, assumptions: dict[str, dict[str, bool]]) -> sympy.Expr:
    kind = expr.kind()
    if kind == "rational":
        rat = expr.as_rational()
        assert rat is not None
        return sympy.Rational(rat.numerator, rat.denominator)
    if kind == "symbol":
        name = expr.name
        assert name is not None
        return sympy.Symbol(name, **assumptions.get(name, {}))
    if kind == "add":
        return sympy.Add(*(_to_sympy(operand, assumptions) for operand in expr.operands()))
    if kind == "mul":
        return sympy.Mul(*(_to_sympy(factor, assumptions) for factor in expr.operands()))
    if kind == "pow":
        pow_parts = expr.power()
        assert pow_parts is not None
        base, exponent = pow_parts
        return _to_sympy(base, assumptions) ** int(exponent)
    if kind == "rational_pow":
        rpow_parts = expr.rational_power()
        assert rpow_parts is not None
        base, numerator, denominator = rpow_parts
        base = _to_sympy(base, assumptions)
        exponent = sympy.Rational(int(numerator), int(denominator))
        if exponent.q % 2:
            return sympy.real_root(base, exponent.q) ** exponent.p
        return base**exponent
    if kind == "function":
        name = expr.function_name()
        assert name is not None
        handler = _SYMRS_TO_SYMPY.get(name)
        arguments = [_to_sympy(argument, assumptions) for argument in expr.function_args()]
        if handler is None:
            fn: Any = sympy.Function(name)
            return fn(*arguments)
        return handler(*arguments)
    raise TypeError(f"unsupported expression kind: {kind}")


def roundtrip(expr: sympy.Expr) -> sympy.Expr:
    """Convert a SymPy expression through SymRS and back to SymPy.

    Parameters
    ----------
    expr : sympy.Expr
        Expression supported by `from_sympy()`.

    Returns
    -------
    sympy.Expr
        The result of converting back with `to_sympy()`.

    Examples
    --------
    >>> import sympy
    >>> from symrs.sympy_bridge import roundtrip
    >>> x = sympy.Symbol("x", positive=True)
    >>> roundtrip(sympy.sin(x)) == sympy.sin(x)
    True
    """
    return to_sympy(from_sympy(expr))


def fraction_to_expr(value: Fraction) -> _symrs.Expr:
    """Convert a Python fraction to an exact SymRS rational expression.

    Parameters
    ----------
    value : fractions.Fraction
        Fraction whose numerator and denominator to preserve exactly.

    Returns
    -------
    symrs.Expr
        Exact rational value of the fraction.

    Examples
    --------
    >>> from fractions import Fraction
    >>> from symrs.sympy_bridge import fraction_to_expr
    >>> print(fraction_to_expr(Fraction(3, 5)))
    3/5
    """
    return _symrs.rational(value.numerator, value.denominator)