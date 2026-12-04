"""Binary64 evaluation and scientific plots for SymRS expressions.

`lambdify` prefers the compiled SymRS register kernel for expressions it can
evaluate in binary64, falls back to SymPy's `lambdify` when SymPy is
installed, and otherwise evaluates the expression tree directly against
NumPy. The plot helpers defer Matplotlib until they are called and return the
figure and axes they drew on.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Sequence
from functools import cache
from typing import Any

from ._display import latex
from ._symrs import Expr
from ._symrs import symbol as _symbol

__all__ = ["lambdify", "plot", "plot_contour", "plot_parametric"]


def lambdify(
    variables: Expr | str | Sequence[Expr | str],
    expr: Expr | Sequence[Expr],
    *,
    modules: Any = "numpy",
) -> Callable[..., Any]:
    """Compile exact expressions into a binary64 callable.

    Parameters
    ----------
    variables : Expr, str, or sequence
        One symbol or a sequence of symbols, in argument order. Symbols may be
        given as expressions or as names. Declared symbols do not have to
        occur in every expression.
    expr : Expr or sequence
        One expression or a sequence of expressions to evaluate together.
    modules : object, optional
        Backend description forwarded to `sympy.lambdify`; the default
        `"numpy"` selects NumPy arithmetic and enables the compiled kernel.

    Returns
    -------
    callable
        For one expression, `f(*values)` returns a scalar or a broadcast
        `numpy.ndarray`. For a sequence of expressions it returns a list with
        one scalar or array per expression.

    Raises
    ------
    ValueError
        If an expression uses a symbol that was not declared, or if the
        argument or expression sequence is empty.
    TypeError
        If a variable is not a symbol, or if real compiled evaluation receives
        complex input.

    Examples
    --------
    >>> from symrs import E, S, lambdify
    >>> f = lambdify(S("x"), E("x^2 + 1"))
    >>> f(3.0)
    10.0
    >>> f([1.0, 2.0]).tolist()
    [2.0, 5.0]
    """
    symbols = _as_symbols(variables)
    expressions, single = _as_expressions(expr)
    _check_free_symbols(expressions, symbols)
    if (
        _is_numpy_backend(modules)
        and (rust := _rust_function(expressions, symbols, single)) is not None
    ):
        return rust
    if (sympy := _sympy_function(expressions, symbols, modules, single)) is not None:
        return _broadcast_function(sympy, len(symbols), single)
    return _broadcast_function(
        _structural_function(expressions, symbols, modules, single), len(symbols), single
    )


def plot(
    expr_or_exprs: Expr | Sequence[Expr],
    var_range: tuple[Expr | str, float, float],
    *,
    points: int = 400,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    labels: str | Sequence[str] | None = None,
    ax: Any = None,
    show: bool = False,
) -> tuple[Any, Any]:
    """Plot one or more expressions of a single real variable.

    Parameters
    ----------
    expr_or_exprs : Expr or sequence
        Curves to draw over the sampled range.
    var_range : tuple
        `(variable, lower, upper)` with a symbol expression (or its name) and
        finite real bounds.
    points : int, optional
        Number of uniformly spaced samples; must be at least two.
    title : str, optional
        Axes title. A LaTeX rendering of the single expression is used when
        omitted.
    xlabel : str, optional
        Horizontal label; the variable's LaTeX form is used when omitted.
    ylabel : str, optional
        Vertical label.
    labels : str or sequence of str, optional
        Legend labels, one per curve. Several curves receive LaTeX labels when
        omitted, and a legend is drawn whenever labels are supplied.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on; a new figure is created when omitted.
    show : bool, optional
        Display the figure before returning.

    Returns
    -------
    tuple
        The `(figure, axes)` pair that was drawn on.
    """
    expressions, _ = _as_expressions(expr_or_exprs)
    symbol, lower, upper = _range_parts(var_range)
    _check_count(points, "points")
    numpy = _require_numpy("plot")
    x = numpy.linspace(lower, upper, points)
    values = lambdify([symbol], list(expressions))(x)
    curve_labels = _curve_labels(labels, expressions)
    figure, axes = _axes(ax)
    for index, expression in enumerate(expressions):
        label = curve_labels[index] if curve_labels is not None else None
        axes.plot(x, _series(values[index], x, expression, numpy), label=label)
    if title is not None:
        axes.set_title(title)
    else:
        title_source = expressions[0] if len(expressions) == 1 else list(expressions)
        axes.set_title(_math(latex(title_source)))
    axes.set_xlabel(xlabel if xlabel is not None else _math(latex(symbol)))
    if ylabel is not None:
        axes.set_ylabel(ylabel)
    if labels is not None or len(expressions) > 1:
        axes.legend(frameon=False)
    return _finish(figure, axes, show)


def plot_parametric(
    x_expr: Expr,
    y_expr: Expr,
    param_range: tuple[Expr | str, float, float],
    *,
    points: int = 400,
    title: str | None = None,
    ax: Any = None,
    show: bool = False,
) -> tuple[Any, Any]:
    """Plot a parametric curve `(x(t), y(t))` over one real parameter range.

    Parameters
    ----------
    x_expr, y_expr : Expr
        Coordinate expressions in the parameter.
    param_range : tuple
        `(parameter, lower, upper)` with a symbol expression (or its name) and
        finite real bounds.
    points : int, optional
        Number of uniformly spaced samples; must be at least two.
    title : str, optional
        Axes title. A LaTeX pair of the coordinate expressions is used when
        omitted.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on; a new figure is created when omitted.
    show : bool, optional
        Display the figure before returning.

    Returns
    -------
    tuple
        The `(figure, axes)` pair that was drawn on.
    """
    x_expression = _as_expression(x_expr, "x_expr")
    y_expression = _as_expression(y_expr, "y_expr")
    parameter, lower, upper = _range_parts(param_range, "param_range")
    _check_count(points, "points")
    numpy = _require_numpy("plot_parametric")
    samples = numpy.linspace(lower, upper, points)
    x_values, y_values = lambdify([parameter], [x_expression, y_expression])(samples)
    figure, axes = _axes(ax)
    axes.plot(
        _series(x_values, samples, x_expression, numpy),
        _series(y_values, samples, y_expression, numpy),
    )
    if title is None:
        title = _math(rf"\left({latex(x_expression)},\ {latex(y_expression)}\right)")
    axes.set_title(title)
    axes.set_xlabel("$x$")
    axes.set_ylabel("$y$")
    return _finish(figure, axes, show)


def plot_contour(
    expr: Expr,
    x_range: tuple[Expr | str, float, float],
    y_range: tuple[Expr | str, float, float],
    *,
    grid: int = 120,
    levels: int | Sequence[float] = 20,
    filled: bool = True,
    title: str | None = None,
    ax: Any = None,
    show: bool = False,
) -> tuple[Any, Any]:
    """Plot level curves of an expression of two real variables.

    Parameters
    ----------
    expr : Expr
        Scalar expression in the two range variables.
    x_range, y_range : tuple
        `(variable, lower, upper)` pairs with symbol expressions (or names)
        and finite real bounds.
    grid : int, optional
        Number of samples per axis; must be at least two.
    levels : int or sequence of float, optional
        Number of level curves or explicit level values.
    filled : bool, optional
        Fill the regions between levels instead of drawing lines.
    title : str, optional
        Axes title. A LaTeX rendering of the expression is used when omitted.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on; a new figure is created when omitted.
    show : bool, optional
        Display the figure before returning.

    Returns
    -------
    tuple
        The `(figure, axes)` pair that was drawn on.
    """
    expression = _as_expression(expr, "expr")
    x_symbol, x_lower, x_upper = _range_parts(x_range, "x_range")
    y_symbol, y_lower, y_upper = _range_parts(y_range, "y_range")
    if _symbol_name(x_symbol) == _symbol_name(y_symbol):
        raise ValueError("x_range and y_range must use different variables")
    _check_count(grid, "grid")
    numpy = _require_numpy("plot_contour")
    x = numpy.linspace(x_lower, x_upper, grid)
    y = numpy.linspace(y_lower, y_upper, grid)
    xx, yy = numpy.meshgrid(x, y)
    zz = lambdify([x_symbol, y_symbol], expression)(xx, yy)
    zz = _series(zz, xx, expression, numpy)
    figure, axes = _axes(ax)
    draw = axes.contourf if filled else axes.contour
    contour = draw(xx, yy, zz, levels=levels, cmap="viridis")
    colorbar = figure.colorbar(contour, ax=axes)
    colorbar.set_label(_math(latex(expression)))
    axes.set_xlabel(_math(latex(x_symbol)))
    axes.set_ylabel(_math(latex(y_symbol)))
    axes.set_title(_math(latex(expression)) if title is None else title)
    return _finish(figure, axes, show)


def _as_symbols(variables: Any) -> tuple[Expr, ...]:
    if isinstance(variables, (Expr, str)):
        items: tuple[Any, ...] = (variables,)
    else:
        items = tuple(variables)
    if not items:
        return ()
    symbols: list[Expr] = []
    names: set[str] = set()
    for item in items:
        expression = _as_symbol(item)
        name = _symbol_name(expression)
        if name in names:
            raise ValueError(f"duplicate lambdify variable {name!r}")
        names.add(name)
        symbols.append(expression)
    return tuple(symbols)


def _as_symbol(value: Any) -> Expr:
    expression = _symbol(value) if isinstance(value, str) else value
    if not isinstance(expression, Expr) or expression.symbol_name() is None:
        raise TypeError("expected a symbol expression or symbol name")
    return expression


def _symbol_name(expression: Expr) -> str:
    name = expression.symbol_name()
    if name is None:
        raise TypeError("expected a symbol expression")
    return name


def _as_expressions(expr: Any) -> tuple[tuple[Expr, ...], bool]:
    if isinstance(expr, Expr):
        return (expr,), True
    if isinstance(expr, str):
        raise TypeError("expression text is not accepted; pass an Expr from symrs.E")
    expressions = tuple(expr)
    if not expressions:
        raise ValueError("at least one expression is required")
    if not all(isinstance(item, Expr) for item in expressions):
        raise TypeError("expressions must be Expr objects")
    return expressions, False


def _as_expression(expr: Any, name: str) -> Expr:
    if not isinstance(expr, Expr):
        raise TypeError(f"{name} must be an Expr")
    return expr


def _check_free_symbols(expressions: tuple[Expr, ...], symbols: tuple[Expr, ...]) -> None:
    declared = {_symbol_name(symbol) for symbol in symbols}
    for expression in expressions:
        missing = {_symbol_name(symbol) for symbol in expression.free_symbols()} - declared
        if missing:
            raise ValueError(f"expression uses undeclared symbols: {', '.join(sorted(missing))}")


def _rust_function(
    expressions: tuple[Expr, ...], symbols: tuple[Expr, ...], single: bool
) -> Callable[..., Any] | None:
    compiled = []
    for expression in expressions:
        try:
            kernel = expression.without_conditions().compile(list(symbols))
        except (TypeError, ValueError):
            return None
        if kernel.uses_fallback:
            return None
        compiled.append(kernel)

    def evaluate(*values: Any) -> Any:
        if len(values) != len(symbols):
            raise TypeError(f"expected {len(symbols)} arguments, got {len(values)}")
        if not values:
            return _pack([kernel.eval_point([]) for kernel in compiled], single)
        numpy = _numpy()
        if numpy is None:
            point = [_scalar_argument(value) for value in values]
            return _pack([kernel.eval_point(point) for kernel in compiled], single)
        arrays = [numpy.asarray(value) for value in values]
        if any(numpy.iscomplexobj(array) for array in arrays):
            raise TypeError("the compiled SymRS kernel evaluates real inputs only")
        shape = numpy.broadcast_shapes(*(array.shape for array in arrays))
        if shape == ():
            point = [float(array) for array in arrays]
            results: list[Any] = [kernel.eval_point(point) for kernel in compiled]
        else:
            columns = numpy.stack(
                [
                    numpy.broadcast_to(array, shape).astype(numpy.float64, copy=False).ravel()
                    for array in arrays
                ]
            )
            results = [
                numpy.asarray(kernel.eval_batch(columns), dtype=numpy.float64).reshape(shape)
                for kernel in compiled
            ]
        return _pack(results, single)

    return evaluate


def _sympy_function(
    expressions: tuple[Expr, ...],
    symbols: tuple[Expr, ...],
    modules: Any,
    single: bool,
) -> Callable[..., Any] | None:
    sympy, to_sympy = _sympy_bridge()
    if sympy is None:
        return None
    try:
        converted = [to_sympy(expression) for expression in expressions]
        arguments = tuple(to_sympy(symbol) for symbol in symbols)
    except (TypeError, ValueError):
        return None
    target = converted[0] if single else converted
    function = sympy.lambdify(arguments, target, modules=_sympy_modules(modules))
    if single:
        return function

    def evaluate(*values: Any) -> list[Any]:
        return list(function(*values))

    return evaluate


def _sympy_modules(modules: Any) -> Any:
    if not _is_numpy_backend(modules):
        return modules
    numpy = _numpy()
    if numpy is None:
        return modules
    return ["numpy", _numpy_special_overrides(numpy)]


def _broadcast_function(
    function: Callable[..., Any], arity: int, single: bool
) -> Callable[..., Any]:
    def evaluate(*values: Any) -> Any:
        if len(values) != arity:
            raise TypeError(f"expected {arity} arguments, got {len(values)}")
        numpy = _numpy()
        if numpy is None or not any(numpy.ndim(value) for value in values):
            return function(*values)
        arrays = [numpy.asarray(value) for value in values]
        shape = numpy.broadcast_shapes(*(array.shape for array in arrays))
        if shape == ():
            return function(*values)
        broadcast = [numpy.broadcast_to(array, shape) for array in arrays]
        result = function(*broadcast)
        if single:
            return _broadcast_value(result, shape, numpy)
        return [_broadcast_value(item, shape, numpy) for item in result]

    return evaluate


def _broadcast_value(value: Any, shape: tuple[int, ...], numpy: Any) -> Any:
    array = numpy.asarray(value)
    if array.shape == shape:
        return array
    return numpy.array(numpy.broadcast_to(array, shape), copy=True)


def _structural_function(
    expressions: tuple[Expr, ...],
    symbols: tuple[Expr, ...],
    modules: Any,
    single: bool,
) -> Callable[..., Any]:
    namespace = _structural_namespace(modules)
    names = tuple(_symbol_name(symbol) for symbol in symbols)
    evaluators = tuple(_compile_structural(expression, namespace) for expression in expressions)

    def evaluate(*values: Any) -> Any:
        if len(values) != len(names):
            raise TypeError(f"expected {len(names)} arguments, got {len(values)}")
        environment = dict(zip(names, values))
        return _pack([evaluator(environment) for evaluator in evaluators], single)

    return evaluate


def _compile_structural(expression: Expr, namespace: dict[str, Callable[..., Any]]) -> Callable:
    kind = expression.kind()
    if kind == "rational":
        rational = expression.as_rational()
        if rational is None:
            raise NotImplementedError("rational atom without an exact value")
        numerator, denominator = rational
        value = numerator if denominator == 1 else numerator / denominator
        return lambda environment: value
    if kind == "symbol":
        name = expression.symbol_name()
        return lambda environment: environment[name]
    if kind == "add":
        operands = tuple(_compile_structural(child, namespace) for child in expression)

        def add(environment: dict[str, Any]) -> Any:
            result = operands[0](environment)
            for operand in operands[1:]:
                result = result + operand(environment)
            return result

        return add
    if kind == "mul":
        operands = tuple(_compile_structural(child, namespace) for child in expression)

        def multiply(environment: dict[str, Any]) -> Any:
            result = operands[0](environment)
            for operand in operands[1:]:
                result = result * operand(environment)
            return result

        return multiply
    if kind in ("pow", "rational_pow"):
        base, exponent = (child for child in expression)
        base_evaluator = _compile_structural(base, namespace)
        exponent_evaluator = _compile_structural(exponent, namespace)
        return lambda environment: base_evaluator(environment) ** exponent_evaluator(environment)
    if kind == "function":
        name = expression.function_name()
        function = namespace.get(name)
        if function is None:
            raise NotImplementedError(
                f"no compiled or NumPy evaluation is available for function {name!r}; "
                "install sympy to evaluate it"
            )
        arguments = tuple(
            _compile_structural(argument, namespace) for argument in expression.function_args()
        )
        return lambda environment: function(*(argument(environment) for argument in arguments))
    raise NotImplementedError(f"cannot evaluate expression node {kind!r} without sympy")


def _structural_namespace(modules: Any) -> dict[str, Callable[..., Any]]:
    if modules == "math":
        return _math_namespace()
    if not _is_numpy_backend(modules):
        raise ImportError(f"cannot evaluate with modules={modules!r} without sympy")
    numpy = _numpy()
    if numpy is None:
        raise ImportError("numpy is required for expression evaluation without sympy")
    return _numpy_namespace(numpy)


def _vectorize(function: Callable[[float], float], numpy: Any) -> Callable[[Any], Any]:
    vectorized = numpy.vectorize(function, otypes=[numpy.float64])

    def apply(value: Any) -> Any:
        if numpy.ndim(value) == 0:
            return function(float(value))
        return vectorized(value)

    return apply


def _numpy_special_overrides(numpy: Any) -> dict[str, Callable[..., Any]]:
    return {
        "gamma": _vectorize(math.gamma, numpy),
        "lgamma": _vectorize(math.lgamma, numpy),
        "erf": _vectorize(math.erf, numpy),
        "erfc": _vectorize(math.erfc, numpy),
    }


def _numpy_namespace(numpy: Any) -> dict[str, Callable[..., Any]]:
    return {
        "sin": numpy.sin,
        "cos": numpy.cos,
        "tan": numpy.tan,
        "cot": lambda value: 1.0 / numpy.tan(value),
        "sec": lambda value: 1.0 / numpy.cos(value),
        "csc": lambda value: 1.0 / numpy.sin(value),
        "ArcSin": numpy.arcsin,
        "ArcCos": numpy.arccos,
        "ArcTan": numpy.arctan,
        "ArcCot": lambda value: numpy.arctan(1.0 / value),
        "ArcSec": lambda value: numpy.arccos(1.0 / value),
        "ArcCsc": lambda value: numpy.arcsin(1.0 / value),
        "sinh": numpy.sinh,
        "cosh": numpy.cosh,
        "tanh": numpy.tanh,
        "coth": lambda value: 1.0 / numpy.tanh(value),
        "sech": lambda value: 1.0 / numpy.cosh(value),
        "csch": lambda value: 1.0 / numpy.sinh(value),
        "ArcSinh": numpy.arcsinh,
        "ArcCosh": numpy.arccosh,
        "ArcTanh": numpy.arctanh,
        "ArcCoth": lambda value: numpy.arctanh(1.0 / value),
        "ArcSech": lambda value: numpy.arccosh(1.0 / value),
        "ArcCsch": lambda value: numpy.arcsinh(1.0 / value),
        "exp": numpy.exp,
        "log": numpy.log,
        "sqrt": numpy.sqrt,
        "abs": numpy.abs,
        "Abs": numpy.abs,
        "re": numpy.real,
        "im": numpy.imag,
        "conjugate": numpy.conjugate,
        "sign": numpy.sign,
        "log_abs": lambda value: numpy.log(numpy.abs(value)),
        "gamma": _vectorize(math.gamma, numpy),
        "LogGamma": _vectorize(math.lgamma, numpy),
        "lgamma": _vectorize(math.lgamma, numpy),
        "erf": _vectorize(math.erf, numpy),
        "Erf": _vectorize(math.erf, numpy),
        "erfc": _vectorize(math.erfc, numpy),
        "Erfc": _vectorize(math.erfc, numpy),
        "real_power": lambda base, exponent: base**exponent,
        "principal_power": lambda base, exponent: base**exponent,
        "Pi": lambda: numpy.pi,
        "E": lambda: numpy.e,
        "I": lambda: 1j,
    }


def _math_namespace() -> dict[str, Callable[..., Any]]:
    return {
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "cot": lambda value: 1.0 / math.tan(value),
        "sec": lambda value: 1.0 / math.cos(value),
        "csc": lambda value: 1.0 / math.sin(value),
        "ArcSin": math.asin,
        "ArcCos": math.acos,
        "ArcTan": math.atan,
        "ArcCot": lambda value: math.atan(1.0 / value),
        "ArcSec": lambda value: math.acos(1.0 / value),
        "ArcCsc": lambda value: math.asin(1.0 / value),
        "sinh": math.sinh,
        "cosh": math.cosh,
        "tanh": math.tanh,
        "coth": lambda value: 1.0 / math.tanh(value),
        "sech": lambda value: 1.0 / math.cosh(value),
        "csch": lambda value: 1.0 / math.sinh(value),
        "ArcSinh": math.asinh,
        "ArcCosh": math.acosh,
        "ArcTanh": math.atanh,
        "ArcCoth": lambda value: math.atanh(1.0 / value),
        "ArcSech": lambda value: math.acosh(1.0 / value),
        "ArcCsch": lambda value: math.asinh(1.0 / value),
        "exp": math.exp,
        "log": math.log,
        "sqrt": math.sqrt,
        "abs": abs,
        "Abs": abs,
        "sign": lambda value: (value > 0) - (value < 0),
        "log_abs": lambda value: math.log(abs(value)),
        "gamma": math.gamma,
        "LogGamma": math.lgamma,
        "lgamma": math.lgamma,
        "erf": math.erf,
        "Erf": math.erf,
        "erfc": math.erfc,
        "Erfc": math.erfc,
        "real_power": pow,
        "principal_power": pow,
        "Pi": lambda: math.pi,
        "E": lambda: math.e,
        "I": lambda: 1j,
    }


def _pack(results: list[Any], single: bool) -> Any:
    return results[0] if single else results


def _scalar_argument(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("numpy is required to evaluate array or non-real arguments")
    return float(value)


def _is_numpy_backend(modules: Any) -> bool:
    if isinstance(modules, str):
        return modules == "numpy"
    if isinstance(modules, (list, tuple)):
        return len(modules) == 1 and modules[0] == "numpy"
    return False


@cache
def _numpy() -> Any:
    try:
        numpy = importlib.import_module("numpy")
    except ImportError:
        return None
    return numpy


def _sympy_bridge() -> tuple[Any, Any]:
    try:
        sympy = importlib.import_module("sympy")
    except ImportError:
        return None, None
    from .sympy_bridge import to_sympy

    return sympy, to_sympy


def _range_parts(var_range: Any, name: str = "var_range") -> tuple[Expr, float, float]:
    try:
        variable, lower, upper = var_range
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a (variable, lower, upper) triple") from None
    symbol = _as_symbol(variable)
    lower = float(lower)
    upper = float(upper)
    if not math.isfinite(lower) or not math.isfinite(upper):
        raise ValueError(f"{name} bounds must be finite")
    if not lower < upper:
        raise ValueError(f"{name} lower bound must be below the upper bound")
    return symbol, lower, upper


def _check_count(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 2:
        raise ValueError(f"{name} must be at least 2")


def _curve_labels(
    labels: str | Sequence[str] | None, expressions: tuple[Expr, ...]
) -> list[str] | None:
    if labels is None:
        if len(expressions) == 1:
            return None
        return [_math(latex(expression)) for expression in expressions]
    if isinstance(labels, str):
        if len(expressions) != 1:
            raise ValueError("pass one label per plotted expression")
        return [labels]
    items = tuple(labels)
    if len(items) != len(expressions):
        raise ValueError("pass one label per plotted expression")
    if not all(isinstance(item, str) for item in items):
        raise TypeError("labels must be strings")
    return list(items)


def _math(text: str) -> str:
    body = text.strip()
    if len(body) >= 2 and body.startswith("$") and body.endswith("$"):
        return body
    return "$" + body + "$"


def _series(values: Any, samples: Any, expression: Expr, numpy: Any) -> Any:
    array = numpy.asarray(values)
    if numpy.iscomplexobj(array):
        if not numpy.all(numpy.isclose(array.imag, 0.0, rtol=0.0, atol=1e-12)):
            raise ValueError(
                f"plot requires a real-valued expression, but {expression} is complex on this range"
            )
        array = array.real
    if array.ndim == 0:
        array = numpy.full_like(samples, float(array), dtype=numpy.float64)
    return array


def _axes(ax: Any) -> tuple[Any, Any]:
    pyplot = _matplotlib()
    if ax is None:
        figure, axes = pyplot.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    else:
        axes = ax
        figure = axes.figure
    axes.set_axisbelow(True)
    axes.grid(True, which="major", color="0.85", linewidth=0.6)
    axes.grid(True, which="minor", color="0.93", linewidth=0.4)
    axes.minorticks_on()
    axes.spines["top"].set_visible(False)
    axes.spines["right"].set_visible(False)
    axes.tick_params(which="both", direction="in")
    return figure, axes


def _finish(figure: Any, axes: Any, show: bool) -> tuple[Any, Any]:
    if show:
        _matplotlib().show()
    return figure, axes


@cache
def _matplotlib() -> Any:
    try:
        pyplot = importlib.import_module("matplotlib.pyplot")
    except ImportError as error:
        raise ImportError(
            "plotting requires matplotlib; install matplotlib to use the symrs plot helpers"
        ) from error
    return pyplot


def _require_numpy(helper: str) -> Any:
    numpy = _numpy()
    if numpy is None:
        raise ImportError(f"symrs.{helper} requires numpy; install numpy to use it")
    return numpy
