"""Simplify expressions, compose rewrite pipelines, and transform batches.

Use `simplify` for general simplification, or a targeted transformation
such as `trigsimp` or `radsimp` to apply specific identities. Build an
immutable, reusable pipeline with `Transformer` (also available as `T`).
Use the batch functions when the same operation applies to a sequence;
results are returned in input order.

Examples
--------
>>> from symrs import E
>>> from symrs.simplification import T, batch_diff, cse
>>> x = E("x")
>>> pipeline = T().replace(x, x + 1).then(T().expand())
>>> pipeline(x**2) == x**2 + 2*x + 1
True
>>> batch_diff([x**2, x**3], x) == [2*x, 3*x**2]
True

Extract a shared subexpression and reuse it in the reduced expressions:

>>> [(temporary, value)], reduced = cse([(x + 1)**2, (x + 1)**3])
>>> value == x + 1 and reduced == [temporary**2, temporary**3]
True
"""

from __future__ import annotations

from ._symrs import (
    PatternRestriction,
    Replacement,
    Transformer,
    _req_matches,
    batch_diff,
    batch_expand,
    batch_factor,
    batch_simplify,
    combsimp,
    cse,
    expand_log,
    gammasimp,
    logcombine,
    nsimplify,
    powdenest,
    radsimp,
    sqrtdenest,
    trigsimp,
)
from .core import Assumptions, E, Expr, ExprLike, _active_assumptions

__all__ = [
    "PatternRestriction",
    "Replacement",
    "T",
    "Transformer",
    "batch_diff",
    "batch_expand",
    "batch_factor",
    "batch_simplify",
    "combsimp",
    "cse",
    "expand_log",
    "gammasimp",
    "logcombine",
    "nsimplify",
    "powdenest",
    "radsimp",
    "simplify",
    "sqrtdenest",
    "trigsimp",
]


T = Transformer

# The Python composition root attaches the free native callback adapter so
# the restriction class owns no reference back to the Expr binding type.
PatternRestriction.req_matches = staticmethod(_req_matches)  # ty: ignore[invalid-assignment]


def simplify(expr: ExprLike, assumptions: Assumptions | None = None, *, full: bool = False) -> Expr:
    """Simplify an expression under optional assumptions.

    Parameters
    ----------
    expr : ExprLike
        Expression to simplify, converted with `symrs.E`.
    assumptions : Assumptions or None, optional
        Additional facts available to justify rewrites.
    full : bool, default False
        Try a broader, cost-guided search over equivalent expressions.

    Returns
    -------
    Expr
        The simplified expression, which may be unchanged.

    Examples
    --------
    >>> from symrs import Assumptions, E, cos, sin
    >>> from symrs.simplification import simplify
    >>> x = E("x")
    >>> facts = Assumptions()
    >>> _ = facts.positive(x)
    >>> simplify("sqrt(x^2)", assumptions=facts) == x
    True
    >>> simplify(sin(x)**2 + cos(x)**2, full=True) == E(1)
    True
    """
    expression = E(expr)
    if assumptions is None:
        assumptions = _active_assumptions.get()
    return expression.simplify(assumptions, full=full)
