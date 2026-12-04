"""Construct symbolic relations and first-order real formulas.

Comparisons model constraints rather than Python truth values. Compose
them with ``&``, ``|``, or ``~`` and choose a solver only when needed.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NoReturn, Union

from ._symrs import Expr, _real_geometry, _verify, symbol

if TYPE_CHECKING:
    from .core import ExprLike
    from .real_geometry import RealDecision, RealFormula
    from .verify import SmtFormula, SmtResult
else:
    RealFormula = _real_geometry.RealFormula
    SmtFormula = _verify.SmtFormula

__all__ = ["Eq", "Formula", "Ge", "Gt", "Le", "Lt", "Ne", "Relational", "exists", "forall"]

_FormulaOperand = Union["Formula", RealFormula, SmtFormula]
_RealOperand = Union["Formula", RealFormula]
_RelationOp = Literal["==", "!=", "<", "<=", ">", ">="]


class Formula(ABC):
    """An immutable symbolic formula built from comparisons and connectives.

    Use ``&``, ``|``, and ``~`` for conjunction, disjunction, and negation.
    A formula has no Python truth value. Use `decide` for a closed real
    sentence or `solve` for a quantifier-free polynomial constraint.

    Examples
    --------
    >>> from symrs import Eq, exists, symbols
    >>> x = symbols("x")
    >>> p = Eq(x**2, 2) & (x > 0)
    >>> exists(x, p).decide().is_true
    True
    """

    __slots__ = ()

    def __bool__(self) -> NoReturn:
        """Reject implicit conversion of a symbolic formula to bool."""
        raise TypeError("a symbolic formula has no truth value; use &, |, ~, or decide()")

    def __and__(self, other: _FormulaOperand) -> Formula:
        """Construct the conjunction of this formula and `other`."""
        if isinstance(other, (Formula, RealFormula, SmtFormula)):
            return _Binary("and", self, other)
        return NotImplemented

    def __rand__(self, other: _FormulaOperand) -> Formula:
        """Construct the conjunction of `other` and this formula."""
        if isinstance(other, (Formula, RealFormula, SmtFormula)):
            return _Binary("and", other, self)
        return NotImplemented

    def __or__(self, other: _FormulaOperand) -> Formula:
        """Construct the disjunction of this formula and `other`."""
        if isinstance(other, (Formula, RealFormula, SmtFormula)):
            return _Binary("or", self, other)
        return NotImplemented

    def __ror__(self, other: _FormulaOperand) -> Formula:
        """Construct the disjunction of `other` and this formula."""
        if isinstance(other, (Formula, RealFormula, SmtFormula)):
            return _Binary("or", other, self)
        return NotImplemented

    def __invert__(self) -> Formula:
        """Construct the negation of this formula."""
        return _Negated(self)

    def implies(self, other: _FormulaOperand) -> Formula:
        """Return the implication from this formula to `other`."""
        return _Binary("or", ~self, _require_operand(other))

    def iff(self, other: _FormulaOperand) -> Formula:
        """Return a formula asserting logical equivalence to `other`."""
        other = _require_operand(other)
        both = _Binary("and", self, other)
        either = _Binary("or", self, other)
        return both | ~either

    @abstractmethod
    def to_real_formula(self) -> RealFormula:
        """Convert to a formula over the real numbers with polynomial atoms."""

    @abstractmethod
    def to_smt_formula(self) -> SmtFormula:
        """Convert to an SMT formula, raising `ValueError` for quantifiers."""

    def decide(
        self,
        *,
        max_cells: int | None = None,
        max_steps: int | None = None,
        max_sylvester_dimension: int | None = None,
    ) -> RealDecision:
        """Decide a closed formula over the real numbers.

        Bind every variable with `exists` or `forall` before deciding.

        Returns
        -------
        RealDecision
            The decision, accessible through ``is_true`` and ``is_false``.

        Examples
        --------
        >>> from symrs import Ge, forall, symbols
        >>> x = symbols("x")
        >>> forall(x, Ge(x**2)).decide().is_true
        True
        """
        return _real_geometry.decide_real_sentence(
            self.to_real_formula(),
            max_cells=max_cells,
            max_steps=max_steps,
            max_sylvester_dimension=max_sylvester_dimension,
        )

    def eliminate_quantifiers(
        self,
        *,
        max_cells: int | None = None,
        max_steps: int | None = None,
        max_sylvester_dimension: int | None = None,
    ) -> RealFormula:
        """Eliminate all quantifiers over the reals.

        Returns
        -------
        RealFormula
            An equivalent formula containing only the original free variables.

        Examples
        --------
        >>> from symrs import Eq, exists
        >>> q = exists("y", Eq("x + y", 0))
        >>> type(q.eliminate_quantifiers()).__name__
        'RealFormula'
        """
        return _real_geometry.eliminate_quantifiers(
            self.to_real_formula(),
            max_cells=max_cells,
            max_steps=max_steps,
            max_sylvester_dimension=max_sylvester_dimension,
        )

    def solve(self, *, max_theory_checks: int = 256) -> SmtResult:
        """Check satisfiability of a quantifier-free polynomial formula.

        Parameters
        ----------
        max_theory_checks : int, optional
            Maximum number of theory checks to perform before giving up.

        Returns
        -------
        SmtResult
            The satisfiability status and, when available, a model.

        Examples
        --------
        >>> from symrs import symbols
        >>> x = symbols("x")
        >>> ((x > 1) & (x < 2)).solve().is_sat
        True
        """
        return _verify.smt_solve(self.to_smt_formula(), max_theory_checks=max_theory_checks)


@dataclass(frozen=True, init=False)
class Relational(Formula):
    """A symbolic comparison between two exact expressions.

    An instance records the comparison without evaluating it. The comparison
    operator is independent of the structural equality of expression objects.

    Parameters
    ----------
    lhs, rhs : ExprLike
        Left and right operands, stored as exact expressions.
    op : {"==", "!=", "<", "<=", ">", ">="}
        Comparison operator.

    Examples
    --------
    >>> from symrs import Relational
    >>> p = Relational("x + 1", 2, "<=")
    >>> p.op, str(p.rhs)
    ('<=', '2')
    """

    __slots__ = ("lhs", "op", "rhs")

    lhs: Expr
    rhs: Expr
    op: _RelationOp

    def __init__(self, lhs: ExprLike, rhs: ExprLike, op: _RelationOp) -> None:
        """Construct a comparison of the two operands using `op`."""
        from .core import E

        if not isinstance(op, str) or op not in ("==", "!=", "<", "<=", ">", ">="):
            raise ValueError("op must be ==, !=, <, <=, >, or >=")
        object.__setattr__(self, "lhs", E(lhs))
        object.__setattr__(self, "rhs", E(rhs))
        object.__setattr__(self, "op", op)

    def to_real_formula(self) -> RealFormula:
        """Convert the comparison to a polynomial relation against zero."""
        return RealFormula.atom(self.lhs - self.rhs, self.op)

    def to_smt_formula(self) -> SmtFormula:
        """Convert the comparison to an SMT atom."""
        return SmtFormula.compare(self.lhs, self.op, self.rhs)

    def to_latex(self) -> str:
        """Render the symbolic relation as a LaTeX formula."""
        op_map = {"==": "=", "!=": r"\neq", "<": "<", "<=": r"\le", ">": ">", ">=": r"\ge"}
        return f"{self.lhs.to_latex()} {op_map[self.op]} {self.rhs.to_latex()}"

    def _repr_latex_(self) -> str:
        """Return inline LaTeX math for Jupyter rich display."""
        return f"${self.to_latex()}$"

    def __str__(self) -> str:
        """Return a concise human-readable representation of the relation."""
        return f"{self.lhs} {self.op} {self.rhs}"


class Eq(Relational):
    """A symbolic equation between two exact expressions.

    Use this constructor to state an equality. ``lhs == rhs`` on two
    expressions instead checks structural equality and returns a Python bool.

    Parameters
    ----------
    lhs : ExprLike
        Left side of the equation.
    rhs : ExprLike, default: 0
        Right side of the equation.

    Examples
    --------
    >>> from symrs import Eq, symbols
    >>> x = symbols("x")
    >>> str(Eq(x, 2).as_expr())
    '-2 + x'
    """

    __slots__ = ()

    def __init__(self, lhs: ExprLike, rhs: ExprLike = 0) -> None:
        """Construct an equation, using zero if no right side is supplied."""
        super().__init__(lhs, rhs, "==")

    def as_expr(self) -> Expr:
        """Return the zero form ``lhs - rhs`` of the equation."""
        return self.lhs - self.rhs


def Ne(lhs: ExprLike, rhs: ExprLike = 0) -> Relational:
    """Construct a symbolic inequality ``lhs != rhs``."""
    return Relational(lhs, rhs, "!=")


def Lt(lhs: ExprLike, rhs: ExprLike = 0) -> Relational:
    """Construct a strict comparison ``lhs < rhs``."""
    return Relational(lhs, rhs, "<")


def Le(lhs: ExprLike, rhs: ExprLike = 0) -> Relational:
    """Construct a comparison ``lhs <= rhs``."""
    return Relational(lhs, rhs, "<=")


def Gt(lhs: ExprLike, rhs: ExprLike = 0) -> Relational:
    """Construct a strict comparison ``lhs > rhs``."""
    return Relational(lhs, rhs, ">")


def Ge(lhs: ExprLike, rhs: ExprLike = 0) -> Relational:
    """Construct a comparison ``lhs >= rhs``."""
    return Relational(lhs, rhs, ">=")


def exists(var: Expr | str, body: _RealOperand) -> Formula:
    """Bind a variable existentially over the real numbers.

    Parameters
    ----------
    var : Expr or str
        Symbol or symbol name to bind.
    body : Formula or RealFormula
        Real formula in the scope of the quantifier.

    Returns
    -------
    Formula
        A formula asserting that the body holds for at least one real value.

    Examples
    --------
    >>> from symrs import Eq, exists
    >>> exists("x", Eq("x^2", 2)).decide().is_true
    True
    """
    return _quantify("exists", var, body)


def forall(var: Expr | str, body: _RealOperand) -> Formula:
    """Bind a variable universally over the real numbers.

    Parameters
    ----------
    var : Expr or str
        Symbol or symbol name to bind.
    body : Formula or RealFormula
        Real formula in the scope of the quantifier.

    Returns
    -------
    Formula
        A formula asserting that the body holds for every real value.

    Examples
    --------
    >>> from symrs import Ge, forall
    >>> forall("x", Ge("x^2")).decide().is_true
    True
    """
    return _quantify("forall", var, body)


def _require_operand(other: object) -> _FormulaOperand:
    if isinstance(other, (Formula, RealFormula, SmtFormula)):
        return other
    raise TypeError("expected a Formula, RealFormula, or SmtFormula")


def _quantify(kind: Literal["exists", "forall"], var: Expr | str, body: object) -> Formula:
    if isinstance(var, str):
        var = symbol(var)
    elif not isinstance(var, Expr) or var.symbol_name() is None:
        raise TypeError("quantifier variable must be a symbol or a symbol name")
    if isinstance(body, SmtFormula):
        raise ValueError("a native SmtFormula cannot be quantified over the reals")
    if not isinstance(body, (Formula, RealFormula)):
        raise TypeError("quantifier body must be a Formula or RealFormula")
    return _Quantified(kind, var, body)


@dataclass(frozen=True)
class _Binary(Formula):
    __slots__ = ("kind", "left", "right")

    kind: Literal["and", "or"]
    left: _FormulaOperand
    right: _FormulaOperand

    def to_real_formula(self) -> RealFormula:
        """Convert the connective and both operands to a real formula."""
        left, right = _as_real(self.left), _as_real(self.right)
        if self.kind == "and":
            return RealFormula.and_(left, right)
        return RealFormula.or_(left, right)

    def to_smt_formula(self) -> SmtFormula:
        """Convert the connective and both operands to an SMT formula."""
        left, right = _as_smt(self.left), _as_smt(self.right)
        if self.kind == "and":
            return left & right
        return left | right


@dataclass(frozen=True)
class _Negated(Formula):
    __slots__ = ("body",)

    body: Formula

    def to_real_formula(self) -> RealFormula:
        """Convert the operand to a real formula and negate it."""
        return self.body.to_real_formula().not_()

    def to_smt_formula(self) -> SmtFormula:
        """Convert the operand to an SMT formula and negate it."""
        return ~self.body.to_smt_formula()


@dataclass(frozen=True)
class _Quantified(Formula):
    __slots__ = ("body", "kind", "var")

    kind: Literal["exists", "forall"]
    var: Expr
    body: _RealOperand

    def to_real_formula(self) -> RealFormula:
        """Convert the quantifier and its body to a real formula."""
        body = _as_real(self.body)
        if self.kind == "exists":
            return RealFormula.exists(self.var, body)
        return RealFormula.forall(self.var, body)

    def to_smt_formula(self) -> NoReturn:
        """Reject quantified formulas on the SMT path."""
        raise ValueError("SMT solving does not support quantified formulas")


def _as_real(formula: _FormulaOperand) -> RealFormula:
    if isinstance(formula, Formula):
        return formula.to_real_formula()
    if isinstance(formula, RealFormula):
        return formula
    raise ValueError("a native SmtFormula cannot be converted to a RealFormula")


def _as_smt(formula: _FormulaOperand) -> SmtFormula:
    if isinstance(formula, Formula):
        return formula.to_smt_formula()
    if isinstance(formula, SmtFormula):
        return formula
    return SmtFormula.from_real_formula(formula)
