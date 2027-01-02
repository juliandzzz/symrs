"""Construct symbolic relations and first-order real formulas.

Symbolic comparisons model constraints rather than Python truth values.
Compose them with ``&``, ``|``, or ``~`` and choose a solver only when
needed. Closed atomic comparisons also support exact truth-value testing.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from operator import eq, ge, gt, le, lt, ne
from typing import TYPE_CHECKING, Literal, NoReturn, Union

from ._symrs import Expr, _real_geometry, _verify, symbol

if TYPE_CHECKING:
    from .core import ExprLike
    from .real_geometry import RealDecision, RealFormula, RealGeometryLimits
    from .verify import SmtFormula, SmtResult
else:
    RealFormula = _real_geometry.RealFormula
    SmtFormula = _verify.SmtFormula

__all__ = [
    "And",
    "Eq",
    "Formula",
    "Ge",
    "Gt",
    "Le",
    "Lt",
    "Ne",
    "Not",
    "Or",
    "Relational",
    "between",
    "exists",
    "forall",
    "iff",
    "implies",
]

_FormulaOperand = Union["Formula", RealFormula, SmtFormula, bool]
_RealOperand = Union["Formula", RealFormula, bool]
_RelationOp = Literal["==", "!=", "<", "<=", ">", ">="]
_Variables = Union[Expr, str, Iterable[Union[Expr, str]]]
_SIGN_COMPARE = {"==": eq, "!=": ne, "<": lt, "<=": le, ">": gt, ">=": ge}
_REAL_COMPARE = {
    "==": RealFormula.eq,
    "!=": RealFormula.ne,
    "<": RealFormula.lt,
    "<=": RealFormula.le,
    ">": RealFormula.gt,
    ">=": RealFormula.ge,
}


class Formula(ABC):
    """An immutable symbolic formula built from comparisons and connectives.

    Use ``&``, ``|``, and ``~`` for conjunction, disjunction, and negation.
    Only closed atomic comparisons have an implicit Python truth value.
    Use `decide` for a closed real sentence or `solve` for a quantifier-free
    polynomial constraint.

    Examples
    --------
    >>> from symrs import Eq, exists, S
    >>> x = S("x")
    >>> p = Eq(x**2, 2) & (x > 0)
    >>> exists(x, p).decide().is_true
    True
    """

    __slots__ = ()

    def __bool__(self) -> bool:
        """Reject implicit conversion of a symbolic formula to bool."""
        raise TypeError("a symbolic formula has no truth value; use &, |, ~, or decide()")

    def __and__(self, other: _FormulaOperand) -> Formula:
        """Construct the conjunction of this formula and `other`."""
        if isinstance(other, (Formula, RealFormula, SmtFormula, bool)):
            return _Binary("and", self, _require_operand(other))
        return NotImplemented

    def __rand__(self, other: _FormulaOperand) -> Formula:
        """Construct the conjunction of `other` and this formula."""
        if isinstance(other, (Formula, RealFormula, SmtFormula, bool)):
            return _Binary("and", _require_operand(other), self)
        return NotImplemented

    def __or__(self, other: _FormulaOperand) -> Formula:
        """Construct the disjunction of this formula and `other`."""
        if isinstance(other, (Formula, RealFormula, SmtFormula, bool)):
            return _Binary("or", self, _require_operand(other))
        return NotImplemented

    def __ror__(self, other: _FormulaOperand) -> Formula:
        """Construct the disjunction of `other` and this formula."""
        if isinstance(other, (Formula, RealFormula, SmtFormula, bool)):
            return _Binary("or", _require_operand(other), self)
        return NotImplemented

    def __invert__(self) -> Formula:
        """Construct the negation of this formula."""
        return _Negated(self)

    def implies(self, other: _FormulaOperand) -> Formula:
        """Return the implication from this formula to `other`."""
        return implies(self, other)

    def iff(self, other: _FormulaOperand) -> Formula:
        """Return a formula asserting logical equivalence to `other`."""
        return iff(self, other)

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
        limits: RealGeometryLimits | None = None,
    ) -> RealDecision:
        """Decide a closed formula over the real numbers.

        Bind every variable with `exists` or `forall` before deciding.

        Returns
        -------
        RealDecision
            The decision, accessible through ``is_true`` and ``is_false``.

        Examples
        --------
        >>> from symrs import Ge, forall, S
        >>> x = S("x")
        >>> forall(x, Ge(x**2)).decide().is_true
        True
        """
        return _real_geometry.decide_real_sentence(
            self.to_real_formula(),
            max_cells=max_cells,
            max_steps=max_steps,
            max_sylvester_dimension=max_sylvester_dimension,
            limits=limits,
        )

    def eliminate_quantifiers(
        self,
        *,
        max_cells: int | None = None,
        max_steps: int | None = None,
        max_sylvester_dimension: int | None = None,
        limits: RealGeometryLimits | None = None,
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
            limits=limits,
        )

    def solve(self, *, max_theory_checks: int = 65_536) -> SmtResult:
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
        >>> from symrs import S
        >>> x = S("x")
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

    def __bool__(self) -> bool:
        """Decide a closed comparison exactly; reject symbolic truth testing."""
        if self.lhs.free_symbols() or self.rhs.free_symbols():
            return super().__bool__()
        try:
            difference = (self.lhs - self.rhs).simplify()
            rational = difference.without_conditions().as_rational()
            if rational is not None and not difference.conditions:
                return _SIGN_COMPARE[self.op](rational.numerator, 0)
            decision = self.decide()
        except ValueError as error:
            raise TypeError("cannot determine the truth value of this closed comparison") from error
        if decision.is_true or decision.is_false:
            return decision.is_true
        raise TypeError("cannot determine the truth value of this closed comparison")

    def to_real_formula(self) -> RealFormula:
        """Lower this comparison to an exact semialgebraic formula."""
        return _REAL_COMPARE[self.op](self.lhs, self.rhs)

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
    >>> from symrs import Eq, S
    >>> x = S("x")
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


def And(*formulas: _FormulaOperand) -> Formula:
    """Construct the conjunction of zero or more symbolic formulas."""
    return _junction("and", formulas)


def Or(*formulas: _FormulaOperand) -> Formula:
    """Construct the disjunction of zero or more symbolic formulas."""
    return _junction("or", formulas)


def _junction(kind: Literal["and", "or"], formulas: tuple[_FormulaOperand, ...]) -> Formula:
    if not formulas:
        return _BoolConst(kind == "and")

    def balanced(start: int, stop: int) -> Formula:
        if stop - start == 1:
            return _as_formula(formulas[start])
        middle = (start + stop) // 2
        return _Binary(kind, balanced(start, middle), balanced(middle, stop))

    return balanced(0, len(formulas))


def Not(formula: _FormulaOperand) -> Formula:
    """Construct the logical negation of `formula`."""
    return _Negated(_require_operand(formula))


def implies(antecedent: _FormulaOperand, consequent: _FormulaOperand) -> Formula:
    """Construct an implication from `antecedent` to `consequent`."""
    return _Binary("or", _Negated(_require_operand(antecedent)), _require_operand(consequent))


def iff(left: _FormulaOperand, right: _FormulaOperand) -> Formula:
    """Construct the biconditional ``left <=> right``."""
    return _Iff(_require_operand(left), _require_operand(right))


def between(
    expr: ExprLike,
    lo: ExprLike,
    hi: ExprLike,
    *,
    closed: bool = True,
    closed_left: bool | None = None,
    closed_right: bool | None = None,
) -> Formula:
    """Construct the interval membership formula ``lo <= expr <= hi`` (or strict bounds)."""
    left_closed = closed if closed_left is None else closed_left
    right_closed = closed if closed_right is None else closed_right
    lower = Ge(expr, lo) if left_closed else Gt(expr, lo)
    upper = Le(expr, hi) if right_closed else Lt(expr, hi)
    return _Binary("and", lower, upper)


def exists(var: _Variables, body: _RealOperand) -> Formula:
    """Bind one or more variables existentially over the reals.

    Parameters
    ----------
    var : Expr, str, or iterable of Expr or str
        Symbols or names to bind, in outermost-first order. Sign assumptions
        restrict each variable's domain.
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


def forall(var: _Variables, body: _RealOperand) -> Formula:
    """Bind one or more variables universally over the reals.

    Parameters
    ----------
    var : Expr, str, or iterable of Expr or str
        Symbols or names to bind, in outermost-first order. Sign assumptions
        restrict each variable's domain.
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


def _require_operand(other: object) -> Formula | RealFormula | SmtFormula:
    if isinstance(other, bool):
        return _BoolConst(other)
    if isinstance(other, (Formula, RealFormula, SmtFormula)):
        return other
    raise TypeError("expected a Formula, RealFormula, SmtFormula, or bool")


def _as_formula(other: object) -> Formula:
    operand = _require_operand(other)
    if isinstance(operand, Formula):
        return operand
    return _Wrapped(operand)


def _quantify(kind: Literal["exists", "forall"], var: _Variables, body: object) -> Formula:
    if isinstance(body, SmtFormula):
        raise ValueError("a native SmtFormula cannot be quantified over the reals")
    if isinstance(body, bool):
        body = _BoolConst(body)
    if not isinstance(body, (Formula, RealFormula)):
        raise TypeError("quantifier body must be a Formula, RealFormula, or bool")
    variables = (var,) if isinstance(var, (Expr, str)) else tuple(var)
    if not variables:
        raise ValueError("quantifier requires at least one variable")
    quantified = _Quantified(kind, _quantifier_symbol(variables[-1]), body)
    for variable in reversed(variables[:-1]):
        quantified = _Quantified(kind, _quantifier_symbol(variable), quantified)
    return quantified


def _quantifier_symbol(variable: Expr | str) -> Expr:
    if isinstance(variable, str):
        return symbol(variable)
    if isinstance(variable, Expr) and variable.name is not None:
        return variable
    raise TypeError("quantifier variable must be a symbol or a symbol name")


@dataclass(frozen=True)
class _Binary(Formula):
    __slots__ = ("kind", "left", "right")

    kind: Literal["and", "or"]
    left: _FormulaOperand
    right: _FormulaOperand

    def _operands(self) -> Iterable[_FormulaOperand]:
        # Explicit & and | chains can still be left-deep. Keep source order.
        pending: list[_FormulaOperand] = [self]
        while pending:
            item = pending.pop()
            if isinstance(item, _Binary) and item.kind == self.kind:
                pending.extend((item.right, item.left))
            else:
                yield item

    def to_real_formula(self) -> RealFormula:
        """Convert a complete conjunction or disjunction in one native call."""
        combine = RealFormula.and_ if self.kind == "and" else RealFormula.or_
        return combine(*(_as_real(item) for item in self._operands()))

    def to_smt_formula(self) -> SmtFormula:
        """Convert a complete conjunction or disjunction in one native call."""
        combine = SmtFormula.all if self.kind == "and" else SmtFormula.any
        return combine([_as_smt(item) for item in self._operands()])


@dataclass(frozen=True)
class _Negated(Formula):
    __slots__ = ("body",)

    body: _FormulaOperand

    def to_real_formula(self) -> RealFormula:
        """Convert the operand to a real formula and negate it."""
        return _as_real(self.body).not_()

    def to_smt_formula(self) -> SmtFormula:
        """Convert the operand to an SMT formula and negate it."""
        return ~_as_smt(self.body)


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


@dataclass(frozen=True)
class _BoolConst(Formula):
    __slots__ = ("value",)

    value: bool

    def __bool__(self) -> bool:
        return self.value

    def to_real_formula(self) -> RealFormula:
        """Convert a Boolean constant to a real formula."""
        return RealFormula.and_() if self.value else RealFormula.or_()

    def to_smt_formula(self) -> SmtFormula:
        """Convert a Boolean constant to an SMT formula."""
        return SmtFormula.all([]) if self.value else SmtFormula.any([])


@dataclass(frozen=True)
class _Wrapped(Formula):
    __slots__ = ("inner",)

    inner: RealFormula | SmtFormula

    def to_real_formula(self) -> RealFormula:
        """Convert the wrapped formula to a real formula."""
        return _as_real(self.inner)

    def to_smt_formula(self) -> SmtFormula:
        """Convert the wrapped formula to an SMT formula."""
        return _as_smt(self.inner)


@dataclass(frozen=True)
class _Iff(Formula):
    __slots__ = ("left", "right")

    left: Formula | RealFormula | SmtFormula
    right: Formula | RealFormula | SmtFormula

    def to_real_formula(self) -> RealFormula:
        """Convert the biconditional to a real formula."""
        return _as_real(self.left).iff(_as_real(self.right))

    def to_smt_formula(self) -> SmtFormula:
        """Convert the biconditional to an SMT formula."""
        return _as_smt(self.left).iff(_as_smt(self.right))


def _as_real(formula: _FormulaOperand) -> RealFormula:
    if isinstance(formula, bool):
        return RealFormula.and_() if formula else RealFormula.or_()
    if isinstance(formula, Formula):
        return formula.to_real_formula()
    if isinstance(formula, RealFormula):
        return formula
    raise ValueError("a native SmtFormula cannot be converted to a RealFormula")


def _as_smt(formula: _FormulaOperand) -> SmtFormula:
    if isinstance(formula, bool):
        return SmtFormula.all([]) if formula else SmtFormula.any([])
    if isinstance(formula, Formula):
        return formula.to_smt_formula()
    if isinstance(formula, SmtFormula):
        return formula
    return SmtFormula.from_real_formula(formula)
