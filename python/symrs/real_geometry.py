"""Real polynomial formulas, exact CAD and QE, SOS certificates, and Wu proofs.

Geometry routines work over rational polynomials. CAD samples and witnesses
carry exact root-isolation data, not floating-point approximations.

Examples
--------
>>> from symrs.real_geometry import Eq, exists
>>> sentence = exists("x", Eq("x^2", 2))
>>> sentence.decide().is_true
True
>>> from symrs import S, sin
>>> from symrs.real_geometry import forall, sturm_habicht_count
>>> x = S("x")
>>> sturm_habicht_count(x**2 - 2, x, lower=0, upper=2)
1
>>> forall(x, x**2 + 1 >= 2*x*sin(x)).decide().is_true
True
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, Union

from . import _symrs
from .core import Expr
from .verify import SosCertificate, decompose_sos

if TYPE_CHECKING:
    from ._domain_stubs import (
        CadCell,
        CadTree,
        CharacteristicSet,
        RealAlgebraic,
        RealDecision,
        RealFormula,
        RealGeometryLimits,
        WuProofResult,
        _RealGeometryModule,
    )

    _impl: _RealGeometryModule = _symrs._real_geometry
else:
    _impl = _symrs._real_geometry
    CadCell = _impl.CadCell
    CadTree = _impl.CadTree
    CharacteristicSet = _impl.CharacteristicSet
    RealAlgebraic = _impl.RealAlgebraic
    RealDecision = _impl.RealDecision
    RealFormula = _impl.RealFormula
    RealGeometryLimits = _impl.RealGeometryLimits
    WuProofResult = _impl.WuProofResult

cad = _impl.cad
characteristic_set = _impl.characteristic_set
sturm_habicht_count = _impl.sturm_habicht_count
tarski_query = _impl.tarski_query
wu_prove_theorem = _impl.wu_prove_theorem

Eq = RealFormula.eq
Ne = RealFormula.ne
Lt = RealFormula.lt
Le = RealFormula.le
Gt = RealFormula.gt
Ge = RealFormula.ge


class _SupportsRealFormula(Protocol):
    """Protocol for converting a formula-like object to a real polynomial formula."""

    def to_real_formula(self) -> RealFormula:
        """Return the real polynomial formula represented by this object."""
        ...


_FormulaInput = Union[RealFormula, _SupportsRealFormula]


def exists(variable: Expr | str, formula: _FormulaInput) -> RealFormula:
    """Bind a variable existentially in a real formula.

    Parameters
    ----------
    variable : Expr or str
        Symbol or name bound by the quantifier.
    formula : RealFormula or object with to_real_formula()
        Body of the quantifier.

    Returns
    -------
    RealFormula
        A formula asserting that the body holds for some real value.

    Examples
    --------
    >>> from symrs.real_geometry import Eq, exists
    >>> sentence = exists("x", Eq("x^2", 2))
    >>> sentence.decide().is_true
    True
    """
    return RealFormula.exists(variable, _as_real_formula(formula))


def forall(variable: Expr | str, formula: _FormulaInput) -> RealFormula:
    """Bind a variable universally in a real formula.

    Parameters
    ----------
    variable : Expr or str
        Symbol or name bound by the quantifier.
    formula : RealFormula or object with to_real_formula()
        Body of the quantifier.

    Returns
    -------
    RealFormula
        A formula asserting that the body holds for every real value.

    Examples
    --------
    >>> from symrs.real_geometry import Ge, forall
    >>> sentence = forall("x", Ge("x^2"))
    >>> sentence.decide().is_true
    True
    """
    return RealFormula.forall(variable, _as_real_formula(formula))


def decide_real_sentence(
    formula: _FormulaInput,
    *,
    max_cells: int | None = None,
    max_steps: int | None = None,
    max_sylvester_dimension: int | None = None,
    limits: RealGeometryLimits | None = None,
) -> RealDecision:
    """Decide whether a closed formula holds over the real numbers.

    A closed formula has no free variables. For an open formula, use
    quantifier elimination or evaluate it at an exact sample.

    Parameters
    ----------
    formula : RealFormula or object with to_real_formula()
        Formula with all variables bound.

    Returns
    -------
    RealDecision
        Truth value and, when available, an exact witness or counterexample
        path.

    Examples
    --------
    >>> from symrs.real_geometry import Eq, decide_real_sentence, exists
    >>> decide_real_sentence(exists("x", Eq("x^2", -1))).is_false
    True
    """
    return _impl.decide_real_sentence(
        _as_real_formula(formula),
        max_cells=max_cells,
        max_steps=max_steps,
        max_sylvester_dimension=max_sylvester_dimension,
        limits=limits,
    )


def eliminate_quantifiers(
    formula: _FormulaInput,
    *,
    max_cells: int | None = None,
    max_steps: int | None = None,
    max_sylvester_dimension: int | None = None,
    limits: RealGeometryLimits | None = None,
) -> RealFormula:
    """Eliminate real quantifiers while preserving the free-variable conditions.

    Parameters
    ----------
    formula : RealFormula or object with to_real_formula()
        Formula whose quantifiers are to be eliminated.

    Returns
    -------
    RealFormula
        Equivalent quantifier-free formula over the real numbers.

    Examples
    --------
    >>> from symrs.real_geometry import Eq, eliminate_quantifiers, exists
    >>> formula = exists("x", Eq("x^2", "a"))
    >>> condition = eliminate_quantifiers(formula)
    >>> condition.evaluate({"a": 4}), condition.evaluate({"a": -1})
    (True, False)
    """
    return _impl.eliminate_quantifiers(
        _as_real_formula(formula),
        max_cells=max_cells,
        max_steps=max_steps,
        max_sylvester_dimension=max_sylvester_dimension,
        limits=limits,
    )


def _as_real_formula(formula: _FormulaInput) -> RealFormula:
    """Coerce formula-like input using its conversion method when needed."""
    if isinstance(formula, RealFormula):
        return formula
    try:
        convert = formula.to_real_formula
    except AttributeError as exc:
        raise TypeError("expected a RealFormula or an object with to_real_formula()") from exc
    return convert()


__all__ = [
    "CadCell",
    "CadTree",
    "CharacteristicSet",
    "Eq",
    "Ge",
    "Gt",
    "Le",
    "Lt",
    "Ne",
    "RealAlgebraic",
    "RealDecision",
    "RealFormula",
    "RealGeometryLimits",
    "SosCertificate",
    "WuProofResult",
    "cad",
    "characteristic_set",
    "decide_real_sentence",
    "decompose_sos",
    "eliminate_quantifiers",
    "exists",
    "forall",
    "sturm_habicht_count",
    "tarski_query",
    "wu_prove_theorem",
]
