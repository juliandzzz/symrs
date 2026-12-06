"""Build and reason about propositional formulas.

Use `BoolExpr.var` to make variables and ``~``, ``&``, ``|``, and ``^`` to
combine formulas. Formula equality is structural; use `is_equivalent` to
compare truth values over all assignments. Use `satisfiable` for a single
witness, `all_models` to enumerate witnesses, or `entails` to check a
logical consequence.

Examples
--------
>>> from symrs.logic import BoolExpr, entails, is_equivalent, satisfiable, sop_form
>>> a, b = BoolExpr.var("a"), BoolExpr.var("b")
>>> satisfiable(a & ~b)
{'a': True, 'b': False}
>>> entails(a & b, a)
True

For a truth table, the first variable corresponds to the most significant
bit of each row index. Rows 1 and 3 of a two-variable table are exactly
where the second variable is true.

>>> is_equivalent(sop_form(["a", "b"], [1, 3]), b)
True

First-order proof search, finite-state temporal checking, and context-free
languages are available through ``fol``, ``temporal``, and ``cfg``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._symrs import (
    BoolExpr,
    all_models,
    entails,
    is_equivalent,
    is_tautology,
    pos_form,
    satisfiable,
    simplify_logic,
    sop_form,
)

if TYPE_CHECKING:
    from ._logic_stubs import _LogicAutomata as automata
    from ._logic_stubs import _LogicCfg as cfg
    from ._logic_stubs import _LogicFol as fol
    from ._logic_stubs import _LogicLambdaCalc as lambda_calc
    from ._logic_stubs import _LogicLimits as LogicLimits
    from ._logic_stubs import _LogicQe as qe
    from ._logic_stubs import _LogicRewriting as rewriting
    from ._logic_stubs import _LogicSequent as sequent
    from ._logic_stubs import _LogicTemporal as temporal
else:
    from sys import modules as _modules

    from ._symrs import _logic
    LogicLimits = _logic.LogicLimits

    automata = _logic.automata
    lambda_calc = _logic.lambda_calc
    qe = _logic.qe
    rewriting = _logic.rewriting
    sequent = _logic.sequent

    cfg = _logic.cfg
    fol = _logic.fol
    temporal = _logic.temporal

    for _domain in (cfg, fol, temporal, automata, lambda_calc, qe, rewriting, sequent):
        _modules[_domain.__name__] = _domain

__all__ = [
    "BoolExpr",
    "LogicLimits",
    "all_models",
    "automata",
    "cfg",
    "entails",
    "fol",
    "is_equivalent",
    "is_tautology",
    "lambda_calc",
    "pos_form",
    "qe",
    "rewriting",
    "satisfiable",
    "sequent",
    "simplify_logic",
    "sop_form",
    "temporal",
]
