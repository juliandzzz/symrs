"""Exact symbolic tools for program verification.

Use ``SmtSolver`` or ``NlsatSolver`` for exact real arithmetic and Boolean logic,
``Stmt`` and ``Transition`` for program verification, and the SOS searches
for polynomial nonnegativity and Lyapunov certificates.
Use the Presburger bridge for linear integer arithmetic and Craig interpolation
for propositional verification conditions.
Use virtual substitution to eliminate a low-degree real variable, or independently
replay exact certificates and export proof-assistant source.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Literal, Protocol, Union

from . import _symrs, logic
from .core import Expr

if TYPE_CHECKING:
    from ._domain_stubs import (
        AlgebraicWitness,
        LyapunovCertificate,
        NlsatConflict,
        NlsatLimits,
        NlsatSolver,
        PresburgerInductiveReport,
        PutinarCertificate,
        RankingResult,
        RealFormula,
        SmtFormula,
        SmtLib2Script,
        SmtLimits,
        SmtModel,
        SmtResult,
        SmtSolver,
        SosOptions,
        Stmt,
        Transition,
        VcResult,
        VerificationCondition,
        VerificationReport,
    )
    from ._domain_stubs import (
        VerifySosCertificate as SosCertificate,
    )
    from ._verify_ext_stubs import (
        CertificateAudit,
        ProofCertificate,
        _VerifyExtModule,
    )

    _native: _VerifyExtModule = _symrs._verify
else:
    _native = _symrs._verify
    RealFormula = _symrs._real_geometry.RealFormula
    SmtFormula = _native.SmtFormula
    SmtLib2Script = _native.SmtLib2Script
    SmtLimits = _native.SmtLimits
    SmtResult = _native.SmtResult
    SmtModel = _native.SmtModel
    AlgebraicWitness = _native.AlgebraicWitness
    PresburgerInductiveReport = _native.PresburgerInductiveReport
    Stmt = _native.Stmt
    VerificationCondition = _native.VerificationCondition
    VerificationReport = _native.VerificationReport
    VcResult = _native.VcResult
    Transition = _native.Transition
    RankingResult = _native.RankingResult
    SmtSolver = _native.SmtSolver
    NlsatSolver = _native.NlsatSolver
    NlsatLimits = _native.NlsatLimits
    NlsatConflict = _native.NlsatConflict
    SosOptions = _native.SosOptions
    SosCertificate = _native.SosCertificate
    PutinarCertificate = _native.PutinarCertificate
    LyapunovCertificate = _native.LyapunovCertificate
    CertificateAudit = _native.CertificateAudit
    ProofCertificate = _native.ProofCertificate

decompose_sos = _native.decompose_sos
tssos_blocks = _native.tssos_blocks
putinar_certificate = _native.putinar_certificate
synthesize_lyapunov = _native.synthesize_lyapunov
eliminate_exists = _native.eliminate_exists
export_coq = _native.export_coq
export_isabelle = _native.export_isabelle
export_lean4 = _native.export_lean4
find_univariate_witness = _native.find_univariate_witness
round_gram = _native.round_gram
verify_certificate = _native.verify_certificate

__all__ = [
    "AlgebraicWitness",
    "CertificateAudit",
    "Eq",
    "Ge",
    "Gt",
    "Le",
    "Lt",
    "LyapunovCertificate",
    "Ne",
    "NlsatConflict",
    "NlsatLimits",
    "NlsatSolver",
    "PresburgerInductiveReport",
    "ProofCertificate",
    "PutinarCertificate",
    "RankingResult",
    "SmtFormula",
    "SmtLib2Script",
    "SmtLimits",
    "SmtModel",
    "SmtResult",
    "SmtSolver",
    "SosCertificate",
    "SosOptions",
    "Stmt",
    "Transition",
    "VcResult",
    "VerificationCondition",
    "VerificationReport",
    "check_integer_inductive",
    "craig_interpolant_smt",
    "decide_presburger_lia",
    "decompose_sos",
    "eliminate_exists",
    "eliminate_presburger_lia",
    "export_coq",
    "export_isabelle",
    "export_lean4",
    "export_smtlib2",
    "find_univariate_witness",
    "generate_vcs",
    "ideal_fixpoint",
    "parse_smtlib2",
    "putinar_certificate",
    "round_gram",
    "smt_solve",
    "smt_solve_all",
    "synthesize_invariants",
    "synthesize_linear_ranking",
    "synthesize_lyapunov",
    "tssos_blocks",
    "verify_certificate",
    "verify_hoare_triple",
    "verify_ranking_function",
    "weakest_precondition",
]


Eq = SmtFormula.eq
Ne = SmtFormula.ne
Lt = SmtFormula.lt
Le = SmtFormula.le
Gt = SmtFormula.gt
Ge = SmtFormula.ge


class _SupportsSmtFormula(Protocol):
    """Define the conversion protocol for inputs to symbolic verification."""

    def to_smt_formula(self) -> SmtFormula:
        """Return this object's quantifier-free ``SmtFormula`` representation."""
        ...


_Scalar = Union[Expr, str, int, Fraction]
_FormulaInput = Union[SmtFormula, RealFormula, _SupportsSmtFormula]

_Quantifier = tuple[Literal["exists", "forall"], Union[Expr, str]]


def decide_presburger_lia(
    formula: _FormulaInput,
    quantified: Sequence[_Quantifier],
    *,
    limits: logic.LogicLimits | None = None,
) -> bool:
    """Decide a closed formula of linear integer arithmetic exactly.

    Supply ("exists" or "forall", variable) pairs in outermost-first order.
    Every variable must be bound; comparisons must have integer coefficients.
    """
    return _native.decide_presburger_lia(formula, quantified, limits=limits)


def eliminate_presburger_lia(
    formula: _FormulaInput,
    quantified: Sequence[_Quantifier],
    *,
    limits: logic.LogicLimits | None = None,
) -> logic.qe.PresburgerFormula:
    """Eliminate an outermost-first integer quantifier prefix by Cooper QE.

    The result can express divisibility and is equivalent for every integer
    assignment of the variables left free by the prefix.
    """
    return _native.eliminate_presburger_lia(formula, quantified, limits=limits)


def check_integer_inductive(
    transition: Transition,
    init: _FormulaInput,
    invariant: _FormulaInput,
    *,
    limits: logic.LogicLimits | None = None,
) -> PresburgerInductiveReport:
    """Check initiation and consecution over integer states by Cooper QE.

    Comparisons and simultaneous updates must be integer-affine, and all
    variables must be declared coordinates of the transition.
    """
    return _native.check_integer_inductive(transition, init, invariant, limits=limits)


def craig_interpolant_smt(
    premise: _FormulaInput,
    conclusion: _FormulaInput,
    *,
    unsat_conjunction: bool = False,
    limits: logic.LogicLimits | None = None,
) -> SmtFormula:
    """Return a verified Craig interpolant over shared propositional atoms.

    By default the result follows from ``premise`` and implies ``conclusion``.
    With ``unsat_conjunction=True``, it implies the negation of ``conclusion``
    instead (the second argument is the right conjunct of a refutation).
    Comparisons are opaque atoms; arithmetic-only entailments are not used.
    """
    return _native.craig_interpolant_smt(
        premise, conclusion, unsat_conjunction=unsat_conjunction, limits=limits
    )


def smt_solve(formula: _FormulaInput, *, max_theory_checks: int = 65_536) -> SmtResult:
    """Check satisfiability over the reals and Booleans.

    The solver accepts quantifier-free combinations of polynomial comparisons and Boolean
    propositions. A satisfying real assignment is exact and may be algebraic rather than
    rational.

    Parameters
    ----------
    formula : SmtFormula, RealFormula, or object with to_smt_formula
        Quantifier-free formula to solve.
    max_theory_checks : int, optional
        Maximum number of real-arithmetic theory checks. Defaults to 65_536.

    Returns
    -------
    SmtResult
        Satisfiable with an exact model, unsatisfiable, or unknown if the solver cannot
        decide within its limits.

    Examples
    --------
    >>> from symrs import verify as v
    >>> formula = v.Eq("x**2", 2) & v.Gt("x", 0)
    >>> result = v.smt_solve(formula)
    >>> result.is_sat and result.model.satisfies(formula)
    True
    """
    return _native.smt_solve(formula, max_theory_checks=max_theory_checks)


def smt_solve_all(formulas: Iterable[_FormulaInput], *, max_theory_checks: int = 65_536) -> SmtResult:
    """Check whether a conjunction of formulas is satisfiable.

    All operands share a single assignment and one theory-check budget. An empty conjunction
    is true.

    Parameters
    ----------
    formulas : iterable of SmtFormula, RealFormula, or object with to_smt_formula inputs
        Quantifier-free formulas that must hold simultaneously.
    max_theory_checks : int, optional
        Maximum number of real-arithmetic theory checks. Defaults to 65_536.

    Returns
    -------
    SmtResult
        Satisfiable with an exact model, unsatisfiable, or unknown if the solver cannot
        decide within its limits.

    Examples
    --------
    >>> from symrs import verify as v
    >>> v.smt_solve_all([v.Ge("x", 1), v.Lt("x", 1)]).status
    'unsat'
    """
    return _native.smt_solve_all(formulas, max_theory_checks=max_theory_checks)


def export_smtlib2(
    formulas: Iterable[_FormulaInput], *, logic: str = "QF_NRA", include_get_model: bool = False
) -> str:
    """Export formulas as assertions in a standalone exact SMT-LIB 2 script.

    ``logic`` selects QF_NRA (nonlinear) or QF_LRA (linear); ``include_get_model``
    requests a model after ``check-sat``. Formulas must share one symbol namespace.
    Raises ``ValueError`` if a name or formula cannot be represented in the logic.
    """
    return _native.export_smtlib2(formulas, logic=logic, include_get_model=include_get_model)


def parse_smtlib2(script: str) -> SmtLib2Script:
    """Parse one QF_NRA or QF_LRA problem with exact Real and Bool terms.

    Raises ``ValueError`` for malformed or unsupported input, including incremental
    commands and division by a term other than a nonzero constant.
    """
    return _native.parse_smtlib2(script)


def weakest_precondition(statement: Stmt, post: _FormulaInput) -> SmtFormula:
    """Compute the liberal weakest precondition of a statement.

    Assignments substitute values into the desired condition. A loop uses its annotated
    invariant; use ``generate_vcs`` to check that the loop preserves the invariant and
    establishes the desired condition on exit.

    Parameters
    ----------
    statement : Stmt
        Program statement or block to analyze.
    post : SmtFormula, RealFormula, or object with to_smt_formula
        Desired condition after the statement finishes.

    Returns
    -------
    SmtFormula
        Condition required before executing the statement for partial correctness.

    Examples
    --------
    >>> from symrs import verify as v
    >>> stmt = v.Stmt.assign("x", "x+1")
    >>> wp = v.weakest_precondition(stmt, v.Ge("x", 1))
    >>> v.smt_solve(~wp.iff(v.Ge("x", 0))).is_unsat
    True
    """
    return _native.weakest_precondition(statement, post)


def generate_vcs(
    pre: _FormulaInput, statement: Stmt, post: _FormulaInput
) -> list[VerificationCondition]:
    """Generate Hoare verification conditions without solving them.

    A straight-line statement gives an entry condition. Annotated loops also require
    invariant preservation and correct exit from the loop.

    Parameters
    ----------
    pre : SmtFormula, RealFormula, or object with to_smt_formula
        Assumed condition before the statement begins.
    statement : Stmt
        Program statement or block to analyze.
    post : SmtFormula, RealFormula, or object with to_smt_formula
        Desired condition after the statement finishes.

    Returns
    -------
    list[VerificationCondition]
        Formulas whose validity establishes partial correctness.

    Examples
    --------
    >>> from symrs import verify as v
    >>> stmt = v.Stmt.assign("x", "x+1")
    >>> (condition,) = v.generate_vcs(v.Ge("x", 0), stmt, v.Ge("x", 1))
    >>> condition.kind, v.smt_solve(~condition.formula).is_unsat
    ('entry', True)
    """
    return _native.generate_vcs(pre, statement, post)


def verify_hoare_triple(
    pre: _FormulaInput, statement: Stmt, post: _FormulaInput
) -> VerificationReport:
    """Try to prove partial correctness of an annotated statement.

    For every valid obligation, its negation is unsatisfiable. A countermodel falsifies an
    obligation but need not be reachable. This check does not prove termination.

    Parameters
    ----------
    pre : SmtFormula, RealFormula, or object with to_smt_formula
        Assumed condition before the statement begins.
    statement : Stmt
        Program statement or block to analyze.
    post : SmtFormula, RealFormula, or object with to_smt_formula
        Desired condition after the statement finishes.

    Returns
    -------
    VerificationReport
        Verification outcomes and countermodels for invalid obligations.

    Examples
    --------
    >>> from symrs import verify as v
    >>> stmt = v.Stmt.assign("x", "x+1")
    >>> v.verify_hoare_triple(v.Ge("x", 0), stmt, v.Ge("x", 1)).is_verified
    True
    """
    return _native.verify_hoare_triple(pre, statement, post)


def synthesize_invariants(
    initial: Sequence[_Scalar],
    transition: Transition,
    max_degree: int,
    *,
    mode: Literal["fixed", "inductive"] = "fixed",
) -> list[Expr]:
    """Find degree-bounded polynomial invariants of a transition.

    The returned polynomials belong to the initial ideal, so they vanish on its variety. The
    selected stability condition ensures their vanishing is preserved by the update.

    Parameters
    ----------
    initial : sequence of Expr, str, int, or Fraction
        Polynomials generating the ideal of initial equalities.
    transition : Transition
        Simultaneous polynomial state update.
    max_degree : int
        Maximum total degree of the returned generators.
    mode : {"fixed", "inductive"}, optional
        In ``"fixed"`` mode each polynomial is unchanged by substitution of the update. In
        ``"inductive"`` mode the update pulls each polynomial back into the ideal generated
        by the returned family.

    Returns
    -------
    list[Expr]
        Basis of polynomial invariants in the initial ideal over the rationals.

    Examples
    --------
    >>> from symrs import verify as v
    >>> transition = v.Transition(["x", "y"], [("x", "x+1"), ("y", "y+1")])
    >>> (polynomial,) = v.synthesize_invariants(["x-y"], transition, 1)
    >>> v.smt_solve(~v.Eq(polynomial).iff(v.Eq("x-y"))).is_unsat
    True
    """
    return _native.synthesize_invariants(initial, transition, max_degree, mode=mode)


def ideal_fixpoint(initial: Sequence[_Scalar], transition: Transition) -> list[Expr]:
    """Compute the part of the initial ideal stabilized by exact transition pullback.

    An ideal is stable if substituting the update into any member produces another member.
    The descending chain must stabilize within the implementation's budget.

    Parameters
    ----------
    initial : sequence of Expr, str, int, or Fraction
        Polynomials generating the ideal of initial equalities.
    transition : Transition
        Simultaneous polynomial state update.

    Returns
    -------
    list[Expr]
        Generators of the largest pullback-stable subideal of the initial ideal, if the
        chain stabilizes within the limits.

    Examples
    --------
    >>> from symrs import verify as v
    >>> transition = v.Transition(["x", "y"], [("x", "x+1"), ("y", "y+1")])
    >>> (polynomial,) = v.ideal_fixpoint(["x-y"], transition)
    >>> v.smt_solve(~v.Eq(polynomial).iff(v.Eq("x-y"))).is_unsat
    True
    """
    return _native.ideal_fixpoint(initial, transition)


def verify_ranking_function(
    domain: _FormulaInput, transition: Transition, ranking: _Scalar
) -> RankingResult:
    """Check whether a polynomial ranking proves termination.

    On every enabled state, the ranking must be nonnegative and have a value at least one
    greater than it has after the update.

    Parameters
    ----------
    domain : SmtFormula, RealFormula, or object with to_smt_formula
        Set of states at which the update may run.
    transition : Transition
        Simultaneous polynomial state update.
    ranking : Expr, str, int, or Fraction
        Polynomial candidate ranking in the transition coordinates.

    Returns
    -------
    RankingResult
        Proof status, exact countermodel on failure, or reason the check is inconclusive.

    Examples
    --------
    >>> from symrs import verify as v
    >>> step = v.Transition(["x"], [("x", "x-1")])
    >>> v.verify_ranking_function(v.Ge("x", 1), step, "x").status
    'verified'
    """
    return _native.verify_ranking_function(domain, transition, ranking)


def synthesize_linear_ranking(domain: _FormulaInput, transition: Transition) -> Expr | None:
    """Find a rational affine ranking using exact linear programming.

    The ranking must be nonnegative and decrease by at least one on each enabled step. Both
    the transition and the comparisons defining the domain must be affine.

    Parameters
    ----------
    domain : SmtFormula, RealFormula, or object with to_smt_formula
        Conjunction of affine comparisons (not disequalities) describing enabled states.
    transition : Transition
        Simultaneous affine state update.

    Returns
    -------
    Expr or None
        A rational affine ranking, or ``None`` if no such ranking exists.

    Examples
    --------
    >>> from symrs import verify as v
    >>> step = v.Transition(["x"], [("x", "x-1")])
    >>> domain = v.Ge("x", 1)
    >>> ranking = v.synthesize_linear_ranking(domain, step)
    >>> v.verify_ranking_function(domain, step, ranking).status
    'verified'
    """
    return _native.synthesize_linear_ranking(domain, transition)
