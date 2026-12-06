"""Exact quantum many-body algebra, circuits, and information theory.

Use ``SqExpr`` to manipulate ladder operators, ``Circuit`` to evaluate
symbolic quantum circuits, and ``DensityMatrix`` and ``KrausMap`` to work
with mixed states and channels. The module also provides angular-momentum
coupling coefficients and key-rate formulas.

Exchange circuits via OpenQASM 3, ZX graphs via PyZX JSON, and stabilizer
circuits via Stim. Use sparse SDPA to exchange semidefinite problems and
read native SDPA solver reports.

Examples
--------
>>> from symrs.quantum import Circuit
>>> circuit = Circuit(1)
>>> circuit.x(0)
>>> [str(amplitude) for amplitude in circuit.statevector()]
['0', '1']
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Literal, NamedTuple, Union

from . import _symrs
from .core import Expr

if TYPE_CHECKING:
    from ._domain_stubs import (
        CcsdSimilarity,
        Circuit,
        DensityMatrix,
        ExactLindbladian,
        KrausMap,
        NpaMatrix,
        Orbital,
        PauliExpansion,
        PauliString,
        SchriefferWolff,
        SdpaSolution,
        SdpProblem,
        SdpSolution,
        SqExpr,
        StabilizerCode,
        StabilizerTableau,
        SymbolicLindbladian,
        ZxDiagram,
        ZxTCountOptimization,
        _QuantumModule,
    )

    _native: _QuantumModule = _symrs._quantum
else:
    _native = _symrs._quantum
    SqExpr = _native.SqExpr
    Orbital = _native.Orbital
    PauliString = _native.PauliString
    StabilizerTableau = _native.StabilizerTableau
    ZxDiagram = _native.ZxDiagram
    Circuit = _native.Circuit
    DensityMatrix = _native.DensityMatrix
    KrausMap = _native.KrausMap
    NpaMatrix = _native.NpaMatrix
    CcsdSimilarity = _native.CcsdSimilarity
    ExactLindbladian = _native.ExactLindbladian
    PauliExpansion = _native.PauliExpansion
    SchriefferWolff = _native.SchriefferWolff
    SdpProblem = _native.SdpProblem
    SdpSolution = _native.SdpSolution
    SdpaSolution = _native.SdpaSolution
    StabilizerCode = _native.StabilizerCode
    SymbolicLindbladian = _native.SymbolicLindbladian
    ZxTCountOptimization = _native.ZxTCountOptimization

__all__ = [
    "CcsdSimilarity",
    "Circuit",
    "DecoyBounds",
    "DensityMatrix",
    "ExactLindbladian",
    "KrausMap",
    "NpaMatrix",
    "Orbital",
    "PauliExpansion",
    "PauliString",
    "SchriefferWolff",
    "SdpProblem",
    "SdpSolution",
    "SdpaSolution",
    "SqExpr",
    "StabilizerCode",
    "StabilizerTableau",
    "SymbolicLindbladian",
    "ZxDiagram",
    "ZxTCountOptimization",
    "bb84_key_rate",
    "bch",
    "bravyi_kitaev",
    "ccsd",
    "clebsch_gordan",
    "cv_qkd_holevo",
    "decoy_state_bounds",
    "e91_key_rate",
    "hausdorff",
    "i3322_terms",
    "jordan_wigner",
    "magnus",
    "npa_to_sdpa_sparse",
    "parse_sdpa_solution",
    "schrieffer_wolff",
    "six_state_key_rate",
    "solve_npa_bound",
    "solve_npa_bound_with_constraints",
    "tilted_chsh_terms",
    "verify_tsirelson_sos",
    "wigner_3j",
    "wigner_6j",
    "wigner_9j",
]

_Scalar = Union[Expr, str, int, Fraction]
_SpinRow = tuple[int, int, int]
_Party = Literal["A", "B"]
_BellFunctional = Sequence[tuple[Sequence[tuple[_Party, int]], float]]
_BellTerms = list[tuple[list[tuple[_Party, int]], float]]
_BellConstraints = Sequence[tuple[_BellFunctional, float]]


class DecoyBounds(NamedTuple):
    """Single-photon bounds and an asymptotic vacuum-plus-weak BB84 rate.

    ``decoy_state_bounds`` computes these four exact expressions. They can also
    be supplied directly in the order listed below.

    Attributes
    ----------
    yield_lower : Expr
        Lower bound on the single-photon yield (the click probability given one photon).
    signal_gain_lower : Expr
        Lower bound on the single-photon contribution to the signal gain.
    error_upper : Expr
        Upper bound on the single-photon quantum bit error rate.
    key_rate : Expr
        Unclipped lower bound on secret bits per emitted signal pulse.

    Examples
    --------
    >>> from symrs.quantum import DecoyBounds
    >>> from symrs import Expr
    >>> bounds = DecoyBounds(Expr(1), Expr("1/2"), Expr(0), Expr("1/4"))
    >>> str(bounds.key_rate)
    '1/4'
    """

    yield_lower: Expr
    signal_gain_lower: Expr
    error_upper: Expr
    key_rate: Expr


def bch(
    a: Expr | str, b: Expr | str, order: int, *, steps: int = 1_000_000
) -> list[tuple[list[str], Expr]]:
    """Expand the logarithm of a product of two operator exponentials.

    The Baker-Campbell-Hausdorff series for ``log(exp(a) exp(b))`` is
    truncated by word degree. It is expressed in right-nested commutators,
    not in an independent Lie basis.

    Parameters
    ----------
    a, b : Expr or str
        Symbols naming the two noncommuting generators.
    order : int
        Maximum word degree to retain, from 0 to 16.
    steps : int, optional
        Budget for updates of the word coefficient recurrence.

    Returns
    -------
    list of tuple[list[str], Expr]
        Pairs of argument names and exact coefficients. A single argument
        represents the generator itself.

    Examples
    --------
    >>> from symrs.quantum import bch
    >>> [(args, str(c)) for args, c in bch("A", "B", 2) if len(args) == 2]
    [(['A', 'B'], '1/2')]
    """
    return _native.bch(a, b, order, steps=steps)


def magnus(order: int) -> list[tuple[list[int], Expr]]:
    """Return the integrands of the truncated Magnus expansion.

    An argument ``i`` in a right-nested commutator denotes the generator
    at time ``t[i]``. Integrate each term of arity ``n`` over the ordered
    time simplex ``t[0] > t[1] > ... > t[n - 1]``.

    Parameters
    ----------
    order : int
        Maximum order to retain, from 0 to 4.

    Returns
    -------
    list of tuple[list[int], Expr]
        Zero-based time indices and exact commutator coefficients.

    Examples
    --------
    >>> from symrs.quantum import magnus
    >>> [(indices, str(c)) for indices, c in magnus(2)]
    [([0], '1'), ([0, 1], '1/2')]
    """
    return _native.magnus(order)


def hausdorff(
    h: SqExpr, t: SqExpr, order: int, vacuum: Literal["true", "fermi"] = "true"
) -> SqExpr:
    """Expand the similarity transform ``exp(-t) h exp(t)``.

    The series starts with ``h + [h, t]``. The result is normal ordered
    with respect to the chosen vacuum.

    Parameters
    ----------
    h : SqExpr
        Operator to transform.
    t : SqExpr
        Generator with the same statistics as ``h``.
    order : int
        Highest commutator depth to retain, including depth zero.
    vacuum : {"true", "fermi"}, optional
        Use the empty vacuum or a filled Fermi reference.

    Returns
    -------
    SqExpr
        Truncated, reference-normal-ordered operator.

    Examples
    --------
    >>> from symrs.quantum import Orbital, SqExpr, hausdorff
    >>> t = SqExpr.create(Orbital.concrete(0))
    >>> str(hausdorff(SqExpr(2), t, 1).scalar_value())
    '2'
    """
    return _native.hausdorff(h, t, order, vacuum)


def jordan_wigner(expr: SqExpr, qubits: int) -> PauliExpansion:
    """Map raw fermion words with concrete orbital IDs to occupation qubits."""
    return _native.jordan_wigner(expr, qubits)


def bravyi_kitaev(expr: SqExpr, qubits: int) -> PauliExpansion:
    """Map raw fermion words with concrete orbital IDs to Fenwick-parity qubits."""
    return _native.bravyi_kitaev(expr, qubits)


def schrieffer_wolff(
    energies: Sequence[_Scalar], v: Sequence[Sequence[_Scalar]], blocks: Sequence[int]
) -> SchriefferWolff:
    """Block-diagonalize diag(energies) + λ V through third order.

    Equal labels in ``blocks`` define one block, in which degeneracy is allowed.
    Cross-block gaps must be nonzero; symbolic restrictions are reported by
    ``domain_conditions`` on the result.
    """
    return _native.schrieffer_wolff(energies, v, blocks)


def ccsd(h: SqExpr, t: SqExpr) -> CcsdSimilarity:
    """Return the Fermi-reference similarity transform of a fermionic Hamiltonian.

    ``h`` conserves particle number and is at most two-body; ``t`` contains only
    single and double excitations. Use the result to project exp(-t) h exp(t).
    """
    return _native.ccsd(h, t)


def wigner_3j(twice_j: _SpinRow, twice_m: _SpinRow) -> Expr:
    """Evaluate a Wigner 3j symbol exactly.

    Parameters
    ----------
    twice_j : tuple[int, int, int]
        Twice the three angular momenta, in column order.
    twice_m : tuple[int, int, int]
        Twice the three magnetic projections, in the same order.

    Returns
    -------
    Expr
        Exact 3j symbol, or zero when a coupling selection rule forbids it.

    Examples
    --------
    >>> from symrs.quantum import wigner_3j
    >>> str(wigner_3j((0, 0, 0), (0, 0, 0)))
    '1'
    """
    return _native.wigner_3j(twice_j, twice_m)


def clebsch_gordan(
    twice_j: tuple[_Scalar, _Scalar, _Scalar], twice_m: tuple[_Scalar, _Scalar, _Scalar]
) -> Expr:
    """Evaluate the coefficient coupling two angular momenta.

    Parameters
    ----------
    twice_j : tuple of exact scalars
        Doubled values of ``j1``, ``j2`` and the coupled total ``J``.
    twice_m : tuple of exact scalars
        Doubled values of ``m1``, ``m2`` and the total projection ``M``.

    Returns
    -------
    Expr
        Exact coefficient for the product state ``(j1, m1; j2, m2)``
        in the coupled state ``(J, M)``.

    Notes
    -----
    Symbolic affine inputs are supported for ``j2 = 1/2`` and
    ``J = j1 ± 1/2`` when integer declarations and sign assumptions
    certify the projection selection rules.

    Examples
    --------
    >>> from symrs.quantum import clebsch_gordan
    >>> str(clebsch_gordan((1, 1, 2), (1, 1, 2)))
    '1'
    """
    return _native.clebsch_gordan(twice_j, twice_m)


def wigner_6j(rows: tuple[_SpinRow, _SpinRow]) -> Expr:
    """Evaluate a Wigner 6j symbol exactly.

    The 6j symbol enters change-of-basis coefficients for recoupling three angular momenta.

    Parameters
    ----------
    rows : tuple of tuple[int, int, int]
        The 2 rows of the symbol, in order, with all angular momenta doubled.

    Returns
    -------
    Expr
        Exact 6j symbol.

    Examples
    --------
    >>> from symrs.quantum import wigner_6j
    >>> str(wigner_6j(((0, 0, 0), (0, 0, 0))))
    '1'
    """
    return _native.wigner_6j(rows)


def wigner_9j(rows: tuple[_SpinRow, _SpinRow, _SpinRow]) -> Expr:
    """Evaluate a Wigner 9j symbol exactly.

    The 9j symbol enters change-of-basis coefficients for changing the pairwise coupling of four angular momenta.

    Parameters
    ----------
    rows : tuple of tuple[int, int, int]
        The 3 rows of the symbol, in order, with all angular momenta doubled.

    Returns
    -------
    Expr
        Exact 9j symbol.

    Examples
    --------
    >>> from symrs.quantum import wigner_9j
    >>> str(wigner_9j(((0, 0, 0), (0, 0, 0), (0, 0, 0))))
    '1'
    """
    return _native.wigner_9j(rows)


def bb84_key_rate(qber: _Scalar) -> Expr:
    """Return the unclipped asymptotic BB84 secret fraction per sifted bit.

    For ideal single photons, equal bit and phase error rates, and ideal
    one-way error correction, the fraction is ``1 - 2*h2(qber)``,
    where ``h2`` is binary Shannon entropy in bits.

    Parameters
    ----------
    qber : Expr, str, int or fractions.Fraction
        Quantum bit error rate in the interval [0, 1].

    Returns
    -------
    Expr
        Secret fraction before clipping; it can be negative.

    Examples
    --------
    >>> from symrs.quantum import bb84_key_rate
    >>> str(bb84_key_rate(0))
    '1'
    """
    return _native.bb84_key_rate(qber)


def six_state_key_rate(qber: _Scalar) -> Expr:
    """Return the unclipped asymptotic six-state secret fraction.

    In the symmetric depolarizing model with one-way reconciliation,
    the fraction is one minus the base-two entropy of the Bell-state
    probabilities ``(1 - 3*qber/2, qber/2, qber/2, qber/2)``.

    Parameters
    ----------
    qber : Expr, str, int or fractions.Fraction
        Common quantum bit error rate across the three bases, in [0, 2/3].

    Returns
    -------
    Expr
        Secret fraction before clipping; it can be negative.

    Examples
    --------
    >>> from symrs.quantum import six_state_key_rate
    >>> str(six_state_key_rate(0))
    '1'
    """
    return _native.six_state_key_rate(qber)


def e91_key_rate(qber: _Scalar, chsh_score: _Scalar) -> Expr:
    """Return the unclipped asymptotic CHSH-based E91 secret fraction.

    This is the device-independent CHSH formula for collective attacks
    and one-way reconciliation. At the classical CHSH bound of 2,
    it gives no secret key even in the absence of bit errors.

    Parameters
    ----------
    qber : Expr, str, int or fractions.Fraction
        Key-basis quantum bit error rate in [0, 1].
    chsh_score : Expr, str, int or fractions.Fraction
        Signed CHSH score with squared magnitude in [4, 8].

    Returns
    -------
    Expr
        Secret fraction before clipping; it can be negative.

    Examples
    --------
    >>> from symrs.quantum import e91_key_rate
    >>> str(e91_key_rate(0, 2))
    '0'
    """
    return _native.e91_key_rate(qber, chsh_score)


def decoy_state_bounds(
    signal: tuple[_Scalar, _Scalar, _Scalar],
    weak: tuple[_Scalar, _Scalar, _Scalar],
    vacuum_yield: _Scalar,
    sifting_factor: _Scalar,
    error_correction: _Scalar,
) -> DecoyBounds:
    """Estimate single-photon bounds and a vacuum-plus-weak BB84 rate.

    The asymptotic model assumes intensity-independent photon-number
    yields and a vacuum error rate of one half. The rate uses the
    single-photon error bound as a bound on the signal phase error.
    estimates and rate are not clipped. The informative branch
    requires a strictly positive yield lower bound of at most one
    and an error upper bound of at most one half.

    Parameters
    ----------
    signal, weak : tuple
        Each pulse is ``(intensity, gain, qber)`` with exact scalar entries.
        Intensity is the mean photon number, gain is the click probability,
        and QBER is the error probability conditional on a click.
        The intensities must satisfy ``0 < weak[0] < signal[0]``.
    vacuum_yield : Expr, str, int or fractions.Fraction
        Click probability for a vacuum pulse, in [0, 1].
    sifting_factor : Expr, str, int or fractions.Fraction
        Fraction of signal outcomes retained by sifting, in [0, 1].
    error_correction : Expr, str, int or fractions.Fraction
        Error-correction inefficiency relative to the Shannon limit, at least 1.

    Returns
    -------
    DecoyBounds
        Single-photon yield lower bound, signal single-photon gain lower
        bound, single-photon error upper bound, and lower bound on secret
        bits per emitted signal pulse.

    Examples
    --------
    >>> from symrs.quantum import decoy_state_bounds
    >>> from fractions import Fraction
    >>> signal = (1, Fraction(1, 5), 0)
    >>> weak = (Fraction(1, 2), Fraction(1, 5), 0)
    >>> bounds = decoy_state_bounds(signal, weak, 0, Fraction(1, 2), 1)
    >>> bounds.error_upper.evaluate({})
    0.0
    >>> round(float(bounds.yield_lower.evaluate({})), 3)
    0.775
    """
    return DecoyBounds(
        *_native.decoy_state_bounds(signal, weak, vacuum_yield, sifting_factor, error_correction)
    )


def cv_qkd_holevo(
    a: _Scalar, b: _Scalar, c_q: _Scalar, c_p: _Scalar, quadrature: Literal["q", "p"] = "q"
) -> Expr:
    """Compute the Holevo information for Bob's ideal homodyne measurement.

    The two-mode Gaussian covariance is in standard form. The local
    blocks are ``a I`` and ``b I`` and the correlation block is
    ``diag(c_q, c_p)``, in units with vacuum variance one. The result
    assumes reverse reconciliation and that Eve purifies the two modes;
    it is not a full secret-key rate.
    Certified vacuum symplectic eigenvalues contribute zero entropy.

    Parameters
    ----------
    a, b : Expr, str, int or fractions.Fraction
        Local variances of Alice's and Bob's modes, respectively.
    c_q, c_p : Expr, str, int or fractions.Fraction
        Position and momentum correlations, respectively.
    quadrature : {"q", "p"}, optional
        The quadrature Bob measures; defaults to position.

    Returns
    -------
    Expr
        Holevo information about Bob's outcome, in bits.

    Examples
    --------
    >>> from symrs.quantum import cv_qkd_holevo
    >>> str(cv_qkd_holevo(1, 1, 0, 0))
    '0'
    """
    return _native.cv_qkd_holevo(a, b, c_q, c_p, quadrature)


def solve_npa_bound(
    moments: NpaMatrix,
    terms: _BellFunctional,
    tolerance: float = 1e-8,
    max_iterations: int = 200,
) -> SdpSolution:
    """Maximize a real Bell functional on an NPA relaxation.

    Each term is ``(word, weight)``; a word is a sequence of ``(party, setting)``
    pairs with party ``"A"`` or ``"B"`` and zero-based settings. The empty word
    is the constant term. Negate the dual objective for the approximate upper
    bound and the primal objective for the corresponding witness value.
    """
    return _native.solve_npa_bound(moments, terms, tolerance, max_iterations)


def solve_npa_bound_with_constraints(
    moments: NpaMatrix,
    terms: _BellFunctional,
    observations: _BellConstraints,
    tolerance: float = 1e-8,
    max_iterations: int = 200,
) -> SdpSolution:
    """Maximize a Bell functional subject to independent observations.

    Each observation is ``(terms, target)`` for one linear equality, with the
    same word format as :func:`solve_npa_bound`. The dual vector ends with the
    observation multipliers in the order supplied.
    """
    return _native.solve_npa_bound_with_constraints(
        moments, terms, observations, tolerance, max_iterations
    )


def npa_to_sdpa_sparse(
    moments: NpaMatrix, terms: _BellFunctional, constraints: _BellConstraints = ()
) -> str:
    """Export an NPA Bell maximization problem in sparse SDPA (.dat-s) format.

    The word and constraint conventions match :func:`solve_npa_bound_with_constraints`.
    Imported solutions use the SymRS minimization convention: negate either
    objective value to recover the corresponding Bell value.
    """
    return _native.npa_to_sdpa_sparse(moments, terms, constraints)


def parse_sdpa_solution(text: str) -> SdpaSolution:
    """Read an SDPA solver report and return its witnesses in SymRS conventions."""
    return _native.parse_sdpa_solution(text)


def tilted_chsh_terms(tilt: float) -> _BellTerms:
    """Return the weighted moment words of tilt * <A0> + CHSH."""
    return _native.tilted_chsh_terms(tilt)


def i3322_terms() -> _BellTerms:
    """Return the weighted moment words of I3322 with local bound zero."""
    return _native.i3322_terms()


def verify_tsirelson_sos() -> bool:
    """Verify the exact sum-of-squares certificate for the CHSH Tsirelson bound.

    The certificate yields the bound of ``2*sqrt(2)`` for two dichotomic
    observables per party.

    Returns
    -------
    bool
        Whether the certificate identity holds.

    Examples
    --------
    >>> from symrs.quantum import verify_tsirelson_sos
    >>> verify_tsirelson_sos()
    True
    """
    return _native.verify_tsirelson_sos()
