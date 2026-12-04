"""Exact symbolic tools for theoretical computer science and algorithm analysis.

The five namespaces cover Boolean cube Fourier/query analysis (``boolean``),
algebraic complexity and bilinear tensor identities (``algebraic_complexity``),
algebraic/semialgebraic/discrete proof systems (``proof_complexity``),
recurrence asymptotics, factor-revealing LPs and probabilistic bounds (``algorithms``),
and spectral graph theory, Ihara zeta and Tutte polynomials (``spectral_graph``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._tcs_stubs import TcsLimits as TcsLimits
    from ._tcs_stubs import _TcsAlgebraicComplexity as algebraic_complexity
    from ._tcs_stubs import _TcsAlgorithms as algorithms
    from ._tcs_stubs import _TcsBoolean as boolean
    from ._tcs_stubs import _TcsProofComplexity as proof_complexity
    from ._tcs_stubs import _TcsSpectralGraph as spectral_graph
else:
    from sys import modules as _modules

    from ._symrs import _tcs
    TcsLimits = _tcs.TcsLimits

    algebraic_complexity = _tcs.algebraic_complexity
    algorithms = _tcs.algorithms
    boolean = _tcs.boolean
    proof_complexity = _tcs.proof_complexity
    spectral_graph = _tcs.spectral_graph

    for _domain in (
        algebraic_complexity,
        algorithms,
        boolean,
        proof_complexity,
        spectral_graph,
    ):
        _modules[_domain.__name__] = _domain

__all__ = [
    "TcsLimits",
    "algebraic_complexity",
    "algorithms",
    "boolean",
    "proof_complexity",
    "spectral_graph",
]
