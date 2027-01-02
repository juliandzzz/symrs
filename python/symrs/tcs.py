"""Exact symbolic tools for theoretical computer science and algorithm analysis.

The namespaces cover Boolean cube Fourier/query analysis (``boolean``),
algebraic complexity and bilinear tensor identities (``algebraic_complexity``),
algebraic/semialgebraic/discrete proof systems (``proof_complexity``),
recurrence asymptotics, factor-revealing LPs and probabilistic bounds (``algorithms``),
and spectral graph theory, Ihara zeta and Tutte polynomials (``spectral_graph``).
Structural graph certificates, matroid computations, and interactive
proofs are in ``graph``, ``matroid``, and ``interactive``, respectively.
Weighted tensor bounds and metric certificates are in ``spectral_geom``.
Nullstellensatz search results can be independently replayed through
``symrs.verify`` and exported to Lean 4, Coq, and Isabelle/HOL.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._tcs_stubs import TcsLimits as TcsLimits
    from ._tcs_stubs import _TcsAlgebraicComplexity as algebraic_complexity
    from ._tcs_stubs import _TcsAlgorithms as algorithms
    from ._tcs_stubs import _TcsBoolean as boolean
    from ._tcs_stubs import _TcsGraph as graph
    from ._tcs_stubs import _TcsInteractive as interactive
    from ._tcs_stubs import _TcsMatroid as matroid
    from ._tcs_stubs import _TcsProofComplexity as proof_complexity
    from ._tcs_stubs import _TcsSpectralGeom as spectral_geom
    from ._tcs_stubs import _TcsSpectralGraph as spectral_graph
else:
    from sys import modules as _modules

    from ._symrs import _tcs
    TcsLimits = _tcs.TcsLimits

    algebraic_complexity = _tcs.algebraic_complexity
    algorithms = _tcs.algorithms
    boolean = _tcs.boolean
    proof_complexity = _tcs.proof_complexity
    spectral_geom = _tcs.spectral_geom
    spectral_graph = _tcs.spectral_graph

    graph = _tcs.graph
    interactive = _tcs.interactive
    matroid = _tcs.matroid

    for _domain in (
        algebraic_complexity,
        algorithms,
        boolean,
        graph,
        interactive,
        matroid,
        proof_complexity,
        spectral_geom,
        spectral_graph,
    ):
        _modules[_domain.__name__] = _domain

__all__ = [
    "TcsLimits",
    "algebraic_complexity",
    "algorithms",
    "boolean",
    "graph",
    "interactive",
    "matroid",
    "proof_complexity",
    "spectral_geom",
    "spectral_graph",
]
