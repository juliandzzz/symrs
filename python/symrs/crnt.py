"""Chemical Reaction Network Theory (CRNT) and mass-action kinetics.

Build mass-action reaction networks with ``ReactionNetwork`` to compute
stoichiometric subspaces, conservation laws, Feinberg deficiency
(``DeficiencyAnalysis``), minimal siphons, boundary steady states, and
Hurwitz / Hopf stability diagnostics (``HurwitzAnalysis``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import _symrs

if TYPE_CHECKING:
    from ._domain_stubs import (
        DeficiencyAnalysis,
        HurwitzAnalysis,
        ReactionNetwork,
        _SystemsModule,
    )

    _native: _SystemsModule = _symrs._crnt
else:
    _native = _symrs._crnt
    ReactionNetwork = _native.ReactionNetwork
    DeficiencyAnalysis = _native.DeficiencyAnalysis
    HurwitzAnalysis = _native.HurwitzAnalysis

__all__ = ["DeficiencyAnalysis", "HurwitzAnalysis", "ReactionNetwork"]
