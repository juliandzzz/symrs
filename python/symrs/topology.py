"""Computational algebraic topology with exact coefficient arithmetic.

Construct simplicial or CW complexes, compute homology and cup products, analyze filtered complexes, or work with chain maps, derived functors, and spectral sequences.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import _symrs

if TYPE_CHECKING:
    from ._topology_stubs import (
        CellularChains,
        ChainComplex,
        CohomologyRing,
        CWComplex,
        DiscreteMorseResult,
        DoubleComplex,
        ExtTorResult,
        Filtration,
        FundamentalGroup,
        HomologyGroup,
        PersistentHomology,
        SimplicialComplex,
        SpectralSequence,
        _TopologyModule,
    )

    _native: _TopologyModule = _symrs._topology
else:
    _native = _symrs._topology
    SimplicialComplex = _native.SimplicialComplex
    CellularChains = _native.CellularChains
    CWComplex = _native.CWComplex
    HomologyGroup = _native.HomologyGroup
    CohomologyRing = _native.CohomologyRing
    Filtration = _native.Filtration
    PersistentHomology = _native.PersistentHomology
    FundamentalGroup = _native.FundamentalGroup
    DiscreteMorseResult = _native.DiscreteMorseResult
    ChainComplex = _native.ChainComplex
    ExtTorResult = _native.ExtTorResult
    DoubleComplex = _native.DoubleComplex
    SpectralSequence = _native.SpectralSequence

integer_homology = _native.integer_homology
integer_cohomology = _native.integer_cohomology
field_homology = _native.field_homology
field_cohomology = _native.field_cohomology
integer_cohomology_ring = _native.integer_cohomology_ring
field_cohomology_ring = _native.field_cohomology_ring
persistent_homology = _native.persistent_homology
fundamental_group = _native.fundamental_group
van_kampen = _native.van_kampen
simplicial_van_kampen = _native.simplicial_van_kampen
ext = _native.ext
tor = _native.tor
ext_polynomial = _native.ext_polynomial
tor_polynomial = _native.tor_polynomial

__all__ = [
    "CWComplex",
    "CellularChains",
    "ChainComplex",
    "CohomologyRing",
    "DiscreteMorseResult",
    "DoubleComplex",
    "ExtTorResult",
    "Filtration",
    "FundamentalGroup",
    "HomologyGroup",
    "PersistentHomology",
    "SimplicialComplex",
    "SpectralSequence",
    "ext",
    "ext_polynomial",
    "field_cohomology",
    "field_cohomology_ring",
    "field_homology",
    "fundamental_group",
    "integer_cohomology",
    "integer_cohomology_ring",
    "integer_homology",
    "persistent_homology",
    "simplicial_van_kampen",
    "tor",
    "tor_polynomial",
    "van_kampen",
]
