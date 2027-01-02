"""Computational algebraic topology with exact coefficient arithmetic.

Construct simplicial or CW complexes, compute homology and cup products, analyze filtered complexes, or work with chain maps, derived functors, and spectral sequences.
Compute link polynomials and Khovanov homology, or work in the Steenrod algebra and compute Adams Ext.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import _symrs

if TYPE_CHECKING:
    from ._topology_stubs import (
        AdamsResolution,
        BraidWord,
        CellularChains,
        ChainComplex,
        CohomologyRing,
        CWComplex,
        DeltaComplex,
        DiscreteMorseResult,
        DoubleComplex,
        ExactFiltration,
        ExactPersistentHomology,
        ExtTorResult,
        Filtration,
        FundamentalGroup,
        HomologyGroup,
        KhovanovComplex,
        LinkDiagram,
        Mod2Adem,
        Mod2Milnor,
        OddAdem,
        PersistentHomology,
        SimplicialComplex,
        SpectralSequence,
        _TopologyModule,
    )

    _native: _TopologyModule = _symrs._topology
else:
    _native = _symrs._topology
    SimplicialComplex = _native.SimplicialComplex
    DeltaComplex = _native.DeltaComplex
    CellularChains = _native.CellularChains
    CWComplex = _native.CWComplex
    HomologyGroup = _native.HomologyGroup
    CohomologyRing = _native.CohomologyRing
    Filtration = _native.Filtration
    ExactFiltration = _native.ExactFiltration
    ExactPersistentHomology = _native.ExactPersistentHomology
    PersistentHomology = _native.PersistentHomology
    FundamentalGroup = _native.FundamentalGroup
    DiscreteMorseResult = _native.DiscreteMorseResult
    ChainComplex = _native.ChainComplex
    ExtTorResult = _native.ExtTorResult
    DoubleComplex = _native.DoubleComplex
    SpectralSequence = _native.SpectralSequence
    AdamsResolution = _native.AdamsResolution
    BraidWord = _native.BraidWord
    KhovanovComplex = _native.KhovanovComplex
    LinkDiagram = _native.LinkDiagram
    Mod2Adem = _native.Mod2Adem
    Mod2Milnor = _native.Mod2Milnor
    OddAdem = _native.OddAdem

integer_homology = _native.integer_homology
relative_homology = _native.relative_homology
cyclic_homology = _native.cyclic_homology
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

adams_ext = _native.adams_ext
alexander_conway_polynomial = _native.alexander_conway_polynomial
homfly_pt_polynomial = _native.homfly_pt_polynomial
jones_polynomial = _native.jones_polynomial
kauffman_bracket = _native.kauffman_bracket
khovanov_homology = _native.khovanov_homology

__all__ = [
    "AdamsResolution",
    "BraidWord",
    "CWComplex",
    "CellularChains",
    "ChainComplex",
    "CohomologyRing",
    "DeltaComplex",
    "DiscreteMorseResult",
    "DoubleComplex",
    "ExactFiltration",
    "ExactPersistentHomology",
    "ExtTorResult",
    "Filtration",
    "FundamentalGroup",
    "HomologyGroup",
    "KhovanovComplex",
    "LinkDiagram",
    "Mod2Adem",
    "Mod2Milnor",
    "OddAdem",
    "PersistentHomology",
    "SimplicialComplex",
    "SpectralSequence",
    "adams_ext",
    "alexander_conway_polynomial",
    "cyclic_homology",
    "ext",
    "ext_polynomial",
    "field_cohomology",
    "field_cohomology_ring",
    "field_homology",
    "fundamental_group",
    "homfly_pt_polynomial",
    "integer_cohomology",
    "integer_cohomology_ring",
    "integer_homology",
    "jones_polynomial",
    "kauffman_bracket",
    "khovanov_homology",
    "persistent_homology",
    "relative_homology",
    "simplicial_van_kampen",
    "tor",
    "tor_polynomial",
    "van_kampen",
]
