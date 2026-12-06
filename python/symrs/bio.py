"""Exact symbolic tools for mathematical biology.

The namespaces cover substitution models and tree likelihoods
(``phylogenetics``), allele-frequency models and coalescents (``popgen``),
kinetics and reaction models (``systems``), compartmental and ecological
dynamics (``epidemiology``), polymers, cables, neural dynamics, and ordered
matchings (``biophysics``), and drug disposition, dosing, and receptor
binding (``pharmacology``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import _symrs

if TYPE_CHECKING:
    from ._bio_stubs import _BioBiophysics as biophysics
    from ._bio_stubs import _BioEpidemiology as epidemiology
    from ._bio_stubs import _BioModule
    from ._bio_stubs import _BioPharmacology as pharmacology
    from ._bio_stubs import _BioPhylogenetics as phylogenetics
    from ._bio_stubs import _BioPopgen as popgen
    from ._bio_stubs import _BioSystems as systems

    _native: _BioModule = _symrs._bio
else:
    from sys import modules as _modules

    _native = _symrs._bio
    biophysics = _native.biophysics
    epidemiology = _native.epidemiology
    pharmacology = _native.pharmacology
    phylogenetics = _native.phylogenetics
    popgen = _native.popgen
    systems = _native.systems

    for _domain in (biophysics, epidemiology, pharmacology, phylogenetics, popgen, systems):
        _modules[_domain.__name__] = _domain

__all__ = ["biophysics", "epidemiology", "pharmacology", "phylogenetics", "popgen", "systems"]
