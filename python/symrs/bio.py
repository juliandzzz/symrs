"""Exact symbolic tools for mathematical biology.

The five namespaces cover substitution models and tree likelihoods
(``phylogenetics``), allele-frequency models and coalescents (``popgen``),
kinetics and reaction models (``systems``), compartmental and ecological
dynamics (``epidemiology``), and polymers, cables, neural dynamics, and
ordered matchings (``biophysics``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._bio_stubs import _BioBiophysics as biophysics
    from ._bio_stubs import _BioEpidemiology as epidemiology
    from ._bio_stubs import _BioPhylogenetics as phylogenetics
    from ._bio_stubs import _BioPopgen as popgen
    from ._bio_stubs import _BioSystems as systems
else:
    from sys import modules as _modules

    from ._symrs import _bio

    biophysics = _bio.biophysics
    epidemiology = _bio.epidemiology
    phylogenetics = _bio.phylogenetics
    popgen = _bio.popgen
    systems = _bio.systems

    for _domain in (biophysics, epidemiology, phylogenetics, popgen, systems):
        _modules[_domain.__name__] = _domain

__all__ = ["biophysics", "epidemiology", "phylogenetics", "popgen", "systems"]
