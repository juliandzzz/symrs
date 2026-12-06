"""Exact symbolic tools for string theory and conformal field theory.

The six namespaces cover worldsheet operator products and BRST (``cft``),
amplitudes and modular forms (``amplitudes``), spinors and dualities (``sugra``),
Calabi-Yau geometry (``geometry``), Green-Schwarz cancellation (``anomaly``),
and conformal blocks and holography (``bootstrap``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._string_stubs import _StringAmplitudes as amplitudes
    from ._string_stubs import _StringAnomaly as anomaly
    from ._string_stubs import _StringBootstrap as bootstrap
    from ._string_stubs import _StringCft as cft
    from ._string_stubs import _StringGeometry as geometry
    from ._string_stubs import _StringSugra as sugra
else:
    from sys import modules as _modules

    from ._symrs import _string

    amplitudes = _string.amplitudes
    anomaly = _string.anomaly
    bootstrap = _string.bootstrap
    cft = _string.cft
    geometry = _string.geometry
    sugra = _string.sugra

    for _domain in (amplitudes, anomaly, bootstrap, cft, geometry, sugra):
        _modules[_domain.__name__] = _domain

__all__ = ["amplitudes", "anomaly", "bootstrap", "cft", "geometry", "sugra"]
