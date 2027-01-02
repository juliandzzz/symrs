"""Symbolic and numerical perturbation theory in gravity.

``bhpt`` covers black-hole perturbations and tidal response, ``pn_eft``
covers compact-binary dynamics and radiation, and ``cosmology`` covers
FLRW perturbations, primordial correlators and large-scale structure.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._gravity_stubs import _GravityBhpt as bhpt
    from ._gravity_stubs import _GravityCosmology as cosmology
    from ._gravity_stubs import _GravityPnEft as pn_eft
else:
    from sys import modules as _modules

    from ._symrs import _gravity

    bhpt = _gravity.bhpt
    cosmology = _gravity.cosmology
    pn_eft = _gravity.pn_eft

    for _domain in (bhpt, cosmology, pn_eft):
        _modules[_domain.__name__] = _domain

__all__ = ["bhpt", "cosmology", "pn_eft"]
