"""Symbolic continuum equations and exact constitutive models.

The four namespaces cover hydrodynamics and MHD (``fluids``),
wave propagation and kinetic dispersion (``plasma``), integrable evolution
equations (``integrable_pde``), and linear elasticity (``elasticity``).

Exact scalar arguments accept integers, fractions, and expressions. String
arguments use the same expression grammar as :func:`symrs.parse`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._continuum_stubs import _ContinuumElasticity as elasticity
    from ._continuum_stubs import _ContinuumFluids as fluids
    from ._continuum_stubs import _ContinuumIntegrablePde as integrable_pde
    from ._continuum_stubs import _ContinuumPlasma as plasma
else:
    from sys import modules as _modules

    from ._symrs import _continuum

    elasticity = _continuum.elasticity
    fluids = _continuum.fluids
    integrable_pde = _continuum.integrable_pde
    plasma = _continuum.plasma

    for _domain in (elasticity, fluids, integrable_pde, plasma):
        _modules[_domain.__name__] = _domain

__all__ = ["elasticity", "fluids", "integrable_pde", "plasma"]
