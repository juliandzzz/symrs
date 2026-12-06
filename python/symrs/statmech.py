"""Exact tools for equilibrium and nonequilibrium statistical mechanics.

The namespaces cover quantum lattice models and 2D Ising thermodynamics
(``integrable``), critical phenomena (``rg``), stochastic thermodynamics and
response (``noneq``), and chemical thermodynamics and phase equilibrium
(``thermodynamics``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._symrs import _statmech

if TYPE_CHECKING:
    from ._statmech_stubs import _StatmechIntegrable as integrable
    from ._statmech_stubs import _StatmechModule
    from ._statmech_stubs import _StatmechNoneq as noneq
    from ._statmech_stubs import _StatmechRg as rg
    from ._statmech_stubs import _StatmechThermodynamics as thermodynamics

    _native: _StatmechModule = _statmech
else:
    from sys import modules as _modules

    _native = _statmech
    integrable = _native.integrable
    noneq = _native.noneq
    rg = _native.rg
    thermodynamics = _native.thermodynamics

    for _domain in (integrable, noneq, rg, thermodynamics):
        _modules[_domain.__name__] = _domain

__all__ = ["integrable", "noneq", "rg", "thermodynamics"]
