"""Exact tools for equilibrium and nonequilibrium statistical mechanics.

The namespaces cover quantum lattice models and 2D Ising thermodynamics
(``integrable``), critical phenomena (``rg``), and stochastic thermodynamics
and response (``noneq``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._statmech_stubs import _StatmechIntegrable as integrable
    from ._statmech_stubs import _StatmechNoneq as noneq
    from ._statmech_stubs import _StatmechRg as rg
else:
    from sys import modules as _modules

    from ._symrs import _statmech

    integrable = _statmech.integrable
    noneq = _statmech.noneq
    rg = _statmech.rg

    for _domain in (integrable, noneq, rg):
        _modules[_domain.__name__] = _domain

__all__ = ["integrable", "noneq", "rg"]
