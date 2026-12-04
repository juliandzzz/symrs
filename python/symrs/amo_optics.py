"""Exact symbolic tools for quantum optics, AMO physics, and classical optics.

The three namespaces cover phase-space quantum optics and cavity dynamics
(``qoptics``), atomic angular momentum and molecular orbitals (``amo``), and
classical wave, polarization, and paraxial optics (``optics``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._amo_optics_stubs import _AmoOpticsAmo as amo
    from ._amo_optics_stubs import _AmoOpticsOptics as optics
    from ._amo_optics_stubs import _AmoOpticsQoptics as qoptics
else:
    from sys import modules as _modules

    from ._symrs import _amo_optics

    amo = _amo_optics.amo
    optics = _amo_optics.optics
    qoptics = _amo_optics.qoptics

    for _domain in (amo, optics, qoptics):
        _modules[_domain.__name__] = _domain

__all__ = ["amo", "optics", "qoptics"]
