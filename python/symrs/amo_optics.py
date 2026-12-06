"""Exact symbolic tools for quantum optics, AMO physics, and classical optics.

Use ``qoptics`` for phase space and cavity dynamics, ``amo`` for atomic
angular momentum and molecular orbitals, and ``optics`` for classical
wave, polarization, and paraxial optics. The ``manybody``, ``vibrational``,
and ``molgraph`` namespaces cover electronic structure, normal modes and
kinetics, and molecular graph symmetry and Hückel theory, respectively.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._amo_optics_stubs import _AmoOpticsAmo as amo
    from ._amo_optics_stubs import _AmoOpticsManybody as manybody
    from ._amo_optics_stubs import _AmoOpticsMolgraph as molgraph
    from ._amo_optics_stubs import _AmoOpticsOptics as optics
    from ._amo_optics_stubs import _AmoOpticsQoptics as qoptics
    from ._amo_optics_stubs import _AmoOpticsVibrational as vibrational
else:
    from sys import modules as _modules

    from ._symrs import _amo_optics

    amo = _amo_optics.amo
    manybody = _amo_optics.manybody
    molgraph = _amo_optics.molgraph
    optics = _amo_optics.optics
    qoptics = _amo_optics.qoptics
    vibrational = _amo_optics.vibrational

    for _domain in (amo, manybody, molgraph, optics, qoptics, vibrational):
        _modules[_domain.__name__] = _domain

__all__ = ["amo", "manybody", "molgraph", "optics", "qoptics", "vibrational"]
