"""Symbolic analog circuit analysis via Modified Nodal Analysis (MNA).

Assemble linear RLC / op-amp / controlled-source networks with ``Netlist``,
``Component``, and ``Probe`` to derive exact Laplace-domain transfer
functions, impedance, and Bode sensitivity. Capacitors and inductors accept
unilateral initial conditions, and ``Netlist.solve`` rejects readings that a
singular MNA system leaves undetermined.
Use ``Circuit.from_spice`` to import linear SPICE decks with named nodes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import _symrs

if TYPE_CHECKING:
    from ._domain_stubs import Component, Netlist, Probe, SpiceNetlist, _SystemsModule

    _native: _SystemsModule = _symrs._circuits
else:
    _native = _symrs._circuits
    Component = _native.Component
    Probe = _native.Probe
    Netlist = _native.Netlist
    SpiceNetlist = _native.SpiceNetlist

Circuit = Netlist

__all__ = ["Circuit", "Component", "Netlist", "Probe", "SpiceNetlist"]
