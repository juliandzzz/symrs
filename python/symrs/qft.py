"""Exact tools for quantum field theory.

The four namespaces cover EFT operator counting (``hilbert``), Grassmann
polynomials and component actions (``superspace``), periods and instantons
(``seiberg_witten``), and Haar integrals and Wilson loops (``lattice``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._qft_stubs import _QftHilbert as hilbert
    from ._qft_stubs import _QftLattice as lattice
    from ._qft_stubs import _QftSeibergWitten as seiberg_witten
    from ._qft_stubs import _QftSuperspace as superspace
else:
    from sys import modules as _modules

    from ._symrs import _qft

    hilbert = _qft.hilbert
    lattice = _qft.lattice
    seiberg_witten = _qft.seiberg_witten
    superspace = _qft.superspace

    for _domain in (hilbert, lattice, seiberg_witten, superspace):
        _modules[_domain.__name__] = _domain

__all__ = ["hilbert", "lattice", "seiberg_witten", "superspace"]
