"""Symbolic and numerical condensed-matter physics.

The namespaces cover crystalline symmetry (``symmetry``), effective
Hamiltonians (``kp``), band invariants (``topology``), optical and Hall
response (``response``), and interacting lattices (``lattice``).

Exact complex coefficients use real scalars or ``(real, imaginary)``
pairs. Gaussian-rational results use pairs of ``fractions.Fraction``;
symbolic BdG entries may also contain ``Expr`` components. Numerical Bloch
matrices use Python complex numbers.

For general perturbative downfolding, see ``symrs.quantum.schrieffer_wolff``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._condmat_stubs import _CondmatKp as kp
    from ._condmat_stubs import _CondmatLattice as lattice
    from ._condmat_stubs import _CondmatResponse as response
    from ._condmat_stubs import _CondmatSymmetry as symmetry
    from ._condmat_stubs import _CondmatTopology as topology
else:
    from sys import modules as _modules

    from ._symrs import _condmat

    kp = _condmat.kp
    lattice = _condmat.lattice
    response = _condmat.response
    symmetry = _condmat.symmetry
    topology = _condmat.topology

    for _domain in (kp, lattice, response, symmetry, topology):
        _modules[_domain.__name__] = _domain

__all__ = ["kp", "lattice", "response", "symmetry", "topology"]
