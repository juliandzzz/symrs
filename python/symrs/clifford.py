"""Exact Clifford algebra, including projective and conformal models of 3D space.

In a blade mask, bit ``i`` denotes the zero-based basis vector ``i``; mask
zero denotes a scalar. Coefficients accept SymRS expressions, strings, or
exact Python numbers and are returned as SymRS expressions. The ``*``
operator is the geometric product; use ``scale`` for scalar multiplication.

``rotor(angle)`` normalizes a simple plane; ``bivector_exp(scale)`` instead
exponentiates a sum of disjoint basis planes without normalization.

Examples
--------
>>> from symrs.clifford import Cga3d
>>> point = Cga3d.point((1, 0, 0))
>>> unit_sphere = Cga3d.sphere((0, 0, 0), 1)
>>> point.scalar_product(unit_sphere) == 0
True
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import _symrs

if TYPE_CHECKING:
    from ._domain_stubs import (
        Cga3d,
        MetricSignature,
        Multivector,
        Pga3d,
        _CliffordModule,
    )

    _impl: _CliffordModule = _symrs._clifford
else:
    _impl = _symrs._clifford
    Cga3d = _impl.Cga3d
    MetricSignature = _impl.MetricSignature
    Multivector = _impl.Multivector
    Pga3d = _impl.Pga3d


__all__ = ["Cga3d", "MetricSignature", "Multivector", "Pga3d"]
