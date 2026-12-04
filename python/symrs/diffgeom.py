"""Exact differential geometry and exterior calculus on coordinate charts.

A ``Chart`` fixes the order and orientation of the coordinate axes.
``MetricTensor`` computes connections and curvature for coordinate metrics,
while ``DifferentialForm`` implements exterior calculus in the coordinate
basis. The module also provides Newman-Penrose classification, metric
symmetries, ADM data, and vacuum field equations. For coordinate-free
abstract-index tensor algebra and canonicalization, use `symrs.tensor`.

Examples
--------
>>> from symrs.diffgeom import Chart, MetricTensor
>>> chart = Chart(["x", "y"])
>>> metric = MetricTensor(chart, [[1, 0], [0, 1]])
>>> metric.curvature().riemann.is_zero()
True
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import _symrs

if TYPE_CHECKING:
    from ._domain_stubs import (
        AdmDecomposition,
        BransDickeEquations,
        Chart,
        Connection,
        CoordinateTensor,
        Curvature,
        DifferentialForm,
        MetricTensor,
        NullTetrad,
        OrthonormalFrame,
        PetrovType,
        WeylScalars,
        _DiffgeomModule,
    )

    _impl: _DiffgeomModule = _symrs._diffgeom
else:
    _impl = _symrs._diffgeom
    AdmDecomposition = _impl.AdmDecomposition
    BransDickeEquations = _impl.BransDickeEquations
    Chart = _impl.Chart
    Connection = _impl.Connection
    CoordinateTensor = _impl.CoordinateTensor
    Curvature = _impl.Curvature
    DifferentialForm = _impl.DifferentialForm
    MetricTensor = _impl.MetricTensor
    NullTetrad = _impl.NullTetrad
    OrthonormalFrame = _impl.OrthonormalFrame
    PetrovType = _impl.PetrovType
    WeylScalars = _impl.WeylScalars

brans_dicke = _impl.brans_dicke
covariant_divergence = _impl.covariant_divergence
einstein_hilbert = _impl.einstein_hilbert
f_r = _impl.f_r
geodesic_equations = _impl.geodesic_equations
is_conformal_killing_vector = _impl.is_conformal_killing_vector
is_killing_vector = _impl.is_killing_vector
killing_conserved_quantity = _impl.killing_conserved_quantity
killing_equations = _impl.killing_equations

__all__ = [
    "AdmDecomposition",
    "BransDickeEquations",
    "Chart",
    "Connection",
    "CoordinateTensor",
    "Curvature",
    "DifferentialForm",
    "MetricTensor",
    "NullTetrad",
    "OrthonormalFrame",
    "PetrovType",
    "WeylScalars",
    "brans_dicke",
    "covariant_divergence",
    "einstein_hilbert",
    "f_r",
    "geodesic_equations",
    "is_conformal_killing_vector",
    "is_killing_vector",
    "killing_conserved_quantity",
    "killing_equations",
]
