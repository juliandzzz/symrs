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

Local symplectic and Poisson structures, contact forms, and non-Abelian
gauge connections use the same chart and exterior-calculus objects.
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
    from ._domain_stubs import (
        ChartMap as ChartMap,
    )
    from ._domain_stubs import (
        ContactForm as ContactForm,
    )
    from ._domain_stubs import (
        GaugeConnection as GaugeConnection,
    )
    from ._domain_stubs import (
        GaugeTransform as GaugeTransform,
    )
    from ._domain_stubs import (
        LocalReduction as LocalReduction,
    )
    from ._domain_stubs import (
        MatrixForm as MatrixForm,
    )
    from ._domain_stubs import (
        MomentMap as MomentMap,
    )
    from ._domain_stubs import (
        PoissonBivector as PoissonBivector,
    )
    from ._domain_stubs import (
        SymplecticForm as SymplecticForm,
    )
    from ._domain_stubs import (
        jacobi_equations as jacobi_equations,
    )
    from ._domain_stubs import (
        maurer_cartan_form as maurer_cartan_form,
    )
    from ._domain_stubs import (
        maurer_cartan_residual as maurer_cartan_residual,
    )
    from ._domain_stubs import (
        parallel_transport_equations as parallel_transport_equations,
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

    ChartMap = _impl.ChartMap
    ContactForm = _impl.ContactForm
    GaugeConnection = _impl.GaugeConnection
    GaugeTransform = _impl.GaugeTransform
    LocalReduction = _impl.LocalReduction
    MatrixForm = _impl.MatrixForm
    MomentMap = _impl.MomentMap
    PoissonBivector = _impl.PoissonBivector
    SymplecticForm = _impl.SymplecticForm
    jacobi_equations = _impl.jacobi_equations
    maurer_cartan_form = _impl.maurer_cartan_form
    maurer_cartan_residual = _impl.maurer_cartan_residual
    parallel_transport_equations = _impl.parallel_transport_equations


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
    "ChartMap",
    "Connection",
    "ContactForm",
    "CoordinateTensor",
    "Curvature",
    "DifferentialForm",
    "GaugeConnection",
    "GaugeTransform",
    "LocalReduction",
    "MatrixForm",
    "MetricTensor",
    "MomentMap",
    "NullTetrad",
    "OrthonormalFrame",
    "PetrovType",
    "PoissonBivector",
    "SymplecticForm",
    "WeylScalars",
    "brans_dicke",
    "covariant_divergence",
    "einstein_hilbert",
    "f_r",
    "geodesic_equations",
    "is_conformal_killing_vector",
    "is_killing_vector",
    "jacobi_equations",
    "killing_conserved_quantity",
    "killing_equations",
    "maurer_cartan_form",
    "maurer_cartan_residual",
    "parallel_transport_equations",
]
