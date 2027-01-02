"""Symbolic tensor dimensions, exact contractions and automatic differentiation.

Axes are positive integers, dimension names, or polynomials of ``DimExpr``
objects. Derivative axes follow the output axes. ``TensorBindings`` realizes
the same immutable graph at different concrete sizes using row-major entries.

Examples
--------
>>> from symrs.tensor_ir import DimExpr, TensorBindings, TensorExpr
>>> n = DimExpr.named("n")
>>> x = TensorExpr.variable("x", [n])
>>> g = x.squared_norm().gradient(x)
>>> values = TensorBindings({"n": 2})
>>> values.bind(x, [3, 5])
>>> [str(e) for e in values.evaluate(g)]
['6', '10']
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._tensor_ir_stubs import (
        ContractionCost,
        DimExpr,
        PrimalCost,
        SvdPart,
        TensorBindings,
        TensorExpr,
    )
else:
    from ._symrs import _tensor_ir

    ContractionCost = _tensor_ir.ContractionCost
    DimExpr = _tensor_ir.DimExpr
    PrimalCost = _tensor_ir.PrimalCost
    SvdPart = _tensor_ir.SvdPart
    TensorBindings = _tensor_ir.TensorBindings
    TensorExpr = _tensor_ir.TensorExpr

__all__ = [
    "ContractionCost",
    "DimExpr",
    "PrimalCost",
    "SvdPart",
    "TensorBindings",
    "TensorExpr",
]
