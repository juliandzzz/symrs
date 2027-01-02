"""Exact symbolic tools for machine learning.

The namespaces cover matrix and tensor calculus, scaling laws, random matrices,
optimization, reinforcement learning, causal inference, generative models,
information geometry, and equivariance.

Use ``MatrixSymbol`` and ``matrix_calc`` for typed noncommutative algebra,
and ``spectral_calculus`` for derivatives of singular-value maps.

Use ``batched_attention``, ``categorical_cross_entropy`` and ``residual_mlp``
with ``symrs.tensor_ir.TensorExpr`` for dimension-free neural objectives.
Use ``causal.identify(..., given=...)`` for conditional interventional queries.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._symrs import _ml

if TYPE_CHECKING:
    from ._ml_stubs import _MlCausal as causal
    from ._ml_stubs import _MlEquivariance as equivariance
    from ._ml_stubs import _MlGenerative as generative
    from ._ml_stubs import _MlInfoGeom as info_geom
    from ._ml_stubs import _MlMatrixCalc as matrix_calc
    from ._ml_stubs import _MlOptim as optim
    from ._ml_stubs import _MlRl as rl
    from ._ml_stubs import _MlRmt as rmt
    from ._ml_stubs import _MlScaling as scaling
    from ._ml_stubs import _MlSpectralCalculus as spectral_calculus
else:
    from sys import modules as _modules

    causal = _ml.causal
    equivariance = _ml.equivariance
    generative = _ml.generative
    info_geom = _ml.info_geom
    matrix_calc = _ml.matrix_calc
    optim = _ml.optim
    rl = _ml.rl
    rmt = _ml.rmt
    scaling = _ml.scaling
    spectral_calculus = _ml.spectral_calculus

    for _domain in (
        causal,
        equivariance,
        generative,
        info_geom,
        matrix_calc,
        optim,
        rl,
        rmt,
        scaling,
        spectral_calculus,
    ):
        _modules[_domain.__name__] = _domain

BlockMatrix = matrix_calc.BlockMatrix
D = matrix_calc.D
MatrixExpr = matrix_calc.MatrixExpr
MatrixRelation = matrix_calc.MatrixRelation
MatrixSymbol = matrix_calc.MatrixSymbol
batched_attention = _ml.batched_attention
categorical_cross_entropy = _ml.categorical_cross_entropy
dims = matrix_calc.dims
find_matrix_witness = matrix_calc.find_matrix_witness
residual_mlp = _ml.residual_mlp


__all__ = [
    "BlockMatrix",
    "D",
    "MatrixExpr",
    "MatrixRelation",
    "MatrixSymbol",
    "batched_attention",
    "categorical_cross_entropy",
    "causal",
    "dims",
    "equivariance",
    "find_matrix_witness",
    "generative",
    "info_geom",
    "matrix_calc",
    "optim",
    "residual_mlp",
    "rl",
    "rmt",
    "scaling",
    "spectral_calculus",
]
