"""Exact symbolic tools for machine learning.

The namespaces cover matrix and tensor calculus, scaling laws, random matrices,
optimization, reinforcement learning, causal inference, generative models,
information geometry, and equivariance.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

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
else:
    from sys import modules as _modules

    from ._symrs import _ml

    causal = _ml.causal
    equivariance = _ml.equivariance
    generative = _ml.generative
    info_geom = _ml.info_geom
    matrix_calc = _ml.matrix_calc
    optim = _ml.optim
    rl = _ml.rl
    rmt = _ml.rmt
    scaling = _ml.scaling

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
    ):
        _modules[_domain.__name__] = _domain

__all__ = [
    "causal",
    "equivariance",
    "generative",
    "info_geom",
    "matrix_calc",
    "optim",
    "rl",
    "rmt",
    "scaling",
]
