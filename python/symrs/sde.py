"""Symbolic stochastic calculus and diffusion simulation.

Build symbolic diffusion systems with ``SdeSystem``, convert between Itô and
Stratonovich forms, and derive diffusion PDEs and closed moment ODEs. Use
Malliavin variations and sensitivity weights to study derivatives, and compile
a ``SymbolicStep`` into a ``FeynmanKacKernel`` to simulate terminal payoffs or
generate standalone Rust or C99 kernels.
Exact polygonal path signatures and zero-Taylor SPDE renormalization use
``PathSignature``, ``RegularityTree`` and ``RegularityStructure``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import _symrs

if TYPE_CHECKING:
    from ._domain_stubs import (
        BelDeltaWeight,
        FeynmanKacKernel,
        MalliavinVariation,
        MomentSystem,
        SdePde,
        SdeScheme,
        SdeSystem,
        SymbolicStep,
        TerminalPayoff,
        TerminalWeight,
        _SystemsModule,
    )
    from ._stats_sde_ext_stubs import PathSignature, RegularityStructure, RegularityTree

    _native: _SystemsModule = _symrs._sde
else:
    _native = _symrs._sde
    BelDeltaWeight = _native.BelDeltaWeight
    FeynmanKacKernel = _native.FeynmanKacKernel
    MalliavinVariation = _native.MalliavinVariation
    MomentSystem = _native.MomentSystem
    PathSignature = _native.PathSignature
    RegularityStructure = _native.RegularityStructure
    RegularityTree = _native.RegularityTree
    SdePde = _native.SdePde
    SdeScheme = _native.SdeScheme
    SdeSystem = _native.SdeSystem
    SymbolicStep = _native.SymbolicStep
    TerminalPayoff = _native.TerminalPayoff
    TerminalWeight = _native.TerminalWeight

bel_delta_weight = _native.bel_delta_weight
gbm_vega_weight = _native.gbm_vega_weight
malliavin_variation = _native.malliavin_variation

__all__ = [
    "BelDeltaWeight",
    "FeynmanKacKernel",
    "MalliavinVariation",
    "MomentSystem",
    "PathSignature",
    "RegularityStructure",
    "RegularityTree",
    "SdePde",
    "SdeScheme",
    "SdeSystem",
    "SymbolicStep",
    "TerminalPayoff",
    "TerminalWeight",
    "bel_delta_weight",
    "gbm_vega_weight",
    "malliavin_variation",
]
