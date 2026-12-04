"""Exact algebraic number theory and modular arithmetic.

Work with maximal orders, p-adic balls, Galois groups, rational elliptic curves, and modular q-expansions. Bounded native routines report unsupported cases rather than returning an unproved result.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import _symrs

if TYPE_CHECKING:
    from ._ant_stubs import (
        ClassGroup,
        EllipticCurveQ,
        GaloisGroup,
        ModularFormSpace,
        MordellWeilResult,
        NumberField,
        NumberFieldElement,
        PadicNumber,
        PrimeDecomposition,
        QExpansion,
        Qp,
        RadicalFormula,
        SplittingField,
        TorsionSubgroup,
        UnitGroup,
        _AntModule,
    )

    _native: _AntModule = _symrs._ant
else:
    _native = _symrs._ant
    NumberField = _native.NumberField
    NumberFieldElement = _native.NumberFieldElement
    PrimeDecomposition = _native.PrimeDecomposition
    ClassGroup = _native.ClassGroup
    UnitGroup = _native.UnitGroup
    Qp = _native.Qp
    PadicNumber = _native.PadicNumber
    GaloisGroup = _native.GaloisGroup
    SplittingField = _native.SplittingField
    RadicalFormula = _native.RadicalFormula
    EllipticCurveQ = _native.EllipticCurveQ
    TorsionSubgroup = _native.TorsionSubgroup
    MordellWeilResult = _native.MordellWeilResult
    ModularFormSpace = _native.ModularFormSpace
    QExpansion = _native.QExpansion

galois_group = _native.galois_group
splitting_field = _native.splitting_field
radical_roots = _native.radical_roots
cyclotomic_radicals = _native.cyclotomic_radicals
eisenstein_series = _native.eisenstein_series
delta = _native.delta

__all__ = [
    "ClassGroup",
    "EllipticCurveQ",
    "GaloisGroup",
    "ModularFormSpace",
    "MordellWeilResult",
    "NumberField",
    "NumberFieldElement",
    "PadicNumber",
    "PrimeDecomposition",
    "QExpansion",
    "Qp",
    "RadicalFormula",
    "SplittingField",
    "TorsionSubgroup",
    "UnitGroup",
    "cyclotomic_radicals",
    "delta",
    "eisenstein_series",
    "galois_group",
    "radical_roots",
    "splitting_field",
]
