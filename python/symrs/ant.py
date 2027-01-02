"""Exact algebraic number theory and modular arithmetic.

Work with number fields, p-adic balls, Galois groups, elliptic and
hyperelliptic curves, modular forms and symbols, class fields, and exact
Diophantine equations. Bounded native routines report unsupported cases
rather than returning an unproved result.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import _symrs

if TYPE_CHECKING:
    from ._ant_stubs import (
        AnalyticRankReport,
        BsdReport,
        ClassGroup,
        EllipticCurveQ,
        GaloisGroup,
        HyperellipticCurve,
        KedlayaZeta,
        LFunctionResult,
        ModularFormSpace,
        ModularSymbols,
        MordellWeilBasis,
        MordellWeilResult,
        NewformComponent,
        NumberField,
        NumberFieldElement,
        PadicNumber,
        PrimeDecomposition,
        QExpansion,
        Qp,
        RadicalFormula,
        RayClassGroup,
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
    AnalyticRankReport = _native.AnalyticRankReport
    BsdReport = _native.BsdReport
    LFunctionResult = _native.LFunctionResult
    MordellWeilBasis = _native.MordellWeilBasis
    ModularFormSpace = _native.ModularFormSpace
    QExpansion = _native.QExpansion
    HyperellipticCurve = _native.HyperellipticCurve
    KedlayaZeta = _native.KedlayaZeta
    ModularSymbols = _native.ModularSymbols
    NewformComponent = _native.NewformComponent
    RayClassGroup = _native.RayClassGroup

galois_group = _native.galois_group
splitting_field = _native.splitting_field
radical_roots = _native.radical_roots
cyclotomic_radicals = _native.cyclotomic_radicals
eisenstein_series = _native.eisenstein_series
delta = _native.delta
hilbert_class_polynomial = _native.hilbert_class_polynomial
kedlaya_point_count = _native.kedlaya_point_count
kedlaya_zeta = _native.kedlaya_zeta
solve_s_unit = _native.solve_s_unit
solve_thue = _native.solve_thue

__all__ = [
    "AnalyticRankReport",
    "BsdReport",
    "ClassGroup",
    "EllipticCurveQ",
    "GaloisGroup",
    "HyperellipticCurve",
    "KedlayaZeta",
    "LFunctionResult",
    "ModularFormSpace",
    "ModularSymbols",
    "MordellWeilBasis",
    "MordellWeilResult",
    "NewformComponent",
    "NumberField",
    "NumberFieldElement",
    "PadicNumber",
    "PrimeDecomposition",
    "QExpansion",
    "Qp",
    "RadicalFormula",
    "RayClassGroup",
    "SplittingField",
    "TorsionSubgroup",
    "UnitGroup",
    "cyclotomic_radicals",
    "delta",
    "eisenstein_series",
    "galois_group",
    "hilbert_class_polynomial",
    "kedlaya_point_count",
    "kedlaya_zeta",
    "radical_roots",
    "solve_s_unit",
    "solve_thue",
    "splitting_field",
]
