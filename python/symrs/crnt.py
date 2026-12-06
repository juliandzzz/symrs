"""Exact mass-action reaction networks and chemical stoichiometry.

Analyze deficiency, conservation laws, equilibria, ACR, and bifurcation
regions; perform quasi-steady-state reduction in explicitly scaled variables;
or balance molecular formulas and find minimum net reaction pathways.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import _symrs

if TYPE_CHECKING:
    from ._domain_stubs import (
        AcrInvariant,
        AlgebraicAcrResult,
        BalancedEquation,
        BifurcationRegion,
        BifurcationWitness,
        DeficiencyAnalysis,
        FastSlowSystem,
        HurwitzAnalysis,
        LinkageClass,
        MolecularFormula,
        NetPathway,
        PathwayResult,
        PositiveSteadyState,
        PositiveSteadyStates,
        ReactionNetwork,
        ReducedSystem,
        ScaledConservationLaw,
        ShinarFeinbergCandidate,
        ShinarFeinbergCertificate,
        _SystemsModule,
        balance_equation,
        certify_algebraic_acr,
        certify_shinar_feinberg,
        minimum_net_pathway,
        multistationarity_region,
        positive_steady_states,
        saddle_node_region,
        shinar_feinberg_candidates,
        spectral_hopf_region,
    )

    _native: _SystemsModule = _symrs._crnt
else:
    _native = _symrs._crnt
    AcrInvariant = _native.AcrInvariant
    AlgebraicAcrResult = _native.AlgebraicAcrResult
    BalancedEquation = _native.BalancedEquation
    BifurcationRegion = _native.BifurcationRegion
    BifurcationWitness = _native.BifurcationWitness
    DeficiencyAnalysis = _native.DeficiencyAnalysis
    FastSlowSystem = _native.FastSlowSystem
    HurwitzAnalysis = _native.HurwitzAnalysis
    LinkageClass = _native.LinkageClass
    MolecularFormula = _native.MolecularFormula
    NetPathway = _native.NetPathway
    PathwayResult = _native.PathwayResult
    PositiveSteadyState = _native.PositiveSteadyState
    PositiveSteadyStates = _native.PositiveSteadyStates
    ReactionNetwork = _native.ReactionNetwork
    ReducedSystem = _native.ReducedSystem
    ScaledConservationLaw = _native.ScaledConservationLaw
    ShinarFeinbergCandidate = _native.ShinarFeinbergCandidate
    ShinarFeinbergCertificate = _native.ShinarFeinbergCertificate
    balance_equation = _native.balance_equation
    certify_algebraic_acr = _native.certify_algebraic_acr
    certify_shinar_feinberg = _native.certify_shinar_feinberg
    minimum_net_pathway = _native.minimum_net_pathway
    multistationarity_region = _native.multistationarity_region
    positive_steady_states = _native.positive_steady_states
    saddle_node_region = _native.saddle_node_region
    shinar_feinberg_candidates = _native.shinar_feinberg_candidates
    spectral_hopf_region = _native.spectral_hopf_region

__all__ = [
    "AcrInvariant",
    "AlgebraicAcrResult",
    "BalancedEquation",
    "BifurcationRegion",
    "BifurcationWitness",
    "DeficiencyAnalysis",
    "FastSlowSystem",
    "HurwitzAnalysis",
    "LinkageClass",
    "MolecularFormula",
    "NetPathway",
    "PathwayResult",
    "PositiveSteadyState",
    "PositiveSteadyStates",
    "ReactionNetwork",
    "ReducedSystem",
    "ScaledConservationLaw",
    "ShinarFeinbergCandidate",
    "ShinarFeinbergCertificate",
    "balance_equation",
    "certify_algebraic_acr",
    "certify_shinar_feinberg",
    "minimum_net_pathway",
    "multistationarity_region",
    "positive_steady_states",
    "saddle_node_region",
    "shinar_feinberg_candidates",
    "spectral_hopf_region",
]
