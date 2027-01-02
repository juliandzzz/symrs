"""Symbolic high-energy physics and numerical integrals.

Compute Dirac, Lorentz, color, and spinor-helicity expressions, generate
scattering diagrams, and integrate cross sections over phase space. For loop
integrals, reduce integral families to masters and evaluate them using
differential equations, hyperlogarithms, or sector decomposition.

Positive geometry and twisted intersection pairings provide exact
algebraic tools for amplitude calculations.

The scalar graph Hopf algebra gives BPHZ subtractions, and Picard-Fuchs
operators describe equal-mass sunrise and quartic cut periods.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._symrs import hep as _impl

if TYPE_CHECKING:
    from typing import TypeAlias

    from ._hep_posgeom_stubs import (
        AffineBetaFibration as AffineBetaFibration,
    )
    from ._hep_posgeom_stubs import (
        CoupledTwist2D as CoupledTwist2D,
    )
    from ._hep_posgeom_stubs import (
        EqualMassSunrise as EqualMassSunrise,
    )
    from ._hep_posgeom_stubs import (
        FrobeniusBasis as FrobeniusBasis,
    )
    from ._hep_posgeom_stubs import (
        FrobeniusSeries as FrobeniusSeries,
    )
    from ._hep_posgeom_stubs import (
        GaussManinFibration as GaussManinFibration,
    )
    from ._hep_posgeom_stubs import (
        GrassmannianPoint as GrassmannianPoint,
    )
    from ._hep_posgeom_stubs import (
        LogarithmicTwist as LogarithmicTwist,
    )
    from ._hep_posgeom_stubs import (
        PicardFuchsOperator as PicardFuchsOperator,
    )
    from ._hep_posgeom_stubs import (
        PluckerRelation as PluckerRelation,
    )
    from ._hep_posgeom_stubs import (
        PositroidCell as PositroidCell,
    )
    from ._hep_posgeom_stubs import (
        ProjectivePolygon as ProjectivePolygon,
    )
    from ._hep_posgeom_stubs import (
        ProjectiveSimplex as ProjectiveSimplex,
    )
    from ._hep_posgeom_stubs import (
        QuarticPeriods as QuarticPeriods,
    )
    from ._hep_posgeom_stubs import (
        RationalOneForm as RationalOneForm,
    )
    from ._hep_posgeom_stubs import (
        RegulatedFrobeniusSeries as RegulatedFrobeniusSeries,
    )
    from ._hep_posgeom_stubs import (
        UnequalMassSunrise as UnequalMassSunrise,
    )
    from ._hep_posgeom_stubs import (
        feynman_coproduct as feynman_coproduct,
    )
    from ._hep_posgeom_stubs import (
        graph_minimal_subtraction as graph_minimal_subtraction,
    )
    from ._hep_posgeom_stubs import (
        plucker_relations as plucker_relations,
    )
    from ._hep_posgeom_stubs import (
        polar_volume_canonical_form as polar_volume_canonical_form,
    )
    from ._hep_posgeom_stubs import (
        product_twisted_intersection as product_twisted_intersection,
    )
    from ._hep_posgeom_stubs import (
        three_term_plucker_relations as three_term_plucker_relations,
    )
    from ._hep_posgeom_stubs import (
        triangulated_canonical_form as triangulated_canonical_form,
    )
    from ._hep_posgeom_stubs import (
        zimmermann_forests as zimmermann_forests,
    )
    from ._symrs import _HepModule
    AngleBracket: TypeAlias = _HepModule.AngleBracket
    AuxiliaryMassFlow: TypeAlias = _HepModule.AuxiliaryMassFlow
    BaikovRepresentation: TypeAlias = _HepModule.BaikovRepresentation
    BoundaryCache: TypeAlias = _HepModule.BoundaryCache
    BoundarySeed: TypeAlias = _HepModule.BoundarySeed
    BracketPolynomial: TypeAlias = _HepModule.BracketPolynomial
    BreitWignerChannel: TypeAlias = _HepModule.BreitWignerChannel
    CanonicalSystem: TypeAlias = _HepModule.CanonicalSystem
    Color: TypeAlias = _HepModule.Color
    CriticalPointSystem: TypeAlias = _HepModule.CriticalPointSystem
    CrossSection: TypeAlias = _HepModule.CrossSection
    DdmColorMetric: TypeAlias = _HepModule.DdmColorMetric
    DifferentialEquationSystem: TypeAlias = _HepModule.DifferentialEquationSystem
    DimensionShiftTerm: TypeAlias = _HepModule.DimensionShiftTerm
    EvaluationOptions: TypeAlias = _HepModule.EvaluationOptions
    FeynmanGraph: TypeAlias = _HepModule.FeynmanGraph
    FourMomentum: TypeAlias = _HepModule.FourMomentum
    GaugeGroup: TypeAlias = _HepModule.GaugeGroup
    GeneratedDiagram: TypeAlias = _HepModule.GeneratedDiagram
    GoncharovCoproduct: TypeAlias = _HepModule.GoncharovCoproduct
    Histogram1D: TypeAlias = _HepModule.Histogram1D
    HyperlogExpr: TypeAlias = _HepModule.HyperlogExpr
    HyperlogWord: TypeAlias = _HepModule.HyperlogWord
    IbpReductionCache: TypeAlias = _HepModule.IbpReductionCache
    IbpReductionResult: TypeAlias = _HepModule.IbpReductionResult
    Index: TypeAlias = _HepModule.Index
    IntegralEvaluator: TypeAlias = _HepModule.IntegralEvaluator
    IntegralFamily: TypeAlias = _HepModule.IntegralFamily
    IntegrationSettings: TypeAlias = _HepModule.IntegrationSettings
    Kinematics: TypeAlias = _HepModule.Kinematics
    LandauSingularity: TypeAlias = _HepModule.LandauSingularity
    LaurentSeries: TypeAlias = _HepModule.LaurentSeries
    LhefEvent: TypeAlias = _HepModule.LhefEvent
    LhefInit: TypeAlias = _HepModule.LhefInit
    LhefParticle: TypeAlias = _HepModule.LhefParticle
    LhefProcess: TypeAlias = _HepModule.LhefProcess
    LinearReducibilityReport: TypeAlias = _HepModule.LinearReducibilityReport
    LogFrobeniusSeed: TypeAlias = _HepModule.LogFrobeniusSeed
    LoopByLoopRepresentation: TypeAlias = _HepModule.LoopByLoopRepresentation
    MaximalCut: TypeAlias = _HepModule.MaximalCut
    Model: TypeAlias = _HepModule.Model
    Momentum: TypeAlias = _HepModule.Momentum
    MpBoundarySeed: TypeAlias = _HepModule.MpBoundarySeed
    MpFeynmanFlow: TypeAlias = _HepModule.MpFeynmanFlow
    MpIntegralEvaluator: TypeAlias = _HepModule.MpIntegralEvaluator
    MpLaurentSeries: TypeAlias = _HepModule.MpLaurentSeries
    MultiParameterDifferentialEquation: TypeAlias = _HepModule.MultiParameterDifferentialEquation
    MultiPointKinematics: TypeAlias = _HepModule.MultiPointKinematics
    ParameterPath: TypeAlias = _HepModule.ParameterPath
    ParkeTaylorAmplitude: TypeAlias = _HepModule.ParkeTaylorAmplitude
    PhaseSpacePoint: TypeAlias = _HepModule.PhaseSpacePoint
    Process: TypeAlias = _HepModule.Process
    Propagator: TypeAlias = _HepModule.Propagator
    QuadraticRationalization: TypeAlias = _HepModule.QuadraticRationalization
    Rambo: TypeAlias = _HepModule.Rambo
    ReconstructionOptions: TypeAlias = _HepModule.ReconstructionOptions
    Sector: TypeAlias = _HepModule.Sector
    SectorDecomposition: TypeAlias = _HepModule.SectorDecomposition
    SectorIntegrand: TypeAlias = _HepModule.SectorIntegrand
    SectorLaurent: TypeAlias = _HepModule.SectorLaurent
    SeedOptions: TypeAlias = _HepModule.SeedOptions
    SpinorKinematics: TypeAlias = _HepModule.SpinorKinematics
    SquareBracket: TypeAlias = _HepModule.SquareBracket
    SymanzikPolynomials: TypeAlias = _HepModule.SymanzikPolynomials
    SymbolCoproduct: TypeAlias = _HepModule.SymbolCoproduct
    SymbolExpr: TypeAlias = _HepModule.SymbolExpr
    SymbolWord: TypeAlias = _HepModule.SymbolWord
    SymbolicIbpRule: TypeAlias = _HepModule.SymbolicIbpRule
    SymbolicIbpTemplate: TypeAlias = _HepModule.SymbolicIbpTemplate
    SyzygyIbpGenerator: TypeAlias = _HepModule.SyzygyIbpGenerator
    Tensor: TypeAlias = _HepModule.Tensor
    TensorReducer: TypeAlias = _HepModule.TensorReducer
    UfoModel: TypeAlias = _HepModule.UfoModel
else:

    AngleBracket = _impl.AngleBracket
    AuxiliaryMassFlow = _impl.AuxiliaryMassFlow
    BaikovRepresentation = _impl.BaikovRepresentation
    BoundaryCache = _impl.BoundaryCache
    BoundarySeed = _impl.BoundarySeed
    BracketPolynomial = _impl.BracketPolynomial
    BreitWignerChannel = _impl.BreitWignerChannel
    CanonicalSystem = _impl.CanonicalSystem
    Color = _impl.Color
    CriticalPointSystem = _impl.CriticalPointSystem
    CrossSection = _impl.CrossSection
    DdmColorMetric = _impl.DdmColorMetric
    DifferentialEquationSystem = _impl.DifferentialEquationSystem
    DimensionShiftTerm = _impl.DimensionShiftTerm
    EvaluationOptions = _impl.EvaluationOptions
    FeynmanGraph = _impl.FeynmanGraph
    FourMomentum = _impl.FourMomentum
    GaugeGroup = _impl.GaugeGroup
    GeneratedDiagram = _impl.GeneratedDiagram
    GoncharovCoproduct = _impl.GoncharovCoproduct
    Histogram1D = _impl.Histogram1D
    HyperlogExpr = _impl.HyperlogExpr
    HyperlogWord = _impl.HyperlogWord
    IbpReductionCache = _impl.IbpReductionCache
    IbpReductionResult = _impl.IbpReductionResult
    Index = _impl.Index
    IntegralEvaluator = _impl.IntegralEvaluator
    IntegralFamily = _impl.IntegralFamily
    IntegrationSettings = _impl.IntegrationSettings
    Kinematics = _impl.Kinematics
    LandauSingularity = _impl.LandauSingularity
    LaurentSeries = _impl.LaurentSeries
    LhefEvent = _impl.LhefEvent
    LhefInit = _impl.LhefInit
    LhefParticle = _impl.LhefParticle
    LhefProcess = _impl.LhefProcess
    LinearReducibilityReport = _impl.LinearReducibilityReport
    LogFrobeniusSeed = _impl.LogFrobeniusSeed
    LoopByLoopRepresentation = _impl.LoopByLoopRepresentation
    MaximalCut = _impl.MaximalCut
    Model = _impl.Model
    Momentum = _impl.Momentum
    MpBoundarySeed = _impl.MpBoundarySeed
    MpFeynmanFlow = _impl.MpFeynmanFlow
    MpIntegralEvaluator = _impl.MpIntegralEvaluator
    MpLaurentSeries = _impl.MpLaurentSeries
    MultiParameterDifferentialEquation = _impl.MultiParameterDifferentialEquation
    MultiPointKinematics = _impl.MultiPointKinematics
    ParameterPath = _impl.ParameterPath
    ParkeTaylorAmplitude = _impl.ParkeTaylorAmplitude
    PhaseSpacePoint = _impl.PhaseSpacePoint
    Process = _impl.Process
    Propagator = _impl.Propagator
    QuadraticRationalization = _impl.QuadraticRationalization
    Rambo = _impl.Rambo
    ReconstructionOptions = _impl.ReconstructionOptions
    Sector = _impl.Sector
    SectorDecomposition = _impl.SectorDecomposition
    SectorIntegrand = _impl.SectorIntegrand
    SectorLaurent = _impl.SectorLaurent
    SeedOptions = _impl.SeedOptions
    SpinorKinematics = _impl.SpinorKinematics
    SquareBracket = _impl.SquareBracket
    SymanzikPolynomials = _impl.SymanzikPolynomials
    SymbolCoproduct = _impl.SymbolCoproduct
    SymbolExpr = _impl.SymbolExpr
    SymbolWord = _impl.SymbolWord
    SymbolicIbpRule = _impl.SymbolicIbpRule
    SymbolicIbpTemplate = _impl.SymbolicIbpTemplate
    SyzygyIbpGenerator = _impl.SyzygyIbpGenerator
    Tensor = _impl.Tensor
    TensorReducer = _impl.TensorReducer
    UfoModel = _impl.UfoModel
    AffineBetaFibration = _impl.AffineBetaFibration
    CoupledTwist2D = _impl.CoupledTwist2D
    GaussManinFibration = _impl.GaussManinFibration
    GrassmannianPoint = _impl.GrassmannianPoint
    LogarithmicTwist = _impl.LogarithmicTwist
    PluckerRelation = _impl.PluckerRelation
    PositroidCell = _impl.PositroidCell
    ProjectivePolygon = _impl.ProjectivePolygon
    ProjectiveSimplex = _impl.ProjectiveSimplex
    RationalOneForm = _impl.RationalOneForm
    plucker_relations = _impl.plucker_relations
    polar_volume_canonical_form = _impl.polar_volume_canonical_form
    product_twisted_intersection = _impl.product_twisted_intersection
    three_term_plucker_relations = _impl.three_term_plucker_relations
    triangulated_canonical_form = _impl.triangulated_canonical_form
    EqualMassSunrise = _impl.EqualMassSunrise
    UnequalMassSunrise = _impl.UnequalMassSunrise
    FrobeniusBasis = _impl.FrobeniusBasis
    FrobeniusSeries = _impl.FrobeniusSeries
    PicardFuchsOperator = _impl.PicardFuchsOperator
    QuarticPeriods = _impl.QuarticPeriods
    RegulatedFrobeniusSeries = _impl.RegulatedFrobeniusSeries
    feynman_coproduct = _impl.feynman_coproduct
    graph_minimal_subtraction = _impl.graph_minimal_subtraction
    zimmermann_forests = _impl.zimmermann_forests


analyze_graph_linear_reducibility = _impl.analyze_graph_linear_reducibility
angle_square_chain = _impl.angle_square_chain
c_a = _impl.c_a
c_f = _impl.c_f
change_fibration_basis = _impl.change_fibration_basis
classical_polylog_symbol = _impl.classical_polylog_symbol
count_lee_pomeransky_masters = _impl.count_lee_pomeransky_masters
dirac_chain_to_form = _impl.dirac_chain_to_form
dirac_trace = _impl.dirac_trace
dirac_trace_with_scheme = _impl.dirac_trace_with_scheme
equal_mass_bubble_seed = _impl.equal_mass_bubble_seed
evaluate_hyperlog_points_parallel = _impl.evaluate_hyperlog_points_parallel
factorized_vacuum_seed = _impl.factorized_vacuum_seed
find_linear_integration_order = _impl.find_linear_integration_order
from_form_expr = _impl.from_form_expr
gluon_amplitude = _impl.gluon_amplitude
gluon_gauge_invariant = _impl.gluon_gauge_invariant
integrate_cross_section = _impl.integrate_cross_section
integrate_graph_period = _impl.integrate_graph_period
integrate_parametric = _impl.integrate_parametric
integrate_parametric_auto = _impl.integrate_parametric_auto
integrate_zero_to_infinity = _impl.integrate_zero_to_infinity
kite_period = _impl.kite_period
landau_singularities = _impl.landau_singularities
lee_pomeransky_polynomial = _impl.lee_pomeransky_polynomial
mandelstam_bracket = _impl.mandelstam_bracket
massless_phase_space_volume = _impl.massless_phase_space_volume
metric_tensor = _impl.metric_tensor
parke_taylor = _impl.parke_taylor
parse_fire_tables = _impl.parse_fire_tables
parse_kira_tables = _impl.parse_kira_tables
polylog = _impl.polylog
quark_gluon_amplitude = _impl.quark_gluon_amplitude
read_lhef = _impl.read_lhef
square_angle_chain = _impl.square_angle_chain
t_f = _impl.t_f
tadpole_seed = _impl.tadpole_seed
tensor_to_form = _impl.tensor_to_form
to_form_expr = _impl.to_form_expr
tree_amplitude_squared = _impl.tree_amplitude_squared
write_lhef = _impl.write_lhef
zeta_real = _impl.zeta_real

__all__ = [
    "AffineBetaFibration",
    "AngleBracket",
    "AuxiliaryMassFlow",
    "BaikovRepresentation",
    "BoundaryCache",
    "BoundarySeed",
    "BracketPolynomial",
    "BreitWignerChannel",
    "CanonicalSystem",
    "Color",
    "CoupledTwist2D",
    "CriticalPointSystem",
    "CrossSection",
    "DdmColorMetric",
    "DifferentialEquationSystem",
    "DimensionShiftTerm",
    "EqualMassSunrise",
    "EvaluationOptions",
    "FeynmanGraph",
    "FourMomentum",
    "FrobeniusBasis",
    "FrobeniusSeries",
    "GaugeGroup",
    "GaussManinFibration",
    "GeneratedDiagram",
    "GoncharovCoproduct",
    "GrassmannianPoint",
    "Histogram1D",
    "HyperlogExpr",
    "HyperlogWord",
    "IbpReductionCache",
    "IbpReductionResult",
    "Index",
    "IntegralEvaluator",
    "IntegralFamily",
    "IntegrationSettings",
    "Kinematics",
    "LandauSingularity",
    "LaurentSeries",
    "LhefEvent",
    "LhefInit",
    "LhefParticle",
    "LhefProcess",
    "LinearReducibilityReport",
    "LogFrobeniusSeed",
    "LogarithmicTwist",
    "LoopByLoopRepresentation",
    "MaximalCut",
    "Model",
    "Momentum",
    "MpBoundarySeed",
    "MpFeynmanFlow",
    "MpIntegralEvaluator",
    "MpLaurentSeries",
    "MultiParameterDifferentialEquation",
    "MultiPointKinematics",
    "ParameterPath",
    "ParkeTaylorAmplitude",
    "PhaseSpacePoint",
    "PicardFuchsOperator",
    "PluckerRelation",
    "PositroidCell",
    "Process",
    "ProjectivePolygon",
    "ProjectiveSimplex",
    "Propagator",
    "QuadraticRationalization",
    "QuarticPeriods",
    "Rambo",
    "RationalOneForm",
    "ReconstructionOptions",
    "RegulatedFrobeniusSeries",
    "Sector",
    "SectorDecomposition",
    "SectorIntegrand",
    "SectorLaurent",
    "SeedOptions",
    "SpinorKinematics",
    "SquareBracket",
    "SymanzikPolynomials",
    "SymbolCoproduct",
    "SymbolExpr",
    "SymbolWord",
    "SymbolicIbpRule",
    "SymbolicIbpTemplate",
    "SyzygyIbpGenerator",
    "Tensor",
    "TensorReducer",
    "UfoModel",
    "UnequalMassSunrise",
    "analyze_graph_linear_reducibility",
    "angle_square_chain",
    "c_a",
    "c_f",
    "change_fibration_basis",
    "classical_polylog_symbol",
    "count_lee_pomeransky_masters",
    "dirac_chain_to_form",
    "dirac_trace",
    "dirac_trace_with_scheme",
    "equal_mass_bubble_seed",
    "evaluate_hyperlog_points_parallel",
    "factorized_vacuum_seed",
    "feynman_coproduct",
    "find_linear_integration_order",
    "from_form_expr",
    "gluon_amplitude",
    "gluon_gauge_invariant",
    "graph_minimal_subtraction",
    "integrate_cross_section",
    "integrate_graph_period",
    "integrate_parametric",
    "integrate_parametric_auto",
    "integrate_zero_to_infinity",
    "kite_period",
    "landau_singularities",
    "lee_pomeransky_polynomial",
    "mandelstam_bracket",
    "massless_phase_space_volume",
    "metric_tensor",
    "parke_taylor",
    "parse_fire_tables",
    "parse_kira_tables",
    "plucker_relations",
    "polar_volume_canonical_form",
    "polylog",
    "product_twisted_intersection",
    "quark_gluon_amplitude",
    "read_lhef",
    "square_angle_chain",
    "t_f",
    "tadpole_seed",
    "tensor_to_form",
    "three_term_plucker_relations",
    "to_form_expr",
    "tree_amplitude_squared",
    "triangulated_canonical_form",
    "write_lhef",
    "zeta_real",
    "zimmermann_forests",
]
