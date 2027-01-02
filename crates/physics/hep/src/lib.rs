#![allow(clippy::mutable_key_type)]

//! High-energy physics (HEP) crate for the SymRS workspace.
//!
//! The crate provides exact symbolic and high-precision numerical components for:
//!
//! - abstract-index tensors, 4D Levi-Civita algebra, and multi-point kinematics,
//! - d-dimensional Dirac gamma algebra with explicit gamma5 schemes (FourDim, NDR, Larin, BMHV),
//! - compact Lie group color algebra (SU(N), SO(N), Sp(N)) and spinor-helicity / Berends–Giele recursion,
//! - Feynman graphs, JSON/UFO physics models, diagram generation, tree amplitudes, and RAMBO phase space,
//! - Symanzik and Baikov representations, critical-point master counting, Landau singularities, and sector decomposition,
//! - sparse finite-field Laporta & syzygy IBP reduction, canonical epsilon-form differential equations, and Goncharov hyperlogarithms/symbols.

mod lorentz;

pub mod amplitude;
pub mod baikov;
pub mod color;
pub mod dirac;
pub mod flow;
pub mod graph;
pub mod hyperlog;
pub mod ibp;
pub mod model;
pub mod phase_space;
pub mod pv;
pub mod sector;
pub mod spinor;

pub use lorentz::{form, index, kinematics, tensor};
pub use symrs_core::Expr;

pub use amplitude::positive_geometry;
pub use amplitude::{
    AmplitudeError, AmplitudeOptions, averaged_squared_amplitude, squared_amplitude,
};
pub use baikov::{
    BaikovError, BaikovRepresentation, CriticalPointSystem, KinematicPoint, LandauError,
    LandauKind, LandauLimits, LandauLocus, LandauSingularity, LoopByLoopIsp,
    LoopByLoopRepresentation, LoopByLoopStage, MasterCountError, MaximalCut,
    count_lee_pomeransky_masters, landau_singularities, landau_singularities_with_limits,
    lee_pomeransky_polynomial,
};
pub use color::{ColorError, ColorExpr, GaugeGroup, GaugeGroupError, c_a, c_f, t_f};
pub use dirac::{
    DiracChain, DiracElement, DiracError, DiracSum, DiracTerm, Gamma5Scheme, dirac_trace,
    dirac_trace_with_scheme,
};
pub use flow::elliptic;
pub use flow::{
    BoundaryCache, BoundarySeed, CanonicalError, CanonicalSystem, ComplexRational,
    DifferentialEquationSystem, EvaluationOptions, FlowError, GraphFlowError, IntegralEvaluator,
    LogBranch, LogFrobeniusSeed, MpBoundarySeed, MpFeynmanFlow, MpFlowSettings,
    MpIntegralEvaluator, MpLaurentSeries, MpLogFrobeniusSeed, MultiParameterDifferentialEquation,
    ParameterPath, PathSegment,
};
pub use form::{FormIoError, from_form_expr, tensor_to_form, to_form_expr};
pub use graph::renormalization;
pub use graph::{
    CanonicalGraph, EdgeId, ExternalLeg, FeynmanGraph, GraphError, GraphIbpError, InternalEdge,
    MomentumRouting, RoutedEdge, SymanzikPolynomials, VertexId,
};
pub use hyperlog::coproduct::{
    CoproductError, CoproductTerm, GoncharovCoproduct, IteratedIntegral,
};
pub use hyperlog::fibration::{FibrationError, FibrationTerm};
pub use hyperlog::fubini::{
    LinearOrder, LinearReducibilityError, LinearReducibilityOptions, LinearReducibilityReport,
};
pub use hyperlog::integrate::{
    GraphPeriodOptions, IntegrationSettings, ParametricIntegrateOptions, integrate_graph_period,
    integrate_graph_period_with, integrate_parametric, integrate_parametric_with,
    integrate_projective_graph_period, integrate_projective_graph_period_with,
    integrate_zero_to_infinity, integrate_zero_to_infinity_with,
};
pub use hyperlog::rationalize::{
    QuadraticDiscovery, QuadraticRationalization, RationalPoint, RationalizationError,
    RationalizationHint,
};
pub use hyperlog::reduction::CompatibilityGraph;
pub use hyperlog::symbol::{
    SymbolCoproduct, SymbolError, SymbolExpr, SymbolWord, classical_polylog_symbol,
};
pub use ibp::{
    CacheReductionOptions, CacheStats, CachedReduction, ExternalIbpTables, IbpCacheError,
    IbpInteropError, IbpPolynomial, IbpReductionCache, IbpSystem, IbpSyzygy, IntegralFamily,
    IntegralId, KiraExport, Propagator, ReconstructionOptions, ReductionError, ReductionResult,
    SeedBounds, SeedOptions, SymbolicIbpRule, SymbolicIbpTemplate, SymbolicIndexPattern,
    SymmetryMap, SyzygyError, SyzygyIbpGenerator, SyzygyIbpLimits, parse_fire_tables,
    parse_kira_tables,
};
pub use index::{Dimension, Dimensions, Index, IndexPosition, IndexSpace};
pub use kinematics::{
    Gram4dStatus, Kinematics, KinematicsError, Momentum, MultiPointKinematics,
    MultiPointKinematicsError, dot,
};
pub use model::{
    ColorRepresentation, DiagramGenOptions, GeneratedDiagram, InteractionVertex, Model, ModelError,
    Particle, Process, Spin, Statistics, UfoCoupling, UfoImportError, UfoImportReport, UfoLorentz,
    UfoModel, UfoParameter, UfoParameterKind, UfoParameterNature, UfoParticle,
    UfoUnsupportedVertex, UfoVertex,
};
pub use phase_space::{
    BreitWignerChannel, CrossSection, CrossSectionOptions, FourMomentum, Histogram1D, HistogramBin,
    LhefError, LhefEvent, LhefInit, LhefParticle, LhefParticleStatus, LhefProcess, Observable,
    PhaseSpaceError, PhaseSpaceGenerator, PhaseSpacePoint, Rambo, integrate_cross_section,
    massless_phase_space_volume, read_lhef, write_lhef,
};
pub use pv::{
    DimensionShiftError, DimensionShiftTerm, ExternalGramError, TensorReducer, TensorReductionError,
};
pub use sector::{
    EndpointExponent, Sector, SectorDecomposition, SectorError, SectorIntegrand, SectorLaurent,
    SectorOptions,
};
pub use spinor::{
    AngleBracket, Bispinor, BracketError, BracketPolynomial, ComplexField, DdmColorMetric,
    DdmError, Helicity, ParkeTaylorAmplitude, RationalField, SpinorError, SpinorField,
    SpinorKinematics, SpinorPair, SquareBracket, gluon_amplitude, gluon_gauge_invariant,
    parke_taylor, quark_gluon_amplitude, reduced_polarization,
};
pub use tensor::{TensorError, TensorExpr, TensorFactor, TensorTerm};

/// Emits a FORM `Local DiracExpr = ...;` definition, keeping gamma arguments in order.
/// `spin_line` is a positive FORM spin-line index. Chiral projectors use the
/// four-dimensional FORM conventions `7_/2` (left) and `6_/2` (right).
pub fn dirac_chain_to_form(chain: &DiracChain, spin_line: usize) -> Result<String, FormIoError> {
    if spin_line == 0 {
        return Err(FormIoError::Unsupported("a spin line must be positive"));
    }
    let mut slots = vec![spin_line.to_string()];
    let mut coefficient = chain.coefficient().clone();
    for element in chain.elements() {
        let argument = match element {
            DiracElement::Gamma(index) => {
                if index.space() != IndexSpace::Lorentz {
                    return Err(FormIoError::Unsupported(
                        "a gamma matrix in a restricted index space",
                    ));
                }
                form::form_name(index.label().name())?.into_owned()
            }
            DiracElement::Slash(momentum) => form::form_name(momentum.name())?.into_owned(),
            DiracElement::Gamma5 => "5_".into(),
            DiracElement::ProjL | DiracElement::ProjR => {
                coefficient *= Expr::rational(1, 2)?;
                if *element == DiracElement::ProjL {
                    "7_"
                } else {
                    "6_"
                }
                .into()
            }
        };
        slots.push(argument);
    }
    Ok(format!(
        "Local DiracExpr = {};",
        form::scaled_term(&coefficient, &format!("g_({})", slots.join(",")))?
    ))
}

// Sparse inputs and user-selected orders can expand into dense arrays. Limit
// each dense buffer by its byte footprint, not by a fixed polynomial degree.
fn fits_dense_buffer<T>(dimensions: &[usize]) -> bool {
    const MAX_DENSE_BYTES: usize = 256 << 20;
    dimensions
        .iter()
        .try_fold(size_of::<T>(), |bytes, &n| bytes.checked_mul(n))
        .is_some_and(|bytes| bytes <= MAX_DENSE_BYTES)
}
