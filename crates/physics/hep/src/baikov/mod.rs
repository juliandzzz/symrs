//! Baikov polynomial representation, maximal cuts, critical-point master counting, and Landau singularities.

mod landau;
mod masters;
mod representation;
mod schwinger;

pub use landau::{
    LandauError, LandauKind, LandauLimits, LandauLocus, LandauSingularity, landau_singularities,
    landau_singularities_with_limits,
};
pub use masters::{
    CriticalPointSystem, KinematicPoint, MasterCountError, MasterCountLimits,
    count_lee_pomeransky_masters, count_lee_pomeransky_masters_with_limits,
    lee_pomeransky_polynomial,
};
pub use representation::{
    BaikovError, BaikovRepresentation, LoopByLoopIsp, LoopByLoopRepresentation, LoopByLoopStage,
    MaximalCut,
};
