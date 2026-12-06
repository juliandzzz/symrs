//! Baikov polynomial representation, maximal cuts, critical-point master counting, and Landau singularities.

use symrs_algebra::{Monomial, Polynomial};
use symrs_core::Symbol;

mod landau;
mod masters;
mod representation;
mod schwinger;

pub use landau::{
    LandauError, LandauKind, LandauLimits, LandauLocus, LandauSingularity, landau_singularities,
    landau_singularities_with_limits,
};
pub use masters::{
    CriticalPointSystem, KinematicPoint, MasterCountError, count_lee_pomeransky_masters,
    lee_pomeransky_polynomial,
};
pub use representation::{
    BaikovError, BaikovRepresentation, LoopByLoopIsp, LoopByLoopRepresentation, LoopByLoopStage,
    MaximalCut,
};

fn partial_derivative(polynomial: &Polynomial, variable: &Symbol) -> Polynomial {
    let Ok(index) = polynomial.variables().binary_search(variable) else {
        return Polynomial::zero();
    };
    let terms = polynomial
        .terms()
        .filter(|(powers, _)| powers[index] > 0)
        .map(|(powers, coefficient)| {
            let factor = num_bigint::BigInt::from(powers[index]);
            let mut powers = powers.to_vec();
            powers[index] -= 1;
            (Monomial(powers.into_boxed_slice()), coefficient * factor)
        })
        .collect();
    Polynomial {
        variables: polynomial.variables().to_vec(),
        terms,
    }
}
