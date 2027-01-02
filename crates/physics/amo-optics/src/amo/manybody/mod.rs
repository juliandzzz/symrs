//! Exact electronic-structure derivation in a spin-orbital or restricted closed-shell basis.
//!
//! Integral slots use physicists’ ordering: `v[p,q,r,s] = ⟨pq‖rs⟩` and
//! `g[p,q,r,s] = (pr|qs)`. Amplitudes are particle-first: `t1[a,i]`,
//! `t2[a,b,i,j]`. The Hamiltonian excludes the reference energy.

mod canonical;
pub mod contraction;
mod derivation;
mod intermediates;
mod operators;
pub mod sequant;

#[cfg(test)]
mod tests;

use num_rational::BigRational;
use symrs_quantum::manybody::{
    coupled_cluster::CcsdError,
    second_quant::{SqError, SqLimits},
};
use symrs_tensor::{TensorError, TensorLimits};
use thiserror::Error;

pub use contraction::{generate_c99_kernel, generate_rust_kernel};
pub use derivation::{
    CcsdEquations, EomCcsdBlocks, derive_ccsd, derive_eom_ccsd, mp2_correlation_energy,
    mp2_inverse_gap,
};
pub use intermediates::{CcsdIntermediates, ccsd_intermediates};
pub use operators::{
    ClosedShellOperators, SingletExcitationTerm, SpinOrbitalOperators, closed_shell_operators,
    spin_orbital_operators,
};

/// The occupied or virtual index space of the selected reference.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Orbital {
    Occupied,
    Virtual,
}

/// Reference and tensor storage convention for a derived equation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Reference {
    SpinOrbital,
    RestrictedClosedShell,
}

/// Dense inputs to an equation; Fock and interaction axes span both spaces.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum TensorInput {
    Fock,
    SpinInteraction,
    SpatialInteraction,
    Singles,
    SpinDoubles,
    SpatialDoubles,
    Kronecker,
    /// Diagonal MP2 denominator `1/(ε_i + ε_j - ε_a - ε_b)` in `[a,b,i,j]` order.
    InverseGap,
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct TensorFactor {
    pub tensor: TensorInput,
    /// Local axes, in tensor slot order.
    pub axes: Vec<usize>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorTerm {
    pub coefficient: BigRational,
    pub dummy_spaces: Vec<Orbital>,
    pub factors: Vec<TensorFactor>,
}

/// A sum of exact Einstein contractions. Axis IDs start with the output axes
/// in order, followed by each term’s own summed axes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorEquation {
    pub output_spaces: Vec<Orbital>,
    pub terms: Vec<TensorTerm>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DerivationLimits {
    wick: SqLimits,
    tensor: TensorLimits,
}

impl DerivationLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            wick: SqLimits::unbounded(),
            tensor: TensorLimits::unbounded(),
        }
    }

    #[must_use]
    pub const fn with_wick(mut self, wick: SqLimits) -> Self {
        self.wick = wick;
        self
    }

    #[must_use]
    pub const fn with_tensor(mut self, tensor: TensorLimits) -> Self {
        self.tensor = tensor;
        self
    }
}

#[derive(Debug, Error)]
pub enum DerivationError {
    #[error(transparent)]
    Wick(#[from] SqError),
    #[error(transparent)]
    CoupledCluster(#[from] CcsdError),
    #[error(transparent)]
    Tensor(#[from] TensorError),
    #[error("orbital energy must be a rational number with a nonzero denominator")]
    InvalidOrbitalEnergy,
    #[error("canonical orbital energy denominator vanishes")]
    ZeroMp2Gap,
    #[error("second-quantized result did not have the requested orbital-block tensor signature")]
    ProjectionSignature,
}

fn ratio(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}
