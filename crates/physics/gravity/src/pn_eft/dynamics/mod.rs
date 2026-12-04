//! Conservative, nonspinning two-body dynamics in general relativity.
//!
//! We use `c = 1`, keep `G` in the definitions of reduced variables, and write
//! `M = m1 + m2`, `mu = m1*m2/M`, `nu = mu/M`, `j = |J|/(G*M*mu)`.
//! The coefficients are exact; a PN or PM truncation is not an all-orders
//! prediction. Radiation reaction, dynamical tides, and spins are not included.

mod pn;
mod scattering;

use num_rational::BigRational;
use symrs_core::{Expr, ExprError};

pub use pn::{
    EobPotentials, TwoPnTerms, adm_hamiltonian_2pn, circular_binding_energy_2pn,
    circular_periastron_advance_2pn, eob_binding_energy_per_mu, eob_potentials_2pn,
    eob_real_energy_per_m, periastron_advance_2pn,
};
pub use scattering::{
    PointMassScattering, QuadrupolarTidalScattering, ScatteringError, ScatteringKinematics,
};

fn sqrt_exact(radicand: Expr) -> Result<Expr, ExprError> {
    Expr::pow_rational(radicand, BigRational::new(1.into(), 2.into()))
}

#[cfg(test)]
mod tests;
