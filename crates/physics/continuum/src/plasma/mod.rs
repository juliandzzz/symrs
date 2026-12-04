//! Exact cold-plasma, ideal-MHD, and Maxwellian kinetic dispersion relations.

pub mod cold;
pub mod kinetic;
pub mod mhd;

use num_rational::BigRational;
use symrs_core::{Expr, ExprError};

fn square(value: &Expr) -> Expr {
    value * value
}

fn square_root(value: Expr) -> Result<Expr, ExprError> {
    Expr::pow_rational(value, BigRational::new(1.into(), 2.into()))
}

#[cfg(test)]
mod tests;
