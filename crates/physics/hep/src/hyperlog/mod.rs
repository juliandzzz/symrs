//! Exact and numerical Goncharov hyperlogarithms for Euclidean parametric integrals.

pub mod algebra;
pub mod coproduct;
pub mod fibration;
pub mod fubini;
pub mod integrate;
pub mod kite;
pub mod numeric;
pub mod rationalize;
pub mod reduction;
pub mod symbol;

mod boundary;
mod convergence;
mod rational;

#[cfg(test)]
mod period_tests;
