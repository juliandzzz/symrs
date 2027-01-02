//! Exact homological algebra of finite free chains and double complexes.

pub mod chain;
pub mod graded;
pub mod module;
mod ring;
pub mod spectral;

pub use ring::{ChainRing, IntegerRing, PolynomialRing};

#[cfg(test)]
mod tests;
