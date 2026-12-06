//! Exact proof search and verification over the rationals.
//!
//! A bounded search that finds no certificate does not prove satisfiability.
//! The rational polynomial algorithms count combinatorial sizes and exact
//! arithmetic operations, not arbitrary-precision coefficient bit complexity.

mod algebra;
mod calculus;
mod discrete;
mod nullstellensatz;
mod sos;

pub use calculus::*;
pub use discrete::*;
pub use nullstellensatz::*;
pub use sos::*;

#[cfg(test)]
mod tests;
