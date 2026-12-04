//! Exact univariate D-finite germs and P-recursive sequences.

mod algebraic;
mod closure;
pub mod combinatorics;
mod diagonal;
mod elementary;
mod series;
mod support;

pub use diagonal::{diagonal, diagonal_square_root};
pub use series::{HolonomicFunction, PRecursiveSequence};
pub use support::{HolonomicError, HolonomicLimits};

#[cfg(test)]
mod tests;
