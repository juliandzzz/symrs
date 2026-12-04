//! Exact q-hypergeometric arithmetic and certified symbolic telescoping.

mod arithmetic;
mod field;
mod gosper;
mod zeilberger;

pub use arithmetic::{q_binomial, q_factorial, q_pochhammer};
pub use field::{QHypergeometricError, QHypergeometricLimits};
pub use gosper::{QGosperCertificate, q_gosper};
pub use zeilberger::{QZeilbergerCertificate, q_zeilberger};

#[cfg(test)]
mod tests;
