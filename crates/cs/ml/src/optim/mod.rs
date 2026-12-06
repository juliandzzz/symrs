//! Exact performance estimation, optimizer certificates, and modified dynamics.

pub mod backward;
pub mod methods;
pub mod pep;
mod rates;

pub use rates::{ParameterError, SmoothClass};

#[cfg(test)]
mod tests;
