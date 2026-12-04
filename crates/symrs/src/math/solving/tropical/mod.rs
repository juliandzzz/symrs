//! Tropical (min-plus and max-plus) semiring algebra, polynomials, determinants, eigenvalues, and Newton subdivisions.

mod assignment;
mod matrix;
mod polynomial;
mod scalar;
mod spectral;

pub use assignment::TropicalAssignment;

pub use matrix::{TropicalMatrix, TropicalMatrixError, TropicalMatrixLimits};
pub use polynomial::{
    TropicalBendCell, TropicalPolynomial, TropicalPolynomialError, TropicalPolynomialLimits,
    TropicalTerm,
};
pub use scalar::{Tropical, TropicalMax, TropicalMin};
pub use spectral::TropicalEigenspace;

#[cfg(test)]
mod tests;
