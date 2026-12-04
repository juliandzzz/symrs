//! Free associative algebras and two-sided Gröbner bases over the rationals.

mod completion;
mod polynomial;

pub use completion::{
    GroebnerStatus, NcGroebnerBasis, NcGroebnerError, NcGroebnerLimits, NcGroebnerResource,
};
pub use polynomial::{NcMonomialOrder, NcPolynomial, NcWord};

#[cfg(test)]
mod tests;
