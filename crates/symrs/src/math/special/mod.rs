//! Exact constructors and symbolic identities for special functions.

pub mod bessel_hypergeometric;
pub mod elliptic;
pub mod erf;
pub mod gamma;
pub mod integrals;
pub mod log_integral;
pub mod orthogonal_polynomials;
pub mod polygamma;
pub mod polylog;
pub mod unified;
pub mod zeta;

pub use bessel_hypergeometric::{bessel_i, bessel_j, bessel_k, bessel_y, hypergeometric_pfq};
pub use erf::erf;
pub use gamma::gamma;
pub use polygamma::{
    PolyGammaError, REAL_POLYGAMMA_DOMAIN_PREDICATE, polygamma, polygamma_derivative,
};
pub use zeta::{hurwitz_zeta, zeta};
