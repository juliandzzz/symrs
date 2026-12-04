//! Exact symbolic distributions, Bayesian updates, and factor-graph inference.

pub mod bayes;
mod distribution;
pub mod graphical;
pub mod inference;
pub mod info;
pub mod large_deviations;
pub mod markov;
pub mod multivariate;

pub use distribution::{Distribution, MAX_EXACT_COUNT, ProbabilityError};
pub use multivariate::{Dirichlet, MultivariateNormal, NormalInverseWishart, Wishart};

pub(crate) use distribution::{Law, expressions, normal_density, piecewise, supported};
