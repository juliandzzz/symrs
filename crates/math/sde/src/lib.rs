//! Exact stochastic calculus, Malliavin variations, and diffusion simulation.

mod calculus;
pub mod codegen;
pub mod malliavin;
mod model;
mod moments;
mod operators;
pub mod rough_paths;

pub use calculus::SdeError;
pub use malliavin::{
    BelDeltaWeight, MalliavinError, MalliavinVariation, bel_delta_weight, gbm_vega_weight,
    malliavin_variation,
};
pub use model::{
    ItoDifferential, SdeConvention, SdeSystem, backward_equation, feynman_kac, fokker_planck,
    infinitesimal_generator, ito_lemma,
};
pub use moments::{MomentError, MomentSystem};
pub use operators::SdePde;

#[cfg(test)]
mod tests;
