//! Adaptive Monte Carlo integration on unit cubes and discrete channel trees.
//!
//! The separable importance map follows Lepage, J. Comput. Phys. 27 (1978),
//! 192–203. For a continuous root, the drivers also adapt sample allocation
//! in transformed space (VEGAS+, J. Comput. Phys. 439 (2021), 110386).
//!
//! A stochastic grid can miss channels or structure narrower than its sampling
//! resolution. An iteration that observes no variation reports an infinite
//! standard error, because the sample cannot distinguish an exactly constant
//! integrand from mass the map never reached. This is a signal to increase
//! the sample count or rescale the integrand, not a claim that VEGAS+ can
//! discover arbitrary black-box peaks.
//!
//! For a one-dimensional continuous root, a first iteration with no
//! variation probes the current interior knots and seeds a narrow band
//! around a detected feature before continuing. This is a bounded pilot,
//! not a guarantee that an off-knot peak is discovered.

mod continuous;
mod discrete;
mod histogram;
mod integrator;
mod rng;
mod serde_bin;
mod stats;
mod stratification;

pub use continuous::ContinuousGrid;
pub use discrete::DiscreteGrid;
pub use integrator::{NumericalIntegrator, Sample};
pub use rng::VegasRng;
pub use serde_bin::VegasError;
pub use stats::{IterationEstimate, VegasResult};
