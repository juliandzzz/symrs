//! Adaptive Monte Carlo integration on unit cubes and discrete channel trees.
//!
//! The separable importance map follows Lepage, J. Comput. Phys. 27 (1978),
//! 192–203. For a continuous root, the drivers also adapt sample allocation
//! in transformed space (VEGAS+, J. Comput. Phys. 439 (2021), 110386).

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
