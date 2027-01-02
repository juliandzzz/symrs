//! Everyday continuous-time models and solver options.

pub use crate::dynamics::StateDynamics;
pub use crate::state_space::StateSpace;
pub use crate::{ControlError, Result};
pub use symrs_sparse_ad::{ad::SparseAdLimits, kernel::KernelLanguage};
pub use symrs_verify::sos::SosOptions;
