//! Real, dimension-free tensor calculus on the common differentiability domain.
//! An expression has an ordered list of positive extents (empty for scalars).
//! Einstein output labels are explicit: all other labels are summed, including
//! those used only once. Scalar `Expr` coefficients are independent of tensor
//! variables. Derivative axes follow the primal axes in row-major order.
//! Matrix primitives require nonsingular solves, positive determinants for
//! logdet, SPD Cholesky inputs and locally smooth, simple positive SVD spectra.

mod contraction;
mod differential;
mod elimination;
mod kernel;
mod operations;
mod planner;
mod realize;

pub use elimination::ContractionCost;
pub use kernel::{Axis, DimExpr, IndexId, Op, Result, SvdPart, TensorError, TensorExpr, Unary};
pub use planner::{
    ContractionPlan, ContractionPlanner, ContractionTree, PlanningError, PrimalCost,
};
pub use realize::TensorBindings;

#[cfg(test)]
mod tests;
