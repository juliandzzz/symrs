//! Exact Thue and rational S-unit equations.

mod s_unit;
mod thue;

pub use s_unit::{SUnitLimits, solve_s_unit, solve_s_unit_with_limits};
pub use thue::{ThueLimits, solve_thue, solve_thue_with_limits};
