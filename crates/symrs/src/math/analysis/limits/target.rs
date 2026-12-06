//! Targets and coordinate maps for exact real limits.

use num_rational::BigRational;

use crate::Expr;

use super::{LimitDirection, LimitSign};

/// Local coordinate map used by a limit certificate.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LimitCoordinateChange {
    /// x = point + h, with h tending to zero.
    RationalShift { point: BigRational },
    /// x = point + h for an expression independent of x.
    ExpressionShift { point: Expr },
    /// x = 1/h, with h tending to the indicated side of zero.
    ReciprocalAtInfinity { direction: LimitSign },
}

/// Target for a real one-sided or two-sided limit.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LimitTarget {
    /// Approach a rational point from the requested side(s).
    AtRational {
        /// Exact rational point.
        point: BigRational,
        /// Direction(s) of approach to the point.
        direction: LimitDirection,
    },
    /// Approach a finite real expression independent of the limit variable.
    AtExpression {
        /// Exact symbolic target.
        point: Expr,
        /// Direction(s) of approach to the point.
        direction: LimitDirection,
    },
    /// Approach positive infinity along the real axis.
    PositiveInfinity,
    /// Approach negative infinity along the real axis.
    NegativeInfinity,
}

impl LimitTarget {
    pub(super) fn with_direction(mut self, new_direction: LimitDirection) -> Self {
        match &mut self {
            Self::AtRational { direction, .. } | Self::AtExpression { direction, .. } => {
                *direction = new_direction;
            }
            Self::PositiveInfinity | Self::NegativeInfinity => {
                unreachable!("infinity has one side")
            }
        }
        self
    }
}
