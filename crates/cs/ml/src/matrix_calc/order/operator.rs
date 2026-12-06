use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

/// Real spectral functions, not entrywise matrix maps.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OperatorFunction {
    Power(BigRational),
    Log,
    NegativeInverse,
}

/// Orientation of the output order for inputs `A ≼ B`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MonotoneDirection {
    Increasing,
    Decreasing,
}

/// Orientation of the operator Jensen bound.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JensenDirection {
    /// `f(t A + (1-t) B) ≼ t f(A) + (1-t) f(B)`.
    Convex,
    /// `t f(A) + (1-t) f(B) ≼ f(t A + (1-t) B)`.
    Concave,
}

impl OperatorFunction {
    /// Direction and whether strict positive definiteness is needed.
    pub(super) fn monotonicity(&self) -> Option<(MonotoneDirection, bool)> {
        use MonotoneDirection::{Decreasing, Increasing};
        match self {
            Self::Log | Self::NegativeInverse => Some((Increasing, true)),
            Self::Power(p) if p.denom().is_zero() => None,
            Self::Power(p) if !p.is_negative() && *p <= BigRational::one() => {
                Some((Increasing, false))
            }
            Self::Power(p) if p.is_negative() && *p >= -BigRational::one() => {
                Some((Decreasing, true))
            }
            Self::Power(_) => None,
        }
    }

    pub(super) fn jensen(&self) -> Option<(JensenDirection, bool)> {
        use JensenDirection::{Concave, Convex};
        match self {
            Self::Log | Self::NegativeInverse => Some((Concave, true)),
            Self::Power(p) if p.denom().is_zero() => None,
            Self::Power(p) if p.is_negative() && *p >= -BigRational::one() => Some((Convex, true)),
            Self::Power(p) if p.is_zero() => Some((Convex, false)),
            Self::Power(p) if p.is_positive() && *p < BigRational::one() => Some((Concave, false)),
            Self::Power(p)
                if *p >= BigRational::one() && *p <= BigRational::from_integer(2.into()) =>
            {
                Some((Convex, false))
            }
            Self::Power(_) => None,
        }
    }
}
