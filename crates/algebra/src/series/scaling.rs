//! Explicit precision policies for truncated arithmetic.

mod sealed {
    pub trait Sealed {}
}

/// Select the retained prefix of a known precision window. A policy can
/// discard known terms but cannot promote unknown coefficients to zero.
pub trait ScalingPolicy: sealed::Sealed + Copy {
    fn retained(self, available: usize) -> usize;
}

/// Preserve the full common window (the default).
#[derive(Clone, Copy, Debug, Default)]
pub struct Exact;

impl sealed::Sealed for Exact {}

impl ScalingPolicy for Exact {
    fn retained(self, available: usize) -> usize {
        available
    }
}

/// Explicitly truncate to at most this many coefficients.
#[derive(Clone, Copy, Debug)]
pub struct Bounded(pub usize);

impl sealed::Sealed for Bounded {}

impl ScalingPolicy for Bounded {
    fn retained(self, available: usize) -> usize {
        available.min(self.0)
    }
}
