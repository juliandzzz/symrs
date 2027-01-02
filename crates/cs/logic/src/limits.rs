//! Resource accounting shared by the decision and certificate procedures.

use thiserror::Error;

use crate::Result;

/// Limits for one operation. Steps accumulate; nodes bound the size of an
/// individual structure, and depth bounds nesting. For recursive operations,
/// choose a depth that fits the calling thread’s stack.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LogicLimits {
    pub max_steps: usize,
    pub max_nodes: usize,
    pub max_depth: usize,
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum LogicError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("logic resource limit exceeded: {0}")]
    LimitExceeded(&'static str),
    #[error("invalid logic input: {0}")]
    InvalidInput(String),
    #[error("internal certificate check failed: {0}")]
    CertificateFailure(&'static str),
}

pub(crate) struct Budget {
    steps: symrs_core::WorkGuard,
    max_nodes: usize,
    max_depth: usize,
}

impl Default for LogicLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl LogicLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_steps: usize::MAX,
            max_nodes: usize::MAX,
            max_depth: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_steps(mut self, value: usize) -> Self {
        self.max_steps = value;
        self
    }

    #[must_use]
    pub const fn with_max_nodes(mut self, value: usize) -> Self {
        self.max_nodes = value;
        self
    }

    #[must_use]
    pub const fn with_max_depth(mut self, value: usize) -> Self {
        self.max_depth = value;
        self
    }
}

impl Budget {
    pub(crate) fn new(limits: &LogicLimits) -> Self {
        Self {
            steps: symrs_core::WorkGuard::with_limit(Some(limits.max_steps)),
            max_nodes: limits.max_nodes,
            max_depth: limits.max_depth,
        }
    }

    pub(crate) fn tick(&mut self) -> Result<()> {
        self.charge(1)
    }

    pub(crate) fn charge(&mut self, n: usize) -> Result<()> {
        self.steps.charge(n).map_err(|error| match error {
            symrs_core::BudgetExceeded::Cancelled(e) => e.into(),
            symrs_core::BudgetExceeded::Exhausted { .. } | symrs_core::BudgetExceeded::Overflow => {
                LogicError::LimitExceeded("work steps")
            }
        })
    }

    pub(crate) fn depth(&self, n: usize) -> Result<()> {
        if n > self.max_depth {
            Err(LogicError::LimitExceeded("depth"))
        } else {
            Ok(())
        }
    }

    pub(crate) fn nodes(&self, n: usize) -> Result<()> {
        if n > self.max_nodes {
            Err(LogicError::LimitExceeded("structure size"))
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caller_controls_the_depth_limit() {
        let limits = LogicLimits::default().with_max_depth(512);
        let budget = Budget::new(&limits);
        assert_eq!(budget.depth(200), Ok(()));
        assert_eq!(budget.depth(512), Ok(()));
        assert_eq!(budget.depth(513), Err(LogicError::LimitExceeded("depth")));
    }
}
