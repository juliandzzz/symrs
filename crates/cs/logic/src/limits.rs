//! Resource accounting shared by the decision and certificate procedures.

use thiserror::Error;

use crate::Result;

/// Limits for one operation. Steps accumulate; nodes bound the size of an
/// individual structure, and depth bounds nesting. Recursive algorithms also
/// enforce an implementation stack-safety ceiling of 128 levels.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LogicLimits {
    pub max_steps: usize,
    pub max_nodes: usize,
    pub max_depth: usize,
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum LogicError {
    #[error("logic resource limit exceeded: {0}")]
    LimitExceeded(&'static str),
    #[error("invalid logic input: {0}")]
    InvalidInput(String),
    #[error("internal certificate check failed: {0}")]
    CertificateFailure(&'static str),
}

pub(crate) struct Budget {
    remaining: usize,
    max_nodes: usize,
    max_depth: usize,
}

impl Default for LogicLimits {
    fn default() -> Self {
        Self {
            max_steps: 1_000_000,
            max_nodes: 100_000,
            max_depth: 128,
        }
    }
}

impl LogicLimits {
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
            remaining: limits.max_steps,
            max_nodes: limits.max_nodes,
            max_depth: limits.max_depth,
        }
    }

    pub(crate) fn tick(&mut self) -> Result<()> {
        self.charge(1)
    }

    pub(crate) fn charge(&mut self, n: usize) -> Result<()> {
        self.remaining = self
            .remaining
            .checked_sub(n)
            .ok_or(LogicError::LimitExceeded("work steps"))?;
        Ok(())
    }

    pub(crate) fn depth(&self, n: usize) -> Result<()> {
        if n > self.max_depth.min(128) {
            Err(LogicError::LimitExceeded("depth"))
        } else {
            Ok(())
        }
    }

    /// Iterative search layers do not consume call stack.
    pub(crate) fn layer(&self, n: usize) -> Result<()> {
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
