//! Allocation-free work accounting for cancellable symbolic kernels.

use std::iter::FusedIterator;

use thiserror::Error;

use crate::cancel::{Cancelled, check_cancelled};

/// A charge failed without changing the amount of work used.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum BudgetExceeded {
    /// An active cancellation scope or host interrupt stopped the computation.
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    /// The requested work would exceed the caller’s limit.
    #[error("work budget exhausted (limit {limit})")]
    Exhausted { limit: usize },
    /// An unbounded counter would overflow `usize`.
    #[error("work counter overflow")]
    Overflow,
}

impl BudgetExceeded {
    /// Translate a failed charge to a domain error without losing cancellation.
    /// Counter overflow is exhaustion of the representable work range.
    pub fn into_error<E: From<Cancelled>>(self, exhausted: impl FnOnce(usize) -> E) -> E {
        match self {
            Self::Cancelled(error) => error.into(),
            Self::Exhausted { limit } => exhausted(limit),
            Self::Overflow => exhausted(usize::MAX),
        }
    }
}

/// Counts successful charges, optionally enforcing an inclusive work limit.
#[derive(Clone, Debug, Default)]
pub struct WorkGuard {
    limit: Option<usize>,
    used: usize,
}

impl WorkGuard {
    /// Tracks work without imposing a limit.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self::with_limit(None)
    }

    /// Starts at zero. `Some(0)` permits only zero-unit charges.
    #[must_use]
    pub const fn with_limit(limit: Option<usize>) -> Self {
        Self { limit, used: 0 }
    }

    /// Charges one unit, polling cancellation first.
    #[inline]
    pub fn tick(&mut self) -> Result<(), BudgetExceeded> {
        self.charge(1)
    }

    /// Charges all `units` or none. Cancellation takes precedence over exhaustion.
    #[inline]
    pub fn charge(&mut self, units: usize) -> Result<(), BudgetExceeded> {
        check_cancelled()?;
        if let Some(limit) = self.limit
            && units > limit - self.used
        {
            return Err(BudgetExceeded::Exhausted { limit });
        }
        self.used = self
            .used
            .checked_add(units)
            .ok_or(BudgetExceeded::Overflow)?;
        Ok(())
    }

    /// Returns the unused allowance, or `None` for an unbounded guard.
    #[must_use]
    pub const fn remaining(&self) -> Option<usize> {
        match self.limit {
            Some(limit) => Some(limit - self.used),
            None => None,
        }
    }

    /// Returns the sum of all successful charges.
    #[must_use]
    pub const fn used(&self) -> usize {
        self.used
    }
}

/// Iterator adapters which yield a single error and stop on interruption.
pub trait CancellableExt: Iterator + Sized {
    /// Polls before advancing, using the adaptive clock and host-hook stride of
    /// [`check_cancelled`]. No meter or per-iterator clock is needed.
    fn cancellable(self) -> impl Iterator<Item = Result<Self::Item, Cancelled>> {
        let mut iter = Some(self);
        std::iter::from_fn(move || {
            let source = iter.as_mut()?;
            if let Err(error) = check_cancelled() {
                iter = None;
                return Some(Err(error));
            }
            source.next().map(Ok)
        })
    }

    /// Charges once per item, not for the end of the iterator. The first item
    /// that cannot be charged is consumed but not yielded.
    fn metered(self, guard: &mut WorkGuard) -> MeteredIter<'_, Self> {
        MeteredIter {
            iter: Some(self),
            guard,
        }
    }
}

impl<I: Iterator> CancellableExt for I {}

/// An iterator with a borrowed work counter. See [`CancellableExt::metered`].
#[derive(Debug)]
#[must_use = "iterators are lazy and do nothing unless consumed"]
pub struct MeteredIter<'a, I> {
    iter: Option<I>,
    guard: &'a mut WorkGuard,
}

impl<I: Iterator> Iterator for MeteredIter<'_, I> {
    type Item = Result<I::Item, BudgetExceeded>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let item = self.iter.as_mut()?.next()?;
        if let Err(error) = self.guard.tick() {
            self.iter = None;
            return Some(Err(error));
        }
        Some(Ok(item))
    }
}

impl<I: FusedIterator> FusedIterator for MeteredIter<'_, I> {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CancellationToken, with_cancellation};

    #[test]
    fn unbounded_charges_are_checked_and_atomic() {
        let mut guard = WorkGuard::unbounded();
        guard.charge(usize::MAX).unwrap();
        assert_eq!(guard.remaining(), None);
        assert_eq!(guard.tick(), Err(BudgetExceeded::Overflow));
        assert_eq!(guard.used(), usize::MAX);
    }

    #[test]
    fn exact_boundary_and_failed_charge_leave_correct_balance() {
        let mut guard = WorkGuard::with_limit(Some(3));
        guard.tick().unwrap();
        assert_eq!(
            guard.charge(usize::MAX),
            Err(BudgetExceeded::Exhausted { limit: 3 })
        );
        assert_eq!(guard.remaining(), Some(2));
        assert!((0..2).metered(&mut guard).all(|item| item.is_ok()));
        guard.charge(0).unwrap();
        assert_eq!(guard.remaining(), Some(0));
        let mut iter = (0..).metered(&mut guard);
        assert_eq!(
            iter.next(),
            Some(Err(BudgetExceeded::Exhausted { limit: 3 }))
        );
        assert_eq!(iter.next(), None);
        assert_eq!(guard.used(), 3);
    }

    #[test]
    fn cancellation_precedes_exhaustion_and_stops_iteration() {
        let token = CancellationToken::new();
        let mut guard = WorkGuard::with_limit(Some(0));
        let mut iter = (0..).cancellable();
        assert_eq!(iter.next(), Some(Ok(0)));
        token.cancel();
        with_cancellation(&token, || {
            let cancelled = Cancelled::requested();
            assert_eq!(iter.next(), Some(Err(cancelled)));
            assert_eq!(
                (0..).metered(&mut guard).next(),
                Some(Err(cancelled.into()))
            );
        });
        assert_eq!(iter.next(), None);
        assert_eq!(guard.used(), 0);
    }

    #[test]
    fn fast_path_is_inline_storage_and_lazy() {
        assert!(!std::mem::needs_drop::<WorkGuard>());
        assert!(size_of::<WorkGuard>() <= 3 * size_of::<usize>());
        let mut input = 0..usize::MAX;
        let sum: Result<usize, _> = input.by_ref().cancellable().take(1024).sum();
        assert_eq!(sum, Ok(1023 * 512));
        assert_eq!(input.next(), Some(1024));
    }
}
