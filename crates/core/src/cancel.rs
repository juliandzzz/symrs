//! Zero-dependency, Rayon-safe cooperative cancellation and timeout scopes.
//!
//! Long-running symbolic kernels poll [`check_cancelled`] at loop boundaries.
//! When no cancellation scope or host interrupt hook is active, polling
//! reduces to a single relaxed atomic load (~0.3 ns). Host runtimes (such as
//! the PyO3 bindings) register an interrupt hook via
//! [`register_interrupt_hook`] to propagate `SIGINT` (`Ctrl-C`) into active
//! Rust and Rayon computations without acquiring the GIL on worker threads.

use std::cell::RefCell;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use thiserror::Error;

/// Bit 63: a process-wide interrupt (for example `SIGINT`) is currently active.
const GLOBAL_INTERRUPTED_BIT: u64 = 1 << 63;
/// Bit 62: a host interrupt hook has been registered.
const HOOK_REGISTERED_BIT: u64 = 1 << 62;
/// Bits 0..61: count of active thread-local cancellation scopes.
const ACTIVE_SCOPES_MASK: u64 = (1 << 62) - 1;

/// Minimum interval between host interrupt hook invocations per thread.
const HOOK_CHECK_INTERVAL: Duration = Duration::from_millis(20);
/// Lower bound for adaptive clock-check stride growth.
const STRIDE_FAST_THRESHOLD: Duration = Duration::from_micros(200);
/// Upper bound for adaptive clock-check stride decay.
const STRIDE_SLOW_THRESHOLD: Duration = Duration::from_millis(2);
/// Maximum adaptive tick stride between clock/hook polls.
const MAX_ADAPTIVE_STRIDE: u32 = 4096;

const REASON_NONE: u8 = 0;
const REASON_REQUESTED: u8 = 1;
const REASON_TIMEOUT: u8 = 2;

/// Packed global fast-path state: global-interrupt bit, hook-registered bit,
/// and active scope count.
static FAST_STATE: AtomicU64 = AtomicU64::new(0);

/// Optional host runtime interrupt hook (returns `true` if interrupted).
static INTERRUPT_HOOK: RwLock<Option<InterruptHook>> = RwLock::new(None);

/// Callback registered by a host runtime to check for external interrupts
/// (such as CPython `SIGINT` via `py.check_signals()`).
pub type InterruptHook = fn() -> bool;

/// Why an in-progress symbolic computation was cancelled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Error)]
pub enum CancelReason {
    /// Explicitly cancelled via [`CancellationToken::cancel`] or an external interrupt.
    #[error("computation cancelled")]
    Requested,
    /// Wall-clock deadline elapsed inside [`with_timeout`] or a timed token.
    #[error("computation timed out")]
    Timeout,
}

/// Error returned when a symbolic computation is cancelled or exceeds its timeout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Error)]
#[error("{reason}")]
pub struct Cancelled {
    reason: CancelReason,
}

impl Cancelled {
    /// Constructs a cancellation error with the given reason.
    #[must_use]
    pub const fn new(reason: CancelReason) -> Self {
        Self { reason }
    }

    /// Constructs an explicit-cancellation error.
    #[must_use]
    pub const fn requested() -> Self {
        Self {
            reason: CancelReason::Requested,
        }
    }

    /// Constructs a timeout-cancellation error.
    #[must_use]
    pub const fn timeout() -> Self {
        Self {
            reason: CancelReason::Timeout,
        }
    }

    /// Returns the reason the computation was cancelled.
    #[must_use]
    pub const fn reason(self) -> CancelReason {
        self.reason
    }

    /// Returns `true` if cancellation was caused by a timeout.
    #[must_use]
    pub const fn is_timeout(self) -> bool {
        matches!(self.reason, CancelReason::Timeout)
    }

    /// Returns `true` if cancellation was explicitly requested or signalled.
    #[must_use]
    pub const fn is_requested(self) -> bool {
        matches!(self.reason, CancelReason::Requested)
    }
}

#[derive(Debug)]
struct CancellationInner {
    cancelled: AtomicBool,
    reason: AtomicU8,
    deadline: Option<Instant>,
}

impl CancellationInner {
    fn mark_cancelled(&self, reason: CancelReason) {
        let encoded = match reason {
            CancelReason::Requested => REASON_REQUESTED,
            CancelReason::Timeout => REASON_TIMEOUT,
        };
        let _ =
            self.reason
                .compare_exchange(REASON_NONE, encoded, Ordering::AcqRel, Ordering::Acquire);
        self.cancelled.store(true, Ordering::Release);
    }

    fn recorded_reason(&self) -> CancelReason {
        match self.reason.load(Ordering::Acquire) {
            REASON_TIMEOUT => CancelReason::Timeout,
            _ => CancelReason::Requested,
        }
    }

    fn check_flag(&self) -> Result<(), Cancelled> {
        if self.cancelled.load(Ordering::Acquire) {
            Err(Cancelled::new(self.recorded_reason()))
        } else {
            Ok(())
        }
    }

    fn check_deadline(&self, now: Instant) -> Result<(), Cancelled> {
        if let Some(deadline) = self.deadline
            && now >= deadline
        {
            self.mark_cancelled(CancelReason::Timeout);
            return Err(Cancelled::timeout());
        }
        Ok(())
    }
}

/// Thread-safe, cheaply cloneable token used to cancel symbolic computations.
#[derive(Debug, Clone)]
pub struct CancellationToken {
    inner: Arc<CancellationInner>,
}

impl Default for CancellationToken {
    fn default() -> Self {
        Self::new()
    }
}

impl CancellationToken {
    /// Creates a new uncancelled token with no deadline.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(CancellationInner {
                cancelled: AtomicBool::new(false),
                reason: AtomicU8::new(REASON_NONE),
                deadline: None,
            }),
        }
    }

    /// Creates a token that automatically cancels after `timeout` elapses.
    #[must_use]
    pub fn with_timeout(timeout: Duration) -> Self {
        if timeout.is_zero() {
            let token = Self::new();
            token.cancel_with(CancelReason::Timeout);
            return token;
        }
        let deadline = Instant::now().checked_add(timeout);
        Self {
            inner: Arc::new(CancellationInner {
                cancelled: AtomicBool::new(false),
                reason: AtomicU8::new(REASON_NONE),
                deadline,
            }),
        }
    }

    /// Creates a token that automatically cancels once `deadline` is reached.
    #[must_use]
    pub fn with_deadline(deadline: Instant) -> Self {
        let token = Self {
            inner: Arc::new(CancellationInner {
                cancelled: AtomicBool::new(false),
                reason: AtomicU8::new(REASON_NONE),
                deadline: Some(deadline),
            }),
        };
        if Instant::now() >= deadline {
            token.cancel_with(CancelReason::Timeout);
        }
        token
    }

    /// Cancels this token with [`CancelReason::Requested`].
    pub fn cancel(&self) {
        self.cancel_with(CancelReason::Requested);
    }

    /// Cancels this token with the given [`CancelReason`].
    pub fn cancel_with(&self, reason: CancelReason) {
        self.inner.mark_cancelled(reason);
    }

    /// Returns the optional wall-clock deadline attached to this token.
    #[must_use]
    pub fn deadline(&self) -> Option<Instant> {
        self.inner.deadline
    }

    /// Returns `true` if this token has been cancelled or its deadline has elapsed.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.check().is_err()
    }

    /// Returns the cancellation reason if cancelled, or `None` if still active.
    #[must_use]
    pub fn reason(&self) -> Option<CancelReason> {
        self.check().err().map(Cancelled::reason)
    }

    /// Returns `Err(Cancelled)` if this token is cancelled or timed out.
    pub fn check(&self) -> Result<(), Cancelled> {
        self.inner.check_flag()?;
        if self.inner.deadline.is_some() {
            self.inner.check_deadline(Instant::now())?;
        }
        Ok(())
    }
}

/// Lightweight `Send + Sync` snapshot of active thread-local cancellation tokens.
///
/// Capture once before spawning Rayon tasks and call [`ActiveCancellation::enter`]
/// or [`ActiveCancellation::check`] inside each worker task to propagate scoped
/// timeouts and tokens across worker threads without cross-thread interference.
#[derive(Debug, Clone, Default)]
pub struct ActiveCancellation {
    repr: ActiveRepr,
}

#[derive(Debug, Clone, Default)]
enum ActiveRepr {
    #[default]
    None,
    One(CancellationToken),
    Many(Arc<[CancellationToken]>),
}

impl ActiveCancellation {
    /// Captures the cancellation tokens active on the current thread.
    #[must_use]
    pub fn snapshot() -> Self {
        snapshot()
    }

    /// Returns `true` if no thread-local cancellation tokens were active.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        matches!(self.repr, ActiveRepr::None)
    }

    /// Returns `true` if any captured token or the global interrupt flag is cancelled.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.check().is_err()
    }

    /// Checks all captured tokens and the global interrupt flag.
    pub fn check(&self) -> Result<(), Cancelled> {
        if is_global_cancelled() {
            return Err(Cancelled::requested());
        }
        match &self.repr {
            ActiveRepr::None => Ok(()),
            ActiveRepr::One(token) => token.check(),
            ActiveRepr::Many(tokens) => {
                for token in tokens.iter() {
                    token.check()?;
                }
                Ok(())
            }
        }
    }

    /// Runs `f` with the captured tokens installed on the current thread.
    pub fn enter<R>(&self, f: impl FnOnce() -> R) -> R {
        match &self.repr {
            ActiveRepr::None => f(),
            ActiveRepr::One(token) => with_cancellation(token, f),
            ActiveRepr::Many(tokens) => {
                let _guard = ScopeGuard::push_slice(tokens);
                f()
            }
        }
    }
}

struct ThreadCancelState {
    next_id: u64,
    tokens: Vec<(u64, CancellationToken)>,
    countdown: u32,
    stride: u32,
    last_clock: Option<Instant>,
    last_hook: Option<Instant>,
}

impl ThreadCancelState {
    const fn new() -> Self {
        Self {
            next_id: 1,
            tokens: Vec::new(),
            countdown: 1,
            stride: 1,
            last_clock: None,
            last_hook: None,
        }
    }

    fn reset_polling(&mut self) {
        self.countdown = 1;
        self.stride = 1;
    }

    fn allocate_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }
}

thread_local! {
    static THREAD_STATE: RefCell<ThreadCancelState> = const { RefCell::new(ThreadCancelState::new()) };
}

#[derive(Debug)]
struct ScopeGuard {
    scope_id: u64,
    pushed: usize,
}

impl ScopeGuard {
    fn push_one(token: CancellationToken) -> Self {
        FAST_STATE.fetch_add(1, Ordering::AcqRel);
        let scope_id = THREAD_STATE.with(|cell| {
            let mut state = cell.borrow_mut();
            let id = state.allocate_id();
            state.tokens.push((id, token));
            state.reset_polling();
            id
        });
        Self {
            scope_id,
            pushed: 1,
        }
    }

    fn push_slice(tokens: &[CancellationToken]) -> Self {
        if tokens.is_empty() {
            return Self {
                scope_id: 0,
                pushed: 0,
            };
        }
        FAST_STATE.fetch_add(1, Ordering::AcqRel);
        let scope_id = THREAD_STATE.with(|cell| {
            let mut state = cell.borrow_mut();
            let id = state.allocate_id();
            for token in tokens {
                state.tokens.push((id, token.clone()));
            }
            state.reset_polling();
            id
        });
        Self {
            scope_id,
            pushed: tokens.len(),
        }
    }
}

impl Drop for ScopeGuard {
    fn drop(&mut self) {
        if self.pushed == 0 {
            return;
        }
        let id = self.scope_id;
        THREAD_STATE.with(|cell| {
            let mut state = cell.borrow_mut();
            state.tokens.retain(|(entry_id, _)| *entry_id != id);
        });
        FAST_STATE.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Thread-local RAII guard keeping a cancellation or timeout scope active until dropped.
///
/// Safe even if nested guards are dropped out of LIFO order. Intentionally `!Send + !Sync`.
#[derive(Debug)]
pub struct CancelGuard {
    _guard: ScopeGuard,
    _not_send: PhantomData<*const ()>,
}

/// Activates `token` on the current thread until the returned [`CancelGuard`] is dropped.
#[must_use]
pub fn enter_cancellation(token: &CancellationToken) -> CancelGuard {
    CancelGuard {
        _guard: ScopeGuard::push_one(token.clone()),
        _not_send: PhantomData,
    }
}

/// Activates a wall-clock timeout on the current thread until the returned [`CancelGuard`] is dropped.
#[must_use]
pub fn enter_timeout(timeout: Duration) -> CancelGuard {
    let token = CancellationToken::with_timeout(timeout);
    enter_cancellation(&token)
}

/// Activates a wall-clock deadline on the current thread until the returned [`CancelGuard`] is dropped.
#[must_use]
pub fn enter_deadline(deadline: Instant) -> CancelGuard {
    let token = CancellationToken::with_deadline(deadline);
    enter_cancellation(&token)
}

/// Executes `f` with `token` active on the current thread.
///
/// Scopes nest cleanly: any inner [`check_cancelled`] observes both outer and
/// inner tokens, and popping is panic-safe.
pub fn with_cancellation<R>(token: &CancellationToken, f: impl FnOnce() -> R) -> R {
    let _guard = ScopeGuard::push_one(token.clone());
    f()
}

/// Executes `f` under a wall-clock timeout scope on the current thread.
pub fn with_timeout<R>(timeout: Duration, f: impl FnOnce() -> R) -> R {
    let token = CancellationToken::with_timeout(timeout);
    with_cancellation(&token, f)
}

/// Returns the innermost active [`CancellationToken`] on the current thread, if any.
#[must_use]
pub fn current_token() -> Option<CancellationToken> {
    if (FAST_STATE.load(Ordering::Relaxed) & ACTIVE_SCOPES_MASK) == 0 {
        return None;
    }
    THREAD_STATE.with(|cell| cell.borrow().tokens.last().map(|(_, token)| token.clone()))
}

/// Captures all active [`CancellationToken`]s on the current thread for
/// propagation into Rayon or background threads.
#[must_use]
pub fn snapshot() -> ActiveCancellation {
    if (FAST_STATE.load(Ordering::Relaxed) & ACTIVE_SCOPES_MASK) == 0 {
        return ActiveCancellation {
            repr: ActiveRepr::None,
        };
    }
    THREAD_STATE.with(|cell| {
        let state = cell.borrow();
        let repr = match state.tokens.as_slice() {
            [] => ActiveRepr::None,
            [(_, only)] => ActiveRepr::One(only.clone()),
            many => ActiveRepr::Many(
                many.iter()
                    .map(|(_, token)| token.clone())
                    .collect::<Vec<_>>()
                    .into(),
            ),
        };
        ActiveCancellation { repr }
    })
}

/// Registers a process-wide interrupt hook (for example Python `SIGINT` polling).
pub fn register_interrupt_hook(hook: InterruptHook) {
    if let Ok(mut guard) = INTERRUPT_HOOK.write() {
        *guard = Some(hook);
        FAST_STATE.fetch_or(HOOK_REGISTERED_BIT, Ordering::Release);
    }
}

/// Clears any previously registered host interrupt hook.
pub fn clear_interrupt_hook() {
    if let Ok(mut guard) = INTERRUPT_HOOK.write() {
        *guard = None;
        FAST_STATE.fetch_and(!HOOK_REGISTERED_BIT, Ordering::Release);
    }
}

/// Marks the process-wide interrupt flag so all active threads (including
/// Rayon workers) observe cancellation immediately.
pub fn signal_global_cancel() {
    FAST_STATE.fetch_or(GLOBAL_INTERRUPTED_BIT, Ordering::Release);
}

/// Clears the process-wide interrupt flag once the interrupted host call exits.
pub fn clear_global_cancel() {
    FAST_STATE.fetch_and(!GLOBAL_INTERRUPTED_BIT, Ordering::Release);
}

/// Returns `true` if the process-wide interrupt flag is currently set.
#[must_use]
#[inline(always)]
pub fn is_global_cancelled() -> bool {
    (FAST_STATE.load(Ordering::Acquire) & GLOBAL_INTERRUPTED_BIT) != 0
}

/// Fast cooperative cancellation check for hot loops.
///
/// When no cancellation scope or interrupt hook is active, this is a single
/// relaxed atomic load (~0.3 ns). When active, atomic flags are checked on
/// every call while wall-clock deadlines and host hooks are polled with an
/// adaptive stride.
#[inline(always)]
pub fn check_cancelled() -> Result<(), Cancelled> {
    let state = FAST_STATE.load(Ordering::Relaxed);
    if state == 0 {
        return Ok(());
    }
    check_cancelled_slow(state, false)
}

/// Immediate cancellation check bypassing adaptive clock/hook throttling.
#[inline]
pub fn check_cancelled_now() -> Result<(), Cancelled> {
    let state = FAST_STATE.load(Ordering::Relaxed);
    if state == 0 {
        return Ok(());
    }
    check_cancelled_slow(state, true)
}

/// Returns `true` if the current computation has been cancelled or timed out.
#[inline(always)]
#[must_use]
pub fn is_cancelled() -> bool {
    check_cancelled().is_err()
}

#[cold]
#[inline(never)]
fn check_cancelled_slow(state: u64, force_now: bool) -> Result<(), Cancelled> {
    if (state & GLOBAL_INTERRUPTED_BIT) != 0 {
        return Err(Cancelled::requested());
    }

    let has_scopes = (state & ACTIVE_SCOPES_MASK) != 0;
    let has_hook = (state & HOOK_REGISTERED_BIT) != 0;

    let should_invoke_hook = THREAD_STATE.with(|cell| -> Result<bool, Cancelled> {
        let mut local = cell.borrow_mut();
        let mut has_deadline = false;
        if has_scopes {
            for (_, token) in &local.tokens {
                token.inner.check_flag()?;
                if token.inner.deadline.is_some() {
                    has_deadline = true;
                }
            }
        }

        if !has_deadline && !has_hook {
            return Ok(false);
        }

        if !force_now {
            local.countdown = local.countdown.saturating_sub(1);
            if local.countdown > 0 {
                return Ok(false);
            }
        }

        let now = Instant::now();
        if has_deadline {
            for (_, token) in &local.tokens {
                token.inner.check_deadline(now)?;
            }
        }

        if let Some(prev) = local.last_clock {
            let elapsed = now.saturating_duration_since(prev);
            if elapsed < STRIDE_FAST_THRESHOLD {
                local.stride = local.stride.saturating_mul(2).min(MAX_ADAPTIVE_STRIDE);
            } else if elapsed > STRIDE_SLOW_THRESHOLD {
                local.stride = (local.stride / 2).max(1);
            }
        }
        local.last_clock = Some(now);
        local.countdown = local.stride;

        if has_hook {
            let due = force_now
                || local
                    .last_hook
                    .is_none_or(|prev| now.saturating_duration_since(prev) >= HOOK_CHECK_INTERVAL);
            if due {
                local.last_hook = Some(now);
                return Ok(true);
            }
        }

        Ok(false)
    })?;

    if should_invoke_hook {
        let hook = INTERRUPT_HOOK.read().ok().and_then(|guard| *guard);
        if let Some(hook) = hook
            && hook()
        {
            return Err(Cancelled::requested());
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;
    use std::sync::RwLock;
    use std::sync::atomic::AtomicUsize;

    /// Serializes global-interrupt tests against thread-local cancellation tests.
    static GLOBAL_TEST_LOCK: RwLock<()> = RwLock::new(());

    #[test]
    fn uncancelled_scope_passes_and_cleans_up() {
        let _shared = GLOBAL_TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
        let token = CancellationToken::new();
        assert!(!token.is_cancelled());
        assert!(token.reason().is_none());
        assert!(current_token().is_none());

        with_cancellation(&token, || {
            assert!(current_token().is_some());
            assert_eq!(check_cancelled(), Ok(()));
            assert!(!is_cancelled());
        });

        assert!(current_token().is_none());
        assert!(snapshot().is_empty());
    }

    #[test]
    fn explicit_cancel_aborts_nested_scopes() {
        let _shared = GLOBAL_TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
        let outer = CancellationToken::new();
        let inner = CancellationToken::new();

        with_cancellation(&outer, || {
            with_cancellation(&inner, || {
                assert_eq!(check_cancelled(), Ok(()));
                outer.cancel();
                assert_eq!(check_cancelled(), Err(Cancelled::requested()));
                assert!(is_cancelled());
            });
            assert_eq!(check_cancelled(), Err(Cancelled::requested()));
        });

        assert!(outer.is_cancelled());
        assert!(!inner.is_cancelled());
        assert_eq!(outer.reason(), Some(CancelReason::Requested));
    }

    #[test]
    fn timeout_scope_expires_with_timeout_reason() {
        let _shared = GLOBAL_TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
        let zero = with_timeout(Duration::ZERO, check_cancelled);
        assert_eq!(zero, Err(Cancelled::timeout()));
        assert!(zero.unwrap_err().is_timeout());
    }

    #[test]
    fn scope_guard_unwinds_cleanly_on_panic() {
        let _shared = GLOBAL_TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
        let token = CancellationToken::new();
        token.cancel();

        let result = std::panic::catch_unwind(|| {
            with_cancellation(&token, || {
                assert!(is_cancelled());
                panic!("intentional unwind");
            });
        });
        assert!(result.is_err());
        assert!(current_token().is_none());
        assert_eq!(check_cancelled(), Ok(()));
    }

    #[test]
    fn active_snapshot_propagates_to_rayon_workers() {
        let _shared = GLOBAL_TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
        let token = CancellationToken::new();
        let cancelled_count = AtomicUsize::new(0);

        with_cancellation(&token, || {
            let active = snapshot();
            assert!(!active.is_empty());
            let res: Result<(), Cancelled> = (0..1024usize).into_par_iter().try_for_each(|i| {
                active.enter(|| {
                    if i == 17 {
                        token.cancel();
                    }
                    if let Err(err) = check_cancelled() {
                        cancelled_count.fetch_add(1, Ordering::Relaxed);
                        return Err(err);
                    }
                    Ok(())
                })
            });
            assert_eq!(res, Err(Cancelled::requested()));
        });

        assert!(cancelled_count.load(Ordering::Relaxed) >= 1);
    }

    #[test]
    fn thread_scoped_tokens_do_not_bleed_across_threads() {
        let _shared = GLOBAL_TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
        let token = CancellationToken::new();
        token.cancel();

        with_cancellation(&token, || {
            let other_thread = std::thread::spawn(check_cancelled).join().unwrap();
            assert_eq!(other_thread, Ok(()));
            assert_eq!(check_cancelled(), Err(Cancelled::requested()));
        });
    }

    #[test]
    fn global_interrupt_hook_and_flag_trigger_cancellation() {
        let _exclusive = GLOBAL_TEST_LOCK.write().unwrap_or_else(|e| e.into_inner());

        static HOOK_TRIPPED: AtomicBool = AtomicBool::new(false);
        fn test_hook() -> bool {
            HOOK_TRIPPED.load(Ordering::Acquire)
        }

        HOOK_TRIPPED.store(false, Ordering::Release);
        register_interrupt_hook(test_hook);
        assert_eq!(check_cancelled_now(), Ok(()));

        HOOK_TRIPPED.store(true, Ordering::Release);
        assert_eq!(check_cancelled_now(), Err(Cancelled::requested()));

        clear_interrupt_hook();
        HOOK_TRIPPED.store(false, Ordering::Release);
        assert_eq!(check_cancelled_now(), Ok(()));

        signal_global_cancel();
        assert!(is_global_cancelled());
        let rayon_err: Result<(), Cancelled> = (0..64usize)
            .into_par_iter()
            .try_for_each(|_| check_cancelled());
        clear_global_cancel();
        assert!(!is_global_cancelled());
        assert_eq!(rayon_err, Err(Cancelled::requested()));
    }

    #[test]
    fn cancel_guards_support_out_of_order_drops() {
        let _shared = GLOBAL_TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
        let first = CancellationToken::new();
        let second = CancellationToken::new();
        let guard_first = enter_cancellation(&first);
        let guard_second = enter_cancellation(&second);
        first.cancel();
        assert_eq!(check_cancelled(), Err(Cancelled::requested()));
        drop(guard_first);
        assert_eq!(check_cancelled(), Ok(()));
        second.cancel();
        assert_eq!(check_cancelled(), Err(Cancelled::requested()));
        drop(guard_second);
        assert_eq!(check_cancelled(), Ok(()));
    }
}
