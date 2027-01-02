//! Python cancellation scopes and the main-thread CPython signal bridge.

use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{RecvTimeoutError, sync_channel};
use std::time::{Duration, Instant};

use pyo3::exceptions::{PyKeyboardInterrupt, PyRuntimeError, PyTimeoutError, PyValueError};
use pyo3::prelude::*;
use symrs::cancel::{self, ActiveCancellation, CancelGuard, CancellationToken, Cancelled};

static MAIN_THREAD: OnceLock<std::ffi::c_ulong> = OnceLock::new();
static SIGNAL_INTERRUPTED: AtomicBool = AtomicBool::new(false);

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let threading = module.py().import("threading")?;
    let ident = threading
        .call_method0("main_thread")?
        .getattr("ident")?
        .extract()?;
    MAIN_THREAD.get_or_init(|| ident);
    cancel::register_interrupt_hook(poll_signals);
    module.add_class::<PyCancellationToken>()?;
    module.add_class::<PyCancelScope>()?;
    module.add_function(wrap_pyfunction!(_with_timeout, module)?)?;
    module.add_function(wrap_pyfunction!(with_cancellation, module)?)?;
    module.add_function(wrap_pyfunction!(is_cancelled, module)?)
}

/// Thread-safe, one-shot flag for cancelling cooperative SymRS computations.
#[pyclass(frozen, name = "CancellationToken", module = "symrs._symrs")]
struct PyCancellationToken(CancellationToken);

#[pymethods]
impl PyCancellationToken {
    #[new]
    fn new() -> Self {
        Self(CancellationToken::new())
    }

    /// Request cancellation in every scope using this token.
    fn cancel(&self) {
        self.0.cancel();
    }

    #[getter]
    fn is_cancelled(&self) -> bool {
        self.0.is_cancelled()
    }

    fn _repr_html_(&self) -> String {
        let state = if self.is_cancelled() {
            "cancelled"
        } else {
            "active"
        };
        crate::display::html::card(
            "Cancellation token",
            "Cooperative cancellation",
            &[("State", state.to_owned())],
        )
    }
}

/// Context manager keeping a cooperative timeout or cancellation token active on this thread.
#[pyclass(unsendable, name = "CancelScope", module = "symrs._symrs")]
struct PyCancelScope {
    token: CancellationToken,
    guard: RefCell<Option<CancelGuard>>,
}

#[pymethods]
impl PyCancelScope {
    fn __enter__<'py>(slf: PyRef<'py, Self>) -> PyResult<PyRef<'py, Self>> {
        let mut slot = slf.guard.borrow_mut();
        if slot.is_some() {
            return Err(PyRuntimeError::new_err(
                "cancellation scope is already active",
            ));
        }
        let guard = cancel::enter_cancellation(&slf.token);
        check_scope()?;
        *slot = Some(guard);
        drop(slot);
        Ok(slf)
    }

    fn __exit__(
        &self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _exc_tb: Option<&Bound<'_, PyAny>>,
    ) -> bool {
        self.guard.borrow_mut().take();
        false
    }

    #[getter]
    fn is_cancelled(&self) -> bool {
        self.token.is_cancelled()
    }
}

/// Context manager activating a cooperative wall-clock timeout on the current thread.
#[pyfunction]
fn _with_timeout(seconds: f64) -> PyResult<PyCancelScope> {
    let duration = Duration::try_from_secs_f64(seconds)
        .map_err(|_| PyValueError::new_err("seconds must be finite, nonnegative and in range"))?;
    let deadline = Instant::now()
        .checked_add(duration)
        .ok_or_else(|| PyValueError::new_err("timeout exceeds the clock range"))?;
    Ok(PyCancelScope {
        token: CancellationToken::with_deadline(deadline),
        guard: RefCell::new(None),
    })
}

/// Context manager activating `token` on the current thread.
#[pyfunction]
fn with_cancellation(token: &PyCancellationToken) -> PyCancelScope {
    PyCancelScope {
        token: token.0.clone(),
        guard: RefCell::new(None),
    }
}

/// Whether any active scope on this thread has been cancelled or timed out.
#[pyfunction]
fn is_cancelled() -> bool {
    ActiveCancellation::snapshot().is_cancelled()
}

/// Keep the main thread available for signal polling while Rayon is busy.
/// The worker inherits deadlines and must finish before the interrupt is cleared.
pub(crate) fn run_detach<T: Send>(
    py: Python<'_>,
    work: impl FnOnce() -> PyResult<T> + Send,
) -> PyResult<T> {
    if !on_main_thread() {
        return py.detach(work);
    }
    check_scope()?;
    let active = ActiveCancellation::snapshot();
    let result = py.detach(|| {
        let (tx, rx) = sync_channel(1);
        // A non-Rayon coordinator preserves explicit worker counts and keeps
        // unrelated batches from inheriting this caller’s thread-local scopes.
        std::thread::scope(|scope| {
            std::thread::Builder::new().spawn_scoped(scope, move || {
                let _ = tx.send(active.enter(work));
            })?;
            loop {
                match rx.recv_timeout(Duration::from_millis(20)) {
                    Ok(result) => return result,
                    Err(RecvTimeoutError::Timeout) => {
                        poll_signals();
                    }
                    Err(RecvTimeoutError::Disconnected) => {
                        return Err(PyRuntimeError::new_err("worker disconnected"));
                    }
                }
            }
        })
    });
    check_scope()?;
    result
}

fn on_main_thread() -> bool {
    // SAFETY: this stable-ABI native thread ID query needs no attached Python
    // thread state. The extension may itself have been imported off the main thread.
    MAIN_THREAD
        .get()
        .is_some_and(|&main| main == unsafe { pyo3::ffi::PyThread_get_thread_ident() })
}

fn poll_signals() -> bool {
    if !on_main_thread() || SIGNAL_INTERRUPTED.load(Ordering::Acquire) {
        return false;
    }
    if Python::try_attach(|py| py.check_signals().is_err()) == Some(true) {
        SIGNAL_INTERRUPTED.store(true, Ordering::Release);
        cancel::signal_global_cancel();
        return true;
    }
    false
}

fn check_scope() -> PyResult<()> {
    cancel::check_cancelled_now().map_err(cancelled_error)
}

fn cancelled_error(error: Cancelled) -> PyErr {
    if SIGNAL_INTERRUPTED.load(Ordering::Acquire) || poll_signals() {
        if on_main_thread() {
            cancel::clear_global_cancel();
            SIGNAL_INTERRUPTED.store(false, Ordering::Release);
        }
        PyKeyboardInterrupt::new_err(())
    } else if error.is_timeout() {
        PyTimeoutError::new_err(error.to_string())
    } else {
        PyRuntimeError::new_err(error.to_string())
    }
}

/// Also covers domain errors wrapping a cancelled kernel after its scope ended.
pub(super) fn map_error(message: String, fallback: impl FnOnce(String) -> PyErr) -> PyErr {
    if let Err(error) = ActiveCancellation::snapshot().check() {
        return cancelled_error(error);
    }
    for reason in [Cancelled::timeout(), Cancelled::requested()] {
        if message.ends_with(&reason.to_string()) {
            return cancelled_error(reason);
        }
    }
    fallback(message)
}
